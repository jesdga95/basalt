"""Check issue form answers on edits and expire outstanding warnings on the hourly sweep."""
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from pr_policy import ApiError, Roles, WRITE_ROLES, gh_api, label_names, parse_time

LABEL = "needs-template"
MARK = "<!-- basalt-issue-template -->"
BOT = "github-actions[bot]"
GRACE = timedelta(hours=24)
FORMS = Path(__file__).resolve().parents[1] / ".github/ISSUE_TEMPLATE"


def load_forms():
    forms = {}
    for path in sorted(FORMS.glob("0*.yml")):
        form = yaml.safe_load(path.read_text(encoding="utf-8"))
        fields = {}
        headings = set()
        for item in form["body"]:
            attrs = item["attributes"]
            if item["type"] == "markdown":
                continue
            headings.add(attrs["label"])
            if item["type"] == "checkboxes":
                checks = [opt["label"] for opt in attrs["options"] if opt.get("required")]
                if checks:
                    fields[attrs["label"]] = ("checks", checks)
            elif item.get("validations", {}).get("required"):
                fields[attrs["label"]] = (item["type"], attrs.get("options", []))
        if not fields:
            raise ValueError(f"No required fields in {path}")
        forms[path.name] = (form["name"], fields, headings)
    if not forms:
        raise ValueError("No issue forms found")
    return forms


def valid(body, forms):
    headings = set().union(*(labels for _, _, labels in forms.values()))
    pattern = "|".join(map(re.escape, headings))
    parts = re.split(rf"^### ({pattern})[ \t]*$", (body or "").replace("\r\n", "\n"), flags=re.M)
    answers = dict(zip(parts[1::2], parts[2::2]))

    def answered(label, kind, options):
        value = answers.get(label, "").strip()
        if kind == "checks":
            checked = {line[6:].strip() for line in value.splitlines() if line.lower().startswith("- [x] ")}
            return all(opt in checked for opt in options)
        if kind == "dropdown":
            return value in options
        value = re.sub(r"<!--.*?-->", "", value, flags=re.S).strip()
        return value not in ("", "_No response_") and not re.fullmatch(r"```[^\n]*\n\s*```", value)

    return any(all(answered(label, *field) for label, field in fields.items()) for _, fields, _ in forms.values())


def warning(repo, forms):
    links = "\n".join(f"- [{name}](https://github.com/{repo}/issues/new?template={file})"
                      for file, (name, _, _) in forms.items())
    return (f"{MARK}\nPlease **edit this issue** within 24 hours. Use the matching form below as a guide. "
            "Include its required headings, answers and checked confirmations. No need to open another issue.\n\n"
            f"{links}\n\nIncomplete reports will close automatically. Completing the form later will reopen "
            "an issue closed by this check.")


def ensure_label(repo, api):
    path = f"repos/{repo}/labels"
    try:
        api(f"{path}/{LABEL}")
    except ApiError as exc:
        if exc.status != 404:
            raise
        try:
            api(path, "POST", {"name": LABEL, "color": "fbca04", "description": "Missing required issue form answers"})
        except ApiError as create_error:
            if create_error.status != 422:
                raise
            api(f"{path}/{LABEL}")  # Another run may have created it.


def check(repo, number, forms, roles, api, sweep=False):
    path = f"repos/{repo}/issues/{number}"
    issue = api(path)
    tagged = LABEL in label_names(issue)
    closed = issue["state"] == "closed"
    if "pull_request" in issue or (not tagged and (closed or sweep)):
        return
    if closed and (issue.get("closed_by") or {}).get("login") != BOT:
        return
    complete = valid(issue["body"], forms) or roles.role(issue["user"]["login"]) in WRITE_ROLES
    if complete and not closed:
        if tagged:
            api(f"{path}/labels/{LABEL}", "DELETE")
        return

    notice = None
    if tagged:
        comments = api(f"{path}/comments?per_page=100", paginate=True)
        notice = next((c for c in reversed(comments)
                       if c["user"]["login"] == BOT and c["body"].startswith(MARK)), None)
    if closed:
        # Other automation can close as the same bot. Match this exact closure.
        if complete and notice and notice["body"].endswith(f"<!-- closed {issue['closed_at']} -->"):
            api(path, "PATCH", {"state": "open", "state_reason": "reopened"})
            api(f"{path}/labels/{LABEL}", "DELETE")
        return

    if not tagged:
        ensure_label(repo, api)
        api(f"{path}/labels", "POST", {"labels[]": LABEL})
    if not notice or "<!-- closed " in notice["body"]:
        if sweep and datetime.now(timezone.utc) - parse_time(issue["updated_at"]) < timedelta(minutes=5):
            return
        api(f"{path}/comments", "POST", {"body": warning(repo, forms)})
        return
    if not sweep or datetime.now(timezone.utc) < parse_time(notice["created_at"]) + GRACE:
        return

    # An edit or manual close may have arrived while reading the comment history.
    current = api(path)
    if current["state"] != "open" or LABEL not in label_names(current) or current["body"] != issue["body"]:
        return
    result = api(path, "PATCH", {"state": "closed", "state_reason": "not_planned"})
    api(f"repos/{repo}/issues/comments/{notice['id']}", "PATCH",
        {"body": f"{notice['body']}\n\n<!-- closed {result['closed_at']} -->"})

    # Catch an edit that raced the state change, after the warning carries the closure time.
    check(repo, number, forms, roles, api)


def main():
    repo = os.environ["GITHUB_REPOSITORY"]
    forms = load_forms()
    roles = Roles(repo, gh_api)
    if os.environ.get("ISSUE"):
        check(repo, int(os.environ["ISSUE"]), forms, roles, gh_api)
        return
    pending = gh_api(f"repos/{repo}/issues?state=open&labels={LABEL}&per_page=100", paginate=True)
    failed = []
    for issue in pending:
        try:
            check(repo, issue["number"], forms, roles, gh_api, sweep=True)
        except ApiError as exc:
            print(exc)
            failed.append(issue["number"])
    if failed:
        raise SystemExit(f"Failed to check issues {failed}")


if __name__ == "__main__":
    main()
