#!/usr/bin/env python3
"""Pull request policy bot (stdlib only): the per-author cap and the auto-close of stale labelled PRs.

    pr_policy.py cap --repo OWNER/NAME --pr N [--dry-run]
    pr_policy.py autoclose --repo OWNER/NAME [--dry-run]

cap: a PR that is opened, reopened or marked ready while its author has MAX_OPEN or more other open PRs (drafts
included) is closed with a comment. Only the PR the event is about is ever closed; PRs already open stay as they are.

autoclose: an open PR that has carried rebase-needed or needs-evidence for STALE_HOURS or more, with no commit pushed and
no reopen since the label was added, is closed with a comment.

Exempt from both: people with write access, bots and community benchmark PRs (every changed file under docs/community/,
which community-review.yml gates). autoclose also leaves PRs labelled parked or keep-open alone.

Write access is read from GitHub for each author, once per run: GET repos/{repo}/collaborators/{login}/permission, exempt
when its role_name is admin, maintain or write. A 404 (no such collaborator) is not exempt; any other API error ends the
run with an error before that author's PR is touched. The endpoint needs the Metadata read permission, which every
workflow token holds.

The decisions are pure functions of the API objects; GitHub is read and written through `gh api`, which the tests
replace with fixtures. Nothing from a pull request is checked out or run: titles, files and labels are data.
"""
import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone

MAX_OPEN = 5
STALE_HOURS = 72
WRITE_ROLES = {"admin", "maintain", "write"}
KEEP_LABELS = {"parked", "keep-open"}
COMMUNITY_PREFIX = "docs/community/"
CAP_MESSAGE = ("Closing automatically: you have {n} open pull requests and the limit is {cap} per author. "
               "Once some of them are merged or closed, reopen this one or open it again.")
STALE_LABELS = {
    "rebase-needed": "Closing automatically: this has needed a rebase on main for 3 days. Rebase it and reopen anytime.",
    "needs-evidence": ("Closing automatically: the evidence this change needs (see CONTRIBUTING.md) hasn't arrived in "
                       "3 days. Add it and reopen anytime."),
}


class ApiError(Exception):
    """A failed REST call; status is the HTTP status gh reported, or None when it reported none."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def gh_api(path, method="GET", fields=None, paginate=False):
    """One REST call through gh. A paginated GET returns the concatenated list of every page."""
    cmd = ["gh", "api", "-X", method, path]
    if paginate:
        cmd += ["--paginate", "--jq", ".[]"]   # one compact object per line, page after page
    for k, v in (fields or {}).items():
        cmd += ["-f", f"{k}={v}"]
    proc = subprocess.run(cmd, text=True, encoding="utf-8", errors="replace", capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.strip()
        m = re.search(r"\(HTTP (\d{3})\)", err)
        raise ApiError(int(m.group(1)) if m else None, f"{method} {path}: {err or f'gh exited {proc.returncode}'}")
    out = proc.stdout
    if paginate:
        return [json.loads(line) for line in out.splitlines() if line.strip()]
    return json.loads(out) if out.strip() else None


def parse_time(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def is_bot(user):
    return (user or {}).get("type") == "Bot" or ((user or {}).get("login") or "").endswith("[bot]")


class Roles:
    """Each author's role on the repository, read from GitHub once per run."""

    def __init__(self, repo, api):
        self.repo, self.api, self.cache = repo, api, {}

    def role(self, login):
        """The role_name GitHub reports, or None when the login is not a collaborator (404)."""
        if login not in self.cache:
            try:
                self.cache[login] = self.api(f"repos/{self.repo}/collaborators/{login}/permission")["role_name"]
            except ApiError as err:
                if err.status != 404:
                    raise
                self.cache[login] = None
        return self.cache[login]

    def exempt(self, user):
        """Bots and people with write access."""
        return is_bot(user) or self.role(user["login"]) in WRITE_ROLES


def is_community(files):
    """Every changed file is under docs/community/ (a renamed file counts by both names)."""
    names = [f["filename"] for f in files] + [f["previous_filename"] for f in files if f.get("previous_filename")]
    return bool(names) and all(n.startswith(COMMUNITY_PREFIX) for n in names)


def label_names(pr):
    return {l["name"] if isinstance(l, dict) else l for l in pr.get("labels", [])}


def cap_decision(pr, open_prs, files_for, exempt):
    """Returns the closing comment, or None to leave the PR open.

    pr: the PR the event is about; open_prs: every open PR of the repository; files_for: changed files by PR number; exempt:
    whether its author is exempt (Roles.exempt)."""
    if pr.get("state") != "open" or exempt:
        return None
    author = pr["user"]["login"]
    others = [p for p in open_prs if p["user"]["login"] == author and p["number"] != pr["number"]]
    if len(others) < MAX_OPEN or is_community(files_for(pr["number"])):
        return None
    count = sum(not is_community(files_for(p["number"])) for p in others)
    return CAP_MESSAGE.format(n=count, cap=MAX_OPEN) if count >= MAX_OPEN else None


def label_added_at(timeline, label):
    """When the label was last added, or None."""
    times = [parse_time(e["created_at"]) for e in timeline
             if e.get("event") == "labeled" and (e.get("label") or {}).get("name") == label]
    return max(times) if times else None


def last_activity(timeline):
    """The latest commit, force push or reopen on the PR's timeline, or None.

    A commit counts by its committer date (a rebase or amend sets it to the time of the rewrite); a force push and a
    reopen by the event's time."""
    times = []
    for e in timeline:
        ev = e.get("event")
        if ev == "committed" and (e.get("committer") or {}).get("date"):
            times.append(parse_time(e["committer"]["date"]))
        elif ev in ("head_ref_force_pushed", "reopened") and e.get("created_at"):
            times.append(parse_time(e["created_at"]))
    return max(times) if times else None


def stale_label(pr, timeline, now):
    """The first stale label that has sat STALE_HOURS with no activity since it was added, with its age, or None."""
    labels = label_names(pr)
    activity = last_activity(timeline)
    for label in STALE_LABELS:
        if label not in labels:
            continue
        added = label_added_at(timeline, label)
        if added is None:
            continue
        if activity is not None and activity > added:
            continue
        if now - added >= timedelta(hours=STALE_HOURS):
            return label, now - added
    return None


def autoclose_candidate(pr):
    """Cheap checks on the list entry, before any per-PR call."""
    labels = label_names(pr)
    return (pr.get("state") == "open" and not is_bot(pr.get("user"))
            and not labels & KEEP_LABELS and bool(labels & set(STALE_LABELS)))


def close_pr(repo, number, message, api):
    api(f"repos/{repo}/issues/{number}/comments", method="POST", fields={"body": message})
    api(f"repos/{repo}/pulls/{number}", method="PATCH", fields={"state": "closed"})


def run_cap(repo, number, dry_run, api=gh_api, out=print):
    pr = api(f"repos/{repo}/pulls/{number}")
    if pr.get("state") != "open" or Roles(repo, api).exempt(pr["user"]):
        out(f"#{number}: exempt or not open, nothing to do")
        return None
    open_prs = api(f"repos/{repo}/pulls?state=open&per_page=100", paginate=True)

    def files_for(n):
        return api(f"repos/{repo}/pulls/{n}/files?per_page=100", paginate=True)

    message = cap_decision(pr, open_prs, files_for, exempt=False)
    if message is None:
        out(f"#{number}: within the cap or exempt")
        return None
    out(f"{'Would close' if dry_run else 'Closing'} #{number} ({pr['user']['login']}): {message}")
    if not dry_run:
        close_pr(repo, number, message, api)
    return number


def run_autoclose(repo, dry_run, now=None, api=gh_api, out=print):
    now = now or datetime.now(timezone.utc)
    open_prs = api(f"repos/{repo}/pulls?state=open&per_page=100", paginate=True)
    roles = Roles(repo, api)
    closed, failed = [], 0
    for pr in sorted(open_prs, key=lambda p: p["number"]):
        if not autoclose_candidate(pr) or roles.exempt(pr["user"]):
            continue
        number = pr["number"]
        timeline = api(f"repos/{repo}/issues/{number}/timeline?per_page=100", paginate=True)
        hit = stale_label(pr, timeline, now)
        if hit is None:
            continue
        files = api(f"repos/{repo}/pulls/{number}/files?per_page=100", paginate=True)
        if is_community(files):
            continue
        label, age = hit
        hours = int(age.total_seconds() // 3600)
        line = f"#{number} ({pr['user']['login']}) [{label} for {hours}h, no push since]: {pr.get('title', '')}"
        if dry_run:
            out(f"Would close {line}")
            closed.append(number)
            continue
        try:
            close_pr(repo, number, STALE_LABELS[label], api)
            out(f"Closed {line}")
            closed.append(number)
        except ApiError as err:
            failed += 1
            out(f"Could not close #{number}: {err}")
    out(f"{'Would close' if dry_run else 'Closed'} {len(closed)} PR(s)")
    return closed, failed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cap")
    c.add_argument("--repo", required=True)
    c.add_argument("--pr", type=int, required=True)
    c.add_argument("--dry-run", action="store_true")
    a = sub.add_parser("autoclose")
    a.add_argument("--repo", required=True)
    a.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "cap":
        run_cap(args.repo, args.pr, args.dry_run)
        return 0
    _, failed = run_autoclose(args.repo, args.dry_run)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
