"""Hide likely download-and-execute spam on issue and PR conversations.

Read GitHub data as text only. Never fetch comment URLs, evaluate expressions,
interpolate comments into commands or put their contents in runner logs.
Manual runs list recent matches for review and never change a comment.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import unicodedata

FETCH = r"\b(?:irm|iwr|invoke-restmethod|invoke-webrequest|downloadstring)\b"
EXEC = r"\b(?:iex|invoke-expression)\b"
NESTED = re.compile(EXEC + r"\s*\(?\s*" + FETCH)
PIPE = re.compile(FETCH + r"[^|\n]{0,512}\|\s*" + EXEC)
FORMAT = re.compile(r"\{\d{1,3}\}.{0,512}?\s-f\b")
ENCODED = re.compile(r"\b(?:powershell|pwsh)(?:\.exe)?\b[^\n]{0,512}\s-(?:enc|encodedcommand)\b")
SHELL_PIPE = re.compile(r"\b(?:curl|wget)\b[^|\n]{0,512}\|\s*(?:sudo\s+)?(?:sh|bash|zsh|iex|invoke-expression)\b")
WARNING = re.compile(r"\b(?:malware|phishing|scam|suspicious|do not run|don't run|never run|spam)\b")
PROMPT = re.compile(r"\b(?:paste|run this|open powershell|win\s*\+\s*x)\b")

LOOKUP = """
query($id: ID!) {
  node(id: $id) {
    ... on IssueComment { body isMinimized viewerCanMinimize repository { nameWithOwner } }
  }
}
"""
HIDE = """
mutation($id: ID!) {
  minimizeComment(input: {subjectId: $id, classifier: SPAM}) {
    minimizedComment { isMinimized }
  }
}
"""


def classify(body):
    """Return a decision and a fixed reason, never any submitted text."""
    text = unicodedata.normalize("NFKC", body).casefold()
    download = False
    for line in text.splitlines():
        if NESTED.search(line) or PIPE.search(line):
            download = True
            if line.lstrip().startswith(">"):
                continue
            if FORMAT.search(line) or (re.search(r"https?://", line) and PROMPT.search(text)):
                if WARNING.search(text):
                    return "review", "possible security discussion"
                return "hide", "PowerShell download and execution with obfuscation or paste instructions"
    if download:
        return "review", "PowerShell download and execution"
    if ENCODED.search(text) or SHELL_PIPE.search(text):
        return "review", "encoded command or installer pipeline"
    if PROMPT.search(text) and re.search(r"https?://[^\s]+?\.(?:exe|ps1|bat|cmd|msi)\b", text):
        return "review", "instructions with an executable link"
    return "allow", "no match"


def api(endpoint, **payload):
    args = ["gh", "api", endpoint]
    if payload:
        args.extend(["--input", "-"])
    result = subprocess.run(args, input=json.dumps(payload) if payload else None,
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    if result.returncode:
        raise RuntimeError("GitHub API request failed")
    data = json.loads(result.stdout)
    if isinstance(data, dict) and data.get("errors"):
        raise RuntimeError("GitHub GraphQL request failed")
    return data


def moderate(repo, comment, report_only):
    action, reason = classify(comment["body"])
    if action != "hide" or report_only:
        return ("review" if action == "hide" else action), reason

    # The event may have waited in the Actions queue through an edit or deletion.
    variables = {"id": comment["node_id"]}
    live = api("graphql", query=LOOKUP, variables=variables)["data"]["node"]
    if not live or live["isMinimized"] or live["body"] != comment["body"]:
        return "skip", "removed, already hidden or edited"
    if live["repository"]["nameWithOwner"].casefold() != repo.casefold():
        raise RuntimeError("Comment belongs to a different repository")
    if not live["viewerCanMinimize"]:
        raise RuntimeError("Workflow token cannot minimize this comment")
    result = api("graphql", query=HIDE, variables=variables)["data"]["minimizeComment"]
    if not result["minimizedComment"]["isMinimized"]:
        raise RuntimeError("GitHub did not minimize the comment")
    return "hidden", reason


def recent(repo, pages):
    if not 1 <= pages <= 20:
        raise ValueError("Choose between 1 and 20 pages")
    for page in range(1, pages + 1):
        batch = api(f"repos/{repo}/issues/comments?sort=updated&direction=desc&per_page=100&page={page}")
        yield from batch
        if len(batch) < 100:
            break


def run(repo, event_name, event, summary):
    if event_name == "workflow_dispatch":
        comments = recent(repo, int(event["inputs"]["pages"]))
    elif event_name == "issue_comment" and event["action"] in ("created", "edited"):
        comments = [event["comment"]]
    else:
        raise ValueError("Unexpected event")

    checked = 0
    for comment in comments:
        checked += 1
        action, reason = moderate(repo, comment, report_only=event_name == "workflow_dispatch")
        if action != "allow":
            # html_url is GitHub's own permalink, never a link extracted from the body.
            url = comment["html_url"]
            print(f"- {action} · {url} · {reason}", file=summary)
            if action == "review":
                print(f"::warning::Review {url} ({reason})")
    print(f"Checked {checked} comment(s).", file=summary)


if __name__ == "__main__":
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as output:
        run(os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_EVENT_NAME"],
            json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8")), output)
