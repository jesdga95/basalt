"""Issue form and lifecycle checks against the repository forms and an in-memory GitHub API."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import issue_templates as policy  # noqa: E402

FORMS = policy.load_forms()
REPO = "org/project"
PATH = f"repos/{REPO}/issues/7"


def report(file):
    _, fields, _ = FORMS[file]
    sections = []
    for label, (kind, options) in fields.items():
        answer = "### Details\n\nExample"
        if kind == "dropdown":
            answer = options[0]
        if kind == "checks":
            answer = "\n".join(f"- [x] {option}" for option in options)
        sections.append(f"### {label}\n\n{answer}")
    return "\n\n".join(sections)


@pytest.mark.parametrize("file", FORMS)
def test_forms(file):
    body = report(file)
    assert policy.valid(body.replace("\n", "\r\n"), FORMS)
    assert not policy.valid(body.replace("[x]", "[ ]", 1), FORMS)
    assert not policy.valid(body.replace("### Details\n\nExample", "_No response_", 1), FORMS)
    for label, (kind, options) in FORMS[file][1].items():
        assert not policy.valid(body.replace(f"### {label}", "### Missing"), FORMS)
        if kind == "dropdown":
            assert not policy.valid(body.replace(f"### {label}\n\n{options[0]}", f"### {label}\n\nInvalid"), FORMS)


def test_optional_heading_ends_empty_answer():
    body = report("05-feature.yml").replace("### Details\n\nExample", "### Alternatives\n\nExample", 1)
    assert not policy.valid(body, FORMS)
    assert not policy.valid(None, FORMS)


class Github:
    def __init__(self):
        self.issue = dict(state="open", labels=[], body="free text", user={"login": "author"})
        self.comments = []
        self.role = "read"
        self.label = False
        self.now = datetime.now(timezone.utc)
        self.writes = []

    def run(self, sweep=False):
        policy.check(REPO, 7, FORMS, policy.Roles(REPO, self), self, sweep)

    def __call__(self, path, method="GET", fields=None, paginate=False):
        if method != "GET":
            self.writes.append((path, method, fields))
        if path == f"repos/{REPO}/collaborators/author/permission":
            return {"role_name": self.role}
        if path == f"repos/{REPO}/labels/needs-template":
            if not self.label:
                raise policy.ApiError(404, "missing label")
            return {}
        if path == f"repos/{REPO}/labels" and method == "POST":
            assert fields["name"] == policy.LABEL
            self.label = True
        elif path == PATH and method == "GET":
            return self.issue.copy()
        elif path == PATH and method == "PATCH":
            self.issue.update(fields, closed_by={"login": policy.BOT}, closed_at=self.now.isoformat())
            return self.issue.copy()
        elif path == PATH + "/labels" and method == "POST":
            self.issue["labels"].append(fields["labels[]"])
        elif path == PATH + "/labels/needs-template" and method == "DELETE":
            self.issue["labels"].remove(policy.LABEL)
        elif path == PATH + "/comments?per_page=100" and paginate:
            return self.comments
        elif path == PATH + "/comments" and method == "POST":
            self.comments.append(dict(id=1, user={"login": policy.BOT}, created_at=self.now.isoformat(), **fields))
        elif path == f"repos/{REPO}/issues/comments/1" and method == "PATCH":
            self.comments[0].update(fields)
        else:
            raise AssertionError((path, method, fields))


@pytest.mark.parametrize("role", ["write", "maintain", "admin"])
def test_exempt(role):
    gh = Github()
    gh.role = role
    gh.run()
    assert not gh.writes


def test_warning_expiry_and_recovery():
    gh = Github()
    gh.run()
    gh.run()
    assert gh.issue["labels"] == ["needs-template"]
    assert len(gh.comments) == 1
    notice = gh.comments[0]
    assert len(FORMS) == 5 and all(f"?template={file}" in notice["body"] for file in FORMS)
    notice["created_at"] = (gh.now - timedelta(hours=23, minutes=59)).isoformat()
    gh.run(sweep=True)
    assert gh.issue["state"] == "open"
    notice["created_at"] = (gh.now - timedelta(hours=24)).isoformat()
    gh.run(sweep=True)
    assert gh.issue["state"] == "closed"
    gh.issue["body"] = report("05-feature.yml")
    gh.run()
    assert gh.issue["state"] == "open" and not gh.issue["labels"]


def test_early_fix_and_new_warning():
    gh = Github()
    gh.run()
    gh.issue["body"] = report("01-bug.yml")
    gh.run()
    assert not gh.issue["labels"]
    gh.issue["body"] = ""
    gh.run()
    assert len(gh.comments) == 2


@pytest.mark.parametrize("actor", ["maintainer", policy.BOT])
def test_unrelated_close(actor):
    gh = Github()
    gh.run()
    gh.issue.update(state="closed", closed_by={"login": actor}, closed_at=gh.now.isoformat(),
                    body=report("02-setup.yml"))
    gh.comments.append(dict(user={"login": "author"}, body=f"{policy.MARK}\n<!-- closed {gh.issue['closed_at']} -->"))
    gh.writes.clear()
    gh.run()
    assert not gh.writes


def test_sweep_ignores_untagged_and_pull_requests():
    gh = Github()
    gh.run(sweep=True)
    gh.issue.update(pull_request={}, labels=[policy.LABEL])
    gh.run(sweep=True)
    assert not gh.writes


@pytest.mark.parametrize("empty", ["<!-- answer -->", "```text\n\n```"])
def test_empty_markup(empty):
    assert not policy.valid(report("01-bug.yml").replace("### Details\n\nExample", empty, 1), FORMS)


def test_permission_failure_does_not_warn():
    gh = Github()
    def unavailable(path, **kwargs):
        if path.endswith("/permission"):
            raise policy.ApiError(403, "permission unavailable")
        return gh(path, **kwargs)

    with pytest.raises(policy.ApiError):
        policy.check(REPO, 7, FORMS, policy.Roles(REPO, unavailable), gh)
    assert not gh.writes
