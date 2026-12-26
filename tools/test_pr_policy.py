"""Tests of the PR cap and the stale-label auto-close on fixtures (no network).

    python3 -m pytest tools/test_pr_policy.py
"""
import subprocess
import sys
import unittest
from unittest import mock
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pr_policy as pp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
CODE = [{"filename": "src/engine.cpp", "status": "modified"}]
COMMUNITY = [{"filename": "docs/community/runs/rtx-5090/0123456789ab.json", "status": "added"}]


def iso(hours_ago):
    return (NOW - timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


def pr(number, login="alice", labels=(), state="open", user_type="User", title="change"):
    return {"number": number, "state": state, "title": title, "user": {"login": login, "type": user_type},
            "labels": [{"name": l} for l in labels]}


def labeled(name, hours_ago):
    return {"event": "labeled", "created_at": iso(hours_ago), "label": {"name": name}}


def committed(hours_ago):
    return {"event": "committed", "sha": "abc", "committer": {"date": iso(hours_ago)}}


# The role_name GitHub reports per login; an int is the HTTP status of a failed lookup. Unlisted logins get 404.
ROLES = {"owner1": "admin", "maint1": "maintain", "writer1": "write", "reader1": "read", "triager1": "triage",
         "broken1": 500}


class FakeApi:
    """Serves fixtures by path, records writes and counts permission lookups."""

    def __init__(self, prs, timelines=None, files=None, roles=None):
        self.prs = {p["number"]: p for p in prs}
        self.timelines = timelines or {}
        self.files = files or {}
        self.roles = ROLES if roles is None else roles
        self.writes = []
        self.lookups = []

    def __call__(self, path, method="GET", fields=None, paginate=False):
        if method != "GET":
            self.writes.append((method, path, fields))
            return {}
        path = path.split("?")[0]
        parts = path.split("/")
        if parts[-1] == "permission":
            login = parts[-2]
            self.lookups.append(login)
            role = self.roles.get(login, 404)
            if isinstance(role, int):
                raise pp.ApiError(role, f"GET {path}: HTTP {role}")
            return {"permission": {"maintain": "write", "triage": "read"}.get(role, role), "role_name": role,
                    "user": {"login": login}}
        if path.endswith("/pulls"):
            return [p for p in self.prs.values() if p["state"] == "open"]
        if parts[-1] == "timeline":
            return self.timelines.get(int(parts[-2]), [])
        if parts[-1] == "files":
            return self.files.get(int(parts[-2]), CODE)
        return self.prs[int(parts[-1])]


class CapTest(unittest.TestCase):
    def others(self, n, login="alice"):
        return [pr(100 + i, login) for i in range(n)]

    def test_under_cap_stays_open(self):
        new = pr(1)
        self.assertIsNone(pp.cap_decision(new, self.others(4) + [new], lambda n: CODE, False))

    def test_at_cap_closes_new_pr(self):
        new = pr(1)
        msg = pp.cap_decision(new, self.others(5) + [new], lambda n: CODE, False)
        self.assertEqual(msg, "Closing automatically: you have 5 open pull requests and the limit is 5 per author. "
                              "Once some of them are merged or closed, reopen this one or open it again.")
        self.assertNotIn("**", msg)

    def test_other_authors_do_not_count(self):
        new = pr(1)
        self.assertIsNone(pp.cap_decision(new, self.others(9, "bob") + self.others(4) + [new], lambda n: CODE, False))

    def test_drafts_count(self):
        new = pr(1)
        drafts = [dict(p, draft=True) for p in self.others(5)]
        self.assertIsNotNone(pp.cap_decision(new, drafts + [new], lambda n: CODE, False))

    def test_exempt_author_stays_open(self):
        new = pr(1)
        self.assertIsNone(pp.cap_decision(new, self.others(8) + [new], lambda n: CODE, True))

    def run_cap_for(self, login, user_type="User"):
        api = FakeApi(self.others(8, login) + [pr(1, login, user_type=user_type)])
        return pp.run_cap("o/r", 1, dry_run=False, api=api, out=lambda s: None), api

    def test_write_roles_exempt(self):
        for login in ("owner1", "maint1", "writer1"):
            closed, api = self.run_cap_for(login)
            self.assertIsNone(closed, login)
            self.assertEqual(api.writes, [], login)

    def test_read_triage_and_outsiders_capped(self):
        for login in ("reader1", "triager1", "stranger"):   # stranger: 404, not a collaborator
            closed, api = self.run_cap_for(login)
            self.assertEqual(closed, 1, login)
            self.assertEqual(api.lookups, [login])

    def test_bots_exempt_without_lookup(self):
        for login, user_type in (("dependabot[bot]", "Bot"), ("some-app", "Bot"), ("renovate[bot]", "User")):
            closed, api = self.run_cap_for(login, user_type)
            self.assertIsNone(closed, login)
            self.assertEqual(api.lookups, [], login)

    def test_lookup_error_fails_without_closing(self):
        api = FakeApi(self.others(8, "broken1") + [pr(1, "broken1")])
        with self.assertRaises(pp.ApiError) as cm:
            pp.run_cap("o/r", 1, dry_run=False, api=api, out=lambda s: None)
        self.assertEqual(cm.exception.status, 500)
        self.assertEqual(api.writes, [])

    def test_community_pr_exempt(self):
        new = pr(1)
        self.assertIsNone(pp.cap_decision(new, self.others(7) + [new], lambda n: COMMUNITY, False))
        mixed = COMMUNITY + CODE
        self.assertIsNotNone(pp.cap_decision(new, self.others(7) + [new], lambda n: mixed, False))
        moved_out = [{"filename": "docs/community/x.md", "previous_filename": "README.md", "status": "renamed"}]
        self.assertIsNotNone(pp.cap_decision(new, self.others(7) + [new], lambda n: moved_out, False))

    def test_existing_benchmark_does_not_take_a_slot(self):
        api = FakeApi(self.others(5) + [pr(1)], files={100: COMMUNITY})
        self.assertIsNone(pp.run_cap("o/r", 1, dry_run=False, api=api, out=lambda s: None))
        self.assertEqual(api.writes, [])

    def test_sixth_code_pr_counts_mixed_draft_but_not_benchmark(self):
        prs = self.others(6) + [pr(1)]
        prs[1]["draft"] = True
        api = FakeApi(prs, files={100: COMMUNITY, 101: COMMUNITY + CODE})
        self.assertEqual(pp.run_cap("o/r", 1, dry_run=False, api=api, out=lambda s: None), 1)
        self.assertIn("you have 5 open pull requests", api.writes[0][2]["body"])

    def test_run_cap_closes_only_the_event_pr(self):
        prs = self.others(6) + [pr(1)]
        api = FakeApi(prs)
        self.assertEqual(pp.run_cap("o/r", 1, dry_run=False, api=api, out=lambda s: None), 1)
        self.assertEqual([w[1] for w in api.writes], ["repos/o/r/issues/1/comments", "repos/o/r/pulls/1"])
        self.assertEqual(api.writes[1][2], {"state": "closed"})

    def test_run_cap_dry_run_writes_nothing(self):
        api = FakeApi(self.others(6) + [pr(1)])
        self.assertEqual(pp.run_cap("o/r", 1, dry_run=True, api=api, out=lambda s: None), 1)
        self.assertEqual(api.writes, [])

    def test_run_cap_skips_closed_pr(self):
        api = FakeApi(self.others(6) + [pr(1, state="closed")])
        self.assertIsNone(pp.run_cap("o/r", 1, dry_run=False, api=api, out=lambda s: None))
        self.assertEqual(api.writes, [])


class StaleTest(unittest.TestCase):
    def test_label_held_72h_without_push(self):
        p = pr(1, labels=["rebase-needed"])
        tl = [committed(200), labeled("rebase-needed", 73)]
        self.assertEqual(pp.stale_label(p, tl, NOW)[0], "rebase-needed")

    def test_under_72h(self):
        p = pr(1, labels=["needs-evidence"])
        self.assertIsNone(pp.stale_label(p, [committed(200), labeled("needs-evidence", 71)], NOW))

    def test_exactly_72h_closes(self):
        p = pr(1, labels=["needs-evidence"])
        self.assertEqual(pp.stale_label(p, [labeled("needs-evidence", 72)], NOW)[0], "needs-evidence")

    def test_push_after_label_keeps_open(self):
        p = pr(1, labels=["rebase-needed"])
        self.assertIsNone(pp.stale_label(p, [labeled("rebase-needed", 100), committed(90)], NOW))
        force = {"event": "head_ref_force_pushed", "created_at": iso(90)}
        self.assertIsNone(pp.stale_label(p, [labeled("rebase-needed", 100), force], NOW))

    def test_reopen_restarts_the_clock(self):
        p = pr(1, labels=["needs-evidence"])
        reopen = {"event": "reopened", "created_at": iso(10)}
        self.assertIsNone(pp.stale_label(p, [labeled("needs-evidence", 100), reopen], NOW))

    def test_relabel_uses_latest_label_event(self):
        p = pr(1, labels=["rebase-needed"])
        tl = [labeled("rebase-needed", 300), committed(200), {"event": "unlabeled", "created_at": iso(150),
              "label": {"name": "rebase-needed"}}, labeled("rebase-needed", 20)]
        self.assertIsNone(pp.stale_label(p, tl, NOW))
        tl[-1] = labeled("rebase-needed", 80)
        self.assertEqual(pp.stale_label(p, tl, NOW)[0], "rebase-needed")

    def test_label_no_longer_present(self):
        self.assertIsNone(pp.stale_label(pr(1), [labeled("rebase-needed", 100)], NOW))

    def test_other_label_events_ignored(self):
        p = pr(1, labels=["rebase-needed"])
        self.assertIsNone(pp.stale_label(p, [labeled("rebase-needed", 10), labeled("needs-evidence", 100)], NOW))

    def test_candidate_exemptions(self):
        self.assertTrue(pp.autoclose_candidate(pr(1, labels=["rebase-needed"])))
        self.assertFalse(pp.autoclose_candidate(pr(1)))
        self.assertFalse(pp.autoclose_candidate(pr(1, labels=["rebase-needed", "parked"])))
        self.assertFalse(pp.autoclose_candidate(pr(1, labels=["needs-evidence", "keep-open"])))
        self.assertFalse(pp.autoclose_candidate(pr(1, "x", labels=["rebase-needed"], user_type="Bot")))


class AutocloseRunTest(unittest.TestCase):
    def setUp(self):
        self.prs = [
            pr(1, labels=["rebase-needed"]),                      # closes
            pr(2, labels=["needs-evidence"]),                     # closes
            pr(3, labels=["rebase-needed"]),                      # pushed since: stays
            pr(4, labels=["rebase-needed"]),                      # community-only: stays
            pr(5, labels=["rebase-needed", "keep-open"]),         # kept
            pr(6, "owner1", labels=["needs-evidence"]),           # admin
            pr(7),                                                # no label
            pr(8, "writer1", labels=["rebase-needed"]),           # write
            pr(9, "writer1", labels=["needs-evidence"]),          # write, second PR: cached
            pr(10, "reader1", labels=["rebase-needed"]),          # read: closes
            pr(11, "triager1", labels=["needs-evidence"]),        # triage: closes
            pr(12, "maint1", labels=["rebase-needed"]),           # maintain
        ]
        old = [labeled("rebase-needed", 100)]
        self.api = FakeApi(self.prs, timelines={
            1: old, 2: [labeled("needs-evidence", 80)], 3: old + [committed(5)], 4: old, 5: old,
            6: [labeled("needs-evidence", 100)], 8: old, 9: [labeled("needs-evidence", 100)], 10: old,
            11: [labeled("needs-evidence", 100)], 12: old,
        }, files={4: COMMUNITY})

    def test_dry_run(self):
        lines = []
        closed, failed = pp.run_autoclose("o/r", True, now=NOW, api=self.api, out=lines.append)
        self.assertEqual((closed, failed), ([1, 2, 10, 11], 0))
        self.assertEqual(self.api.writes, [])
        self.assertTrue(lines[0].startswith("Would close #1 (alice) [rebase-needed for 100h"))

    def test_live_posts_matching_message(self):
        closed, _ = pp.run_autoclose("o/r", False, now=NOW, api=self.api, out=lambda s: None)
        self.assertEqual(closed, [1, 2, 10, 11])
        comments = [w[2]["body"] for w in self.api.writes if w[1].endswith("/comments")]
        self.assertEqual(comments, [pp.STALE_LABELS["rebase-needed"], pp.STALE_LABELS["needs-evidence"]] * 2)
        self.assertIn("this has needed a rebase on main for 3 days", comments[0])
        self.assertIn("(see CONTRIBUTING.md)", comments[1])

    def test_one_lookup_per_author(self):
        pp.run_autoclose("o/r", True, now=NOW, api=self.api, out=lambda s: None)
        # PRs 5 (keep-open) and 7 (no stale label) are skipped before any lookup; alice and writer1 have two PRs each.
        self.assertEqual(self.api.lookups, ["alice", "owner1", "writer1", "reader1", "triager1", "maint1"])

    def test_lookup_error_stops_the_run_before_that_pr(self):
        self.api.roles = dict(ROLES, reader1=500)
        with self.assertRaises(pp.ApiError):
            pp.run_autoclose("o/r", False, now=NOW, api=self.api, out=lambda s: None)
        closed = [w[1] for w in self.api.writes if w[0] == "PATCH"]
        self.assertEqual(closed, ["repos/o/r/pulls/1", "repos/o/r/pulls/2"])   # PRs before #10 only


class GhApiTest(unittest.TestCase):
    def fake_run(self, returncode, stdout="", stderr=""):
        return lambda cmd, **kw: subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

    def test_status_parsed_from_gh_error(self):
        with mock.patch.object(pp.subprocess, "run", self.fake_run(1, stderr="gh: x is not a user (HTTP 404)\n")):
            with self.assertRaises(pp.ApiError) as cm:
                pp.gh_api("repos/o/r/collaborators/x/permission")
        self.assertEqual(cm.exception.status, 404)

    def test_error_without_status(self):
        with mock.patch.object(pp.subprocess, "run", self.fake_run(1, stderr="error connecting to api.github.com\n")):
            with self.assertRaises(pp.ApiError) as cm:
                pp.gh_api("repos/o/r/collaborators/x/permission")
        self.assertIsNone(cm.exception.status)
        with mock.patch.object(pp.subprocess, "run", self.fake_run(1, stderr="error connecting\n")):
            with self.assertRaises(pp.ApiError):
                pp.Roles("o/r", pp.gh_api).role("x")

    def test_success(self):
        body = '{"permission": "write", "role_name": "maintain"}'
        with mock.patch.object(pp.subprocess, "run", self.fake_run(0, stdout=body)):
            self.assertEqual(pp.Roles("o/r", pp.gh_api).role("x"), "maintain")


class WorkflowTest(unittest.TestCase):
    def test_cap_workflow_never_runs_pr_code(self):
        t = (ROOT / ".github/workflows/pr-cap.yml").read_text()
        self.assertIn("pull_request_target", t)
        self.assertIn("ref: ${{ github.event.pull_request.base.sha }}", t)
        self.assertIn("persist-credentials: false", t)
        self.assertNotIn("head.sha", t)
        self.assertNotIn("head.ref", t)
        self.assertIn("permissions: {}", t)

    def test_autoclose_workflow_has_dry_run(self):
        t = (ROOT / ".github/workflows/pr-autoclose.yml").read_text()
        self.assertIn("schedule:", t)
        self.assertIn("dry_run:", t)
        self.assertIn("tools/pr_policy.py autoclose", t)


if __name__ == "__main__":
    unittest.main()
