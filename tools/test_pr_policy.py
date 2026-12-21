"""Tests of the PR cap and the stale-label auto-close on fixtures (no network).

    python3 -m pytest tools/test_pr_policy.py
"""
import sys
import unittest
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


class FakeApi:
    """Serves fixtures by path and records writes."""

    def __init__(self, prs, timelines=None, files=None):
        self.prs = {p["number"]: p for p in prs}
        self.timelines = timelines or {}
        self.files = files or {}
        self.writes = []

    def __call__(self, path, method="GET", fields=None, paginate=False):
        if method != "GET":
            self.writes.append((method, path, fields))
            return {}
        path = path.split("?")[0]
        parts = path.split("/")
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
        self.assertIsNone(pp.cap_decision(new, self.others(4) + [new], CODE))

    def test_at_cap_closes_new_pr(self):
        new = pr(1)
        msg = pp.cap_decision(new, self.others(5) + [new], CODE)
        self.assertEqual(msg, "Closing automatically: you have 5 open pull requests and the limit is 5 per author. "
                              "Once some of them are merged or closed, reopen this one or open it again.")
        self.assertNotIn("**", msg)

    def test_other_authors_do_not_count(self):
        new = pr(1)
        self.assertIsNone(pp.cap_decision(new, self.others(9, "bob") + self.others(4) + [new], CODE))

    def test_drafts_count(self):
        new = pr(1)
        drafts = [dict(p, draft=True) for p in self.others(5)]
        self.assertIsNotNone(pp.cap_decision(new, drafts + [new], CODE))

    def test_exempt_authors(self):
        for login in ("jesdga95", "giveen", "florian862-art", "7catdev", "dependabot[bot]"):
            new = pr(1, login)
            self.assertIsNone(pp.cap_decision(new, self.others(8, login) + [new], CODE), login)
        new = pr(1, "some-app", user_type="Bot")
        self.assertIsNone(pp.cap_decision(new, self.others(8, "some-app") + [new], CODE))

    def test_community_pr_exempt(self):
        new = pr(1)
        self.assertIsNone(pp.cap_decision(new, self.others(7) + [new], COMMUNITY))
        mixed = COMMUNITY + CODE
        self.assertIsNotNone(pp.cap_decision(new, self.others(7) + [new], mixed))
        moved_out = [{"filename": "docs/community/x.md", "previous_filename": "README.md", "status": "renamed"}]
        self.assertIsNotNone(pp.cap_decision(new, self.others(7) + [new], moved_out))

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
        self.assertFalse(pp.autoclose_candidate(pr(1, "giveen", labels=["rebase-needed"])))
        self.assertFalse(pp.autoclose_candidate(pr(1, "x", labels=["rebase-needed"], user_type="Bot")))


class AutocloseRunTest(unittest.TestCase):
    def setUp(self):
        self.prs = [
            pr(1, labels=["rebase-needed"]),                      # closes
            pr(2, labels=["needs-evidence"]),                     # closes
            pr(3, labels=["rebase-needed"]),                      # pushed since: stays
            pr(4, labels=["rebase-needed"]),                      # community-only: stays
            pr(5, labels=["rebase-needed", "keep-open"]),         # kept
            pr(6, "jesdga95", labels=["needs-evidence"]),         # owner
            pr(7),                                                # no label
        ]
        old = [labeled("rebase-needed", 100)]
        self.api = FakeApi(self.prs, timelines={
            1: old, 2: [labeled("needs-evidence", 80)], 3: old + [committed(5)], 4: old, 5: old,
            6: [labeled("needs-evidence", 100)],
        }, files={4: COMMUNITY})

    def test_dry_run(self):
        lines = []
        closed, failed = pp.run_autoclose("o/r", True, now=NOW, api=self.api, out=lines.append)
        self.assertEqual((closed, failed), ([1, 2], 0))
        self.assertEqual(self.api.writes, [])
        self.assertTrue(lines[0].startswith("Would close #1 (alice) [rebase-needed for 100h"))

    def test_live_posts_matching_message(self):
        closed, _ = pp.run_autoclose("o/r", False, now=NOW, api=self.api, out=lambda s: None)
        self.assertEqual(closed, [1, 2])
        comments = [w[2]["body"] for w in self.api.writes if w[1].endswith("/comments")]
        self.assertEqual(comments, [pp.STALE_LABELS["rebase-needed"], pp.STALE_LABELS["needs-evidence"]])
        self.assertIn("this has needed a rebase on main for 3 days", comments[0])
        self.assertIn("(see CONTRIBUTING.md)", comments[1])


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
