"""Tests of the community sync: the snapshot it builds, the R2 REST client against a fake server, and the workflow's
structure.

    python3 tools/test_community_sync.py
"""
import io
import json
import os
import re
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_benchmarks as cb  # noqa: E402
import community_sync as cs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TOKEN = "r2-SECRET-456"
PRESET = "basalt-bench --community"
ENV = {"CLOUDFLARE_R2_TOKEN": TOKEN, "CLOUDFLARE_ACCOUNT_ID": "a"}


def real_runs():
    problems, runs = cb.check_dir(str(ROOT / "docs" / "community"))
    assert problems == [], problems
    return runs


class FakeR2:
    def __init__(self):
        self.objects = {}

    def put(self, bucket, key, body, content_type="application/json; charset=utf-8"):
        self.objects[(bucket, key)] = body


class Rows(unittest.TestCase):
    def test_run_rows_are_the_files(self):
        runs = real_runs()
        out = cs.run_rows(runs)
        self.assertEqual(len(out), len(runs))
        for (rel, row), (i, model, data) in zip(runs, out):
            self.assertEqual((i, model, json.loads(data)), (cb.row_id(row), row["model"], cs.stored_row(row)))
            self.assertNotIn("\n", data)

    def test_unknown_quant_is_stored_capitalised(self):
        self.assertEqual(cs.stored_row({"model": "m", "quant": "unknown"})["quant"], "Unknown")
        row = {"model": "m", "quant": "NVFP4"}
        self.assertIs(cs.stored_row(row), row)

    def test_run_rows_rejects_nonfinite(self):
        with self.assertRaises(ValueError):
            cs.run_rows([("runs/m/0123456789ab.json", {"model": "m", "decode_tps": float("inf")})])
        with self.assertRaises(ValueError):
            cs.run_rows([("runs/m/0123456789ab.json", {"model": "m", "decode_tps": float("nan")})])


class Snapshot(unittest.TestCase):
    def test_ordered_by_date_then_id(self):
        rows = [("b", "m", '{"date":"2026-02-01"}'), ("c", "m", '{"date":"2026-01-01"}'), ("a", "m", '{"date":"2026-02-01"}'),
                ("d", "m", '{}')]
        self.assertEqual(json.loads(cs.snapshot(PRESET, rows)),
                         {"preset": PRESET, "runs": [{}, {"date": "2026-01-01"}, {"date": "2026-02-01"}, {"date": "2026-02-01"}]})
        self.assertEqual(cs.snapshot(PRESET, []), b'{"preset":"basalt-bench --community","runs":[]}')

    def test_the_real_runs_each_once_unchanged(self):
        runs = real_runs()
        snap = json.loads(cs.snapshot(PRESET, cs.run_rows(runs)))
        self.assertEqual(snap["preset"], PRESET)
        key = lambda r: json.dumps(r, sort_keys=True)  # noqa: E731
        self.assertEqual(sorted(map(key, snap["runs"])), sorted(key(cs.stored_row(r)) for _, r in runs))
        dates = [r.get("date") or "" for r in snap["runs"]]
        self.assertEqual(dates, sorted(dates))

    def test_sync_writes_the_one_object(self):
        r2 = FakeR2()
        rows = cs.run_rows(real_runs())
        cs.sync(r2, PRESET, rows, log=lambda m: None)
        self.assertEqual(r2.objects, {(cs.SNAPSHOT_BUCKET, cs.SNAPSHOT_KEY): cs.snapshot(PRESET, rows)})


class Client(unittest.TestCase):
    def client(self, answers):
        calls = []

        def opener(req, timeout=None):
            calls.append(req)
            a = answers.pop(0)
            if isinstance(a, Exception):
                raise a
            return io.BytesIO(json.dumps(a).encode())
        return cs.R2("acct", TOKEN, opener=opener, sleep=lambda s: None), calls

    @staticmethod
    def http(code, body):
        return urllib.error.HTTPError("https://api.cloudflare.com/x", code, "x", {}, io.BytesIO(json.dumps(body).encode()))

    def test_request_shape(self):
        r2, calls = self.client([{"success": True, "result": {}}])
        r2.put("b", "runs.json", b"{}")
        self.assertEqual(calls[0].full_url, "https://api.cloudflare.com/client/v4/accounts/acct/r2/buckets/b/objects/runs.json")
        self.assertEqual(calls[0].get_method(), "PUT")
        self.assertEqual(calls[0].get_header("Authorization"), "Bearer " + TOKEN)
        self.assertEqual(calls[0].get_header("Content-type"), "application/json; charset=utf-8")
        self.assertEqual(calls[0].data, b"{}")

    def test_retries_rate_limits_and_server_errors(self):
        r2, calls = self.client([self.http(429, {}), self.http(503, {}), urllib.error.URLError("reset"), {"success": True}])
        r2.put("b", "k", b"{}")
        self.assertEqual(len(calls), 4)

    def test_failures_are_loud_and_never_hold_the_token(self):
        for answers in ([self.http(400, {"errors": [{"message": "bad"}]})],
                        [self.http(403, {"errors": [{"code": 10000, "message": "Authentication error"}]})],
                        [{"success": False, "errors": [{"message": "nope"}]}],
                        [self.http(500, {})] * 5, [urllib.error.URLError("down")] * 5):
            r2, _ = self.client(list(answers))
            with self.assertRaises(RuntimeError) as cm:
                r2.put("b", "k", b"{}")
            self.assertNotIn(TOKEN, str(cm.exception))
        r2, _ = self.client([self.http(403, {"errors": [{"message": "no R2 permission"}]})])
        with self.assertRaises(RuntimeError) as cm:
            r2.put("b", "k", b"{}")
        self.assertIn("R2 answered HTTP 403: no R2 permission", str(cm.exception))


class Main(unittest.TestCase):
    def test_missing_settings_fail_by_name(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("builtins.print") as pr:
            self.assertEqual(cs.main(["x"]), 2)
        out = " ".join(str(c.args[0]) for c in pr.call_args_list)
        for name in cs.ENV:
            self.assertIn(name, out)
        with mock.patch.dict(os.environ, {**ENV, "CLOUDFLARE_ACCOUNT_ID": ""}, clear=True), mock.patch("builtins.print") as pr:
            self.assertEqual(cs.main(["x"]), 2)
        out = " ".join(str(c.args[0]) for c in pr.call_args_list)
        self.assertIn("CLOUDFLARE_ACCOUNT_ID", out)
        self.assertNotIn(TOKEN, out)

    def test_invalid_run_files_stop_before_any_call(self):
        with mock.patch.dict(os.environ, ENV, clear=True), mock.patch("builtins.print"), \
                mock.patch.object(cs, "R2", side_effect=AssertionError("called")):
            self.assertEqual(cs.main(["x", str(ROOT / "docs" / "nonexistent")]), 1)

    def test_the_token_never_reaches_the_output(self):
        err = urllib.error.HTTPError("https://x", 401, "x", {"Authorization": "Bearer " + TOKEN}, io.BytesIO(b'{"errors":[{"message":"denied"}]}'))
        with mock.patch.dict(os.environ, ENV, clear=True), mock.patch("builtins.print") as pr, \
                mock.patch("urllib.request.urlopen", side_effect=err):
            self.assertEqual(cs.main(["x", str(ROOT / "docs" / "community")]), 1)
        out = " ".join(str(c.args[0]) for c in pr.call_args_list)
        self.assertIn("denied", out)
        self.assertNotIn(TOKEN, out)


class Workflow(unittest.TestCase):
    text = (ROOT / ".github/workflows/community-sync.yml").read_text()

    def test_triggers(self):
        self.assertRegex(self.text, r"push:\s+branches: \[main\]\s+paths:\s+- \"docs/community/runs/\*\*\"\s+- \"docs/community/preset.json\"")
        self.assertIn("workflow_dispatch:", self.text)
        self.assertIn("github.ref == 'refs/heads/main'", self.text)

    def test_the_two_settings_by_their_names(self):
        self.assertIn("CLOUDFLARE_R2_TOKEN: ${{ secrets.CLOUDFLARE_R2_TOKEN }}", self.text)
        self.assertIn("CLOUDFLARE_ACCOUNT_ID: ${{ vars.CLOUDFLARE_ACCOUNT_ID }}", self.text)
        self.assertEqual(self.text.count("secrets."), 1)
        self.assertNotIn("D1", self.text)
        self.assertNotIn("||", self.text)   # no fallback for a missing value
        self.assertNotIn("set -x", self.text)

    def test_runs_one_at_a_time_and_is_pinned(self):
        self.assertRegex(self.text, r"concurrency:\s+group: community-sync\s+cancel-in-progress: false")
        for m in re.finditer(r"uses: (\S+)", self.text):
            self.assertRegex(m.group(1), r"@[0-9a-f]{40}$")
        self.assertIn("contents: read", self.text)
        self.assertIn("python3 tools/community_sync.py docs/community", self.text)


if __name__ == "__main__":
    unittest.main()
