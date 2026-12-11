"""Tests of the community sync: the snapshot it builds, the request signing, the R2 client against a fake server, and the
workflow's structure.

    python3 tools/test_community_sync.py
"""
import datetime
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
KEY_ID = "r2-key-id"
SECRET = "r2-SECRET-456"
PRESET = "basalt-bench --community"
ENV = {"R2_ACCESS_KEY_ID": KEY_ID, "R2_SECRET_ACCESS_KEY": SECRET, "CLOUDFLARE_ACCOUNT_ID": "a"}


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


class Signing(unittest.TestCase):
    def test_the_aws_put_object_example(self):
        # the worked example of a signed PUT in Amazon's S3 Signature Version 4 documentation
        h = cs.sigv4_headers("PUT", "examplebucket.s3.amazonaws.com", "/test%24file.text",
                             {"Date": "Fri, 24 May 2013 00:00:00 GMT", "x-amz-storage-class": "REDUCED_REDUNDANCY"},
                             b"Welcome to Amazon S3.", "AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
                             datetime.datetime(2013, 5, 24, tzinfo=datetime.timezone.utc), region="us-east-1")
        self.assertEqual(h["Authorization"],
                         "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, "
                         "SignedHeaders=date;host;x-amz-content-sha256;x-amz-date;x-amz-storage-class, "
                         "Signature=98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd")
        self.assertEqual(h["x-amz-content-sha256"], "44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072")
        self.assertNotIn("host", h)


class Client(unittest.TestCase):
    NOW = datetime.datetime(2026, 12, 9, 12, 0, tzinfo=datetime.timezone.utc)

    def client(self, answers):
        calls = []

        def opener(req, timeout=None):
            calls.append(req)
            a = answers.pop(0)
            if isinstance(a, Exception):
                raise a
            return io.BytesIO(b"")
        return cs.R2("acct", KEY_ID, SECRET, opener=opener, sleep=lambda s: None, clock=lambda: self.NOW), calls

    @staticmethod
    def http(code, xml=b""):
        return urllib.error.HTTPError("https://acct.r2.cloudflarestorage.com/x", code, "x", {}, io.BytesIO(xml))

    def test_request_shape(self):
        r2, calls = self.client([None])
        r2.put("b", "runs.json", b"{}")
        self.assertEqual(calls[0].full_url, "https://acct.r2.cloudflarestorage.com/b/runs.json")
        self.assertEqual(calls[0].get_method(), "PUT")
        self.assertEqual(calls[0].data, b"{}")
        self.assertEqual(calls[0].get_header("Content-type"), "application/json; charset=utf-8")
        auth = calls[0].get_header("Authorization")
        self.assertTrue(auth.startswith(f"AWS4-HMAC-SHA256 Credential={KEY_ID}/20261209/auto/s3/aws4_request, "
                                        "SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date, Signature="), auth)
        self.assertNotIn(SECRET, auth)

    def test_retries_rate_limits_and_server_errors(self):
        r2, calls = self.client([self.http(429), self.http(503), urllib.error.URLError("reset"), None])
        r2.put("b", "k", b"{}")
        self.assertEqual(len(calls), 4)

    def test_failures_are_loud_and_never_hold_the_secret(self):
        denied = b"<?xml version='1.0'?><Error><Code>AccessDenied</Code><Message>Access Denied</Message></Error>"
        for answers in ([self.http(403, denied)], [self.http(400)], [self.http(500)] * 5, [urllib.error.URLError("down")] * 5):
            r2, _ = self.client(list(answers))
            with self.assertRaises(RuntimeError) as cm:
                r2.put("b", "k", b"{}")
            self.assertNotIn(SECRET, str(cm.exception))
        r2, _ = self.client([self.http(403, denied)])
        with self.assertRaises(RuntimeError) as cm:
            r2.put("b", "k", b"{}")
        self.assertEqual(str(cm.exception), "R2 answered HTTP 403: AccessDenied: Access Denied")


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
        self.assertNotIn(SECRET, out)

    def test_invalid_run_files_stop_before_any_call(self):
        with mock.patch.dict(os.environ, ENV, clear=True), mock.patch("builtins.print"), \
                mock.patch.object(cs, "R2", side_effect=AssertionError("called")):
            self.assertEqual(cs.main(["x", str(ROOT / "docs" / "nonexistent")]), 1)

    def test_the_secret_never_reaches_the_output(self):
        err = urllib.error.HTTPError("https://x", 403, "x", {"Authorization": SECRET}, io.BytesIO(b"<Error><Code>AccessDenied</Code></Error>"))
        with mock.patch.dict(os.environ, ENV, clear=True), mock.patch("builtins.print") as pr, \
                mock.patch("urllib.request.urlopen", side_effect=err):
            self.assertEqual(cs.main(["x", str(ROOT / "docs" / "community")]), 1)
        out = " ".join(str(c.args[0]) for c in pr.call_args_list)
        self.assertIn("AccessDenied", out)
        self.assertNotIn(SECRET, out)


class Workflow(unittest.TestCase):
    text = (ROOT / ".github/workflows/community-sync.yml").read_text()

    def test_triggers(self):
        self.assertRegex(self.text, r"push:\s+branches: \[main\]\s+paths:\s+- \"docs/community/runs/\*\*\"\s+- \"docs/community/preset.json\"")
        self.assertIn("workflow_dispatch:", self.text)
        self.assertIn("github.ref == 'refs/heads/main'", self.text)

    def test_the_three_settings_by_their_names(self):
        self.assertIn("R2_ACCESS_KEY_ID: ${{ secrets.R2_ACCESS_KEY_ID }}", self.text)
        self.assertIn("R2_SECRET_ACCESS_KEY: ${{ secrets.R2_SECRET_ACCESS_KEY }}", self.text)
        self.assertIn("CLOUDFLARE_ACCOUNT_ID: ${{ vars.CLOUDFLARE_ACCOUNT_ID }}", self.text)
        self.assertEqual(self.text.count("secrets."), 2)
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
