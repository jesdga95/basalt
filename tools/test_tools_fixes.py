"""Unit tests for community_calibrate, serve_soak, batch_identity, greedy_identity, ppl_gate, check_pdl_order, check_isa_isolation, and CMake invariants."""
import argparse
import contextlib
import io
import json
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import batch_identity as bi  # noqa: E402
import check_benchmarks as cb  # noqa: E402
import check_isa_isolation as isa  # noqa: E402
import check_pdl_order as pdl  # noqa: E402
import community_calibrate as cal  # noqa: E402
import community_gate as gate  # noqa: E402
import greedy_identity as gi  # noqa: E402
import model_file as mf  # noqa: E402
import ppl_gate as ppl  # noqa: E402
import serve_soak as soak  # noqa: E402


class TestCommunityCalibrate(unittest.TestCase):
    def test_pr_filter_and_status_normalization(self):
        self.assertTrue(cal.is_community_pr([{"path": "docs/community/runs/m/0123456789ab.json"}]))
        self.assertTrue(cal.is_community_pr([{"path": gate.LEGACY_FILE}]))
        self.assertFalse(cal.is_community_pr([{"path": "README.md"}]))
        changed = cal.normalize_changed([
            {"path": "a", "changeType": "ADDED"},
            {"path": "b", "changeType": "MODIFIED"},
            {"path": "c", "changeType": "DELETED"},
            {"path": "d", "changeType": "RENAMED"},
        ])
        self.assertEqual(changed, [("a", "added"), ("b", "modified"), ("c", "removed"), ("d", "renamed")])

    def test_base_tree_and_head_files(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
            (repo / "README.md").write_text("hi\n", encoding="utf-8")
            subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "empty"], cwd=repo, check=True)
            sha0 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
            self.assertEqual(cal.base_tree(sha0, str(repo)), {})

            run_rel = "docs/community/runs/hy4-flash/0123456789ab.json"
            (repo / run_rel).parent.mkdir(parents=True)
            (repo / run_rel).write_text('{"ok": 1}\n', encoding="utf-8")
            subprocess.run(["git", "add", run_rel], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "add run"], cwd=repo, check=True)
            sha1 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
            self.assertEqual(cal.base_tree(sha1, str(repo)), {run_rel: '{"ok": 1}\n'})

        fetched = []
        changed = [
            ("docs/community/runs/hy4-flash/0123456789ab.json", "added"),
            ("docs/community/runs/hy4-flash/fedcba987654.json", "removed"),
            ("README.md", "modified"),
        ]
        got = cal.head_files_at("abc123", changed, fetch_fn=lambda p, s: fetched.append((p, s)) or "{}")
        self.assertEqual(got, {"docs/community/runs/hy4-flash/0123456789ab.json": "{}"})
        self.assertEqual(fetched, [("docs/community/runs/hy4-flash/0123456789ab.json", "abc123")])

    def test_main_uses_current_run_gate_signature(self):
        base = gate.read_tree(ROOT / "docs" / "community", "runs")
        base = {"docs/community/" + k: v for k, v in base.items()}
        sample = json.loads(next(v for v in base.values() if json.loads(v)["model"] == "Qwen3.8-Flash-Next"
                                 and json.loads(v)["gpus"][0]["name"] == "RTX 5090" and len(json.loads(v)["gpus"]) == 1))
        sample["submitter"] = "caluser"
        sample["commit"] = "0123456789"
        sample["gpus"][0]["power_w"] = 455
        rel = gate.RUNS_PREFIX + cb.run_path(sample)
        text = cb.canonical_row(sample)

        def fake_gh(*args):
            if args[:2] == ("pr", "list"):
                return json.dumps([{"number": 42, "title": "community run", "state": "OPEN", "author": {"login": "caluser"}}])
            if args[:2] == ("pr", "view"):
                return json.dumps({"files": [{"path": rel, "changeType": "ADDED"}], "baseRefOid": "b1", "headRefOid": "h1"})
            if args[0] == "api" and "compare/" in args[1]:
                return json.dumps({"m": "mb1"})
            if args[0] == "api" and "contents/" in args[1]:
                return text
            raise AssertionError(f"unexpected gh call: {args}")

        out = io.StringIO()
        with mock.patch.object(cal, "gh", side_effect=fake_gh), \
                mock.patch.object(cal, "base_tree", return_value=base), \
                mock.patch.object(gate, "git_known_commit", return_value=lambda s: True), \
                contextlib.redirect_stdout(out):
            rc = cal.main(["community_calibrate.py", "--limit", "1"])
        self.assertEqual(rc, 0)
        self.assertIn("   42 open    caluser            pass", out.getvalue())


class TestServeSoak(unittest.TestCase):
    def _start_server(self, hang_chat=False, truncated=False):
        unblock = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "test-model"}]}).encode()
                elif self.path == "/slots":
                    body = json.dumps([{"n_ctx": 8192, "is_processing": False}]).encode()
                else:
                    body = b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                if self.path == "/v1/messages/count_tokens":
                    body = json.dumps({"input_tokens": 100}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if hang_chat:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    unblock.wait(5)
                    return
                if self.path == "/v1/chat/completions":
                    payload = (
                        'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                        'data: {"usage":{"completion_tokens":1},"choices":[]}\n\n'
                    ).encode()
                    ending = b"data: [DONE]\n\n"
                else:
                    payload = (
                        'data: {"type":"content_block_delta","delta":{"text":"ok"}}\n\n'
                        'data: {"type":"message_delta","usage":{"output_tokens":1}}\n\n'
                    ).encode()
                    ending = b'data: {"type":"message_stop"}\n\n'
                if not truncated:
                    payload += ending
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, unblock, f"http://127.0.0.1:{srv.server_port}"

    def test_is_bad_flags_hung_and_unsuccessful_requests(self):
        q = soak.Req("openai", "chat")
        self.assertTrue(soak.is_bad(q))  # not done -> bad
        q.done = True
        self.assertTrue(soak.is_bad(q))  # status None != 200 -> bad
        q.status = 200
        self.assertFalse(soak.is_bad(q))
        q.err = "stream error"
        self.assertTrue(soak.is_bad(q))
        q.cancelled = True
        self.assertTrue(soak.is_bad(q))  # cancelled with error -> still bad
        q.err = None
        self.assertFalse(soak.is_bad(q))  # cleanly cancelled -> ok
        q400 = soak.Req("openai", "over")
        q400.expect = 400
        q400.status = 400
        q400.err = "too long"
        q400.done = True
        self.assertFalse(soak.is_bad(q400))

    def test_stream_requires_a_terminal_event_unless_cancelled(self):
        for truncated in (False, True):
            srv, _, base = self._start_server(truncated=truncated)
            try:
                for kind in ("openai", "anthropic"):
                    with self.subTest(kind=kind, truncated=truncated):
                        q = soak.Req(kind, "normal")
                        soak.stream(base, q, "hello", 16)
                        self.assertEqual(q.tokens, 1)
                        self.assertEqual(soak.is_bad(q), truncated)
                        cancelled = soak.Req(kind, "cancel")
                        soak.stream(base, cancelled, "hello", 16, cancel_after=1)
                        self.assertTrue(cancelled.cancelled)
                        self.assertFalse(soak.is_bad(cancelled))
                        self.assertEqual(cancelled.tokens, 1)
                        self.assertEqual(soak.series([cancelled], cancelled.last, cancelled.last + 1, 1), [1.0])
            finally:
                soak._SERVED.pop(base, None)
                srv.shutdown()
                srv.server_close()

    def test_run_topics_returns_nonzero_on_hang_and_zero_on_ok(self):
        srv_ok, _, base_ok = self._start_server(hang_chat=False)
        try:
            a = argparse.Namespace(base=base_ok, secs=0.2, streams=1, max_tokens=16, bin=10)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(soak.run_topics(a, join_timeout=2), 0)
        finally:
            soak._SERVED.pop(base_ok, None)
            srv_ok.shutdown()
            srv_ok.server_close()

        srv_hang, unblock, base_hang = self._start_server(hang_chat=True)
        try:
            a = argparse.Namespace(base=base_hang, secs=0.1, streams=1, max_tokens=16, bin=10)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(soak.run_topics(a, join_timeout=0.2), 1)
        finally:
            unblock.set()
            soak._SERVED.pop(base_hang, None)
            srv_hang.shutdown()
            srv_hang.server_close()

    def test_run_soak_returns_nonzero_on_hang_and_closes_log(self):
        srv_hang, unblock, base_hang = self._start_server(hang_chat=True)
        try:
            with tempfile.TemporaryDirectory() as d:
                out_log = Path(d) / "soak.jsonl"
                a = argparse.Namespace(base=base_hang, secs=0.25, pgid=0, out=str(out_log),
                                       images=False, seed=1, sample_s=1, stuck_s=90)
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = soak.run_soak(a, grace_s=0.1, post_stop_s=0.05, final_sleep_s=0)
                self.assertEqual(rc, 1)
                self.assertTrue(out_log.is_file())
                out_log.unlink()  # fails on Windows if log handle leaked
        finally:
            unblock.set()
            soak._SERVED.pop(base_hang, None)
            srv_hang.shutdown()
            srv_hang.server_close()


class TestBatchIdentity(unittest.TestCase):
    def test_ram_count_is_not_inferred_from_rounded_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "engine.log"
            placement = ("experts live in VRAM 23.2 GiB (37%), peer GPU 0.0 GiB (0%), "
                         "RAM 40.1 GiB (63%), file (SSD) 0.0 GiB (0%)")
            log.write_text(placement)
            self.assertIsNone(bi.ram_experts(log))
            for line, count in (("experts: 15576 of 24576 in RAM", 15576),
                                ("experts: 0 of 24576 in RAM", 0),
                                ("expert homes of 64 per layer: GPU 37 RAM 27", 27)):
                log.write_text(placement + ", " + line)
                self.assertEqual(bi.ram_experts(log), count)

    def test_failed_slot_cannot_match_a_successful_reference(self):
        # Both streams emit exactly the reference IDs. Only the final record distinguishes the failure.
        for terminal in ("BDONE 1 2 room 1.0", "BDONE 1 2 cancel 1.0", "BDONE 1 2 error 1.0",
                         "BDONE 1 1 length 1.0", "BDONE 1 3 stop 1.0", "BDONE 1 2", "BDONE 1 bad stop 1.0"):
            with self.subTest(terminal=terminal):
                engine = mock.Mock()
                engine.read.side_effect = ["BADM 0 2", "BADM 1 2", "BT 1 8 9", "BT 0 8 9",
                                           "BDONE 0 2 length 1.0", terminal]
                with self.assertRaisesRegex(RuntimeError, "BDONE 1"):
                    bi.run_slots(engine, [(0, "1"), (1, "2")], 2)

    def test_multiline_fixture_keeps_the_body_and_suffix(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "struct.ids"
            path.write_bytes(b"1, 2\r\n3,4,5,\r\n6\r\n")
            self.assertEqual(bi.fixture_ids(path.parent, "struct"), "1,2,3,4,5,6")

    def test_cli_returns_engine_failure_and_closes_worker(self):
        engine = mock.Mock()
        engine.read.side_effect = ["BADM 0 2", "BT 0 7", "BDONE 0 1 room 1.0"]
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["batch_identity", "engine", "--model", "model"]), \
                mock.patch.object(bi, "Engine", return_value=engine), contextlib.redirect_stdout(out):
            self.assertEqual(bi.main(), 2)
        engine.stop.assert_called_once()
        self.assertIn("BDONE 0 1 room", out.getvalue())
        self.assertNotIn("BATCH IDENTICAL", out.getvalue())

    def test_empty_or_failed_admission(self):
        for records in (["DONE 0 1 0 0 cancel", "BADM 0 0"], ["BADM 0 0"],
                        ["T 9", "DONE 1 1 0 0 error", "BADM 0 0"], ["BADM 0 2", "BDONE 0 0 stop 1.0"]):
            with self.subTest(records=records):
                engine = mock.Mock()
                engine.read.side_effect = records
                with self.assertRaises(RuntimeError):
                    bi.run_slots(engine, [(0, "1")], 2)

    def test_interleaved_admissions_and_retry(self):
        engine = mock.Mock()
        engine.read.side_effect = ["T 7", "DONE 1 1 0 0 length", "BADM 0 1", "BWAIT 1",
                                   "BT 0 8 9", "BDONE 0 3 length 1.0 1 2 2", "DONE 0 1 0 0 length", "BADM 1 2",
                                   "BT 1 4 5", "BDONE 1 2 stop 1.0"]
        self.assertEqual(bi.run_slots(engine, [(0, "1"), (1, "2")], 3)[0], {0: [7, 8, 9], 1: [4, 5]})
        self.assertEqual(engine.send.call_count, 3)

    def test_first_token_can_finish_during_admission(self):
        engine = mock.Mock()
        engine.read.side_effect = ["BADM 0 2", "T 3", "BT 0 4", "BDONE 0 1 stop 1.0", "DONE 1 1 0 0 stop", "BADM 1 0"]
        self.assertEqual(bi.run_slots(engine, [(0, "1"), (1, "2")], 2)[0], {0: [4], 1: [3]})

    def test_logprob_rows_follow_their_slot_and_pick(self):
        engine = mock.Mock()
        engine.read.side_effect = ["P 1 -0.4", "T 1", "BADM 0 1", "BADM 1 2", "BP 1 2 -0.1", "BP 1 3 -0.2",
                                   "BT 1 2 3", "BP 0 4 -0.6", "BT 0 4", "BDONE 0 2 length 1", "BDONE 1 2 stop 1"]
        scores = {}
        bi.run_slots(engine, [(0, "1"), (1, "2")], 2, logprobs=scores)
        self.assertEqual(scores, {0: [-0.4, -0.6], 1: [-0.1, -0.2]})
        self.assertEqual(engine.send.call_args_list[0], mock.call("BGEN 0 2 logprobs=0 1"))

    def test_missing_or_invalid_logprobs_are_not_identity(self):
        for row in ("", "BP 0 2 -0.1", "BP 0 1 nan", "BP 0 1 -inf", "BP 0 1 -9999.000000", "BP 0 1"):
            with self.subTest(row=row):
                engine = mock.Mock()
                engine.read.side_effect = ["BADM 0 2", row, "BT 0 1", "BDONE 0 1 stop 1.0"]
                with self.assertRaisesRegex(RuntimeError, "logprob"):
                    bi.run_slots(engine, [(0, "1")], 1, logprobs={})

    def test_same_ids_different_logprobs(self):
        for scored in (False, True):
            with self.subTest(scored=scored):
                engine = mock.Mock()
                reply = ["BADM 0 2", "BP 0 1 -0.1", "BT 0 1", "BDONE 0 1 stop 1.0"]
                engine.read.side_effect = reply * 5 + ["BADM 0 2", "BADM 1 2", "BP 0 1 -0.1", "BT 0 1",
                    "BP 1 1 -0.2", "BT 1 1", "BDONE 0 1 stop 1.0", "BDONE 1 1 stop 1.0"]
                argv = ["batch_identity", "engine", "--model", "model", "--slots", "2"]
                if scored:
                    argv.append("--check-logprobs")
                with mock.patch.object(sys, "argv", argv), mock.patch.object(bi, "Engine", return_value=engine), \
                        mock.patch.object(bi, "ram_experts", return_value=0), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(bi.main(), 1 if scored else 0)
                self.assertEqual("logprobs=0" in engine.send.call_args.args[0], scored)


class TestGreedyIdentity(unittest.TestCase):
    def test_two_slots_cover_every_pair_in_both_orders(self):
        for change in (False, True):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as td, mock.patch.object(gi, "Engine") as engine:
                e = engine.return_value
                e.gen.side_effect = lambda prompt, _: [int(prompt)]
                orders = []

                def batch(placement, tokens):
                    got = {b: [int(p)] for b, p in placement.items()}
                    if len(placement) > 1:
                        orders.append(tuple(placement.items()))
                        if change and placement == {1: "2", 0: "3"}:
                            got[0] = [9]
                    return got

                e.batch.side_effect = batch
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    rc = gi.slots_check("engine", ["--max-running", "2"], gi.PROMPTS, ["1", "2", "3"], 1, Path(td))
                self.assertEqual(rc, int(change))
                self.assertEqual(e.batch.call_count, 12)
                self.assertEqual(set(orders), {((b, p), (1 - b, q)) for b in (0, 1)
                                               for p, q in (("1", "2"), ("1", "3"), ("2", "3"))})
                self.assertIn("18 batch runs", out.getvalue())
                if change:
                    self.assertIn("prose together (struct@1 prose@0)", out.getvalue())

    def test_one_slot_cannot_establish_batch_identity(self):
        for args in ([], ["--max-running", "1"], ["--max-running"], ["--max-running", "bad"]):
            with self.subTest(args=args), mock.patch.object(gi, "Engine") as engine, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(gi.slots_check("engine", args, gi.PROMPTS, ["1", "2", "3"], 1, Path(".")), 2)
                engine.assert_not_called()

    def test_together_requires_overlapping_slot_output(self):
        for serial in (True, False):
            with self.subTest(serial=serial):
                e = mock.Mock()
                first = ["BADM 0 2", "BT 0 7", "BDONE 0 1 stop 1"]
                second = ["BADM 1 2", "BT 1 8", "BDONE 1 1 stop 1"]
                e.read.side_effect = first + second if serial else [v for pair in zip(first, second) for v in pair]
                if serial:
                    with self.assertRaisesRegex(RuntimeError, "overlap"):
                        gi.Engine.batch(e, {0: "1", 1: "2"}, 2)
                else:
                    self.assertEqual(gi.Engine.batch(e, {0: "1", 1: "2"}, 2), {0: [7], 1: [8]})
                self.assertIn(" more=1 ", e.send.call_args_list[0].args[0])
                self.assertNotIn(" more=1 ", e.send.call_args_list[1].args[0])


    def test_solo_completion_requires_a_matching_count_and_a_real_finish(self):
        for records in (["DONE 0 2 0 0 error"], ["DONE 0 2 0 0 stop"], ["T 42", "DONE 1 2 0 0 cancel"],
                        ["T 42", "DONE 2 2 0 0 length"], ["T 42", "DONE 1 2 0 0 length"], ["T 42", "DONE"],
                        ["T 42", "DONE bad 2 0 0 stop"], ["T foo", "DONE 1 2 0 0 stop"]):
            with self.subTest(records=records), tempfile.TemporaryDirectory() as td, mock.patch.object(gi.subprocess, 'Popen') as popen:
                proc = popen.return_value
                proc.stdout = io.StringIO('READY\n' + '\n'.join(records) + '\n')
                proc.wait.return_value = 0
                self.assertIsNone(gi.run('ref', 'mock', [], ['1,2'], 2, Path(td)))
                engine = mock.Mock()
                engine.read.side_effect = records
                with self.assertRaises(RuntimeError):
                    gi.Engine.gen(engine, '1,2', 2)

    def test_solo_accepts_eos_and_effective_limit(self):
        for records in (["T 42", "DONE 1 2 0 0 stop"], ["RESUME 0 2 1", "T 42", "DONE 1 2 0 0 length"]):
            engine = mock.Mock()
            engine.read.side_effect = records
            self.assertEqual(gi.Engine.gen(engine, '1,2', 2), [42])

    def test_failed_completions_are_not_greedy_identity(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(gi.subprocess, 'Popen') as popen:
            def start(*args, **kwargs):
                proc = mock.Mock(stdout=io.StringIO('READY\n' + 'DONE 0 2 0 0 error\n' * len(gi.PROMPTS)))
                proc.wait.return_value = 0
                return proc
            popen.side_effect = start
            for name in gi.PROMPTS:
                (Path(td) / (name + '.ids')).write_text('1,2')
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
                result = gi.main(['a', 'b', '--model', 'mock', '--fixtures', td])
            self.assertEqual(result, 2)
            self.assertNotIn('GREEDY IDENTICAL', out.getvalue())

    def _make_pack(self, path: Path, arch: str) -> None:
        w = mf.ModelWriter(str(path))
        w.add_bytes("meta", json.dumps({"version": 2, "gguf_kv": {"general.architecture": arch}}).encode())
        w.close()

    def test_model_aware_flags(self):
        with tempfile.TemporaryDirectory() as d:
            for arch, expect_pinned in (("qwen4exp", True), ("deepseek41", False), ("hy_v4_flash", False),
                                        ("inkling2", False), ("qwen35", False)):
                p = Path(d) / f"{arch}.basalt"
                self._make_pack(p, arch)
                args = gi.build_args(str(p), [])
                if expect_pinned:
                    self.assertIn("--adapt-swaps", args, arch)
                    self.assertIn("--peer-adapt-swaps", args, arch)
                else:
                    self.assertNotIn("--adapt-swaps", args, arch)
                    self.assertNotIn("--peer-adapt-swaps", args, arch)
            # Unknown/unreadable path omits qwen4exp-only flags and still honors explicit extra overrides.
            other = gi.build_args(str(Path(d) / "missing.basalt"), ["--max-context", "4096"])
            self.assertNotIn("--adapt-swaps", other)
            self.assertEqual(other[other.index("--max-context") + 1], "4096")

    def test_fixtures_folder_of_an_architecture(self):
        bench = ROOT / "data" / "bench"
        self.assertEqual(gi.arch_fixtures(bench, "glm5-next"), bench / "glm5next")
        self.assertEqual(gi.arch_fixtures(bench, "gemma4"), bench / "gemma4")
        for arch in ("qwen4exp", "no-such-arch", "", None):
            self.assertEqual(gi.arch_fixtures(bench, arch), bench, arch)

    def test_slots_flags_follow_the_flag_table(self):
        """--short-read is Flash-Next's; a model the table does not list it for is never started with it."""
        slots = gi.PINNED + gi.BASE_SLOTS
        self.assertIn("--short-read", gi.for_arch(slots, "qwen4exp"))
        for arch in ("mistral5", "deepseek41", None):
            got = gi.for_arch(slots, arch)
            self.assertNotIn("--short-read", got, arch)
            self.assertNotIn("--adapt-swaps", got, arch)
            self.assertEqual(got[got.index("--max-running") + 1], str(gi.SLOTS), arch)


class TestChunkWindowAgreement(unittest.TestCase):
    def test_chunk_relative_to_window(self):
        import numpy as np
        import chunk_window_agreement as cw

        win = np.log([[0.9, 0.1]])
        chunk = np.log([[0.5, 0.5]])
        self.assertAlmostEqual(cw.kl(win, chunk)[0], 0.5108256238)
        self.assertEqual(cw.kl(win, win)[0], 0.0)

    def test_full_rows(self):
        import chunk_window_agreement as cw

        with tempfile.TemporaryDirectory() as td, mock.patch.dict("os.environ", CW_KEEP_DIR=td), \
                mock.patch.object(cw, "session") as session:
            def score(*args):
                Path(td, "chunk-window-win.bin").write_bytes(
                    b"".join(struct.pack("=qiff", pos, 1, -1.0, -0.5) for pos in range(1, 66)))

            session.side_effect = score
            args = ("binary", "model", [1] * 67, 1, Path(td), "win", [])
            rows = cw.score_stream(*args)
            self.assertEqual(rows.shape, (64, 2))
            self.assertEqual(rows[0, 1], -0.5)
            session.side_effect = lambda *a: Path(td, "chunk-window-win.bin").touch()
            with self.assertRaises(ValueError):
                cw.score_stream(*args)


class TestPplGate(unittest.TestCase):
    @staticmethod
    def _row(chunk, pos, nll, nllb, kld, same=1, top="10", dlp=0.01):
        return f"{chunk}\t{pos}\t1\t{nll}\t{nllb}\t{kld}\t{same}\t{top}\t{top}\t{dlp}\n"

    def test_summary_and_diff_do_not_mask_nan(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = Path(d) / "a.tsv"
            p2 = Path(d) / "b.tsv"
            p1.write_text(self._row(0, 0, 1.0, 1.0, 0.01) + self._row(0, 1, 1.2, 1.2, "nan") + self._row(0, 2, 1.1, 1.1, 0.02))
            p2.write_text(self._row(0, 0, 1.0, 1.0, 0.01) + self._row(0, 1, 1.2, 1.2, 0.02) + self._row(0, 2, 1.1, 1.1, 0.02))
            rep = ppl.summary(str(p1))
            self.assertIn("KLD mean nan  median nan  p99 nan  max nan", rep)
            self.assertIn("WARNING: 1 row(s) contain non-finite values", rep)

            # Row 0 is finite and identical (0.0); row 1 has NaN so max |dKLD| must be nan, not 0.000000.
            df = ppl.diff(str(p1), str(p2))
            self.assertIn("max |dKLD| nan", df)
            self.assertIn("first difference chunk 0 pos 1", df)

            # Two matching NaN rows must not be counted as identical either.
            df_both = ppl.diff(str(p1), str(p1))
            self.assertIn("identical 2 (66.67%)", df_both)
            self.assertIn("max |dKLD| nan", df_both)

            # NaN in NLL must propagate to se (never masked to 0.0 by max(0.0, nan)).
            p3 = Path(d) / "nll_nan.tsv"
            p3.write_text(self._row(0, 0, 1.0, 1.0, 0.01) + self._row(0, 1, "nan", 1.0, 0.01))
            rep3 = ppl.summary(str(p3))
            self.assertIn("PPL nan +/- nan", rep3)

    def test_run_early_err_exits_promptly_and_closes_log(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            base = tmp / "base.kld"
            # _logits_ + (n_ctx=4, n_vocab=16, n_chunk=1) + 4 int32 tokens
            base.write_bytes(b"_logits_" + struct.pack("<Iii4i", 4, 16, 1, 1, 2, 3, 4))
            fake_engine = tmp / "fake_engine.py"
            fake_engine.write_text(
                "import sys\n"
                "print('READY', flush=True)\n"
                "for line in sys.stdin:\n"
                "    if line.startswith('GEN '):\n"
                "        print('ERR synthetic failure', flush=True)\n"
                "    elif line.startswith('QUIT'):\n"
                "        break\n",
                encoding="utf-8",
            )
            out_dir = tmp / "out"
            a = argparse.Namespace(
                model=str(tmp / "m.basalt"),
                architecture="other",
                engine_bin=sys.executable,
                base=str(base),
                out=str(out_dir),
                chunks=1,
                t=2,
                progress=0,
                engine_args=[],
            )
            real_popen = subprocess.Popen

            def wrap_popen(cmd, **kw):
                return real_popen([sys.executable, str(fake_engine)], **kw)

            t0 = time.monotonic()
            with mock.patch.object(ppl, "gpu_count", return_value=1), \
                    mock.patch.object(subprocess, "Popen", side_effect=wrap_popen), \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = ppl.run(a)
            elapsed = time.monotonic() - t0
            self.assertEqual(rc, 1)
            self.assertLess(elapsed, 5.0)
            (out_dir / "engine.log").unlink()  # fails on Windows if log handle leaked


class TestPdlRoots(unittest.TestCase):
    def test_wide_multiply_only_pairs_the_addend(self):
        for op in ("IMAD.WIDE.U32", "UIMAD.WIDE.U32"):
            with self.subTest(op=op):
                ins = [(i, f"LDC R{i}, c[0x0][{pdl.PARAM_BASE + 4*i:#x}]") for i in range(6)]
                ins.append((6, f"{op} R8, R0, R2, R4"))
                tracer = pdl.Tracer(ins)
                for reg in ("R8", "R9"):
                    self.assertEqual(tracer.before(7, reg), {"p+0", "p+8", "p+16", "p+20"})


class TestPdlPlainPath(unittest.TestCase):
    def test_a_load_on_the_path_without_a_wait_is_told_apart(self):
        ins = [
            (0x0, "LDG.E.CONSTANT R0, desc[UR4][R2.64]"),
            (0x10, "@P0 BRA 0x40"),
            (0x20, "ACQBULK"),
            (0x30, "BRA 0x50"),
            (0x40, "LDG.E.CONSTANT R1, desc[UR4][R4.64]"),
            (0x50, "EXIT"),
        ]
        self.assertEqual(pdl.pre_wait_loads(ins), [(0, True), (4, False)])


class TestPdlScanFile(unittest.TestCase):
    def test_scan_file_raises_on_nonzero_cuobjdump(self):
        for rc, stderr_text, expected in (
            (1, "cuobjdump error: invalid cubin\n", "cuobjdump error: invalid cubin"),
            (2, "", "exit status 2"),
        ):
            with self.subTest(rc=rc, stderr=stderr_text):
                fake_proc = mock.MagicMock()
                fake_proc.stdout = io.StringIO("")
                fake_proc.stderr = io.StringIO(stderr_text)
                fake_proc.returncode = rc
                fake_proc.wait.return_value = rc
                with mock.patch.object(pdl.subprocess, "Popen", return_value=fake_proc) as popen:
                    with self.assertRaises(RuntimeError) as ctx:
                        pdl.scan_file("broken.cu.o", "fake-cuobjdump")
                self.assertIn("fake-cuobjdump", str(ctx.exception))
                self.assertIn("broken.cu.o", str(ctx.exception))
                self.assertIn(expected, str(ctx.exception))
                _, kwargs = popen.call_args
                self.assertEqual(kwargs.get("stderr"), subprocess.PIPE)
                self.assertEqual(kwargs.get("encoding"), "utf-8")
                self.assertEqual(kwargs.get("errors"), "replace")

    def test_scan_file_succeeds_on_zero_exit(self):
        sass = (
            "Function : _Z3foov\n"
            "/*0000*/ LDG.E.CONSTANT R0, desc[UR4][R2.64];\n"
            "/*0010*/ ACQBULK;\n"
            "/*0020*/ EXIT;\n"
        )
        fake_proc = mock.MagicMock()
        fake_proc.stdout = io.StringIO(sass)
        fake_proc.stderr = io.StringIO("warning: ignored\n")
        fake_proc.returncode = 0
        fake_proc.wait.return_value = 0
        with mock.patch.object(pdl.subprocess, "Popen", return_value=fake_proc):
            res = pdl.scan_file("ok.cu.o", "fake-cuobjdump")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0][0], "_Z3foov")


class TestCheckIsaIsolation(unittest.TestCase):
    def test_dedicated_avx512_matches_msvc_and_ninja_paths(self):
        for ok in (
            Path("build/CMakeFiles/kernels_cpu.dir/src/kernels/cpu/expert.cpp.o"),
            Path("build/CMakeFiles/kernels_cpu.dir/src/kernels/cpu/expert.cpp.obj"),
            Path("build/kernels_cpu.dir/Release/expert.obj"),
            Path("build/kernels_cpu.dir/Debug/expert.obj"),
            Path("build/kernels_cpu.dir/Release/iq_avx512.obj"),
            Path("build/ggml_dots_avx512.dir/Release/ggml_cpu_dots.obj"),
            Path("build/tools/vision/vision_core.dir/Release/gemm_cpu_avx512.obj"),
        ):
            self.assertTrue(isa.is_dedicated_avx512(ok), str(ok))
        for bad in (
            Path("build/kernels_cpu.dir/Release/native_expert.obj"),
            Path("build/model_qwen4exp_prefill.dir/Release/shared_expert.obj"),
            Path("build/other.dir/Release/expert.obj"),
            Path("build/CMakeFiles/kernels_cpu.dir/src/kernels/cpu/pool.cpp.o"),
        ):
            self.assertFalse(isa.is_dedicated_avx512(bad), str(bad))

    def test_empty_dir_and_objdump_failure_return_nonzero(self):
        with tempfile.TemporaryDirectory() as d:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(isa.main(["check_isa_isolation.py", d]), 1)
            self.assertIn("no object files", err.getvalue())

            obj = Path(d) / "kernels_cpu.dir" / "Release" / "expert.obj"
            obj.parent.mkdir(parents=True)
            obj.write_bytes(b"fake")

            fake_fail = subprocess.CompletedProcess([], 1, stdout="", stderr="invalid object")
            err = io.StringIO()
            with mock.patch.object(isa, "disassembler", return_value="fake-objdump"), \
                    mock.patch.object(subprocess, "run", return_value=fake_fail), \
                    contextlib.redirect_stderr(err):
                self.assertEqual(isa.main(["check_isa_isolation.py", d]), 1)
            self.assertIn("invalid object", err.getvalue())

            # EVEX in dedicated MSVC Release/expert.obj passes; EVEX in non-dedicated object fails.
            disasm = "0000000000000000 <my_avx512_kernel>:\n  10:\t62 f1 7d 48 6f 00 \tvmovdqa64 (%rax),%zmm0\n"
            fake_ok = subprocess.CompletedProcess([], 0, stdout=disasm, stderr="")
            with mock.patch.object(isa, "disassembler", return_value="fake-objdump"), \
                    mock.patch.object(subprocess, "run", return_value=fake_ok), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(isa.main(["check_isa_isolation.py", d]), 0)

            bad_obj = Path(d) / "kernels_cpu.dir" / "Release" / "native_expert.obj"
            bad_obj.write_bytes(b"fake")
            with mock.patch.object(isa, "disassembler", return_value="fake-objdump"), \
                    mock.patch.object(subprocess, "run", return_value=fake_ok), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(isa.main(["check_isa_isolation.py", d]), 1)


def cmake_text(path):
    """A CMake file with each `include(${CMAKE_CURRENT_LIST_DIR}/...)` replaced by the file it names, in order."""
    def expand(m):
        return cmake_text(path.parent / m.group(1))
    return re.sub(r"^\s*include\(\$\{CMAKE_CURRENT_LIST_DIR\}/([^)\s]+)\).*$", expand,
                  path.read_text(encoding="utf-8"), flags=re.M)


class TestCMakeInvariants(unittest.TestCase):
    def test_cmake_ordering_and_windows_settings(self):
        cmake = cmake_text(ROOT / "CMakeLists.txt")
        self.assertLess(cmake.index("add_subdirectory(tools/vision)"),
                        cmake.index("basalt_gpu_test(NAME hy4_encoder_parity COMMAND hy4_encoder_parity)"))
        self.assertLess(cmake.index("find_package(Python3 3.12 COMPONENTS Interpreter QUIET)"),
                        cmake.index("if(BASALT_STDIN_STOP_MODEL AND Python3_Interpreter_FOUND)"))
        self.assertIn(".venv/Scripts/python.exe", cmake)
        self.assertIn('BASALT_BENCH_BUILD_TYPE="$<CONFIG>"', cmake)
        # Every standalone add_test outside _basalt_labelled_test must carry a cpu/gpu label.
        raw_add_tests = re.findall(r"^\s*add_test\((.*)\)$", cmake, re.M)
        self.assertEqual(len(raw_add_tests), 2)  # _basalt_labelled_test(${ARGN}) and model_layering (labelled cpu)
        self.assertIn("NAME model_layering", raw_add_tests[1])

        vision = (ROOT / "tools" / "vision" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("/Zc:__cplusplus", vision)
        self.assertIn("/Zc:preprocessor", vision)


if __name__ == "__main__":
    unittest.main()
