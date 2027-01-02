"""Facts the server reads from the engine's protocol lines: a coded ERR for a prompt that does not fit, and the DONE
figures --request-lines prints (the line forms are in tests/program/protocol_lines_test.cpp)."""
from __future__ import annotations

import contextlib
import io
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.engine import process
from serve.engine.slots import AdmissionQueue
from serve.engine.errors import EngineDied, EngineError, KvRoomRefused, split_err
from serve.engine.process import ProcessEngine, request_err
from serve.prompt import PromptText
from serve.util.text import ByteTokenizer

OVERFLOW = "context_overflow prompt=5000 max_new=20 context=4096: prompt (5000 tokens) + max_new (20) exceeds the context (4096)"
NO_ROOM = "context_no_room prompt=4090 context=4096: prompt (4090 tokens) leaves no room to answer in the context (4096)"
SLOT = "context_overflow prompt=5000 max_new=20 context=4096 slot=1: prompt (5000 tokens) + max_new (20) exceeds slot 1's context (4096)"
KV_WHY = ("elastic KV: 700416 cells of KV (+8017 MiB) would take the expert cache below the 452 slots the next prompt "
          "chunk needs (9734 now, 112 MiB free above the reserve)")
KV_ROOM = f"context_kv_room prompt=700000: prompt (700000 tokens) exceeds the context the KV pool has room for ({KV_WHY})"


class CodedErr(unittest.TestCase):
    def test_the_code_and_fields_split_from_the_message(self):
        self.assertEqual(split_err(OVERFLOW), ("context_overflow", {"prompt": 5000, "max_new": 20, "context": 4096},
                                               "prompt (5000 tokens) + max_new (20) exceeds the context (4096)"))
        self.assertEqual(split_err(NO_ROOM)[:2], ("context_no_room", {"prompt": 4090, "context": 4096}))

    def test_other_errors_are_whole_messages(self):
        for text in ("ppl: text only", "sampling temperature: bad", "context_overflow: no fields", "context_overflow x=y: z",
                     "context_overflow prompt=--1: bad", "context_overflow prompt=²: bad", "context_overflow =5: bad"):
            self.assertEqual(split_err(text), (None, {}, text))

    def test_a_coded_request_error_is_a_400_with_the_human_message(self):
        e = request_err(SLOT)
        self.assertNotIsInstance(e, EngineError)
        self.assertEqual(str(e), "prompt (5000 tokens) + max_new (20) exceeds slot 1's context (4096)")
        self.assertNotIsInstance(request_err(OVERFLOW), EngineError)

    def test_a_text_prompt_gets_the_apis_words_from_the_fields(self):
        p = PromptText(ByteTokenizer(), "hi")
        self.assertIn("request exceeds the context window: prompt (5000 tokens) + max tokens (20)", p.explain(OVERFLOW))
        self.assertEqual(p.n, 5000)
        p = PromptText(ByteTokenizer(), "hi")
        self.assertIn("leaves no room to answer in the context (4096)", p.explain(NO_ROOM))
        self.assertEqual(p.n, 4090)

    def test_a_prompt_the_kv_pool_cannot_back_is_a_400_with_the_pools_reason(self):
        self.assertEqual(split_err(KV_ROOM)[:2], ("context_kv_room", {"prompt": 700000}))
        e = request_err(KV_ROOM)                      # a slot's admission: no text prompt explains it
        self.assertIs(type(e), KvRoomRefused)        # a 400 (a ValueError), counted as a KV refusal
        self.assertIsInstance(e, ValueError)
        self.assertTrue(str(e).startswith("request exceeds the context window: prompt (700000 tokens) exceeds the context "
                                          "the KV pool has room for (elastic KV: 700416 cells"), str(e))
        self.assertIn(KV_WHY, str(e))
        p = PromptText(ByteTokenizer(), "hi")         # a text prompt: the same words, and the engine's count
        self.assertEqual(p.explain(KV_ROOM), str(e))
        self.assertEqual(p.n, 700000)
        self.assertEqual(str(request_err(KV_ROOM, p.explain(KV_ROOM))), str(e))
        self.assertIs(type(request_err(KV_ROOM, p.explain(KV_ROOM))), KvRoomRefused)

    def test_a_refusal_without_the_code_is_the_engines_failure(self):
        """The pool's sentence alone (no code) is not a request error: only the coded line is the protocol."""
        self.assertIsInstance(request_err("the KV pool has no room and no running slot to preempt"), EngineError)

    def test_the_fields_not_the_words_decide(self):
        """The same sentence without the code is shown as the engine worded it."""
        p = PromptText(ByteTokenizer(), "hi")
        plain = "prompt (5000 tokens) + max_new (20) exceeds the context (4096)"
        self.assertEqual(p.explain(plain), plain)
        self.assertIsNone(p.n)
        self.assertIn("max tokens (7)", p.explain("context_overflow prompt=1 max_new=7 context=9: reworded entirely"))


FAKE = r'''
import sys
print("INFO engine=fake context=4096", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("GEN"):
        print("T 65", flush=True)
        print(sys.argv[-1], flush=True)
    elif raw.startswith("QUIT"):
        break
'''

FAKE_BATCH = r'''
import sys
done, badm, bdone = sys.argv[-3:]
print("INFO engine=fake context=4096 batch_slots=2 continuous=1", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("PROMPTI"):
        ids = raw.strip().split()[-1].split(",")
        print(f"PROMPT 1 {len(ids)}", flush=True)
    elif raw.startswith("PMATCH "):
        print(f"PMATCH {raw.strip().split()[1]}", flush=True)
    elif raw.startswith("PFREE "):
        pass
    elif raw.startswith("BGEN "):
        print(done, flush=True)
        print(badm, flush=True)
        if bdone:
            n = int(bdone.split()[2])
            if n > 0:
                print("BT 0 " + " ".join(["65"] * n), flush=True)
            print(bdone, flush=True)
    elif raw.startswith("QUIT"):
        break
'''


class RequestLines(unittest.TestCase):
    DONE = "DONE 20 3000 1500.0 500.0 length 0 0 1000 0 0 0 0 0.0 2000 0"
    ADMIT_DONE = "DONE 0 3000 1500.0 0.0 stop 0 0 1000 0 0 0 0 0.0 2000 0"
    BDONE = "BDONE 0 20 length 500.0 0 0 4"

    def run_one(self, on, done=DONE):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(process, "REQUEST_LINES", on):
            script = Path(d) / "fake_engine.py"
            script.write_text(FAKE, encoding="utf-8")
            real = subprocess.Popen
            out = io.StringIO()
            with contextlib.redirect_stdout(out), mock.patch.object(
                    subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:], done], **kw)):
                engine = ProcessEngine("basalt", [], log=str(Path(d) / "engine.log"))
                try:
                    list(engine.generate([1, 2, 3], 20, {}, threading.Event()))
                finally:
                    engine.close()
            return out.getvalue()

    def run_batch(self, on, done=ADMIT_DONE, badm="BADM 0 2", bdone=BDONE):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(process, "REQUEST_LINES", on):
            script = Path(d) / "fake_batch.py"
            script.write_text(FAKE_BATCH, encoding="utf-8")
            real = subprocess.Popen
            out = io.StringIO()
            with contextlib.redirect_stdout(out), mock.patch.object(
                    subprocess, "Popen",
                    lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:], done, badm, bdone], **kw)):
                engine = ProcessEngine("basalt", [], log=str(Path(d) / "engine.log"))
                try:
                    list(engine.generate([1, 2, 3], 20, {}, threading.Event()))
                finally:
                    engine.close()
            return out.getvalue()

    def test_the_done_line_makes_the_request_line_without_a_log(self):
        text = self.run_one(True)
        self.assertIn("[server] request prompt 3000 cached 1000 output 20 prompt_read 1500 ms total 2000 ms prefill "
                      "1333.3 tok/s decode 40.0 tok/s", text)

    def test_a_request_cancelled_in_its_prompt_read_says_how_far_it_got(self):
        text = self.run_one(True, "DONE 0 98179 17565.0 0.0 cancel 0 0 0 0 0 0 0 0.0 12288 0")
        self.assertIn("request prompt 98179 cached 0 output 0 prompt_read 17565 ms total 17565 ms prefill 699.6 tok/s "
                      "decode 0.0 tok/s", text)

    def test_batched_request_echoes_once_with_bdone_counts(self):
        text = self.run_batch(True)
        lines = [line for line in text.splitlines() if line.startswith("[server] request ")]
        self.assertEqual(lines, [
            "[server] request prompt 3000 cached 1000 output 20 prompt_read 1500 ms total 2000 ms prefill "
            "1333.3 tok/s decode 40.0 tok/s"
        ])

    def test_batched_request_ending_at_admission_echoes_once(self):
        text = self.run_batch(True, "DONE 0 98179 17565.0 0.0 cancel 0 0 0 0 0 0 0 0.0 12288 0", "BADM 0 0", "")
        lines = [line for line in text.splitlines() if line.startswith("[server] request ")]
        self.assertEqual(lines, [
            "[server] request prompt 98179 cached 0 output 0 prompt_read 17565 ms total 17565 ms prefill "
            "699.6 tok/s decode 0.0 tok/s"
        ])

    def test_off_by_default(self):
        self.assertNotIn("[server] request", self.run_one(False))
        self.assertNotIn("[server] request", self.run_batch(False))

    @staticmethod
    def _mem_batch_engine(continuous=False):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.batch = 2
        e.max_context = 8192
        e.info = {"batch_slots": 2, **({"continuous": 1} if continuous else {})}
        e.gen = 1
        e.starting = False
        e.alive = lambda: True
        e.eos_ids = lambda: {257}
        e.slot_busy = [False, False]
        e.slot_held = [0, 0]
        e.slot_epoch = [0, 0]
        e.slot_order = [0, 1]
        e.slot_used = [0.0, 0.0]
        e.slot_owner = {}
        e.slot_thread = [None, None]
        e.slot_q = [queue.Queue(), queue.Queue()]
        e.slot_ends = 0
        e.waiting = 0
        e.admitting = 0
        e.ctl = threading.Lock()
        e.ctl_epoch = 0
        e.wait_lens = []
        e._waiting_sizes = {}
        e.admission = AdmissionQueue()
        e._yielded = None
        e.proc = SimpleNamespace(poll=lambda: None, stdin=io.StringIO())
        e._meet = lambda handle, born: ([0, 0], set())
        e._may_go_solo = lambda rem, again, emb: False
        e._solo_kept = lambda *a, **k: None
        return e

    def test_broken_stdout_during_solo_drain_releases_control(self):
        e = self._mem_batch_engine()
        sent = []

        def send(cmd, **kw):
            sent.append(cmd)
            if cmd == "GEN 10 #1":
                e.lines.put("T 65")
            elif cmd == "STOP":
                e.lines.put("DONE 1 10 10.0 5.0 cancel 0 0 0 0 0 0 0 0.0 10 0 1")

        e._send = send

        class BrokenStdout:
            def write(self, s):
                raise BrokenPipeError("pipe closed")

            def flush(self):
                raise BrokenPipeError("pipe closed")

        with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(BrokenStdout()):
            gen = e._generate_batched([1] * 10, {"handle": 1, "gen": 1}, 10, 10, {}, threading.Event(),
                                      None, None, None)
            self.assertEqual(next(gen), 65)
            gen.close()
        self.assertFalse(e.ctl.locked())
        self.assertEqual(e.admitting, 0)
        self.assertFalse(any(e.slot_busy))

    def test_admission_decode_ms_is_added_for_badm_1_and_2(self):
        for mode in (1, 2):
            with self.subTest(badm_mode=mode):
                e = self._mem_batch_engine(continuous=True)

                def send(cmd, _mode=mode, **kw):
                    if cmd.startswith("BGEN "):
                        if _mode == 1:
                            e.lines.put("T 65")
                        e.lines.put(f"DONE {1 if _mode == 1 else 0} 3000 10.0 5.0 length 0 0 2900 0 0 0 0 0.0 100 0 1")
                        e.lines.put(f"BADM 0 {_mode}")
                        rem = 9 if _mode == 1 else 10
                        e.slot_q[0].put("BT 0 " + " ".join(["66"] * rem))
                        e.slot_q[0].put("BDONE 0 10 stop 15.0 0 0 2")

                e._send = send
                out = io.StringIO()
                with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(out):
                    toks = list(e._generate_batched([1] * 3000, {"handle": 1, "gen": 1}, 3000, 10, {},
                                                    threading.Event(), None, None, None))
                self.assertEqual(len(toks), 10)
                lines = [l for l in out.getvalue().splitlines() if l.startswith("[server] request ")]
                self.assertEqual(lines, [
                    "[server] request prompt 3000 cached 2900 output 10 prompt_read 10 ms total 30 ms prefill "
                    "10000.0 tok/s decode 500.0 tok/s"
                ])

    def test_multipass_solo_to_slot_totals(self):
        e = self._mem_batch_engine()

        def send(cmd, **kw):
            if cmd.startswith("GEN "):
                e.lines.put("T 65")
                e.lines.put("T 66")
                e.lines.put("DONE 2 3000 1500.0 50.0 cancel 0 0 0 0 0 0 0 0.0 3000 0 1")
            elif cmd.startswith("BGEN "):
                e.lines.put("DONE 0 3002 5.0 0.0 length 0 0 3001 0 0 0 0 0.0 1 0 0")
                e.lines.put("BADM 0 2")
                e.slot_q[0].put("BT 0 " + " ".join(["67"] * 18))
                e.slot_q[0].put("BDONE 0 18 stop 400.0 0 0 3")

        e._send = send
        out = io.StringIO()
        with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(out):
            toks = list(e._generate_batched([1] * 3000, {"handle": 1, "gen": 1}, 3000, 20, {},
                                            threading.Event(), None, None, None))
        self.assertEqual(len(toks), 20)
        lines = [l for l in out.getvalue().splitlines() if l.startswith("[server] request ")]
        self.assertEqual(lines, [
            "[server] request prompt 3000 cached 0 output 20 prompt_read 1505 ms total 1955 ms prefill "
            "1994.0 tok/s decode 44.4 tok/s"
        ])

    def test_multipass_slot_to_solo_totals(self):
        e = self._mem_batch_engine(continuous=False)
        e.slot_busy[1] = True    # force batch slot first
        e._may_go_solo = lambda rem, again, emb: rem > 0

        def send(cmd, **kw):
            if cmd.startswith("BGEN "):
                e.lines.put("DONE 0 3 10.0 0.0 length 0 0 0 0 0 0 0 0.0 3 0 0")
                e.lines.put("BADM 0 2")
                e.slot_q[0].put("BT 0 65 66")
            elif cmd == "BSTOP 0":
                e.slot_busy[1] = False   # now alone so next pass runs solo
                e.slot_q[0].put("BDONE 0 2 cancel 20.0 0 0 1")
            elif cmd.startswith("GEN "):
                e.lines.put("T 67")
                e.lines.put("DONE 1 5 2.0 10.0 stop 0 0 4 0 0 0 0 0.0 1 0 1")

        e._send = send
        out = io.StringIO()
        with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(out):
            toks = list(e._generate_batched([1, 2, 3], {"handle": 1, "gen": 1}, 3, 10, {},
                                            threading.Event(), None, None, None))
        self.assertEqual(toks, [65, 66, 67])
        lines = [l for l in out.getvalue().splitlines() if l.startswith("[server] request ")]
        self.assertEqual(lines, [
            "[server] request prompt 3 cached 0 output 3 prompt_read 12 ms total 42 ms prefill "
            "333.3 tok/s decode 100.0 tok/s"
        ])

    def test_close_during_control_on_another_thread_keeps_the_request_log(self):
        for admit in (False, True):
            with self.subTest(admit=admit):
                e = self._mem_batch_engine(continuous=admit)
                cancel = threading.Event()

                def send(cmd, **kw):
                    if cmd.startswith(("GEN ", "BGEN ")):
                        e.lines.put("T 65")
                    elif cmd == "STOP":
                        e.lines.put("DONE 1 3000 9.0 5.0 cancel 0 0 0 0 0 0 0 0.0 3000 0 1 8.0")
                        if admit:
                            e.lines.put("BADM 0 1")
                    elif cmd == "BSTOP 0":
                        e.slot_q[0].put("BDONE 0 1 cancel 12.0 0 0 1")

                def stream():
                    with e.request_lines():
                        yield from e._generate_batched([1] * 3000, {"handle": 1, "gen": 1}, 3000, 20, {},
                                                       cancel, None, None, None)

                def close():
                    e.last, e.read_ms, e.read_tokens, e.net_read = {"generated": 7}, 100.0, 11, (99.0, 10)
                    gen.close()
                    return e.last, e.read_ms, e.read_tokens, e.net_read

                e._send = send
                out = io.StringIO()
                with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(out):
                    gen = stream()
                    self.assertEqual(next(gen), 65)
                    cancel.set()
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        self.assertEqual(pool.submit(close).result(timeout=3), ({"generated": 7}, 100.0, 11, (99.0, 10)))
                self.assertEqual(out.getvalue().count("[server] request "), 1)
                self.assertIn("output 1 prompt_read 9 ms total %d ms" % (26 if admit else 14), out.getvalue())
                self.assertEqual((e.read_ms, e.read_tokens, e.net_read), (9.0, 3000, (8.0, 3000)))
                self.assertIsNone(e._tl.request_passes)
                self.assertFalse(any(e.slot_busy))

    def test_restart_during_continuation_keeps_tokens_before_done(self):
        for admit in (False, True):
            with self.subTest(admit=admit):
                self._restart_before_done(admit)

    def _restart_before_done(self, admit):
        e = self._mem_batch_engine()
        e._may_go_solo = lambda *args: True
        cancel = threading.Event()

        def send(cmd, **kw):
            if cmd.startswith("GEN "):
                if "+" in cmd:
                    e.lines.put("T 68")
                else:
                    e.lines.put("T 65")
                    e.lines.put("DONE 1 3000 1500.0 50.0 cancel 1 2 0 0 0 0 0 0.0 3000 0 1")
            elif cmd.startswith("BGEN ") and admit:
                e.lines.put("T 66")
            elif cmd.startswith("BGEN "):
                e.lines.put("DONE 0 3001 5.0 0.0 length 0 0 3000 0 0 0 0 0.0 1 0 0")
                e.lines.put("BADM 0 2")
                e.slot_q[0].put("BT 0 66 67")
            elif cmd == "BSTOP 0":
                e.slot_q[0].put("BDONE 0 2 cancel 12.0 0 0 1")

        e._send = send
        out = io.StringIO()
        with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(out), e.request_lines():
            gen = e._generate_batched([1] * 3000, {"handle": 1, "gen": 1}, 3000, 20, {}, cancel,
                                      None, None, None)
            expected = [65, 66] if admit else [65, 66, 67, 68]
            self.assertEqual([next(gen) for _ in expected], expected)
            e.gen += 1
            cancel.set()
            gen.close()
        self.assertEqual(out.getvalue().count("[server] request "), 1)
        self.assertIn("output 2 prompt_read 1500 ms total 1550 ms" if admit else
                      "output 4 prompt_read 1505 ms total 1567 ms", out.getvalue())
        self.assertEqual(e.last["windows"], 1 if admit else 2)

    def test_yielded_read_uses_total_prompt_read(self):
        e = self._mem_batch_engine(continuous=True)
        calls = [0]

        def send(cmd, **kw):
            if cmd.startswith("BGEN "):
                calls[0] += 1
                if calls[0] == 1:
                    e.lines.put("YIELDED 0 1000")
                    e.lines.put("DONE 0 3000 100.0 0.0 cancel 0 0 0 0 0 0 0 0.0 1000 0 0")
                    e.lines.put("BADM 0 0")
                else:
                    e.lines.put("DONE 0 3000 200.0 0.0 length 0 0 1000 0 0 0 0 0.0 2000 0 0")
                    e.lines.put("BADM 0 2")
                    e.slot_q[0].put("BT 0 65")
                    e.slot_q[0].put("BDONE 0 1 stop 10.0 0 0 1")

        e._send = send
        def take_ctl(*a, **kw):
            e.ctl.acquire()
            e.admitting += 1
            if False:
                yield None
            return True

        e._take_prefix_control = take_ctl
        out = io.StringIO()
        with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(out):
            toks = list(e._generate_batched([1] * 3000, {"handle": 1, "gen": 1}, 3000, 10, {},
                                            threading.Event(), None, None, None))
        self.assertEqual(toks, [65])
        lines = [l for l in out.getvalue().splitlines() if l.startswith("[server] request ")]
        self.assertEqual(lines, [
            "[server] request prompt 3000 cached 0 output 1 prompt_read 300 ms total 310 ms prefill "
            "10000.0 tok/s decode 100.0 tok/s"
        ])

    def test_cancelled_slot_echoes_when_bdone_arrives_in_background(self):
        e = self._mem_batch_engine(continuous=True)
        e.BDONE_WAIT_S = 0.02
        cancel = threading.Event()
        bstop_seen = threading.Event()

        def send(cmd, **kw):
            if cmd.startswith("BGEN "):
                e.lines.put("DONE 0 100 10.0 0.0 length 0 0 0 0 0 0 0 0.0 100 0 0")
                e.lines.put("BADM 0 2")
                e.slot_q[0].put("BT 0 65 66")
            elif cmd == "BSTOP 0":
                bstop_seen.set()

        e._send = send
        out = io.StringIO()
        with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(out):
            gen = e._generate_batched([1] * 100, {"handle": 1, "gen": 1}, 100, 10, {}, cancel,
                                      None, None, None)
            self.assertEqual(next(gen), 65)
            cancel.set()
            gen.close()
            self.assertTrue(bstop_seen.wait(timeout=2.0))
            time.sleep(0.05)   # past BDONE_WAIT_S: background thread now owns the drain
            e.slot_q[0].put("BDONE 0 2 cancel 20.0 0 0 1")
            deadline = time.monotonic() + 2.0
            while "[server] request " not in out.getvalue() and time.monotonic() < deadline:
                time.sleep(0.01)
        lines = [l for l in out.getvalue().splitlines() if l.startswith("[server] request ")]
        self.assertEqual(lines, [
            "[server] request prompt 100 cached 0 output 2 prompt_read 10 ms total 30 ms prefill "
            "10000.0 tok/s decode 100.0 tok/s"
        ])
        self.assertFalse(e.slot_busy[0])

    def test_restart_counts_the_window_without_touching_the_new_slot(self):
        for stage in ("closing", "loading", "ready"):
            for solo in (False, True):
                for disconnect in (False, True):
                    with self.subTest(stage=stage, solo=solo, disconnect=disconnect):
                        self._restart_in_window(stage, solo, disconnect)

    def _restart_in_window(self, stage, solo, disconnect):
        e = self._mem_batch_engine(continuous=not solo)
        cancel = threading.Event()
        sent = []

        def send(cmd, **kw):
            sent.append(cmd)
            if cmd.startswith("GEN "):
                e.lines.put("T 63")
                e.lines.put("T 64")
                e.lines.put("DONE 2 3000 1500.0 50.0 cancel 1 2 0 0 0 0 0 0.0 3000 0 1")
            elif cmd.startswith("BGEN "):
                e.lines.put("DONE 0 3002 5.0 0.0 length 0 0 3001 0 0 0 0 0.0 1 0 0" if solo else self.ADMIT_DONE)
                e.lines.put("BADM 0 2")
                e.slot_q[0].put("BT 0 65 66 67")
                e.slot_q[0].put("BDONE 0 3 stop 12.0 0 0 1")

        e._send = send
        out = io.StringIO()
        with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(out), e.request_lines():
            gen = e._generate_batched([1] * 3000, {"handle": 1, "gen": 1}, 3000, 20, {}, cancel,
                                      None, None, None)
            if solo:
                self.assertEqual([next(gen), next(gen)], [63, 64])
            self.assertEqual(next(gen), 65)
            with e.slot_cv:
                e.starting = stage != "ready"
                if stage == "loading":                 # _start resets the shared last while loading
                    e._run = process.EngineRun(ended=True)
                    e.batch = 0
                    e.last = {}
                elif stage == "ready":
                    e.gen += 1
                e.slot_q, e.slot_busy, e.slot_held = [queue.Queue()], [True], [42]
            if disconnect:
                cancel.set()
                gen.close()
            else:
                with self.assertRaises(EngineDied):
                    list(gen)
        self.assertEqual(out.getvalue().count("[server] request "), 1)
        self.assertIn("output 5 prompt_read 1505 ms total 1555 ms" if solo else
                      "output 3 prompt_read 1500 ms total 1500 ms", out.getvalue())
        self.assertEqual(e._batch_stats.last["finish"], "cancel" if disconnect else "error")
        if stage == "loading":
            self.assertEqual(e.last, {})
        self.assertNotIn("BSTOP 0", sent)
        self.assertEqual(e.slot_busy, [True])
        self.assertEqual(e.slot_held, [42])

    def test_match_reply_retired_before_it_can_update_slots(self):
        e = self._mem_batch_engine()
        del e._meet
        e.slot_held = [14, 19]

        def reply(*args, **kwargs):
            e.gen += 1
            return "PMATCH 1 3:5 4:7"

        with mock.patch.object(e, "_drain_control", reply), self.assertRaises(EngineDied):
            e._meet(1, e.gen)
        self.assertEqual(e.slot_held, [14, 19])

    def test_match_retirement_without_a_generation_change(self):
        for replace in (False, True):
            with self.subTest(replace=replace):
                e = self._mem_batch_engine()
                del e._meet
                owner = e._run
                e.slot_held = [14, 19]

                def retire(*args, **kwargs):
                    if replace:
                        e._run = process.EngineRun(ended=False)
                    else:
                        e.starting = True
                    return "PMATCH 1 3:5 4:7"

                with mock.patch.object(owner.lines, "get", retire), self.assertRaises(EngineDied):
                    e._meet(1, e.gen)
                self.assertEqual(e.slot_held, [14, 19])
                owner.lines.put("PMATCH 1 0:0 0:0")
                self.assertIsNone(e._drain_control("PMATCH", born=e.gen, owner=owner))
                self.assertEqual(owner.lines.qsize(), 1)

    def test_match_eof_does_not_block_slot_access_during_process_wait(self):
        e = self._mem_batch_engine()
        del e._meet
        e.lines.put(None)
        with ThreadPoolExecutor(max_workers=1) as pool:
            def wait(timeout):
                self.assertEqual(pool.submit(e.queue_depth).result(timeout=2), 0)
                return 17

            e.proc.wait = wait
            with self.assertRaisesRegex(EngineDied, "exit code 17"):
                e._meet(1, e.gen)

    def test_cancel_during_control_acquisition_withdraws_waiter(self):
        e = self._mem_batch_engine()
        cancel = threading.Event()
        lock = e.ctl

        def acquire(timeout):
            cancel.set()
            return lock.acquire(timeout=timeout)

        e.ctl = SimpleNamespace(acquire=acquire, release=lock.release)
        with mock.patch.object(e.slot_cv, "notify_all", wraps=e.slot_cv.notify_all) as wake:
            with self.assertRaises(StopIteration) as stopped:
                next(e._take_control(cancel, 12))
            wake.assert_called_once_with()
        self.assertIs(stopped.exception.value, False)
        self.assertFalse(lock.locked())
        self.assertEqual((e.waiting, e.wait_lens, e.admitting, e.ctl_epoch), (0, [], 0, 0))

    def test_slot_finishes_once_with_the_same_counts_when_bdone_is_late(self):
        def run(deferred, other_thread=False, refuse_worker=False):
            e = self._mem_batch_engine()
            e.BDONE_WAIT_S = 0 if deferred else 2
            cancel, logged = threading.Event(), threading.Event()
            records, releases = [], []
            done = "BDONE 0 3 cancel 30.0 1 2 2"

            class Busy(list):
                def __setitem__(self, slot, busy):
                    if not busy:
                        releases.append(slot)
                    super().__setitem__(slot, busy)

            def send(cmd, **kw):
                if cmd.startswith("GEN "):
                    e.lines.put("T 65")
                    e.lines.put("T 66")
                    e.lines.put("DONE 2 3000 1500.0 50.0 cancel 1 2 0 0 0 0 0 0.0 3000 0 1")
                elif cmd.startswith("BGEN "):
                    e.lines.put("DONE 0 3002 5.0 0.0 length 0 0 3001 0 0 0 0 0.0 1 0 0")
                    e.lines.put("BADM 0 2")
                    e.slot_q[0].put("BT 0 67 68")
                elif cmd == "BSTOP 0":
                    e.slot_q[0].put("BT 0 69")
                    if not deferred or refuse_worker:
                        e.slot_q[0].put(done)

            def echo(passes):
                records.extend(passes)
                logged.set()

            e._send = send
            gen = e._generate_batched([1] * 3000, {"handle": 1, "gen": 1}, 3000, 20, {}, cancel,
                                      None, None, None)
            self.assertEqual([next(gen) for _ in range(3)], [65, 66, 67])
            e.slot_busy = Busy(e.slot_busy)
            cancel.set()

            def close_elsewhere():
                e._tl.request_passes = passes = []
                gen.close()
                self.assertIs(e._tl.request_passes, passes)
                self.assertEqual(passes, [])

            with mock.patch.object(process, "print_request", echo):
                if refuse_worker:
                    with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("no worker")) as start:
                        gen.close()
                    start.assert_called_once()
                    self.assertTrue(e.slot_q[0].empty())
                elif other_thread:
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        pool.submit(close_elsewhere).result(timeout=3)
                else:
                    gen.close()
                if deferred and not refuse_worker:
                    self.assertTrue(e.slot_busy[0])
                    self.assertEqual(records, [])
                    e.slot_q[0].put(done)
                self.assertTrue(logged.wait(2))
            self.assertEqual(releases, [0])
            self.assertEqual(len(records), 1)
            return records[0]

        with mock.patch.object(process, "REQUEST_LINES", True):
            immediate = run(False)
            self.assertEqual(run(True, refuse_worker=True), immediate)
            self.assertEqual(run(True), immediate)
            for deferred in (False, True):
                with self.subTest(deferred=deferred):
                    self.assertEqual(run(deferred, other_thread=True), immediate)
        self.assertEqual(immediate["generated"], 5)
        self.assertEqual(immediate["decode_ms"], 80.0)
        self.assertEqual(immediate["windows"], 3)
        self.assertEqual((immediate["drafts_accepted"], immediate["drafts_offered"]), (2, 4))

    def test_late_bdone_keeps_first_prompt_and_known_totals_for_the_caller(self):
        e = self._mem_batch_engine()
        e.BDONE_WAIT_S = 0
        cancel = threading.Event()

        def send(cmd, **kw):
            if cmd.startswith("GEN "):
                e.lines.put("T 65")
                e.lines.put("T 66")
                e.lines.put("DONE 2 3000 1500.0 50.0 cancel 0 0 0 0 0 0 0 0.0 3000 0 1")
            elif cmd.startswith("BGEN "):
                e.lines.put("DONE 0 3002 5.0 0.0 length 0 0 3001 0 0 0 0 0.0 1 0 0")
                e.lines.put("BADM 0 2")
                e.slot_q[0].put("BT 0 67 68")

        e._send = send
        out = io.StringIO()
        with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(out):
            with e.request_lines():
                gen = e._generate_batched([1] * 3000, {"handle": 1, "gen": 1}, 3000, 20, {}, cancel,
                                          None, None, None)
                self.assertEqual([next(gen) for _ in range(3)], [65, 66, 67])
                cancel.set()
                gen.close()
            self.assertEqual(out.getvalue(), "")
            self.assertEqual(e.last, dict(prompt_tokens=3000, reused=0, prompt_read=3000, prompt_ms=1505.0,
                                          generated=4, decode_ms=50.0, finish="cancel"))
            e.last = later = {"generated": 7}
            e.slot_q[0].put("BDONE 0 2 cancel 30.0 0 0 1")
            deadline = time.monotonic() + 2.0
            while not out.getvalue() and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertIs(e.last, later)
        self.assertEqual(out.getvalue().count("[server] request "), 1)
        self.assertIn("prompt 3000 cached 0 output 4 prompt_read 1505 ms total 1585 ms", out.getvalue())

    def test_slot_lost_during_drain_counts_the_whole_window_and_previous_pass(self):
        e = self._mem_batch_engine(continuous=True)
        cancel = threading.Event()

        def send(cmd, **kw):
            if cmd.startswith("BGEN "):
                e.lines.put(self.ADMIT_DONE)
                e.lines.put("BADM 0 2")
                e.slot_q[0].put("BT 0 65 66")
            elif cmd == "BSTOP 0":
                e.slot_q[0].put("BT 0 67")
                e.slot_q[0].put(None)

        e._send = send
        out = io.StringIO()
        with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(out), e.request_lines():
            e._echo_request(dict(prompt_tokens=2980, reused=10, generated=20, prompt_ms=20.0, decode_ms=50.0))
            gen = e._generate_batched([1] * 3000, {"handle": 1, "gen": 1}, 3000, 20, {}, cancel, None, None, None)
            self.assertEqual(next(gen), 65)
            cancel.set()
            gen.close()
        self.assertEqual(out.getvalue().count("[server] request "), 1)
        self.assertEqual(e.last["generated"], 3)
        self.assertIn("prompt 2980 cached 10 output 23 prompt_read 1520 ms total 1570 ms", out.getvalue())

    def test_slot_dies_after_a_window(self):
        e = self._mem_batch_engine(continuous=True)
        e._died = lambda: EngineDied("engine stopped")

        def send(cmd, **kw):
            if cmd.startswith("BGEN "):
                e.lines.put(self.ADMIT_DONE)
                e.lines.put("BADM 0 2")
                e.slot_q[0].put("BT 0 65 66 67")
                e.slot_q[0].put(None)

        e._send = send
        out = io.StringIO()
        with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(out):
            gen = e._generate_batched([1] * 3000, {"handle": 1, "gen": 1}, 3000, 20, {}, threading.Event(),
                                      None, None, None)
            self.assertEqual([next(gen) for _ in range(3)], [65, 66, 67])
            with self.assertRaisesRegex(EngineDied, "engine stopped"):
                next(gen)
        self.assertEqual(e.last["finish"], "error")
        self.assertEqual(e.last["generated"], 3)
        self.assertNotIn("lookups", e.last)
        self.assertFalse(e.slot_busy[0])
        self.assertEqual(out.getvalue().count("[server] request "), 1)
        self.assertIn("prompt 3000 cached 1000 output 3 ", out.getvalue())

    def test_solo_then_bwait_cancel_echoes_solo_once_without_doubling(self):
        e = self._mem_batch_engine()
        cancel = threading.Event()

        def send(cmd, **kw):
            if cmd.startswith("GEN "):
                e.lines.put("T 65")
                e.lines.put("DONE 1 100 50.0 10.0 cancel 2 4 0 0 0 0 0 0.0 100 0 1")
            elif cmd.startswith("BGEN "):
                e.lines.put("BWAIT 0")
                cancel.set()

        e._send = send
        out = io.StringIO()
        with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(out):
            toks = list(e._generate_batched([1] * 100, {"handle": 1, "gen": 1}, 100, 10, {}, cancel,
                                            None, None, None))
        self.assertEqual(toks, [65])
        self.assertEqual((e.last["generated"], e.last["decode_ms"], e.last["drafts_accepted"], e.last["windows"]),
                         (1, 10.0, 2, 1))
        lines = [l for l in out.getvalue().splitlines() if l.startswith("[server] request ")]
        self.assertEqual(lines, [
            "[server] request prompt 100 cached 0 output 1 prompt_read 50 ms total 60 ms prefill "
            "2000.0 tok/s decode 100.0 tok/s"
        ])

    def test_bwait_cancel_before_any_done_does_not_echo_stale_last(self):
        e = self._mem_batch_engine(continuous=True)
        e.last = {"generated": 9, "prompt_tokens": 99, "prompt_ms": 9.0, "decode_ms": 9.0, "finish": "stop"}
        cancel = threading.Event()

        def send(cmd, **kw):
            if cmd.startswith("BGEN "):
                e.lines.put("BWAIT 0")
                cancel.set()

        e._send = send
        out = io.StringIO()
        with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(out):
            toks = list(e._generate_batched([1] * 100, {"handle": 1, "gen": 1}, 100, 10, {}, cancel,
                                            None, None, None))
        self.assertEqual(toks, [])
        self.assertNotIn("[server] request", out.getvalue())


if __name__ == "__main__":
    unittest.main()
