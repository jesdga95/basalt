"""POST /v1/trace and ProcessEngine.trace: the flight recorder's answer rides its own queue, so a request's
lines are never disturbed by it, also while the request decodes."""
import contextlib
import io
import json
import queue
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from serve.engine.errors import EngineDied
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prompt import PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


class TraceRoute(unittest.TestCase):
    """POST /v1/trace: 200 the dump's path, 409 a refusal, 504 no answer, 503 an engine that cannot be asked."""

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "ok")
        self.httpd = serve(Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")),
                           port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        # Cleanups run in reverse order. Stop the serving loop before closing its socket.
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, body=b"{}"):
        req = urllib.request.Request(self.base + "/v1/trace", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_an_engine_without_the_command_refuses_409(self):
        status, body = self.post()
        self.assertEqual(status, 409)
        self.assertIn("cannot dump a trace", body["error"]["message"])

    def test_the_dump_path_answers_200(self):
        self.engine.trace = lambda: {"path": "/tmp/basalt-traces/basalt-trace-1-2-3-command.json"}
        self.assertEqual(self.post(), (200, {"path": "/tmp/basalt-traces/basalt-trace-1-2-3-command.json"}))

    def test_a_refusal_is_409_no_answer_504_and_a_dead_engine_503(self):
        for exc, code in ((ValueError("a dump is being written"), 409),
                          (TimeoutError("the engine did not answer the TRACE command"), 504),
                          (EngineDied("the engine is not running"), 503)):
            with self.subTest(code=code):
                self.engine.trace = lambda exc=exc: (_ for _ in ()).throw(exc)
                status, body = self.post()
                self.assertEqual((status, body["error"]["message"]), (code, str(exc)))


class ProcessTrace(unittest.TestCase):
    """ProcessEngine.trace with a fake engine: the reply line goes to trace_q, never to the reply queues."""

    def fake(self):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ended = False
        e.lines = queue.Queue()
        e.prompt_q = queue.Queue()
        e.slot_q = []
        e.trace_q = queue.Queue()
        e.cache_q = queue.Queue()
        e.trace_lock = threading.Lock()
        e.wlock = threading.Lock()
        self.writes = []
        e.proc = SimpleNamespace(poll=lambda: None, terminated=False,
                                 stdin=SimpleNamespace(write=self.writes.append, flush=lambda: None),
                                 terminate=lambda: setattr(e.proc, "terminated", True))
        return e

    def answer_after_the_send(self, e, line):
        def later():
            while not self.writes:
                time.sleep(0.005)
            e.trace_q.put(line)
        threading.Thread(target=later, daemon=True).start()

    def test_a_path_reply_ends_the_call(self):
        e = self.fake()
        self.answer_after_the_send(e, "TRACE path=/tmp/basalt-traces/basalt-trace-1-2-3-command.json\n")
        self.assertEqual(e.trace(timeout=5), {"path": "/tmp/basalt-traces/basalt-trace-1-2-3-command.json"})
        self.assertEqual(self.writes, ["TRACE\n"])

    def test_an_err_reply_raises_the_engines_why(self):
        e = self.fake()
        self.answer_after_the_send(e, "TRACE ERR the flight recorder is off (--trace-ring)\n")
        with self.assertRaisesRegex(ValueError, "flight recorder is off"):
            e.trace(timeout=5)

    def test_no_answer_times_out(self):
        e = self.fake()
        t0 = time.monotonic()
        with self.assertRaises(TimeoutError):
            e.trace(timeout=0.2)
        self.assertLess(time.monotonic() - t0, 3.0)

    def test_a_stale_answer_is_dropped(self):
        e = self.fake()
        e.trace_q.put("TRACE path=/tmp/old.json\n")            # an earlier call's late answer
        self.answer_after_the_send(e, "TRACE path=/tmp/new.json\n")
        self.assertEqual(e.trace(timeout=5), {"path": "/tmp/new.json"})

    def test_the_eof_sentinel_raises_engine_died(self):
        e = self.fake()
        self.answer_after_the_send(e, None)
        with self.assertRaises(EngineDied):
            e.trace(timeout=5)

    def test_a_restart_sentinel_in_the_old_queue_reaches_the_waiter(self):
        e = self.fake()
        old_q = e.trace_q

        def restarted():
            while not self.writes:
                time.sleep(0.005)
            e.trace_q = queue.Queue()      # the restart swaps in a fresh queue
            time.sleep(0.05)               # let the call start waiting on the queue it took
            old_q.put(None)                # the old pump's EOF sentinel goes to that one

        threading.Thread(target=restarted, daemon=True).start()
        with self.assertRaises(EngineDied):
            e.trace(timeout=5)

    def test_a_dead_engine_is_engine_died(self):
        e = self.fake()
        e.ended = True
        with self.assertRaises(EngineDied):
            e.trace(timeout=5)

    def test_a_trace_line_while_a_request_flows_leaves_its_lines_untouched(self):
        e = self.fake()

        class Out:
            def __iter__(self):
                yield "T 5\n"
                yield "TRACE path=/tmp/x.json\n"
                yield "DONE 1 1 1.0 1.0 stop\n"

        e.proc.stdout = Out()
        threading.Thread(target=e._pump, daemon=True).start()
        self.assertEqual([e.lines.get(timeout=5), e.lines.get(timeout=5)], ["T 5\n", "DONE 1 1 1.0 1.0 stop\n"])
        self.assertEqual(e.trace_q.get(timeout=5), "TRACE path=/tmp/x.json\n")
        self.assertIsNone(e.lines.get(timeout=5))               # the EOF sentinel follows


class SerializedStdin:
    """Fake stdin stream that raises AssertionError if write()/flush()/close() ever overlap across threads,
    yields mid-write to force interleaving when unlocked, and raises ValueError once closed."""

    def __init__(self, delay_s: float = 0.002, on_flush=None):
        self._guard = threading.Lock()
        self._active = 0
        self._delay_s = delay_s
        self._on_flush = on_flush
        self._pending: list[str] = []
        self.closed = False
        self.overlaps: list[str] = []
        self.raw: list[str] = []

    @contextlib.contextmanager
    def _exclusive(self, op: str):
        with self._guard:
            self._active += 1
            overlap = self._active > 1
            if overlap:
                msg = f"concurrent stdin.{op}() while another stdin operation is in flight"
                self.overlaps.append(msg)
        try:
            if overlap:
                raise AssertionError(msg)
            yield
        finally:
            with self._guard:
                self._active -= 1

    def write(self, data: str) -> int:
        with self._exclusive("write"):
            if self.closed:
                raise ValueError("I/O operation on closed file.")
            mid = len(data) // 2
            if mid:
                self.raw.append(data[:mid])
                self._pending.append(data[:mid])
            if self._delay_s:
                time.sleep(self._delay_s)
            self.raw.append(data[mid:])
            self._pending.append(data[mid:])
            return len(data)

    def flush(self) -> None:
        flushed = ""
        with self._exclusive("flush"):
            if self.closed:
                raise ValueError("I/O operation on closed file.")
            if self._delay_s:
                time.sleep(self._delay_s / 2)
            flushed = "".join(self._pending)
            self._pending.clear()
        if flushed and self._on_flush is not None:
            self._on_flush(flushed)

    def close(self) -> None:
        with self._exclusive("close"):
            if self._delay_s:
                time.sleep(self._delay_s)
            self.closed = True


def _parse_stdin_frames(wire: str, expected_gent_bodies: set[str] | None = None) -> list[str]:
    """Parse complete UTF-8 stdin wire frames and reject any partial, interleaved, or corrupted command."""
    raw = wire.encode("utf-8")
    pos = 0
    cmds: list[str] = []
    while pos < len(raw):
        nl = raw.find(b"\n", pos)
        if nl == -1:
            raise AssertionError(f"truncated stdin frame without newline at offset {pos}: {raw[pos:]!r}")
        line = raw[pos:nl].decode("utf-8")
        pos = nl + 1
        if line in ("TRACE", "STOP", "QUIT"):
            cmds.append(line)
        elif line.startswith("GEN "):
            parts = line.split(" ")
            if len(parts) != 3 or not parts[1].isdigit() or not all(p.isdigit() for p in parts[2].split(",")):
                raise AssertionError(f"corrupted GEN frame: {line!r}")
            cmds.append("GEN")
        elif line.startswith("GENT "):
            parts = line.split(" ")
            if len(parts) < 3 or not parts[1].isdigit():
                raise AssertionError(f"corrupted GENT header: {line!r}")
            nbytes_idx = 3 if len(parts) >= 4 and parts[2] == "clip=1" else 2
            if nbytes_idx >= len(parts) or not parts[nbytes_idx].isdigit():
                raise AssertionError(f"corrupted GENT byte count: {line!r}")
            nbytes = int(parts[nbytes_idx])
            body_bytes = raw[pos:pos + nbytes]
            if len(body_bytes) != nbytes:
                raise AssertionError(f"truncated GENT body: expected {nbytes} bytes, got {len(body_bytes)}")
            body = body_bytes.decode("utf-8")
            if expected_gent_bodies is not None and body not in expected_gent_bodies:
                raise AssertionError(f"corrupted GENT body: {body!r}")
            pos += nbytes
            cmds.append("GENT")
        else:
            raise AssertionError(f"unexpected or corrupted stdin frame: {line!r}")
    return cmds


class ProcessStdinLock(unittest.TestCase):
    """Every stdin write/flush/close in ProcessEngine (solo GEN/GENT/STOP, TRACE, close) serializes on wlock."""

    def _fake_engine(self, *, delay_s: float = 0.002, on_flush=None):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ended = False
        e.can_stop = True
        e.max_context = 4096
        e.silence_s = 5.0
        e.info = {"text_prompt": 1}
        e.lines = queue.Queue()
        e.prompt_q = queue.Queue()
        e.slot_q = []
        e.trace_q = queue.Queue()
        e.cache_q = queue.Queue()
        e.trace_lock = threading.Lock()
        e.prompt_lock = threading.Lock()
        e.wlock = threading.Lock()
        stdin = SerializedStdin(delay_s=delay_s, on_flush=on_flush)
        exited = threading.Event()

        def finish_proc(*_args, **_kwargs):
            exited.set()
            e.lines.put(None)
            e.trace_q.put(None)
            return 0

        e.proc = SimpleNamespace(
            stdin=stdin,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            poll=lambda: 0 if exited.is_set() else None,
            wait=finish_proc,
            terminate=lambda: exited.set(),
            kill=lambda: exited.set(),
        )
        return e, stdin, exited

    def test_concurrent_solo_generate_gent_gen_stop_and_trace_never_overlap(self):
        tok = ByteTokenizer()
        gent_body = "hello\nworld 世界"

        def on_flush(frame: str):
            if frame == "TRACE\n":
                e.trace_q.put("TRACE path=/tmp/t.json\n")
            elif frame.startswith(("GEN ", "GENT ")):
                e.lines.put("T 7\n")
            elif frame == "STOP\n":
                e.lines.put("DONE 1 2 1.0 1.0 cancel\n")

        e, stdin, _ = self._fake_engine(delay_s=0.002, on_flush=on_flush)
        start = threading.Barrier(2)
        stop_tracing = threading.Event()
        errors: list[BaseException] = []
        traces = [0]

        def trace_worker():
            try:
                start.wait(timeout=5)
                while not stop_tracing.is_set():
                    res = e.trace(timeout=5)
                    self.assertEqual(res, {"path": "/tmp/t.json"})
                    traces[0] += 1
            except BaseException as exc:
                errors.append(exc)

        def solo_worker():
            try:
                start.wait(timeout=5)
                for i in range(6):
                    if i % 2 == 0:
                        # GENT + soft STOP (stop_soon set after first token)
                        stop_soon = threading.Event()
                        gen = e._generate_once(PromptText(tok, gent_body), 4, {}, threading.Event(),
                                               None, None, stop_soon, False)
                        self.assertEqual(next(gen), 7)
                        stop_soon.set()
                        self.assertEqual(list(gen), [])
                    else:
                        # GEN + cancel/early-close STOP in finally
                        gen = e._generate_once([1, 2, 3], 4, {}, threading.Event(),
                                               None, None, None, False)
                        self.assertEqual(next(gen), 7)
                        gen.close()
            except BaseException as exc:
                errors.append(exc)
            finally:
                stop_tracing.set()

        t_trace = threading.Thread(target=trace_worker)
        t_solo = threading.Thread(target=solo_worker)
        t_trace.start()
        t_solo.start()
        t_solo.join(timeout=10)
        t_trace.join(timeout=10)
        self.assertFalse(t_solo.is_alive())
        self.assertFalse(t_trace.is_alive())
        self.assertEqual(stdin.overlaps, [])
        self.assertEqual(errors, [])
        self.assertGreater(traces[0], 0)
        cmds = _parse_stdin_frames("".join(stdin.raw), expected_gent_bodies={gent_body})
        self.assertEqual(cmds.count("GENT"), 3)
        self.assertEqual(cmds.count("GEN"), 3)
        self.assertEqual(cmds.count("STOP"), 6)
        self.assertGreater(cmds.count("TRACE"), 0)

    def test_concurrent_close_with_solo_generate_stop_and_trace_has_no_overlap_or_value_error(self):
        tok = ByteTokenizer()
        gent_body = "prompt\nwith utf-8 内容"

        for case in ("gent_soft_stop", "gen_cancel_stop", "gen_start_race"):
            for round_idx in range(4):
                with self.subTest(case=case, round=round_idx):
                    def on_flush(frame: str):
                        if frame == "TRACE\n":
                            e.trace_q.put("TRACE path=/tmp/t.json\n")
                        elif frame.startswith(("GEN ", "GENT ")):
                            e.lines.put("T 9\n")
                        elif frame == "STOP\n":
                            e.lines.put("DONE 1 2 1.0 1.0 cancel\n")

                    e, stdin, _ = self._fake_engine(delay_s=0.002, on_flush=on_flush)
                    barrier = threading.Barrier(3)
                    errors: list[BaseException] = []

                    def trace_worker():
                        try:
                            barrier.wait(timeout=5)
                            for _ in range(4):
                                try:
                                    e.trace(timeout=2)
                                except EngineDied:
                                    break
                        except BaseException as exc:
                            errors.append(exc)

                    def close_worker():
                        try:
                            barrier.wait(timeout=5)
                            if round_idx % 2 == 1:
                                time.sleep(0.001)
                            e.close()
                        except BaseException as exc:
                            errors.append(exc)

                    def solo_worker():
                        try:
                            if case == "gen_start_race":
                                barrier.wait(timeout=5)
                                try:
                                    gen = e._generate_once(PromptText(tok, gent_body), 4, {}, threading.Event(),
                                                           None, None, None, False)
                                    for _ in gen:
                                        gen.close()
                                        break
                                except EngineDied:
                                    pass
                            elif case == "gent_soft_stop":
                                stop_soon = threading.Event()
                                gen = e._generate_once(PromptText(tok, gent_body), 4, {}, threading.Event(),
                                                       None, None, stop_soon, False)
                                self.assertEqual(next(gen), 9)
                                stop_soon.set()
                                barrier.wait(timeout=5)
                                try:
                                    list(gen)
                                except EngineDied:
                                    pass
                            else:
                                gen = e._generate_once([10, 20, 30], 4, {}, threading.Event(),
                                                       None, None, None, False)
                                self.assertEqual(next(gen), 9)
                                barrier.wait(timeout=5)
                                gen.close()
                        except BaseException as exc:
                            errors.append(exc)

                    threads = [
                        threading.Thread(target=trace_worker),
                        threading.Thread(target=close_worker),
                        threading.Thread(target=solo_worker),
                    ]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join(timeout=10)
                        self.assertFalse(t.is_alive())

                    self.assertEqual(stdin.overlaps, [])
                    self.assertEqual(errors, [])
                    self.assertTrue(stdin.closed)
                    self.assertIsNone(e.proc)
                    cmds = _parse_stdin_frames("".join(stdin.raw), expected_gent_bodies={gent_body})
                    self.assertIn("QUIT", cmds)
                    self.assertEqual(cmds[-1], "QUIT", f"frames written after QUIT: {cmds}")

    def test_close_finally_and_hold_prompt_respect_wlock_and_closed_stdin(self):
        # 1) When the child already exited (exited=True), close() still guards finally stdin.close() with wlock.
        e, stdin, exited = self._fake_engine(delay_s=0.005)
        exited.set()
        in_write = threading.Event()
        orig_write = stdin.write

        def slow_write(data: str) -> int:
            in_write.set()
            return orig_write(data)

        stdin.write = slow_write
        errors: list[BaseException] = []

        def sender():
            try:
                e._send("TRACE")
            except EngineDied:
                pass
            except BaseException as exc:
                errors.append(exc)

        t_send = threading.Thread(target=sender)
        t_send.start()
        self.assertTrue(in_write.wait(timeout=5))
        e.close()
        t_send.join(timeout=5)
        self.assertEqual(stdin.overlaps, [])
        self.assertEqual(errors, [])
        self.assertTrue(stdin.closed)

        # 2) _hold_prompt converts closed-file ValueError into EngineDied rather than leaking ValueError.
        e2, stdin2, _ = self._fake_engine(delay_s=0.0)
        stdin2.close()
        with self.assertRaises(EngineDied):
            e2._hold_prompt([1, 2], None)


if __name__ == "__main__":
    unittest.main()
