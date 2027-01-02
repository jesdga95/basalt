"""SSE stream semaphore cleanup on socket errors and UIState worker resilience."""
import contextlib
import io
import json
import threading
import time
import types
import unittest

from serve.api.logs import stream_logs
from serve.util.logbuf import LogBuffer
from serve.util.ui_state import UIState, stream_state


class BrokenConn:
    def __init__(self, *, timeout=None, fail_get=False, fail_restore=False):
        self.timeout = timeout
        self.fail_get = fail_get
        self.fail_restore = fail_restore
        self.set_calls = []

    def gettimeout(self):
        if self.fail_get:
            raise OSError(9, "Bad file descriptor")
        return self.timeout

    def settimeout(self, value):
        self.set_calls.append(value)
        if self.fail_restore and len(self.set_calls) >= 2:
            raise OSError(9, "Socket closed")


class BrokenWriter:
    def __init__(self, *, fail_write=True):
        self.fail_write = fail_write
        self.chunks = []

    def write(self, data):
        if self.fail_write:
            raise BrokenPipeError("peer disconnected")
        self.chunks.append(data)

    def flush(self):
        pass


class FakeHandler:
    def __init__(self, path, conn, writer, log_stop=None):
        self.path = path
        self.connection = conn
        self.wfile = writer
        self.close_connection = False
        self.server = types.SimpleNamespace(log_stop=log_stop or threading.Event())
        self.json_responses = []
        self.sse_started = False

    def _json(self, status, body):
        self.json_responses.append((status, body))

    def _sse(self):
        self.sse_started = True


class FakeService:
    def __init__(self):
        self.status_lock = threading.Lock()
        self.status = {}
        self.live_reqs = {}
        self.loading = False
        self.requests_done = 0
        self.waiting = []
        self.engine = types.SimpleNamespace(asleep=False)

    def loaded(self):
        return True


class FakeRouter:
    def __init__(self, metrics_fn=None):
        self.cv = threading.Condition()
        self.current = FakeService()
        self.services = [self.current]
        self.queue = []
        self.swap = None
        self.registry = None
        self._metrics_fn = metrics_fn or (lambda svc, include_slots=False: {"ok": True, "slots": []})

    def shown(self):
        return self.current

    def metrics(self, svc, include_slots=False, combined=False):
        return self._metrics_fn(svc, include_slots=include_slots)


def assert_all_slots_available(tc, sem, limit=8):
    acquired = 0
    try:
        for _ in range(limit):
            tc.assertTrue(sem.acquire(blocking=False), f"leaked semaphore slot after {acquired} acquires")
            acquired += 1
        tc.assertFalse(sem.acquire(blocking=False))
    finally:
        for _ in range(acquired):
            sem.release()


class LogStreamSemaphore(unittest.TestCase):
    def test_releases_slot_when_gettimeout_raises_oserror(self):
        logs = LogBuffer()
        for _ in range(10):
            conn = BrokenConn(fail_get=True)
            handler = FakeHandler("/api/logs/stream", conn, BrokenWriter())
            stream_logs(handler, logs)
            self.assertEqual(handler.json_responses, [])
            self.assertEqual(conn.set_calls, [])
        assert_all_slots_available(self, logs.clients)

    def test_releases_slot_when_finally_settimeout_raises_oserror(self):
        logs = LogBuffer()
        for _ in range(10):
            conn = BrokenConn(timeout=12.0, fail_restore=True)
            handler = FakeHandler("/api/logs/stream", conn, BrokenWriter(fail_write=True))
            stream_logs(handler, logs)
            self.assertEqual(handler.json_responses, [])
            self.assertEqual(conn.set_calls, [5, 12.0])
        assert_all_slots_available(self, logs.clients)

    def test_restores_none_timeout_when_original_socket_was_blocking(self):
        logs = LogBuffer()
        conn = BrokenConn(timeout=None)
        handler = FakeHandler("/api/logs/stream", conn, BrokenWriter(fail_write=True))
        stream_logs(handler, logs)
        self.assertEqual(conn.set_calls, [5, None])
        assert_all_slots_available(self, logs.clients)


class StateStreamSemaphore(unittest.TestCase):
    def test_releases_slot_when_gettimeout_raises_oserror(self):
        state = UIState(FakeRouter())
        self.addCleanup(state.close)
        for _ in range(10):
            conn = BrokenConn(fail_get=True)
            handler = FakeHandler("/api/state/stream", conn, BrokenWriter())
            stream_state(handler, state)
            self.assertEqual(handler.json_responses, [])
            self.assertEqual(conn.set_calls, [])
            self.assertIsNone(state.worker)
        assert_all_slots_available(self, state.clients)

    def test_releases_slot_when_finally_settimeout_raises_oserror(self):
        state = UIState(FakeRouter())
        self.addCleanup(state.close)
        for _ in range(10):
            conn = BrokenConn(timeout=15.0, fail_restore=True)
            handler = FakeHandler("/api/state/stream", conn, BrokenWriter(fail_write=True))
            stream_state(handler, state)
            self.assertEqual(handler.json_responses, [])
            self.assertEqual(conn.set_calls, [5, 15.0])
        assert_all_slots_available(self, state.clients)

    def test_restores_none_timeout_when_original_socket_was_blocking(self):
        state = UIState(FakeRouter())
        self.addCleanup(state.close)
        conn = BrokenConn(timeout=None)
        handler = FakeHandler("/api/state/stream", conn, BrokenWriter(fail_write=True))
        stream_state(handler, state)
        self.assertEqual(conn.set_calls, [5, None])
        assert_all_slots_available(self, state.clients)


class UIStateWorkerResilience(unittest.TestCase):
    def wait_version(self, state, target, timeout=3.0):
        deadline = time.monotonic() + timeout
        with state.cv:
            while state.version < target:
                remaining = deadline - time.monotonic()
                self.assertGreater(remaining, 0, f"timed out waiting for version {target} (at {state.version})")
                state.cv.wait(remaining)
            return state.frame, state.version

    def test_worker_survives_transient_metrics_exception_and_deduplicates_warning(self):
        calls = 0

        def flaky_metrics(svc, include_slots=False):
            nonlocal calls
            calls += 1
            if calls <= 2:
                raise RuntimeError("transient metrics failure")
            return {"ok": True, "calls": calls, "slots": []}

        state = UIState(FakeRouter(metrics_fn=flaky_metrics))
        self.addCleanup(state.close)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            state.start()
            frame, version = self.wait_version(state, 1)
            state.close()

        self.assertGreaterEqual(version, 1)
        self.assertTrue(frame.startswith(b"event: state\ndata: "))
        payload = json.loads(frame.removeprefix(b"event: state\ndata: "))
        self.assertEqual(payload, {"ok": True, "calls": 3, "slots": [], "monitor": True})
        warnings = [line for line in buf.getvalue().splitlines() if "UI state update failed" in line]
        self.assertEqual(warnings, ["[server] warning: UI state update failed (transient metrics failure)"])

    def test_worker_survives_transient_key_exception(self):
        state = UIState(FakeRouter())
        self.addCleanup(state.close)
        orig_key = state._key
        failed = False

        def flaky_key():
            nonlocal failed
            if not failed:
                failed = True
                raise RuntimeError("transient key error")
            return orig_key()

        state._key = flaky_key
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            state.start()
            frame, version = self.wait_version(state, 1)
            self.assertTrue(state.worker.is_alive())
            state.close()

        self.assertGreaterEqual(version, 1)
        self.assertEqual(json.loads(frame.removeprefix(b"event: state\ndata: ")), {"ok": True, "slots": [], "monitor": True})
        self.assertIn("[server] warning: UI state update failed (transient key error)", buf.getvalue())

    def test_start_restarts_dead_worker_and_ignores_after_close(self):
        state = UIState(FakeRouter())
        self.addCleanup(state.close)

        dead = threading.Thread(target=lambda: None, daemon=True)
        dead.start()
        dead.join(timeout=2)
        self.assertFalse(dead.is_alive())

        state.worker = dead
        state.start()
        live = state.worker
        self.assertIsNot(live, dead)
        self.assertTrue(live.is_alive())
        frame, version = self.wait_version(state, 1)
        self.assertGreaterEqual(version, 1)
        self.assertEqual(json.loads(frame.removeprefix(b"event: state\ndata: ")), {"ok": True, "slots": [], "monitor": True})

        state.start()
        self.assertIs(state.worker, live)

        state.close()
        self.assertFalse(live.is_alive())
        state.start()
        self.assertIs(state.worker, live)


class StreamErrorFlushTests(unittest.TestCase):
    def test_stream_error_flushes_for_all_apis(self):
        from serve.handler import make_handler
        from serve.router import Router

        class CountingWriter:
            def __init__(self):
                self.chunks = []
                self.flushes = 0

            def write(self, data):
                self.chunks.append(data)

            def flush(self):
                self.flushes += 1

        router = Router([], shared=FakeService())
        Handler = make_handler(router)
        for path, expected in (
            ("/v1/chat/completions", b"data: [DONE]\n\n"),
            ("/v1/messages", b"event: error\n"),
            ("/v1/responses", b"event: error\n"),
        ):
            with self.subTest(path=path):
                h = Handler.__new__(Handler)
                h.path = path
                h.wfile = CountingWriter()
                h._stream_error({"error": {"type": "server_error", "message": "RAM critical café \ud83d"}})
                self.assertEqual(h.wfile.flushes, 1)
                data = b"".join(h.wfile.chunks)
                self.assertIn("RAM critical café \\ud83d".encode(), data)
                self.assertIn(expected, data)


class ChatStreamCleanup(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import make_handler
        from serve.service import Service
        from serve.tests.test_lifecycle import ResidentEngine
        from serve.util.text import ByteTokenizer

        root = Path(__file__).resolve().parents[2]
        self.tok = ByteTokenizer()
        self.engine = ResidentEngine(self.tok)
        self.engine.takes_text = True
        self.engine.reply = MockEngine(self.tok, "hello world", max_context=4096)
        template = ChatTemplate.from_file(root / "serve/chat_template.jinja")
        self.svc = Service(self.engine, self.tok, template)
        self.handler_cls = make_handler(self.svc)

    def tearDown(self):
        self.engine.close()

    def test_chat_routes_close_stream_wrappers_on_completion_and_errors(self):
        from unittest import mock
        from serve.live import LiveRequest
        from serve.prompt import PromptText, primed as real_primed

        class _CloseSpy:
            def __init__(self, inner, counts):
                self._inner = inner
                self._counts = counts

            def __iter__(self):
                return self

            def __next__(self):
                return next(self._inner)

            def close(self):
                self._counts.append("close")
                self._inner.close()

        class _FailWriter(io.BytesIO):
            def __init__(self, exc, prefix):
                super().__init__()
                self._exc = exc
                self._prefix = prefix

            def write(self, b):
                if self._exc is not None and b.startswith(self._prefix):
                    raise self._exc
                return super().write(b)

        endpoints = (
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10, "stream": True},
             "_openai", b"data: ", b"data: [DONE]\n\n", "openai_chunks", "openai_collect"),
            ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10, "stream": True},
             "_anthropic", b"event: ", b"event: message_stop\n", "anthropic_events", "anthropic_collect"),
        )
        cases = (
            ("normal", None, False),
            ("runtime_error", "runtime", False),
            ("write_broken_pipe", "write_os", True),
            ("header_broken_pipe", "header", True),
            ("header_value_error", "header_val", False),
            ("non_stream", "non_stream", False),
            ("non_stream_error", "non_stream_error", False),
        )
        for case, fail_mode, want_cancel in cases:
            for path, base_body, method_name, prefix, marker, gen_attr, collect_attr in endpoints:
                with self.subTest(case=case, path=path):
                    body = {**base_body, "stream": fail_mode not in ("non_stream", "non_stream_error")}
                    injected_exc = (
                        ValueError("bad header") if fail_mode == "header_val" else
                        RuntimeError("write failed") if fail_mode in ("runtime", "non_stream_error") else None
                    )
                    write_exc = BrokenPipeError("client gone") if fail_mode == "write_os" else (
                        injected_exc if fail_mode == "runtime" else None
                    )
                    header_exc = BrokenPipeError("client gone") if fail_mode == "header" else (
                        injected_exc if fail_mode == "header_val" else None
                    )
                    closed = threading.Event()
                    seen_cancel = []
                    spy_counts = []
                    kept_replays = []
                    kept_captured = []
                    kept_generation = []
                    kept_run = []
                    kept_engine = []
                    json_replies = []

                    def slow_gen(ids, max_new, sampling, cancel, embeddings=None, session=None, **kw):
                        try:
                            if isinstance(ids, PromptText):
                                ids.n = len(ids.ids())
                            yield None
                            for tid in self.tok.encode("abc"):
                                yield tid
                        finally:
                            seen_cancel.append(cancel.is_set())
                            closed.set()

                    def tracked_engine_gen(*args, **kwargs):
                        gen = slow_gen(*args, **kwargs)
                        kept_engine.append(gen)
                        return gen

                    orig_run = self.svc.run
                    orig_capture = self.svc.monitor.capture
                    import serve.handler_chat as handler_chat_mod
                    orig_gen_fn = getattr(handler_chat_mod, gen_attr)
                    orig_collect_fn = getattr(handler_chat_mod, collect_attr)

                    def tracked_run(*args, **kwargs):
                        gen = orig_run(*args, **kwargs)
                        kept_run.append(gen)
                        return gen

                    def tracked_gen_fn(*args, **kwargs):
                        gen = orig_gen_fn(*args, **kwargs)
                        kept_generation.append(gen)
                        return gen

                    def tracked_capture(items, api):
                        cap = orig_capture(items, api)
                        kept_captured.append(cap)
                        return cap

                    def spy_primed(events, prompt):
                        replay = real_primed(events, prompt)
                        kept_replays.append(replay)
                        return _CloseSpy(replay, spy_counts)

                    def failing_collect(stream):
                        next(stream)
                        raise injected_exc

                    self.engine.reply.generate = tracked_engine_gen
                    h = object.__new__(self.handler_cls)
                    h.svc = self.svc
                    h.path = path
                    h.headers = {}
                    h.request_version = "HTTP/1.1"
                    h.client_address = ("127.0.0.1", 0)
                    h.wfile = _FailWriter(write_exc, prefix)
                    h.send_response = mock.Mock()
                    h.send_header = mock.Mock()
                    h.end_headers = mock.Mock(side_effect=header_exc)
                    h.live = None
                    h._open_live = lambda rid, req, *a: setattr(h, "live", LiveRequest(rid, None, None))
                    h._take_turn = lambda *a, **k: None
                    h._client_cancel = threading.Event
                    h._session_id = lambda req: None
                    h._pin_session = lambda: False
                    h._image_access = lambda: None
                    h._session_date_kw = lambda kw, req, session, pin=True: (kw, (lambda: None))
                    h._json = lambda code, obj, *a: json_replies.append((code, obj, list(spy_counts)))

                    self.svc.monitor.begin(path, body)
                    collect_target = failing_collect if fail_mode == "non_stream_error" else orig_collect_fn
                    try:
                        with mock.patch.object(self.svc, "run", tracked_run), \
                                mock.patch.object(self.svc.monitor, "capture", tracked_capture), \
                                mock.patch.object(handler_chat_mod, gen_attr, tracked_gen_fn), \
                                mock.patch.object(handler_chat_mod, collect_attr, collect_target), \
                                mock.patch("serve.handler_chat.primed", spy_primed):
                            if injected_exc is not None:
                                with self.assertRaises(type(injected_exc)) as ctx:
                                    getattr(h, method_name)(body)
                                self.assertIs(ctx.exception, injected_exc)
                            else:
                                getattr(h, method_name)(body)
                        was_closed = closed.is_set()
                        replay_frame = kept_replays[0].gi_frame
                        captured_frame = kept_captured[0].gi_frame
                        gen_frame = kept_generation[0].gi_frame
                        run_frame = kept_run[0].gi_frame
                        eng_frame = kept_engine[0].gi_frame
                        busy = self.svc.status["busy"]
                        got_fifo = self.svc.fifo.acquire(blocking=False)
                        if got_fifo:
                            self.svc.fifo.release()
                    finally:
                        for gen in kept_replays + kept_captured + kept_generation + kept_run + kept_engine:
                            gen.close()
                        self.svc.monitor.finish()

                    self.assertTrue(was_closed, f"engine generator stayed open on {case}")
                    self.assertIsNone(replay_frame, f"replay generator stayed open on {case}")
                    self.assertIsNone(captured_frame, f"monitor capture generator stayed open on {case}")
                    self.assertIsNone(gen_frame, f"API generator stayed open on {case}")
                    self.assertIsNone(run_frame, f"svc.run generator stayed open on {case}")
                    self.assertIsNone(eng_frame, f"engine generator frame stayed live on {case}")
                    self.assertEqual(seen_cancel, [want_cancel])
                    self.assertFalse(busy)
                    self.assertTrue(got_fifo)
                    self.assertEqual(spy_counts, ["close"])
                    if case == "normal":
                        wire = h.wfile.getvalue()
                        self.assertIn(marker, wire)
                        self.assertIn(b"c", wire)
                    elif case == "header_value_error":
                        self.assertEqual(json_replies, [])
                    elif case == "non_stream":
                        self.assertEqual(len(json_replies), 1)
                        self.assertEqual(json_replies[0][0], 200)
                        self.assertEqual(json_replies[0][2], ["close"])
                        reply = json_replies[0][1]
                        if path == "/v1/chat/completions":
                            msg = reply["choices"][0]["message"]
                            text = msg.get("content") or msg.get("reasoning_content")
                        else:
                            block = reply["content"][0]
                            text = block.get("text") or block.get("thinking")
                        self.assertEqual(text, "abc")


if __name__ == "__main__":
    unittest.main()
