"""POST /v1/trace and ProcessEngine.trace: the flight recorder's answer rides its own queue, so a request's
lines are never disturbed by it, also while the request decodes."""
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
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.httpd.server_close)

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


if __name__ == "__main__":
    unittest.main()
