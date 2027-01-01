"""POST /v1/cache/clear and ProcessEngine.clear_cache: the engine's CACHE answer rides its own queue, so the lines of a
request in flight are never disturbed by it."""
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
FIGURES = {"conversations": 3, "ram_mib": 120, "disk_conversations": 2, "disk_mib": 900}


class CacheClearRoute(unittest.TestCase):
    """200 with the engine's figures, 409 an engine that cannot or refuses, 504 no answer, 503 a dead engine."""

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
        req = urllib.request.Request(self.base + "/v1/cache/clear", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_an_engine_without_a_cache_refuses_409(self):
        status, body = self.post()
        self.assertEqual(status, 409)
        self.assertIn("no conversation cache", body["error"]["message"])

    def test_the_figures_answer_200_with_each_models_row(self):
        self.engine.clear_cache = lambda: dict(FIGURES)
        status, body = self.post()
        self.assertEqual(status, 200)
        self.assertEqual({k: body[k] for k in FIGURES}, FIGURES)
        self.assertEqual(body["status"], "ok")
        self.assertEqual([r["status"] for r in body["models"]], ["ok"])
        self.assertEqual({k: body["models"][0][k] for k in FIGURES}, FIGURES)

    def test_a_refusal_is_409_no_answer_504_and_a_dead_engine_503(self):
        for exc, code in ((ValueError("the engine refused"), 409),
                          (TimeoutError("the engine did not answer the CACHE CLEAR command"), 504),
                          (EngineDied("the engine is not running"), 503)):
            with self.subTest(code=code):
                self.engine.clear_cache = lambda exc=exc: (_ for _ in ()).throw(exc)
                status, body = self.post()
                self.assertEqual((status, body["error"]["message"]), (code, str(exc)))


class ProcessClearCache(unittest.TestCase):
    """ProcessEngine.clear_cache with a fake engine: the reply goes to cache_q, never to the reply queues."""

    def fake(self):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ended = False
        e.lines = queue.Queue()
        e.prompt_q = queue.Queue()
        e.slot_q = []
        e.trace_q = queue.Queue()
        e.cache_q = queue.Queue()
        e.cache_lock = threading.Lock()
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
            e.cache_q.put(line)
        threading.Thread(target=later, daemon=True).start()

    def test_the_figures_end_the_call(self):
        e = self.fake()
        self.answer_after_the_send(e, "CACHE conversations=3 ram_mib=120 disk_conversations=2 disk_mib=900\n")
        self.assertEqual(e.clear_cache(timeout=5), FIGURES)
        self.assertEqual(self.writes, ["CACHE CLEAR\n"])

    def test_an_err_reply_raises_the_engines_why(self):
        e = self.fake()
        self.answer_after_the_send(e, "CACHE ERR the cache is off\n")
        with self.assertRaisesRegex(ValueError, "cache is off"):
            e.clear_cache(timeout=5)

    def test_no_answer_times_out_and_a_stale_answer_is_dropped(self):
        e = self.fake()
        with self.assertRaises(TimeoutError):
            e.clear_cache(timeout=0.2)
        self.writes.clear()
        e.cache_q.put("CACHE conversations=9 ram_mib=9 disk_conversations=9 disk_mib=9\n")   # an earlier call's late answer
        self.answer_after_the_send(e, "CACHE conversations=0 ram_mib=0 disk_conversations=0 disk_mib=0\n")
        self.assertEqual(e.clear_cache(timeout=5)["conversations"], 0)

    def test_retry_waits_for_the_outstanding_clear_before_sending(self):
        e = self.fake()
        with self.assertRaises(TimeoutError):
            e.clear_cache(timeout=0.01)
        with self.assertRaises(TimeoutError):
            e.clear_cache(timeout=0.01)
        self.assertEqual(self.writes, ["CACHE CLEAR\n"])
        self.writes.clear()
        waiting = threading.Event()
        get = e.cache_q.get

        def blocked(**kwargs):
            waiting.set()
            return get(**kwargs)

        def late():
            if waiting.wait(5):
                e.cache_q.put("CACHE conversations=9\n")

        e.cache_q.get = blocked
        threading.Thread(target=late, daemon=True).start()
        self.answer_after_the_send(e, "CACHE conversations=0\n")
        self.assertEqual(e.clear_cache(timeout=5)["conversations"], 0)
        self.assertEqual(self.writes, ["CACHE CLEAR\n"])

    def test_retry_discards_a_late_error_and_respects_eof(self):
        for late in ("CACHE ERR earlier refusal\n", None):
            e = self.fake()
            with self.assertRaises(TimeoutError):
                e.clear_cache(timeout=0.01)
            self.writes.clear()
            e.cache_q.put(late)
            if late is None:
                with self.assertRaises(EngineDied):
                    e.clear_cache(timeout=1)
                self.assertFalse(self.writes)
            else:
                self.answer_after_the_send(e, "CACHE conversations=0\n")
                self.assertEqual(e.clear_cache(timeout=1), {"conversations": 0})

    def test_the_eof_sentinel_raises_engine_died(self):
        e = self.fake()
        self.answer_after_the_send(e, None)
        with self.assertRaises(EngineDied):
            e.clear_cache(timeout=5)

    def test_a_cache_line_while_a_request_flows_leaves_its_lines_untouched(self):
        e = self.fake()

        class Out:
            def __iter__(self):
                yield "T 5\n"
                yield "CACHE conversations=1 ram_mib=2 disk_conversations=0 disk_mib=0\n"
                yield "DONE 1 1 1.0 1.0 stop\n"

        e.proc.stdout = Out()
        threading.Thread(target=e._pump, daemon=True).start()
        self.assertEqual([e.lines.get(timeout=5), e.lines.get(timeout=5)], ["T 5\n", "DONE 1 1 1.0 1.0 stop\n"])
        self.assertEqual(e.cache_q.get(timeout=5), "CACHE conversations=1 ram_mib=2 disk_conversations=0 disk_mib=0\n")


if __name__ == "__main__":
    unittest.main()
