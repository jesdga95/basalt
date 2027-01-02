"""Server pause: POST /pause refuses new requests at once, unloads on request; POST /wake resumes (no GPU needed)."""
import http.client
import json
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router, WAITING
from serve.service import Service
from serve.startup import RETRY_AFTER_S
from serve.tests import test_router
from serve.tests.test_sleep_control import ControlledEngine
from serve.util.text import ByteTokenizer


class PauseControl(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = ControlledEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(
            Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        self.router = Router([self.svc])
        self.httpd = serve(self.router, port=0)

    def tearDown(self):
        self.router.stop()
        self.httpd.shutdown()
        self.httpd.server_close()

    def call(self, method, path, body=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=10)
        try:
            conn.request(method, path, body=body, headers={"Content-Type": "application/json", **headers})
            response = conn.getresponse()
            return response.status, json.loads(response.read()), dict(response.getheaders())
        finally:
            conn.close()

    def post(self, path, body=b"{}", **headers):
        return self.call("POST", path, body, **headers)

    def get(self, path):
        return self.call("GET", path)

    def chat(self):
        return self.call("POST", "/v1/chat/completions", json.dumps(
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}).encode())

    def blocking_chat(self):
        """A chat request that blocks inside the engine until released: (started, release, results, worker)."""
        started, release = threading.Event(), threading.Event()
        original = self.engine.generate

        def delayed(*args, **kwargs):
            started.set()
            self.assertTrue(release.wait(5))
            yield from original(*args, **kwargs)

        results = []
        worker = threading.Thread(target=lambda: results.append(self.chat()))
        return started, release, results, worker, delayed

    def test_pause_refuses_new_requests_with_retry_after(self):
        self.assertEqual(self.post("/pause")[:2], (200, {"status": "paused"}))
        code, body, headers = self.chat()
        self.assertEqual(code, 503)
        self.assertEqual(headers.get("Retry-After"), str(RETRY_AFTER_S))
        self.assertEqual(body["error"]["type"], "server_error")
        self.assertIn("paused", body["error"]["message"])
        self.assertEqual(self.engine.wakes, 0)                    # the engine is never touched

    def test_running_request_finishes_while_paused(self):
        started, release, results, worker, delayed = self.blocking_chat()
        with mock.patch.object(self.engine, "generate", side_effect=delayed):
            worker.start()
            self.assertTrue(started.wait(5))
            self.assertEqual(self.post("/pause")[:2], (200, {"status": "paused"}))
            release.set()
            worker.join(10)
        self.assertEqual(results[0][0], 200)                      # the request that ran finished
        self.assertEqual(self.chat()[0], 503)                     # the next one is refused

    def test_a_turn_queued_before_the_pause_is_not_refused(self):
        with self.router.cv:
            self.router._unloading = self.svc                     # the model is held back: the turn waits behind it
            turn = self.router.join(self.svc)
        self.assertEqual(turn.state, WAITING)
        self.assertEqual(self.post("/pause")[:2], (200, {"status": "paused"}))
        with self.router.cv:
            self.assertEqual(turn.state, WAITING)                 # the gate refuses new arrivals, not this turn
            self.router._unloading = None
            self.router.cv.notify_all()
        self.router.leave(turn)

    def test_unload_waits_for_admitted_work_even_before_engine_entry(self):
        turn = self.router.join(self.svc)
        try:
            self.assertEqual(self.post("/pause", b'{"unload": true}')[:2],
                             (200, {"status": "paused", "unload": "busy"}))
            self.assertEqual(self.engine.closes, 0)
            self.assertEqual(self.chat()[0], 503)
        finally:
            self.router.leave(turn)
        self.assertEqual(self.post("/pause", b'{"unload": true}')[1]["unload"], "unloaded")

    def test_unload_waits_for_queued_preload(self):
        with mock.patch.object(self.router, "_start_worker"):
            self.router.preload(self.svc)
            self.assertEqual(self.router.pause(unload=True), "busy")
            self.assertEqual(self.engine.closes, 0)

    def test_pause_with_unload_unloads_the_model(self):
        self.assertEqual(self.post("/pause", b'{"unload": true}')[:2],
                         (200, {"status": "paused", "unload": "unloaded"}))
        self.assertEqual(self.engine.closes, 1)                   # the regular unload path ran
        code, _, headers = self.chat()
        self.assertEqual(code, 503)
        self.assertEqual(headers.get("Retry-After"), str(RETRY_AFTER_S))
        self.assertEqual(self.engine.wakes, 0)

    def test_unload_defers_while_a_request_runs(self):
        started, release, results, worker, delayed = self.blocking_chat()
        with mock.patch.object(self.engine, "generate", side_effect=delayed):
            worker.start()
            self.assertTrue(started.wait(5))
            try:
                self.assertEqual(self.post("/pause", b'{"unload": true}')[:2],
                                 (200, {"status": "paused", "unload": "busy"}))
            finally:
                release.set()
                worker.join(10)
        self.assertEqual(results[0][0], 200)
        self.assertEqual(self.post("/pause", b'{"unload": true}')[:2],
                         (200, {"status": "paused", "unload": "unloaded"}))
        self.assertEqual(self.engine.closes, 1)

    def test_wake_resumes_acceptance(self):
        self.post("/pause")
        self.assertEqual(self.chat()[0], 503)
        self.assertEqual(self.post("/wake")[:2], (200, {"status": "awake"}))
        self.assertEqual(self.chat()[0], 200)

    def test_busy_wake_preserves_pause(self):
        self.post("/pause")
        with mock.patch.object(self.svc, "wake", return_value="busy"):
            self.assertEqual(self.post("/wake")[0], 409)
        self.assertEqual(self.chat()[0], 503)

    def test_pause_during_wake_wins(self):
        self.post("/pause")

        def wake():
            self.router.pause()
            return "awake"

        with mock.patch.object(self.svc, "wake", side_effect=wake):
            self.post("/wake")
        self.assertEqual(self.chat()[0], 503)

    def test_pause_refuses_load_routes(self):
        self.post("/pause")
        for path in ("/load", "/v1/load", "/models/load"):
            with self.subTest(path=path):
                code, _, headers = self.post(path)
                self.assertEqual(code, 503)
                self.assertEqual(headers.get("Retry-After"), str(RETRY_AFTER_S))

    def test_repeated_pause_is_idempotent(self):
        for _ in range(2):
            self.assertEqual(self.post("/pause")[:2], (200, {"status": "paused"}))
        self.assertEqual(self.chat()[0], 503)
        self.assertEqual(self.post("/pause", b'{"unload": true}')[:2],
                         (200, {"status": "paused", "unload": "unloaded"}))
        self.assertEqual(self.engine.closes, 1)
        self.assertEqual(self.post("/wake")[:2], (200, {"status": "awake"}))
        self.assertEqual(self.chat()[0], 200)

    def test_per_model_wake_does_not_clear_the_server_pause(self):
        self.post("/pause")
        body = json.dumps({"model": self.svc.model}).encode()
        self.assertEqual(self.post("/wake", body)[:2], (200, {"status": "awake"}))
        self.assertEqual(self.chat()[0], 503)

    def test_status_reports_the_pause(self):
        self.assertNotIn("paused", self.get("/health")[1])
        self.assertNotIn("paused", self.get("/v1/status")[1])
        self.post("/pause")
        self.assertTrue(self.get("/health")[1]["paused"])
        self.assertTrue(self.get("/v1/status")[1]["paused"])
        self.post("/wake")
        self.assertNotIn("paused", self.get("/health")[1])
        self.assertNotIn("paused", self.get("/v1/status")[1])

    def test_controls_require_auth_and_safe_json_origin(self):
        self.assertEqual(self.post("/pause", **{"Origin": "https://foreign.invalid"})[0], 403)
        self.assertEqual(self.post("/pause", **{"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.post("/pause", b"[]")[0], 400)
        self.assertEqual(self.post("/pause", b"{bad")[0], 400)
        self.assertEqual(self.post("/pause", b'{"model": "x"}')[0], 400)
        self.assertEqual(self.post("/pause", b'{"unload": "yes"}')[0], 400)
        self.assertEqual(self.post("/pause", b'{"unload": true, "model": "x"}')[0], 400)
        self.assertEqual(self.post("/pause", b" " * (65536 + 1))[0], 413)
        self.svc.api_key = "test-key"
        self.assertEqual(self.post("/pause")[0], 401)
        self.assertEqual(self.post("/pause", Authorization="Bearer test-key")[0], 200)


class MultiModelPauseControl(test_router.Base):
    def test_targeted_wake_without_a_sleeping_engine_keeps_admission_paused(self):
        self.assertEqual(self.chat("A")[0], 200)
        status, body = self.post("/pause", {"unload": True})
        self.assertEqual((status, json.loads(body)), (200, {"status": "paused", "unload": "unloaded"}))

        status, body = self.post("/wake", {"gpu": 999})
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"]["message"], "GPU migration requires a sleeping engine")
        self.assertTrue(self.get("/health")[1]["paused"])
        self.assertEqual(self.chat("A")[0], 503)
        self.assertEqual(self.order(), [("start", "A"), ("end", "A")])

        status, body = self.post("/wake", {})
        self.assertEqual((status, json.loads(body)), (200, {"status": "awake"}))
        self.assertEqual(self.chat("A")[0], 200)


if __name__ == "__main__":
    unittest.main()
