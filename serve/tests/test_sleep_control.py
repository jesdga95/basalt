"""External GPU ownership: explicit sleep/wake, admission, and failures (no GPU needed)."""
import http.client
import json
import socket
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.errors import EngineDied, GpuBusy
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service_core import RamShort
from serve.router import Router
from serve.service import Service
from serve.tests.test_sleep import SleepyEngine
from serve.util.text import ByteTokenizer


class ControlledEngine(SleepyEngine):
    def __init__(self, tok):
        super().__init__(tok)
        self.up, self.discards, self.starts = True, 0, 0

    def alive(self):
        return self.up

    def discard(self):
        self.discards += 1
        self.up, self.asleep = False, False

    def restart(self, tries=3):
        self.starts += 1
        self.up, self.unloaded = True, False


class SleepControl(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = ControlledEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(
            Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        self.ram = mock.patch.object(self.svc, "_sleep_fits", return_value=None)
        self.ram.start()
        self.router = Router([self.svc])
        self.httpd = serve(self.router, port=0)

    def tearDown(self):
        self.router.stop()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.ram.stop()

    def post(self, path, body=b"{}", **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=5)
        try:
            conn.request("POST", path, body=body, headers={"Content-Type": "application/json", **headers})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_idempotence_and_explicit_wake(self):
        for _ in range(2):
            self.assertEqual(self.post("/sleep"), (200, {"status": "asleep"}))
        self.assertEqual((self.engine.sleeps, self.engine.wakes), (1, 0))
        self.assertTrue(self.svc.v1_status()["external_sleep"])
        self.assertFalse(self.svc.v1_status()["auto_load"])
        self.assertEqual(self.post("/load")[0], 503)
        self.assertEqual(self.post("/v1/chat/completions", json.dumps({
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}).encode())[0], 503)
        self.assertEqual(self.engine.wakes, 0)
        for _ in range(2):
            self.assertEqual(self.post("/wake"), (200, {"status": "awake"}))
        self.assertEqual((self.engine.sleeps, self.engine.wakes), (1, 1))
        self.assertFalse(self.svc.external_sleep)

    def test_busy_does_not_sleep_or_hold_ownership(self):
        turn = self.router.join(self.svc)
        try:
            code, body = self.post("/sleep")
            self.assertEqual((code, body["status"]), (409, "busy"))
            self.assertEqual(body["reason"], "another model is swapping, unloading or serving a request")
            self.assertEqual(self.engine.sleeps, 0)
            self.assertIsNone(self.router.external_sleep)
        finally:
            self.router.leave(turn)

    def test_sleep_waits_for_granted_and_queued_turns_and_refuses_new_work(self):
        self.router.max_queue = 1
        first = self.router.join(self.svc, generation=True)
        second = self.router.join(self.svc, generation=True)
        self.assertFalse(self.router.wait(second, 0))
        result, waiting = [], threading.Event()
        wait_for = self.router.cv.wait_for

        def drain(predicate, timeout):
            waiting.set()
            return wait_for(predicate, timeout)

        worker = threading.Thread(target=lambda: result.append(self.post("/sleep", b'{"wait_s": 4}')))
        with mock.patch.object(self.router.cv, "wait_for", side_effect=drain):
            worker.start()
            try:
                self.assertTrue(waiting.wait(2))
                self.assertEqual(self.post("/load")[0], 503)
                self.assertEqual(self.post("/wake")[0], 409)
                self.assertEqual(self.post("/sleep", b'{"wait_s": 1}')[0], 409)
                self.router.leave(first)
                first = None
                self.assertTrue(self.router.wait(second, 2))
                self.assertEqual(self.engine.sleeps, 0)
                self.assertEqual(self.post("/load")[0], 503)
            finally:
                if first is not None:
                    self.router.leave(first)
                self.router.leave(second)
                worker.join(5)
        self.assertEqual(result, [(200, {"status": "asleep"})])
        self.assertEqual(self.engine.sleeps, 1)
        self.assertEqual(self.post("/load")[0], 503)
        self.assertEqual(self.post("/wake")[0], 200)

    def test_sleep_timeout_reopens_admission_without_a_wake(self):
        turn = self.router.join(self.svc)
        try:
            code, body = self.post("/sleep", b'{"wait_s": 0.01}')
            self.assertEqual((code, body["status"]), (409, "busy"))
            self.assertEqual(self.engine.sleeps, 0)
            other = self.router.join(self.svc)
            try:
                self.assertTrue(self.router.wait(other, 0))
            finally:
                self.router.leave(other)
        finally:
            self.router.leave(turn)
        self.assertEqual(self.post("/sleep", b'{"wait_s": 0}')[0], 200)

    def test_wait_is_bounded_and_only_for_sleep_of_all_models(self):
        for value in (True, None, -1, 3601, "2", [], {}, float("nan"), float("inf"), 10 ** 400):
            with self.subTest(value=value):
                self.assertEqual(self.post("/sleep", json.dumps({"wait_s": value}))[0], 400)
        self.assertEqual(self.post("/sleep", b'{"wait_s": 1, "model": "A"}')[0], 400)
        self.assertEqual(self.post("/wake", b'{"wait_s": 1}')[0], 400)
        self.assertEqual(self.post("/sleep", b'{"wait_s": 3600}')[0], 200)

    def test_shutdown_interrupts_a_waiting_sleep(self):
        turn = self.router.join(self.svc)
        result, waiting = [], threading.Event()
        wait_for = self.router.cv.wait_for

        def drain(predicate, timeout=None):
            waiting.set()
            return wait_for(predicate, timeout)

        worker = threading.Thread(target=lambda: result.append(self.post("/sleep", b'{"wait_s": 4}')))
        with mock.patch.object(self.router.cv, "wait_for", side_effect=drain):
            worker.start()
            try:
                self.assertTrue(waiting.wait(2))
                self.router.stop()
                worker.join(2)
                self.assertFalse(worker.is_alive())
                self.assertEqual(result[0][0], 409)
                self.assertEqual(self.engine.sleeps, 0)
            finally:
                self.router.leave(turn)
                worker.join(5)

    def test_sleep_waits_for_an_unload_started_during_the_drain(self):
        other = Service(ControlledEngine(self.svc.tok), self.svc.tok, self.svc.template, model_name="B")
        router = Router([self.svc, other], max_loaded=2)
        router.active.update({self.svc: None, other: None})
        turn = router.join(self.svc)
        self.assertTrue(router.wait(turn, 0))
        result, draining, checked = [], threading.Event(), threading.Event()
        wait_for = router.cv.wait_for

        def drain(predicate, timeout):
            def check():
                done = predicate()
                (draining if router.running else checked).set()
                return done
            return wait_for(check, timeout)

        def unload():
            router.leave(turn)
            self.assertTrue(checked.wait(2))   # sleep saw the last turn leave while B was still unloading

        worker = threading.Thread(target=lambda: result.append(router.sleep_control(wait_s=4)))
        with mock.patch.object(router.cv, "wait_for", side_effect=drain), \
                mock.patch.object(other.engine, "unload", side_effect=unload):
            worker.start()
            try:
                self.assertTrue(draining.wait(2))
                self.assertEqual(router.unload(other), "unloaded")
            finally:
                worker.join(5)
        self.assertEqual(result, ["asleep"])
        self.assertEqual((self.engine.sleeps, other.engine.sleeps), (1, 0))

    def test_sleep_checks_service_queue_and_control_lock(self):
        self.svc.status["queued"] = 1
        self.assertEqual(self.post("/sleep")[0], 409)
        self.svc.status["queued"] = 0
        self.engine.batch, self.engine.ctl = 1, threading.Lock()
        self.engine.ctl.acquire()
        try:
            self.assertEqual(self.post("/sleep")[0], 409)
        finally:
            self.engine.ctl.release()
        self.assertEqual(self.engine.sleeps, 0)

    def test_ram_unsupported_and_dead_engine_are_not_success(self):
        with mock.patch.object(self.svc, "_sleep_fits", return_value=RamShort(1, 2, 3)):
            code, body = self.post("/sleep")
            self.assertEqual((code, body["status"], body["reason"]), (503, "no ram", "the GPU state would not fit in RAM"))
        with mock.patch.object(self.engine, "can_sleep", return_value=False):
            code, body = self.post("/sleep")
            self.assertEqual((code, body["status"]), (501, "unsupported"))
        self.engine.up = False
        self.assertEqual(self.post("/sleep"), (503, {"status": "not loaded"}))
        self.assertIsNone(self.router.external_sleep)

    def test_no_ram_refusal_carries_the_numbers(self):
        self.ram.stop()                                  # the real RAM check, not setUp's stand-in
        with mock.patch.object(self.svc, "used_vram_mib", return_value=13724), \
                mock.patch("serve.service_sleep.available_ram_mib", return_value=9551):
            code, body = self.post("/sleep")
        self.assertEqual(code, 503)
        self.assertEqual(body["status"], "no ram")
        self.assertEqual({k: body[k] for k in ("ram_free_mib", "state_mib", "keep_mib")},
                         {"ram_free_mib": 9551, "state_mib": 13724, "keep_mib": 8192})
        self.assertIn("reason", body)
        self.assertEqual(self.engine.sleeps, 0)

    def test_busy_refusal_says_why(self):
        self.svc.status["queued"] = 1
        code, body = self.post("/sleep")
        self.assertEqual((code, body["status"]), (409, "busy"))
        self.assertEqual(body["reason"], "a request is running or queued")

    def test_failed_wake_keeps_automatic_admission_blocked(self):
        self.post("/sleep")
        self.engine.parked = {0: 30000}
        self.svc.WAKE_VRAM_WAIT_S = 0
        with mock.patch("serve.service_load.vram.free_mib", return_value=100), \
                mock.patch("serve.service_load.vram.holders", return_value="another process"):
            self.assertEqual(self.post("/wake")[0], 503)
        self.assertTrue(self.engine.asleep)
        self.assertTrue(self.svc.external_sleep)
        self.assertEqual(self.post("/load")[0], 503)
        self.assertEqual(self.engine.wakes, 0)
        with mock.patch("serve.service_load.vram.free_mib", return_value=40000):
            self.assertEqual(self.post("/wake")[0], 200)

    def second_loaded_model(self):
        other = Service(ControlledEngine(self.svc.tok), self.svc.tok, self.svc.template, model_name="B")
        self.enterContext(mock.patch.object(other, "_sleep_fits", return_value=None))
        other.gpu_index = 1
        self.router.max_loaded = 2
        self.router.services.append(other)
        self.router.engines.append(other)
        self.router.active[other] = None
        return other

    def test_sleep_after_partial_wake_checks_both_models(self):
        other = self.second_loaded_model()
        self.assertEqual(self.post("/sleep")[0], 200)
        with other.fifo:
            self.assertEqual(self.post("/wake")[0], 409)
        self.assertFalse(self.engine.asleep)
        self.assertTrue(other.engine.asleep)
        self.assertEqual(self.post("/load")[0], 503)
        self.assertEqual(self.post("/sleep"), (200, {"status": "asleep"}))
        self.assertTrue(self.engine.asleep)
        self.assertTrue(other.engine.asleep)
        self.assertEqual(self.post("/wake")[0], 200)
        self.assertFalse(self.engine.asleep)
        self.assertFalse(other.engine.asleep)

    def test_wake_retry_keeps_both_models_held_and_skips_an_idle_replica(self):
        other = self.second_loaded_model()
        idle = Service(ControlledEngine(self.svc.tok), self.svc.tok, self.svc.template, model_name=self.svc.model)
        idle.engine.up, idle.gpu_index = False, 2
        self.router.engines.append(idle)
        self.router.pools[self.svc] = (self.svc, idle)
        self.router.primary.update({self.svc: self.svc, idle: self.svc})
        self.assertEqual(self.post("/sleep")[0], 200)
        with mock.patch.object(other, "ensure_loaded", side_effect=GpuBusy("in use")):
            self.assertEqual(self.post("/wake")[0], 503)
        self.assertFalse(self.engine.asleep)
        self.assertTrue(self.svc.external_sleep)
        self.assertTrue(other.external_sleep)
        self.assertFalse(idle.external_sleep)
        self.assertEqual(self.post("/wake")[0], 200)
        self.assertEqual((self.engine.wakes, other.engine.wakes), (1, 1))
        self.assertEqual(idle.engine.starts, 0)
        self.assertFalse(idle.loaded())
        self.assertIsNone(self.router.external_sleep)

    def test_busy_sleep_preserves_only_an_existing_hold(self):
        other = self.second_loaded_model()
        with other.fifo:
            self.assertEqual(self.post("/sleep")[0], 409)
        self.assertIsNone(self.router.external_sleep)
        self.assertFalse(self.svc.external_sleep)
        self.assertEqual(self.post("/sleep")[0], 200)
        with other.fifo:
            self.assertEqual(self.post("/sleep")[0], 409)
        self.assertEqual(self.post("/load")[0], 503)
        self.assertEqual(self.post("/wake")[0], 200)
        self.assertIsNone(self.router.external_sleep)

    def test_failed_sleep_does_not_report_release(self):
        with mock.patch.object(self.engine, "sleep", side_effect=EngineDied("checkpoint failed")):
            self.assertEqual(self.post("/sleep")[0], 503)
        self.assertIsNone(self.router.external_sleep)
        self.assertFalse(self.svc.external_sleep)

    def test_sidecar_is_released_and_failure_stays_latched(self):
        self.svc.vision = mock.Mock()
        self.svc.vision.unload.side_effect = EngineDied("encoder would not stop")
        self.assertEqual(self.post("/sleep")[0], 503)
        self.assertTrue(self.svc.external_sleep)
        self.assertIs(self.router.external_sleep, self.svc)
        self.assertEqual(self.post("/load")[0], 503)

    def test_unload_and_shutdown_never_restore_external_gpu_state(self):
        self.post("/sleep")
        self.assertEqual(self.post("/unload")[0], 200)
        self.assertEqual(self.engine.discards, 1)
        self.assertEqual(self.engine.wakes, 0)
        self.assertEqual(self.post("/load")[0], 503)
        self.assertEqual(self.post("/wake")[0], 200)
        self.assertEqual(self.engine.starts, 1)
        self.post("/sleep")
        self.router.stop()
        self.assertEqual(self.engine.discards, 2)
        self.assertEqual(self.engine.wakes, 0)

    def test_controls_require_auth_and_safe_json_origin(self):
        for path in ("/sleep", "/wake"):
            self.assertEqual(self.post(path, **{"Origin": "https://foreign.invalid"})[0], 403)
            self.assertEqual(self.post(path, **{"Content-Type": "text/plain"})[0], 415)
            self.assertEqual(self.post(path, b"[]")[0], 400)
            self.assertEqual(self.post(path, b"{bad")[0], 400)
            self.assertEqual(self.post(path, b'{"model":"other","x":1}')[0], 400)
            self.assertEqual(self.post(path, b'{"model":"other"}')[0], 404)    # one model, by name
            self.assertEqual(self.post(path, b" " * (65536 + 1))[0], 413)
        self.svc.api_key = "test-key"
        for path in ("/sleep", "/wake"):
            self.assertEqual(self.post(path)[0], 401)
            self.assertEqual(self.post(path, Authorization="Bearer test-key")[0], 200)

    def test_new_turn_during_checkpoint_is_refused_and_cannot_wake(self):
        started, release = threading.Event(), threading.Event()
        old_sleep = self.engine.sleep
        def delayed(**kwargs):
            started.set()
            self.assertTrue(release.wait(5))
            return old_sleep(**kwargs)
        result = []
        with mock.patch.object(self.engine, "sleep", side_effect=delayed):
            worker = threading.Thread(target=lambda: result.append(self.post("/sleep")))
            worker.start()
            try:
                self.assertTrue(started.wait(5))
                turn = self.router.join(self.svc)
                with self.assertRaises(GpuBusy):
                    self.router.wait(turn, 0)
                self.router.leave(turn)
                self.assertEqual(self.post("/wake")[0], 409)
            finally:
                release.set()
                worker.join(5)
        self.assertEqual(result, [(200, {"status": "asleep"})])
        self.assertEqual(self.engine.wakes, 0)

    def test_a_disconnected_controller_does_not_abandon_the_transition(self):
        for path, method in (("/sleep", "sleep"), ("/wake", "wake")):
            started, release, done = threading.Event(), threading.Event(), threading.Event()
            original = getattr(self.engine, method)
            def delayed(**kwargs):
                started.set()
                self.assertTrue(release.wait(5))
                try:
                    return original(**kwargs)
                finally:
                    done.set()
            with mock.patch.object(self.engine, method, side_effect=delayed):
                client = socket.create_connection(self.httpd.server_address, timeout=5)
                client.sendall((f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                                "Content-Type: application/json\r\nContent-Length: 2\r\n\r\n{}").encode())
                try:
                    self.assertTrue(started.wait(5))
                    client.close()
                finally:
                    release.set()
                self.assertTrue(done.wait(5))
                with self.router.cv:
                    self.assertTrue(self.router.cv.wait_for(lambda: not self.router._sleep_control, timeout=5))
            self.assertEqual(self.svc.external_sleep, path == "/sleep")
            self.assertEqual(self.post(path)[0], 200)     # the lost response is safely retried

    def test_failed_restore_and_reload_leave_the_hold_in_place(self):
        self.post("/sleep")
        def failed_restore(**kwargs):
            self.engine.asleep, self.engine.up = False, False
            raise EngineDied("driver restore failed")
        with mock.patch.object(self.engine, "wake", side_effect=failed_restore), \
                mock.patch.object(self.engine, "restart", side_effect=EngineDied("reload failed")):
            self.assertEqual(self.post("/wake")[0], 503)
        self.assertTrue(self.svc.external_sleep)
        self.assertIs(self.router.external_sleep, self.svc)
        self.assertEqual(self.post("/load")[0], 503)
        self.assertEqual(self.post("/wake")[0], 200)

    def test_other_models_cannot_swap_while_external_owner_holds_gpu(self):
        self.router.services.append(mock.Mock())
        self.post("/sleep")
        other = self.router.services[1]
        turn = self.router.join(other)
        with self.assertRaises(GpuBusy):
            self.router.wait(turn, 0)
        self.router.leave(turn)
        with self.assertRaises(GpuBusy):
            self.router.preload(other)
        self.assertEqual(self.router.swaps, 0)
        self.router.current = None
        self.assertIs(self.router.shown(), self.svc)
        self.assertEqual(self.post("/wake")[0], 200)
        self.router.current = None
        self.assertEqual(self.post("/wake"), (503, {"status": "not loaded"}))
        self.router.services.pop()


if __name__ == "__main__":
    unittest.main()
