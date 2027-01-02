"""POST /v1/vram while requests decode: queued (202), applied at the first gap, the newest one wins, new requests wait.
While the model sleeps (its process suspended) the engine is not told: the reserve applies at the wake."""
import http.client
import json
import threading
import unittest
from unittest import mock

from serve.engine.errors import EngineDied
from serve.tests.test_concurrency import Slots


class VramQueue(Slots):
    N = 2

    def setUp(self):
        self.seen = []                                   # the requests decoding when the engine was told to resize
        self.start({"slow": "x" * 60}, delay=0.02)

        def vram(reserve_mib):
            if self.engine.busy:
                raise ValueError("VRAM: not while batch slots are decoding")
            self.seen.append(reserve_mib)
            self.runs_at_apply = len(self.engine.requests)
            return {"reserve_mib": reserve_mib, "vram_free_mib": 1000, "expert_slots": 1}
        self.engine.vram = vram

    def vram(self, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            c.request("POST", "/v1/vram", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def decoding(self):
        ts, _ = self.run_all([lambda: self.chat("slow")])
        self.wait_for(lambda: self.engine.busy == 1, "a request decodes")
        return ts[0]

    def test_idle_applies_at_once(self):
        status, body = self.vram({"reserve_mib": 4096})
        self.assertEqual((status, body["status"]), (200, "ok"))
        self.assertEqual(self.seen, [4096])
        self.assertIsNone(self.get("/v1/status")["vram"]["pending"])

    def test_replaced_post_does_not_take_replacement_error(self):
        apply = self.svc._apply_vram
        entered, resume = threading.Event(), threading.Event()

        def delay_second(wait, *args):
            if threading.current_thread() is second:
                entered.set()
                resume.wait(5)
            else:
                second.start()
                self.assertTrue(entered.wait(5))
            return apply(wait, *args)

        errors = []

        def replace():
            try:
                self.svc.vram(0)
            except ValueError as e:
                errors.append(str(e))

        second = threading.Thread(target=replace)
        with mock.patch.object(self.svc, "_apply_vram", delay_second), \
                mock.patch.object(self.engine, "vram", side_effect=ValueError("below floor")):
            try:
                first = self.svc.vram(512)
            finally:
                resume.set()
                second.join(5)
        self.assertEqual((first["status"], first["reserve_mib"]), ("pending", 512))
        self.assertIsNone(self.svc.vram_worker)
        self.assertEqual(errors, ["below floor"])

    def test_completed_replacement_is_not_the_first_posts_result(self):
        apply = self.svc._apply_vram

        def replace(wait, job):
            if job["reserve_mib"] == 512:
                self.assertEqual(self.svc.vram(1024)["status"], "ok")
            return apply(wait, job)

        with mock.patch.object(self.svc, "_apply_vram", replace):
            first = self.svc.vram(512)
        self.assertEqual((first["status"], first["reserve_mib"]), ("pending", 512))
        self.assertEqual(self.seen, [1024])
        self.assertIsNone(self.svc.vram_worker)

    def test_stopped_service_rejects_idle_and_busy_resizes(self):
        self.svc.stop()
        with self.assertRaises(EngineDied):
            self.svc.vram(512)
        with self.svc.fifo, self.assertRaises(EngineDied):
            self.svc.vram(1024)
        self.assertEqual(self.seen, [])
        self.assertIsNone(self.svc.vram_state()["pending"])

    def test_shutdown_during_busy_attempt_retires_job(self):
        apply = self.svc._apply_vram

        def stopping(wait, job):
            result = apply(wait, job)
            self.svc.stop()
            return result

        with self.svc.fifo, mock.patch.object(self.svc, "_apply_vram", stopping), self.assertRaises(EngineDied):
            self.svc.vram(512)
        self.assertIsNone(self.svc.vram_state()["pending"])
        self.assertIsNone(self.svc.vram_worker)

    def test_worker_drains_replacement_after_unexpected_engine_error(self):
        resize = self.engine.vram
        replies = []

        def fail_first(reserve):
            if reserve == 512:
                replies.append(self.svc.vram(1024))
                raise OSError("engine pipe closed")
            return resize(reserve)

        self.svc.vram_worker = threading.current_thread()
        self.svc.vram_queued = {"reserve_mib": 512}
        with mock.patch.object(self.engine, "vram", fail_first):
            self.svc._vram_worker()
        self.assertEqual(replies[0]["status"], "pending")
        self.assertEqual(self.seen, [1024])
        self.assertIsNone(self.svc.vram_state()["pending"])
        self.assertIsNone(self.svc.vram_worker)

    def test_exiting_worker_leaves_new_worker_in_place(self):
        cv = self.svc.vram_cv
        successor = threading.Thread()
        self.svc.vram_worker = threading.current_thread()

        def release(*args):
            cv.release()
            if guard.__exit__.call_count == 1:
                with cv:
                    self.svc.vram_worker = successor

        with mock.patch.object(self.svc, "vram_cv", wraps=cv) as guard:
            guard.__enter__.side_effect = cv.acquire
            guard.__exit__.side_effect = release
            self.svc._vram_worker()
        self.assertIs(self.svc.vram_worker, successor)

    def test_completed_job_is_gone_at_fifo_release(self):
        fifo = self.svc.fifo
        retried = False

        def release():
            nonlocal retried
            fifo.release()
            if not retried:
                retried = True
                self.svc._apply_vram(0.2)

        with mock.patch.object(self.svc, "fifo", acquire=fifo.acquire, release=release):
            self.svc.vram(512)
        self.assertEqual(self.seen, [512])

    def test_worker_exception_cannot_restore_an_old_error(self):
        apply = self.svc._apply_vram

        def race(wait, *args):
            if not wait:
                return apply(wait, *args)
            try:
                with mock.patch.object(self.engine, "vram", side_effect=ValueError("old")):
                    apply(wait)
            except ValueError:
                self.svc.vram(512)
                raise

        self.svc.vram_queued = {"reserve_mib": 0}
        with mock.patch.object(self.svc, "_apply_vram", race):
            self.svc._vram_worker()
        self.assertIsNone(self.svc.vram_state()["error"])

    def test_busy_is_queued_then_applied_at_the_gap(self):
        t = self.decoding()
        status, body = self.vram({"reserve_mib": 4096})
        self.assertEqual((status, body["status"], body["reserve_mib"]), (202, "pending", 4096))
        self.assertEqual(self.seen, [])
        self.assertEqual(self.get("/v1/status")["vram"]["pending"], {"reserve_mib": 4096})
        t.join(15)
        self.wait_for(lambda: self.seen == [4096], "applied once the request ended")
        state = self.get("/v1/status")["vram"]
        self.assertIsNone(state["pending"])
        self.assertEqual(state["applied"]["reserve_mib"], 4096)

    def test_a_later_post_replaces_a_pending_one(self):
        t = self.decoding()
        self.assertEqual(self.vram({"reserve_mib": 1000})[0], 202)
        status, body = self.vram({"reserve_mib": None})
        self.assertEqual((status, body["replaced"]), (202, True))
        self.assertEqual(self.get("/v1/status")["vram"]["pending"], {"reserve_mib": None})
        t.join(15)
        self.wait_for(lambda: self.seen == [None], "only the newest applied")

    def test_a_bad_body_is_400_even_when_busy(self):
        t = self.decoding()
        for bad in ({"reserve_mib": "big"}, {"reserve_mib": -1}, {"reserve_mib": True}):
            self.assertEqual(self.vram(bad)[0], 400, bad)
        self.assertIsNone(self.get("/v1/status")["vram"]["pending"])
        t.join(15)

    def test_requests_arriving_meanwhile_wait_for_the_resize(self):
        first = self.decoding()
        self.assertEqual(self.vram({"reserve_mib": 2048})[0], 202)
        order = []
        ts, res = self.run_all([lambda: (self.chat("slow"), order.append("second"))])
        self.wait_for(lambda: self.seen == [2048], "applied once the first request ended")
        first.join(15)
        ts[0].join(20)
        self.assertEqual(order, ["second"])
        # no run of the second request had started when the engine was told to resize
        self.assertLess(self.runs_at_apply, len(self.engine.requests))
        self.assertEqual(self.seen, [2048])

    def test_cancelled_sleep_override_does_not_resize_on_wake(self):
        self.engine.asleep, self.engine.restore_s = True, 0.0
        self.engine.wake = lambda **kw: setattr(self.engine, "asleep", False)
        self.svc.vram(1024)
        self.svc.vram(None)
        with self.svc.fifo:
            self.assertTrue(self.svc._wake())
        self.assertEqual(self.seen, [])

    def test_failed_reset_reports_startup_reserve_and_retries(self):
        self.svc.vram(3000)
        self.engine.asleep, self.engine.restore_s = True, 0.0
        self.engine.wake = lambda **kw: setattr(self.engine, "asleep", False)
        for reserve in (None, 4000, None):
            self.svc.vram(reserve)
        with self.svc.fifo:
            with mock.patch.object(self.engine, "vram", side_effect=ValueError("busy")), mock.patch("builtins.print") as log:
                self.assertTrue(self.svc._wake())
                self.assertIn("startup VRAM reserve", str(log.call_args))
            self.engine.asleep = True
            self.assertTrue(self.svc._wake())
        self.assertEqual(self.seen, [3000, None])

    def test_reset_while_asleep_restores_startup_reserve_once(self):
        self.assertEqual(self.vram({"reserve_mib": 3000})[0], 200)
        self.engine.asleep, self.engine.restore_s = True, 0.0

        def wake(vram_check):
            self.engine.asleep = False

        self.engine.wake = wake
        self.assertEqual(self.vram({"reserve_mib": None})[1]["status"], "asleep")
        self.assertEqual(self.seen, [3000])
        with self.svc.fifo:
            self.assertTrue(self.svc._wake())
            self.assertEqual(self.seen, [3000, None])
            self.engine.asleep = True
            self.assertTrue(self.svc._wake())
        self.assertEqual(self.seen, [3000, None])

    def test_asleep_waits_for_the_wake(self):
        self.engine.asleep, self.engine.restore_s = True, 0.0

        def wake(timeout=120.0, vram_check=None):
            self.engine.asleep = False
        self.engine.wake = wake
        status, body = self.vram({"reserve_mib": 3000})
        self.assertEqual((status, body["status"], body["reserve_mib"]), (200, "asleep", 3000))
        self.assertEqual(self.seen, [])                  # a suspended engine is never sent a command
        self.assertIsNone(self.get("/v1/status")["vram"]["pending"])
        self.chat("slow")                                # the request wakes it
        self.assertEqual(self.seen, [3000])

    def test_worker_failure_re_raises_instead_of_returning_ok(self):
        # If the background worker grabs and fails our queued resize before vram() re-checks vram_queued,
        # vram() must re-raise that failure (400/503), never return HTTP 200 "ok".
        for exc, code in ((ValueError("VRAM: --vram-elastic is off"), 400), (EngineDied("engine died"), 503)):
            with self.subTest(code=code):
                self.svc.vram_applied = {"reserve_mib": 1024, "at": 1}
                real_apply = self.svc._apply_vram

                def fail_vram(_reserve_mib, exc=exc):
                    raise exc

                def raced_apply(wait, expected=None):
                    if wait == 0:
                        # Simulate _vram_worker winning the race and failing the queued job while vram() skipped it.
                        try:
                            real_apply(0.1)
                        except (ValueError, EngineDied):
                            pass
                        return None
                    return real_apply(wait)

                with mock.patch.object(self.engine, "vram", fail_vram), \
                        mock.patch.object(self.svc, "_apply_vram", raced_apply):
                    status, body = self.vram({"reserve_mib": 2048})
                self.assertEqual(status, code, body)
                self.assertIn(str(exc), body["error"]["message"])
                self.assertEqual(self.svc.vram_state()["error"], str(exc))

    def test_worker_success_returns_its_result(self):
        real_apply = self.svc._apply_vram
        self.engine.asleep = True

        def raced_apply(wait, expected=None):
            if wait == 0:
                real_apply(0.1)
                return None
            return real_apply(wait)

        with mock.patch.object(self.svc, "_apply_vram", raced_apply):
            status, body = self.vram({"reserve_mib": 3333})
        self.assertEqual((status, body["status"], body["reserve_mib"]), (200, "asleep", 3333))

    def test_apply_vram_defers_while_service_status_is_busy(self):
        with self.svc.status_lock:
            self.svc.status["busy"] = True
        try:
            with self.svc.vram_cv:
                self.svc.vram_queued = {"reserve_mib": 4096}
            self.assertIsNone(self.svc._apply_vram(0))
            self.assertEqual(self.seen, [])
        finally:
            with self.svc.vram_cv:
                self.svc.vram_queued = None
            with self.svc.status_lock:
                self.svc.status["busy"] = False
