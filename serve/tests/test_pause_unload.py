"""Pause holds GPU control until all model unloads have finished."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from serve.tests import test_co_resident


class PauseUnload(test_co_resident.CoResident):
    def test_shutdown_bars_a_late_pause_unload(self):
        self.load_both()
        self.router.stop()
        with mock.patch.object(self.router, "unload") as unload:
            self.assertEqual(self.router.pause(unload=True), "busy")
            unload.assert_not_called()

    def load_both(self):
        for name in ("A", "B"):
            self.assertEqual(self.chat(name)[0], 200)
            self.wait_for_idle()

    def test_pause_releases_control_after_unload_exception(self):
        self.load_both()
        with mock.patch.object(self.router, "unload", side_effect=RuntimeError("unload failed")):
            with self.assertRaisesRegex(RuntimeError, "unload failed"):
                self.router.pause(unload=True)
        self.assertEqual(self.chat("A")[0], 503)
        self.assertEqual(self.post("/wake", {})[0], 200)

    def test_wake_cannot_split_pause_unloads(self):
        self.load_both()
        first_done, resume = threading.Event(), threading.Event()
        unload = self.router.unload

        def gated(svc):
            result = unload(svc)
            if svc is self.svcs["A"]:
                first_done.set()
                self.assertTrue(resume.wait(5))
            return result

        with mock.patch.object(self.router, "unload", gated), ThreadPoolExecutor(1) as pool:
            pause = pool.submit(self.post, "/pause", {"unload": True})
            try:
                self.assertTrue(first_done.wait(5))
                self.assertEqual(self.post("/wake", {})[0], 409)
                self.assertEqual(self.chat("A")[0], 503)
            finally:
                resume.set()
            code, body = pause.result(timeout=5)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body), {"status": "paused", "unload": "unloaded"})
        self.assertFalse(self.router.active)
        self.assertEqual(self.post("/wake", {})[0], 200)
        self.assertEqual(self.chat("A")[0], 200)
