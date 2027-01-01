"""GET /models/sse: llama-server's model status feed over a two-model router."""
from __future__ import annotations

import http.client
import json
import time
import unittest
from unittest import mock

from serve import model_feed
from serve.tests.test_router import Base
from serve.tests.test_startup import Up, service


class Feed(Base):
    def setUp(self):
        super().setUp()
        for name, value in (("POLL_S", 0.02), ("KEEP_ALIVE_S", 5.0)):
            p = mock.patch.object(model_feed, name, value)
            p.start()
            self.addCleanup(p.stop)

    def open(self, headers=None):
        c = self.conn(timeout=10)
        c.request("GET", "/models/sse", headers=headers or {})
        r = c.getresponse()
        self.addCleanup(c.close)
        self.addCleanup(r.close)
        return r

    def line(self, r) -> bytes:
        """The next line of feed `r` that is not the blank line ending a record."""
        while (line := r.fp.readline()) == b"\n":
            pass
        return line

    def record(self, r) -> dict:
        """The next status_change on feed `r`."""
        while True:
            line = r.fp.readline()
            if not line:
                self.fail("the feed ended")
            if line.startswith(b"data: "):
                return json.loads(line[6:])

    def until(self, r, model, status, timeout=10.0) -> dict:
        """Read `r` until `model` reports `status`; that record's data."""
        end = time.time() + timeout
        while time.time() < end:
            e = self.record(r)
            self.assertEqual(e["event"], "status_change")
            if (e["model"], e["data"]["status"]) == (model, status):
                return e["data"]
        self.fail(f"{model} never reported {status}")

    def test_a_new_feed_gets_changes_only(self):
        # no snapshot, as llama-server's router: pi opens the feed, then loads, and takes an `unloaded` record for
        # the model it loads as the load's failure
        self.assertEqual(self.chat("A")[0], 200)
        r = self.open()
        self.assertEqual(r.status, 200)
        self.assertEqual(r.getheader("Content-Type"), "text/event-stream")
        self.assertEqual(self.post("/models/load", {"model": "B"})[0], 200)
        seen = []
        while seen[-1:] != [("B", "loaded")]:
            e = self.record(r)
            seen.append((e["model"], e["data"]["status"]))
        self.assertNotIn(("B", "unloaded"), seen)
        self.assertNotIn(("A", "loaded"), seen)

    def test_a_load_reports_progress_then_loaded_and_the_evicted_model(self):
        self.assertEqual(self.chat("A")[0], 200)
        r = self.open()
        self.engines["B"].hold_start = True
        self.assertEqual(self.post("/models/load", {"model": "B"})[0], 200)
        seen = []
        while True:
            e = self.record(r)
            seen.append((e["model"], e["data"]["status"]))
            if e["model"] == "B" and "progress" in e["data"]:
                break
        self.assertEqual(e["data"]["progress"], {"stages": ["text_model"], "current": "text_model", "value": 0.42})
        self.assertIn(("A", "unloaded"), seen)
        self.engines["B"].gate.set()
        self.until(r, "B", "loaded")

    def test_a_failed_load_reports_failed(self):
        self.engines["B"].fail = "boom"
        r = self.open()
        self.assertEqual(self.post("/models/load", {"model": "B"})[0], 200)
        self.until(r, "B", "failed")
        row = {m["id"]: m for m in self.get("/v1/models")[1]["data"]}["B"]
        self.assertEqual((row["status"]["value"], row["status"]["failed"]), ("failed", True))   # pi reads the flag

    def test_a_cancelled_load_reports_unloaded(self):
        # llama.cpp's chat app settles its waiting load on this record, once it has asked for the cancel
        self.assertEqual(self.chat("A")[0], 200)
        self.engines["A"].release.clear()
        self.addCleanup(self.engines["A"].release.set)
        running = self.chat_later("A")
        self.wait_until(lambda: self.engines["A"].generating == 1)
        r = self.open()
        self.assertEqual(self.post("/models/load", {"model": "B"})[0], 200)
        self.until(r, "B", "loading")
        self.assertEqual(self.post("/models/unload", {"model": "B"})[0], 200)
        data = self.until(r, "B", "unloaded")
        self.assertNotIn("exit_code", data)
        self.engines["A"].release.set()
        running.join(10)

    def test_an_engine_that_dies_reports_unloaded(self):
        self.assertEqual(self.chat("A")[0], 200)
        r = self.open()
        self.engines["A"].up = False
        self.until(r, "A", "unloaded")

    def test_a_sleep_reports_sleeping(self):
        self.assertEqual(self.chat("A")[0], 200)
        r = self.open()
        self.engines["A"].asleep = True
        self.until(r, "A", "sleeping")
        self.engines["A"].asleep = False
        self.until(r, "A", "loaded")

    def test_load_or_unload_that_changes_nothing_repeats_the_status_to_every_feed(self):
        self.assertEqual(self.chat("A")[0], 200)
        feeds = [self.open(), self.open()]
        self.assertEqual(self.post("/models/load", {"model": "A"})[0], 200)
        self.assertEqual(self.post("/models/unload", {"model": "B"})[0], 200)
        for r in feeds:
            self.assertEqual((self.record(r)["model"], self.record(r)["model"]), ("A", "B"))
        self.assertEqual(self.order(), [("start", "A")])

    def test_a_pause_that_unloads_reports_unloaded_and_a_wake_lets_a_load_through(self):
        self.assertEqual(self.chat("A")[0], 200)
        r = self.open()
        status, body = self.post("/pause", {"unload": True})
        self.assertEqual((status, json.loads(body)), (200, {"status": "paused", "unload": "unloaded"}))
        self.until(r, "A", "unloaded")
        self.assertEqual(self.post("/models/unload", {"model": "A"})[0], 200)     # an unload still answers
        self.assertEqual(self.post("/models/load", {"model": "B"})[0], 503)
        status, body = self.post("/wake", {})
        self.assertEqual((status, json.loads(body)), (200, {"status": "awake"}))  # nothing loaded: the wake only resumes
        self.assertEqual(self.post("/models/load", {"model": "B"})[0], 200)
        self.until(r, "B", "loaded")
        self.assertEqual(self.order(), [("start", "A"), ("end", "A"), ("start", "B")])

    def test_a_quiet_feed_gets_keep_alives(self):
        with mock.patch.object(model_feed, "KEEP_ALIVE_S", 0.05):
            r = self.open()
            self.assertEqual(self.line(r), b": keep-alive\n")

    def test_a_client_that_leaves_is_dropped(self):
        with mock.patch.object(model_feed, "KEEP_ALIVE_S", 0.05):
            r = self.open()
            feed = self.router.feed
            self.assertEqual(len(feed.subscribers), 1)
            r.close()
            self.wait_until(lambda: not feed.subscribers)
            self.wait_until(lambda: feed.poller is None)

    def test_a_stop_ends_the_open_feeds(self):
        r = self.open()
        self.router.stop()
        self.assertEqual(self.line(r), b"")
        self.assertEqual(self.router.feed.subscribers, [])

    def test_with_an_api_key_the_feed_needs_it(self):
        self.svcs["A"].api_key = "s3cret"
        self.assertEqual(self.open().status, 401)
        r = self.open({"Authorization": "Bearer s3cret"})
        self.assertEqual(r.status, 200)
        self.router.load_soon(self.svcs["A"])
        self.until(r, "A", "loaded")


class WhileChecking(Up):
    """A feed opened while the models are still being checked lists them as unloaded: the end of a check that passes
    sends nothing, one that fails sends failed."""
    names = [("Alpha", "a.basalt"), ("b.basalt", "b.basalt"), ("Gamma", "c.basalt")]

    def setUp(self):
        super().setUp()
        p = mock.patch.object(model_feed, "POLL_S", 0.02)
        p.start()
        self.addCleanup(p.stop)

    def register(self, index, name):
        svc = service(name)
        svc.engine.alive = lambda: False            # registered and not loaded, as every model of a router starts
        self.router.add_service(svc, index)

    def test_the_models_being_checked_are_listed_as_unloaded(self):
        self.assertEqual(self.router.model_feed().state(), {"Alpha": ("unloaded", None), "b.basalt": ("unloaded", None),
                                                            "Gamma": ("unloaded", None)})

    def test_a_passed_check_sends_nothing_and_a_failed_one_sends_failed(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        self.addCleanup(c.close)
        c.request("GET", "/models/sse")
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        self.register(0, "Alpha")
        self.register(1, "Beta")                    # its name is known only once its file is read: a new name, unloaded
        time.sleep(0.2)                             # several polls
        self.registry.failed(2, "no such pack")
        self.registry.finish()
        self.assertEqual(Feed.record(self, r), {"model": "Gamma", "event": "status_change", "data": {"status": "failed"}})


class Records(unittest.TestCase):
    def test_progress_only_while_loading_with_a_percent(self):
        def data(*a):
            return json.loads(model_feed.record(*a)[6:])["data"]
        self.assertEqual(data("A", "loading", 150)["progress"]["value"], 1.0)
        self.assertEqual(data("A", "loading", None), {"status": "loading"})
        self.assertEqual(data("A", "loaded", 42), {"status": "loaded"})
        self.assertTrue(model_feed.record("A", "loaded").endswith(b"\n\n"))


if __name__ == "__main__":
    unittest.main()
