"""GET /status: in batch mode it reports the newest live request, and clears when none runs."""
import collections
import time

from serve.tests.test_concurrency import Slots


class Status(Slots):
    """Reuses the harness: a server over MockEngine(batch=N), scripts chosen by the first word."""

    def status(self):
        return self.get("/status")

    def test_idle_shows_no_phase(self):
        self.start({"go": "Done."})
        s = self.status()
        self.assertFalse(s["busy"])
        self.assertIsNone(s.get("phase"))
        self.assertEqual(s["generated"], 0)

    def test_tracks_the_request_as_it_generates(self):
        self.start({"go": "word " * 80}, delay=0.03)
        t, _ = self.run_all([lambda: self.chat("go", max_tokens=120)])
        self.wait_for(lambda: self.status().get("phase") in ("thinking", "answering"), "a generate phase")
        s = self.status()
        self.assertTrue(s["busy"])
        self.assertGreater(s["generated"], 0)
        t[0].join(20)

    def test_monitor_off_keeps_live_counts_without_the_text(self):
        answer = "private reply " * 6
        self.start({"private prompt": answer})
        self.svc.answer_room = 0                        # play the scripted reply in one pass
        self.svc.monitor.enabled = False
        threads, replies = self.run_all([lambda: self.chat("private prompt")])
        self.wait_for(lambda: self.status().get("phase") == "answering", "the reply to start")
        live = self.status()
        self.assertGreater(live["generated"], 0)
        self.assertNotIn("tail", live)
        self.assertNotIn("tool", live)
        self.assertEqual(self.get("/api/monitor"), {"enabled": False, "requests": [], "capacity": 0, "in_flight": 1})
        threads[0].join(20)
        self.assertEqual(replies[0].strip(), answer.strip())
        self.assertEqual(self.get("/api/monitor")["requests"], [])

    def test_cleared_after_a_request_ends(self):
        self.start({"go": "Done."})
        self.chat("go")
        s = self.status()
        self.assertFalse(s["busy"])
        self.assertIsNone(s.get("phase"))
        self.assertEqual(s["generated"], 0)

    def test_the_newer_request_is_the_one_shown(self):
        self.start({"short": "ok", "long": "word " * 80}, n=2, delay=0.03)
        ts = []
        t, _ = self.run_all([lambda: self.chat("long", max_tokens=120)])
        ts += t
        self.wait_for(lambda: self.status().get("phase") in ("thinking", "answering"), "the first request runs")
        first = self.status()
        t, _ = self.run_all([lambda: self.chat("short", max_tokens=40)])
        ts += t
        self.wait_for(lambda: self.status()["prompt_tokens"] != first["prompt_tokens"], "the newer request shows")
        for t in ts:
            t.join(20)

    def test_the_rate_stays_while_the_newest_reads(self):
        self.start({"go": "word " * 20})
        now = time.time()
        older = {"busy": True, "phase": "answering", "generated": 40, "started": now - 6,
                 "first_token": now - 2, "prompt_tokens": 10, "max_tokens": 100}
        newest = {"busy": True, "phase": "reading the prompt", "generated": 0, "started": now,
                  "first_token": None, "prompt_tokens": 10, "max_tokens": 100}
        with self.svc.status_lock:
            self.svc.live_reqs[id(older)] = (older, collections.deque([(now - 1.0, 0), (now, 50)]))
            self.svc.live_reqs[id(newest)] = (newest, collections.deque())
        self.addCleanup(self.drop_live, older, newest)
        s = self.get("/status")
        self.assertEqual(s["phase"], "reading the prompt")     # the newest request's phase
        self.assertEqual(s["generated"], 0)
        self.assertGreater(s["tokens_per_s"], 0)               # the service still decodes

    def drop_live(self, *sts):
        with self.svc.status_lock:
            for st in sts:
                self.svc.live_reqs.pop(id(st), None)

    def test_one_ending_shows_the_other(self):
        self.start({"short": "ok", "long": "word " * 80}, n=2, delay=0.03)
        t1, _ = self.run_all([lambda: self.chat("long", max_tokens=120)])
        self.wait_for(lambda: self.status().get("phase") in ("thinking", "answering"), "the long request runs")
        t2, _ = self.run_all([lambda: self.chat("short", max_tokens=40)])
        t2[0].join(20)                            # the shown request has ended; the long one still runs
        self.wait_for(lambda: self.status()["busy"] and
                      self.status()["generated"] > 0, "the still-running request shows")
        t1[0].join(20)
        self.wait_for(lambda: not self.status()["busy"], "both done")
        self.assertIsNone(self.status().get("phase"))
