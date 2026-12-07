"""GET /status: in batch mode it reports the newest live request, and clears when none runs."""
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
