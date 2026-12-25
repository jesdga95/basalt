"""Exercise request accounting through Service.run with scripted, in-memory engine records."""
import threading
import unittest

from serve.service import Service
from serve.tests.test_thinking_budget_dialects import ANSWER, QwenCase, TimedEngine


class CountedEngine(TimedEngine):
    def __init__(self, records):
        super().__init__(QwenCase, ANSWER)
        self.records = iter(records)

    def generate(self, *args, **kwargs):
        previous = getattr(self, "last", None)
        try:
            yield from super().generate(*args, **kwargs)
        finally:
            record = next(self.records)
            if record is None:
                self.last = previous
            else:
                self.last.pop("drafts_offered")
                self.last.pop("drafts_accepted")
                self.last.update(record)


FIRST = dict(drafts_offered=14, drafts_accepted=10, hits=80, lookups=100, offloaded=4, file_reads=2,
             windows=10, reused=2, prompt_ms=23)
SECOND = dict(drafts_offered=8, drafts_accepted=6, hits=20, lookups=20, offloaded=1, file_reads=0,
              windows=11, reused=7, prompt_ms=1)


class PassCounts(unittest.TestCase):
    def service(self, *records):
        return Service(CountedEngine(records), QwenCase.tok, QwenCase.template, dialect=QwenCase.dialect)

    def request(self, svc):
        ids = QwenCase.tok.encode(QwenCase.opener, parse_special=True)
        return svc.run(ids, True, [], 2000, {"reasoning_budget_tokens": 20}, threading.Event())

    def complete(self, svc):
        kind, done = list(self.request(svc))[-1]
        self.assertEqual(kind, "done")
        return done["timings"]

    def test_pool_engine_counts_for_api_history_and_prometheus(self):
        for batch in (0, 2):
            with self.subTest(batch=batch):
                svc = self.service(FIRST, SECOND)
                svc.engine.batch = batch
                t = self.complete(svc)
                self.assertEqual((t["draft_n"], t["draft_n_accepted"]), (22, 16))
                self.assertEqual((t["decode_windows"], t["decode_window_tokens"]), (21, 37))
                self.assertEqual((t["predicted_ms"], t["cache_n"], t["prompt_ms"]), (217, 2, 23))
                r = svc.history[-1]
                self.assertEqual((r["hit_rate"], r["pcie_share"], r["ssd_share"]), (0.833, 0.04, 0.016))
                self.assertEqual((r["drafts_offered"], r["drafts_accepted"]), (22, 16))
                self.assertEqual((svc.prom.drafts_offered, svc.prom.drafts_accepted), (22, 16))
                self.assertEqual(svc.engine.last["drafts_offered"], 8)

    def test_zeros_count_and_next_request_starts_empty(self):
        zero = dict(SECOND, drafts_offered=0, drafts_accepted=0, decode_ms=0, windows=0)
        svc = self.service(FIRST, zero, SECOND, SECOND)
        t = self.complete(svc)
        self.assertEqual((t["draft_n"], t["draft_n_accepted"]), (14, 10))
        self.assertEqual(t["predicted_ms"], 200)
        self.assertEqual(svc.history[-1]["hit_rate"], 0.833)
        t = self.complete(svc)
        self.assertEqual((t["draft_n"], t["draft_n_accepted"]), (16, 12))

    def test_missing_counter_is_unknown_across_passes(self):
        for records in (({}, SECOND), (FIRST, {}), (dict(FIRST, hits=None, drafts_accepted=None), SECOND)):
            with self.subTest(records=records):
                svc = self.service(*records)
                t = self.complete(svc)
                self.assertNotIn("draft_n", t)
                self.assertIsNone(svc.history[-1]["hit_rate"])
                self.assertIsNone(svc.history[-1]["pcie_share"])
                self.assertEqual(svc.prom.drafts_offered, 0)

    def test_incomplete_pcie_counts_leave_transfer_shares_unknown(self):
        svc = self.service(FIRST, dict(SECOND, offloaded=None))
        self.complete(svc)
        r = svc.history[-1]
        self.assertEqual(r["hit_rate"], 0.833)
        self.assertIsNone(r["pcie_share"])
        self.assertIsNone(r["ssd_share"])

    def test_no_new_done_never_recounts_previous(self):
        svc = self.service(FIRST, None, None, None)
        t = self.complete(svc)
        self.assertEqual((t["draft_n"], t["draft_n_accepted"], t["decode_windows"]), (14, 10, 10))
        self.assertIsNone(self.complete(svc))
        self.assertIsNone(svc.history[-1]["drafts_offered"])
        self.assertEqual(svc.prom.drafts_offered, 14)

    def test_disconnect_drains_the_last_pass(self):
        svc = self.service(FIRST, SECOND)
        stream = self.request(svc)
        for _ in stream:
            if len(svc.engine.prompts) == 2:
                break
        stream.close()
        self.assertEqual(svc.history[-1]["finish"], "disconnect")
        self.assertEqual(svc.prom.drafts_offered, 22)
