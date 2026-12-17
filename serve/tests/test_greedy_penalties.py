"""A greedy request (temperature 0) takes no penalty from the server's defaults (a preset or the model's generation
config): its own penalties stay, on the chat path and the raw one."""
import threading
import unittest

from serve.engine.mock import MockEngine
from serve.models.qwen import Qwen
from serve.service import Service
from serve.util.text import ByteTokenizer

DEFAULTS = {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5, "frequency_penalty": 0.5,
            "repetition_penalty": 1.1, "penalty_last_n": 64}


def service():
    tok = ByteTokenizer()
    return Service(MockEngine(tok, "ok", max_context=4096), tok, Qwen().template("{{ x }}"), dialect=Qwen(),
                   sampling_defaults=DEFAULTS)


class GreedyPenalties(unittest.TestCase):
    def sent(self, sampling, raw=False):
        svc = service()
        ids = svc.tok.encode("x")
        gen = svc.run_raw(ids, 4, sampling, threading.Event()) if raw else \
            svc.run(ids, False, None, 4, sampling, threading.Event())
        list(gen)
        return svc.engine.requests[-1][1]

    def test_a_greedy_request_drops_the_default_penalties(self):
        for raw in (False, True):
            with self.subTest(raw=raw):
                s = self.sent({"temperature": 0}, raw)
                self.assertEqual(s["temperature"], 0)
                self.assertEqual(s["top_p"], 0.8)
                for k in ("presence_penalty", "frequency_penalty", "repetition_penalty", "penalty_last_n"):
                    self.assertNotIn(k, s)

    def test_a_greedy_requests_own_penalty_stays(self):
        s = self.sent({"temperature": 0.0, "repetition_penalty": 1.3})
        self.assertEqual(s["repetition_penalty"], 1.3)
        self.assertNotIn("presence_penalty", s)

    def test_a_sampled_request_keeps_the_defaults(self):
        for sampling in (None, {"temperature": 0.5}):
            with self.subTest(sampling=sampling):
                s = self.sent(sampling)
                self.assertEqual((s["presence_penalty"], s["repetition_penalty"]), (1.5, 1.1))


if __name__ == "__main__":
    unittest.main()
