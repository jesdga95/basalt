"""--ui-poll-ms: how often the dashboard's state is published, and the history that feeds its charts (#1019).

The dashboard's charts are 60 s wide. The state frames and the hardware samples therefore both follow the poll rate:
at 500 ms the sampler keeps 120 points, not 60, so the charts still cover a minute. A frame names the rate it was
published at (`ui_poll_ms`) so the page asks for exactly the samples the server kept.
"""
import json
import threading
import time
import types
import unittest

from serve.config import build_parser
from serve.util.telemetry import Telemetry
from serve.util.ui_state import UIState


class NoCard:
    """A GPU reader that finds no card: the sampler then keeps its series and nothing else."""

    def ok(self):
        return False


class Service:
    """What UIState._key reads from a model: its status, its slots and its engine."""

    def __init__(self):
        self.status_lock = threading.Lock()
        self.status = {}
        self.live_reqs = {}
        self.loading = False
        self.requests_done = 0
        self.waiting = set()
        self.engine = types.SimpleNamespace(asleep=False)

    def loaded(self):
        return True


class Router:
    """The router UIState reads: one model, nothing queued or swapped."""

    def __init__(self):
        self.cv = threading.Condition()
        self.current = Service()
        self.services = [self.current]
        self.queue = []
        self.swap = None
        self.registry = None

    def shown(self):
        return self.current

    def metrics(self, svc, include_slots=False, combined=False):
        return {"ok": True, "slots": []}


class PublishRate(unittest.TestCase):
    def times(self, state, n):
        """When each of the first `n` frames after start was published."""
        state.start()
        seen, out, started = 0, [], time.monotonic()
        while len(out) < n and time.monotonic() - started < 10:
            with state.cv:
                state.cv.wait_for(lambda: state.version > seen, timeout=10)
                if state.version <= seen:
                    break
                seen = state.version
                out.append(time.monotonic())
        return out

    def test_the_option_sets_the_rate(self):
        state = UIState(Router(), poll_ms=250)
        self.addCleanup(state.close)
        at = self.times(state, 3)
        self.assertEqual(len(at), 3)
        for gap in (b - a for a, b in zip(at, at[1:])):
            self.assertGreaterEqual(gap, 0.15, "a frame came faster than --ui-poll-ms")
            self.assertLess(gap, 0.6, "a frame waited longer than --ui-poll-ms")

    def test_a_frame_names_its_rate(self):
        state = UIState(Router(), poll_ms=250)
        self.addCleanup(state.close)
        self.assertEqual(len(self.times(state, 1)), 1)
        frame = state.frame.decode()
        self.assertTrue(frame.startswith("event: state\ndata: "), frame)
        self.assertEqual(json.loads(frame.split("data: ", 1)[1])["ui_poll_ms"], 250)


class HistoryWindow(unittest.TestCase):
    def test_the_samples_cover_the_same_minute(self):
        tel = Telemetry(interval=0.5, gpu_factory=lambda i: NoCard())
        self.addCleanup(tel.stop)
        self.assertEqual(tel.interval, 0.5)
        self.assertEqual(tel.hist["tok_s"].maxlen, 120)    # 60 s at 0.5 s
        self.assertEqual(tel.slot_hist.maxlen, 120)

    def test_the_default_is_one_second(self):
        tel = Telemetry(gpu_factory=lambda i: NoCard())
        self.addCleanup(tel.stop)
        self.assertEqual(tel.interval, 1.0)
        self.assertEqual(tel.hist["tok_s"].maxlen, 60)


class Flag(unittest.TestCase):
    def test_the_flag_parses(self):
        self.assertEqual(build_parser().parse_args(["--ui-poll-ms", "500"]).ui_poll_ms, 500)

    def test_the_default_is_1000(self):
        self.assertEqual(build_parser().parse_args([]).ui_poll_ms, 1000)

    def test_a_rate_outside_the_supported_range_is_refused(self):
        for bad in ("50", "0", "-200", "5001", "fast"):
            with self.assertRaises(SystemExit, msg=bad):
                build_parser().parse_args(["--ui-poll-ms", bad])


if __name__ == "__main__":
    unittest.main()
