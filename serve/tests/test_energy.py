"""GPU energy: what a card drew, how a second of it is shared, and where a request's figure settles.

    python -m unittest serve.tests.test_energy -v
"""
from __future__ import annotations

import collections
import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.mock import MockEngine  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.totals import TOTALS_KEYS, totals_load_file, totals_write_file, totals_zero  # noqa: E402
from serve.util import telemetry as telemetry_mod  # noqa: E402
from serve.util.energy import EnergyMeter  # noqa: E402
from serve.util.telemetry import ENERGY_MAX_GAP_S, Telemetry  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NO_CARDS = SimpleNamespace(ok=lambda: False, read=lambda: {}, name=lambda: "none")   # gpu_factory: a machine with no card


def bare_sampler() -> Telemetry:
    """A sampler over no cards, already told to end; its reading thread may still take one sample, so the tests drive
    the integration under the sampler's own lock."""
    tel = Telemetry(gpu_indices=[7], gpu_factory=lambda i: NO_CARDS)
    tel.stop()
    return tel


class CardEnergy(unittest.TestCase):
    """Each card's cumulative draw: the trapezoid over the real sample gap, and nothing for a card that cannot say."""

    def sampler(self):
        tel = bare_sampler()
        self.addCleanup(tel.stop)
        return tel

    def joules(self, tel, watts, at):
        g = {"index": 0, "power": watts}
        with tel.lock:                                  # the same lock record() takes around the stamp
            tel._sample_at = at
            tel._energy(g)
        return g.get("energy_j")

    def test_the_first_reading_says_a_total_of_zero_and_measures_nothing_yet(self):
        tel = self.sampler()
        self.assertEqual(self.joules(tel, 100.0, 1000.0), 0.0)
        self.assertEqual(tel.energy, {0: 0.0})

    def test_a_steady_card_adds_watts_times_seconds(self):
        tel = self.sampler()
        self.joules(tel, 100.0, 1000.0)
        self.assertEqual(self.joules(tel, 100.0, 1001.0), 100.0)
        self.assertEqual(self.joules(tel, 100.0, 1003.0), 300.0)      # the gap scales, not one second

    def test_a_moving_draw_is_integrated_between_its_readings(self):
        tel = self.sampler()
        self.joules(tel, 100.0, 1000.0)
        self.assertEqual(self.joules(tel, 200.0, 1001.0), 150.0)      # (100 + 200) / 2 over 1 s

    def test_a_stalled_sampler_loses_the_gap_rather_than_inventing_it(self):
        tel = self.sampler()
        self.assertEqual(self.joules(tel, 100.0, 1000.0), 0.0)
        self.assertEqual(self.joules(tel, 100.0, 1000.0 + ENERGY_MAX_GAP_S + 1), 0.0)     # the lost seconds are lost
        self.assertEqual(self.joules(tel, 100.0, 1001.0 + ENERGY_MAX_GAP_S + 1), 100.0)   # the next second is its own

    def test_a_card_that_reports_no_draw_has_no_total(self):
        tel = self.sampler()
        with tel.lock:
            tel._sample_at = 1000.0
            tel._energy({"index": 0, "power": None})                  # an integrated GPU: NVML says nothing
        self.assertEqual(tel.energy, {})


class FakeSampler:
    """The readings the meter sees: the cards whose cumulative joules the test moves."""

    def __init__(self, energy=0.0, indices=(0,)):
        self.lock = threading.Lock()
        self.now = {"gpus": [{"index": i, "energy_j": energy} for i in indices]}


class FakeRouter:
    """The meter's view of the server: one model per service, each on the cards it names."""

    def __init__(self, service, sampler):
        self.services = [service]
        self.shared = SimpleNamespace(telemetry=sampler)

    def replicas_for(self, service):
        return [service]


class Split(unittest.TestCase):
    """A second of GPU energy goes to the requests the engine was working on, and nowhere else."""

    def service(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "x" * 20), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.addCleanup(lambda: svc.telemetry.stop() if getattr(svc, "telemetry", None) else None)
        return svc

    def meter(self, svc, energy=0.0):
        sampler = FakeSampler(energy)
        m = EnergyMeter(FakeRouter(svc, sampler))
        return m, sampler

    def start(self, svc, par=True):
        """One request the engine is working on; _start_request takes the status lock itself."""
        st, rate = {}, collections.deque()
        svc._start_request(st, rate, par, None, "/v1/chat/completions", [1, 2, 3], 10)
        return st

    def test_the_first_sample_only_learns_where_the_card_started(self):
        svc = self.service()
        m, sampler = self.meter(svc)
        st = self.start(svc)
        m.tick()                                        # nothing to compare the card's total with yet
        self.assertEqual(st["energy_j"], 0.0)

    def test_the_first_measured_second_of_a_card_is_charged(self):
        """The end to end a fake sampler starting at zero hides: the sampler's first reading of a card states zero,
        its second carries the joules of the second that followed, and the request running through both pays for
        them, rather than the meter spending its baseline on the first reading and wasting that second."""
        svc = self.service()
        tel = bare_sampler()                                # a real sampler; the test feeds it the readings
        self.addCleanup(tel.stop)
        m = EnergyMeter(FakeRouter(svc, tel))
        st = self.start(svc)

        def read(watts, at):                                # one hardware sample of one card
            g = {"index": 0, "power": watts}
            with tel.lock:
                tel._sample_at = at
                tel._energy(g)
                tel.now = {"gpus": [g]}

        read(100.0, 1000.0)
        m.tick()                                            # the card's first reading: nothing drawn to charge
        self.assertEqual(st["energy_j"], 0.0)
        read(100.0, 1001.0)
        m.tick()
        self.assertEqual(st["energy_j"], 100.0)             # the first second drawn is the request's, not a baseline

    def test_running_requests_share_one_card_evenly(self):
        svc = self.service()
        m, sampler = self.meter(svc)
        a, b = self.start(svc), self.start(svc)
        m.tick()                                        # baseline
        with sampler.lock:
            sampler.now["gpus"][0]["energy_j"] = 100.0
        m.tick()
        self.assertEqual(a["energy_j"], 50.0)
        self.assertEqual(b["energy_j"], 50.0)

    def test_a_second_with_nothing_running_is_no_request_s_energy(self):
        svc = self.service()
        m, sampler = self.meter(svc)
        m.tick()                                        # baseline with nothing running
        with sampler.lock:
            sampler.now["gpus"][0]["energy_j"] = 100.0
        m.tick()
        self.assertEqual(svc.totals["energy_j"], 0.0)   # and the meter took the joules either way
        self.assertEqual(m.seen, {0: 100.0})
        st = self.start(svc)
        with sampler.lock:
            sampler.now["gpus"][0]["energy_j"] = 130.0
        m.tick()
        self.assertEqual(st["energy_j"], 30.0)          # the next running second is the request's alone

    def test_a_card_silent_about_its_draw_charges_nothing(self):
        svc = self.service()
        m, sampler = self.meter(svc)
        st = self.start(svc)
        with sampler.lock:
            sampler.now["gpus"] = [{"index": 0}]        # no energy_j: the reading said nothing
        m.tick()
        m.tick()
        self.assertEqual(st["energy_j"], 0.0)

    def test_a_second_card_with_nothing_running_on_it_charges_nothing(self):
        """Two loaded models, one card each: a model pays for its own card's second, not for its neighbour's idle one."""
        svc, other = self.service(), self.service()
        svc.gpu_indices, other.gpu_indices = [0], [1]
        sampler = FakeSampler(0.0, (0, 1))
        m = EnergyMeter(FakeRouter(svc, sampler))
        m.router.services = [svc, other]
        st = self.start(svc)                                # the only request, on the first model's card
        m.tick()                                            # baseline: the meter knows both cards' totals
        with sampler.lock:
            sampler.now["gpus"][0]["energy_j"] = 40.0       # what its own card drew
            sampler.now["gpus"][1]["energy_j"] = 90.0       # what the idle neighbour's card drew
        m.tick()
        self.assertEqual(st["energy_j"], 40.0)

    def test_a_pool_replica_pays_only_for_its_own_card(self):
        """Two replicas of one model, one card each (gpu-mode pool): the busy replica is charged for the card it ran
        on, not for the pool's other card, and the idle replica's draw belongs to nobody."""
        first, second = self.service(), self.service()
        first.gpu_indices, second.gpu_indices = [0], [1]          # as server.py names each replica's card
        first.gpu_index, second.gpu_index = 0, 1
        second.share_model_state(first)                           # a pool: one model's bookkeeping, two replicas
        sampler = FakeSampler(0.0, (0, 1))
        m = EnergyMeter(FakeRouter(first, sampler))
        m.router.replicas_for = lambda svc: [first, second]       # both replicas of the one service
        a = self.start(first)                                     # only the first replica works
        m.tick()                                                  # baseline for both cards
        with sampler.lock:
            sampler.now["gpus"][0]["energy_j"] = 20.0             # its card
            sampler.now["gpus"][1]["energy_j"] = 90.0             # its idle sibling's
        m.tick()
        self.assertEqual(a["energy_j"], 20.0)

    def test_each_pool_replica_takes_the_draw_of_its_own_card(self):
        """The same pool with both replicas busy: each request pays for its own card's second, in the card's own
        proportion, so the pair adds up to the two cards' draw and no more."""
        first, second = self.service(), self.service()
        first.gpu_indices, second.gpu_indices = [0], [1]
        first.gpu_index, second.gpu_index = 0, 1
        second.share_model_state(first)
        sampler = FakeSampler(0.0, (0, 1))
        m = EnergyMeter(FakeRouter(first, sampler))
        m.router.replicas_for = lambda svc: [first, second]
        a, b = self.start(first), self.start(second)
        m.tick()                                                  # baseline
        with sampler.lock:
            sampler.now["gpus"][0]["energy_j"] = 20.0
            sampler.now["gpus"][1]["energy_j"] = 110.0            # the second card ran a busier second
        m.tick()
        self.assertEqual((a["energy_j"], b["energy_j"]), (20.0, 110.0))

    def test_one_counter_reset_does_not_lose_the_other_cards_sample(self):
        svc = self.service()
        svc.gpu_indices = [0, 1]
        sampler = FakeSampler(100.0, (0, 1))
        meter = EnergyMeter(FakeRouter(svc, sampler))
        a, b = self.start(svc), self.start(svc)
        meter.tick()
        # Card 0 restarts while card 1 keeps reporting. The order of the readings also changes.
        sampler.now["gpus"] = [{"index": 1, "energy_j": 140.0}, {"index": 0, "energy_j": 5.0}]
        meter.tick()
        self.assertEqual((a["energy_j"], b["energy_j"]), (20.0, 20.0))
        sampler.now["gpus"] = [{"index": 0, "energy_j": 15.0}, {"index": 1, "energy_j": 160.0}]
        meter.tick()
        self.assertEqual((a["energy_j"], b["energy_j"]), (35.0, 35.0))

    def test_a_model_holding_two_cards_pays_for_both(self):
        """A model spanning cards (a peer expert tier) is charged every one of them, since any of its requests may
        have drawn from any."""
        svc = self.service()
        svc.gpu_indices = [0, 1]
        sampler = FakeSampler(0.0, (0, 1))
        m = EnergyMeter(FakeRouter(svc, sampler))
        st = self.start(svc)
        m.tick()                                            # baseline
        with sampler.lock:
            sampler.now["gpus"][0]["energy_j"] = 30.0
            sampler.now["gpus"][1]["energy_j"] = 50.0
        m.tick()
        self.assertEqual(st["energy_j"], 80.0)

    def test_a_turnover_between_the_sample_and_the_credit_charges_the_next_request_nothing(self):
        """The race the meter must not lose: request 1 settles and the service hands its status dict to request 2
        after the meter has sampled the card and read request 1 as running, but before the credit lands."""
        svc, other = self.service(), self.service()             # the meter visits two models per tick
        m, sampler = self.meter(svc)
        m.router.services = [svc, other]
        st = self.start(svc)                                    # one request, on the first model
        m.tick()                                                # baseline: the meter now knows the card's total
        with sampler.lock:
            sampler.now["gpus"][0]["energy_j"] = 40.0           # the interval request 1 ran in
        real_reps = m.router.replicas_for

        def replicas_for(service):                              # the turnover lands mid-tick: the meter has read
            if service is other and not getattr(replicas_for, "fired", False):   # model A and is on its way to B
                replicas_for.fired = True
                with svc.status_lock, contextlib.redirect_stdout(io.StringIO()):
                    svc._finish_request(st, "/v1/chat/completions", ids=[1, 2, 3], n=4, finish="stop",
                                        cancel=threading.Event(), last={}, before=getattr(svc.engine, "last", None),
                                        reused0=None, prompt_ms0=None, arrived=st["started"])
                svc._start_request(st, collections.deque(), True, None,   # request 2 reuses the same dict
                                   "/v1/chat/completions", [4, 5, 6], 10)
            return real_reps(service)

        m.router.replicas_for = replicas_for
        m.tick()
        self.assertEqual(st["energy_j"], 0.0)                   # request 2 pays for no interval it did not run in
        self.assertEqual(svc.totals["energy_j"], 0.0)           # and request 1 had not been charged when it settled

    def test_a_raw_completion_turnover_starts_a_fresh_generation_too(self):
        """The same race on the raw path, where a single-slot model's request status IS the service's status dict:
        a finished completion's interval must not ride onto the next one over the same object."""
        svc, other = self.service(), self.service()
        m, sampler = self.meter(svc)
        m.router.services = [svc, other]
        stop_first = threading.Event()                                  # batch 0: par False, one shared status
        first = svc.run_raw([1, 2, 3], 10, {}, stop_first)
        while not (svc.status.get("busy") and svc.status.get("energy_gen") is not None):
            next(first)                                                 # drive it into the generating phase
        m.tick()                                                        # baseline
        with sampler.lock:
            sampler.now["gpus"][0]["energy_j"] = 40.0                   # the interval request 1 ran in
        def replicas_for(service):                                      # the first completion ends and the second
            if service is other and not getattr(replicas_for, "fired", False):   # starts while the meter walks on
                replicas_for.fired = True
                stop_first.set()
                with contextlib.redirect_stdout(io.StringIO()):
                    for _ in first:                                     # settles request 1 (its status is svc.status)
                        pass
                second = svc.run_raw([4, 5, 6], 10, {}, threading.Event())
                while not (svc.status.get("busy") and svc.status.get("energy_gen") is not None):
                    next(second)                                        # request 2 takes over the same dict
            return [service]

        m.router.replicas_for = replicas_for
        m.tick()
        self.assertEqual(svc.status.get("energy_j") or 0.0, 0.0)        # request 2 pays for no interval it ran none in
        self.assertEqual(svc.totals["energy_j"], 0.0)                   # request 1 settled before its credit could land


class Settlement(unittest.TestCase):
    """A finished request carries its energy in its row and adds it to the totals, and the key is saved."""

    def settled(self, joules):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "x" * 20), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.addCleanup(lambda: svc.telemetry.stop() if getattr(svc, "telemetry", None) else None)
        st, rate = {}, collections.deque()
        svc._start_request(st, rate, True, None, "/v1/chat/completions", [1, 2, 3], 10)
        st["energy_j"] = joules                                 # what the meter would have charged it
        with svc.status_lock, contextlib.redirect_stdout(io.StringIO()):        # _finish_request wants the lock held
            svc._finish_request(st, "/v1/chat/completions", ids=[1, 2, 3], n=4, finish="stop",
                                cancel=threading.Event(), last={}, before=getattr(svc.engine, "last", None),
                                reused0=None, prompt_ms0=None, arrived=st["started"])
        return svc, st

    def test_the_row_and_the_totals_take_the_request_s_share(self):
        svc, st = self.settled(41.27)
        self.assertEqual(svc.history[-1]["energy_j"], 41.3)           # the row rounds to a tenth of a joule
        self.assertEqual(round(svc.totals["energy_j"], 6), 41.27)     # the total does not
        self.assertNotIn("energy_j", st)                # spent: it cannot be charged to a later request

    def test_a_request_the_meter_never_touched_reports_zero(self):
        svc, _ = self.settled(None)
        self.assertEqual(svc.history[-1]["energy_j"], 0.0)
        self.assertEqual(svc.totals["energy_j"], 0.0)

    def test_the_totals_file_carries_energy_across_a_restart(self):
        self.assertIn("energy_j", TOTALS_KEYS)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "totals.json"
            totals_write_file(path, {"since": 1.0, "requests": 2, "prompt": 10, "reused": 4, "written": 8,
                                     "prompt_ms": 1.0, "decode_ms": 2.0, "energy_j": 41.25})
            self.assertEqual(json.loads(path.read_text())["energy_j"], 41.25)
            self.assertEqual(totals_load_file(path)["energy_j"], 41.25)

    def test_a_restarted_server_reads_back_the_energy_it_saved(self):
        """The lifetime figure is read into the service on start, not just written out: a counter the start drops is
        overwritten by the first request's own figures and gone for good."""
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "x" * 20), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.addCleanup(lambda: svc.telemetry.stop() if getattr(svc, "telemetry", None) else None)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "totals.json"
            totals_write_file(path, {"since": 1.0, "requests": 2, "prompt": 10, "reused": 4, "written": 8,
                                     "prompt_ms": 1.0, "decode_ms": 2.0, "energy_j": 4125.5})
            svc.totals_path = str(path)
            svc.load_totals()
            self.assertEqual(svc.totals["prompt"], 10)              # the counters beside it came back too
            self.assertEqual(round(svc.totals["energy_j"], 6), 4125.5)
            with svc.status_lock:
                svc._save_totals()                                  # the first save after the start
            self.assertEqual(json.loads(path.read_text())["energy_j"], 4125.5)

    def test_a_finished_request_still_adds_after_the_totals_are_reset(self):
        """Closing a costing window rebuilds the totals dict; a counter it leaves out is missing where the next
        request's books add to it."""
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "x" * 20), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.addCleanup(lambda: svc.telemetry.stop() if getattr(svc, "telemetry", None) else None)
        st, rate = {}, collections.deque()
        svc._start_request(st, rate, True, None, "/v1/chat/completions", [1, 2, 3], 10)
        st["energy_j"] = 12.5
        with svc.status_lock, contextlib.redirect_stdout(io.StringIO()):
            svc.totals = totals_zero()                              # what POST /api/totals-reset does
            svc._finish_request(st, "/v1/chat/completions", ids=[1, 2, 3], n=4, finish="stop",
                                cancel=threading.Event(), last={}, before=getattr(svc.engine, "last", None),
                                reused0=None, prompt_ms0=None, arrived=st["started"])
        self.assertEqual(round(svc.totals["energy_j"], 6), 12.5)


if __name__ == "__main__":
    unittest.main()
