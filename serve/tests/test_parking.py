"""The model cache: the budget and LRU books, and the router parking a model it switches away from instead of ending it."""
from __future__ import annotations

import contextlib
import io
import json
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server
from serve.engine.errors import EngineStuck, WakeBlocked
from serve.frontend import ChatTemplate
from serve.parking import ModelCache
from serve.router import Router
from serve.service_core import RamShort
from serve.service import Service
from serve.tests.test_router import Base, SwapEngine, TEMPLATE
from serve.util.text import ByteTokenizer


class Books(unittest.TestCase):
    def test_a_budget_below_one_mib_is_refused(self):
        with self.assertRaises(ValueError):
            ModelCache(0)

    def test_what_fits_evicts_nothing(self):
        c = ModelCache(1000)
        c.add("a", 400)
        self.assertEqual(c.eviction_for(600), [])
        self.assertEqual(c.total_mib(), 400)

    def test_the_least_recently_used_goes_first_and_only_as_many_as_needed(self):
        c = ModelCache(1000)
        for k, mib in (("a", 300), ("b", 300), ("c", 300)):
            c.add(k, mib)
        self.assertEqual(c.eviction_for(200), ["a"])
        self.assertEqual(c.eviction_for(500), ["a", "b"])
        self.assertEqual(c.eviction_for(1000), ["a", "b", "c"])

    def test_parking_again_makes_it_the_most_recent(self):
        c = ModelCache(1000)
        c.add("a", 300)
        c.add("b", 300)
        c.add("a", 350)
        self.assertEqual(c.keys(), ["b", "a"])
        self.assertEqual(c.total_mib(), 650)

    def test_more_than_the_budget_never_fits(self):
        c = ModelCache(1000)
        c.add("a", 100)
        self.assertIsNone(c.eviction_for(1001))
        self.assertEqual(c.eviction_for(1000), ["a"])

    def test_taking_a_model_returns_what_it_held(self):
        c = ModelCache(1000)
        c.add("a", 300)
        self.assertEqual(c.take("a"), 300)
        self.assertNotIn("a", c)
        self.assertEqual(c.total_mib(), 0)

    def test_over_budget_names_the_oldest_until_it_fits(self):
        c = ModelCache(1000)
        for k, mib in (("a", 500), ("b", 500), ("c", 500)):
            c.add(k, mib)
        self.assertEqual(c.over_budget(), ["a"])
        c.add("d", 900)
        self.assertEqual(c.over_budget(), ["a", "b", "c"])

    def test_low_ram_names_the_oldest_only_when_it_is_low_and_known(self):
        c = ModelCache(1000)
        self.assertIsNone(c.short_of_ram(10, 100))            # nothing parked
        c.add("a", 300)
        c.add("b", 300)
        self.assertEqual(c.short_of_ram(99, 100), "a")
        self.assertIsNone(c.short_of_ram(100, 100))
        self.assertIsNone(c.short_of_ram(None, 100))          # unreadable: nothing is guessed


class ParkEngine(SwapEngine):
    """A swap engine that can sleep: sleeping and waking are recorded; an evicted one is gone."""

    def can_sleep(self):
        return True

    def sleep(self, ram_check=None, timeout=120.0):
        why = ram_check() if ram_check is not None else None
        if why is not None:
            raise ValueError(why)
        self.asleep = True
        self.parked = {0: 1}
        self.events.append(("sleep", self.name))

    def wake(self, timeout=120.0, vram_check=None):
        self.asleep = False
        self.events.append(("wake", self.name))

    def discard(self):
        self.events.append(("evict", self.name))
        self.up, self.unloaded, self.asleep = False, True, False

    def held_mib(self):
        return 0

    def close(self):
        self.events.append(("close", self.name))
        self.up, self.asleep = False, False


class Parking(Base):
    NAMES = ("A", "B", "C")
    BUDGET = 10_000
    HELD = {"A": 3000, "B": 3000, "C": 3000}
    REFUSE = {}
    FLOOR = 3072

    def setUp(self):
        tok = ByteTokenizer()
        self.events = []
        self.engines = {n: ParkEngine(tok, n, self.events) for n in self.NAMES}
        self.svcs = {n: Service(e, tok, ChatTemplate.from_file(TEMPLATE), model_name=n) for n, e in self.engines.items()}
        for n, svc in self.svcs.items():
            self.engines[n].model_path = f"/packs/{n}.basalt"
            svc.park_need_mib = lambda n=n: self.HELD[n]
            svc.held_mib = lambda n=n: self.HELD[n]
            svc.park_refusal = lambda floor, n=n: self.REFUSE.get(n)
        self.router = self.make_router()
        self.out = io.StringIO()
        self.printing = mock.patch("builtins.print", lambda *a, **k: self.out.write(" ".join(map(str, a)) + "\n"))
        self.printing.start()
        from serve.handler import serve
        self.httpd = serve(self.router, port=0)
        self.port = self.httpd.server_address[1]

    def make_router(self):
        return Router(list(self.svcs.values()), self.BUDGET, self.FLOOR)

    def tearDown(self):
        self.printing.stop()
        super().tearDown()

    def parked(self):
        return [s.model for s in self.router.cache.keys()]

    def test_a_model_swapped_away_from_sleeps_and_wakes_for_its_next_turn(self):
        for name in ("A", "B", "A"):
            self.assertEqual(self.chat(name)[0], 200)
        self.assertEqual([e for e in self.events if e[0] in ("start", "end", "sleep", "wake", "evict")],
                         [("start", "A"), ("sleep", "A"), ("start", "B"), ("sleep", "B"), ("wake", "A")])
        self.assertEqual(self.parked(), ["B"])
        self.assertIn("parked A: 2.9 GiB in RAM, 2.9 GiB of 9.8 GiB parked", self.out.getvalue())

    def test_models_report_what_they_hold_parked(self):
        self.chat("A")
        self.chat("B")
        rows = {m["id"]: m for m in self.get("/v1/models")[1]["data"]}
        self.assertEqual((rows["A"]["parked_mib"], rows["B"]["parked_mib"], rows["C"]["parked_mib"]), (3000, None, None))

    def test_the_least_recently_used_is_ended_when_the_budget_is_full(self):
        self.router.cache.budget_mib = 5000
        for name in ("A", "B", "C"):
            self.assertEqual(self.chat(name)[0], 200)
        self.assertIn(("evict", "A"), self.events)
        self.assertEqual(self.parked(), ["B"])
        self.assertIn("unparked A: the budget needs", self.out.getvalue())

    def test_a_model_over_the_whole_budget_is_ended_and_says_so(self):
        self.router.cache.budget_mib = 2000
        self.chat("A")
        self.chat("B")
        self.assertEqual(self.parked(), [])
        self.assertIn(("end", "A"), self.events)
        self.assertIn("not parked: A: it holds 2.9 GiB, over the 2.0 GiB budget, ended", self.out.getvalue())

    def test_a_ram_refusal_ends_the_model_and_says_why(self):
        self.REFUSE = {"A": "RAM: 100 MiB free"}
        self.chat("A")
        self.chat("B")
        self.assertEqual(self.parked(), [])
        self.assertEqual(self.events.count(("end", "A")), 1)
        self.assertIn("not parked: A: RAM: 100 MiB free, ended", self.out.getvalue())

    def test_a_floor_refusal_names_the_floor(self):
        self.REFUSE = {"A": RamShort(100, 3000, self.FLOOR, floor=True)}
        self.chat("A")
        self.chat("B")
        self.assertIn("not parked: A: RAM: 100 MiB free, 3000 MiB of GPU state to hold and the 3072 MiB floor to keep, ended",
                      self.out.getvalue())

    def test_low_ram_ends_the_least_recently_used_parked_model(self):
        for name in ("A", "B", "C"):
            self.chat(name)
        self.assertEqual(self.parked(), ["A", "B"])
        with mock.patch("serve.router.available_ram_mib", return_value=1000):
            self.router.guard_once()
        self.assertEqual(self.parked(), ["B"])
        self.assertIn(("evict", "A"), self.events)
        self.assertIn("under the 3072 MiB floor", self.out.getvalue())
        with mock.patch("serve.router.available_ram_mib", return_value=50_000):
            self.router.guard_once()
        self.assertEqual(self.parked(), ["B"])

    def test_a_parked_engine_that_ended_by_itself_leaves_the_books(self):
        self.chat("A")
        self.chat("B")
        self.engines["A"].up = False                           # an idle unload
        self.chat("C")
        self.assertEqual(self.parked(), ["B"])
        self.chat("A")
        self.assertEqual(self.events.count(("start", "A")), 2)

    def test_stopping_ends_the_loaded_model_before_the_parked_ones(self):
        for name in ("A", "B"):
            self.chat(name)
        closed = []
        for n, e in self.engines.items():
            e.close = lambda n=n: closed.append(n)
        self.router.stop()
        self.assertEqual(closed, ["B", "A"])

    def test_guard_evicting_target_around_swap_does_not_crash_and_loads_cold(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual(self.parked(), ["A"])
        real_prune = self.router.prune
        fired = []

        def evict_in_prune():
            real_prune()
            if not fired:
                fired.append(1)
                with mock.patch("serve.router.available_ram_mib", return_value=1000):
                    self.router.guard_once()

        self.router.prune = evict_in_prune
        self.assertEqual(self.chat("A")[0], 200)
        self.router.prune = real_prune
        self.assertIn(("evict", "A"), self.events)
        self.assertEqual(self.events.count(("start", "A")), 2)
        self.assertIs(self.router.current, self.svcs["A"])

        # A guard check firing during the swap print cannot evict the target once taken under park_lock.
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual(self.parked(), ["A"])
        guard_ran = []

        def print_with_guard(*args, **kwargs):
            text = " ".join(map(str, args))
            self.out.write(text + "\n")
            if "swap B -> A" in text and not guard_ran:
                guard_ran.append(1)
                with mock.patch("serve.router.available_ram_mib", return_value=1000):
                    self.router.guard_once()

        with mock.patch("builtins.print", print_with_guard):
            self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(guard_ran, [1])
        self.assertIn(("wake", "A"), self.events)
        self.assertEqual(self.events.count(("start", "A")), 2)
        self.assertIs(self.router.current, self.svcs["A"])

    def load_pool(self):
        a, b = self.svcs["A"], self.svcs["B"]
        self.router.pools[a] = (a, b)
        self.router.primary.update({a: a, b: a})
        self.assertEqual(self.chat("A")[0], 200)
        return a, b

    def test_partial_pool_departure_does_not_cache_active_siblings(self):
        a, b = self.load_pool()
        self.REFUSE = {"B": "RAM short"}
        with mock.patch.object(b.engine, "unload", side_effect=EngineStuck("still releasing")):
            self.assertEqual(self.chat("C")[0], 503)
        self.assertIs(self.router.current, a)
        self.assertEqual(self.parked(), [])
        self.assertIn(("evict", "A"), self.events)
        self.assertTrue(b.engine.alive())
        self.assertEqual(self.chat("A")[0], 200)

    def test_stuck_woken_replica_keeps_pool_active_and_evicts_sleeper(self):
        a, b = self.load_pool()
        self.assertEqual(self.chat("C")[0], 200)
        self.assertEqual(self.parked(), ["A", "B"])
        with mock.patch.object(b.engine, "wake", side_effect=WakeBlocked("card busy")), \
                mock.patch.object(a.engine, "unload", side_effect=EngineStuck("still releasing")):
            self.assertEqual(self.chat("A")[0], 503)
        self.assertIs(self.router.current, a)
        self.assertIn(("wake", "A"), self.events)
        self.assertTrue(a.engine.alive())
        self.assertEqual(self.parked(), ["C"])
        self.assertIn(("evict", "B"), self.events)
        self.assertFalse(b.engine.alive())

    def test_blocked_wake_evicts_oversized_target_without_displacing_victim(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.chat("B")[0], 200)
        self.HELD = dict(self.HELD, A=self.BUDGET + 1)
        with mock.patch.object(self.engines["A"], "wake", side_effect=WakeBlocked("card busy")):
            self.assertEqual(self.chat("A")[0], 503)
        self.assertEqual(self.parked(), ["B"])
        self.assertIn(("evict", "A"), self.events)
        self.assertFalse(self.engines["A"].alive())

    def test_blocked_wake_restores_target_within_budget(self):
        self.router.cache.budget_mib = 3000
        for name in ("A", "B"):
            self.assertEqual(self.chat(name)[0], 200)
        with mock.patch.object(self.engines["A"], "wake", side_effect=WakeBlocked("card busy")):
            self.assertEqual(self.chat("A")[0], 503)
        self.assertEqual(self.parked(), ["A"])
        self.assertEqual(self.router.cache.total_mib(), 3000)
        self.assertIn(("evict", "B"), self.events)
        self.assertEqual(self.chat("A")[0], 200)
        self.assertIn(("wake", "A"), self.events)

    def test_swap_failure_before_wake_returns_target_to_cache(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.chat("B")[0], 200)
        self.REFUSE = {"B": "RAM: 100 MiB free"}
        self.engines["B"].unload = mock.Mock(side_effect=EngineStuck("still releasing"))
        status, _ = self.chat("A")
        self.assertEqual(status, 503)
        self.assertIs(self.router.current, self.svcs["B"])
        self.assertEqual(self.parked(), ["A"])
        self.assertTrue(self.engines["A"].asleep)
        rows = {m["id"]: m for m in self.get("/v1/models")[1]["data"]}
        self.assertEqual(rows["A"]["parked_mib"], 3000)

    def test_unloading_a_parked_model_evicts_it_without_waking_and_keeps_current(self):
        for path, name in (("/v1/unload", "A"), ("/models/unload", "C")):
            self.assertEqual(self.chat(name)[0], 200)
            self.assertEqual(self.chat("B")[0], 200)
            self.assertEqual(self.parked(), [name])
            eng = self.engines[name]
            eng.unload = mock.Mock(side_effect=AssertionError("unload must not resume a parked model"))
            eng.close = mock.Mock(side_effect=AssertionError("close must not resume a parked model"))
            status, body = self.post(path, {"model": name})
            self.assertEqual(status, 200, body)
            self.assertEqual(json.loads(body)["status"], "unloaded")
            self.assertIn(("evict", name), self.events)
            eng.unload.assert_not_called()
            eng.close.assert_not_called()
            self.assertEqual(self.parked(), [])
            rows = {m["id"]: m for m in self.get("/v1/models")[1]["data"]}
            self.assertIsNone(rows[name]["parked_mib"])
            self.assertEqual(rows[name]["status"]["value"], "unloaded")
            self.assertIs(self.router.current, self.svcs["B"])
            self.assertTrue(self.engines["B"].up)
        self.assertEqual(self.chat("B")[0], 200)

    def test_unloading_the_active_model_clears_current(self):
        def wait_for_turn_to_end(model):
            # The HTTP body can arrive before the handler releases its router turn.
            svc = self.svcs[model]
            with self.router.cv:
                self.assertTrue(self.router.cv.wait_for(lambda: self.router.busy[svc] == 0, timeout=5.0),
                                f"{model} still has a request turn")

        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.chat("B")[0], 200)
        self.assertIs(self.router.current, self.svcs["B"])
        wait_for_turn_to_end("B")
        status, body = self.post("/v1/unload", {"model": "B"})
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)["status"], "unloaded")
        self.assertFalse(self.engines["B"].up)
        self.assertIsNone(self.router.current)
        self.assertEqual(self.parked(), ["A"])
        status, body = self.post("/v1/unload", {"model": "B"})
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)["status"], "not loaded")
        self.assertEqual(self.chat("C")[0], 200)
        self.assertIs(self.router.current, self.svcs["C"])
        self.assertEqual(self.events.count(("end", "B")), 1)
        wait_for_turn_to_end("C")
        status, body = self.post("/unload", {})
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)["status"], "unloaded")
        self.assertIsNone(self.router.current)

    def test_idle_unload_on_a_parked_model_respects_idle_for_and_evicts(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.chat("B")[0], 200)
        self.engines["A"].unload = mock.Mock(side_effect=AssertionError("unload must not resume a parked model"))
        self.engines["A"].close = mock.Mock(side_effect=AssertionError("close must not resume a parked model"))
        self.svcs["A"].last_request_at = time.time()
        self.assertEqual(self.router.unload(self.svcs["A"], idle_for=60), "busy")
        self.assertEqual(self.parked(), ["A"])
        self.svcs["A"].last_request_at = time.time() - 120
        self.assertEqual(self.router.unload(self.svcs["A"], idle_for=60), "unloaded")
        self.assertIn(("evict", "A"), self.events)
        self.engines["A"].unload.assert_not_called()
        self.engines["A"].close.assert_not_called()
        self.assertEqual(self.parked(), [])
        self.assertIs(self.router.current, self.svcs["B"])
        self.assertIn("unparked A: idle 60 s", self.out.getvalue())

        # Service.start_idle_unload with router.unload as unloader evicts a parked model in the background.
        self.assertEqual(self.chat("C")[0], 200)
        self.assertEqual(self.chat("B")[0], 200)
        self.engines["C"].unload = mock.Mock(side_effect=AssertionError("unload must not resume a parked model"))
        self.engines["C"].close = mock.Mock(side_effect=AssertionError("close must not resume a parked model"))
        self.svcs["C"].idle_unload_s = 1
        self.svcs["C"].last_request_at = time.time() - 10
        self.svcs["C"].start_idle_unload(unloader=lambda idle_for=None: self.router.unload(self.svcs["C"], idle_for=idle_for))
        self.wait_until(lambda: ("evict", "C") in self.events)
        self.engines["C"].unload.assert_not_called()
        self.engines["C"].close.assert_not_called()
        self.assertEqual(self.parked(), [])
        self.assertIs(self.router.current, self.svcs["B"])


class PooledParkingIdleUnload(Base):
    NAMES = ("A", "B")
    BUDGET = 10_000
    FLOOR = 3072

    def setUp(self):
        tok = ByteTokenizer()
        self.events = []
        self.engines = {n: ParkEngine(tok, n, self.events) for n in self.NAMES}
        self.svcs = {n: Service(e, tok, ChatTemplate.from_file(TEMPLATE), model_name=n) for n, e in self.engines.items()}
        primary = self.svcs["A"]
        second = ParkEngine(tok, "A2", self.events)
        self.engines["A2"] = second
        replica = Service(second, tok, primary.template, model_name="A")
        for n, svc in (("A", primary), ("A2", replica), ("B", self.svcs["B"])):
            self.engines[n].model_path = f"/packs/{svc.model}.basalt"
            svc.park_need_mib = svc.held_mib = lambda: 3000
            svc.park_refusal = lambda floor: None
        primary.gpu_index, primary.gpu_indices = 0, [0]
        replica.gpu_index, replica.gpu_indices = 1, [1]
        replica.share_model_state(primary)
        self.router = Router(list(self.svcs.values()), self.BUDGET, self.FLOOR, pools={primary: [primary, replica]})
        self.out = io.StringIO()
        self.printing = mock.patch("builtins.print", lambda *a, **k: self.out.write(" ".join(map(str, a)) + "\n"))
        self.printing.start()
        from serve.handler import serve
        self.httpd = serve(self.router, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.printing.stop()
        super().tearDown()

    def test_idle_tick_prunes_a_parked_replica_that_exited(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.chat("B")[0], 200)
        primary, second = self.router.pools[self.svcs["A"]]
        second.engine.up = False
        self.assertEqual(self.router.unload(second, idle_for=60), "not loaded")
        self.assertEqual(self.router.cache.keys(), [primary])
        self.assertNotIn(("evict", "A2"), self.events)
        self.assertIs(self.router.current, self.svcs["B"])

    def test_idle_unload_evicts_parked_pool_replicas_without_waking(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.chat("B")[0], 200)
        primary, second = self.router.pools[self.svcs["A"]]
        self.assertEqual(self.router.cache.keys(), [primary, second])
        with mock.patch.object(self.engines["A"], "unload", side_effect=AssertionError("unload must not resume a parked model")) as u1, \
                mock.patch.object(self.engines["A"], "close", side_effect=AssertionError("close must not resume a parked model")) as c1, \
                mock.patch.object(self.engines["A2"], "unload", side_effect=AssertionError("unload must not resume a parked model")) as u2, \
                mock.patch.object(self.engines["A2"], "close", side_effect=AssertionError("close must not resume a parked model")) as c2:
            primary.last_request_at = time.time()
            second.last_request_at = time.time() - 120
            self.assertEqual(self.router.unload(primary, idle_for=60), "busy")
            self.assertEqual(self.router.unload(second, idle_for=60), "unloaded")
            self.assertIn(("evict", "A2"), self.events)
            self.assertEqual(self.router.cache.keys(), [primary])
            rows = {m["id"]: m for m in self.get("/v1/models")[1]["data"]}
            self.assertEqual(rows["A"]["parked_mib"], 3000)

            primary.idle_unload_s = 1
            primary.last_request_at = time.time() - 10
            primary.start_idle_unload(unloader=lambda idle_for=None, r=primary: self.router.unload(r, idle_for=idle_for))
            self.wait_until(lambda: ("evict", "A") in self.events)
            self.assertEqual(self.router.cache.keys(), [])
            rows = {m["id"]: m for m in self.get("/v1/models")[1]["data"]}
            self.assertIsNone(rows["A"]["parked_mib"])
            self.assertEqual(self.router.unload(primary, idle_for=60), "not loaded")
            for fn in (u1, c1, u2, c2):
                fn.assert_not_called()
            self.assertIs(self.router.current, self.svcs["B"])


class FloorRefusal(unittest.TestCase):
    """Service.park_refusal itself: below the RAM floor the refusal names the floor, not only the margin."""

    def test_a_refusal_below_the_floor_names_the_floor(self):
        svc = Service.__new__(Service)
        with mock.patch.object(Service, "_sleep_fits", return_value=None), \
                mock.patch.object(Service, "_gpu_state_mib", return_value=3000), \
                mock.patch("serve.service_sleep.available_ram_mib", return_value=100):
            why = svc.park_refusal(3072)
        self.assertIsInstance(why, RamShort)
        self.assertEqual(why.fields, {"ram_free_mib": 100, "state_mib": 3000, "keep_mib": 3072})
        self.assertIn("MiB floor", str(why))


class Off(Base):
    def test_without_a_cache_a_swap_ends_the_engine_and_the_rows_say_nothing_of_parking(self):
        self.chat("A")
        self.chat("B")
        self.assertIn(("end", "A"), self.events)
        self.assertIsNone(self.router.cache)
        for row in self.get("/v1/models")[1]["data"]:
            self.assertNotIn("parked_mib", row)


class Setting(unittest.TestCase):
    def services(self, n=2, reserve=None):
        return [SimpleNamespace(engine=SimpleNamespace(spawn=(None, ["--ram-reserve-mib", str(reserve)] if reserve is not None else [])))
                for _ in range(n)]

    def plan(self, mib, services, mock_engine=False, linux=True, total=65536):
        a = SimpleNamespace(model_cache_mib=mib, mock_engine=mock_engine)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch("serve.engine.suspend.available", return_value=linux), \
                mock.patch("serve.server.meminfo_mib", return_value=total):
            return server.model_cache_plan(a, services), out.getvalue()

    def refused(self, *args, **kw):
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            self.plan(*args, **kw)
        return err.getvalue()

    def test_unset_is_off_and_prints_nothing(self):
        self.assertEqual(self.plan(0, self.services()), ((0, 0), ""))
        self.assertEqual(self.plan(0, self.services(1)), ((0, 0), ""))

    def test_the_floor_is_the_highest_reserve_and_a_margin_and_the_start_line_says_so(self):
        (budget, floor), line = self.plan(20000, self.services())
        self.assertEqual((budget, floor), (20000, 3072))
        self.assertIn("up to 20000 MiB", line)
        self.assertIn("under 3072 MiB", line)
        self.assertEqual(self.plan(20000, self.services(reserve=8192))[0], (20000, 9216))
        self.assertEqual(self.plan(20000, self.services(reserve=0))[0], (20000, 1024))

    def test_a_setting_that_cannot_work_stops_the_start(self):
        self.assertIn("0 (off) or more", self.refused(-1, self.services()))
        self.assertIn("two or more models", self.refused(100, self.services(1)))
        self.assertIn("not --mock-engine", self.refused(100, self.services(), mock_engine=True))
        self.assertIn("Linux only", self.refused(100, self.services(), linux=False))
        self.assertIn("more than this machine can park", self.refused(63000, self.services()))


if __name__ == "__main__":
    unittest.main()
