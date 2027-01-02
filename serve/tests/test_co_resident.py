"""Several models loaded at once (max-loaded-models) and the queue limits (max-queue, queue-timeout)."""
from __future__ import annotations

import http.client
import io
import json
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from serve import handler, server, start_checks
from serve.config import build_parser
from serve.frontend import ChatTemplate
from serve.router import Router
from serve.service import Service
from serve.tests.test_parking import ParkEngine
from serve.tests.test_router import ROUTES, TEMPLATE, Base
from serve.util.text import ByteTokenizer


class CardEngine(ParkEngine):
    """A swap engine that sleeps, parks and resizes its VRAM reserve, each recorded."""

    def vram(self, reserve_mib):
        self.events.append(("vram", self.name, reserve_mib))
        return {"vram_free_mib": 100, "expert_slots": 1}


class CoResident(Base):
    NAMES = ("A", "B", "C")
    CARDS = {"A": [0], "B": [1], "C": [2]}
    MAX = 2
    CACHE = 0
    SHARED = False                                   # --co-resident: models may share a card

    def wait_for_idle(self):
        # The client can read the reply before the handler releases its turn.
        with self.router.cv:
            self.assertTrue(self.router.cv.wait_for(lambda: self.router.running == 0, timeout=5))

    def setUp(self):
        tok = ByteTokenizer()
        self.events = []
        self.engines = {n: CardEngine(tok, n, self.events) for n in self.NAMES}
        self.svcs = {n: Service(e, tok, ChatTemplate.from_file(TEMPLATE), model_name=n) for n, e in self.engines.items()}
        for n, svc in self.svcs.items():
            self.engines[n].model_path = f"/packs/{n}.basalt"
            svc.gpu_indices = self.CARDS[n]
            svc.gpu_index = self.CARDS[n][0]
            svc._sleep_fits = lambda *a, **k: None
            svc.park_need_mib = svc.held_mib = lambda: 1000
            svc.park_refusal = lambda floor: None
        self.out = io.StringIO()
        self.printing = mock.patch("builtins.print", lambda *a, **k: self.out.write(" ".join(map(str, a)) + "\n"))
        self.printing.start()
        self.router = Router(list(self.svcs.values()), self.CACHE, 1024 if self.CACHE else 0, max_loaded=self.MAX,
                             pools=self.pools(), allow_shared=self.SHARED)
        self.httpd = handler.serve(self.router, port=0)
        self.port = self.httpd.server_address[1]

    def pools(self):
        return None

    def tearDown(self):
        self.printing.stop()
        super().tearDown()

    def check_concurrent_reserves(self, order):
        self.chat("A")
        self.chat("B")
        self.wait_for_idle()
        entered, blocked, resume = threading.Event(), threading.Event(), threading.Event()
        lock = self.router._vram_lock
        resize = self.engines["B"].vram

        def acquire():
            if not lock.acquire(blocking=False):
                blocked.set()
                lock.acquire()

        def pause(reserve):
            result = resize(reserve)
            if reserve == 512:
                entered.set()
                resume.wait(5)
            return result

        with mock.patch.object(self.router, "_vram_lock") as guard, mock.patch.object(self.engines["B"], "vram", pause):
            guard.__enter__.side_effect = acquire
            guard.__exit__.side_effect = lambda *args: lock.release()
            with ThreadPoolExecutor(2) as pool:
                first = pool.submit(self.router.vram, 512)
                try:
                    self.assertTrue(entered.wait(5))
                    second = pool.submit(self.router.vram, 1024)
                    self.assertTrue(blocked.wait(5))
                finally:
                    resume.set()
                first.result()
                second.result()
        self.assertTrue(all(s.vram_reserve == 1024 for s in self.router.engines))
        self.assertEqual([e for e in self.events if e[0] == "vram"],
                         [("vram", name, reserve) for reserve in (512, 1024) for name in order])

    def loaded(self):
        return [s.model for s in self.router.loaded_models()]

    def ends(self):
        return [e[1] for e in self.events if e[0] in ("end", "sleep", "evict")]


class TwoAtOnce(CoResident):
    def test_two_models_load_once_and_serve_at_the_same_time(self):
        self.engines["A"].release.clear()
        replies = {}
        first = self.chat_later("A", replies)
        self.wait_until(lambda: self.engines["A"].generating == 1)
        self.assertEqual(self.chat("B")[0], 200)              # B loads and answers while A still generates
        self.assertEqual(self.engines["A"].generating, 1)
        self.engines["A"].release.set()
        first.join(10)
        self.assertEqual(replies["A"][0], 200)
        for name in ("A", "B", "A", "B"):
            self.assertEqual(self.chat(name)[0], 200)
        self.assertEqual(self.order(), [("start", "A"), ("start", "B")])
        self.assertEqual(self.ends(), [])
        self.assertEqual(self.loaded(), ["A", "B"])
        rows = {m["id"]: m["status"]["value"] for m in self.get("/v1/models")[1]["data"]}
        self.assertEqual(rows, {"A": "loaded", "B": "loaded", "C": "unloaded"})
        self.assertEqual(self.get("/health")[1]["loaded_models"], ["A", "B"])
        self.assertEqual(self.get("/v1/status")[1]["loaded_models"], ["A", "B"])
        self.assertEqual(self.get("/metrics")[1]["loaded_models"], ["A", "B"])

    def test_a_loaded_model_does_not_queue_behind_another_model_s_load(self):
        self.chat("A")
        self.engines["C"].hold_start = True                   # C's load takes its time
        replies = {}
        late = self.chat_later("C", replies)
        self.wait_until(lambda: ("start", "C") in self.events)
        self.assertEqual(self.chat("A")[0], 200)              # A answers during C's load
        self.engines["C"].gate.set()
        late.join(10)
        self.assertEqual(replies["C"][0], 200)


class Eviction(CoResident):
    def test_the_least_recently_used_idle_model_makes_room_when_the_count_is_full(self):
        for name in ("A", "B", "A"):
            self.chat(name)
        self.assertEqual(self.chat("C")[0], 200)
        self.assertEqual(self.ends(), ["B"])                  # B was used longest ago
        self.assertEqual(self.loaded(), ["A", "C"])
        self.assertIn("[server] swap B -> C (1 waiting)", self.out.getvalue())

    def test_a_model_on_a_needed_card_goes_whatever_its_age(self):
        self.svcs["C"].gpu_indices = [0, 2]                   # C needs A's card
        for name in ("A", "B", "A"):
            self.chat(name)
        self.chat("C")
        self.assertEqual(self.ends(), ["A"])
        self.assertEqual(self.loaded(), ["B", "C"])

    def test_a_busy_model_is_never_ended_mid_request(self):
        self.chat("B")
        self.engines["A"].release.clear()
        replies = {}
        running = self.chat_later("A", replies)
        self.wait_until(lambda: self.engines["A"].generating == 1)
        self.chat("B")                                       # B is the most recent, A the busy least recent
        self.assertEqual(self.chat("C")[0], 200)
        self.assertEqual(self.ends(), ["B"])                  # the idle one went
        self.assertEqual(self.engines["A"].generating, 1)
        self.engines["A"].release.set()
        running.join(10)
        self.assertEqual(replies["A"][0], 200)

    def test_a_model_needed_gone_drains_first_and_its_new_requests_wait(self):
        self.svcs["C"].gpu_indices = [0]
        self.chat("B")
        self.engines["A"].release.clear()
        replies = {}
        running = self.chat_later("A", replies, key="first")
        self.wait_until(lambda: self.engines["A"].generating == 1)
        waiting = self.chat_later("C", replies)
        self.wait_until(lambda: self.queued() == ["C"])
        later = self.chat_later("A", replies, key="second")  # queues behind C: A must end for C
        self.wait_until(lambda: self.queued() == ["C", "A"])
        self.assertEqual(self.chat("B")[0], 200)              # B is on its own card: it goes at once
        self.assertEqual(self.ends(), [])
        self.engines["A"].release.set()
        for t in (running, waiting, later):
            t.join(10)
        self.assertEqual([replies[k][0] for k in ("first", "C", "second")], [200, 200, 200])
        self.assertEqual(self.order(), [("start", "B"), ("start", "A"), ("end", "A"), ("start", "C"),
                                        ("end", "C"), ("start", "A")])  # A needs card 0 back from C

    def test_unloading_one_model_keeps_the_other(self):
        self.chat("A")
        self.chat("B")
        self.assertEqual(self.post("/v1/unload", {"model": "A"})[0], 200)
        self.assertEqual(self.loaded(), ["B"])
        self.assertEqual(self.chat("C")[0], 200)              # room under the count: nothing else goes
        self.assertEqual(self.ends(), ["A"])
        self.assertEqual(self.post("/v1/load", {"model": "A"})[0], 200)
        self.assertEqual(self.ends(), ["A", "B"])


class SharedCards(CoResident):
    """--co-resident on: two models stay loaded beside each other on one card."""

    CARDS = {"A": [0], "B": [0], "C": [0]}
    SHARED = True

    def test_two_models_stay_loaded_on_the_same_card(self):
        self.chat("A")
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual(self.ends(), [])
        self.assertEqual(self.loaded(), ["A", "B"])

    def test_the_least_recently_used_idle_model_makes_room_on_the_shared_card(self):
        for name in ("A", "B", "A"):
            self.chat(name)
        self.assertEqual(self.chat("C")[0], 200)
        self.assertEqual(self.ends(), ["B"])                  # B was used longest ago
        self.assertEqual(self.loaded(), ["A", "C"])


class SharedCardDefault(CoResident):
    """The setting off (the default): a card collision still swaps the models, as before."""

    CARDS = {"A": [0], "B": [0], "C": [0]}

    def test_a_shared_card_still_swaps_without_the_setting(self):
        self.chat("A")
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual(self.ends(), ["A"])
        self.assertEqual(self.loaded(), ["B"])


class IdleUnload(CoResident):
    def test_idle_unload_ends_only_the_idle_model(self):
        self.chat("A")
        self.engines["B"].release.clear()
        replies = {}
        running = self.chat_later("B", replies)
        self.wait_until(lambda: self.engines["B"].generating == 1)
        self.svcs["A"].last_request_at = self.svcs["B"].last_request_at = time.time() - 100
        self.assertEqual(self.router.unload(self.svcs["B"], idle_for=50), "busy")
        self.assertEqual(self.router.unload(self.svcs["A"], idle_for=50), "unloaded")
        self.assertEqual(self.loaded(), ["B"])
        self.engines["B"].release.set()
        running.join(10)
        self.assertEqual(replies["B"][0], 200)


class Parked(CoResident):
    CACHE = 10_000

    def test_reset_reaches_parked_model_on_wake(self):
        self.chat("A")
        self.wait_for_idle()
        self.router.vram(3000)
        self.chat("B")
        self.chat("C")
        self.wait_for_idle()
        self.assertTrue(self.engines["A"].asleep)
        self.router.vram(None)
        self.assertNotIn(("vram", "A", None), self.events)
        self.assertEqual(self.chat("A")[0], 200)
        self.assertIn(("vram", "A", None), self.events)

    def test_a_model_that_makes_room_is_parked_and_wakes_beside_the_other(self):
        for name in ("A", "B", "C"):
            self.chat(name)
        self.assertEqual([s.model for s in self.router.cache.keys()], ["A"])
        self.assertEqual(self.loaded(), ["B", "C"])
        self.chat("A")                                       # wakes A; B is now the least recently used
        self.assertIn(("wake", "A"), self.events)
        self.assertEqual([s.model for s in self.router.cache.keys()], ["B"])
        self.assertEqual(self.loaded(), ["C", "A"])
        self.assertEqual([e for e in self.events if e[0] in ("start", "sleep", "wake")],
                         [("start", "A"), ("start", "B"), ("sleep", "A"), ("start", "C"), ("sleep", "B"), ("wake", "A")])


class Control(CoResident):
    def control(self, path):
        c = self.conn()
        try:
            c.request("POST", path, body=b"{}", headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def test_sleep_and_wake_cover_every_loaded_model(self):
        self.chat("A")
        self.chat("B")
        self.wait_for_idle()
        self.assertEqual(self.control("/sleep"), (200, {"status": "asleep"}))
        self.assertTrue(self.engines["A"].asleep and self.engines["B"].asleep)
        self.assertEqual([s.model for s in self.router.slept], ["A", "B"])
        self.assertEqual(self.chat("A")[0], 503)              # the hold covers every model
        self.assertEqual(self.control("/wake"), (200, {"status": "awake"}))
        self.assertFalse(self.engines["A"].asleep or self.engines["B"].asleep)
        self.assertEqual(self.router.slept, [])
        self.assertEqual(self.loaded(), ["A", "B"])
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual(self.order(), [("start", "A"), ("start", "B")])

    def test_cache_clear_reaches_the_loaded_model_while_another_loads(self):
        self.assertEqual(self.chat("A")[0], 200)
        clear = self.engines["A"].clear_cache = mock.Mock(return_value={"conversations": 2})
        self.engines["B"].hold_start = True
        t = self.chat_later("B")
        try:
            self.wait_until(lambda: ("start", "B") in self.events)
            status, out = self.control("/v1/cache/clear")
            self.assertEqual(status, 200)
            clear.assert_called_once_with()
            self.assertEqual(out["conversations"], 2)
            clear.side_effect = TimeoutError("late")
            self.assertEqual(self.control("/v1/cache/clear")[0], 504)
        finally:
            self.engines["B"].gate.set()
            t.join(10)

    def test_vram_applies_to_every_loaded_model(self):
        self.chat("A")
        self.chat("B")
        status, out = self.control_vram(512)
        self.assertEqual(status, 200)
        self.assertEqual([m["model"] for m in out["models"]], ["B", "A"])
        self.assertEqual(sorted(e for e in self.events if e[0] == "vram"), [("vram", "A", 512), ("vram", "B", 512)])
        self.assertEqual(self.svcs["C"].vram_reserve, 512)    # a model loaded later applies it

    def test_vram_reaches_running_model_during_another_load(self):
        self.chat("A")
        self.wait_for_idle()
        self.engines["B"].hold_start = True
        t = self.chat_later("B")
        try:
            self.wait_until(lambda: ("start", "B") in self.events)
            self.router.vram(512)
            self.assertIn(("vram", "A", 512), self.events)
        finally:
            self.engines["B"].gate.set()
            t.join(10)

    def test_rejected_reserve_leaves_unloaded_models_alone(self):
        self.chat("A")
        self.wait_for_idle()
        self.router.vram(512)
        with mock.patch.object(self.engines["A"], "vram", side_effect=ValueError("below floor")):
            with self.assertRaises(ValueError):
                self.router.vram(0)
        self.assertEqual([s.vram_reserve for s in self.svcs.values()], [512] * 3)

    def test_late_registration_inherits_reserve(self):
        self.router.vram(512)
        a = self.svcs["A"]
        late = Service(CardEngine(a.tok, "D", self.events), a.tok, a.template, model_name="D")
        with mock.patch.object(self.router, "registry") as registry:
            registry.slots = []
            self.router.add_service(late, 3)
        self.assertEqual(late.vram_reserve, 512)

    def test_unloaded_model_supersedes_queued_resize(self):
        self.chat("A")
        self.chat("B")
        self.wait_for_idle()
        a = self.svcs["A"]
        worker = a._vram_worker
        resume = threading.Event()

        def delayed():
            resume.wait(5)
            worker()

        with mock.patch.object(a, "_vram_worker", delayed), a.fifo:
            self.router.vram(512)
            thread = a.vram_worker
        try:
            self.assertEqual(self.router.unload(a), "unloaded")
            self.router.vram(1024)
        finally:
            resume.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(a.vram_reserve, 1024)
        self.assertIsNone(a.vram_state()["pending"])

    def test_concurrent_reserves_agree_across_models(self):
        self.check_concurrent_reserves(["B", "A"])

    def control_vram(self, reserve):
        c = self.conn()
        try:
            c.request("POST", "/v1/vram", body=json.dumps({"reserve_mib": reserve}).encode(),
                      headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()


class SleepOne(CoResident):
    """POST /sleep and /wake naming a model: that model sleeps as idle-sleep does, the others keep serving."""

    def control(self, path, body):
        c = self.conn()
        try:
            c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def rows(self):
        return {m["id"]: m for m in self.get("/v1/models")[1]["data"]}

    def test_one_model_sleeps_and_its_next_request_wakes_it(self):
        self.chat("A")
        self.chat("B")
        self.wait_for_idle()
        self.assertEqual(self.control("/sleep", {"model": "A"}), (200, {"status": "asleep"}))
        self.assertEqual((self.engines["A"].asleep, self.engines["B"].asleep), (True, False))
        self.assertEqual(self.router.slept, [])                 # no hold: the others serve, and A's request wakes it
        self.assertEqual((self.rows()["A"]["status"]["value"], self.rows()["A"]["asleep"]), ("loaded", True))
        self.assertEqual(self.chat("B")[0], 200)
        self.assertTrue(self.engines["A"].asleep)
        self.assertEqual(self.chat("A")[0], 200)
        self.assertFalse(self.engines["A"].asleep)
        self.assertEqual([e for e in self.events if e[0] in ("start", "end", "sleep", "wake")],
                         [("start", "A"), ("start", "B"), ("sleep", "A"), ("wake", "A")])
        self.assertEqual(self.loaded(), ["B", "A"])

    def test_wake_names_one_model(self):
        self.chat("A")
        self.chat("B")
        self.wait_for_idle()
        self.control("/sleep", {"model": "B"})
        self.assertEqual(self.control("/wake", {"model": "B"}), (200, {"status": "awake"}))
        self.assertFalse(self.engines["B"].asleep)
        self.assertEqual(self.control("/wake", {"model": "A"}), (200, {"status": "awake"}))   # awake already
        self.assertEqual(self.order(), [("start", "A"), ("start", "B")])

    def test_a_model_serving_or_waiting_is_refused_and_the_others_are_not(self):
        self.chat("B")
        self.wait_for_idle()
        self.engines["A"].release.clear()
        replies = {}
        running = self.chat_later("A", replies)
        self.wait_until(lambda: self.engines["A"].generating == 1)
        self.assertEqual(self.rows()["A"]["running"], 1)
        status, body = self.control("/sleep", {"model": "A"})
        self.assertEqual((status, body["status"], body["reason"]), (409, "busy", "a request is running or queued"))
        self.assertEqual(self.control("/sleep", {"model": "B"})[0], 200)
        self.svcs["C"].gpu_indices = [0]                        # C needs A gone: it waits for A's request
        waiting = self.chat_later("C", replies)
        self.wait_until(lambda: self.queued() == ["C"])
        self.assertEqual((self.rows()["C"]["running"], self.rows()["C"]["queued"]), (0, 1))
        self.assertEqual(self.control("/wake", {"model": "C"})[0], 409)
        self.engines["A"].release.set()
        for t in (running, waiting):
            t.join(10)
        self.assertEqual((replies["A"][0], replies["C"][0]), (200, 200))
        self.wait_for_idle()
        self.assertEqual(self.rows()["C"]["running"], 0)

    def test_unknown_unsupported_and_not_loaded(self):
        self.chat("A")
        self.assertEqual(self.control("/sleep", {"model": "Z"})[0], 404)
        self.assertEqual(self.control("/sleep", {"model": "A", "x": 1})[0], 400)
        self.assertEqual(self.control("/sleep", {"model": "C"}), (503, {"status": "not loaded"}))
        self.assertEqual(self.control("/wake", {"model": "C"}), (503, {"status": "not loaded"}))
        self.assertEqual(self.order(), [("start", "A")])        # a wake never loads a model
        self.engines["A"].can_sleep = lambda: False
        status, body = self.control("/sleep", {"model": "A"})
        self.assertEqual((status, body["status"]), (501, "unsupported"))

    def test_a_swap_under_way_refuses_it(self):
        self.chat("A")
        self.chat("B")
        self.engines["C"].hold_start = True
        replies = {}
        late = self.chat_later("C", replies)
        self.wait_until(lambda: ("start", "C") in self.events)
        status, body = self.control("/sleep", {"model": "B"})   # B is not the one going, but no sleep overlaps a swap
        self.assertEqual((status, body["reason"]), (409, "another model is swapping or unloading"))
        self.engines["C"].gate.set()
        late.join(10)
        self.assertEqual(replies["C"][0], 200)

    def test_a_sleep_under_way_holds_swaps_unloads_and_the_model_s_requests(self):
        self.chat("A")
        self.chat("B")
        gate, entered, sleep = threading.Event(), threading.Event(), self.engines["A"].sleep

        def slow_sleep(*a, **k):
            entered.set()
            gate.wait(10)
            sleep(*a, **k)
        self.engines["A"].sleep = slow_sleep
        out = {}
        t = threading.Thread(target=lambda: out.update(r=self.control("/sleep", {"model": "A"})))
        t.start()
        self.assertTrue(entered.wait(10))
        replies = {}
        swap = self.chat_later("C", replies, key="C")            # the count is full: C waits for the sleep to end
        self.wait_until(lambda: self.queued() == ["C"])
        mine = self.chat_later("A", replies, key="A")            # A's request waits too
        self.wait_until(lambda: self.queued() == ["C", "A"])
        self.assertEqual(self.post("/v1/unload", {"model": "B"})[0], 409)
        self.assertEqual(self.control("/sleep", {"model": "B"})[0], 409)
        self.assertEqual(self.control("/sleep", {})[0], 409)
        self.assertNotIn(("start", "C"), self.events)
        gate.set()
        for th in (t, swap, mine):
            th.join(10)
        self.assertEqual(out["r"], (200, {"status": "asleep"}))
        self.assertEqual((replies["A"][0], replies["C"][0]), (200, 200))
        self.assertEqual(self.order(("start", "end", "sleep")),   # the sleep ended first; then C took the oldest, A
                         [("start", "A"), ("start", "B"), ("sleep", "A"), ("end", "A"), ("start", "C"), ("end", "B"),
                          ("start", "A")])


class PoolSleep(CoResident):
    """A pooled model (one replica per card) sleeps and wakes as one."""
    control = SleepOne.control
    control_vram = Control.control_vram

    def test_pending_secondary_returns_202_and_failure_restores_pool(self):
        self.chat("A")
        self.wait_for_idle()
        primary, second = self.router.pools[self.svcs["A"]]
        self.router.vram(256)
        with mock.patch.object(second.engine, "vram", side_effect=ValueError("late refusal")):
            with second.fifo:
                status, body = self.control_vram(512)
                self.assertEqual(primary.vram_reserve, 512)
                pending = self.get("/v1/status")[1]["vram"]["pending"]
            self.wait_until(lambda: second.vram_worker is None)
        self.assertEqual((status, body["status"]), (202, "pending"))
        self.assertEqual([row["status"] for row in body["replicas"]], ["ok", "pending"])
        self.wait_until(lambda: primary.vram_reserve == 256)
        self.assertEqual(second.vram_reserve, 256)
        self.assertEqual(second.vram_state()["error"], "late refusal")
        self.assertEqual(pending, {"reserve_mib": 512})
        self.assertIn("late refusal", self.get("/v1/status")[1]["vram"]["error"])

    def test_queued_primary_failure_cancels_unstarted_peer(self):
        self.chat("A")
        self.wait_for_idle()
        primary, second = self.router.pools[self.svcs["A"]]
        self.router.vram(256)
        with second.fifo, mock.patch.object(primary.engine, "vram", side_effect=ValueError("refused")):
            with primary.fifo:
                self.assertEqual(self.router.vram(512)["status"], "pending")
            self.wait_until(lambda: primary.vram_worker is None)
            self.wait_until(lambda: second.vram_state()["pending"] is None)
        self.wait_until(lambda: second.vram_worker is None)
        self.assertNotIn(("vram", "A2", 512), self.events)

    def test_newer_pending_failure_restores_last_settled_reserve(self):
        self.chat("A")
        self.wait_for_idle()
        primary, second = self.router.pools[self.svcs["A"]]
        self.router.vram(256)
        with mock.patch.object(second.engine, "vram", side_effect=ValueError("late refusal")):
            with second.fifo:
                self.router.vram(512)
                self.router.vram(1024)
            self.wait_until(lambda: second.vram_worker is None)
        self.wait_until(lambda: primary.vram_reserve == 256)
        self.assertEqual(second.vram_reserve, 256)

    def test_late_failure_cannot_undo_a_newer_post(self):
        self.chat("A")
        self.wait_for_idle()
        primary, second = self.router.pools[self.svcs["A"]]
        entered, resume, done = threading.Event(), threading.Event(), threading.Event()
        recover = self.router._recover_vram_pool

        def delayed(*args):
            entered.set()
            resume.wait(5)
            recover(*args)
            done.set()

        with mock.patch.object(self.router, "_recover_vram_pool", delayed):
            try:
                with mock.patch.object(second.engine, "vram", side_effect=ValueError("late refusal")):
                    with second.fifo:
                        self.router.vram(512)
                    self.assertTrue(entered.wait(5))
                self.router.vram(1024)
            finally:
                resume.set()
            self.assertTrue(done.wait(5))
        self.assertEqual([s.vram_reserve for s in (primary, second)], [1024, 1024])

    def test_recovery_keeps_refusal_visible_after_restoring_failed_replica(self):
        self.chat("A")
        self.wait_for_idle()
        primary, second = self.router.pools[self.svcs["A"]]
        self.router.vram(256)
        with mock.patch.object(primary.engine, "vram", side_effect=[{}, ValueError("late refusal"), {}]):
            with second.fifo:
                self.router.vram(512)
                with primary.fifo:
                    self.router.vram(1024)
                self.wait_until(lambda: primary.vram_reserve == 256)
            self.wait_until(lambda: second.vram_worker is None)
        self.assertEqual(self.get("/v1/status")[1]["vram"]["error"], "late refusal")
        self.router.vram(768)
        self.assertIsNone(self.get("/v1/status")[1]["vram"]["error"])

    def test_pending_restore_is_not_a_new_baseline(self):
        self.chat("A")
        self.wait_for_idle()
        primary, second = self.router.pools[self.svcs["A"]]
        self.router.vram(256)
        with mock.patch.object(second.engine, "vram", side_effect=ValueError("late refusal")):
            with second.fifo:
                self.router.vram(512)
                primary.fifo.acquire()
            try:
                self.wait_until(lambda: primary.vram_state()["pending"] == {"reserve_mib": 256})
                with second.fifo:
                    self.router.vram(1024)
                self.wait_until(lambda: primary.vram_state()["pending"] != {"reserve_mib": 1024})
            finally:
                primary.fifo.release()
        self.wait_until(lambda: primary.vram_worker is None)
        self.assertEqual(primary.vram_reserve, 256)

    def pools(self):
        primary = self.svcs["A"]
        second = self.engines["A2"] = CardEngine(primary.tok, "A2", self.events)
        replica = Service(second, primary.tok, primary.template, model_name="A")
        replica.gpu_index, replica.gpu_indices = 3, [3]
        replica._sleep_fits = lambda *a, **k: None
        replica.share_model_state(primary)
        return {primary: [primary, replica]}

    def test_concurrent_reserves_agree_across_replicas(self):
        self.check_concurrent_reserves(["B", "A", "A2"])

    def test_replica_refusal_restores_previous_reserve(self):
        self.chat("A")
        self.wait_for_idle()
        self.router.vram(512)
        with mock.patch.object(self.engines["A2"], "vram", side_effect=ValueError("below floor")):
            with self.assertRaisesRegex(ValueError, "below floor"):
                self.router.vram(1024)
        self.assertEqual([s.vram_reserve for s in self.router.engines], [512] * 4)
        self.assertEqual(self.events[-1], ("vram", "A", 512))

    def test_restore_failure_preserves_replica_error(self):
        self.chat("A")
        self.wait_for_idle()
        with mock.patch.object(self.engines["A"], "vram", side_effect=[{}, ValueError("restore failed")]), \
                mock.patch.object(self.engines["A2"], "vram", side_effect=ValueError("below floor")):
            with self.assertRaisesRegex(ValueError, "below floor"):
                self.router.vram(1024)
        self.assertIn("restore failed", self.out.getvalue())

    def test_replica_refusal_restores_previous_pending_request(self):
        self.chat("A")
        self.wait_for_idle()
        primary = self.svcs["A"]
        with primary.fifo:
            self.router.vram(512)
            with mock.patch.object(self.engines["A2"], "vram", side_effect=ValueError("below floor")):
                with self.assertRaisesRegex(ValueError, "below floor"):
                    self.router.vram(1024)
            pending = primary.vram_state()["pending"]
        self.wait_until(lambda: primary.vram_state()["pending"] is None)
        self.assertEqual(pending, {"reserve_mib": 512})
        self.assertEqual(primary.vram_reserve, 512)

    def test_refusing_replica_keeps_its_displaced_job(self):
        self.chat("A")
        self.wait_for_idle()
        self.router.vram(256)
        replica = self.router.pools[self.svcs["A"]][1]
        worker, resume = replica._vram_worker, threading.Event()

        def delayed():
            resume.wait(5)
            worker()

        with mock.patch.object(replica, "_vram_worker", delayed), replica.fifo:
            self.router.vram(512)
            thread = replica.vram_worker
        try:
            with mock.patch.object(replica.engine, "vram", side_effect=[ValueError("refused"), {}]):
                with self.assertRaisesRegex(ValueError, "refused"):
                    self.router.vram(1024)
        finally:
            resume.set()
            thread.join(5)
        self.assertEqual(replica.vram_reserve, 512)

    def test_refusal_cancels_unstarted_resize_without_queuing_a_reset(self):
        self.chat("A")
        self.wait_for_idle()
        primary = self.svcs["A"]
        with primary.fifo, mock.patch.object(self.engines["A2"], "vram", side_effect=ValueError("refused")):
            with self.assertRaisesRegex(ValueError, "refused"):
                self.router.vram(1024)
            pending = primary.vram_state()["pending"]
        self.wait_until(lambda: primary.vram_worker is None)
        self.assertIsNone(pending)
        self.assertNotIn(("vram", "A", None), self.events)

    def test_rollback_does_not_retry_failed_inflight_reserve(self):
        self.chat("A")
        self.wait_for_idle()
        self.router.vram(256)
        primary = self.svcs["A"]
        entered, resume = threading.Event(), threading.Event()
        resize = primary.engine.vram

        def fail_old(reserve):
            if reserve == 512:
                entered.set()
                resume.wait(5)
                raise ValueError("old request failed")
            return resize(reserve)

        def refuse_new(reserve):
            resume.set()
            self.wait_until(lambda: primary.vram_reserve == 1024)
            raise ValueError("refused")

        with mock.patch.object(primary.engine, "vram", side_effect=fail_old) as calls:
            with primary.fifo:
                self.router.vram(512)
            try:
                self.assertTrue(entered.wait(5))
                with mock.patch.object(self.engines["A2"], "vram", refuse_new):
                    with self.assertRaisesRegex(ValueError, "refused"):
                        self.router.vram(1024)
            finally:
                resume.set()
            self.wait_until(lambda: primary.vram_worker is None)
            self.assertEqual(calls.call_args_list, [mock.call(512), mock.call(1024), mock.call(256)])
        self.assertEqual(primary.vram_reserve, 256)

    def test_rollback_on_sleeping_replica_preserves_deferred_reserve(self):
        self.chat("A")
        self.wait_for_idle()
        primary = self.svcs["A"]
        for reserve in (None, 3000):
            with self.subTest(reserve=reserve):
                primary.engine.asleep, primary.engine.restore_s = True, 0.0
                primary.vram(reserve)
                with mock.patch.object(primary.engine, "vram") as resize:
                    with mock.patch.object(self.engines["A2"], "vram", side_effect=ValueError("refused")):
                        with self.assertRaisesRegex(ValueError, "refused"):
                            self.router.vram(1024)
                    self.assertEqual(primary.vram_reserve, reserve)
                    resize.assert_not_called()
                    with primary.fifo:
                        self.assertTrue(primary._wake())
                    self.assertEqual(resize.call_args_list, [] if reserve is None else [mock.call(reserve)])

    def test_a_pool_sleeps_and_wakes_every_replica(self):
        self.chat("A")
        self.chat("B")
        self.wait_for_idle()
        self.assertEqual(self.control("/sleep", {"model": "A"}), (200, {"status": "asleep"}))
        self.assertEqual([self.engines[n].asleep for n in ("A", "A2", "B")], [True, True, False])
        self.assertEqual(self.control("/wake", {"model": "A"}), (200, {"status": "awake"}))
        self.assertEqual([self.engines[n].asleep for n in ("A", "A2")], [False, False])


class SleepOneAtATime(CoResident):
    """max-loaded-models 1, the console's rows name their model too: the same per-model sleep, and the rows as before."""
    MAX = 1
    control = SleepOne.control

    def test_the_loaded_model_sleeps_and_wakes_by_name(self):
        self.chat("A")
        self.wait_for_idle()
        self.assertEqual(self.control("/sleep", {"model": "A"}), (200, {"status": "asleep"}))
        self.assertEqual(self.control("/sleep", {"model": "B"}), (503, {"status": "not loaded"}))
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.order(("start", "end", "sleep", "wake")), [("start", "A"), ("sleep", "A"), ("wake", "A")])
        for row in self.get("/v1/models")[1]["data"]:
            self.assertNotIn("running", row)
            self.assertNotIn("queued", row)


class SleepTheOnlyModel(SleepOneAtATime):
    NAMES = ("A",)
    CARDS = {"A": [0]}

    def test_the_loaded_model_sleeps_and_wakes_by_name(self):
        self.assertEqual(self.control("/wake", {"model": "A"}), (503, {"status": "not loaded"}))   # it does not load
        self.chat("A")
        self.wait_for_idle()
        self.assertEqual(self.control("/sleep", {"model": "A"}), (200, {"status": "asleep"}))
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.order(("start", "end", "sleep", "wake")), [("start", "A"), ("sleep", "A"), ("wake", "A")])


class Combined(CoResident):
    """With several models loaded, the console's and /metrics' generation rate is all of theirs; ?model= is one's."""

    def test_the_rate_sums_the_loaded_models(self):
        self.chat("A")
        self.chat("B")
        shown = self.router.shown().model
        other = "A" if shown == "B" else "B"
        extra = {"tok_s": 40.0, "prefill_tok_s_mean": 0.0, "slot_tok_s": []}
        with mock.patch.object(self.svcs[other], "telemetry_extra", return_value=extra):
            live = self.get("/metrics")[1]["live"]
            self.assertEqual((live["state"], live["tok_s"]), ("generating", 40.0))
            self.assertEqual(self.get(f"/metrics?model={shown}")[1]["live"]["tok_s"], None)
            self.assertEqual(self.router.metrics(self.router.shown(), combined=True)["live"]["tok_s"], 40.0)
            with mock.patch.object(self.svcs[shown], "_tok_s", return_value=25.0):
                self.svcs[shown].status.update(busy=True, first_token=time.time())
                try:
                    live = self.get("/metrics")[1]["live"]
                finally:
                    self.svcs[shown].status.update(busy=False, first_token=None)
            self.assertEqual((live["state"], live["tok_s"]), ("generating", 65.0))
            c = self.conn()
            c.request("GET", "/metrics?format=prometheus")
            text = c.getresponse().read().decode()
            c.close()
        for name in ("A", "B"):                                   # Prometheus keeps one series per model
            self.assertIn(f'basalt_decode_tokens_per_second{{model_name="{name}"}} 0\n', text)


    def test_each_loaded_model_s_run_and_requests_name_it(self):
        self.chat("A")
        self.chat("B")
        shown = self.router.shown().model
        other = "A" if shown == "B" else "B"
        with mock.patch.object(self.svcs[other], "_tok_s", return_value=40.0):
            self.svcs[other].status.update(busy=True, first_token=time.time(), started=time.time() - 2, generated=80)
            try:
                m = self.get("/metrics")[1]
            finally:
                self.svcs[other].status.update(busy=False, first_token=None)
        runs = {r["model"]: (r["state"], r["tok_s"], r["generated"]) for r in m["live"]["models"]}
        self.assertEqual(runs, {other: ("generating", 40.0, 80), shown: ("idle", None, None)})
        self.assertEqual(m["live"]["tok_s"], 40.0)                     # the top bar keeps the combined rate
        self.assertEqual(sorted(r["model"] for r in m["loaded_requests"]), ["A", "B"])
        self.assertTrue(m["requests"] and all("model" not in r for r in m["requests"]))   # the shown model's own, as before
        one = self.get(f"/metrics?model={shown}")[1]                    # one model's figures carry neither
        self.assertNotIn("models", one["live"])
        self.assertNotIn("loaded_requests", one)


class OneAtATime(Base):
    """The default: one model loaded, whatever cards the models use."""

    def setUp(self):
        super().setUp()
        self.svcs["A"].gpu_indices, self.svcs["B"].gpu_indices = [0], [1]

    def test_the_default_swaps_models_on_separate_cards(self):
        self.assertEqual(self.router.max_loaded, 1)
        for name in ("A", "B", "A"):
            self.assertEqual(self.chat(name)[0], 200)
        self.assertEqual(self.order(), [("start", "A"), ("end", "A"), ("start", "B"), ("end", "B"), ("start", "A")])
        for path in ("/health", "/v1/status", "/metrics"):
            body = self.get(path)[1]
            self.assertNotIn("loaded_models", body)
            self.assertNotIn("queue_limits", body)

    def test_the_defaults_of_the_settings(self):
        a = build_parser().parse_args([])
        self.assertEqual((a.max_loaded_models, a.max_queue, a.queue_timeout), (1, 0, 0))


class QueueLimits(Base):
    MAX_QUEUE, TIMEOUT = 0, 0

    def make_router(self):
        return Router(list(self.svcs.values()), max_queue=self.MAX_QUEUE, queue_timeout=self.TIMEOUT)

    def setUp(self):
        self.out = io.StringIO()
        self.printing = mock.patch("builtins.print", lambda *a, **k: self.out.write(" ".join(map(str, a)) + "\n"))
        self.printing.start()
        super().setUp()

    def tearDown(self):
        super().tearDown()
        self.printing.stop()

    def hold_a(self):
        """A is loaded and busy, so a request for B waits."""
        self.chat("A")
        self.engines["A"].release.clear()
        replies = {}
        thread = self.chat_later("A", replies)
        self.wait_until(lambda: self.engines["A"].generating == 1)
        return thread, replies

    def raw(self, path, body):
        c = self.conn()
        try:
            c.request("POST", path, body=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
            r = c.getresponse()
            return r.status, r.read().decode(), dict(r.getheaders())
        finally:
            c.close()


class QueueFullTests(QueueLimits):
    MAX_QUEUE = 1

    def test_a_full_queue_answers_429_with_retry_after_in_each_api_s_shape(self):
        running, replies = self.hold_a()
        waiting = self.chat_later("B", replies)
        self.wait_until(lambda: self.queued() == ["B"])
        status, text, headers = self.raw("/v1/chat/completions", {**ROUTES["/v1/chat/completions"], "model": "B"})
        self.assertEqual((status, headers.get("Retry-After")), (429, "5"))
        self.assertEqual(json.loads(text)["error"]["code"], "rate_limit_exceeded")
        status, text, headers = self.raw("/v1/messages", {**ROUTES["/v1/messages"], "model": "B"})
        body = json.loads(text)
        self.assertEqual((status, body["type"], body["error"]["type"]), (429, "error", "rate_limit_error"))
        self.assertEqual(self.chat("A")[0], 429)              # A waits too: B's request is ahead
        self.assertEqual(self.router.refused, {"full": 3, "timeout": 0})
        self.assertIn("[server] queue    full: B refused, 1 waiting (max-queue)", self.out.getvalue())
        self.engines["A"].release.set()
        for t in (running, waiting):
            t.join(10)
        self.assertEqual((replies["A"][0], replies["B"][0]), (200, 200))
        self.assertEqual(self.get("/v1/status")[1]["queue_limits"],
                         {"max": 1, "timeout_s": None, "waiting": 0, "refused": {"full": 3, "timeout": 0}})
        c = self.conn()
        c.request("GET", "/metrics?format=prometheus")
        text = c.getresponse().read().decode()
        c.close()
        self.assertIn('basalt_queue_refused_total{reason="full"} 3', text)


class QueueTimeoutTests(QueueLimits):
    TIMEOUT = 0.4

    def test_a_wait_past_the_timeout_answers_503_with_retry_after(self):
        running, _ = self.hold_a()
        status, text, headers = self.raw("/v1/chat/completions", {**ROUTES["/v1/chat/completions"], "model": "B"})
        self.assertEqual((status, headers.get("Retry-After")), (503, "5"))
        self.assertEqual(json.loads(text)["error"]["code"], "queue_timeout")
        status, text, _ = self.raw("/v1/messages", {**ROUTES["/v1/messages"], "model": "B"})
        self.assertEqual((status, json.loads(text)["error"]["type"]), (503, "overloaded_error"))
        self.assertEqual(self.queued(), [])                   # the timed-out requests left the queue
        self.assertEqual(self.router.refused["timeout"], 2)
        self.assertIn("[server] queue    timeout: B waited 0.4 s (queue-timeout), answered 503", self.out.getvalue())
        self.engines["A"].release.set()
        running.join(10)
        self.assertEqual(self.order(), [("start", "A")])       # no swap for requests that left

    def test_a_stream_that_sent_keep_alives_ends_with_an_error_event(self):
        running, _ = self.hold_a()
        with mock.patch.object(handler, "QUEUE_BEAT_S", 0.05), mock.patch.object(handler, "TURN_POLL_S", 0.05):
            for path, marker in (("/v1/chat/completions", 'data: {"error"'), ("/v1/messages", "event: error")):
                status, text, _ = self.raw(path, {**ROUTES[path], "model": "B", "stream": True})
                self.assertEqual(status, 200)
                self.assertIn(": keep-alive", text)
                self.assertIn(marker, text)
                self.assertIn("queue-timeout", text)
        self.assertIn('"overloaded_error"', text)
        self.engines["A"].release.set()
        running.join(10)


class StartChecks(unittest.TestCase):
    def test_two_models_on_one_card_are_refused_and_separate_cards_pass(self):
        self.assertIsNone(server.co_resident_refusal(1, {"A": frozenset({0}), "B": frozenset({0})}))
        self.assertIsNone(server.co_resident_refusal(2, {"A": frozenset({0}), "B": frozenset({1}), "C": frozenset({0})}))
        why = server.co_resident_refusal(2, {"A": frozenset({0, 1}), "B": frozenset({0})})
        self.assertIn("no two models run on separate cards (GPU 0,1)", why)
        self.assertIsNotNone(server.co_resident_refusal(2, {"A": frozenset({0})}))

    def test_co_resident_conflicts_names_shared_gpu_pairs(self):
        self.assertIsNone(server.co_resident_conflicts(1, {"A": frozenset({0}), "B": frozenset({0})}))
        self.assertIsNone(server.co_resident_conflicts(2, {"A": frozenset({0}), "B": frozenset({1})}))
        note = server.co_resident_conflicts(2, {"A": frozenset({0}), "B": frozenset({1}), "C": frozenset({0})})
        self.assertEqual(note, "cannot load together (shared GPU): A / C (GPU 0)")
        mixed = {"A": frozenset({0, 1}), "B": frozenset({0, 1}), "C": frozenset({0}), "D": frozenset({1})}
        self.assertIsNone(server.co_resident_refusal(2, mixed))
        self.assertEqual(
            server.co_resident_conflicts(2, mixed),
            "cannot load together (shared GPU): A / B (GPU 0,1), A / C (GPU 0), A / D (GPU 1), "
            "B / C (GPU 0), B / D (GPU 1)",
        )
        many = {f"M{i}": frozenset({0}) for i in range(5)}
        many["Z"] = frozenset({1})
        clipped = server.co_resident_conflicts(2, many)
        self.assertIn("M0 / M1 (GPU 0)", clipped)
        self.assertTrue(clipped.endswith(", and 2 more"), clipped)

    def test_out_of_range_values_stop_the_start(self):
        for argv in (["--max-loaded-models", "0"], ["--max-queue", "-1"], ["--queue-timeout", "-2"],
                     ["--queue-timeout", "nan"]):
            a = build_parser().parse_args(argv)
            with self.assertRaises(ValueError):
                start_checks.check_router_limits(a)


if __name__ == "__main__":
    unittest.main()
