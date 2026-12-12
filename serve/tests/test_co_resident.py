"""Several models loaded at once (max-loaded-models)."""
from __future__ import annotations

import io
import json
import time
import unittest
from unittest import mock

from serve import handler, server
from serve.config import build_parser
from serve.frontend import ChatTemplate
from serve.router import Router
from serve.service import Service
from serve.tests.test_parking import ParkEngine
from serve.tests.test_router import TEMPLATE, Base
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
        self.router = Router(list(self.svcs.values()), self.CACHE, 1024 if self.CACHE else 0, max_loaded=self.MAX)
        self.httpd = handler.serve(self.router, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.printing.stop()
        super().tearDown()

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

    def test_vram_applies_to_every_loaded_model(self):
        self.chat("A")
        self.chat("B")
        status, out = self.control_vram(512)
        self.assertEqual(status, 200)
        self.assertEqual([m["model"] for m in out["models"]], ["B", "A"])
        self.assertEqual(sorted(e for e in self.events if e[0] == "vram"), [("vram", "A", 512), ("vram", "B", 512)])
        self.assertEqual(self.svcs["C"].vram_reserve, 512)    # a model loaded later applies it

    def control_vram(self, reserve):
        c = self.conn()
        try:
            c.request("POST", "/v1/vram", body=json.dumps({"reserve_mib": reserve}).encode(),
                      headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()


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

    def test_the_defaults_of_the_settings(self):
        a = build_parser().parse_args([])
        self.assertEqual(a.max_loaded_models, 1)


class StartChecks(unittest.TestCase):
    def test_two_models_on_one_card_are_refused_and_separate_cards_pass(self):
        self.assertIsNone(server.co_resident_refusal(1, {"A": frozenset({0}), "B": frozenset({0})}))
        self.assertIsNone(server.co_resident_refusal(2, {"A": frozenset({0}), "B": frozenset({1}), "C": frozenset({0})}))
        why = server.co_resident_refusal(2, {"A": frozenset({0, 1}), "B": frozenset({0})})
        self.assertIn("no two models run on separate cards (GPU 0,1)", why)
        self.assertIsNotNone(server.co_resident_refusal(2, {"A": frozenset({0})}))

    def test_out_of_range_values_stop_the_start(self):
        for argv in (["--max-loaded-models", "0"],):
            a = build_parser().parse_args(argv)
            with self.assertRaises(SystemExit), mock.patch("sys.stderr", io.StringIO()), \
                    mock.patch("builtins.print"):
                server.check_router_limits(a)


if __name__ == "__main__":
    unittest.main()
