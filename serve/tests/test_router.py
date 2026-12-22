"""Several models behind one server: routing by name, swaps by process, turns under mixed traffic, failed loads."""
from __future__ import annotations

import http.client
import io
import json
import re
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.errors import EngineDied, EngineStartError
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve import handler
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"
TOPBAR_JS = (TEMPLATE.parent / "web" / "topbar.js").read_text(encoding="utf-8")
MSGS = [{"role": "user", "content": "hi"}]
ROUTES = {"/v1/chat/completions": {"messages": MSGS, "max_tokens": 64},
          "/v1/messages": {"messages": MSGS, "max_tokens": 64},
          "/v1/responses": {"input": "hi", "max_output_tokens": 64}}


class SwapEngine(ProcessEngine):
    """A process engine without the process: starts and ends are recorded in `log`; replies come from the mock engine,
    holding each one back until `release` is set."""
    takes_text = False

    def __init__(self, tok, name, log, reply=None):
        self.name, self.events = name, log
        self.reply = MockEngine(tok, reply or f"Thinking.</think>answer of {name}", max_context=4096)
        self.max_context, self.info, self.last = 4096, {}, {}
        self.asleep, self.unloaded, self.progress, self.restore_s = False, True, None, 0.0
        self.up, self.fail, self.batch = False, None, 0
        self.load_status = {}
        self.gate = threading.Event()                   # a start waits for it when `hold_start`
        self.hold_start = False
        self.release = threading.Event()
        self.release.set()
        self.quit = threading.Event()                   # QUIT at a stop: a held reply ends before its first token
        self.generating = 0

    def alive(self):
        return self.up

    def restart(self, tries=3):
        self.tries = tries
        self.events.append(("start", self.name))
        self.load_status = {"percent": 42}
        if self.hold_start:
            self.gate.wait(10)
        if self.fail:
            raise EngineStartError(self.fail, None)
        self.up, self.unloaded = True, False

    def unload(self):
        self.events.append(("end", self.name))
        self.up, self.unloaded, self.asleep = False, True, False

    def generate(self, *args, **kwargs):
        if not self.up:
            raise EngineDied("the wrong engine was used")
        self.events.append(("gen", self.name))
        self.generating += 1
        try:
            while not self.release.wait(0.02):
                if self.quit.is_set():
                    return
                yield None
            yield from self.reply.generate(*args, **kwargs)
        finally:
            self.generating -= 1
            self.events.append(("done", self.name))


class Base(unittest.TestCase):
    NAMES = ("A", "B")

    def setUp(self):
        tok = ByteTokenizer()
        self.events = []
        self.engines = {n: SwapEngine(tok, n, self.events) for n in self.NAMES}
        self.svcs = {n: Service(e, tok, ChatTemplate.from_file(TEMPLATE), model_name=n) for n, e in self.engines.items()}
        for e in self.engines.values():
            e.model_path = f"/packs/{e.name}.basalt"
        self.router = self.make_router()
        self.httpd = serve(self.router, port=0)
        self.port = self.httpd.server_address[1]

    def make_router(self):
        return Router(list(self.svcs.values()))

    def tearDown(self):
        for e in self.engines.values():
            e.release.set()
            e.gate.set()
        self.router.stop()
        self.httpd.shutdown()
        self.httpd.server_close()

    def conn(self, timeout=30):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)

    def post(self, path, body):
        c = self.conn()
        try:
            c.request("POST", path, body=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
            r = c.getresponse()
            return r.status, r.read().decode()
        finally:
            c.close()

    def get(self, path):
        c = self.conn()
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, json.loads(r.read().decode()), dict(r.getheaders())
        finally:
            c.close()

    def chat(self, name, path="/v1/chat/completions"):
        return self.post(path, {**ROUTES[path], "model": name})

    def chat_later(self, name, out=None, key=None, **fields):
        def run():
            result = self.post("/v1/chat/completions", {**ROUTES["/v1/chat/completions"], "model": name, **fields})
            if out is not None:
                out[key if key is not None else name] = result
        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t

    def wait_until(self, what, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end:
            if what():
                return
            time.sleep(0.01)
        self.fail(f"not reached; events {self.events}")

    def queued(self):
        with self.router.cv:
            return [t.svc.model for t in self.router.queue]

    def order(self, kinds=("start", "end")):
        return [e for e in self.events if e[0] in kinds]


class PoolRouting(Base):
    def make_router(self):
        primary = self.svcs["A"]
        second = SwapEngine(primary.tok, "A replica", self.events, reply="Think.</think>GPU one.")
        self.engines["A replica"] = second
        replica = Service(second, primary.tok, primary.template, model_name="A")
        primary.gpu_index, replica.gpu_index = 0, 1
        primary.gpu_indices, replica.gpu_indices = [0], [1]
        replica.share_model_state(primary)
        return Router(list(self.svcs.values()), pools={primary: [primary, replica]})

    def test_pool_monitor_includes_both_replicas_slots(self):
        primary = self.svcs["A"]
        first, second = self.router.pools[primary]
        for replica in (first, second):
            replica.engine.batch = 2
            replica.engine.up = True
            replica.engine.queue_depth = lambda: 0
            replica.engine.slot_view = lambda: None
        self.router.current = primary
        snap = self.router.metrics(primary, include_slots=True)
        self.assertEqual(snap["live"]["slots"], {"total": 4, "active": 0, "queue_depth": 0})
        self.assertEqual([r["slots"] for r in snap["replicas"]], [{"total": 2, "active": 0, "queue_depth": 0}] * 2)
        self.assertEqual([r["id"] for r in snap["slots"]], [0, 1, 2, 3])
        self.assertEqual(self.get("/slots")[1], snap["slots"])
        self.assertEqual(self.get("/props?model=A")[1]["total_slots"], 4)
        self.assertEqual(len(self.router.telemetry_extra()["slot_tok_s"]), 4)
        self.assertNotIn("slots", self.router.metrics(primary))

        # A stopped primary has no rows. The live replica keeps its own pair of display numbers.
        first.engine.up = False
        snap = self.router.metrics(primary, include_slots=True)
        self.assertEqual([r["id"] for r in snap["slots"]], [2, 3])
        self.assertEqual(self.get("/slots")[1], snap["slots"])

    def test_pool_concurrency_and_swap(self):
        replies = {}
        self.engines["A"].release.clear()
        self.engines["A replica"].release.clear()
        first = self.chat_later("A", replies, "first")
        self.wait_until(lambda: self.engines["A"].generating == 1)
        second = self.chat_later("A", replies, "second", session_id="independent-chat")
        self.wait_until(lambda: self.engines["A replica"].generating == 1)
        status, models, _ = self.get("/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual([row["id"] for row in models["data"]], ["A", "B"])
        status, metrics, _ = self.get("/metrics?model=A")
        self.assertEqual(status, 200)
        self.assertEqual([r["gpu"] for r in metrics["replicas"]], [0, 1])
        self.assertEqual(metrics["live"]["slots"], {"total": 2, "active": 2, "queue_depth": 0})
        self.assertEqual([r["slots"]["active"] for r in metrics["replicas"]], [1, 1])
        other = self.chat_later("B", replies, "other")
        self.wait_until(lambda: self.queued() == ["B"])
        self.assertEqual(self.post("/v1/unload", {"model": "A"})[0], 409)
        self.engines["A"].release.set()
        first.join(10)
        self.assertEqual(self.queued(), ["B"])
        self.engines["A replica"].release.set()
        second.join(10)
        other.join(10)
        self.assertEqual([replies[k][0] for k in ("first", "second", "other")], [200, 200, 200])
        self.assertEqual(json.loads(replies["second"][1])["model"], "A")
        self.assertIn("GPU one.", replies["second"][1])
        self.assertEqual(self.order(), [("start", "A"), ("start", "A replica"),
                                        ("end", "A"), ("end", "A replica"), ("start", "B")])
        metrics = self.get("/metrics?model=A")[1]
        self.assertEqual(metrics["totals"]["requests"], 2)
        self.assertEqual({(r["gpu"], r["slot"]) for r in metrics["requests"]}, {(0, 0), (1, 1)})

    def test_full_pool_allows_non_generation_while_generations_wait_in_order(self):
        primary = self.svcs["A"]
        self.router.max_queue = 2
        first = self.router.join(primary, generation=True)
        self.assertTrue(self.router.wait(first, 5))
        second = self.router.join(primary, generation=True)
        self.assertTrue(self.router.wait(second, 5))
        queued = self.router.join(primary, generation=True)
        other = self.router.join(primary)
        self.assertTrue(self.router.wait(other, 5))
        self.router.leave(other)
        later = self.router.join(primary, generation=True)
        self.assertEqual(self.queued(), ["A", "A"])
        self.router.leave(second)
        self.assertTrue(self.router.wait(queued, 5))
        self.assertIs(queued.replica, second.replica)
        self.assertEqual(self.queued(), ["A"])
        self.router.leave(first)
        self.assertTrue(self.router.wait(later, 5))
        for turn in (queued, later):
            self.router.leave(turn)

    def test_session_follows_its_replica_and_spreads_when_full(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]

        def join(session=None):
            turn = self.router.join(primary, generation=True, session=session)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        busy = join()
        first = join("conversation")
        self.assertIs(first.replica, replica)   # the primary is busy, the replica idle: the session starts there
        self.router.leave(busy)
        spread = join("conversation")
        self.assertIs(spread.replica, primary)  # the replica is full and the primary idle: the turn spreads
        queued = self.router.join(primary, generation=True, session="conversation")
        self.assertFalse(self.router.wait(queued, 0.2))  # both full: the turn waits unbound, on neither card
        self.router.leave(spread)
        self.assertTrue(self.router.wait(queued, 5))
        self.assertIs(queued.replica, primary)  # the warm card frees first: the session goes back to its cache
        later = self.router.join(primary, generation=True, session="conversation")
        self.assertFalse(self.router.wait(later, 0.2))
        self.router.leave(first)
        self.assertTrue(self.router.wait(later, 5))
        self.assertIs(later.replica, replica)   # the other card frees first: the turn takes it, not the warm queue
        for turn in (queued, later):
            self.router.leave(turn)
        followup = join("conversation")
        self.assertIs(followup.replica, replica)  # idle again: the session stays where it last ran
        self.router.leave(followup)

    def test_serial_new_sessions_alternate_idle_replicas(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]

        def visit(session, expected):
            turn = self.router.join(primary, generation=True, session=session)
            self.assertTrue(self.router.wait(turn, 5))
            self.assertIs(turn.replica, expected)
            self.router.leave(turn)

        for session, expected in (
            ("s1", primary),
            ("s2", replica),
            ("s1", primary),   # sticky follow-up must not advance the cursor
            ("s3", primary),
            ("s2", replica),   # sticky follow-up must not advance the cursor
            ("s4", replica),
        ):
            visit(session, expected)

    def test_anonymous_followup_uses_longest_prompt_prefix(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]

        def join(prefix):
            turn = self.router.join(primary, generation=True, prefix=prefix)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        shared = "System prompt shared by multiple conversations. "
        primary.engine.batch = replica.engine.batch = 3    # room for all four turns below
        other = join(shared + "Explain the surface of Venus.")
        busy = join("Unrelated question about an operating system.")
        self.assertIs(busy.replica, replica)
        more = join("What is the average depth of the Pacific?")
        self.assertIs(more.replica, primary)
        first = join(shared + "Explain the rings of Saturn.")
        # A replica with room keeps the shared prefix's turn though its sibling is less busy.
        self.assertIs(first.replica, primary)
        for turn in (other, busy, more, first):
            self.router.leave(turn)
        primary.engine.batch = replica.engine.batch = 0    # one slot each again
        # A full primary with an idle sibling spreads the turn instead of stacking the queue.
        other = join("Independent question about coral reefs.")
        first = join(shared + "Explain the rings of Saturn.")
        self.assertIs(first.replica, replica)  # the primary is full and the replica idle: the turn spreads
        seed = self.router.join(primary, generation=True, prefix=shared + "Explain the rings of Saturn. How old are they?")
        self.assertFalse(self.router.wait(seed, 0.2))  # both full: the turn waits unbound, on neither card
        self.router.leave(other)
        self.assertTrue(self.router.wait(seed, 5))
        self.assertIs(seed.replica, primary)  # the primary frees: the turn takes it
        for turn in (first, seed):
            self.router.leave(turn)
        followup = join(shared + "Explain the rings of Saturn. How old are they? How do we know?")
        self.assertIs(followup.replica, primary)  # idle again: the prefix stays with the replica that grew it
        self.router.leave(followup)

    def test_pool_spread_balances_prefix_matches_and_keeps_session_routing(self):
        self.router.pool_spread = True
        primary, replica = self.router.pools[self.svcs["A"]]
        primary.engine.batch = replica.engine.batch = 2

        def join(prefix="", session=None):
            turn = self.router.join(primary, generation=True, prefix=prefix, session=session)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        shared = "A long shared system prompt for several independent conversations. "
        independent = "A different conversation with its own long prefix."
        warm = join(shared + "original")
        self.router.leave(warm)
        turns = [join(shared + "followup") for _ in range(4)]
        self.assertEqual([turn.replica for turn in turns], [primary, replica, primary, replica])
        for turn in turns:
            self.router.leave(turn)

        busy = join(shared + "original, continued")
        seed = join(independent)
        self.assertIs(seed.replica, replica)
        self.router.leave(busy)
        self.router.leave(seed)

        # Both replicas are idle; the longer prefix on the second card wins.
        warm = join(independent + " Continued.")
        self.assertIs(warm.replica, replica)
        named = join(session="existing-session")
        self.assertIs(named.replica, primary)
        self.router.leave(warm)
        followup = join(session="existing-session")
        self.assertIs(followup.replica, primary)
        self.router.leave(named)
        self.router.leave(followup)

    def test_turn_avoids_a_replica_reading_a_prompt(self):
        primary, replica = self.router.pools[self.svcs["A"]]
        primary.engine.batch = replica.engine.batch = 2

        def join(session=None, prefix=""):
            turn = self.router.join(primary, generation=True, session=session, prefix=prefix)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        def reading(service, on):
            with service.status_lock:
                if on:
                    service.live_reqs[0] = ({"busy": True, "first_token": None}, None)
                else:
                    service.live_reqs.pop(0, None)

        named = join(session="conversation")
        self.assertIs(named.replica, primary)
        seed = join(prefix="A long system prompt. First question.")
        self.assertIs(seed.replica, replica)
        reading(primary, True)
        fresh = join()
        self.assertIs(fresh.replica, replica)  # equal load, the primary reads a prompt: the other card takes it
        self.router.leave(fresh)
        followup = join(session="conversation")
        self.assertIs(followup.replica, primary)  # a session keeps its card while that card reads
        self.router.leave(followup)
        reading(primary, False)
        reading(replica, True)
        hinted = join(prefix="A long system prompt. First question. Second question.")
        self.assertIs(hinted.replica, primary)  # a prompt head does not hold a turn behind a read
        self.router.leave(hinted)
        reading(replica, False)
        self.router.leave(seed)
        self.router.leave(named)

    def test_replica_with_room_keeps_its_requests(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        primary.engine.batch, replica.engine.batch = 3, 3   # replicas that serve three requests at once

        def join(session):
            turn = self.router.join(primary, generation=True, session=session)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        first = join("conversation")
        self.assertIs(first.replica, primary)
        second = join("conversation")
        self.assertIs(second.replica, primary)   # one slot taken, two free: the warm replica keeps the session
        third = join("conversation")
        self.assertIs(third.replica, primary)    # two taken, one free: still the warm replica
        fourth = join("conversation")
        self.assertIs(fourth.replica, replica)   # full now and the sibling idle: the turn spreads
        for turn in (first, second, third, fourth):
            self.router.leave(turn)

    def test_uneven_replicas_fill_by_share(self):
        # "max-running": "4,2": the replicas fill by how full they are, not by request count, so the smaller one
        # takes a third of the work and not half
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        primary.engine.batch, replica.engine.batch = 4, 2
        turns = []
        for _ in range(6):
            turn = self.router.join(primary, generation=True)
            self.assertTrue(self.router.wait(turn, 5))
            turns.append(turn)
        landed = [t.replica for t in turns]
        self.assertEqual(landed.count(primary), 4)
        self.assertEqual(landed.count(replica), 2)
        self.assertIs(landed[0], primary)        # both idle: the tie goes to the one with more slots
        for turn in turns:
            self.router.leave(turn)

    def test_pool_weights_steer_the_share(self):
        # pool weights steer routing without changing slots: equal slots, weights 4:2, six requests split 4/2
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        primary.engine.batch, replica.engine.batch = 4, 4
        primary.pool_weight, replica.pool_weight = 4, 2
        turns = []
        for _ in range(6):
            turn = self.router.join(primary, generation=True)
            self.assertTrue(self.router.wait(turn, 5))
            turns.append(turn)
        landed = [t.replica for t in turns]
        self.assertEqual((landed.count(primary), landed.count(replica)), (4, 2))
        for turn in turns:
            self.router.leave(turn)

    def test_pool_weights_round_an_unsaturated_split(self):
        # weights 3:2 with three grants: ideal 1.8/1.2 lands 2/1, not an exact-ratio split
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        primary.engine.batch, replica.engine.batch = 4, 4
        primary.pool_weight, replica.pool_weight = 3, 2
        turns = []
        for _ in range(3):
            turn = self.router.join(primary, generation=True)
            self.assertTrue(self.router.wait(turn, 5))
            turns.append(turn)
        landed = [t.replica for t in turns]
        self.assertEqual((landed.count(primary), landed.count(replica)), (2, 1))
        for turn in turns:
            self.router.leave(turn)

    def test_full_replica_never_wins_over_a_free_one(self):
        # weights alone would pick the full replica (2/6 < 1/1); the free-slot tier must win first
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        primary.engine.batch, replica.engine.batch = 2, 2
        primary.pool_weight, replica.pool_weight = 6, 1
        self.router.in_flight[primary] = 2   # full: 2 of 2 slots
        self.router.in_flight[replica] = 1   # free: 1 of 2 slots, ratio 1/1 by weight
        turn = self.router.join(primary, generation=True)
        self.assertTrue(self.router.wait(turn, 5))
        self.assertIs(turn.replica, replica)
        self.router.leave(turn)

    def test_weight_tie_goes_to_the_heavier_replica(self):
        # both idle: the first grant takes the larger weight, whichever replica in the pool carries it
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        primary.engine.batch, replica.engine.batch = 4, 4
        primary.pool_weight, replica.pool_weight = 1, 4
        turn = self.router.join(primary, generation=True)
        self.assertTrue(self.router.wait(turn, 5))
        self.assertIs(turn.replica, replica)
        self.router.leave(turn)

    def test_overflow_queue_follows_slots_not_weights(self):
        # every replica full: queued requests wait unbound and take the slot that frees, by slot rather than by
        # weight, so a 64:1 weight cannot strand the queue on one card while the other's slot sits idle
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        primary.engine.batch, replica.engine.batch = 1, 1
        primary.pool_weight, replica.pool_weight = 64, 1
        held = []
        for _ in range(2):
            turn = self.router.join(primary, generation=True)
            self.assertTrue(self.router.wait(turn, 5))
            held.append(turn)
        self.assertEqual({t.replica for t in held}, {primary, replica})   # one slot each: both full
        queued = []
        for _ in range(2):
            turn = self.router.join(primary, generation=True)
            self.assertFalse(self.router.wait(turn, 0.2))   # both full: the turn waits unbound, on neither card
            queued.append(turn)
        self.router.leave(next(t for t in held if t.replica is replica))
        self.assertTrue(self.router.wait(queued[0], 5))
        self.assertIs(queued[0].replica, replica)   # the freed slot takes it, though its weight is 1 against 64
        self.router.leave(next(t for t in held if t.replica is primary))
        self.assertTrue(self.router.wait(queued[1], 5))
        self.assertIs(queued[1].replica, primary)
        for turn in queued:
            self.router.leave(turn)

    def test_partial_load_is_released_and_retried(self):
        self.engines["A replica"].fail = "replica failed"
        status, body = self.chat("A")
        self.assertEqual(status, 503)
        self.assertIn("replica failed", body)
        self.assertFalse(self.engines["A"].alive())
        self.engines["A replica"].fail = None
        self.assertEqual(self.chat("A")[0], 200)
        self.wait_until(lambda: not self.router.busy[self.svcs["A"]])    # the reply is out before the request leaves
        self.assertEqual(self.post("/v1/unload", {"model": "A"})[0], 200)
        self.assertFalse(any(self.engines[name].alive() for name in ("A", "A replica")))


class Routing(Base):
    def test_every_api_routes_by_name(self):
        for path in ROUTES:
            for name in ("A", "B", "A"):
                status, body = self.chat(name, path)
                self.assertEqual(status, 200, body)
                self.assertIn(f"answer of {name}", body)
                self.assertIn(f'"{name}"', body)              # the served name

    def test_the_file_name_picks_too(self):
        status, body = self.post("/v1/chat/completions", {**ROUTES["/v1/chat/completions"], "model": "B.basalt"})
        self.assertEqual(status, 200, body)
        self.assertIn("answer of B", body)

    def test_a_listed_name_wins_over_another_models_file(self):
        self.engines["A"].model_path = "/packs/B"
        status, reply = self.chat("B")
        self.assertEqual(status, 200, reply)
        self.assertIn("answer of B", reply)

    def test_a_shared_file_still_routes_to_the_first_profile(self):
        self.engines["B"].model_path = self.engines["A"].model_path
        self.assertIn("answer of A", self.chat("A.basalt")[1])
        self.assertIn("answer of B", self.chat("B")[1])

    def test_a_wrong_name_is_the_normal_error_with_no_swap(self):
        for path in ROUTES:
            for name in ("C", None, 3):
                status, _ = self.post(path, {**ROUTES[path], "model": name})
                self.assertEqual(status, 404, (path, name))
        self.assertEqual(self.events, [])

    def test_count_tokens_needs_no_load(self):
        status, body = self.post("/v1/messages/count_tokens", {"model": "B", "messages": MSGS})
        self.assertEqual(status, 200, body)
        self.assertEqual(self.events, [])

    def test_a_refused_request_causes_no_swap(self):
        swapped = []                                     # (path, field) of each refusal that started the model first
        for field in ({"temperature": -1}, {"stop": ["a", "b", "c", "d", "e"]}, {"reasoning_budget_tokens": "x"},
                      {"grammar": 'root ::= "x"'}):      # grammar: this server runs without --gbnf-grammar
            for path in ROUTES:
                status, _ = self.post(path, {**ROUTES[path], **field, "model": "B"})
                self.assertEqual(status, 400, (path, field))
                if self.events:
                    swapped.append((path, *field))
                    self.router.unload(self.svcs["B"])
                    self.events.clear()
        self.assertEqual(swapped, [])

    def test_models_lists_every_one_loaded_or_not(self):
        self.assertEqual(self.chat("A")[0], 200)
        data = {m["id"]: m for m in self.get("/v1/models")[1]["data"]}
        self.assertEqual(data["A"]["status"]["value"], "loaded")
        self.assertEqual(data["B"]["status"]["value"], "unloaded")
        self.assertEqual(data["B"]["meta"]["n_ctx"], 4096)
        for row in data.values():   # the OpenAI model object's required fields
            self.assertIs(type(row["created"]), int)
            self.assertEqual(row["owned_by"], "basalt")
            self.assertEqual(row["source"], "preset")   # the llama.cpp router name for a configured model

    def test_elastic_ceiling_warns_without_changing_context_or_readiness(self):
        self.assertEqual(self.chat("A")[0], 200)
        a = self.engines["A"]
        a.max_context = 262144
        a.info["elastic_kv_ceiling"] = 4368
        self.engines["B"].info["elastic_kv_ceiling"] = 100
        code, health, _ = self.get("/health")
        self.assertEqual((code, health["status"], health["max_context"]), (200, "ok", 262144))
        self.assertIs(health.get("context_limited"), True)
        self.assertEqual(self.get("/v1/status")[1]["context"]["elastic_kv_ceiling"], 4368)
        models = self.get("/v1/models")[1]
        rows = {r["id"]: r for r in models["data"]}
        self.assertEqual(rows["A"]["context_length"], 262144)
        self.assertEqual(rows["A"]["elastic_kv_ceiling"], 4368)
        self.assertEqual(models["models"], models["data"])
        self.assertNotIn("elastic_kv_ceiling", rows["B"])
        a.asleep = True
        self.assertNotIn("elastic_kv_ceiling", self.get("/v1/models/A")[1])
        self.assertNotIn("context_limited", self.get("/health")[1])
        a.asleep = False
        a.info["elastic_kv_ceiling"] = 0
        self.assertEqual(self.get("/v1/models/A")[1]["elastic_kv_ceiling"], 0)
        for ceiling in (262144, 300000, None, -1, False):
            with self.subTest(ceiling=ceiling):
                a.info["elastic_kv_ceiling"] = ceiling
                self.assertNotIn("elastic_kv_ceiling", self.get("/v1/models/A")[1])
                self.assertNotIn("context_limited", self.get("/health")[1])

    def test_status_routes_answer_for_the_loaded_model(self):
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual(self.get("/health")[1]["model"], "B")
        self.assertEqual(self.get("/v1/status")[1]["model"], "B")
        self.assertEqual(self.get("/metrics")[1]["engine"]["model"], "B")
        self.assertEqual(self.get("/metrics?model=A")[1]["engine"]["model"], "A")
        self.assertEqual(self.get("/metrics?model=C")[0], 404)
        self.assertEqual(self.get("/props?model=A")[1]["model_alias"], "A")
        self.assertEqual(self.get("/props?model=C")[0], 404)

    def test_a_get_on_a_post_only_route_names_the_method(self):
        """A connectivity check probes the endpoint with GET: that is a method mistake, not a missing path (#1220)."""
        status, body, headers = self.get("/v1/chat/completions")
        self.assertEqual(status, 405)
        self.assertEqual(headers.get("Allow"), "POST")
        self.assertIn("answers a POST", body["error"]["message"])
        self.assertEqual(self.get("/v1/not-a-route")[0], 404)

    def test_history_stays_with_its_model(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual(len(self.get("/metrics?model=A")[1]["requests"]), 1)
        self.assertEqual(len(self.get("/metrics?model=B")[1]["requests"]), 2)


class Swap(Base):
    def test_a_swap_ends_one_engine_before_it_starts_the_next(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual(self.order(), [("start", "A"), ("end", "A"), ("start", "B")])
        self.assertFalse(self.engines["A"].up)
        self.assertEqual(self.router.swaps, 2)

    def test_the_same_model_does_not_swap(self):
        for _ in range(3):
            self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.order(), [("start", "A")])

    def test_progress_is_visible_during_a_swap(self):
        self.assertEqual(self.chat("A")[0], 200)
        b = self.engines["B"]
        b.hold_start = True
        t = self.chat_later("B")
        self.wait_until(lambda: ("start", "B") in self.events)
        h = self.get("/health")[1]
        self.assertEqual((h["model"], h["loading"], h["percent"]), ("B", True, 42))
        self.assertEqual((h["swap"]["from"], h["swap"]["to"], h["swap"]["phase"]), ("A", "B", "loading"))
        m = self.get("/metrics")[1]
        self.assertEqual((m["live"]["state"], m["live"]["load"]["percent"]), ("loading", 42))
        self.assertEqual({x["id"]: x["status"]["value"] for x in m["models"]}, {"A": "unloaded", "B": "loading"})
        self.assertEqual(self.get("/v1/status")[1]["load"]["percent"], 42)
        b.gate.set()
        t.join(10)
        self.assertIsNone(self.get("/health")[1]["swap"])
        self.assertIsNone(self.get("/health")[1]["percent"])

    def test_a_swap_does_not_show_the_last_load_percent(self):
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual(self.chat("A")[0], 200)
        a, b = self.engines["A"], self.engines["B"]
        self.assertEqual(b.load_status, {"percent": 42})
        started = threading.Event()
        real = a.unload

        def slow_end():
            started.set()
            time.sleep(0.2)
            real()
        a.unload = slow_end
        t = self.chat_later("B")
        started.wait(5)
        self.assertEqual(self.get("/health")[1]["swap"]["phase"], "unloading")
        self.assertIsNone(self.get("/health")[1]["percent"])
        t.join(10)

    def test_a_sidecar_runs_only_with_its_model(self):
        class Sidecar:
            up = False

            def alive(self):
                return self.up

            def unload(self):
                self.up = False

            def restart(self):
                self.up = True
        side = self.svcs["A"].vision = Sidecar()
        self.assertEqual(self.chat("A")[0], 200)
        self.assertTrue(side.up)
        self.assertEqual(self.chat("B")[0], 200)
        self.assertFalse(side.up)

    def test_a_sleeping_engine_is_ended_without_a_wake(self):
        self.assertEqual(self.chat("A")[0], 200)
        a = self.engines["A"]
        a.asleep = True
        a.wake = mock.Mock(side_effect=AssertionError("woken"))
        self.assertEqual(self.chat("B")[0], 200)
        a.wake.assert_not_called()
        self.assertEqual(self.order()[-2:], [("end", "A"), ("start", "B")])

    def test_a_request_for_a_sleeping_engine_wakes_it_with_no_swap(self):
        self.assertEqual(self.chat("A")[0], 200)
        a = self.engines["A"]
        a.asleep = True

        def wake(timeout=120.0, vram_check=None):
            a.asleep = False
            self.events.append(("wake", "A"))
            return {}
        a.wake = wake
        self.assertEqual(self.chat("A")[0], 200)
        self.assertIn(("wake", "A"), self.events)
        self.assertEqual(self.order(), [("start", "A")])

    def test_load_names_the_model_and_takes_its_turn(self):
        self.assertEqual(self.chat("A")[0], 200)
        status, body = self.post("/v1/load", {"model": "B"})
        self.assertEqual(status, 200, body)
        self.assertEqual(self.order(), [("start", "A"), ("end", "A"), ("start", "B")])
        self.assertEqual(self.post("/v1/load", {"model": "C"})[0], 404)
        self.assertEqual(self.post("/v1/unload", {"model": "A"})[1].count('"not loaded"'), 1)
        self.assertEqual(self.post("/v1/unload", {"model": "B"})[0], 200)
        self.assertFalse(self.engines["B"].up)

    def test_a_reserve_applies_to_the_models_loaded_later(self):
        self.assertEqual(self.chat("A")[0], 200)
        for e in self.engines.values():
            e.vram = mock.Mock(return_value={"vram_free_mib": 8000, "expert_slots": 1})
        self.assertEqual(self.post("/v1/vram", {"reserve_mib": 2048})[0], 200)
        self.engines["A"].vram.assert_called_once_with(2048)
        self.assertEqual(self.chat("B")[0], 200)
        self.engines["B"].vram.assert_called_once_with(2048)
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.engines["A"].vram.call_count, 2)


class Turns(Base):
    def run_with_a_running_request(self):
        """A is loaded with one reply held back; returns its results dict and thread."""
        self.assertEqual(self.chat("A")[0], 200)
        del self.events[:]
        self.engines["A"].release.clear()
        out = {}
        t = self.chat_later("A", out, "first")
        self.wait_until(lambda: self.engines["A"].generating == 1)
        return out, t

    def test_running_requests_finish_before_a_swap(self):
        out, t = self.run_with_a_running_request()
        later = {}
        tb = self.chat_later("B", later)
        self.wait_until(lambda: self.queued() == ["B"])
        time.sleep(0.15)
        self.assertEqual(self.order(), [])                  # no swap yet
        self.engines["A"].release.set()
        t.join(10)
        tb.join(10)
        self.assertEqual(out["first"][0], 200)
        self.assertEqual(later["B"][0], 200)
        at = self.events.index(("done", "A"))
        self.assertLess(at, self.events.index(("end", "A")))
        self.assertLess(self.events.index(("end", "A")), self.events.index(("start", "B")))

    def test_arrivals_for_the_loaded_model_do_not_overtake_a_waiting_swap(self):
        out, t = self.run_with_a_running_request()
        later = {}
        threads = [self.chat_later("B", later, "b1")]
        self.wait_until(lambda: self.queued() == ["B"])
        threads.append(self.chat_later("A", later, "a2"))
        self.wait_until(lambda: self.queued() == ["B", "A"])
        threads.append(self.chat_later("B", later, "b2"))
        self.wait_until(lambda: self.queued() == ["B", "A", "B"])
        self.engines["A"].release.set()
        t.join(10)
        for th in threads:
            th.join(10)
        self.assertEqual({k: v[0] for k, v in later.items()}, {"b1": 200, "b2": 200, "a2": 200})
        # both B requests go in one swap, then A comes back once
        self.assertEqual(self.order(), [("end", "A"), ("start", "B"), ("end", "B"), ("start", "A")])
        gens = [e[1] for e in self.events if e[0] == "gen"]
        self.assertEqual(gens, ["A", "B", "B", "A"])

    def test_a_stream_of_one_model_cannot_starve_another(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.engines["A"].reply.delay = 0.002
        stop, counts = threading.Event(), [0, 0]

        def traffic(i):
            while not stop.is_set():
                if self.chat("A")[0] == 200:
                    counts[i] += 1
        workers = []
        try:
            for i in range(2):
                worker = threading.Thread(target=traffic, args=(i,), daemon=True)
                worker.start()
                workers.append(worker)
            self.wait_until(lambda: sum(counts) > 5)
            t0 = time.time()
            status, _ = self.chat("B")
            self.assertEqual(status, 200)
            self.assertLess(time.time() - t0, 5)
        finally:
            stop.set()
            for worker in workers:
                worker.join(10)
        self.assertFalse(any(worker.is_alive() for worker in workers))

    def test_mixed_traffic_is_served_in_batches_without_ping_pong(self):
        # hold every load long enough for arrivals to gather, as a real load does
        for e in self.engines.values():
            real = e.restart

            def slow(tries=3, real=real):
                time.sleep(0.05)
                real(tries)
            e.restart = slow
        results, lock = [], threading.Lock()

        def client(name, n):
            for _ in range(n):
                status = self.chat(name)[0]
                with lock:
                    results.append((name, status))
        threads = [threading.Thread(target=client, args=(name, 6), daemon=True)
                   for name in ("A", "B", "A", "B", "A", "B")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        self.assertEqual(len(results), 36)
        self.assertTrue(all(s == 200 for _, s in results), results)
        for name in ("A", "B"):
            self.assertEqual(sum(1 for n, _ in results if n == name), 18)
        # each engine runs alone
        running = None
        for kind, name in self.events:
            if kind == "start":
                self.assertIsNone(running)
                running = name
            elif kind == "end":
                self.assertEqual(running, name)
                running = None
            elif kind == "gen":
                self.assertEqual(running, name)
        # a swap carries a batch: far fewer swaps than requests
        self.assertLess(self.router.swaps, 36)

    def test_a_client_that_leaves_gives_its_place_up(self):
        out, t = self.run_with_a_running_request()
        c = self.conn()
        c.request("POST", "/v1/chat/completions", body=json.dumps({**ROUTES["/v1/chat/completions"], "model": "B"}).encode(),
                  headers={"Content-Type": "application/json"})
        self.wait_until(lambda: self.queued() == ["B"])
        c.sock.close()
        c.close()
        self.wait_until(lambda: self.queued() == [])
        self.engines["A"].release.set()
        t.join(10)
        self.assertEqual(self.chat("A")[0], 200)            # no swap happened on its behalf
        self.assertEqual(self.order(), [])

    def test_a_stream_gets_keep_alives_and_then_its_reply(self):
        out, t = self.run_with_a_running_request()
        with mock.patch.object(handler, "QUEUE_BEAT_S", 0.05):
            c = self.conn()
            c.request("POST", "/v1/chat/completions",
                      body=json.dumps({**ROUTES["/v1/chat/completions"], "model": "B", "stream": True}).encode(),
                      headers={"Content-Type": "application/json"})
            r = c.getresponse()
            self.assertEqual(r.status, 200)
            self.assertEqual(r.fp.readline(), b": keep-alive\n")
            self.engines["A"].release.set()
            body = r.read().decode()
            c.close()
        t.join(10)
        self.assertIn("data: [DONE]", body)
        self.assertIn("answer", "".join(json.loads(x[6:])["choices"][0]["delta"].get("content") or ""
                                        for x in body.splitlines() if x.startswith("data: {")) or "answer")
        self.assertEqual(self.order()[-2:], [("end", "A"), ("start", "B")])

    def test_stopping_answers_the_waiting(self):
        out, t = self.run_with_a_running_request()
        later = {}
        tb = self.chat_later("B", later)
        self.wait_until(lambda: self.queued() == ["B"])
        self.router.stop()
        tb.join(10)
        self.assertEqual(later["B"][0], 503)
        self.assertIn("the server is stopping", later["B"][1])
        self.assertNotIn("restarts it", later["B"][1])
        self.engines["A"].release.set()
        t.join(10)

    def test_a_stop_ends_the_running_request_with_the_stopping_error(self):
        out, t = self.run_with_a_running_request()
        self.router.stop()
        self.engines["A"].quit.set()
        t.join(10)
        status, body = out["first"]
        self.assertEqual(status, 503)
        self.assertIn("the server is stopping", body)
        self.assertNotIn("restarts it", body)

    def test_a_stop_ends_a_running_stream_with_the_stopping_error(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.engines["A"].release.clear()
        out = {}
        body = {**ROUTES["/v1/chat/completions"], "model": "A", "stream": True}
        t = threading.Thread(target=lambda: out.update(r=self.post("/v1/chat/completions", body)), daemon=True)
        t.start()
        self.wait_until(lambda: self.engines["A"].generating == 1)
        self.router.stop()
        self.engines["A"].quit.set()
        t.join(10)
        text = out["r"][1]
        self.assertIn("the server is stopping", text)
        self.assertNotIn('"finish_reason": "length"', text)

    def test_a_reply_that_reaches_its_cap_during_a_stop_keeps_length(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.engines["A"].release.clear()
        out = {}
        body = {**ROUTES["/v1/chat/completions"], "model": "A", "max_tokens": 5}
        t = threading.Thread(target=lambda: out.update(r=self.post("/v1/chat/completions", body)), daemon=True)
        t.start()
        self.wait_until(lambda: self.engines["A"].generating == 1)
        self.svcs["A"].stop()                           # the stop has begun; the engine still answers up to the cap
        self.engines["A"].release.set()
        t.join(10)
        self.assertEqual(out["r"][0], 200)
        self.assertIn('"finish_reason": "length"', out["r"][1])


class FailedLoad(Base):
    def test_waiting_clients_get_the_error_and_the_server_stays_up(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.engines["B"].fail = "not enough device memory"
        for path in ROUTES:
            status, body = self.chat("B", path)
            self.assertEqual(status, 503, (path, body))
            self.assertIn("B did not load: not enough device memory", body)
        row = {m["id"]: m for m in self.get("/v1/models")[1]["data"]}["B"]
        self.assertEqual(row["status"]["value"], "failed")
        self.assertIn("not enough device memory", row["status"]["error"])
        # the others still serve, and the next try of that one works once its cause is gone
        self.assertEqual(self.chat("A")[0], 200)
        self.engines["B"].fail = None
        self.assertEqual(self.chat("B")[0], 200)
        row = {m["id"]: m for m in self.get("/v1/models")[1]["data"]}["B"]
        self.assertEqual(row["status"]["value"], "loaded")

    def test_a_failed_start_prints_one_error_line(self):
        """The load prints `<model> did not load: <reason>` and the engine log once; the swap does not print it again."""
        self.assertEqual(self.chat("A")[0], 200)
        self.engines["B"].restart = mock.Mock(side_effect=EngineStartError("qwen4exp: --kv-pool full needs more", "/x/engine.log"))
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            self.assertEqual(self.chat("B")[0], 503)
        lines = [x for x in out.getvalue().splitlines() if x.startswith(("[server] error", "[server] engine log"))]
        self.assertEqual(lines, ["[server] error: B did not load: qwen4exp: --kv-pool full needs more",
                                 "[server] engine log: /x/engine.log"])

    def test_a_failed_load_fails_its_batch_once_and_the_queue_goes_on(self):
        self.assertEqual(self.chat("A")[0], 200)
        del self.events[:]
        self.engines["A"].release.clear()
        out = {}
        first = self.chat_later("A", out, "first")
        self.wait_until(lambda: self.engines["A"].generating == 1)
        self.engines["B"].fail = "boom"
        threads = [self.chat_later("B", out, "b1")]
        self.wait_until(lambda: self.queued() == ["B"])
        threads.append(self.chat_later("B", out, "b2"))
        self.wait_until(lambda: self.queued() == ["B", "B"])
        threads.append(self.chat_later("A", out, "a2"))
        self.wait_until(lambda: self.queued() == ["B", "B", "A"])
        self.engines["A"].release.set()
        first.join(10)
        for t in threads:
            t.join(10)
        self.assertEqual((out["b1"][0], out["b2"][0], out["a2"][0]), (503, 503, 200))
        self.assertEqual(self.events.count(("start", "B")), 1)       # one load for the batch

    def test_a_stream_that_waited_gets_the_error_in_its_own_form(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.engines["A"].release.clear()
        first = self.chat_later("A")
        self.wait_until(lambda: self.engines["A"].generating == 1)
        self.engines["B"].fail = "boom"
        expected = {"/v1/chat/completions": b"data: {\"error\"", "/v1/messages": b"event: error", "/v1/responses": b"event: error"}
        with mock.patch.object(handler, "QUEUE_BEAT_S", 0.02):
            conns = []
            for path in ROUTES:
                c = self.conn()
                c.request("POST", path, body=json.dumps({**ROUTES[path], "model": "B", "stream": True}).encode(),
                          headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
                conns.append((path, c, c.getresponse()))
            for _, _, r in conns:
                self.assertEqual(r.status, 200)
                self.assertEqual(r.fp.readline(), b": keep-alive\n")
            self.engines["A"].release.set()
            first.join(10)
            for path, c, r in conns:
                body = r.read()
                c.close()
                self.assertIn(expected[path], body, path)
                self.assertIn(b"B did not load: boom", body, path)

    def test_a_start_that_cannot_end_the_old_engine_keeps_it_current(self):
        from serve.engine.errors import EngineStuck
        self.assertEqual(self.chat("A")[0], 200)
        self.engines["A"].unload = mock.Mock(side_effect=EngineStuck("still releasing"))
        status, body = self.chat("B")
        self.assertEqual(status, 503, body)
        self.assertIs(self.router.current, self.svcs["A"])
        self.assertEqual(self.events.count(("start", "B")), 0)


class Preload(Base):
    def test_the_first_entry_loads_through_the_queue(self):
        self.engines["A"].hold_start = True
        self.router.preload(self.svcs["A"])
        self.wait_until(lambda: ("start", "A") in self.events)
        later = {}
        t = self.chat_later("A", later)
        self.wait_until(lambda: self.queued() == ["A", "A"])   # the preload's turn stays queued while A loads
        self.engines["A"].gate.set()
        t.join(10)
        self.assertEqual(later["A"][0], 200)
        self.assertEqual(self.order(), [("start", "A")])
        self.wait_until(lambda: self.router.running == 0)   # the turn leaves after the reply is written

    def test_a_failed_preload_leaves_the_server_up(self):
        self.engines["A"].fail = "boom"
        self.router.preload(self.svcs["A"])
        self.wait_until(lambda: self.get("/v1/models")[1]["data"][0]["status"]["value"] == "failed")
        self.assertIsNone(self.svcs["A"].boot_error)
        self.assertEqual(self.chat("B")[0], 200)


class Page(Base):
    def status(self, name):
        """The status value /metrics gives `name`, the one the page reads."""
        return {m["id"]: m for m in self.get("/metrics")[1]["models"]}[name]["status"]["value"]

    def test_the_page_posts_routes_and_reads_values_the_server_has(self):
        row = TOPBAR_JS.split("function rowView")[1].split("\n  }\n")[0]
        clicks = TOPBAR_JS.split("function onClick")[1].split("\n  }\n")[0]
        self.assertEqual(set(re.findall(r'"(v1/load|v1/unload|sleep|wake)"', clicks)), {"v1/load", "v1/unload", "sleep", "wake"})
        self.engines["B"].fail = "boom"
        self.assertEqual(self.post("/v1/load", {"model": "B"})[0], 503)
        seen = {self.status("A"), self.status("B")}             # unloaded, failed
        for path, after in (("/v1/load", "loaded"), ("/v1/unload", "unloaded")):
            status, body = self.post(path, {"model": "A"})
            self.assertEqual(status, 200, body)
            self.assertEqual(self.status("A"), after, path)
            seen.add(after)
        read = set(re.findall(r'\bst === "(\w+)"', row))
        self.assertEqual(read - {"loading"}, seen)              # the values a row loads and unloads at, and a swap's loading


class ThirdModel(Base):
    NAMES = ("A", "B", "C")

    def test_a_third_entry_needs_nothing_more(self):
        for name in ("C", "A", "B", "C"):
            status, body = self.chat(name)
            self.assertEqual(status, 200, body)
            self.assertIn(f"answer of {name}", body)
        self.assertEqual(len(self.get("/v1/models")[1]["data"]), 3)


class OneModel(unittest.TestCase):
    def test_a_lone_service_never_queues(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "Hello."), tok, ChatTemplate.from_file(TEMPLATE), model_name="M")
        router = Router([svc])
        turn = router.join(svc)
        self.assertTrue(router.wait(turn, 0))
        router.leave(turn)
        self.assertIsNone(router.worker)
        self.assertFalse(router.multi)


if __name__ == "__main__":
    unittest.main()
