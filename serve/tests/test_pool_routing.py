"""Multi-replica pool routing behind one server."""
from __future__ import annotations

import json
import time
import unittest
from unittest.mock import Mock, patch

from serve.adapted import AdaptedService
from serve.engine.errors import EngineDied, GpuBusy
from serve.router import Router
from serve.service import Service
from serve.tests.test_router import Base, SwapEngine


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

    def test_one_replica_does_not_set_the_pool_elastic_ceiling(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.engines["A"].info["elastic_kv_ceiling"] = 100
        self.assertNotIn("elastic_kv_ceiling", self.get("/v1/models/A")[1])
        self.assertNotIn("context_limited", self.get("/health")[1])

    def test_cache_clear_reaches_the_replica_still_loaded_after_idle_unload(self):
        primary = self.svcs["A"]
        self.router.current = primary
        replicas = self.router.pools[primary]
        figures = dict(conversations=3, ram_mib=12, disk_conversations=2, disk_mib=40)
        for idle, live in (replicas, replicas[::-1]):
            with self.subTest(idle=idle.gpu_index):
                idle.engine.restart()
                live.engine.restart()
                idle.last_request_at = time.time() - 120
                self.assertEqual(self.router.unload(idle, idle_for=60), "unloaded")
                live.engine.clear_cache = Mock(return_value=figures)
                status, raw = self.post("/v1/cache/clear", {})
                self.assertEqual(status, 200)
                live.engine.clear_cache.assert_called_once_with()
                body = json.loads(raw)
                self.assertEqual({k: body[k] for k in figures}, figures)
                rows = body["models"]
                self.assertEqual(rows[live.gpu_index], {"model": "A", "status": "ok", **figures})
                self.assertEqual(rows[idle.gpu_index]["status"], "error")
                self.assertIn("not loaded", rows[idle.gpu_index]["error"])

    def test_cache_clear_keeps_the_primary_error_only_if_no_replica_answers(self):
        first, second = self.router.pools[self.svcs["A"]]
        self.router.current = first
        first.engine.restart()
        second.engine.restart()
        first.engine.clear_cache = Mock(side_effect=TimeoutError("late"))
        second.engine.clear_cache = Mock(side_effect=EngineDied("ended"))
        status, raw = self.post("/v1/cache/clear", {})
        self.assertEqual((status, json.loads(raw)["error"]["message"]), (504, "late"))
        second.engine.clear_cache.assert_called_once_with()

        second.engine.clear_cache = Mock(return_value=dict(conversations=0, ram_mib=0, disk_conversations=0, disk_mib=0))
        status, raw = self.post("/v1/cache/clear", {})
        self.assertEqual(status, 200)
        rows = json.loads(raw)["models"]
        self.assertEqual(rows[0], {"model": "A", "status": "error", "error": "late"})
        self.assertEqual(rows[1]["status"], "ok")

    def _pool_with_one_idle_replica(self, idle_index=0):
        replicas = self.router.pools[self.svcs["A"]]
        idle, held = replicas[idle_index], replicas[1 - idle_index]
        self.router.current = self.svcs["A"]
        for replica in (idle, held):
            replica.engine.restart()
            replica.engine.can_sleep = lambda: True
        idle.last_request_at = time.time() - 120
        self.assertEqual(self.router.unload(idle, idle_for=60), "unloaded")
        idle.engine.restart = Mock(side_effect=GpuBusy("the idle replica's GPU is occupied"))
        held.engine.sleep = lambda **_: setattr(held.engine, "asleep", True)
        held.engine.discard = held.engine.unload
        held.engine.wake = Mock(side_effect=lambda **_: setattr(held.engine, "asleep", False))
        return idle, held

    def test_pool_status_does_not_offer_single_engine_migration(self):
        for shown in (*self.router.pools[self.svcs["A"]], self.svcs["B"]):
            with self.subTest(shown=shown):
                self.router.current = shown
                shown.engine.parked = {0: 256}
                with patch("serve.engine.process_control.suspend.available", return_value=True):
                    self.assertTrue(shown.engine.sleep_migratable)
                    self.assertEqual(self.get("/v1/status")[1]["sleep_migratable"], shown is self.svcs["B"])

    def _check_wake_cannot_migrate_pool(self, idle_index):
        idle, held = self._pool_with_one_idle_replica(idle_index)
        for target in ({}, {"model": "A"}):
            with self.subTest(target=target):
                self.assertEqual(self.post("/sleep", target)[0], 200)
                self.assertEqual(self.post("/pause", {})[0], 200)
                before = (list(self.router.slept), dict(self.router.active), idle.external_sleep, held.external_sleep)
                held.engine.wake.reset_mock()
                self.assertEqual(self.post("/wake", {**target, "gpu": idle.gpu_index})[0], 400)
                held.engine.wake.assert_not_called()
                self.assertTrue(held.engine.asleep)
                self.assertEqual((idle.gpu_indices, held.gpu_indices), ([idle.gpu_index], [held.gpu_index]))
                self.assertEqual(before, (self.router.slept, self.router.active, idle.external_sleep, held.external_sleep))
                self.assertTrue(self.router.paused)
                self.assertFalse(self.router._sleep_control)
                self.assertIsNone(self.router._unloading)
                self.assertEqual(self.post("/v1/chat/completions", {"model": "A", "messages": []})[0], 503)
                self.assertEqual(self.post("/wake", target)[0], 200)
                held.engine.wake.assert_called_once()
                idle.engine.restart.assert_not_called()
                # Named wake keeps global admission paused; ordinary global wake resumes it.
                self.assertEqual(self.post("/wake", {})[0], 200)
                self.assertFalse(self.router.paused)

    def test_wake_cannot_migrate_the_last_loaded_pool_replica(self):
        self._check_wake_cannot_migrate_pool(0)

    def test_wake_cannot_migrate_the_primary_after_idle_unload(self):
        self._check_wake_cannot_migrate_pool(1)

    def test_external_wake_keeps_idle_replica_unloaded(self):
        idle, held = self._pool_with_one_idle_replica()

        status, raw = self.post("/sleep", {})
        self.assertEqual((status, json.loads(raw)), (200, {"status": "asleep"}))
        self.assertTrue(held.external_sleep)
        self.assertFalse(idle.external_sleep)
        for _ in range(2):
            status, raw = self.post("/wake", {})
            self.assertEqual((status, json.loads(raw)), (200, {"status": "awake"}))
        held.engine.wake.assert_called_once()

        self.assertEqual(self.post("/sleep", {})[0], 200)
        held.engine.unload()                            # the externally held engine can need a reload
        self.assertTrue(held.external_sleep)
        status, raw = self.post("/wake", {})
        self.assertEqual((status, json.loads(raw)), (200, {"status": "awake"}))
        self.assertTrue(held.loaded())
        self.assertFalse(held.external_sleep)
        self.assertIsNone(self.router.external_sleep)
        self.assertFalse(idle.loaded())
        idle.engine.restart.assert_not_called()

    def test_external_wake_reports_a_fully_idle_unloaded_pool(self):
        primary = self.svcs["A"]
        self.router.current = primary
        for replica in self.router.pools[primary]:
            replica.engine.restart()
            replica.last_request_at = time.time() - 120
            self.assertEqual(self.router.unload(replica, idle_for=60), "unloaded")
        status, raw = self.post("/wake", {})
        self.assertEqual((status, json.loads(raw)), (503, {"status": "not loaded"}))
        self.assertTrue(all(not r.loaded() for r in self.router.pools[primary]))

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

        adapter = AdaptedService(primary, "Style", "tone", {})
        self.router.adapted.append(adapter)
        status, metrics, _ = self.get("/metrics?model=Style")
        self.assertEqual(status, 200)
        self.assertEqual(metrics["engine"]["model"], "Style")
        self.assertEqual(metrics["live"]["slots"]["total"], self.get("/props?model=Style")[1]["total_slots"])
        self.assertEqual([r["gpu"] for r in metrics["replicas"]], [0, 1])
        self.assertEqual(self.router.metrics(adapter, include_slots=True)["slots"], snap["slots"])

        # A stopped primary has no rows. The live replica keeps its own pair of display numbers.
        first.engine.up = False
        snap = self.router.metrics(primary, include_slots=True)
        self.assertEqual([r["id"] for r in snap["slots"]], [2, 3])
        self.assertEqual(self.router.slot_rows(adapter), snap["slots"])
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


if __name__ == "__main__":
    unittest.main()
