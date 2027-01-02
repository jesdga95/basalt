"""Pool routing weighted by per-card pool-weights (split out of test_router.py at the file-length limit)."""
from __future__ import annotations

import unittest
from unittest import mock

from serve import router_queue
from serve.config import build_parser, model_settings
from serve.router import Router
from serve.service import Service
from serve.tests.test_config import conf
from serve.tests.test_router import Base, SwapEngine


class PoolWeights(Base):
    def make_router(self):
        primary = self.svcs["A"]
        second = SwapEngine(primary.tok, "A replica", self.events, reply="Think.</think>GPU one.")
        self.engines["A replica"] = second
        replica = Service(second, primary.tok, primary.template, model_name="A")
        primary.gpu_index, replica.gpu_index = 0, 1
        primary.gpu_indices, replica.gpu_indices = [0], [1]
        replica.share_model_state(primary)
        return Router(list(self.svcs.values()), pools={primary: [primary, replica]})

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

    def test_weighted_spread_uses_the_prefix_once_to_break_a_ratio_tie(self):
        self.router.pool_spread = True
        primary, replica = self.router.pools[self.svcs["A"]]
        primary.engine.batch = replica.engine.batch = 4
        primary.pool_weight, replica.pool_weight = 4, 2
        shared = "A long shared system prompt for several conversations. "
        self.router.pool_prefixes[primary].append(shared + "other")
        self.router.pool_prefixes[replica].append(shared + "question")
        self.router.in_flight[primary] = 2
        self.router.in_flight[replica] = 1
        turns = []
        for expected in (replica, primary):
            with mock.patch.object(router_queue, "prefix_length", wraps=router_queue.prefix_length) as match:
                turn = self.router.join(primary, generation=True, prefix=shared + "question")
                self.assertTrue(self.router.wait(turn, 5))
                turns.append(turn)
                self.assertIs(turn.replica, expected)
                self.assertEqual(match.call_count, 2)
        for turn in turns:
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


class PoolWeightsConfig(unittest.TestCase):
    # config-side pool-weights parsing (split out of test_config.py at the file-length limit)
    def test_pool_weights_per_card(self):
        # "9,4": one routing weight per pool card, kept aside; engine slots stay max-running's
        p = conf({"models": [{"model": "a.basalt", "gpu": "1,0", "gpu-mode": "pool", "pool-weights": "9,4"}]})
        ((a, _, _, _),) = model_settings(build_parser(), ["--config", p])
        self.assertEqual(a.pool_weights_cards, [9, 4])
        # a bare number is one count, not one per card: kept as a list so the shape rules reject it by name
        p = conf({"models": [{"model": "a.basalt", "pool-weights": 6}]})
        ((a, _, _, _),) = model_settings(build_parser(), ["--config", p])
        self.assertEqual(a.pool_weights_cards, [6])
        # absent: no weights, the router fills by slots
        p = conf({"models": [{"model": "a.basalt", "gpu": "1,0", "gpu-mode": "pool"}]})
        ((a, _, _, _),) = model_settings(build_parser(), ["--config", p])
        self.assertIsNone(a.pool_weights_cards)

    def test_pool_weights_out_of_range(self):
        # the running-count bounds apply: 0, negative, fractional and over-64 weights are refused at parse
        for bad in ("0,4", "-1,4", "1.5,2", "65,4"):
            p = conf({"models": [{"model": "a.basalt", "gpu": "1,0", "gpu-mode": "pool", "pool-weights": bad}]})
            with self.assertRaises(SystemExit):
                model_settings(build_parser(), ["--config", p])
