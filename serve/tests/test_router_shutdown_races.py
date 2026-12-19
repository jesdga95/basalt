"""Runtime proof for two suspected shutdown races in Router.stop(): the swap worker is never joined,
and the close of parked engines runs outside park_lock.

Race one -- stop() vs an in-flight swap: the worker passes its `stopping` check before _swap starts.
stop() then snapshots `current` (None mid-swap, or the model being swapped out), closes only what it
sees, and returns -- while the worker is still loading the target. The target's load completes after
shutdown, _run reassigns current without re-checking stopping, and the freshly loaded engine is never
closed: it lives until PDEATHSIG at process exit bounds the damage. The entry checks in
Service._ensure_loaded guard the start of a load, not a load already under way.

Race two -- stop()'s parked snapshot vs a park-guard beat: stop() copies cache.keys() under park_lock,
then closes that list outside the lock. A guard beat that woke after `stopping` was set can evict one
of those engines (discard) between the snapshot and the close, so nothing serializes the two endings.
The engine side converges (ProcessEngine.close returns early when proc is None, and sleep_lock ends
an in-progress sleep first); what these tests prove is the router-level overlap: the same engine ends
twice through two unsynchronized paths, and the snapshot is stale by construction.

These are evidence tests: each asserts the race fires as suspected. This is not desired behavior --
when a fix lands, either the assertions invert (target closed, overlap impossible) or this file is
replaced by regression tests.
"""
from __future__ import annotations

import threading
import unittest
from unittest import mock

from serve.tests.test_parking import Parking


class SwapAtStop(Parking):
    """Race one: an A->B swap in flight when stop() arrives -- B's start is held so the overlap is forced,
    not raced."""

    def test_a_target_loading_at_stop_finishes_after_shutdown_and_is_never_closed(self):
        self.assertEqual(self.chat("A")[0], 200)
        b = self.engines["B"]
        b.hold_start = True                      # restart() blocks on the gate: B's load is under way
        t = self.chat_later("B")
        self.wait_until(lambda: ("start", "B") in self.events)
        # The worker is inside B's restart. A is parked in the cache, current is None.
        self.assertEqual(self.parked(), ["A"])
        self.assertIsNone(self.router.current)

        self.router.stop()                       # stopping set; snapshot: current None, parked [A]
        self.events.append(("stop_returned", None))
        self.assertIn(("close", "A"), self.events)   # stop closed the parked A -- the only engine it saw

        b.gate.set()                             # B's load completes -- after shutdown
        self.router.worker.join(10)
        t.join(10)

        self.assertTrue(self.router.stopping)
        self.assertIs(self.router.current, self.svcs["B"])   # _run reassigned current post-stop, unchecked
        self.assertEqual(self.router.swaps, 2)               # a full swap completed after stopping was set
        self.assertTrue(b.up)                                 # the freshly loaded engine is running...
        self.assertNotIn(("close", "B"), self.events)         # ...and was never closed: the leak the race makes
        self.assertTrue(self.svcs["B"].stopping.is_set())     # B was told to stop before its load finished
        # The books still claim A is parked, but its engine is closed -- stop() closed without taking.
        self.assertEqual(self.parked(), ["A"])
        self.assertFalse(self.engines["A"].up)

    def test_stop_during_the_unloading_phase_closes_an_engine_the_swap_is_still_parking(self):
        self.assertEqual(self.chat("A")[0], 200)
        a = self.engines["A"]
        entered, gate = threading.Event(), threading.Event()
        real_sleep = a.sleep

        def gated_sleep(*args, **kwargs):
            entered.set()
            gate.wait(10)
            return real_sleep(*args, **kwargs)
        a.sleep = gated_sleep                    # the worker blocks inside A's park, before current is cleared

        t = self.chat_later("B")
        self.wait_until(entered.is_set)
        self.router.stop()                       # snapshot: current A (not yet None), cache empty
        self.assertIn(("close", "A"), self.events)   # stop closes A mid-park

        gate.set()                               # the park completes: A sleeps, then enters the books --
        # engine already closed; nothing joined the worker in between
        self.router.worker.join(10)
        t.join(10)

        self.assertNotIn(("start", "B"), self.events)   # the entry check saved B: its load never started
        self.assertFalse(self.engines["B"].up)
        self.assertIsNone(self.router.current)          # the failed swap did not reassign current
        self.assertIn("stopping", self.router.errors.get(id(self.svcs["B"]), ""))
        idx_close = self.events.index(("close", "A"))
        idx_sleep = self.events.index(("sleep", "A"))
        self.assertLess(idx_close, idx_sleep)           # closed first, parked after: no join, no serialization
        self.assertEqual(self.parked(), ["A"])          # the books now hold an engine that is closed
        self.assertFalse(self.engines["A"].up)


class ParkedCloseAtStop(Parking):
    """Race two: stop()'s parked snapshot and close loop vs a park-guard beat evicting one of those engines."""

    def test_a_guard_eviction_between_the_snapshot_and_the_close_ends_the_parked_engine_twice(self):
        for name in ("A", "B"):
            self.assertEqual(self.chat(name)[0], 200)
        self.assertEqual(self.parked(), ["A"])
        b = self.engines["B"]
        entered, gate = threading.Event(), threading.Event()
        real_close = b.close

        def gated_close():
            entered.set()
            gate.wait(10)
            real_close()
        b.close = gated_close                    # stop's close loop blocks on the current model...

        stopped = threading.Thread(target=self.router.stop, daemon=True)
        stopped.start()
        self.wait_until(entered.is_set)          # ...after taking the snapshot [A]: the guard can now run
        with mock.patch("serve.router.available_ram_mib", return_value=1000):
            self.router.guard_once()             # a beat that woke after stopping: evicts the parked A
        self.assertEqual(self.parked(), [])
        self.assertIn(("evict", "A"), self.events)

        gate.set()                               # stop's loop reaches A -- already discarded by the guard
        stopped.join(10)
        self.assertFalse(stopped.is_alive())

        self.assertIn(("close", "A"), self.events)          # A ended twice:
        self.assertLess(self.events.index(("evict", "A")),
                        self.events.index(("close", "A")))  # guard's discard, then stop's close --
        # nothing serialized them: evict holds park_lock, stop's close loop runs outside it.
        self.assertEqual(self.router.cache.total_mib(), 0)  # the books were freed by the evict's take;
        # stop's close list was a stale snapshot -- it closed an engine the guard had already ended.

    def test_a_guard_eviction_before_the_snapshot_leaves_stop_nothing_to_close_for_that_engine(self):
        for name in ("A", "B"):
            self.assertEqual(self.chat(name)[0], 200)
        with mock.patch("serve.router.available_ram_mib", return_value=1000):
            self.router.guard_once()             # the beat ends A entirely before stop() looks
        self.assertEqual(self.parked(), [])
        self.router.stop()
        self.assertEqual(self.events.count(("evict", "A")), 1)
        self.assertNotIn(("close", "A"), self.events)   # stop's snapshot missed A: the close list is
        # never authoritative over the books it was snapshotted from.
        self.assertIn(("close", "B"), self.events)


if __name__ == "__main__":
    unittest.main()