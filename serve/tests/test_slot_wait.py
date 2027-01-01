"""A full batch keeps queued streams alive and wakes on cancellation."""
import queue
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from serve.engine import process_batch
from serve.engine.process import ProcessEngine, WakeEvent


class SlotWait(unittest.TestCase):
    def setUp(self):
        e = self.engine = ProcessEngine("unused", [], lazy=True)
        e.batch = 2
        e.info = {"continuous": 1}
        e.max_context = 4096
        e.slot_busy = [True, True]
        e.slot_order = [0, 1]
        e.slot_epoch = [0, 0]
        e.slot_held = [0, 0]
        e.slot_thread = [None, None]
        e.slot_used = [0., 0.]
        e.slot_q = [queue.Queue(), queue.Queue()]
        e.slot_owner = {}
        e._yielded = None
        e.alive = lambda: True
        e._meet = lambda handle, born: ([0, 0], set())
        self.sent = []
        e._send = self.sent.append
        self.cancel = WakeEvent()
        self.events = e._generate_batched([1], {"handle": 1, "gen": e.gen}, 1, 4, {},
                                          self.cancel, None, None, None)

    def check_unlocked(self):
        e = self.engine
        self.assertFalse(e.ctl.locked())

        def probe():
            # The condition uses a reentrant lock. Probe from another thread.
            if not e.slot_cv.acquire(blocking=False):
                return False
            e.slot_cv.release()
            return True

        with ThreadPoolExecutor(max_workers=1) as pool:
            self.assertTrue(pool.submit(probe).result())

    def check_released(self):
        self.check_unlocked()
        e = self.engine
        self.assertEqual((e.waiting, e.admitting), (0, 0))
        self.assertEqual((e.admission.waiters, e.admission.room, self.cancel._callbacks), ([], [], []))

    def test_heartbeats_keep_one_ticket_and_release_the_locks(self):
        e = self.engine
        now = 0.

        def wake_early(timeout):
            nonlocal now
            now += min(3., timeout)
            self.assertLessEqual(now, 21., "slot wait never yielded a heartbeat")

        with patch.object(process_batch, "time") as clock, patch.object(e.slot_cv, "wait", wake_early):
            clock.monotonic.side_effect = lambda: now
            self.assertIsNone(next(self.events))
            ticket, = e.admission.waiters
            self.assertEqual(now, 10.)
            self.check_unlocked()
            self.assertIsNone(next(self.events))
            self.assertEqual(now, 20.)
            self.assertEqual(e.admission.waiters, [ticket])
            self.events.close()
        self.check_released()
        self.assertEqual(e.slot_busy, [True, True])
        self.assertEqual(self.sent, [])

    def test_slot_freed_during_a_heartbeat_admits_once(self):
        e = self.engine

        def admit(cancel, on_token, **kwargs):
            e._ctl_result = ("badm", False, False)
            on_token(17)
            return iter(())

        e._control = admit
        with patch.object(process_batch, "SLOT_BEAT_S", 0.01):
            self.assertIsNone(next(self.events))
        e.slot_busy[1] = False
        self.assertEqual(list(self.events), [17])
        self.assertEqual(len(self.sent), 1)
        self.assertTrue(self.sent[0].startswith("BGEN 1 "))
        self.assertEqual(e.slot_busy, [True, False])
        self.check_released()

    def test_cancel_during_heartbeat_precedes_admission(self):
        with patch.object(process_batch, "SLOT_BEAT_S", 0.01):
            self.assertIsNone(next(self.events))
        self.engine.slot_busy[1] = False
        self.cancel.set()
        self.assertEqual(list(self.events), [])
        self.assertEqual(self.sent, [])
        self.check_released()

    def test_cancel_wakes_the_wait_without_a_slot_change(self):
        e = self.engine
        sleeping = threading.Event()
        wait = e.slot_cv.wait

        def waiting(timeout):
            sleeping.set()
            return wait(timeout)

        result = []
        with patch.object(e.slot_cv, "wait", waiting):
            thread = threading.Thread(target=lambda: result.append(list(self.events)))
            thread.start()
            try:
                self.assertTrue(sleeping.wait(2))
                self.cancel.set()
                thread.join(2)
                self.assertFalse(thread.is_alive(), "cancel did not wake the waiter")
            finally:
                with e.slot_cv:
                    e.slot_cv.notify_all()
                thread.join(2)
        self.assertEqual(result, [[]])
        self.check_released()
        self.assertEqual(self.sent, [])
