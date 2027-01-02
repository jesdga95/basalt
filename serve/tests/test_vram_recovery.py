"""Overlapping VRAM requests during replica recovery."""
import threading
from contextlib import ExitStack
from unittest import mock

from serve.tests import test_co_resident as models


class PoolRecovery(models.CoResident):
    pools = models.PoolSleep.pools

    def setUp(self):
        super().setUp()
        self.chat("A")
        self.wait_for_idle()
        self.primary, self.second = self.router.pools[self.svcs["A"]]
        self.router.vram(256)

    def test_queued_synchronous_rollback_is_not_a_settled_reserve(self):
        primary, second = self.primary, self.second
        with ExitStack() as turn:
            def refuse(reserve):
                turn.enter_context(primary.fifo)  # a turn starts after primary accepted
                raise ValueError("refused")

            with mock.patch.object(second.engine, "vram", side_effect=refuse):
                with self.assertRaisesRegex(ValueError, "refused"):
                    self.router.vram(512)
            self.assertEqual(primary.vram_state()["pending"], {"reserve_mib": 256})
            with mock.patch.object(primary.engine, "vram", side_effect=[ValueError("late refusal"), {}]):
                self.assertEqual(self.router.vram(1024)["status"], "pending")
                turn.close()
                self.wait_until(lambda: second.vram_reserve == 256)
                with self.router._vram_lock:  # wait for the rest of recovery
                    self.assertEqual(primary.vram_reserve, 256)

    def test_failed_synchronous_rollback_is_not_a_settled_reserve(self):
        primary, second = self.primary, self.second
        with mock.patch.object(primary.engine, "vram", side_effect=[{}, ValueError("repair failed")]), \
                mock.patch.object(second.engine, "vram", side_effect=ValueError("refused")):
            with self.assertRaisesRegex(ValueError, "refused"):
                self.router.vram(512)
        self.assertEqual(primary.vram_reserve, 512)
        with mock.patch.object(second.engine, "vram", side_effect=ValueError("late refusal")):
            with second.fifo:
                self.router.vram(1024)
            self.wait_until(lambda: second.vram_worker is None)
        self.wait_until(lambda: primary.vram_reserve != 1024)
        self.assertEqual(primary.vram_reserve, 256)

    def test_replacing_unclaimed_job_keeps_gate_closed(self):
        primary = self.primary
        primary.vram(512)
        with primary.fifo:
            primary.vram(1024)
            notify = primary.vram_cv.notify_all

            def check_gate():
                self.assertIsNotNone(primary.vram_queued)
                notify()

            with mock.patch.object(primary.vram_cv, "notify_all", check_gate):
                primary.restore_pool_reserve(256)
            self.assertEqual(primary.vram_state()["pending"], {"reserve_mib": 256})
        self.wait_until(lambda: primary.vram_worker is None)
        self.assertEqual(primary.vram_reserve, 256)

    def test_inherited_batch_keeps_accepted_target_after_failed_repair(self):
        primary, second = self.primary, self.second
        resume = threading.Event()
        worker = second._vram_worker

        def delayed():
            resume.wait(5)
            worker()

        with mock.patch.object(second, "_vram_worker", delayed), second.fifo:
            self.router.vram(512)
            thread = second.vram_worker
        try:
            with mock.patch.object(primary.engine, "vram", side_effect=[{}, ValueError("repair failed")]), \
                    mock.patch.object(second.engine, "vram", side_effect=[ValueError("refused"), {}]):
                with self.assertRaisesRegex(ValueError, "refused"):
                    self.router.vram(1024)
        finally:
            resume.set()
            thread.join(5)
        self.assertEqual((primary.vram_reserve, second.vram_reserve), (1024, 512))
        with mock.patch.object(primary.engine, "vram", side_effect=[ValueError("late refusal"), {}]):
            with primary.fifo:
                self.router.vram(2048)
            self.wait_until(lambda: second.vram_reserve == 512)
            with self.router._vram_lock:
                self.assertEqual(primary.vram_reserve, 512)

    def test_recovery_follows_superseded_inflight_command(self):
        primary, second = self.primary, self.second
        entered, resume = threading.Event(), threading.Event()
        resize = primary.engine.vram

        def delayed(reserve):
            if reserve == 512:
                entered.set()
                resume.wait(10)
            return resize(reserve)

        with mock.patch.object(primary.engine, "vram", delayed), \
                mock.patch.object(second.engine, "vram", side_effect=ValueError("late refusal")):
            try:
                with second.fifo:
                    with primary.fifo:
                        self.router.vram(512)
                    self.assertTrue(entered.wait(5))
                    self.router.vram(1024)
                self.wait_until(lambda: primary.vram_state()["pending"] != {"reserve_mib": 1024})
            finally:
                resume.set()
            self.wait_until(lambda: primary.vram_worker is None)
        self.assertEqual((primary.vram_reserve, second.vram_reserve), (256, 256))
