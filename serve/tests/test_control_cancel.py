"""A Stop that arrives while the engine reads the prompt is sent at once, not after the first token."""
import io
import os
import queue
import sys
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from serve.engine.errors import EngineSilent  # noqa: E402
from serve.engine.process import ProcessEngine, WakeEvent, time  # noqa: E402


class ControlCancelTest(unittest.TestCase):
    def _engine(self, lines):
        eng = object.__new__(ProcessEngine)
        eng.lines = queue.Queue()
        for l in lines:
            eng.lines.put(l)
        eng.sent = []
        eng._send = eng.sent.append
        eng._ctl_mode = "solo"
        eng._ctl_result = None
        eng.progress = None
        eng.prefill_tok_s_mean = None
        eng._last_done = None
        eng._parse_done = lambda line: None
        return eng

    def test_stop_during_prompt_read(self):
        cancel = threading.Event()
        eng = self._engine(["PP 256 4096 1 100.0", "PP 512 4096 2 100.0", "PP 768 4096 3 100.0", "DONE 0"])
        gen = eng._control(cancel, lambda t: None)
        self.assertIsNone(next(gen))               # first PP line, nothing cancelled yet
        self.assertEqual(eng.sent, [])
        cancel.set()
        self.assertIsNone(next(gen))               # the next PP line: STOP goes out now
        self.assertEqual(eng.sent, ["STOP"])
        self.assertIsNone(next(gen))
        self.assertEqual(eng.sent, ["STOP"])       # once

    def test_no_stop_without_cancel(self):
        eng = self._engine(["PP 256 4096 1 100.0", "DONE 0"])
        for _ in eng._control(threading.Event(), lambda t: None):
            pass
        self.assertEqual(eng.sent, [])

    def test_drain_timeout_measures_silence_between_replies(self):
        eng = self._engine([])
        eng.proc = mock.Mock()
        eng.proc.poll.return_value = None
        eng.slot_cv = threading.Condition()
        eng.silence_s = 1.5
        eng.gen = 1
        now = 0.0
        replies = iter(["PP 256 512 1 256.0", "PL 256 512", "BWAIT 0"])

        def get(timeout):
            nonlocal now
            now += timeout
            try:
                return next(replies)
            except StopIteration:
                raise queue.Empty from None

        eng.lines.get = get
        with mock.patch.object(time, "monotonic", lambda: now):
            self.assertEqual(eng._drain_control(("BADM", "BWAIT"), born=1), "BWAIT 0")
            self.assertGreater(now, eng.silence_s)
            eng.proc.kill.assert_not_called()
            with self.assertRaises(EngineSilent):
                eng._drain_control("PMATCH", born=1)
        eng.proc.kill.assert_called_once()

    def test_batch_control_retires_the_silent_child(self):
        eng = self._engine([])
        eng.proc = mock.Mock()
        eng.proc.poll.return_value = None
        eng.slot_cv = threading.Condition()
        eng.silence_s = 0.01
        eng._ctl_mode = "batch"
        with self.assertRaises(EngineSilent):
            list(eng._control(threading.Event(), lambda t: None))
        eng.proc.kill.assert_called_once()
        self.assertTrue(eng.ended)

    def test_held_prompt_and_slot_cleanup_retire_a_silent_child(self):
        for phase in ("prompt", "slot"):
            with self.subTest(phase=phase):
                eng = ProcessEngine("unused", [], lazy=True)
                eng.proc = mock.Mock(stdin=io.StringIO())
                eng.proc.poll.return_value = None
                eng.ended, eng.gen, eng.silence_s = False, 1, 0.01
                eng.prompt_lock, eng.wlock = threading.Lock(), threading.Lock()
                if phase == "prompt":
                    eng.prompt_q = queue.Queue()
                    with self.assertRaises(EngineSilent):
                        eng._hold_prompt([1], None)
                    self.assertFalse(eng.prompt_lock.locked())
                else:
                    eng.slot_q, eng.slot_busy = [queue.Queue()], [True]
                    eng.slot_held, eng.slot_epoch = [0], [0]
                    self.assertIsNone(eng._release_slot_when_done(0, cancel=threading.Event()))
                    self.assertEqual(eng.slot_busy, [False])
                eng.proc.kill.assert_called_once()

    def test_wake_event_wakes_control_immediately(self):
        cancel = WakeEvent()
        eng = self._engine([])
        eng.silence_s = 0.0
        eng.batch_progress = 0.0
        sent_at = []

        def record_send(msg):
            sent_at.append(time.monotonic())
            eng.sent.append(msg)
            eng.lines.put("DONE 0")

        eng._send = record_send
        t0 = time.monotonic()
        threading.Timer(0.02, cancel.set).start()
        list(eng._control(cancel, lambda t: None))
        self.assertEqual(eng.sent, ["STOP"])
        self.assertLess(sent_at[0] - t0, 0.2)

    def test_release_slot_when_done_respects_batch_progress(self):
        from serve.engine import process_slots

        class FakeClock:
            def __init__(self, now=100.0):
                self.now = now

            def __call__(self):
                return self.now

        for advance_shared in (True, False):
            with self.subTest(advance_shared=advance_shared):
                clock = FakeClock(100.0)
                eng = ProcessEngine("unused", [], lazy=True)
                eng.proc = mock.Mock(stdin=io.StringIO())
                eng.proc.poll.return_value = None
                eng.ended, eng.gen, eng.silence_s = False, 1, 10.0
                eng.batch_progress = 100.0
                eng.prompt_lock, eng.wlock = threading.Lock(), threading.Lock()
                eng.slot_q, eng.slot_busy = [queue.Queue()], [True]
                eng.slot_held, eng.slot_epoch = [0], [0]
                calls = 0

                def fake_get(timeout=None):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        clock.now = 105.0
                        if advance_shared:
                            eng.batch_progress = 105.0
                        raise queue.Empty
                    if calls == 2:
                        clock.now = 112.0
                        raise queue.Empty
                    return "BDONE 0 0 0"

                with mock.patch.object(process_slots.time, "monotonic", side_effect=clock), \
                        mock.patch.object(eng.slot_q[0], "get", side_effect=fake_get):
                    res = eng._release_slot_when_done(0, cancel=threading.Event())
                if advance_shared:
                    self.assertEqual(res, ["BDONE", "0", "0", "0"])
                    eng.proc.kill.assert_not_called()
                else:
                    self.assertIsNone(res)
                    eng.proc.kill.assert_called_once()
                self.assertEqual(eng.slot_busy, [False])


if __name__ == "__main__":
    unittest.main()
