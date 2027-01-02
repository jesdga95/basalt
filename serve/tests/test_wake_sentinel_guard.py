"""A wake sentinel left in the control queue by a cancel that raced its reply is skipped, not crashed on.

WakeEvent.set copies its callbacks under _cb_lock and invokes them after releasing it, so a consumer that
returns and detaches inside that window leaves its _WAKE in the queue with nobody reading it.
Every reader of the queue must skip the sentinel; these two readers used to call .strip() on it and die
with AttributeError, which killed the idle-sleep daemon for good. No GPU or model is used.
"""
import os
import queue
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from serve.engine.process import ProcessEngine, WakeEvent, _WAKE, _attach_wake  # noqa: E402


class WakeSentinelGuardTest(unittest.TestCase):
    def _engine(self, lines):
        eng = object.__new__(ProcessEngine)
        eng.lines = queue.Queue()
        for line in lines:
            eng.lines.put(line)
        eng.sent = []
        eng._send = lambda text, **_: eng.sent.append(text)
        eng.info = {}
        eng.batch = 0
        eng.alive = lambda: True
        eng._retire = lambda why, **_: None
        return eng

    def test_vram_command_skips_a_stray_wake(self):
        eng = self._engine([_WAKE, "VRAM expert_slots=8 vram_free_mib=12345"])
        out = eng._vram_command("SLEEP", 5.0)
        self.assertEqual(out, {"expert_slots": 8, "vram_free_mib": 12345})
        self.assertEqual(eng.sent, ["SLEEP"])

    def test_encode_skips_stray_wakes_between_replies(self):
        eng = self._engine([_WAKE, "ENC OK 3 640 480 12", _WAKE, "ENC OK 2 320 240 9"])
        got = eng._encode("ENC /img /out", 2, "image", 5.0)
        self.assertEqual(got, ["OK 3 640 480 12", "OK 2 320 240 9"])   # line[4:]: the OK prefix stays
        self.assertEqual(eng.sent, ["ENC /img /out"])

    def test_the_detach_race_leaves_the_stray_the_guard_exists_for(self):
        """Reproduces the detach-race interleaving deterministically: set() copies the callback list under the
        lock, the consumer returns and detaches before the copy invokes, and the fire lands post-detach."""
        ev = WakeEvent()
        q = queue.Queue()
        detach = _attach_wake(ev, q)
        with ev._cb_lock:                     # what WakeEvent.set() does under the lock
            cbs = list(ev._callbacks)
            ev._callbacks.clear()
        detach()                              # the consumer returns first: the removal is a no-op now
        for fn in cbs:                        # set()'s copied callback fires after the detach
            fn()
        stray = q.get_nowait()
        self.assertIs(stray, _WAKE)
        eng = self._engine([stray, "VRAM expert_slots=1 vram_free_mib=2"])
        self.assertEqual(eng._vram_command("WAKE", 5.0), {"expert_slots": 1, "vram_free_mib": 2})


if __name__ == "__main__":
    unittest.main()
