"""The vision sidecar's shutdown cannot split an encode's command: _quit holds self.lock across the
QUIT round trip, the same invariant the sidecar's encodes already keep — every writer of its
stdin serializes here. No GPU or model is used.
"""
import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class _FakeStdin:
    def __init__(self):
        self.written = []
        self.closed = False

    def write(self, s):
        self.written.append(s)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class _FakeProc:
    def __init__(self):
        self.stdin = _FakeStdin()
        self.killed = False

    def poll(self):
        return None

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return 0


class VisionQuitLockTest(unittest.TestCase):
    def _vision(self):
        from serve.engine.vision import Vision
        v = object.__new__(Vision)
        v.lock = threading.Lock()
        v.proc = _FakeProc()
        return v

    def test_quit_blocks_while_an_encode_holds_the_lock(self):
        v = self._vision()
        proc = v.proc
        done = threading.Event()

        def quit():
            v._quit()
            done.set()

        with v.lock:                           # an encode is mid-round-trip
            t = threading.Thread(target=quit, daemon=True)
            t.start()
            t.join(0.3)
            self.assertTrue(t.is_alive(), "_quit ran while an encode held the lock")
            self.assertFalse(done.is_set())
            self.assertEqual(proc.stdin.written, [])
        t.join(5)
        self.assertTrue(done.is_set())
        self.assertEqual(proc.stdin.written, ["QUIT\n"])
        self.assertTrue(proc.stdin.closed)
        self.assertIsNone(v.proc)               # _cleanup_proc took the child off the sidecar

    def test_quit_writes_and_cleans_up_when_nothing_holds_the_lock(self):
        v = self._vision()
        proc = v.proc
        v._quit()
        self.assertEqual(proc.stdin.written, ["QUIT\n"])
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.killed)            # a live child is killed, not left holding the GPU
        self.assertIsNone(v.proc)


if __name__ == "__main__":
    unittest.main()