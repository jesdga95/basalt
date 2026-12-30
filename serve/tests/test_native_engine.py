"""Exercise the worker protocol without model files, sockets or a GPU."""
import sys
import threading
import unittest

from serve.engine.errors import EngineDied, EngineError, KvRoomRefused
from serve.native_amd import NativeEngine

WORKER = """
import sys
print("READY")
for line in sys.stdin:
    cmd = line.strip()
    if cmd == "R":
        print("OK")
    elif cmd == "P 8":
        print("E refused")
    elif cmd == "P 9":
        print("T 248320 0")
    elif cmd == "P 7":
        continue
    elif cmd == "P 6":
        sys.exit(1)
    elif cmd == "N 2":
        print("T 3 0")
    else:
        print("T 2 0")
"""


class NativeEngineTest(unittest.TestCase):
    def setUp(self):
        self.engine = NativeEngine([sys.executable, "-u", "-c", WORKER])
        self.addCleanup(self.engine.close)
        self.cancel = threading.Event()

    def generate(self, ids, **options):
        return self.engine.generate(ids, 2, options, self.cancel)

    def test_greedy(self):
        self.assertEqual(list(self.generate([1], temperature=0, model="Qwen4")), [2, 3])
        self.assertEqual(self.engine.last["generated"], 2)
        self.assertEqual(self.engine.last["finish"], "length")

    def test_invalid_requests(self):
        for ids in ([], [True], [-1], [248320], ["1\nR"]):
            with self.assertRaises(ValueError):
                list(self.generate(ids))
        for options in (dict(temperature=.8), dict(_logprobs=0), dict(_logit_bias={2: 1})):
            with self.assertRaises(ValueError):
                list(self.generate([1], **options))
        with self.assertRaises(KvRoomRefused):
            list(self.generate([1] * 2047))
        self.assertIsNone(self.engine.last)

    def test_cancel_and_recover(self):
        timer = threading.Timer(.1, self.cancel.set)
        timer.start()
        self.addCleanup(timer.cancel)
        self.assertEqual(list(self.generate([7])), [])
        self.assertIsNone(self.engine.last["prompt_ms"])
        self.assertEqual(self.engine.cancelled, 1)
        self.cancel.clear()
        self.assertEqual(list(self.generate([1])), [2, 3])

    def test_recoverable_error(self):
        with self.assertRaises(EngineError):
            list(self.generate([8]))
        self.assertEqual(list(self.generate([1])), [2, 3])

    def test_protocol_error(self):
        with self.assertRaises(EngineDied):
            list(self.generate([9]))
        self.assertFalse(self.engine.alive())

    def test_worker_exit(self):
        with self.assertRaises(EngineDied):
            list(self.generate([6]))
