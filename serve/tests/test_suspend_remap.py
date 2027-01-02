"""Checkpoint restore ABI and UUID remapping without a CUDA context."""
import ctypes
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from serve.engine import suspend
from serve.engine.errors import WakeBlocked
from serve.engine.process_control import EngineControl


class RestoreRemapTest(unittest.TestCase):
    def test_installed_abi(self):
        self.assertEqual(ctypes.sizeof(suspend.CheckpointGpuPair), 32)
        self.assertEqual(ctypes.sizeof(suspend.CheckpointRestoreArgs), 64)
        self.assertEqual(suspend.CheckpointRestoreArgs.reserved1.offset, 56)

    def test_restore_pair_and_failure(self):
        old = 'GPU-00112233-4455-6677-8899-aabbccddeeff'
        new = 'GPU-ffeeddcc-bbaa-9988-7766-554433221100'
        calls = []

        class Driver:
            def cuCheckpointProcessRestore(self, pid, arg):
                args = ctypes.cast(arg, ctypes.POINTER(suspend.CheckpointRestoreArgs)).contents
                calls.append((pid, args.gpuPairsCount,
                              bytes(args.gpuPairs[0].oldUuid.bytes), bytes(args.gpuPairs[0].newUuid.bytes)))
                return self.rc

            def cuCheckpointProcessUnlock(self, *args):
                raise AssertionError('failed restore must remain checkpointed')

        for rc, why in ((2, 'CUresult 2'), (100, 'no CUDA device')):
            with self.subTest(rc=rc):
                driver = Driver()
                driver.rc = rc
                with patch.object(suspend, '_driver', return_value=driver):
                    self.assertIn(why, suspend.resume(123, [(old, new)]))
        self.assertEqual(calls, [(123, 1, bytes.fromhex(old[4:].replace('-', '')),
                                 bytes.fromhex(new[4:].replace('-', '')))] * 2)

    def test_device_remap_preflights_target_and_changes_restart_environment(self):
        engine = EngineControl()
        engine.sleep_lock = threading.Lock()
        engine.parked, engine.asleep = {0: 256}, True
        engine.proc = SimpleNamespace(pid=123)
        engine.spawn = ("basalt", [], "/", None, {"CUDA_VISIBLE_DEVICES": "0"})
        engine._vram_command = Mock(return_value={})
        check = Mock(return_value=None)
        with patch("serve.engine.process_control.vram.gpu_count", return_value=2), \
                patch("serve.engine.process_control.vram.gpu_uuid", side_effect=["old", "new"]), \
                patch("serve.engine.process_control.vram.process_by_gpu", return_value={1: 256}), \
                patch.object(suspend, "resume", return_value=None) as resume:
            engine.wake(vram_check=check, gpu=1)
        check.assert_called_once_with({1: 256})
        resume.assert_called_once_with(123, [("old", "new"), ("new", "old")])
        self.assertEqual(engine.spawn[-1]["CUDA_VISIBLE_DEVICES"], "new")
        self.assertFalse(engine.asleep)

    def test_refused_remap_can_be_retried_on_original_checkpoint(self):
        engine = EngineControl()
        engine.sleep_lock = threading.Lock()
        engine.parked, engine.asleep = {0: 256}, True
        engine.proc = SimpleNamespace(pid=123)
        engine._vram_command = Mock()
        with patch("serve.engine.process_control.vram.gpu_count", return_value=2), \
                patch("serve.engine.process_control.vram.gpu_uuid", side_effect=["old", "new"]), \
                patch.object(suspend, "resume", return_value="driver refusal"), \
                patch.object(suspend, "checkpointed", return_value=True):
            with self.assertRaisesRegex(WakeBlocked, "driver refusal"):
                engine.wake(gpu=1)
        self.assertEqual(engine.parked, {0: 256})
        self.assertTrue(engine.asleep)
        engine._vram_command.assert_not_called()


if __name__ == '__main__':
    unittest.main()
