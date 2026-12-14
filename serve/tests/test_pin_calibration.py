"""Calibration lifecycle without loading a model or exhausting host memory."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from serve.engine import pin_calibration as pin
from serve.engine.errors import EngineStartError


class PinCalibration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = str(Path(tmp.name) / "engine.log")
        self.path = Path(tmp.name) / "engine.pin.json"
        self.key = ("system", 96 * pin.GIB)
        self.launch = Mock()
        self.measure = Mock(return_value=35 * pin.GIB)
        self.identity = Mock(return_value=self.key)
        for name in ("identity", "measure"):
            replacement = patch.object(pin, name, getattr(self, name))
            replacement.start()
            self.addCleanup(replacement.stop)

    def start(self, reuse=False):
        pin.calibrated_start("basalt", [pin.REUSE, "true"] if reuse else [], None, None,
                             self.log, 15, self.launch)

    def test_default_measures_every_launch(self):
        self.start()
        self.start()
        self.assertEqual(self.measure.call_count, 2)
        self.assertEqual(pin.read_peak(self.path, self.key), 35 * pin.GIB)

    def test_reuse_and_change(self):
        self.start()
        self.start(True)
        self.assertEqual(self.measure.call_count, 1)
        self.launch.assert_called_with([pin.INTERNAL, str(35 * pin.GIB)])
        self.identity.return_value = ("changed", 96 * pin.GIB)
        self.start(True)
        self.assertEqual(self.measure.call_count, 2)

    def test_corrupt_or_unverifiable(self):
        self.path.write_text("invalid")
        self.start(True)
        self.identity.return_value = None
        self.start(True)
        self.assertEqual(self.measure.call_count, 2)
        self.assertFalse(self.path.exists())

    def test_failed_mapping_remeasures_before_retry(self):
        self.start()
        self.launch.side_effect = [EngineStartError("cannot map the expert rows"), None]
        self.measure.return_value = 30 * pin.GIB
        self.start(True)
        self.assertEqual(self.measure.call_count, 2)
        self.assertEqual(pin.read_peak(self.path, self.key), 30 * pin.GIB)
        self.launch.assert_called_with([pin.INTERNAL, str(30 * pin.GIB)])

    def test_persistent_oom_stops(self):
        self.launch.side_effect = EngineStartError("out of memory")
        with self.assertRaises(EngineStartError):
            self.start()
        self.assertEqual(self.launch.call_count, 2)
        self.assertFalse(self.path.exists())

    def test_no_retry_for_unrelated_error(self):
        self.launch.side_effect = EngineStartError("invalid option")
        with self.assertRaises(EngineStartError):
            self.start()
        self.assertEqual(self.launch.call_count, 1)
        self.assertFalse(self.path.exists())

    def test_probe_failure_never_launches(self):
        self.measure.side_effect = EngineStartError("driver failure")
        with self.assertRaises(EngineStartError):
            self.start()
        self.launch.assert_not_called()

    def test_scope(self):
        cfg = {"arch": "hy4flash", "args": []}
        with patch.object(pin.lifeline, "WINDOWS", True):
            self.assertTrue(pin.supported(cfg, {pin.REUSE}))
            self.assertFalse(pin.supported(cfg, set()))
            self.assertFalse(pin.supported(dict(cfg, arch="qwen4exp"), {pin.REUSE}))
            self.assertFalse(pin.supported(dict(cfg, args=["--gpu-mode", "split"]), {pin.REUSE}))
        with patch.object(pin.lifeline, "WINDOWS", False):
            self.assertFalse(pin.supported(cfg, {pin.REUSE}))
