"""Calibration lifecycle without loading a model or exhausting host memory."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from serve.engine import pin_calibration as pin
from serve.engine.errors import EngineStartError


class ProbePasses(unittest.TestCase):
    def test_shorter_terminal_update_erases_previous_suffix(self):
        with patch.object(pin.sys, "stdout") as terminal, patch("builtins.print") as output:
            terminal.isatty.return_value = True
            pin.probe_output(["PIN_PROGRESS 20.85 40 1234", "PIN_PROGRESS 21.00 40 1240"])
        first, second = [call.args[0] for call in output.call_args_list[:2]]
        self.assertEqual(len(first), len(second))
        self.assertTrue(second.endswith("(21/40 expert layers)   "))

    def test_fractional_progress_and_retry(self):
        with patch("builtins.print") as output:
            result = pin.probe_output(["PIN_PROGRESS 23.20 41 1234", "PIN_REFINE 23", "PIN_PEAK_BYTES 1234"])
        self.assertEqual(result, ([1234], False, "refine-23"))
        self.assertIn("23.2/41", output.call_args_list[0].args[0])

    def test_bulk_oom_then_refine(self):
        with patch.object(pin, "_measure_pass", side_effect=[
            (0, "probe-small"), (100, "refine-3"), (120, None),
        ]) as child:
            self.assertEqual(pin.measure("basalt", [], None, None, 15, None), 120)
            self.assertEqual([call.args[-1] for call in child.call_args_list],
                             ["probe", "probe-small", "refine-3:100"])

    def test_refine_uses_exact_peak_and_falls_back_if_it_shrank(self):
        with patch.object(pin, "_measure_pass", side_effect=[
            (1234, "refine-23"), (0, "probe-small"), (1190, None),
        ]) as child:
            self.assertEqual(pin.measure("basalt", [], None, None, 15, None), 1190)
            self.assertEqual([call.args[-1] for call in child.call_args_list],
                             ["probe", "refine-23:1234", "refine-0"])

    def test_all_layers_fit_without_refinement(self):
        with patch.object(pin, "_measure_pass", return_value=(100, None)) as child:
            self.assertEqual(pin.measure("basalt", [], None, None, 15, None), 100)
            child.assert_called_once()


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

    def test_calibration_status_and_retry_severity(self):
        self.launch.side_effect = [EngineStartError("out of memory"), None]
        with patch("builtins.print") as output:
            self.start()
        lines = [call.args[0] for call in output.call_args_list]
        self.assertTrue(lines[0].startswith("[server] ram      Measuring pinned expert RAM"))
        self.assertEqual(lines[1], "[server] ram      Measured peak for pinned expert RAM: 35.00 GiB")
        self.assertTrue(lines[2].startswith("[server] warning: Allocation failed"))
        log = Path(self.log).read_text(encoding="utf-8")
        self.assertEqual(log.count("warning:"), 1)
        self.assertIn("basalt memory: Measured peak", log)
        self.assertNotIn("\x1b", log)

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
        plan = {"arch": "example", "mode": "peer"}
        table = {"engine": {"reuse-pin-calibration": {"flag": {"models": ["example"]}}}}
        with patch.object(pin.lifeline, "WINDOWS", True), patch.object(pin.flag_table, "load", return_value=table):
            self.assertTrue(pin.supported(plan, {pin.REUSE}))
            self.assertTrue(pin.supported(dict(plan, mode=""), {pin.REUSE}))
            self.assertFalse(pin.supported(plan, set()))
            self.assertFalse(pin.supported({}, {pin.REUSE}))
            self.assertFalse(pin.supported(dict(plan, arch="other"), {pin.REUSE}))
            self.assertFalse(pin.supported(dict(plan, mode="split"), {pin.REUSE}))
            table["engine"]["reuse-pin-calibration"] = {}
            self.assertTrue(pin.supported(dict(plan, arch="other"), {pin.REUSE}))
        with patch.object(pin.lifeline, "WINDOWS", False):
            self.assertFalse(pin.supported(plan, {pin.REUSE}))
