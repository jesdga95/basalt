"""Unit tests for tools/power_budget/basalt_power_budget.py (hermetic, no root or GPU required)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import basalt_power_budget as pb


class FakeNvml:
    def __init__(self, util: float = 0.0, watts: float = 0.0) -> None:
        self.util = util
        self.watts = watts

    def read(self) -> tuple[float, float]:
        return self.util, self.watts

    def close(self) -> None:
        pass


class PowerBudgetStateMachineTests(unittest.TestCase):
    def test_idle_holds_base_and_resets_streak(self) -> None:
        pl, ema, streak = pb.compute_target_pl(
            5.0, 20.0, 60.0, 5, total_w=108.0, base_pl=26, max_pl=60, gpu_heavy_w=76.0
        )
        self.assertEqual(pl, 26)
        self.assertEqual(streak, 0)
        self.assertGreater(ema, 60.0)

    def test_gpu_heavy_prefill_sheds_cpu_budget_with_floor(self) -> None:
        pl, ema, streak = pb.compute_target_pl(
            98.0, 92.0, 80.0, 4, total_w=108.0, base_pl=26, max_pl=60, min_pl=16, gpu_heavy_w=76.0
        )
        self.assertEqual(streak, 0)
        self.assertGreaterEqual(pl, 16)
        self.assertLessEqual(pl, 26)
        self.assertAlmostEqual(ema, 0.8 * 92.0 + 0.2 * 80.0)

        # Extreme GPU draw clamps cleanly at min_pl.
        pl_min, _, _ = pb.compute_target_pl(
            99.0, 120.0, 120.0, 0, total_w=108.0, base_pl=26, max_pl=60, min_pl=16, gpu_heavy_w=76.0
        )
        self.assertEqual(pl_min, 16)

    def test_decode_hysteresis_and_ramp(self) -> None:
        ema = 76.0
        streak = 0
        # Ticks 1 and 2 stay at base_pl while confirming decode phase.
        for expected_streak in (1, 2):
            pl, ema, streak = pb.compute_target_pl(
                45.0, 48.0, ema, streak, total_w=108.0, base_pl=26, max_pl=60, gpu_heavy_w=76.0
            )
            self.assertEqual(streak, expected_streak)
            self.assertEqual(pl, 26)
        # Tick 3+ shifts unused envelope to CPU, bounded by max_pl.
        pl, ema, streak = pb.compute_target_pl(
            45.0, 48.0, ema, streak, total_w=108.0, base_pl=26, max_pl=60, gpu_heavy_w=76.0
        )
        self.assertEqual(streak, 3)
        self.assertGreater(pl, 26)
        self.assertLessEqual(pl, 60)
        self.assertEqual(pl % 2, 0)


class BackendAndSysfsTests(unittest.TestCase):
    def _make_paths(self, root: Path) -> pb.SystemPaths:
        return pb.SystemPaths(
            proc_dir=root / "proc",
            rapl_pkg=root / "rapl",
            ac_glob=str(root / "ac" / "AC*" / "online"),
            nvme_glob=str(root / "nvme" / "nvme[0-9]*"),
            cpufreq_glob=str(root / "cpufreq" / "cpu[0-9]*" / "cpufreq"),
            state_dir=root / "state",
        )

    def test_rapl_save_apply_restore(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = self._make_paths(Path(td))
            paths.rapl_pkg.mkdir(parents=True)
            c0 = paths.rapl_pkg / "constraint_0_power_limit_uw"
            c1 = paths.rapl_pkg / "constraint_1_power_limit_uw"
            c0.write_text("115000000\n")
            c1.write_text("160000000\n")

            backend = pb.select_cpu_backend("auto", paths)
            self.assertEqual(backend.name, "rapl")
            backend.save_stock(dry_run=False)
            backend.apply(48, 16, 60, dry_run=False)
            self.assertEqual(c0.read_text(), "48000000")
            self.assertEqual(c1.read_text(), "48000000")

            backend.restore(fallback_watts=100, dry_run=False)
            self.assertEqual(c0.read_text(), "115000000")
            self.assertEqual(c1.read_text(), "160000000")

    def test_cpufreq_fallback_and_restore(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = self._make_paths(Path(td))
            cpu0 = Path(td) / "cpufreq" / "cpu0" / "cpufreq"
            cpu0.mkdir(parents=True)
            (cpu0 / "cpuinfo_min_freq").write_text("1000000\n")
            (cpu0 / "cpuinfo_max_freq").write_text("5000000\n")
            (cpu0 / "scaling_max_freq").write_text("4800000\n")

            with mock.patch("shutil.which", return_value=None):
                backend = pb.select_cpu_backend("auto", paths)
            self.assertEqual(backend.name, "cpufreq")
            backend.save_stock(dry_run=False)
            backend.apply(38, 16, 60, dry_run=False)
            self.assertEqual((cpu0 / "scaling_max_freq").read_text(), "3000000")

            backend.restore(fallback_watts=0, dry_run=False)
            self.assertEqual((cpu0 / "scaling_max_freq").read_text(), "4800000")

    def test_ryzenadj_backend_invokes_cli(self) -> None:
        backend = pb.RyzenAdjBackend("ryzenadj")
        with mock.patch("subprocess.run") as run_mock:
            backend.apply(45, 16, 60, dry_run=False)
            run_mock.assert_called_once_with(
                ["ryzenadj", "--stapm-limit=45000", "--fast-limit=45000", "--slow-limit=45000"],
                stdout=pb.subprocess.DEVNULL,
                stderr=pb.subprocess.DEVNULL,
                timeout=3.0,
            )
            run_mock.reset_mock()
            backend.restore(80, dry_run=False)
            run_mock.assert_called_once_with(
                ["ryzenadj", "--stapm-limit=80000", "--fast-limit=80000", "--slow-limit=80000"],
                stdout=pb.subprocess.DEVNULL,
                stderr=pb.subprocess.DEVNULL,
                timeout=3.0,
            )

    def test_auto_falls_back_to_none(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = self._make_paths(Path(td))
            with mock.patch("shutil.which", return_value=None):
                backend = pb.select_cpu_backend("auto", paths)
            self.assertEqual(backend.name, "none")

    def test_proc_detection_and_ac_online(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = self._make_paths(Path(td))
            p1 = paths.proc_dir / "101"
            p1.mkdir(parents=True)
            (p1 / "comm").write_text("basalt\n")
            (p1 / "cmdline").write_bytes(b"basalt\x00--help\x00")
            self.assertIsNone(pb._detect_basalt_cmdline(paths))

            p2 = paths.proc_dir / "102"
            p2.mkdir(parents=True)
            (p2 / "comm").write_text("basalt\n")
            (p2 / "cmdline").write_bytes(b"basalt\x00--model\x00DeepSeek.basalt\x00")
            self.assertIn("DeepSeek.basalt", pb._detect_basalt_cmdline(paths) or "")

            # No AC files -> desktop default True.
            self.assertTrue(pb._ac_online(paths))
            ac0 = Path(td) / "ac" / "AC0"
            ac0.mkdir(parents=True)
            (ac0 / "online").write_text("0\n")
            self.assertFalse(pb._ac_online(paths))
            (ac0 / "online").write_text("1\n")
            self.assertTrue(pb._ac_online(paths))

    def test_nvme_apst_save_and_restore(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = self._make_paths(Path(td))
            pwr = Path(td) / "nvme" / "nvme0" / "power"
            pwr.mkdir(parents=True)
            (pwr / "pm_qos_latency_tolerance_us").write_text("25000\n")
            (pwr / "control").write_text("auto\n")

            pb._set_nvme_apst(False, dry_run=False, paths=paths)
            self.assertEqual((pwr / "pm_qos_latency_tolerance_us").read_text(), "0")
            self.assertEqual((pwr / "control").read_text(), "on")

            pb._set_nvme_apst(True, dry_run=False, paths=paths)
            self.assertEqual((pwr / "pm_qos_latency_tolerance_us").read_text(), "25000")
            self.assertEqual((pwr / "control").read_text(), "auto")

    def test_config_override_and_gpu_clock_zero_normalization(self) -> None:
        default = {"total_watts": 108.0, "base_cpu_watts": 26, "max_cpu_watts": 60, "gpu_clock_mhz": 1800}
        overrides = {"DeepSeek": {"base_cpu_watts": 36, "gpu_clock_mhz": 0}}
        sel = pb._select_budget("basalt --model DeepSeek.basalt", default, overrides)
        self.assertEqual(sel["base_cpu_watts"], 36)
        self.assertIsNone(sel["gpu_clock_mhz"])

    def test_cli_validation_and_dry_run_once(self) -> None:
        with self.assertRaises(SystemExit):
            pb.parse_args(["--base-cpu-watts", "70", "--max-cpu-watts", "60"])
        with self.assertRaises(SystemExit):
            pb.parse_args(["--total-watts", "0"])

        with tempfile.TemporaryDirectory() as td:
            paths = self._make_paths(Path(td))
            cfg_path = Path(td) / "cfg.json"
            cfg_path.write_text(json.dumps({"default": {"total_watts": 110.0}}))
            rc = pb.main(
                ["--config", str(cfg_path), "--cpu-backend", "none", "--dry-run", "--once"],
                paths=paths,
                nvml_reader=FakeNvml(util=42.0, watts=55.0),
            )
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
