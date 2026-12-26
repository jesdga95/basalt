#!/usr/bin/env python3
"""Opt-in Linux shared-TDP CPU/GPU power budget companion for hybrid Basalt inference.

Many mobile workstations and compact systems share a fixed thermal/power envelope
between CPU and dGPU (e.g. ~105-140 W combined). During hybrid MoE inference:
- GPU-heavy prefill bursts colliding with an uncapped CPU power limit can trip the
  embedded controller's combined thermal/power throttle, collapsing CPU clocks.
- CPU-expert-bound decode phases draw lower GPU power, leaving thermal headroom
  that can be shifted back to the CPU for substantially higher decode throughput.

This strictly opt-in companion polls NVML GPU utilization & power draw while a
`basalt` process is active on AC power, dynamically adjusts CPU power/frequency
within a user-configured `[base_cpu_watts, max_cpu_watts]` range so
`gpu_watts + cpu_budget <= total_watts`, optionally caps GPU boost clocks, and
optionally toggles NVMe `power/pm_qos_latency_tolerance_us` to avoid deep-sleep
APST I/O stalls during SSD-spilled expert reads. All stock settings are saved
before modification and restored on idle, battery switch, exit, or `--restore`.

Supported CPU backends (`--cpu-backend auto|rapl|ryzenadj|cpufreq|none`):
- `rapl`: Linux `powercap` (`intel-rapl:0`, supported on Intel and RAPL-capable AMD)
- `ryzenadj`: AMD Ryzen mobile/APU STAPM/fast/slow limits via `ryzenadj`
- `cpufreq`: universal Linux `scaling_max_freq` fallback for any Intel/AMD CPU
- `none`: disable CPU actuation (GPU clock cap / NVMe APST / PPD only)
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

VALID_PPD = {"performance", "balanced", "power-saver"}
CPU_BACKENDS = ("auto", "rapl", "ryzenadj", "cpufreq", "none")

STOP = False


@dataclass(frozen=True)
class SystemPaths:
    proc_dir: Path = Path("/proc")
    rapl_pkg: Path = Path("/sys/class/powercap/intel-rapl:0")
    ac_glob: str = "/sys/class/power_supply/AC*/online"
    nvme_glob: str = "/sys/class/nvme/nvme[0-9]*"
    cpufreq_glob: str = "/sys/devices/system/cpu/cpu[0-9]*/cpufreq"
    state_dir: Path = Path("/run/basalt-power-budget")

    @property
    def saved_ppd_file(self) -> Path:
        return self.state_dir / "saved_ppd"

    @property
    def apst_backup_dir(self) -> Path:
        return self.state_dir / "apst"

    @property
    def rapl_backup_dir(self) -> Path:
        return self.state_dir / "rapl"

    @property
    def cpufreq_backup_dir(self) -> Path:
        return self.state_dir / "cpufreq"


def _handle_sig(_signum: int, _frame: object) -> None:
    global STOP
    STOP = True


def _rd(path: str | Path, default: str = "") -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


def _wr(path: str | Path, val: str, dry_run: bool) -> None:
    if dry_run:
        return
    try:
        Path(path).write_text(str(val))
    except OSError:
        pass


def _ac_online(paths: SystemPaths = SystemPaths()) -> bool:
    ac_paths = sorted(glob.glob(paths.ac_glob))
    if not ac_paths:
        return True
    return any(_rd(p, "0") == "1" for p in ac_paths)


def _get_ppd() -> str | None:
    try:
        out = subprocess.check_output(["powerprofilesctl", "get"], text=True, timeout=2.0).strip()
        return out if out in VALID_PPD else None
    except Exception:
        return None


def _set_ppd(profile: str | None, dry_run: bool) -> None:
    if dry_run or profile not in VALID_PPD:
        return
    try:
        subprocess.run(
            ["powerprofilesctl", "set", profile],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        )
    except Exception:
        pass


def _set_gpu_cap(mhz: int | None, gpu_index: int, dry_run: bool) -> None:
    if dry_run:
        return
    cmd = ["nvidia-smi", "-i", str(gpu_index), "-rgc"] if mhz is None else [
        "nvidia-smi", "-i", str(gpu_index), "-lgc", f"210,{int(mhz)}"
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3.0)
    except Exception:
        pass


class CpuPowerBackend:
    """Abstract CPU power/frequency actuation backend."""

    name: str = "none"

    def save_stock(self, dry_run: bool) -> None:
        pass

    def apply(self, target_w: int, min_w: int, max_w: int, dry_run: bool) -> None:
        pass

    def restore(self, fallback_watts: int, dry_run: bool) -> None:
        pass


class RaplBackend(CpuPowerBackend):
    name = "rapl"
    CONSTRAINTS = ("constraint_0_power_limit_uw", "constraint_1_power_limit_uw")

    def __init__(self, paths: SystemPaths) -> None:
        self.paths = paths

    def save_stock(self, dry_run: bool) -> None:
        if dry_run:
            return
        try:
            self.paths.rapl_backup_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return
        for cname in self.CONSTRAINTS:
            src = self.paths.rapl_pkg / cname
            bak = self.paths.rapl_backup_dir / cname
            if src.exists() and not bak.exists():
                cur = _rd(src)
                if cur.isdigit():
                    _wr(bak, cur, dry_run=False)

    def apply(self, target_w: int, min_w: int, max_w: int, dry_run: bool) -> None:
        uw = str(int(target_w * 1_000_000))
        for cname in self.CONSTRAINTS:
            p = self.paths.rapl_pkg / cname
            if p.exists() and _rd(p) != uw:
                _wr(p, uw, dry_run)

    def restore(self, fallback_watts: int, dry_run: bool) -> None:
        restored_any = False
        for cname in self.CONSTRAINTS:
            p = self.paths.rapl_pkg / cname
            bak = self.paths.rapl_backup_dir / cname
            if bak.exists():
                val = _rd(bak)
                if p.exists() and val.isdigit():
                    _wr(p, val, dry_run)
                    restored_any = True
                if not dry_run:
                    bak.unlink(missing_ok=True)
        if not restored_any and fallback_watts > 0:
            self.apply(fallback_watts, fallback_watts, fallback_watts, dry_run)


class RyzenAdjBackend(CpuPowerBackend):
    name = "ryzenadj"

    def __init__(self, binary: str = "ryzenadj") -> None:
        self.binary = binary

    def _run_mw(self, mw: int, dry_run: bool) -> None:
        if dry_run:
            return
        try:
            subprocess.run(
                [self.binary, f"--stapm-limit={mw}", f"--fast-limit={mw}", f"--slow-limit={mw}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
        except Exception:
            pass

    def apply(self, target_w: int, min_w: int, max_w: int, dry_run: bool) -> None:
        self._run_mw(int(target_w * 1000), dry_run)

    def restore(self, fallback_watts: int, dry_run: bool) -> None:
        if fallback_watts > 0:
            self._run_mw(int(fallback_watts * 1000), dry_run)


class CpufreqBackend(CpuPowerBackend):
    """Universal Linux fallback scaling `scaling_max_freq` proportionally to target CPU watts."""

    name = "cpufreq"

    def __init__(self, paths: SystemPaths) -> None:
        self.paths = paths

    def _cpu_dirs(self) -> list[Path]:
        return [Path(p) for p in sorted(glob.glob(self.paths.cpufreq_glob))]

    def save_stock(self, dry_run: bool) -> None:
        if dry_run:
            return
        try:
            self.paths.cpufreq_backup_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return
        for d in self._cpu_dirs():
            cpu_name = d.parent.name
            src = d / "scaling_max_freq"
            bak = self.paths.cpufreq_backup_dir / f"{cpu_name}.max"
            if src.exists() and not bak.exists():
                cur = _rd(src)
                if cur.isdigit():
                    _wr(bak, cur, dry_run=False)

    def apply(self, target_w: int, min_w: int, max_w: int, dry_run: bool) -> None:
        frac = 1.0 if max_w <= min_w else max(0.0, min(1.0, (target_w - min_w) / float(max_w - min_w)))
        for d in self._cpu_dirs():
            lo_s = _rd(d / "cpuinfo_min_freq")
            hi_s = _rd(d / "cpuinfo_max_freq")
            dst = d / "scaling_max_freq"
            if not (lo_s.isdigit() and hi_s.isdigit() and dst.exists()):
                continue
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                continue
            khz = str(int(round(lo + frac * (hi - lo))))
            if _rd(dst) != khz:
                _wr(dst, khz, dry_run)

    def restore(self, fallback_watts: int, dry_run: bool) -> None:
        for d in self._cpu_dirs():
            cpu_name = d.parent.name
            dst = d / "scaling_max_freq"
            bak = self.paths.cpufreq_backup_dir / f"{cpu_name}.max"
            if bak.exists():
                val = _rd(bak)
                if dst.exists() and val.isdigit():
                    _wr(dst, val, dry_run)
                if not dry_run:
                    bak.unlink(missing_ok=True)
            else:
                hi_s = _rd(d / "cpuinfo_max_freq")
                if dst.exists() and hi_s.isdigit() and _rd(dst) != hi_s:
                    _wr(dst, hi_s, dry_run)


def select_cpu_backend(kind: str, paths: SystemPaths = SystemPaths()) -> CpuPowerBackend:
    if kind == "none":
        return CpuPowerBackend()
    if kind == "rapl":
        return RaplBackend(paths)
    if kind == "ryzenadj":
        return RyzenAdjBackend()
    if kind == "cpufreq":
        return CpufreqBackend(paths)
    if (paths.rapl_pkg / "constraint_0_power_limit_uw").exists():
        return RaplBackend(paths)
    if shutil.which("ryzenadj"):
        return RyzenAdjBackend()
    if any((Path(p) / "scaling_max_freq").exists() for p in glob.glob(paths.cpufreq_glob)):
        return CpufreqBackend(paths)
    return CpuPowerBackend()


class NvmlReader:
    def __init__(self, gpu_index: int = 0) -> None:
        self.gpu_index = gpu_index
        self.lib = None
        self.handle = None
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2() == 0:
                h = ctypes.c_void_p()
                if lib.nvmlDeviceGetHandleByIndex_v2(gpu_index, ctypes.byref(h)) == 0:
                    self.lib = lib
                    self.handle = h
                else:
                    try:
                        lib.nvmlShutdown()
                    except Exception:
                        pass
        except Exception:
            self.lib = None

    def read(self) -> tuple[float, float]:
        if self.lib is not None:
            try:
                pwr = ctypes.c_uint()

                class _Util(ctypes.Structure):
                    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

                u = _Util()
                r1 = self.lib.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(pwr))
                r2 = self.lib.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(u))
                if r1 == 0 and r2 == 0:
                    return float(u.gpu), float(pwr.value) / 1000.0
            except Exception:
                pass
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi", "-i", str(self.gpu_index),
                    "--query-gpu=utilization.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=2.0,
            ).strip()
            parts = [x.strip() for x in out.split(",")]
            return float(parts[0]), float(parts[1])
        except Exception:
            return 0.0, 0.0

    def close(self) -> None:
        if self.lib is not None:
            try:
                self.lib.nvmlShutdown()
            except Exception:
                pass
            self.lib = None


def _set_nvme_apst(enable: bool, dry_run: bool, paths: SystemPaths = SystemPaths()) -> None:
    if dry_run:
        return
    try:
        paths.apst_backup_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    for d in sorted(glob.glob(paths.nvme_glob)):
        name = os.path.basename(d)
        qos_path = Path(d) / "power" / "pm_qos_latency_tolerance_us"
        ctl_path = Path(d) / "power" / "control"
        bak_qos = paths.apst_backup_dir / f"{name}.qos"
        bak_ctl = paths.apst_backup_dir / f"{name}.ctl"
        try:
            if not enable:
                if not bak_qos.exists() and qos_path.exists():
                    cur = _rd(qos_path)
                    if cur:
                        bak_qos.write_text(cur)
                if not bak_ctl.exists() and ctl_path.exists():
                    cur = _rd(ctl_path)
                    if cur:
                        bak_ctl.write_text(cur)
                _wr(qos_path, "0", dry_run)
                _wr(ctl_path, "on", dry_run)
            else:
                if bak_qos.exists():
                    _wr(qos_path, bak_qos.read_text().strip(), dry_run)
                    bak_qos.unlink(missing_ok=True)
                if bak_ctl.exists():
                    _wr(ctl_path, bak_ctl.read_text().strip(), dry_run)
                    bak_ctl.unlink(missing_ok=True)
        except OSError:
            continue


def _detect_basalt_cmdline(paths: SystemPaths = SystemPaths()) -> str | None:
    if not paths.proc_dir.exists():
        return None
    with os.scandir(paths.proc_dir) as entries:
        for entry in entries:
            if not entry.name.isdigit():
                continue
            try:
                comm = Path(entry.path, "comm").read_text().strip()
                if comm != "basalt":
                    continue
                cmd = Path(entry.path, "cmdline").read_bytes().decode("utf-8", errors="replace")
                if "--model" in cmd or "--serve" in cmd:
                    return cmd
            except OSError:
                continue
    return None


def _normalize_budget(cfg: dict) -> dict:
    out = dict(cfg)
    raw_clk = out.get("gpu_clock_mhz")
    out["gpu_clock_mhz"] = int(raw_clk) if raw_clk else None
    return out


def _select_budget(cmd: str, default_cfg: dict, overrides: dict[str, dict]) -> dict:
    for needle, cfg in overrides.items():
        if needle and needle in cmd:
            merged = dict(default_cfg)
            merged.update(cfg)
            return _normalize_budget(merged)
    return _normalize_budget(default_cfg)


def _restore_stock(
    args: argparse.Namespace,
    backend: CpuPowerBackend,
    paths: SystemPaths = SystemPaths(),
    saved_ppd: str | None = None,
    force_all: bool = False,
) -> None:
    if saved_ppd is None and paths.saved_ppd_file.exists():
        saved_ppd = _rd(paths.saved_ppd_file)
    _set_gpu_cap(None, args.gpu, args.dry_run)
    backend.restore(args.restore_cpu_watts, args.dry_run)
    if args.guard_nvme_apst or (force_all and paths.apst_backup_dir.exists()):
        _set_nvme_apst(True, args.dry_run, paths)
    if (args.lift_ppd or force_all) and saved_ppd in VALID_PPD:
        _set_ppd(saved_ppd, args.dry_run)
    if not args.dry_run and (args.lift_ppd or force_all):
        paths.saved_ppd_file.unlink(missing_ok=True)


def compute_target_pl(
    gpu_util: float,
    gpu_w: float,
    gpu_w_ema: float,
    low_gpu_streak: int,
    *,
    total_w: float,
    base_pl: int,
    max_pl: int,
    min_pl: int = 16,
    gpu_heavy_w: float = 76.0,
) -> tuple[int, float, int]:
    """Closed-loop bidirectional shared-TDP target CPU power budget (watts)."""
    if gpu_util < 15.0:
        next_ema = 0.2 * max(gpu_w, gpu_heavy_w - 1.0) + 0.8 * gpu_w_ema
        return base_pl, next_ema, 0
    if gpu_w >= gpu_heavy_w:
        next_ema = 0.8 * gpu_w + 0.2 * gpu_w_ema
        raw_pl = (total_w - 4.0) - next_ema
        dyn_pl = int(max(min_pl, min(base_pl, round(raw_pl / 2.0) * 2)))
        return dyn_pl, next_ema, 0
    streak = low_gpu_streak + 1
    alpha = 0.7 if gpu_w > gpu_w_ema else 0.35
    next_ema = alpha * gpu_w + (1.0 - alpha) * gpu_w_ema
    if streak < 3:
        return base_pl, next_ema, streak
    raw_pl = total_w - next_ema
    dyn_pl = int(max(base_pl, min(max_pl, round(raw_pl / 2.0) * 2)))
    return dyn_pl, next_ema, streak


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Opt-in shared-TDP CPU/GPU power budget companion for Basalt.")
    ap.add_argument("--config", type=str, default="", help="Optional JSON file with default and per-model budgets")
    ap.add_argument("--cpu-backend", choices=CPU_BACKENDS, default="auto", help="CPU power backend (default: auto)")
    ap.add_argument("--gpu", type=int, default=0, help="NVML GPU index (default: 0)")
    ap.add_argument("--total-watts", type=float, default=108.0, help="Combined CPU+GPU target envelope in watts")
    ap.add_argument("--min-cpu-watts", type=int, default=16, help="Minimum CPU budget during heavy GPU prefill")
    ap.add_argument("--base-cpu-watts", type=int, default=26, help="Baseline CPU budget during idle/GPU-heavy phases")
    ap.add_argument("--max-cpu-watts", type=int, default=60, help="Maximum CPU budget during CPU-expert-heavy decode")
    ap.add_argument("--gpu-heavy-watts", type=float, default=76.0, help="GPU power threshold separating GPU-heavy vs CPU-bound phases")
    ap.add_argument("--gpu-clock-mhz", type=int, default=0, help="Optional max GPU clock lock in MHz while active (0 = unlocked)")
    ap.add_argument("--restore-cpu-watts", type=int, default=0, help="Fallback CPU watts on restore if stock value was not saved (0 = saved stock only)")
    ap.add_argument("--holdover-seconds", type=float, default=12.0, help="Idle holdover before restoring stock defaults")
    ap.add_argument("--guard-nvme-apst", action="store_true", help="Disable NVMe APST deep sleep via pm_qos while active")
    ap.add_argument("--lift-ppd", action="store_true", help="Switch power-profiles-daemon to performance while active on AC")
    ap.add_argument("--dry-run", action="store_true", help="Log computed decisions without writing sysfs or calling external tools")
    ap.add_argument("--once", action="store_true", help="Run a single poll iteration and exit (useful for testing)")
    ap.add_argument("--restore", action="store_true", help="Restore stock defaults and exit")
    args = ap.parse_args(argv)
    if args.gpu < 0:
        ap.error("--gpu must be >= 0")
    if args.total_watts <= 0 or args.gpu_heavy_watts <= 0:
        ap.error("--total-watts and --gpu-heavy-watts must be > 0")
    if args.min_cpu_watts <= 0 or args.base_cpu_watts < args.min_cpu_watts or args.max_cpu_watts < args.base_cpu_watts:
        ap.error("require 0 < --min-cpu-watts <= --base-cpu-watts <= --max-cpu-watts")
    if args.holdover_seconds < 0:
        ap.error("--holdover-seconds must be >= 0")
    return args


def main(
    argv: list[str] | None = None,
    *,
    paths: SystemPaths = SystemPaths(),
    nvml_reader: NvmlReader | None = None,
) -> int:
    global STOP
    STOP = False
    args = parse_args(sys.argv[1:] if argv is None else argv)
    backend = select_cpu_backend(args.cpu_backend, paths)
    if args.restore:
        _restore_stock(args, backend, paths, force_all=True)
        return 0

    default_cfg = {
        "total_watts": args.total_watts,
        "min_cpu_watts": args.min_cpu_watts,
        "base_cpu_watts": args.base_cpu_watts,
        "max_cpu_watts": args.max_cpu_watts,
        "gpu_heavy_watts": args.gpu_heavy_watts,
        "gpu_clock_mhz": args.gpu_clock_mhz or None,
    }
    overrides: dict[str, dict] = {}
    if args.config:
        raw = json.loads(Path(args.config).read_text())
        if isinstance(raw.get("default"), dict):
            default_cfg.update(raw["default"])
        if isinstance(raw.get("models"), dict):
            overrides = raw["models"]
    default_cfg = _normalize_budget(default_cfg)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    nvml = nvml_reader if nvml_reader is not None else NvmlReader(args.gpu)
    owns_nvml = nvml_reader is None

    active = False
    active_lgc: int | None = None
    active_pl: int | None = None
    saved_ppd: str | None = None
    last_busy_t = -float("inf")
    gpu_w_ema = float(default_cfg["gpu_heavy_watts"])
    low_gpu_streak = 0

    print(
        f"basalt_power_budget started (backend={backend.name}, dry_run={args.dry_run}, "
        f"total={default_cfg['total_watts']}W, cpu=[{default_cfg['base_cpu_watts']}W..{default_cfg['max_cpu_watts']}W])",
        flush=True,
    )
    try:
        while not STOP:
            cmd = _detect_basalt_cmdline(paths)
            now = time.monotonic()
            gpu_util, gpu_w = nvml.read() if (cmd is not None or args.once) else (0.0, 0.0)
            if cmd is not None and (gpu_util >= 3.0 or gpu_w >= 20.0):
                last_busy_t = now

            want_active = _ac_online(paths) and (cmd is not None) and ((now - last_busy_t) <= args.holdover_seconds)
            if want_active:
                cfg = _select_budget(cmd, default_cfg, overrides)
                if not active:
                    active = True
                    backend.save_stock(args.dry_run)
                    if args.lift_ppd:
                        if paths.saved_ppd_file.exists():
                            saved_ppd = _rd(paths.saved_ppd_file)
                        else:
                            saved_ppd = _get_ppd()
                            if saved_ppd and not args.dry_run:
                                paths.state_dir.mkdir(parents=True, exist_ok=True)
                                _wr(paths.saved_ppd_file, saved_ppd, False)
                        _set_ppd("performance", args.dry_run)
                    if args.guard_nvme_apst:
                        _set_nvme_apst(False, args.dry_run, paths)
                    gpu_w_ema = max(gpu_w, float(cfg["gpu_heavy_watts"]))
                    low_gpu_streak = 0
                if cfg["gpu_clock_mhz"] != active_lgc:
                    _set_gpu_cap(cfg["gpu_clock_mhz"], args.gpu, args.dry_run)
                    active_lgc = cfg["gpu_clock_mhz"]
                dyn_pl, gpu_w_ema, low_gpu_streak = compute_target_pl(
                    gpu_util,
                    gpu_w,
                    gpu_w_ema,
                    low_gpu_streak,
                    total_w=float(cfg["total_watts"]),
                    base_pl=int(cfg["base_cpu_watts"]),
                    max_pl=int(cfg["max_cpu_watts"]),
                    min_pl=int(cfg["min_cpu_watts"]),
                    gpu_heavy_w=float(cfg["gpu_heavy_watts"]),
                )
                if dyn_pl != active_pl:
                    backend.apply(dyn_pl, int(cfg["min_cpu_watts"]), int(cfg["max_cpu_watts"]), args.dry_run)
                    if active_pl is None or abs(dyn_pl - active_pl) >= 8:
                        print(
                            f"rebalance backend={backend.name} util={gpu_util:.0f}% gpu={gpu_w_ema:.1f}W -> cpu={dyn_pl}W",
                            flush=True,
                        )
                    active_pl = dyn_pl
            elif active:
                _restore_stock(args, backend, paths, saved_ppd)
                print("idle -> restored stock defaults", flush=True)
                active = False
                active_lgc = None
                active_pl = None
                saved_ppd = None

            if args.once:
                print(
                    f"once: backend={backend.name} basalt_running={cmd is not None} ac={_ac_online(paths)} "
                    f"gpu_util={gpu_util:.0f}% gpu_w={gpu_w:.1f}W",
                    flush=True,
                )
                break
            time.sleep(0.25 if want_active else (1.0 if cmd is not None else 2.5))
    finally:
        if active:
            _restore_stock(args, backend, paths, saved_ppd)
        if owns_nvml:
            nvml.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
