#!/usr/bin/env python3
"""Opt-in Linux shared-TDP CPU/GPU power budget companion for hybrid Basalt inference.

Many mobile workstations and gaming laptops share a fixed EC thermal/power envelope
between CPU and dGPU (e.g. ~105-140 W combined). During hybrid MoE inference:
- GPU-heavy prefill bursts (~80-95 W GPU) colliding with high CPU PL1 can trip EC
  PECI_PL1 throttling (collapsing CPU clocks to ~400-500 MHz).
- CPU-expert-bound decode phases (~35-70 W GPU) leave unused thermal headroom that
  can be shifted back to Intel RAPL PL1/PL2 for substantially higher decode tok/s.

This optional companion polls NVML GPU utilization & power draw while a `basalt`
process is running on AC power, dynamically adjusts Intel RAPL package power limits
within a user-configured `[base_cpu_watts, max_cpu_watts]` range so
`gpu_watts + cpu_pl1 <= total_watts`, optionally caps GPU boost clocks, and
optionally toggles NVMe `power/pm_qos_latency_tolerance_us` to avoid deep-sleep
APST I/O stalls during SSD-spilled expert reads. All stock settings are restored on
idle or exit.

Requires root (for Intel RAPL sysfs, `nvidia-smi -lgc`, and optional NVMe pm_qos)
unless run with `--dry-run`.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

RAPL_PKG = "/sys/class/powercap/intel-rapl:0"
AC_GLOB = "/sys/class/power_supply/AC*/online"
SAVED_PPD_FILE = "/run/basalt-power-budget.saved_ppd"
APST_BACKUP_DIR = Path("/run/basalt-power-budget.apst")
VALID_PPD = {"performance", "balanced", "power-saver"}

STOP = False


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


def _ac_online() -> bool:
    ac_paths = sorted(glob.glob(AC_GLOB))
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


def _set_rapl(pl_w: int, dry_run: bool) -> None:
    uw = str(int(pl_w * 1_000_000))
    for name in ("constraint_0_power_limit_uw", "constraint_1_power_limit_uw"):
        p = f"{RAPL_PKG}/{name}"
        if os.path.exists(p) and _rd(p) != uw:
            _wr(p, uw, dry_run)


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


def _set_nvme_apst(enable: bool, dry_run: bool) -> None:
    if dry_run:
        return
    APST_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for d in sorted(glob.glob("/sys/class/nvme/nvme[0-9]*")):
        name = os.path.basename(d)
        qos_path = f"{d}/power/pm_qos_latency_tolerance_us"
        ctl_path = f"{d}/power/control"
        bak_qos = APST_BACKUP_DIR / f"{name}.qos"
        bak_ctl = APST_BACKUP_DIR / f"{name}.ctl"
        if not enable:
            if not bak_qos.exists() and os.path.exists(qos_path):
                cur = _rd(qos_path)
                if cur:
                    bak_qos.write_text(cur)
            if not bak_ctl.exists() and os.path.exists(ctl_path):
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


def _detect_basalt_cmdline() -> str | None:
    for entry in os.scandir("/proc"):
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


def _select_budget(cmd: str, default_cfg: dict, overrides: dict[str, dict]) -> dict:
    for needle, cfg in overrides.items():
        if needle and needle in cmd:
            merged = dict(default_cfg)
            merged.update(cfg)
            return merged
    return default_cfg


def _restore_stock(args: argparse.Namespace, saved_ppd: str | None = None) -> None:
    if saved_ppd is None and os.path.exists(SAVED_PPD_FILE):
        saved_ppd = _rd(SAVED_PPD_FILE)
    _set_gpu_cap(None, args.gpu, args.dry_run)
    _set_rapl(args.restore_cpu_watts, args.dry_run)
    if args.guard_nvme_apst:
        _set_nvme_apst(True, args.dry_run)
    if args.lift_ppd and saved_ppd in VALID_PPD:
        _set_ppd(saved_ppd, args.dry_run)
    if not args.dry_run:
        Path(SAVED_PPD_FILE).unlink(missing_ok=True)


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
    """Closed-loop bidirectional shared-TDP target CPU PL1 (watts)."""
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
    ap.add_argument("--gpu", type=int, default=0, help="NVML GPU index (default: 0)")
    ap.add_argument("--total-watts", type=float, default=108.0, help="Combined CPU+GPU target envelope in watts")
    ap.add_argument("--base-cpu-watts", type=int, default=26, help="Baseline CPU PL1 during idle/GPU-heavy phases")
    ap.add_argument("--max-cpu-watts", type=int, default=60, help="Maximum CPU PL1 during CPU-expert-heavy decode")
    ap.add_argument("--gpu-heavy-watts", type=float, default=76.0, help="GPU power threshold separating GPU-heavy vs CPU-bound phases")
    ap.add_argument("--gpu-clock-mhz", type=int, default=0, help="Optional max GPU clock lock in MHz while active (0 = unlocked)")
    ap.add_argument("--restore-cpu-watts", type=int, default=160, help="CPU PL1 restored on idle/exit")
    ap.add_argument("--holdover-seconds", type=float, default=12.0, help="Idle holdover before restoring stock defaults")
    ap.add_argument("--guard-nvme-apst", action="store_true", help="Disable NVMe APST deep sleep via pm_qos while active")
    ap.add_argument("--lift-ppd", action="store_true", help="Switch power-profiles-daemon to performance while active on AC")
    ap.add_argument("--dry-run", action="store_true", help="Log computed decisions without writing sysfs or calling nvidia-smi")
    ap.add_argument("--once", action="store_true", help="Run a single poll iteration and exit (useful for testing)")
    ap.add_argument("--restore", action="store_true", help="Restore stock defaults and exit")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.restore:
        _restore_stock(args)
        return 0

    default_cfg = {
        "total_watts": args.total_watts,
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

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    nvml = NvmlReader(args.gpu)

    active = False
    active_lgc: int | None = None
    active_pl: int | None = None
    saved_ppd: str | None = None
    last_busy_t = 0.0
    gpu_w_ema = default_cfg["gpu_heavy_watts"]
    low_gpu_streak = 0

    print(
        f"basalt_power_budget started (dry_run={args.dry_run}, total={default_cfg['total_watts']}W, "
        f"cpu=[{default_cfg['base_cpu_watts']}W..{default_cfg['max_cpu_watts']}W])",
        flush=True,
    )
    try:
        while not STOP:
            cmd = _detect_basalt_cmdline()
            now = time.monotonic()
            gpu_util, gpu_w = nvml.read() if (cmd is not None or args.once) else (0.0, 0.0)
            if cmd is not None and (gpu_util >= 3.0 or gpu_w >= 20.0):
                last_busy_t = now

            want_active = _ac_online() and (cmd is not None) and ((now - last_busy_t) <= args.holdover_seconds)
            if want_active:
                cfg = _select_budget(cmd, default_cfg, overrides)
                if not active:
                    if args.lift_ppd:
                        saved_ppd = _get_ppd()
                        if saved_ppd:
                            _wr(SAVED_PPD_FILE, saved_ppd, args.dry_run)
                        _set_ppd("performance", args.dry_run)
                    if args.guard_nvme_apst:
                        _set_nvme_apst(False, args.dry_run)
                    gpu_w_ema = max(gpu_w, float(cfg["gpu_heavy_watts"]))
                    low_gpu_streak = 0
                    active = True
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
                    gpu_heavy_w=float(cfg["gpu_heavy_watts"]),
                )
                if dyn_pl != active_pl:
                    _set_rapl(dyn_pl, args.dry_run)
                    if active_pl is None or abs(dyn_pl - active_pl) >= 8:
                        print(
                            f"rebalance util={gpu_util:.0f}% gpu={gpu_w_ema:.1f}W -> cpu_pl1={dyn_pl}W",
                            flush=True,
                        )
                    active_pl = dyn_pl
            elif active:
                _restore_stock(args, saved_ppd)
                print("idle -> restored stock defaults", flush=True)
                active = False
                active_lgc = None
                active_pl = None
                saved_ppd = None

            if args.once:
                print(
                    f"once: basalt_running={cmd is not None} ac={_ac_online()} "
                    f"gpu_util={gpu_util:.0f}% gpu_w={gpu_w:.1f}W",
                    flush=True,
                )
                break
            time.sleep(0.25 if want_active else (1.0 if cmd is not None else 2.5))
    finally:
        if active:
            _restore_stock(args, saved_ppd)
        nvml.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
