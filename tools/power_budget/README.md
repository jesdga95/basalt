# Shared-TDP CPU/GPU Power Budget Companion (Opt-in RFC)

`basalt_power_budget.py` is a **strictly opt-in**, standalone Linux companion script for **shared-TDP systems** (mobile workstations, gaming laptops, and compact desktops where a CPU and discrete NVIDIA GPU share a fixed combined thermal/power envelope).

`basalt` and `basalt-serve` never invoke or depend on this script automatically. Nothing changes on systems that do not run it.

## Why this architecture works across shared-TDP hardware

During hybrid CPU+GPU MoE inference on any shared-TDP chassis (Intel or AMD):

1. **GPU-heavy prefill bursts** colliding with an uncapped CPU power limit can trip the embedded controller's combined power/thermal throttle, collapsing CPU clocks to low-hundred-MHz floors for seconds at a time.
2. **CPU-expert-bound decode phases** draw lower GPU power, leaving tens of watts of combined thermal headroom unused if the CPU stays pinned at a conservative static cap.

Instead of hardcoding vendor-specific firmware tables or platform quirks, `basalt_power_budget.py` runs a 4 Hz closed-loop controller whenever a `basalt` process is active on AC power:

- **Sensing:** reads live GPU utilization and power draw via NVML (`libnvidia-ml.so.1`, falling back to `nvidia-smi`).
- **Control law:** maintains `gpu_watts + cpu_budget <= total_watts` using an asymmetric EMA and a 3-tick (0.75 s) hysteresis window:
  - *Idle (`gpu_util < 15%`):* holds CPU at `--base-cpu-watts`.
  - *GPU-heavy prefill (`gpu_w >= --gpu-heavy-watts`):* sheds CPU budget to `clamp((total_watts - 4) - gpu_w_ema, min_cpu_watts, base_cpu_watts)` so prefill bursts avoid combined-TDP throttling.
  - *CPU-expert decode (`gpu_util >= 15%` and `gpu_w < --gpu-heavy-watts` for 3 ticks):* shifts unused headroom to the CPU up to `--max-cpu-watts`.
- **Portable CPU actuation (`--cpu-backend auto|rapl|ryzenadj|cpufreq|none`):**
  - `rapl`: Linux `powercap` (`intel-rapl:0`), works on Intel and RAPL-capable AMD systems.
  - `ryzenadj`: AMD Ryzen mobile/APU STAPM/fast/slow limits when `ryzenadj` is installed.
  - `cpufreq`: universal Linux `scaling_max_freq` proportional scaling fallback for any Intel or AMD CPU.
  - `none`: disable CPU actuation (use only GPU clock cap / NVMe APST guard / PPD lift).
- **Safe stock restore:** saves stock RAPL limits, `scaling_max_freq`, NVMe APST settings, and `power-profiles-daemon` state before modifying anything, and restores them on idle holdover, battery unplug, `SIGTERM`/`SIGINT`, or `--restore`.

## Quick start

Inspect detected backend and sensor readings without writing any hardware knobs:

```bash
python3 tools/power_budget/basalt_power_budget.py --dry-run --once
```

Run interactively (requires root for RAPL, `ryzenadj`, `cpufreq`, `nvidia-smi -lgc`, or NVMe `pm_qos`):

```bash
sudo python3 tools/power_budget/basalt_power_budget.py \
  --total-watts 108 --base-cpu-watts 26 --max-cpu-watts 60 --gpu-clock-mhz 1800
```

Restore stock defaults immediately if a previous run was killed abruptly:

```bash
sudo python3 tools/power_budget/basalt_power_budget.py --restore
```

## Optional per-model JSON config

Pass `--config budget.json` to tune envelopes per model substring matched against the running `basalt` command line:

```json
{
  "default": {
    "total_watts": 108.0,
    "base_cpu_watts": 26,
    "max_cpu_watts": 60,
    "gpu_heavy_watts": 76.0,
    "gpu_clock_mhz": 1800
  },
  "models": {
    "DeepSeek-V4.1": {
      "total_watts": 110.0,
      "base_cpu_watts": 36,
      "max_cpu_watts": 68,
      "gpu_clock_mhz": 1500
    }
  }
}
```

## Tests

```bash
pytest tools/power_budget/test_power_budget.py -v
```
