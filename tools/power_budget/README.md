# Shared-TDP CPU/GPU Power Budget Companion (RFC / Experimental)

`basalt_power_budget.py` is an optional, standalone Linux companion script for **shared-TDP hybrid laptops** (Intel CPU + NVIDIA dGPU sharing a fixed embedded-controller power envelope, typically ~105–140 W combined).

## Why this helps hybrid MoE inference on laptops

When running CPU+GPU MoE models on a shared-TDP laptop:

1. **GPU-heavy prefill bursts (~80–95 W GPU)** colliding with an uncapped CPU package limit (`PL1 = 160 W`) can trip the laptop EC's combined thermal/power limit (`PECI_PL1`), collapsing CPU clocks to ~400–500 MHz for seconds at a time.
2. **CPU-expert-bound decode phases (~35–70 W GPU)** leave 40–70 W of unused thermal headroom on the table if CPU `PL1` stays pinned low.

`basalt_power_budget.py` runs a lightweight 4 Hz closed-loop controller via NVML and Intel RAPL (`intel-rapl:0`) whenever a `basalt` process is active on AC power:

- **Idle / GPU-heavy prefill (`gpu_w >= --gpu-heavy-watts`):** holds CPU `PL1` at or below `--base-cpu-watts` (`total_watts - 4 - gpu_w_ema`) so GPU prefill never triggers EC throttling.
- **CPU-expert-bound decode (`gpu_util >= 15%` and `gpu_w < --gpu-heavy-watts` for >= 0.75 s):** smoothly raises CPU `PL1` to `clamp(total_watts - gpu_w_ema, base_cpu_watts, max_cpu_watts)`.
- **Optional NVMe APST guard (`--guard-nvme-apst`):** sets `power/pm_qos_latency_tolerance_us = 0` while active to prevent deep-sleep APST I/O timeouts during SSD-spilled expert reads, restoring exact saved OEM values on idle or exit.
- **Zero persistence on exit:** restores stock CPU `PL1`, unlocks GPU clocks (`nvidia-smi -rgc`), restores OEM NVMe APST, and restores `power-profiles-daemon` on idle or SIGTERM.

## Quick start

Test without touching system hardware knobs:

```bash
python3 tools/power_budget/basalt_power_budget.py --dry-run --once
```

Run interactively (requires root for RAPL / `nvidia-smi -lgc` / NVMe `pm_qos`):

```bash
sudo python3 tools/power_budget/basalt_power_budget.py \
  --total-watts 108 --base-cpu-watts 26 --max-cpu-watts 60 --gpu-clock-mhz 1800
```

## Example per-model JSON config (ThinkPad P16 Gen 3, Core Ultra 9 285HX + RTX PRO 5000 Blackwell)

On a ThinkPad P16 Gen 3 (~112 W combined EC ceiling), dynamic CPU/GPU power shifting yielded **3.5–4.0x higher long-context decode throughput** on CPU-spilled MoE workloads (Qwen4-35B INT8 KV at 95% context, Qwen 3.8 Flash Next Hybrid, DeepSeek V4.1 Flash Quant/Full) while preventing EC `PECI_PL1` 400 MHz prefill stalls:

```json
{
  "default": {
    "total_watts": 106.0,
    "base_cpu_watts": 26,
    "max_cpu_watts": 56,
    "gpu_clock_mhz": 1800
  },
  "models": {
    "NVIDIA-Qwen4-35B-A3B": {
      "total_watts": 108.0,
      "base_cpu_watts": 26,
      "max_cpu_watts": 60,
      "gpu_clock_mhz": 1800
    },
    "DeepSeek-V4.1-Flash-1214-UD-IQ1_M": {
      "total_watts": 110.0,
      "base_cpu_watts": 36,
      "max_cpu_watts": 68,
      "gpu_clock_mhz": 1500
    },
    "DeepSeek-V4.1-Flash-1214-01": {
      "total_watts": 112.0,
      "base_cpu_watts": 45,
      "max_cpu_watts": 72,
      "gpu_clock_mhz": 1500
    }
  }
}
```
