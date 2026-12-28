# Shared-TDP mode (`--shared-tdp`)

`--shared-tdp` is an opt-in, CPU-agnostic DeepSeek V4.1 scheduling flag for mobile workstations and laptops where platform firmware shares one combined power budget between the CPU and the discrete GPU. It requires no elevated privileges, no external scripts, and leaves the default path unchanged when omitted.

## Why it exists

During hybrid MoE decode (where hot experts stay in VRAM and cold experts split dynamically between PCIe bus copies to the GPU and CPU expert batches), the default schedule keeps both devices busy at once:

1. The GPU runs a short device-side spin (`wait_word`) on the compute stream while waiting for the CPU's routed expert rows to land, holding reported GPU utilization near 95% to 99%.
2. On shared-TDP laptops, sustained high GPU utilization triggers firmware dynamic power shifting, raising the GPU's power allowance at the expense of the CPU's package budget.
3. Once CPU clocks fall, CPU expert batches finish after the PCIe fetches. The adaptive `bus_share` loop interprets the slower CPU as spare PCIe headroom and raises the bus share toward 95%, pushing even more work onto the GPU and locking the CPU at minimum clocks for the remainder of the generation.

This is a platform power-sharing interaction, not an arithmetic or driver bug.

## What `--shared-tdp` changes

When `--shared-tdp` is set (CLI `--shared-tdp`, or `"shared-tdp": true` under `engine` in `basalt_config.json`), four lightweight userspace adjustments take effect:

1. **Host-side expert join instead of GPU spin wait.** Instead of enqueueing the device-side `wait_word` spin kernel on the compute stream, the host waits for CPU expert batches to finish (`join.now()`) before enqueueing the weighted sum. The GPU stays genuinely idle between active kernels rather than reporting ~98% utilization while spinning.
2. **Wide-window PCIe spill cap.** The adaptive `bus_share` split keeps adjusting on the fly in short windows (`T <= 2`, where single-token CPU decode has no batch reuse), while capping wide speculative verify windows (`T >= 3`) at `0.15`. Keeping GPU duty cycle below firmware power-shifting thresholds prevents the feedback spiral while preserving CPU+GPU overlap.
3. **Short futex worker parking.** `ExpertPool` lowers its idle spin timeout from `20 ms` to `100 us` and uses atomic wait/notify (`epoch_.wait` / `notify_all`), avoiding idle CPU spin power between layers.
4. **Blocking CUDA sync.** CUDA devices initialize with `cudaDeviceScheduleBlockingSync | cudaDeviceMapHost` so host waits yield rather than spinning a core at 100%.

All arithmetic, quantization, and routing remain identical.

## When to use it (and when not to)

- **Use `--shared-tdp` on shared-TDP laptops** where sustained hybrid MoE decode drops CPU clocks and throughput degrades over long generations.
- **Leave it off on discrete desktops and servers** (or laptops with independent CPU and GPU power limits). Shifting spilled experts away from the PCIe bus onto the CPU and skipping pre-enqueued `wait_word` overlap can cause a small throughput regression when CPU and GPU do not compete for the same power envelope.
