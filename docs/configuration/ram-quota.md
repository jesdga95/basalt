# Engine RAM quota

`ram-limit-mib` defaults to `0` (disabled). When disabled, the existing physical RAM planning, system pressure guard,
cache admission and metrics retain their behavior. No config migration is needed.

To give each engine a 20 GiB process RAM budget, add this to a v2 config's engine section:

```json
"engine": {"ram-limit-mib": 20480}
```

Or pass `--ram-limit-mib 20480`. A model's own setting overrides the shared engine setting, including `0` to disable it.
The budget is per engine process, not a combined budget for several loaded models.

Linux charges resident set (RSS), swap and explicit HugeTLB pages, including resident file mappings and shared pages.
Transparent huge pages are already in RSS. Process swap excludes swapped shared memory. Windows charges the larger
of working set and private commit. Discrete GPU VRAM, other applications and the Python server are excluded. Integrated
GPU driver allocations may not all appear in process accounting; this is not a limit on the entire shared GPU/CPU pool.

During loading, RAM planners respect both physical availability and quota headroom. Explicit resident expert budgets
cannot force the copy beyond that headroom. A load that reaches the quota stops with an error. After startup reclamation, a fresh process sample must be available
and below the limit before READY is emitted. Shared expert arenas also require per-process quota room, including padding.

While serving, the request guard and cache admission use remaining quota instead of system free RAM or memory stalls.
Other applications consuming RAM therefore do not trigger the request guard. The reserve (`ram-reserve-mib`, default
2048) becomes spare headroom inside the quota: caches leave it free, and low headroom can delay admission, but running
requests stop for RAM only when the quota is exhausted or process accounting is unavailable. `ram-reserve-mib: 0` removes
the spare headroom but does not disable an enabled quota. Choose a budget larger than the engine's fixed buffers plus
reserve. `conversation-cache-min-free-mib` also applies to quota headroom while enabled. Sleep/wake and model parking still check physical RAM for GPU state.

This is an application budget sampled every 100 ms, not a physical reservation or an OS allocation ceiling. Concurrent
allocations can overshoot between checks. Real OS allocation failures and OS memory limits still apply.

When enabled, JSON metrics add `hardware.ram_process_bytes` and `hardware.ram_limit_bytes`. Prometheus adds
`basalt_engine_ram_used_bytes` and `basalt_engine_ram_limit_bytes`, labelled by model. Process usage is the latest engine
stats sample; unavailable usage is omitted from Prometheus. Existing host RAM metrics retain their meaning.
