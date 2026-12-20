# Choosing an expert RAM budget

Omit `resident-budget-gib` to keep the default behavior. Basalt uses the expert
RAM that fits within its memory limits. On Windows, `basalt serve` still measures
pin capacity for Hy4 Flash, ERNIE 5.5, DeepSeek V4.1 and Mistral 5 Nano in
single-GPU and peer modes. Set `"resident-budget-gib": "auto"` to use that measurement to size the tier.

**`auto` is not optimal for every engine.** A smaller tier can improve pin coverage
but put more experts on disk. If the engine frequently needs those experts,
storage delays can outweigh the benefit. Compare the same workload with the
setting omitted and with `auto` enabled.

## How automatic sizing works

Basalt first checks whether the GPUs and available RAM can hold all experts.
If so, it keeps them resident and pins as many layers as possible. The rest of
the RAM tier stays pageable.

When some experts must stay on disk, Basalt starts near maximum residency for a
small shortfall. A smoothstep curve reduces the budget as the shortfall grows.
Once the shortfall reaches one quarter of physical RAM, the target is the larger of
usable pinned RAM (measured peak minus the reserve, 1,536 MiB by default) and
half of Windows-visible physical RAM rounded to the nearest GiB. Available
expert RAM always caps the budget.

For example, with 93.6 GiB of physical RAM and 34.43 GiB of usable pinned RAM,
a shortfall of at least 23.4 GiB gives a 47 GiB target if that much RAM is
available. As with a numeric budget, expert weights occupy whole slots and
the planner reserves space for swaps separately.

Fewer resident experts per layer can let the engine pin the RAM portion of every
layer. Experts outside the GPU and RAM tiers must still come from storage.

## When auto may help

| System or workload | Potential benefit |
| --- | --- |
| Fast NVMe storage | Lower read latency makes a smaller resident tier less costly. |
| Limited system RAM | Keeping fewer experts resident can reduce paging. |
| Conservative pin estimates | Measurement can reveal additional usable capacity for pinned experts. |
| Other applications use substantial RAM | A smaller tier can leave more memory for those applications. |
| All remaining experts fit in pinned RAM | Full pin coverage is possible without extra disk reads. |

## When to compare a numeric budget

| System or workload | Trade-off |
| --- | --- |
| Slow SATA SSD or hard drive | Extra disk reads can outweigh the gain from pinning more layers. |
| Large physical RAM but limited pin capacity | The half-RAM target can leave layers pageable, especially if other processes already pin memory. |
| Requests frequently use different experts | A smaller resident tier can require frequent reads from storage. |

## Compare settings

Use either of these [configuration](index.md#expert-cache-and-memory) fragments.
The first selects automatic sizing. The second caps resident expert RAM at 48 GiB.

```json
{"resident-budget-gib": "auto"}
```

```json
{"resident-budget-gib": 48}
```

A numeric budget still allows pin calibration. It caps expert RAM only.
Try a larger budget if disk reads dominate and there is RAM to spare, or a smaller
one if paging is a problem. Keep the same model, prompt and GPU settings.
Compare the startup log's pinned layers and experts on disk alongside prefill
and decode throughput. Calibration adds startup time. Set `reuse-pin-calibration`
to true to reuse a matching successful measurement.
