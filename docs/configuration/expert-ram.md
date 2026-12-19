# Choosing an expert RAM budget

Omit `resident-budget-gib` to keep the default behavior. Basalt uses the expert
RAM that fits within its memory limits. On Windows, `basalt serve` still measures
pin capacity for Hy4 Flash, ERNIE 5.5 and DeepSeek V4.1 in single-GPU and peer
modes. Set `"resident-budget-gib": "auto"` to use that measurement to size the tier.

**`auto` is not optimal for every engine.** A smaller tier can improve pin coverage
but put more experts on disk. If the engine frequently needs those experts,
storage delays can outweigh the benefit. Compare the same workload with the
setting omitted and with `auto` enabled.

## How automatic sizing works

At startup a separate process measures how much expert RAM the GPUs can access
while pinned. Basalt subtracts the pin reserve (1,536 MiB by default) and takes
the larger of that usable capacity and one quarter of physical RAM. Available
memory, the RAM floor and whole expert slots can limit the final allocation.

For example, on a machine with 96 GiB of physical RAM and a measured peak of
35.5 GiB, the target is 34 GiB because that exceeds the 24 GiB minimum.
If the peak falls to 20 GiB, the target is 24 GiB and some layers may be pageable.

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
| Large physical RAM but limited pin capacity | The quarter-RAM minimum can leave layers pageable, especially if other processes already pin memory. |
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
