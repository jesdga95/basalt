# Mistral 5 Nano tiled prefill

`--tiled-prefill` is off by default and reported as lossy. On one card with all experts backed by RAM,
it can speed up prompt reads when two full layers of staging cannot fit. The tiled path keeps Q8_1
activations for projections and routed products and evaluates every selected expert. Up to ten chunks keep
separate routing maps and share two alternating banks of 8, 16, 32 or 64 experts plus padding. A pass copies
only the experts its chunks use. The DeltaProduct scan order and batched reductions differ from decode
windows. Even with frozen placement, greedy output can change.

The comparison below tested `6efad6bda6` against `5da0162342` on 417 conversations and 491,059 assistant
positions with the same initial expert placement, `--diag-tier-frozen` and FP8 cache. These builds predate
the change that prevents prompt staging from borrowing frozen slots. With the new rule, tiles must fit
in free memory. Host KV staging can also reserve space up to the current prompt end. The results apply
only to the measured revisions.
Errors are one standard error from 2,000 conversation bootstrap samples.

| Path | Mean KLD | Top-1 agreement | PPL ratio |
|---|---:|---:|---:|
| Decode windows | 0.0059048 ± 0.0001590 | 97.3284% ± 0.0607 pp | 1.005120 ± 0.000187 |
| Tiled prefill | 0.0059045 ± 0.0001587 | 97.3221% ± 0.0605 pp | 1.005112 ± 0.000188 |

The paired change with tiling enabled was -0.0000003 ± 0.0000065 in mean KLD and
-0.0063 ± 0.0045 percentage points in top-1 agreement.
The two paths picked different first tokens at 649 positions. The tiled version matched the
reference 31 fewer times. The KLD change is smaller than its paired standard error.
The top-1 decrease exceeds one paired standard error, so this option stays off by default.
