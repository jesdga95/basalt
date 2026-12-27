# Qwen4-35B-A3B automatic prefill

The [direct n-gram reader](../models/qwen4-35b-a3b.md#direct-n-gram-row-cache) can fetch rows for
the second chunk while the GPU processes the first. Splitting a part that fits in one pass changes
the matrix sizes. That can change the rounding of prompt K/V and break a near tie during decode.

## Quality against BF16

The [quality suite](quality-suite.md) compares the published NVFP4 pack with its BF16 reference
on 205,459 assistant rows in 417 conversations. Both runs use one card, int8 KV, direct n-gram
reads and the same expert placement. Errors are standard errors from 2,000 conversation bootstrap
samples.

| Prompt plan | Mean KLD | Top-1 agreement | PPL ratio |
| --- | ---: | ---: | ---: |
| One pass when the part fits | 0.071216 ± 0.003780 | 93.712 ± 0.249% | 1.046782 ± 0.002682 |
| `auto` with overlapping reads | 0.071216 ± 0.003780 | 93.712 ± 0.249% | 1.046782 ± 0.002682 |

Four conversations took the new split, with prompt parts of 20,437, 24,368, 28,172 and 31,527
tokens. They account for 2,400 assistant rows. The two runs produced identical top-256 output
files across the suite, so the paired differences and their standard errors are zero for both KLD
and top-1 agreement. One target outside the stored top 256 is excluded from both PPL ratios.
Other prompt lengths and expert placements can still round differently.
