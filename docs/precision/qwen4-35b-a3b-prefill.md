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

## Complete-block QSA selection

QSA ranks up to 512 complete four-cell blocks and includes all visible cells of the
unfinished block. The row stride accommodates up to 2,051 cells. The live selection can
shrink at a block boundary.

The [quality suite](quality-suite.md) compares the published NVFP4 pack with its BF16
reference over 205,459 assistant rows in 417 conversations. Both builds use a 36,864-token
context, NVFP4 KV, 10,240 resident expert slots and no drafting. Error bars are standard
errors from 2,000 conversation bootstrap samples.

| Selector | Mean KLD | Top-1 agreement | PPL ratio |
| --- | ---: | ---: | ---: |
| Stock | 0.07829250 ± 0.00406936 | 93.334437% ± 0.264279 pp | 1.05314311 ± 0.00289108 |
| Complete-block selection | 0.07832735 ± 0.00406752 | 93.328596% ± 0.263969 pp | 1.05325915 ± 0.00289136 |

All 410 short conversations produced byte-identical score files. Across all 417, the
paired change was +0.00003485 ± 0.00005618 in mean KLD and
-0.005841 ± 0.008464 percentage points in top-1 agreement.

## STQ PAIR1 fused prompt path

For STQ-Trellis `PAIR1` routed experts (all 36 formats: W16 `n = 16..64` including sub-24 and W18 `n = 44..64`, tied or
untied gate/up rates), the prompt path keeps expert weights compressed in their native inner Hadamard-128 basis with no
intermediate FP16 weight buffer and no second weight quantization. Routed activations are transformed by an exact FP32
FWHT-128 (`H_128(x * suh)`), scaled per 128-element block by an exact power of two (`kExpShift = 6`) to FP16, multiplied
via `mma.m16n8k16.f16` with FP32 outer block folding over a fixed 4-warp K partition (`ws8`/`ws16`/`ws32`/`ws64`), and
transformed back in FP32 with fused SwiGLU. Every token row is 32-bit invariant across batch widths and tile transitions.

The [quality suite](quality-suite.md) compares the previous FP16 dequant + cuBLAS GEMM prompt path (`main` at
`c3500f696`) against the fused path over all 417 conversations (205,459 assistant rows) against
`ref_qwen4_35b_assistant.safetensors` (SHA-256 `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`).
Both builds used `--kv fp16 --spec 0 --expert-cache 10240 --adapt-swaps 0 --ple-io ram --max-context 36864` with
2,000 conversation-bootstrap resamples:

| Pack | Prompt path | Mean KLD | Top-1 agreement | PPL ratio |
| --- | --- | ---: | ---: | ---: |
| `3.000 bpw` STQ | FP16 dequant + GEMM (`main`) | 0.111718 ± 0.005703 | 91.9468 ± 0.3153% | 1.092896 ± 0.005055 |
| `3.000 bpw` STQ | Fused FP16 block-MMA | 0.111172 ± 0.005689 | 92.0013 ± 0.3162% | 1.092560 ± 0.004876 |
| `2.000 bpw` STQ | FP16 dequant + GEMM (`main`) | 0.250735 ± 0.011631 | 87.6282 ± 0.4448% | 1.264648 ± 0.014108 |
| `2.000 bpw` STQ | Fused FP16 block-MMA | 0.251329 ± 0.011683 | 87.6535 ± 0.4423% | 1.264810 ± 0.013856 |

Paired on the same rows (candidate minus `main`):
- `3.000 bpw`: mean KLD `-0.000546 ± 0.000237`, top-1 `+0.0545 ± 0.0328` pp (7 long conversations, 4,011 rows: KLD
  `-0.000983 ± 0.001626`, top-1 `-0.200 ± 0.342` pp).
- `2.000 bpw`: mean KLD `+0.000594 ± 0.000359` (within the 95% CI of zero), top-1 `+0.0253 ± 0.0310` pp (7 long
  conversations, 4,011 rows: KLD `-0.004910 ± 0.003336`, top-1 `+0.224 ± 0.293` pp).
