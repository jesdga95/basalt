# Mistral 5 Nano precision

## Routed-expert decode arithmetic

The gateless routed-expert decode path uses one pinned arithmetic on the CPU pool, the main GPU and a peer GPU: precise Q8_1/Q8_0 activation blocks, pinned squared ReLU, and the canonical MXFP4 row products. The `act_precise` layout flag is set only for this path. Other models and the prompt/prefill paths keep their previous arithmetic.

The CPU scalar implementation is the oracle for the AVX-512 implementation. Tests cover random inputs, the real 768 x 4096 expert geometry, token batches, row subranges, NaN/Inf and subnormal cases, and single-token versus batched execution.

## Quality against the BF16 reference

Method: the [quality suite](quality-suite.md), assistant rows, teacher-forced through the decode path. The reference is `ref_mistral5_nano_assistant.safetensors` from `jesdga/basalt-quality-v2`, SHA-256 `d4d448ec63c1a6eb5415fc2d46d8449e8f35dcda899d12b7015999d71a532f76`. The full set contains 417 conversations and 491,059 assistant rows. Both builds used `--max-context 65536`, `--diag-tier-frozen`, `--diag-tier-vram 107`, `--diag-tier-ram 512` and `--vram-reserve-mib 512`, giving 106 main-card copies per layer.

| Build | Mean KLD | Same top-1 | PPL(Q)/PPL(base) |
| --- | ---: | ---: | ---: |
| Previous build | 0.005989 ± 0.000160 | 97.294826 ± 0.060921% | 1.005388 ± 0.000198 |
| Precise build | 0.006001 ± 0.000158 | 97.300324 ± 0.060838% | 1.005234 ± 0.000186 |

Paired conversation-bootstrap comparison, previous build minus precise build:

- KLD difference: **-0.000012 ± 0.000020**.
- Top-1 difference: **-0.000055 ± 0.000183**.

Both paired differences are within their error bars. The precise build's PPL ratio against the BF16 reference is slightly lower than the previous build's. The full commands and raw output are in the PR evidence.

## Decode measurements

Window-enabled ABBA used the `conv` fixture, 1,200 tokens, seed 42, `--spec 0`, `--kv fp8`, `--pool-workers 7`, frozen tiers, and 180 W per RTX 5060 Ti.

| Mode | Previous build, ms/window | Precise build, ms/window | Previous build, passes/s | Precise build, passes/s |
| --- | ---: | ---: | ---: | ---: |
| Single GPU | 23.652 mean | 23.800 mean | 42.285 mean | 42.018 mean |
| Peer GPUs | 18.245 mean | 18.778 mean | 54.810 mean | 53.255 mean |

The mean changes are approximately 0.63% for Single and 2.92% for Peer. These are parity measurements, not a claim of a decode speedup.
