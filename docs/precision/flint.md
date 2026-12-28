# Flint 1.1 precision

Where Flint rounds and how its output compares. Method: the [quality suite](quality-suite.md). Guide: [Flint 1.1](../models/flint.md).

## Weights

| Tensors | Stored as | From the release |
| --- | --- | --- |
| Routed experts | NVFP4 (E2M1, an E4M3 scale per 16 values, an FP32 scale per matrix) | the release's NVFP4 bytes; the up scale / 1,024 and the down scale * 1,024, exact |
| Projections, dense MLP, shared experts, head | NVFP4 planes (the same codes and scales, regrouped) | the release's NVFP4 values |
| Token embedding | BF16 | as stored |
| Norms, sinks, router | FP32 | as stored |

## Decode

| Stage | Activations | Sums |
| --- | --- | --- |
| Projections, dense MLP, shared experts, head | BF16 | fp32 |
| Routed experts | f16; the inner rows divided by 1,024, past f16's range otherwise | fp32 |
| Attention | fp16 keys and values, fp32 queries | fp32, the output rounded to BF16 |
| Router, norms | fp32 | fp32 |

## Prompt

As decode, except the routed experts: each activation is two FP4 terms, about 8 bits. A row's bits do not depend on the size of its
chunk or window.

## Against the BF16 model

The quality suite's full set (417 conversations, 266,380 assistant rows) against the BF16 release in vLLM:

| Decode experts | Mean KLD | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: |
| f16 (what runs) | 0.0444 ± 0.0015 | 93.14 ± 0.15% | 1.0389 ± 0.0016 |
| q8_1 | 0.0445 ± 0.0015 | 93.14 ± 0.15% | 1.0391 ± 0.0016 |

The two agree within the error bar. The suite reads through the decode path; the prompt path's two-term FP4 experts are not in these
numbers.
