# Flint 1.1 precision

Where Flint rounds. Method: the [quality suite](quality-suite.md). Guide: [Flint 1.1](../models/flint.md).

## Weights

| Tensors | Stored as | From the release |
| --- | --- | --- |
| Routed experts | NVFP4 (E2M1, an E4M3 scale per 16 values, an FP32 scale per matrix) | the release's NVFP4 bytes |
| Projections, dense MLP, shared experts, head | NVFP4 planes (the same codes and scales, regrouped) | the release's NVFP4 values |
| Token embedding | BF16 | as stored |
| Norms, sinks, router | FP32 | as stored |

## Decode

| Stage | Activations | Sums |
| --- | --- | --- |
| Projections, dense MLP, shared experts, head | BF16 | fp32 |
| Routed experts | f16 | fp32 |
| Attention | fp16 keys and values, fp32 queries | fp32, the output rounded to BF16 |
| Router, norms | fp32 | fp32 |

## Prompt

As decode, except the routed experts: each activation is two FP4 terms, about 8 bits. A row's bits do not depend on the size of its
chunk or window.
