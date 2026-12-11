# Nemotron 3 precision

Where Nemotron 3 rounds. Guide: [Nemotron 3](../models/nemotron-3.md). Method: the [quality suite](quality-suite.md).

## Weights

| Tensors | NVFP4 pack (from NVIDIA's NVFP4 checkpoint) | IQ4_XS pack (from an IQ4_XS GGUF) |
| --- | --- | --- |
| Routed experts | NVFP4: the checkpoint's E2M1 codes and E4M3 block scales bit for bit, its FP32 scale per matrix | IQ4_XS up, IQ4_NL down, as the GGUF |
| Projections (Mamba-2 in/out, q/k/v/o, latent, shared expert) | Q8_0, rounded once from the checkpoint's values | IQ4_XS, as the GGUF |
| Head | Q8_0 | Q6_K |
| Embedding | BF16 | IQ4_XS |
| Norms, Mamba-2 A, D, dt bias, conv, router and its bias | F32 | F32 |

## Stages

- Activations are F32 between kernels. Each projection quantizes its input row to Q8_1 and accumulates in F32
  (the decode product); the experts the same, the CPU pool's rows included.
- The Mamba-2 conv, scan and gated norm run in F32; the scan state is F32 and accumulates over the conversation.
- The attention cache is FP16; scores and the softmax are F32.
- The expert sum adds the experts' rows in F32 in a fixed order.
- A prompt chunk's products (the projections and the experts) run on MMQ: the activations are rounded to q8_1 and
  the products accumulate on int8 tensor cores; the NVFP4 experts' FP32 scales are applied around relu^2
  (relu(s_up u)^2 s_down) before the down product's q8_1 rounding. A chunk's rows therefore differ from the same
  tokens read in windows by rounding; the expert sum takes a token's picks in k order through a row map.

## Against the reference

Not measured: `basalt-bench --quality` has no reference stored for this model.
