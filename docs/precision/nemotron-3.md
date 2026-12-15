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
- Experts stored past their width (to whole 256-value tiles) hold zeros there and read zero inputs: no value moves.
- A prompt span's products (the projections and the experts) run on MMQ: the activations are rounded to q8_1 and
  the products accumulate on int8 tensor cores; the NVFP4 experts' FP32 scales are applied around relu^2
  (relu(s_up u)^2 s_down) before the down product's q8_1 rounding. A span's rows therefore differ from the same
  tokens read in windows by rounding. A span's routed experts are summed per token in expert order, not k order,
  and the shared expert joins the residual before them.

## Drafting

A drafted window's rows go through the same layers as plain decoding's; its first row's Mamba-2 state is the one a
dropped draft goes back to, bit for bit (`nemotronh_ops_parity`). Two rows in one window take the decode products
with two columns, whose sums are the same per column, and the experts the tier places where it likes, so drafted
output equals plain output where the placement does; the three short prompts above gave the same greedy text.

## Against the reference

`basalt-bench --quality` has no reference stored for this model. Against an F32 forward of NVIDIA's NVFP4 checkpoint
itself (every weight decoded from the release's own format, the release's tokenizer), fed the engine's greedy picks, on
the NVFP4 pack:

| Prompt | Read as | Picks | Same top-1 | Mean abs. log-prob difference of the pick | Reference mass on the engine's top 20 |
| --- | --- | --- | --- | --- | --- |
| 28 tokens, English | windows | 7 | 7 | 0.00001 | 0.999999 |
| 33 tokens, code | windows | 40 | 40 | 0.0081 | 0.999999 |
| 29 tokens, Italian | windows | 40 | 40 | 0.0051 | 0.99995 |
| 1,775 tokens | one span | 16 | 16 | 0.0061 | 0.99985 |

The prompt's token ids equal the release tokenizer's in every case.
