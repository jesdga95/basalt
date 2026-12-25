# Qwen3.6-35B-A3B precision

What the `qwen35moe` model computes in, where it rounds, and how far that is from the BF16 model. The method:
[how quality is measured](quality-suite.md); the numbers are on the [model's page](qwen36-35b-a3b.md#quality-against-bf16).

## Weights

| Tensors | Stored as |
| --- | --- |
| Routed experts (256 a layer, 8 used) | NVFP4 blobs: gate, up and down as 64 values in 36 bytes (four UE4M3 scales, 32 code bytes), then a 16-byte FP32 tail {s_gate, s_up, s_down, 0} |
| Attention, GDN and shared-expert matrices | Q8_0 |
| Router, shared-expert gate | BF16 |
| Output head | F8_E4M3 rows with an FP32 scale per row |
| Token embedding, norms | BF16, FP32 |
| MTP layer | the base model's (drafting only: it cannot change output) |

## Where the experts round

- **Decode windows, and prompts under 64 rows:** each token's normed row is rounded to FP16. Each (token, expert) pair runs its
  gate/up and down products on the FP16 tensor cores with FP32 accumulation: every NVFP4 weight decodes exactly to FP16 (code
  times its UE4M3 scale), the SwiGLU output rounds to FP16 for the down product, and a sum is four FP32 chains over K in a
  fixed order, so a pair's bits do not depend on how many pairs share the call.
- **Prompt chunks of 64 rows or more:** the experts run on the FP4 block-scaled tensor cores, read in place from the blob.
  - A token's row is rounded to FP4 in two steps: the row, then the error that step leaves. Both terms share one FP32 scale for
    the token (E2M1 codes, UE4M3 scale per 16 values). That is about 8 bits, and the product runs over both terms.
  - The gate/up product ends in the SwiGLU with the blob's tail scales, `silu(g s_gate) (u s_up) s_down`, written as FP16.
  - Those rows are rounded to two FP4 terms the same way for the down product, which writes FP16 rows.
  - The layer adds the 8 routed rows, weighted by the router's probabilities, and the shared expert times its sigmoid gate to the
    BF16 residual. The sum is in FP32 and rounds once to BF16.
- A token's output rows do not depend on the other tokens in the chunk: for the same tokens, a batch of 4,096 and a batch of 2,048
  give the same bits.

## Experts in RAM

A pack whose routed experts do not all fit on the card keeps the others in page-locked RAM, as the same NVFP4 blobs.

- **Decode windows, and prompts under 64 rows:** the CPU computes the pairs of a RAM expert. The token's normed row reaches it in
  FP32 and is rounded there to Q8_0, 8-bit integers with one scale per 32 values, where the card rounds it to FP16. The products
  are integer dots with FP32 sums, the SwiGLU is FP32, and its output is rounded to Q8_0 for the down product. The pair's row goes
  back in FP32 and is weighted and added with the card's own pairs.
- **Prompt chunks of 64 rows or more:** the layer's RAM experts are copied to the card first and take the FP4 path above.
- A token's bits do not depend on the other rows of its window, but they do depend on which of its experts are on the card. Experts
  move there while it runs, so two runs can pick different greedy tokens. `--diag-tier-vram N --diag-tier-frozen` holds them still
  for a comparison.

How far the prompt path is from the decode path (`tools/chunk_window_agreement.py`, KL(chunk‖window) in nats over the last 64 rows of
each text), Ornith-1.5-35B-A3B, `--spec 0`. With 12 of each layer's 256 experts on the card the CPU computes nearly every decode pair:

| Text | Every expert on the card: mean KL | Top-1 | 12 of 256 on the card: mean KL | Top-1 |
| --- | ---: | ---: | ---: | ---: |
| `docs/model-file.md`, 1,824 tokens | 0.0033 | 98.4% | 0.0042 | 96.9% |
| `docs/building.md`, 2,353 tokens | 0.0130 | 92.2% | 0.0124 | 93.8% |
| `README.md`, 4,889 tokens | 0.0074 | 93.8% | 0.0071 | 95.3% |

The quality suite's smoke slice on Qwen3.6-35B-A3B (21 conversations, 10,558 rows) is the same at both placements. It reads the
conversations as prompts, so it scores mostly the prompt path with experts copied from RAM, not the CPU's products:

| Experts a layer on the card | Mean KLD | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: |
| 200 of 256 | 0.0107 ± 0.0014 | 97.24 ± 0.36% | 1.0110 |
| 64 of 256 | 0.0107 ± 0.0014 | 97.17 ± 0.37% | 1.0105 |

Ornith-1.5-122B has no BF16 reference to score against.

## Measured error

Real experts from the first layer, random tokens routed as in a chunk, against a double-precision reference (dequantize the blob,
add in double). Relative RMS of the routed output (`qwen35_moe_parity_test`):

| Path | Against the double reference | Against the decode path |
| --- | --- | --- |
| FP16 activations, tensor cores (decode) | 0.035% | |
| FP4, two terms (prompt chunks) | 1.5% | 1.5% |

The FP4 path is noisier per product than the decode path. The quality suite's conversations are read as prompts of 64 or more rows in a layer,
so its scores include it.

Rounding to one FP4 term instead of two is not used: it is no faster here and it loses quality.
