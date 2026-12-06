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

## Measured error

Real experts from the first layer, random tokens routed as in a chunk, against a double-precision reference (dequantize the blob,
add in double). Relative RMS of the routed output (`qwen35_moe_parity_test`, which takes the widths from the pack):

| Path | Qwen3.6-35B-A3B (2048 x 512): against the double reference | against the decode path | Ornith-1.5-122B (3072 x 1024): against the double reference | against the decode path |
| --- | --- | --- | --- | --- |
| FP16 activations, tensor cores (decode) | 0.035% | | 0.034% | |
| FP4, two terms (prompt chunks) | 1.5% | 1.5% | 3.6% | 3.7% |

The FP4 path is noisier per product than the decode path. The quality suite's conversations are read as prompts of 64 or more rows in a layer,
so its scores include it. The 122B's SwiGLU rows have heavier tails (the largest value about 14 times the row's RMS, against about 8
for Ornith-1.5-35B-A3B at the 35B-A3B widths), and with one FP32 scale per row the second FP4 term of a typical block sits lower in
UE4M3's range, so its products round more coarsely; the decode path is unaffected.

Rounding to one FP4 term instead of two is not used: it is no faster here and it loses quality.

## Experts in RAM

When the card cannot hold every routed expert (the expert tier: [Ornith-1.5-122B](../models/ornith-1.5-122b.md#memory-and-cards)),
a decode window's pairs among the experts in RAM run on the CPU pool from the same blobs: the row rounded to Q8_0 per 32
values, FP32 sums, the SwiGLU with the blob's tail scales in FP32, and its output rounded to Q8_0 again for the down product.
A prompt chunk reads every expert on the card, so its rows are the card's.

- Per expert, against a double-precision expert on the unrounded activations (`moe_ffn_parity`, both widths): the CPU's rows
  1.2% relative RMS, the card's tile 0.035%; the CPU's against the tile's 1.2%. The CPU's activation rounding is the
  difference.
- Whole model, Qwen3.6-35B-A3B with 192 of each layer's 256 experts forced to RAM (`--diag-tier-vram 64`), the quality
  suite's smoke slice: mean KLD 0.0107 ± 0.0014, top-1 agreement 97.13 ± 0.36%, PPL ratio 1.011, against every expert on the
  card's 0.0119 ± 0.0004 and 96.82 ± 0.10% on the full set ([its precision page](qwen36-35b-a3b.md#quality-against-bf16)).
- Ornith-1.5-122B's first 8 layers, every expert on the card against 212 of 256 in RAM: mean KL 0.0001 between the two over
  99 decoded rows, top-1 the same on every row.

