# Qwen4-35B-A3B precision in tensor mode

What `--gpu-mode tensor` ([GPUs](../configuration/gpus.md#tensor-mode)) changes in the rounding of
[Qwen4-35B-A3B](qwen4-35b-a3b.md), and what it costs against one card and against the BF16 model.

Each product is split between two cards and the halves are summed:

- **Where the sums round:** each card's half of a product stays FP32; the two are added card 0's first and rounded to BF16
  once, where one card rounds the whole product once. In a prompt chunk each partial crosses as 12-bit codes with a BF16 scale
  per 32 values, and both cards sum the two coded partials, so both hold the same bits.
- **Activation scales:** a product whose input rows are split between the cards (GDN's output norm, the QSA o-projection,
  the shared expert's down product, the routed experts' down input) takes each row's int8 or FP4 scale from the whole
  row's amax, exchanged between the cards, so its codes are one card's codes.
- **What differs:** the halves split each product's dot products in another order than one card's kernels, so a few
  elements of the first sum land one BF16 ulp apart, and later layers carry that difference as any reordering would.
  Every replicated step is bitwise the same on both cards.

Forced KL over the decode fixtures and the 3,800-token prompt fixture `k38`, against an RTX 5090 alone (every expert in
VRAM), `--kv int8`, RTX 5090 + RTX 5060 Ti over host memory, each card listed first in turn:

| Fixture | Tensor, 5090 first | Tensor, 5060 Ti first | 5060 Ti alone | 5090, one BF16 ulp nudged in layer 0 |
| --- | ---: | ---: | ---: | ---: |
| `k38` (prompt path) | 0.026 | 0.023 | 0.041 | 0.233 |
| `conv` (decode) | 0.030 | 0.024 | 0.044 | |
| `prose` (decode) | 0.017 | 0.018 | 0.026 | |
| `struct` (decode) | 0.031 | 0.028 | 0.027 | |

The 5060 Ti alone holds about two thirds of the experts; its decode computes the rest on the CPU with 8-bit activations,
so a 16 GB card alone is a reference on another path than tensor mode's, which holds every expert on the GPUs.

The table's `k38` row was taken with FP32 and BF16 halves crossing between the cards. With the packed rows, against the BF16
reference of the [quality suite](quality-suite.md): each conversation of 264 tokens or more read as a prompt up to its last 64
positions, whole and cut at two thirds, and those positions scored through decode (42,414 assistant rows of 360 conversations):

| | KLD mean | Top-1 |
| --- | ---: | ---: |
| tensor, packed rows | 0.0685 ± 0.0037 | 93.83% |
| tensor, FP32 and BF16 halves | 0.0687 ± 0.0038 | 93.87% |
| one 16 GB card, part of the experts in RAM | 0.0692 ± 0.0037 | 93.91% |

Paired, packed rows less the halves: KLD -0.0002 ± 0.0009, top-1 -0.04 ± 0.09 points.

The whole quality suite (417 conversations, 205,459 assistant rows, the same reference), each conversation's prompt read by
the prompt path and its assistant rows scored through decode, `--kv int8 --spec 0 --ple-io direct`, `--quality-max-context
34000`, 2,000 conversation-bootstrap resamples, two RTX 5060 Ti 16 GB over P2P:

| Exchange | KLD mean | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: |
| packed rows | 0.06996 ± 0.00352 | 93.74 ± 0.25% | 1.04433 ± 0.00241 |
| FP32 and BF16 halves | 0.07002 ± 0.00355 | 93.72 ± 0.25% | 1.04502 ± 0.00245 |

Paired on the same rows, packed rows less the halves: KLD -0.00006 ± 0.00027, top-1 +0.016 ± 0.031 points. With either card
listed first (`--gpu 0,1` and `--gpu 1,0`) each exchange gives bit-identical rows on this pair of identical cards; a pair of
unlike cards was not measured with the packed rows.
