# Flash-Next inference precision

Back to [Qwen3.8-Flash-Next precision](../qwen38-flash-next.md).

## Drafting does not change output

The drafter proposes; verify decides. A window runs T rows (default 8) through the same kernels. Each row's logits equal plain decode's
at any width, and a rejected row leaves no trace. Solo windows of 17 to 32 rows use `rec_tree32_kernel` for the recurrence.
The wide cases in `dec_gdn_parity` check bitwise agreement across window widths from 1 to 32.

- **Exactness:** 275 prompts, 256 greedy tokens, `--spec 0` against `--spec 7`, tiers pinned. IQ3_XXS: 275 identical, 62,271 of 62,271
  logit rows bit-identical, 69.9% of drafts accepted, 183.9 to 319.8 tok/s. IQ3_S: 275 identical, 60,878 of 60,878 rows, 70.1% accepted,
  145.1 to 239.5 tok/s. Prompts are short (19 to 395 tokens); this is the decode path, not long context.
- **Forced windows:** teacher-forced at T 1, 3 and 7, the 5,100 per-row lines (IQ3_S, 20 chunks, base PPL 2.2883) are byte identical.
- **Sampled requests** are drawn from the model's distribution, but the window length sets which random draw each position uses, so a
  seeded sampled reply can differ between window widths.
- **Logit bias** is applied on every verified row, and a draft is accepted only if it equals the biased pick. A -100 bias never yields
  the token. A biased request accepts fewer drafts.

## Request grammar

- **Grammar** is checked after each window. The first refused token is redrawn under the grammar mask, and the window ends there. The
  prompt is not constrained. Tool-call grammars start at the call opener. Relaxed drafting is off for a request with a grammar.

## Relaxed drafting

Under sampling, a draft with target probability P or more is kept even when the target's own draw would differ. At that row the output
is then greedy: total-variation distance from the model's distribution is 1 - p(d), and 0 elsewhere. Greedy, `logit_bias`, JSON
formats, the quality gate, batch slots and tool-name tokens stay exact.

Replay, per generated token (TV = mean total-variation per token; gain = extra tokens per window):

| Model | Temperature | Exact accept | P = 0.5 gain / TV | P = 0.3 gain / TV | P = 0.2 gain / TV |
|---|---|---|---|---|---|
| IQ3_S, natural prompts | 1.0 | 62.3% | +7.1% / 0.042 | +11.9% / 0.072 | +14.7% / 0.089 |
| IQ3_XXS, natural prompts | 1.0 | 62.9% | +6.6% / 0.043 | +12.1% / 0.073 | +15.2% / 0.089 |

Speed, 400 W + 180 W, IQ3_XXS, prose and natural prompts at temperature 1.0, two seeds: exact 332.5 tok/s, P = 0.5 366.9 (+10.3%), P = 0.3 385.5 (+15.9%),
P = 0.2 399.1 (+20.0%). Greedy struct is unchanged.

Quality, IQ3_S served with temperature 1.0, top_p 0.95, top_k 20, thinking off, paired per item: gsm8k (300 items) exact 0.947, P = 0.5
0.973 (+0.027 ± 0.020), P = 0.3 0.980 (+0.033 ± 0.022); MMLU-Pro (280) exact 0.682, P = 0.5 0.714 (+0.032 ± 0.040), P = 0.3 0.725.
The KLD gate cannot see this change, because it scores logits and relaxed drafting changes which token is emitted. Drafts kept by the
rule: 3.0% of generated tokens at P = 0.5, 5.0% at P = 0.3. Diversity is what this costs; these tasks do not measure it.

`--relaxed-drafting` alone means 0.5: the smallest cost, +5% at temperature 0.6 and +6 to 10% at 1.0.

## Two-stage verify head

The verify window reads all 248,320 rows of the head for every column. Two stages avoid the full read:

- **Q8_0 head (NVFP4 pack), exact.** Each row is held as bit planes. A screen reads each row's block scales and bits 2 to 7, and
  bounds every logit with an interval that provably holds it. Rows whose upper bound reaches the column's K-th largest lower bound are
  scored exactly. Every consumer reads the exact head's values, so the result is lossless by proof. K is 1 for greedy, `top_k` for a
  sampled list of 64 or fewer, and 0 (all rows exact) otherwise. Exact rows per column on real inputs: K=1 2 on average; K=20 301;
  K=64 1,214.
- **Q6_K head (IQ3_S pack), approximate tail.** Every row is scored from a 2-bit copy. Rows within 4 of the 64th-best approximate logit
  are rescored exactly. The softmax tail outside them carries the copy's error (about 0.7 logit rms). Top-64 recall 99.97% to 99.98%
  at margin 4 on 3,614 real inputs.

Costs: the Q6_K head adds KLD 0.0022 [0.0018, 0.0025] (1.5%) and PPL 0.25% (IQ3_S, 100 chunks, 400 W + 180 W), with no argmax change on
25,500 rows. The Q8_0 two-stage head is 350 us per window against 439 us for the Q8_0 head (NVFP4, cold prose, 400 W + 180 W).
Greedy output with the tiers pinned matches the exact head token for token.

## Several cards

`gpu-mode peer` on two cards against one card (BF16 KLD through the decode path, 100 chunks, `--kv int8`, window 3): 0.06174 against
0.06221 (paired difference -0.0005 [-0.0013, +0.0004]), top-1 91.84% against 91.80%. On routed-only prompt chunks under `6,144`
tokens, the peer prompt share may accumulate its weighted expert outputs in FP32 (`PeerShare::Reduce`) at the fixed raw-return
expert split when that strictly lowers modeled layer time; that changes FP32 summation order only and is measured on the full
quality suite in [Qwen4-35B-A3B peer-side prompt reduction](../qwen4-35b-a3b-peer-reduce.md). A peer's prompt stages run each card's own
cuBLAS algorithms; `--diag-main-card-bits` gives them the main card's and the stages are then bitwise
([diagnostics](../../configuration/diagnostics.md)). `gpu-mode split` against `--diag-gpu-same` is bitwise under the same flag, tokens and logits.

## GDN split across two cards

With a peer card faster than the main card, each GDN mixer may be split by key head. The split changes reduction order, so output
changes in the last bits. Quality against the BF16 reference, swapped card order (peer at 400 W), NVFP4, 20 chunks, whole mixer against
split: PPL 2.3129 / 2.2999, KLD 0.07294 / 0.07262, top-1 92.94% / 92.96%. The paired KLD difference is -0.00032 ± 0.0014. With a
slower peer the split is not taken and output is bitwise the same as without it.

## Video input

A video reaches the encoder as transformers' Qwen3VLVideoProcessor prepares it. On four clips the sampled frames, canvas, groups and
timestamps are identical. The pixel values after normalisation are within one uint8 step: 0.016% and 0.007% of values are one step
off on 320x240 and 640x360 sources, 0.1% on a 720x358 one (40 of 14.9 M two steps). Frames convert to RGB with their own colour matrix, as PyAV's do.
What differs is the resize: the image path's Pillow-style bicubic against torchvision's float antialiased bicubic.

A group's two frames go through the patch embedding's two temporal taps apart (W0 a + W1 b, rel L2 6e-7 to 9e-7 against double
precision). A picture keeps the summed taps. In the prompt, the template's whole video marker
becomes per-group `<t seconds>` text and pads, as the processor at the model's release (transformers 4.57.1) writes it.

## Lossy routing flags

What the two flags do, on every MoE model: [quality](../quality.md#lossy-routing-flags). On Flash-Next they need the device-planned
MoE tail, and `--route-prior` adds LAMBDA to the router logit (the log probability of its softmax; bare 0.5).
`--route-tail-skip` alone is R 9 (k = 10).

Quality gate (100 chunks, 400 W + 180 W, int8 KV, both flags together) and prose decode:

| Pack | Flags | PPL | KLD mean | Same top-1 | Prose tok/s |
|---|---|---:|---:|---:|---:|
| IQ3_S | off | 3.382 | 0.1499 | 87.54% | 341.1 |
| IQ3_S | 1.5 / 7 | 3.437 | 0.1828 | 86.55% | 314.1 |
| NVFP4 | off | 3.304 | 0.0614 | 91.81% | 281.6 |
| NVFP4 | 1.5 / 7 | 3.616 | 0.2240 | 85.00% | 289.0 |
| NVFP4 | 16 / 1 | 4.422 | 0.4800 | 78.72% | 329.0 |
| Q8_0 | off | 3.282 | 0.0197 | 95.39% | 112.4 |
| Q8_0 | 16 / 1 | 8.873 | 1.2338 | 62.26% | 274.9 |

The flags' speed comes from fewer misses, so it grows with the share
of experts outside VRAM, and so does the error. The bare defaults are not measured.

When off-GPU experts spill to disk (`--resident-budget-gib 16 --expert-cache 100 --adapt-swaps 0`, ~93% disk spill, 255
teacher-forced `--serve score_top=256` rows against flag-off), `--route-tail-skip` shifts its per-token budget toward weak disk
misses (`skip 9`: KLD `0.1951 -> 0.1832`, `p99 3.41 -> 2.47`, `max 9.93 -> 8.57`, `top-5 98.0% -> 99.6%`; `skip 8`: KLD
`0.3207 -> 0.1333`, `p99 5.03 -> 2.07`, `max 8.55 -> 3.26`, `top-1 83.1% -> 89.4%`, beating rank-only `skip 9` on every quality
metric).
