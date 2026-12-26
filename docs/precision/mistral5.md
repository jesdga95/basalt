# Mistral 5 Nano precision

What the `mistral5` pack of Mistral 5 Nano Preview costs against the model as the vLLM reference runs it. The release is not
BF16: its routed experts are MXFP4, the format they were trained in, and no BF16 copy of them exists, so the pack's experts are
the release's own bits. The method is the [quality suite](quality-suite.md); the pack and its converter are in
[model file](../model-file/mistral5.md), the model in its [guide](../models/mistral5.md).

## Where each stage rounds

| Part | Format |
| --- | --- |
| Routed experts, and the MTP block's | MXFP4 (E2M1 codes, a power-of-two UE8M0 scale per 32 values), the release's nibbles and scales repacked bit for bit (ggml type 39); no gate matrix, an up and a down |
| Attention, shared experts, dense MLPs, the indexer's queries, the MTP input projection | MXFP8 (E4M3 codes, a UE8M0 scale per 32 values) under the scales the release stores, rounded once from BF16 |
| DeltaProduct projections, output head | MXFP8 with the smallest power-of-two scale per 32 values that brings the largest magnitude within 448, rounded once from BF16 |
| Routers, latent projections, decay and beta projections, the indexer's keys and head weights, token embedding | BF16 as stored |
| Vision tower matrices (layers, merger, adapter) | Q8_0 (int8 codes, an fp16 scale per 32 values), one rounding from BF16; the patch embedding stays BF16 |
| Norms, convolutions, residual logits, router biases, decay terms | F32 |
| DeltaProduct state | F32 |
| Attention cache | one FP8 (E4M3) row of 528 bytes and one indexer row of 132 bytes a position (the release's own FP8 rows); `--kv int8` stores the attention rows as int8 with the same scales |

Nothing is rounded twice: every MXFP8 tensor comes from the BF16 checkpoint in one step, and a pack holds one copy of each tensor.

- **Decode:** the MXFP8 projections and the routed experts on the card read 8-bit activations (q8_1: int8 codes with one
  scale per 32 values), quantized from the FP32 rows once a product. CPU experts use 8-bit inputs for the up projection.
  With all experts backed by RAM on one card and AVX2 + FMA or AVX-512 available, the column-major sparse `W_down` kernel
  reads the FP32 squared-ReLU hidden rows directly and skips zero columns. The dense CPU path rounds those rows to Q8_0.
  A second card quantizes an expert's input with the main card's own instruction sequence, so an expert gives the same rows on
  either card. A greedy reply can depend on expert placement because the CPU and GPU products round differently.
- **Output head in decode:** a greedy pick or a list of at most 64 tokens, on one card or a tensor pair, reads two stages.
  Every row is scored from a 2-bit copy, then the rows within 4 logits of the position's 64th best approximate score are
  scored exactly, with the whole head's bits; the other rows keep their approximate logits. The margin is measured, not
  a proven bound: `mx_vhead_parity` finds no row of the true top 64 left out. With pinned experts, one card gave the whole
  head's tokens in eight requests of 250 (greedy, seeded with four `top_k` settings, a JSON schema). Log probabilities,
  grammar redraws, copied logits and one-card batch windows read the whole head, so the scores below do too.
  On one card a `min_p` list with no `top_k` and no `top_p` reads the two stages as well: the rows within 7 logits of the best,
  which hold every token a `min_p` of 0.001 keeps, are scored exactly with a margin of 12: on
  synthetic rows the copy put one 9.3 further below the best than it is, its own error and the best row's together. Five seeded requests of 600
  tokens gave the whole head's tokens.
- **Prompt:** the MXFP8 projections are W8A8 products on the FP8 block-scaled tensor cores (activations rounded to E4M3 per 32
  values); the experts run grouped by expert against their MXFP4 bytes in place, with the same MXFP8 activations, except for the few pairs
  of a short read that the CPU computes ([Routed reads](#routed-reads)). Below compute
  capability 10.0 each 32 inputs of an expert's product sum in FP16, the weights halved so that no sum can overflow, and those
  sums add up in FP32: within 2.3e-4 of the summed magnitudes of a double reference. A read of 32 rows or
  fewer runs as decode windows. A prompt chunk's DeltaProduct scan sums a row's dot products of the state in a different order from a window's scan (all of
  a row's dots together, the steps' coupling from the rows' inner products), so a prompt's states and a window's differ in the last
  FP32 bits; both are within 1e-6 of an FP64 reference.
- **System prompt's checkpoint:** On one card, a text prompt with more than 128 tokens to read up to the system prompt's end is not
  split there: the checkpoint keeps the state the pass computed up to that row, and the first chat's logits do not depend on it.
  Other reads, and all with `--reproducible`, are split at that row. A chat that resumes runs its own rows in other passes than a
  full read, so its state and logits are rounded differently. Measured RTX 4090, KLD against the full read from the top 20:
  with 13 further rows 0.0066, where a split read gives 0.0015 (46 chats); with 493 or more 0.0086 against 0.0088, no
  difference measured (166 chats).
- **Indexer:** the scores that choose each row's best 2,048 keys use the FP8 indexer keys the release specifies; the attention
  itself reads the FP8 key and value rows.
- **Nucleus sampling** can sort up to 1,024 candidates for a single session with top-k disabled,
  `0 < top_p < 1` and `min_keep=1`. The cutoff uses the full vocabulary mass before min-p and temperature.
  If the list overflows, misses required mass or lands too close to the cutoff, the full sampler retries
  the whole window with the original logits and draw counters.
- **Drafting:** the MTP drafter only proposes; verify keeps what plain decoding would have produced, and the kernels' sums are in
  a fixed order per row, so a row's bits do not depend on the rows beside it. Greedy output is the same with drafting on or off
  and at any window width when the experts sit in the same places. A start with `--spec 0` loads no drafter, so its expert cache
  holds a different number of experts per layer than a drafting start, and the card and the CPU can round an expert differently.
  With `--route-tail-skip` this does not hold: what a decode window drops depends on all its rows, drafted ones included
  ([below](#route-tail-skip)).
- **Vision:** the encoder's matrices are Q8_0 in the pack and decoded to BF16 when a layer is staged on the card; the
  activations are BF16 with FP32 accumulation, so the products read BF16 values of the Q8_0 weights. The encoder's
  page-locked host copy (`host_bytes` in `vision.cpp`) is 1,777,876,992 B (1.656 GiB) for a Q8_0 pack and 3,341,893,632 B
  (3.112 GiB) for a pack made before the matrices were quantized, which still loads (its matrices are BF16 as stored). The
  device region a picture borrows rises from 0.853 GiB (BF16) to 0.878 GiB (Q8_0): the staging is still BF16 and the
  packed bytes are decoded through one raw buffer. Against one common float32 reference of the tower (the BF16 pack's
  weights), over three pictures: the BF16 pack's rows' cosine averages 0.9961 to 0.9986 and its relative L2 error is 0.036
  to 0.109; the Q8_0 pack's averages 0.9960 to 0.9972 and 0.068 to 0.086. The two packs' own rows differ by 0.081 to
  0.116 relative L2 and mean cosine 0.994 to 0.997. `tools/mistral5_vision_parity.py` scores a pack against `--ref-pack`'s
  weights and compares two runs' rows with `--pair`, so both packs are held against the same reference. Single rows of
  small norm sit lower than the mean. The answers to pictures are in [vision](../models/mistral5.md#vision). The quality
  suite scores text only and refuses a request with an image, so no KLD, top-1 or PPL number is quoted for the image
  path; the end-to-end check is the picture gate (`tools/mistral5_vision_gate.py`), which asks the same pictures of both
  packs and saves both answers for `--compare`.

## Quality against the reference

The reference is the release in Mistral's vLLM fork (commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3`, torch 2.14.0 with CUDA 13.0,
mistral_common 2.0.0rc1), BF16 activations and KV cache, eager mode, one H200 NVL, from the checkpoint revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`. The suite's 417 conversations (687,743 tokens, 491,059 assistant rows) were generated
by greedy decoding with the model thinking: Mistral's template has no setting that turns thinking off, so the prompts ask for
reasoning effort `low`, and the assistant rows include the `[THINK]` blocks. Token caps are four times the other models', and 359
of the conversations ended on their own. Because of the thinking, these numbers are not directly comparable with other models'.

The pack scores through the decode path that serves requests (`--spec 0`), on one RTX 5090 with `--kv fp8` (the default):

| Kind | KLD mean |
| --- | ---: |
| chat | 0.0067 |
| multi-turn | 0.0065 |
| code | 0.0042 |
| reasoning | 0.0019 |
| tools | 0.0039 |
| long | 0.0100 |
| **all** | **0.00601 ± 0.00016** |

Over the whole suite: top-1 agreement **97.32%**, PPL ratio **1.0053**. The error bar is the conversation bootstrap of the
[suite](quality-suite.md#design). Most of the weights are the release's own bits, and what the pack rounds (MXFP8 under the release's block
scales) is the format the model was trained in.

`--kv int8` and a second card (`--gpu-mode peer`) are not scored here; the peer's experts are the same bits and compute on the
card in the same way as the main card's.

## Expert profile

`--expert-profile data/profiles/mistral5-72x512.prof` (**changes output**, off by default) starts with the experts on the card
that 28 held-out prompts used most, instead of the file's own order. The weights are the same, but the card and the CPU round an
expert's products differently, so another placement gives other output. The whole suite on an 8 GB RTX 4070 laptop, paired with
two runs without the profile:

| | with the profile | without | without, second run |
|---|---:|---:|---:|
| Mean KLD | 0.005907 ± 0.000158 | 0.005868 ± 0.000156 | 0.005860 ± 0.000155 |
| KLD increase with it, paired | | +0.000039 ± 0.000018 | +0.000047 ± 0.000017 |
| Top-1 agreement | 97.316 ± 0.062 % | 97.328 ± 0.060 % | 97.325 ± 0.061 % |
| PPL ratio | 1.005204 ± 0.000201 | 1.005204 ± 0.000193 | 1.005164 ± 0.000188 |

The two runs without it differ by 0.000008 ± 0.000019.

## Routed reads

A read of at most 2,048 rows, one chunk a pass, on one card with MXFP4 experts copies in only the experts its rows chose
([Prompt and decode](../models/mistral5.md#prompt-and-decode)). An expert off the card that at most eight of a layer's pairs chose
runs on the CPU, with a decode window's arithmetic, so which experts sit on the card moves the rounding of these reads, as it does
in decode. Without that share the reads give the same bits as copying every expert.
Scored against the decode windows over the last 256 rows of 40 texts of 600 to 2,040 tokens (code, documentation, logs; `sm_89`,
24 GB, ± one standard error):

| | every expert | routed | paired difference |
|---|---:|---:|---:|
| Mean KLD | 0.00560 | 0.00557 | −0.00003 ± 0.00011 |
| Top-1 agreement | 96.71 % | 96.67 % | |

## Tight staging

With `--prompt-tight-staging` (off by default), a card without room for the prompt path's expert staging keeps a long prompt
in chunks where a smaller staging fits (and the pack has MXFP4 experts or there is a second card); the default reads it in
16-row decode windows. The chunks round activations as [Prompt](#where-each-stage-rounds)
says, the windows as Decode says, so the flag moves the output further from the reference. Scored paired on the 27 of the
suite's 417 conversations whose first turn is over 320 tokens (44,355 assistant rows), on an 8 GB RTX 4070 laptop:

| | default | `--prompt-tight-staging` |
|---|---:|---:|
| Mean KLD | 0.00483 ± 0.00040 | 0.00612 ± 0.00062 |
| Top-1 agreement | 97.84 ± 0.15 % | 97.55 ± 0.19 % |
| PPL ratio | 1.0044 ± 0.0006 | 1.0062 ± 0.0007 |

Paired, with the flag against without: mean KLD +0.00129 ± 0.00027, top-1 −0.29 ± 0.08 points.

## Route tail skip

`--route-tail-skip [R]` (**changes output**, off by default, one card) drops an expert no GPU holds when no row of a decode
window ranks it among its top R ([what it does](quality.md#lossy-routing-flags)). On the same reference, assistant rows, the two
change columns paired with the flag off on the same rows (the off row is this comparison's own run):

| R | KLD mean | Top-1 | PPL ratio | KLD increase | Top-1 change, points | Entries dropped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 0.00605 ± 0.00016 | 97.32% | 1.0053 | | | 0 |
| 9 | 0.00658 ± 0.00017 | 97.19% | 1.0058 | +0.00055 ± 0.00004 | -0.13 ± 0.02 | 1.2% |
| 8 | 0.00748 ± 0.00019 | 97.04% | 1.0069 | +0.00142 ± 0.00005 | -0.28 ± 0.02 | 2.6% |
| 6 | 0.01071 ± 0.00028 | 96.49% | 1.0105 | +0.00465 ± 0.00016 | -0.83 ± 0.03 | 5.6% |
| 4 | 0.01793 ± 0.00051 | 95.57% | 1.0196 | +0.01187 ± 0.00042 | -1.75 ± 0.05 | 9.1% |
| 2 | 0.03959 ± 0.00124 | 93.67% | 1.0431 | +0.03354 ± 0.00121 | -3.65 ± 0.09 | 13.8% |

What is dropped depends on which experts the card holds and on how wide the windows are, so on the drafter and the context
length, not only on R. The suite scores without a drafter; serving runs with one, at R = 4, dropped 13.4% to 14.1% of all
entries against 9.1% here, so the cost there can be higher than this table's. The R = 9 row, the flag alone, is a later run
against its own flag-off arm (mean KLD 0.00603).

A card that holds fewer experts drops far more at the same R, and loses far more for it. On an 8 GB card, which holds 18 of
512 experts a layer (the table's card held 189), a slice of 21 conversations (26,133 rows) scored mean KLD 0.0054 with the
flag off, 0.0103 at R = 8, 0.024 at R = 6 and 0.057 at R = 4, dropping 8%, 18% and 30% of all entries, for a decode gain of
1.06x, 1.17x and 1.24x. That build also had a change to prompt reads that is not in this version; reads are never filtered.
The table's card held to 173 a layer (`--expert-cache 5017`) loses a little more at each R: against 0.0060 off, mean KLD 0.0077,
0.0112 and 0.0194 at R = 8, 6 and 4, top-1 -0.32, -0.90 and -1.91 points, dropping 2.9%, 6.3% and 10.0%.

Decode against the flag off (`basalt-bench -t conv,struct,prose -r 2 --seed 1`, which drafts; 191 of 512 experts a layer on the
card; each setting run twice in mirrored order):

| R | conv | struct | prose | Entries dropped |
| --- | ---: | ---: | ---: | ---: |
| 9 | 1.04x | 0.99x | 1.01x | 1.1% |
| 8 | 1.08x | 1.01x | 1.03x | 2.6% |
| 6 | 1.16x | 1.02x | 1.09x | 6.0% |
| 4 | 1.27x | 1.05x | 1.14x | 11.0% |
| 2 | 1.30x | 1.11x | 1.17x | 18.5% |

R = 9, the flag alone, gains nothing to speak of. Prompt reads are unchanged (timed at R = 4).

## Tensor mode

`--gpu-mode tensor` ([GPUs](../configuration/gpus.md#tensor-mode)) splits each layer between two cards and sums the halves:

- **Decode sums:** over P2P each card rounds its FP32 partial to BF16 the same way and the two are added card 0's first,
  so both cards hold the same bits after every sum; over the host link the partials cross in FP32 and add card 0's first.
  The halves split each product's dot products in another order than one card's kernels, so a few elements land one BF16 ulp
  apart from a one-card run, and later layers carry that as any reordering would.
- **Experts:** each routed expert is computed whole on the card or the CPU that holds it (the same q8_1 up activations and,
  on an AVX2 or AVX-512 host with column-major sparse `W_down`, direct FP32 down accumulation as on one card), so which experts sit
  where changes the rounding as it does on one card.
- **Prompt:** chunks of 64 rows or more scan the DeltaProduct state in BF16 on the tensor cores, 16 rows at a time (about
  3e-3 relative state error against FP64, where one card's FP32 scan is within 1e-6); smaller chunks and strip tails under
  64 rows fall back to the FP32 scalar scan. Over P2P the residual is split by rows: each card adds its own FP32 partial to
  the other's 8-bit (block-32) partial, one rounding per update; over the host link the partials cross in BF16. The latent
  scatter-add of the routed experts uses FP32 atomics, so two runs of the same prompt can differ below 2e-6 while both cards
  stay bitwise the same within a run.
- **Drafting:** greedy output is the same with drafting on or off; `mistral5_tp2_parity` checks `--spec 4` against
  `--spec 0` token for token, including a full 32-row verify window, and one card against two on the logits.

Scored on the full 417-conversation suite (`--gpu 0,1 --gpu-mode tensor --kv fp8 --spec 0`, 491,059 assistant rows,
`--quality-max-context 34000`): mean KLD **0.006056 ± 0.000162**, top-1 agreement **97.29 ± 0.06%**, PPL ratio
**1.005346 ± 0.000207** (within 0.2σ of one card's 0.00601 ± 0.00016). On the 21-conversation `--smoke` subset (26,133 rows),
`--kv int8 --spec 0` scores KLD **0.004800 ± 0.000390** (top-1 97.44 ± 0.23%, PPL ratio 1.003986 ± 0.000701) in tensor mode
and **0.004842 ± 0.000395** (top-1 97.39 ± 0.21%) on one card; one-card `--kv fp8 --spec 0` with column-major sparse `W_down`
scores **0.005252 ± 0.000405** (top-1 97.35 ± 0.20%) against **0.005370 ± 0.000414** (top-1 97.32 ± 0.25%) with q8_1 CPU down
activations.

### AVX2 CPU experts

On a Core Ultra 9 285K and one RTX 5090 at 475 W, the same 417 conversations were scored with 5,600 GPU expert
copies across 28 layers, FP8 KV, `--spec 0` and a 34,000-token context. The comparison uses the assistant reference,
top 256 and 2,000 conversation bootstrap resamples. Each ± is one standard error.

| CPU down projection | Mean KLD | Top-1 agreement | PPL ratio |
| --- | ---: | ---: | ---: |
| Dense Q8_0 | 0.006014 ± 0.000158 | 97.279% ± 0.061% | 1.005329 ± 0.000206 |
| Sparse FP32 | 0.005993 ± 0.000162 | 97.294% ± 0.060% | 1.005337 ± 0.000196 |

The paired changes were −0.000020 ± 0.000022 KLD and +0.015 ± 0.020 percentage points of top-1 agreement.
The scorer bounds missing reference IDs by the last logged probability on each row. The column-major layout also
changes the GPU decode and prompt kernels, so these scores cover the complete layout change.

## Reproduce

```sh
basalt-bench --model Mistral-5-Nano-Preview-MXFP4.basalt --quality ref_mistral5_nano_assistant.safetensors --quality-max-context 34000
```

The reference file and corpus are the `mistral5-nano-preview/` folder of
[jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) ([scoring a pack](quality-suite.md#score-a-basalt-pack)).
