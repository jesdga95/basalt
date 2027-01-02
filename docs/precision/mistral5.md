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
| Vision tower, merger, adapter | BF16 as stored |
| Norms, convolutions, residual logits, router biases, decay terms | F32 |
| DeltaProduct state | F32 |
| Attention cache | one FP8 (E4M3) row of 528 bytes and one indexer row of 132 bytes a position (the release's own FP8 rows); `--kv int8` stores the attention rows as int8 with the same scales |

Nothing is rounded twice: every MXFP8 tensor comes from the BF16 checkpoint in one step, and a pack holds one copy of each tensor.

- **Decode:** the MXFP8 projections and the routed experts on the card read 8-bit activations (q8_1: int8 codes with one
  scale per 32 values), quantized from the FP32 rows once a product. CPU experts use 8-bit inputs for the up projection.
  With all experts backed by RAM on one card (including mixed-home single-GPU tiers where GPU homes and RAM together
  hold the layer with no file tier) and AVX2 + FMA or AVX-512 available, the column-major sparse `W_down` kernel
  reads the FP32 squared-ReLU hidden rows directly and skips zero columns. The dense CPU path rounds those rows to Q8_0.
  A second card quantizes an expert's input with the main card's own instruction sequence, so an expert gives the same rows on
  either card. A greedy reply can depend on expert placement because the CPU and GPU products round differently.
  This also applies when automatic placement moves work to temporary GPU copies during a reply.
  Copying the drafter's RAM experts can change its proposals. The target still verifies every token.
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
  values); the experts run grouped by expert on the int8 tensor cores against their MXFP4 bytes in place. The fused
  squared-ReLU MXFP8 epilogue uses `tanh.approx.f32` (matching the SwiGLU softcap epilogue, within 1 E4M3 ulp of FP32
  `tanhf` followed by `quantize_tokens`). In a routed
  read ([the model page](../models/mistral5.md#prompt-and-decode)) the experts the CPU computes read q8_1 activations from the
  FP32 latent rows as in decode, so their pairs round as decoded rows do. Which reads are routed ones depends on measured
  times, as the split of the experts does. Short reads run as decode windows, how short depends on the placement
  ([the model page](../models/mistral5.md#prompt-and-decode)). A prompt chunk's DeltaProduct scan sums a row's dot products of
  the state in a different order from a window's scan (all of a row's dots together, the steps' coupling from the rows' inner
  products), so a prompt's states and a window's differ in the last FP32 bits; both are within 1e-6 of an FP64 reference.
- **Indexer:** the scores that choose each row's best 2,048 keys use the FP8 indexer keys the release specifies; the attention
  itself reads the FP8 key and value rows. Above 262,144 visible keys, eligible groups of 128 prompt
  queries estimate a cutoff per row from a sample. Above 524,288 keys a single 32-query panel also qualifies.
  Each query scores every visible key and keeps a prefix of the score order, breaking ties by position.
  A short or overflowing list triggers full selection for that row. The chosen positions stay in ascending order.
- **Nucleus sampling** can sort up to 1,024 candidates for a single session with top-k disabled,
  `0 < top_p < 1` and `min_keep=1`. The cutoff uses the full vocabulary mass before min-p and temperature.
  If the list overflows, misses required mass or lands too close to the cutoff, the full sampler retries
  the whole window with the original logits and draw counters.
- **Drafting:** the MTP drafter only proposes; verify keeps what plain decoding would have produced, and the kernels' sums are in
  a fixed order per row, so a row's bits do not depend on the rows beside it. Greedy output is the same with drafting on or off
  and at any window width when the experts sit in the same places. A start with `--spec 0` loads no drafter, so its expert cache
  holds a different number of experts per layer than a drafting start, and the card and the CPU can round an expert differently.
- **Vision:** the encoder runs its BF16 weights with BF16 activations and FP32 accumulation. Against a float32 reference of the
  same tower on the CPU, the rows' cosine averages 0.993 to 0.9999 over a picture (relative L2 error 0.01 to 0.13, growing with
  the number of patches); the same tower run in BF16 in torch lands about twice as far from the float32 rows as the engine does.
  Single rows of small norm sit lower than the mean. The answers to pictures are in [vision](../models/mistral5.md#vision).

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

`--kv int8` and a second card (`--gpu-mode peer`) are not in the table above; the peer's experts are the same bits and compute
on the card in the same way as the main card's.

The prompt row path's 1,024-row cutoff was scored paired on the full suite against the build with the 320-row cutoff, both on
unfrozen high-residency peer placement (the eligible window path; promotions active) with `--kv fp8` and the same reference:
mean KLD 0.005995 ± 0.000160 against 0.006046 ± 0.000157 (paired A-B
+0.000051 ± 0.000019), top-1 agreement 97.3030 ± 0.0609% against 97.3034 ± 0.0601% (paired difference +0.0004 ± 0.0097
percentage points), PPL ratio 1.00534 ± 0.000208 against 1.00543 ± 0.000202. KLD is lower and top-1 is the same within the
paired error bar. This scoring covers the changed-output path on unfrozen high-residency peer placement; single card, tensor
mode, `--diag-tier-frozen` and low-residency peer placements keep the 320-row cutoff and the existing row path, so their
output does not change.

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
  the other's 8-bit (block-32) partial, one rounding per update. Over the host link the partials cross in BF16.
  In sequence-parallel prefill each card sums its weighted expert outputs in FP32 in a fixed order by routing slot.
- **Drafting:** greedy output is the same with drafting on or off; `mistral5_tp2_parity` checks `--spec 4` against
  `--spec 0` token for token, including a full 32-row verify window, and one card against two on the logits.

Scored on the full 417-conversation suite (`--gpu 0,1 --gpu-mode tensor --kv fp8 --spec 0`, 491,059 assistant rows,
`--quality-max-context 34000`): mean KLD **0.006056 ± 0.000162**, top-1 agreement **97.29 ± 0.06%**, PPL ratio
**1.005346 ± 0.000207** (within 0.2σ of one card's 0.00601 ± 0.00016). On the 21-conversation `--smoke` subset (26,133 rows),
`--kv int8 --spec 0` scores KLD **0.004800 ± 0.000390** (top-1 97.44 ± 0.23%, PPL ratio 1.003986 ± 0.000701) in tensor mode
and **0.004842 ± 0.000395** (top-1 97.39 ± 0.21%) on one card; one-card `--kv fp8 --spec 0` with column-major sparse `W_down`
scores **0.005252 ± 0.000405** (top-1 97.35 ± 0.20%) against **0.005370 ± 0.000414** (top-1 97.32 ± 0.25%) with q8_1 CPU down
activations.

In a [paired P2P run](https://github.com/jesdga95/basalt/pull/5504#issuecomment-8230071506) with FP8 KV and drafting off,
27 of 417 conversations used sequence-parallel prefill. Across all 491,059 assistant rows, the fixed order scored
KLD 0.006045 ± 0.000163, top-1 97.2948 ± 0.0632% and PPL ratio 1.005391 ± 0.000212. Against atomic accumulation
at the same starting placement, the paired changes were −0.000014 ± 0.000014 KLD and +0.0102 ± 0.0109 percentage points of top-1 agreement.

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

### Sparse column-major `W_down` for VRAM homes

With fixed mixed homes (`150` VRAM / `362` RAM per layer, `--diag-tier-frozen`, FP8 KV, `--spec 0`, RTX 5090 at 475 W,
CUDA 13.3, 417 conversations / 491,059 scored assistant rows against `ref_mistral5_nano_assistant.safetensors`,
2,000 conversation bootstrap resamples), permuting the VRAM homes to the column-major layout lets them use
`mxfp4_down_sparse.cuh` instead of the row-major dense kernel:

| Metric | Row-major dense (`main`) | Column-major sparse (VRAM homes) | Paired delta |
| --- | ---: | ---: | ---: |
| Mean KLD | 0.00599909 ± 0.00015932 | 0.00600937 ± 0.00015746 | +0.00001028 ± 0.00002352 |
| Top-1 agreement | 97.32089% ± 0.05968% | 97.30582% ± 0.05940% | −0.01507 ± 0.01874 pp |
| PPL / BF16 | 1.005266 ± 0.000186 | 1.005458 ± 0.000200 | +0.01909 ± 0.01061% relative |

KLD and top-1 match within noise; relative PPL increases by about 1.8 standard errors. Because
`mxfp4_down_sparse.cuh` accumulates full 32-element blocks in `int32` across contiguous group order (while the dense
kernel reduces 16-element half-blocks in lane-interleaved order), this is not bitwise equivalent and greedy output can
diverge on mixed homes (4 of 6 prompts diverged at `150/362`; copies-only `512` RAM / `150` copies matched all 747
tokens). Pinned ABBA decode latency at 475 W (ms/window): conversation `7.343 → 5.778`, structured `9.908 → 7.340`,
prose `5.813 → 4.362`.

### Approximate tanh in the squared ReLU, and weighted copy slots beside the homes

These runs also read prompts with a chunk-16 tensor-core DeltaProduct scan, which is not part of this path: they bound the
approximate tanh, the fused prompt kernels and the copy slots together with it. Scored across all 417 conversations (`493,592` raw rows, `491,059` scored assistant rows, zero target exclusions for
PPL, `--max-context 36864 --prompt-cache 0 --spec 0 --kv fp8`, `score_top=256`, `ppl_t=16`, `2,000` paired conversation
bootstrap resamples against `ref_mistral5_nano_assistant.safetensors` SHA-256
`d4d448ec63c1a6eb5415fc2d46d8449e8f35dcda899d12b7015999d71a532f76` on `Mistral-5-Nano-Preview-MXFP4.basalt` SHA-256
`a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200`, RTX 5090 32 GB, Linux `sm_120`):

- **Active mixed-home placement** (`3ee1e4fb6` vs `0e9bbfa64`, CUDA 13.4; both arms `233` VRAM homes + `279` RAM
  experts per layer; baseline `532` uniform copy slots (`252/layer`, `86.80%` decode hit rate) → candidate `1,484`
  weighted copy slots (`286/layer [241..397 weighted]`, `27` prompt `ext_` loans of `1.80 GiB`, `94.00%` decode hit
  rate); missing reference IDs bounded by row minimum `2,735,457` / `2,737,586`; prompt `2,529.8 → 3,342.5 tok/s`,
  decode `457.2 → 553.9 tok/s`):

| Metric (mixed-home, 491,059 assistant rows, 417 convs) | Baseline (`3ee1e4fb6`) | Candidate (`0e9bbfa64`) | Paired delta (`B − A`) |
| --- | ---: | ---: | ---: |
| Mean KLD | `0.006007 ± 0.000161` | `0.006026 ± 0.000159` | `+0.000019 ± 0.000022` (`+0.86σ`) |
| Top-1 agreement | `97.3013% ± 0.0600%` | `97.3030% ± 0.0598%` | `+0.0016 ± 0.0203 pp` (`+0.08σ`) |
| PPL / BF16 | `1.005422 ± 0.000200` | `1.005322 ± 0.000197` | `PPL(B)/PPL(A) = 0.999900 ± 0.000095` |

- **Copies-only placement** (`381f15bc4` vs `0e9bbfa64`, CUDA 13.3, 475 W; both arms `512` RAM homes + `285` GPU copies
  per layer; missing reference IDs bounded by row minimum `2,738,150` / `2,739,599`):

| Metric (copies-only, 491,059 assistant rows, 417 convs) | Baseline (`381f15bc4`) | Candidate (`0e9bbfa64`) | Paired delta (`B − A`) |
| --- | ---: | ---: | ---: |
| Mean KLD | `0.006033` | `0.006027` | `−0.000006 ± 0.000014` |
| Top-1 agreement | `97.2889%` | `97.3066%` | `+0.0177 ± 0.0112 pp` |
| PPL / BF16 | `1.005416 ± 0.000205` | `1.005387 ± 0.000203` | `PPL(B)/PPL(A) = 0.999971 ± 0.000055` |

All paired deltas are within noise on both active mixed-home and copies-only placements. On a pinned fixed-placement
control (`--diag-tier-frozen --expert-cache 6272`, `224` VRAM + `288` RAM, 21 smoke conversations / `26,133` assistant
rows), decode scoring is bit-exact (`Δ KLD = 0.000000`, `Δ top-1 = 0.0000 pp`, `PPL(B)/PPL(A) = 1.000000`,
`max|Δlogp| = 0`).

### Chunk-16 tensor-core GDP prompt scan

Built for `sm_120a`/`sm_121a` (`BASALT_CUDA_ARCH_A`) and runtime-gated on `major >= 9` and `>= 77,632` B opt-in shared
memory, `PromptPath` runs the chunk-16 BF16 tensor-core WY scan (`gdp_scan_tc_prompt`) in place of `gdp_gram` plus the
FP32 `gdp_scan_prompt` kernel when opt-in shared memory and strip scratch are available. Because the WY scan accumulates
in BF16 on the tensor cores rather than FP32, outputs are not bitwise identical to the FP32 scan. Scored on the full
417-conversation quality suite (`max-context 36000`, `491,059` assistant rows, `0` rows outside top-K, against
`ref_mistral5_nano_assistant.safetensors`, SHA-256 `d4d448ec63c1a6eb5415fc2d46d8449e8f35dcda899d12b7015999d71a532f76`,
2,000 conversation bootstrap resamples), comparing `main` `79c7003ce` (A, including `#4624` and `#4697`) against the
combined `#4624 + #4626` merge `f2332a25f` (B). Engine flags: `--gpu 0,1,2 --gpu-mode peer --peer-reserve-mib 600,600
--kv fp8 --spec 4 --diag-tier-frozen --prompt-cache 0 --ppl-t 32 --top 256`, with pinned placement of `275` main copies
(`24.82 GiB`), `403` second-card experts (`4,437` on RTX 5080, `153` per layer across `29` layers; `7,250` on RTX 3090,
`250` per layer across `29` layers), `109` RAM, `0` file, and `0.0%` CPU lookups. Power limits: RTX 5090 at 500 W,
RTX 5080 at 280 W, and RTX 3090 at 280 W with its FP16 Tensor Core rate unlocked. In this `sm_120` build, `gdp_scan_tc`
compiles as `sm_120a` and runs exclusively on the lead RTX 5090 (the RTX 3090 peer is `sm_86`).

Over all `417` conversations (`491,059` assistant rows), Arm A scores KLD `0.006018 ± 0.000157`, top-1
`97.3123 ± 0.0599%`, and PPL/ref `1.005340 ± 0.000206`; Arm B scores KLD `0.006023 ± 0.000157`, top-1
`97.3138 ± 0.0605%`, and PPL/ref `1.005355 ± 0.000208`. All `393/393` non-dispatched conversations (`390` non-triggered
and `3` fallback-only) are byte-identical, while all `24/24` dispatched conversations differ as expected:

| Subset | Convs (rows) | Byte check | KLD `B - A` (SE, 95% CI) | top-1 `B - A` pp (SE, 95% CI) | `PPL_B / PPL_A` (95% CI) |
| --- | --- | --- | --- | --- | --- |
| All `417` | `417` (`491,059`) | `24` diff / `393` id | `+0.000006 ± 0.000009` (`[-0.000010, +0.000025]`) | `+0.001425 ± 0.004899` (`[-0.008328, +0.010733]`) | `1.000015` (`[0.999946, 1.000078]`) |
| Dispatched (`20` short + `4` long, `800` dispatches) | `24` (`37,482`) | `24/24` diff | `+0.000075 ± 0.000116` (`[-0.000147, +0.000298]`) | `+0.018676 ± 0.063862` (`[-0.100797, +0.153190]`) | `1.000192` (`[0.999360, 1.001033]`) |
| Short dispatched (`<410`) | `20` (`31,825`) | `20/20` diff | `+0.000077 ± 0.000134` (`[-0.000180, +0.000350]`) | `+0.003142 ± 0.071943` (`[-0.132610, +0.148174]`) | `1.000028` (`[0.999090, 1.000956]`) |
| Long all (`410..416`) | `7` (`12,530`) | `4` diff / `3` id | `+0.000027 ± 0.000107` (`[-0.000192, +0.000218]`) | `+0.047885 ± 0.073642` (`[-0.072823, +0.210065]`) | `1.000503` (`[0.999826, 1.001462]`) |
| Long dispatched (`410..413`) | `4` (`5,657`) | `4/4` diff | `+0.000060 ± 0.000229` (`[-0.000435, +0.000423]`) | `+0.106063 ± 0.155774` (`[-0.153092, +0.460059]`) | `1.001115` (`[0.999670, 1.002474]`) |
| Fallback-only (`414..416`, `192` fallbacks) | `3` (`6,873`) | `3/3` id | `+0.000000` | `+0.000000` | `1.000000` |
| Non-triggered (`prefill_n <= 320`) | `390` (`446,704`) | `390/390` id | `+0.000000` | `+0.000000` | `1.000000` |

Every 95% CI spans zero across all subsets. In this combined run, `scan_fork` ran on the 20 short triggered conversations
(`152..228`, `35 MiB` owned `scan_fork` plus `15 MiB / 32` chunks owned `gdp_scan_tc`) and did not run on `410..416`.
On `410..413`, `gdp_scan_tc` took `62 MiB / 128` chunks owned (`4/7` dispatched, updating the earlier standalone 5-of-7
split). On `414`, `415`, and `416` (`prefill_n` `24,539`, `28,505`, and `31,051`), `plan_gdp_tc()` returned
`GdpTcMode::None` because `protect == false` blocked loan-tail use (leaving `145 MiB` of the loan tail unused by TC)
and spare owned VRAM above `free_floor() + kMargin` was below the `62.3 MiB` (`128`-chunk) strip requirement, so
`414..416` fell back cleanly to the FP32 scan and stayed byte-identical. Since then the strip also comes from the unused
end of an unprotected loan, so such reads, and long reads on a card that is filled with experts, take the tensor-core
scan as well. FP32 scan (A) against this one (B) on one card, all `417` conversations, frozen homes (`205` of `512`), `410..416`
all dispatched: KLD `0.006015` and `0.006005` (paired `A - B` `+0.000010 ± 0.000012`), top-1 `97.305%` and `97.313%`, PPL/ref
`1.005077` and `1.005140`. Merge `3506daee6` of `main` `769c099dd` leaves the kernels, planner, headers, and tests identical (moving
`PromptPath::gdp_input()` into `prompt_gdp_tc.cpp` and masking `loan_pool` inside `alloc_gdp_tc_buf()`), merge `0dabb3534` of `7700800c5` only trims one blank line
and tightens one comment line in `prompt.cpp`, and merging `main` `2f74f9bdb` moves `PromptPath::gdp_input()` into
`prompt_products.cpp` (removing the duplicate copy from `prompt_gdp_tc.cpp`); the routed-read path from `769c099dd`
stays disabled under both `--gpu-mode peer` and `--diag-tier-frozen`.

### Narrower TP wire payloads: FP8 stream and BF16 latent trials, rejected

The instrumented publish-to-observe interval (sender publish stamp to receiver observation, so it
includes receiver-side polling delay rather than link transit alone) scales with window width
(stream-step medians 2.05 µs at 1 row, 13.8 µs at 32 rows; timing and padding runs at the same
450 W limit as below). Adding dummy peer writes to the stream-step and latent exchanges at fixed geometry
(the receiver consumed no larger message) dropped struct throughput far more than conv or prose
(same binary, pad off vs on, at ×8 pad bytes: struct −39%, conv −1%, prose −6%). Two narrower wire formats were built and measured
on a diagnostic branch (not submitted; base `ed38f613f`; control sha256 `ec97ec2510f3...`, FP8 candidate
`0e8db827c2db...`, BF16-latent candidate `dd7d87cb8539...` — the quality arms below were collected with
those three binaries respectively); both arms below are tensor mode on dual
RTX 5090 at 450 W (`--kv int8`, pinned placement `512` experts/layer frozen, `--max-context 34000`),
scored teacher-forced at `ppl_t=16` over all 417 conversations (491,059 assistant rows) against
`ref_mistral5_nano_assistant.safetensors` (SHA-256 `d4d448ec63c1a6eb5415fc2d46d8449e8f35dcda899d12b7015999d71a532f76`),
2,000 paired conversation bootstrap resamples. The current wire scores KLD `0.005462 ± 0.000147`, top-1
`97.436 ± 0.058%`, PPL ratio `1.004600 ± 0.000187` in this setup.

- **FP8 stream wire** (rows >= 8 only: E4M3 words with a per-32-values E8M0 scale carried in
  epoch-tagged side words): ABBA fixture throughput struct `2434.2 -> 2556.7` tok/s (+5.0%; struct token
  counts differed, 7452 vs 7442 — the aggregate mixes decode speed with different generation and does
  not by itself establish faster windows), prose effectively flat (−0.04%).
  Paired quality fails decisively: KLD `0.008537 ± 0.000220` (paired `A - B = -0.003074 ± 0.000085`),
  top-1 `96.751 ± 0.073%` (paired `A - B = +0.006853 ± 0.000287`), PPL ratio `1.008672 ± 0.000282`.
  E4M3 rounding (3 mantissa bits; block scaling and wire handling changed with it) is a plausible
  contributor, and rows>=8 dispatch also breaks the rule that a row's output
  must not depend on the window width it arrived in. Any retry must also fix: 24-bit epoch tags wrap
  (a stale scale can latch, and an untouched slot matches tag `0xffffff` at infinite scale), scale
  words must not overlap the BF16 footprint at small strides, and nonfinite partials must not be
  silently zeroed. Rejected.
- **BF16 latent wire** (the 768-wide latent exchange, FP32 to BF16 at every width, same signal
  protocol): ABBA fixture throughput struct `2432.3 -> 2471.6` tok/s (+1.6%; struct tokens 7451 vs 7442),
  conv −2.3%, prose +0.1% — below the trial
  criterion (>=3% on at least two fixtures, no prefill regression).
  Paired quality: KLD `0.005517 ± 0.000150` rises by `0.000055 ± 0.000022` over the current wire
  (~2.5 paired standard errors, outside the paired bar; both KLD and top-1 must pass), top-1
  `97.452 ± 0.056%` (paired `A - B = -0.000159 ± 0.000181`, within its bar), PPL ratio
  `1.004689 ± 0.000196`. Rejected on both gates; an independent speed gain alone would not make it
  adoptable without also passing the paired KLD bar.

## Lossy routing flags

What the flags do and why both should be set together: [quality](quality.md#lossy-routing-flags).

The table below serves as a recommendation for choosing flag values on 16 GB VRAM systems, since setting either flag alone or using uncoordinated values gives worse results than the pairs in the table.

**Measured system and setup:** `RTX 5060 Ti` (`16 GiB` VRAM at `180 W`, `PCIe 3.0 x8`, `6.9 GB/s` host-to-device), `Intel Xeon CPU E5-2696 v4, 22 cores` (`57.5 GB/s` RAM read), running the MXFP4 pack with `--gpu 1 --max-context 262144 --vram-reserve-mib 0 --kv fp8 --vision --spec 3 --pool-workers 21` (unseeded `basalt-bench`).

In every row below, `VRAM lookups`, `conv (tok/s)`, `struct (tok/s)`, and `prose (tok/s)` are the arithmetic means of four unseeded `basalt-bench -t conv,struct,prose --spec 3` runs with `--pool-workers 21` (starting with both flags off at `0`, `0`). `KLD`, `Same top-1`, and `PPL` are measured from the full 417-conversation / 491,059-row assistant quality suite (`ref_mistral5_nano_assistant.safetensors`, `--quality-max-context 34000`, `--spec 3`, `--pool-workers 21`; BF16 reference `1.2776` PPL).

| `--route-tail-skip-share` | `--route-substitution-gap` | KLD | Same top-1 | PPL | VRAM lookups | conv (tok/s) | struct (tok/s) | prose (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `0` | `0.0060` | `97.30%` | `1.2843` | `78.2%` | `111.47` | `433.59` | `114.63` |
| `0.107` | `0.0135` | `0.0162` | `95.68%` | `1.2989` | `88.6%` | `122.84` | `467.72` | `120.03` |
| `0.204` | `0.04` | `0.0409` | `93.28%` | `1.3351` | `94.6%` | `123.77` | `482.24` | `124.69` |
| `0.312` | `0.04` | `0.0716` | `91.27%` | `1.3822` | `95.9%` | `130.38` | `494.33` | `127.23` |
| `0.47` | `0.0235` | `0.1557` | `87.39%` | `1.5144` | `97.0%` | `133.18` | `504.34` | `127.84` |

Throughput increases and effective per-step decode latency decreases monotonically across every successive row on all three fixtures (`conv` `17.13 → 15.68 → 14.87 → 14.49 → 14.14 ms/window`, `struct` `26.23 → 24.07 → 23.19 → 22.23 → 21.19 ms/window`, `prose` `15.19 → 14.68 → 14.21 → 13.87 → 13.58 ms/window`).

- **Optimized for `prose` at low KLD and `conv` at higher KLD:** rows 2–3 optimize `prose` decode speed because Mistral spends a particularly large share of generation time in Thinking, whose token dynamics are closest to `prose`. Rows 4–5 optimize `conv` decode speed because in this higher-KLD region raising KLD further yields no meaningful gain for `prose` while still accelerating `conv` decode.
- **16 GB VRAM system vs other VRAM budgets:** this table was adjusted for 16 GB VRAM system (109/512 experts in VRAM). On systems with larger total VRAM, more experts remain GPU-resident, so speedups will be significantly lower, while the KLD increase will also be smaller. Conversely, running with less available VRAM or a larger `--vram-reserve-mib` (including the default `512 MiB` vs `0` here) keeps fewer experts in VRAM, so speedups will be higher than shown in the table, while the KLD increase will also be larger.
- **Weaker CPUs:** on systems with weaker CPUs than the measured host, the decode speedup is larger than shown in the table.
- **Setup (`--spec 3`, `--pool-workers 21`, and `--max-context 262144`):** `--spec 3` is used because it delivers slightly higher generation speed on this system, and `--pool-workers 21` pins one worker per remaining physical core alongside the host loop thread. `--max-context 262144` is much closer to realistic model usage, and on a small model like Mistral 5 Nano enough experts fit in VRAM—while the lossy flags cushion extra misses as context fills—so the performance penalty of a large context window stays relatively low. Because Mistral 5 backs KV cache beyond 32,768 tokens dynamically as the conversation grows ([memory](../models/mistral5.md#memory)), raising `--max-context` above `32768` does not cut the initial expert count in VRAM at startup (prompt start); expert slots are reclaimed only as active context fills past 32,768 tokens, where fewer resident experts increase both the relative speedup and the KLD cost.

## Reproduce

```sh
basalt-bench --model Mistral-5-Nano-Preview-MXFP4.basalt --quality ref_mistral5_nano_assistant.safetensors --quality-max-context 34000
```

The reference file and corpus are the `mistral5-nano-preview/` folder of
[jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) ([scoring a pack](quality-suite.md#score-a-basalt-pack)).
