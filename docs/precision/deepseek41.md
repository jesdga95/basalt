# DeepSeek-V4.1-Flash precision

Where DeepSeek rounds and how its output compares. Guide: [DeepSeek](../models/deepseek41.md).
Method: the [quality suite](quality-suite.md) is preferred. Unless stated otherwise, the KLD, PPL and top-1 figures use [wikitext KLD](quality.md#wikitext-kld).

Unless stated otherwise, the test setup was an RTX 5090 at 400 W with an RTX 5060 Ti at 180 W and 121 GiB of RAM. Geometry: 5120 hidden, 40 layers,
384 routed experts (top-6) plus one shared, a 128-token window, a two-level top-512 indexer, and an Engram table on two layers.

## Summary

- **Placement decides rounding.** A GPU expert and a CPU expert differ by about 1% of a layer's routed output, so a different RAM
  tier size can change the text. For repeatable prompt routing across restarts, pin placement and use `--reproducible`.
- **Drafting does not change output.** With placement fixed, every row of a verify window equals plain decode's, bit for bit.
- **Against BF16:** the published pack scores KLD 0.2779 and top-1 83.88% ([table](#against-the-bf16-reference)).

## Where each stage rounds

| Stage | Format | Arithmetic |
|---|---|---|
| Routed experts (UD-IQ1_M) | IQ1_S, IQ2_XXS or IQ2_XS gate/up; IQ1_S, IQ2_XXS, IQ2_S or IQ2_XS down | q8_1 activations (GPU), Q8_K (CPU); fp32 scales |
| Routed experts (UD-Q2_K_XL) | IQ2_XXS, IQ2_XS, IQ2_S or IQ3_XXS gate/up; IQ2_XXS, IQ3_XXS, IQ3_S or MXFP4 down | q8_1 activations (GPU), Q8_K (CPU; MXFP4: Q8_0); fp32 scales |
| Routed experts (STQ PAIR1, layout v8) | 16x16 Hadamard-128 rotated PAIR1 trellis tiles: W16 types 192..212 (n24..64) and 213..216 (sub-24 n16..22) with a 16-bit codeword window; W18 types 217..227 (n44..64) with an 18-bit window; 1.00 to 4.00 bpw; a pack may mix both windows per expert | fp32 activations with fp16x2 codebook decode and fp32 accumulation (GPU), signed 15-bit (`q15`) Hadamard-128 rotated activations with pure-integer pair decode (bit-exact across scalar, AVX2, AVX2-VNNI, and AVX-512), fp16 dequant and fp16 GEMM (prompt); clamped SwiGLU in fp32 |
| Attention and shared-expert projections | Q6_K, Q5_K or Q8_0 | q8_1 (decode); fp16 block-scaled int8 mma (prompt) |
| Engram table | IQ4_NL, Q2_0, Q4_K, Q5_K, Q6_K, MXFP4 or MXFP8, 256 values per row | dequantized to fp32 (GPU during prompt staging for supported formats, host during decode; bit-exact) |
| Compressor and indexer projections | BF16 | fp32 activations and accumulation |
| Norms, router, hyper-connections | F32 | fp32 |
| Window rows (the latest 128 latents) | E4M3, a power-of-two scale per 32 values (`--kv fp16`: fp16) | decoded to fp16; fp16 tensor-core MMA flushed to fp32 per 32-dim / 16-key tile, fp32 softmax and merge (~3e-4 rel RMS vs fp32) |
| Compressed rows | E2M1, an E4M3 scale per 16 values (`--kv fp16`: fp16) | decoded to fp16; fp16 tensor-core MMA flushed to fp32 per 32-dim / 16-key tile, fp32 softmax and merge (~3e-4 rel RMS vs fp32) |
| Indexer keys and queries | E2M1, a power-of-two scale per 32 values (`--kv fp16`: fp16 keys, fp32 queries) | fp32 scores |
| Output head | Q6_K | q8_1 activations, fp32 logits; when all experts on the head card are GPU-resident with spare VRAM headroom, greedy and narrow `top_k <= 64` decode (and DSpark) use a two-stage verify head (`q6k_vhead`: 2-bit proxy screening top-256 candidates, exact `Q6_K` `native_mmvq` rescoring on candidates, matching full `native_mmvq` on target top candidates; in DSpark, `q6k_vhead` runs before `dspark_markov_bias`, so proposals can differ if Markov bias would lift a token outside the raw top-64 while target verification remains lossless); full exact `native_mmvq` runs directly for wide sampling, logit bias, penalties, or `--diag-logits`, and lazily recomputes before `resample_row`, `row_logprobs`, or `copy_logits` |
| Dense EXL3 (mul1) pack: attention and shared-expert projections, output head | EXL3 mul1 (type 224+k2, k2 12 or 16): output-major trellis tiles, fp16 `suh` and `svh` scales, 128-point Hadamard; eight `attn_output_a.slice.0..7` tensors per layer | decode/window: float activations on the mul1 tensor cores (`dense_mul1_gemm`, row strides `ld_x` and `ld_y`); prompt: matrix dequantized once to Q8 planes (`dense_mul1_to_q8`) then `prefill::q8` INT8 gemm; fp32 accumulation |

The NVFP4 pack differs in four rows: routed experts NVFP4 (E2M1 codes, an E4M3 scale per 16 values, an FP32 scale per matrix;
q8_1 activations on the GPU, Q8_0 on the CPU), attention and shared-expert projections Q8_0 of NVIDIA's FP8 values, the Engram
table MXFP4 (E2M1 codes, a power-of-two scale per 32 values), the output head Q8_0. It is not scored against BF16.

All activations between stages are fp32. A decode kernel's output does not depend on how many tokens share its launch (bitwise).

With the default `--kv fp8`, the attention caches round as the model's reference does (`act_quant`, `fp4_act_quant`; the code is Project Maya's, by way
of Strata) and keep the codes and scales: 920 bytes per position instead of 3,200 in fp16. A code times its scale is the
rounded value exactly, so the caches hold what fp16 copies of the rounded values would, except values below fp16's range.
Logits equal a build that keeps those rounded values in fp16 caches, bit for bit (greedy, pinned placement, two cards and one,
200 tokens of prose and of structured output, a 16,384-token prompt). `--kv fp16` keeps the values unrounded.

## Experts and placement

- **Tiers round differently.** A GPU expert and the same expert on the CPU differ by about 1% of a layer's routed output (q8_1 and Q8_K
  round activations differently). So which experts are resident can change a token.
  On GB10, a cold SSD read can run on the CPU from the staging ring until the expert qualifies for GPU admission.
  With automatic placement on Flash 1017 UD-IQ1_M, this changed mean KLD against BF16 from 0.279737 to 0.280268
  (paired difference +0.000531 ± 0.000772) and top-1 agreement by +0.0314 ± 0.0983 percentage points.
  These are paired standard errors over 100 WikiText-2 chunks with FP8 KV and speculation off
  ([measurement and revisions](https://github.com/jesdga95/basalt/pull/2293)).
- **Repeatable.** Placement moves only at token boundaries and follows routing. A fixed prompt on a fixed memory budget repeats exactly; for repeatable prompt routing across restarts when heterogeneous CPU+GPU prefill is active, pin placement and use `--reproducible`.
  A different RAM tier size can change the text.
- **Clamped SwiGLU** (routed and shared): gate capped, up clamped to ±limit, `silu(gate) * up` in fp32.
- **STQ `v8` GPU modes:** Supported on single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer` (including `-DPEER_ADA=ON`). Peer decode runs the same `exl3_expert_grouped_v8` float-activation kernel as the main card (bitwise identical per expert); peer prefill runs the same fused (`<= 24` rows) and FP16-dequant + GEMM (`> 24` rows) kernels over peer-homed and rate-balanced RAM experts, matching single-card prefill within FP16 GEMM rounding. W16 type ids `192..212` and `213..216` decode a 16-bit PAIR1 window and W18 type ids `217..227` an 18-bit window (rates 44..64); a mixed `16+18` pack selects the window per expert, with decode bit-exact against the CPU reference for both windows.

## Prompt path

Outside the STQ/EXL3 path, routed GPU experts in prompt chunks use `moe_iq` with per-32 INT8 activations and fp32 accumulation on supported IQ/`Q2_K` gate/up and IQ/`Q2_K`/`MXFP4` down layers, or MMQ with `q8_1` activations. The differences from decode are:

| Part | Change |
|---|---|
| Routed experts in prompt chunks | different int8 activation quantization and reduction order (`moe_iq` per-32 INT8 vs MMQ `q8_1`) |
| Shared expert | about 1e-3 per layer |
| Attention projections | about 2e-3 relative RMS per layer |
| Compressed rows | the same packed rows as decode (bitwise on random inputs); selected ids identical |
| Sparse attention | fp16 tensor cores over the decoded rows (exact in fp16), 2.1e-4 relative RMS against fp32; bitwise independent of token count |
| Router logits | `f32_rows_dot` tiled FP32 kernel for chunks >= 256 tokens (1.6e-5 max abs vs double ref; 10-chunk KLD 0.25891 vs 0.26042, PPL 1.8583 vs 1.8688); 3.5e-4 relative RMS against llama.cpp's batched path |
| Dense EXL3 attention and shared-expert projections | dequantized to Q8 planes (`dense_mul1_to_q8`) then `prefill::q8` INT8 gemm, instead of decode's float mul1 tensor-core product; the segmented q8 `dense_out` over the eight slices is bitwise the same as eight separate slice calls |

In peer mode the main card can use `moe_iq` and the second card uses MMQ. In layer-split mode both cards use MMQ. These rules apply
to routed GPU experts outside the STQ/EXL3 path. Moving an expert can therefore change its activation quantization and product
kernel. Even with MMQ on both cards, changing the grouping of experts can change stream-k reduction rounding. The following
launch-grouping and 100-chunk BF16 measurements predate `moe_iq` and used MMQ for the GPU expert products. The last prompt row's KL, 400 W + 180 W, RAM tier pinned:

| Prompt | Split across the cards vs the main card's launches | Main card's launches halved vs whole |
|---|---:|---:|
| 600 tokens | 2.9e-2 | 7.4e-3 |
| 2,500 tokens | 4.6e-3 | 1.8e-2 |
| 15,400 tokens | 9.4e-3 | 1.4e-2 |

The halved launches' smaller buffers also moved four experts a layer into the main card's homes. Greedy text parts after 3 to 24
tokens either way. A fixed prompt on a fixed placement repeats exactly.

Against BF16 (100 chunks, the same placement: homes main card 34, second card 45, RAM 305), the split moves the score within
noise:

| Prompt experts | PPL | KLD mean | Top-1 |
|---|---:|---:|---:|
| Main card only | 3.0337 | 0.27693 | 83.93% |
| Split across the cards | 3.0378 | 0.27709 | 83.88% |

Paired by chunk, the KLD difference is +0.00016 (95% CI -0.00113 to +0.00145) and top-1 -0.05 points (-0.24 to +0.14).

On a single discrete card without peers or STQ/EXL3 layers, prompt chunks of at least 128 tokens with fewer than
50,000 routed pairs can assign RAM experts to a multi-worker CPU pool using measured costs. GPU MMQ uses q8_1
activations, while CPU experts use the same native quantization as decode (for example Q8_K for IQ weights).
Each distinct input is quantized once, even when several experts use it. The split depends on the measured rates,
cached per model instance, format and active worker count. Recalibration can change the split and hence rounding.
`--reproducible` skips calibration and retains the fixed limit of eight rows per CPU expert.

Other prompts use that fixed limit, except that a split read of 512 tokens or more with a helper card gives the CPU none. The
limit passes over an expert whose copy to the main card is already under way, so the card rounds that expert instead of the CPU;
`--reproducible` does not. Against `dsv41-bf16-base.kld` (100 chunks, 25,500 rows, two cards in peer mode, placement pinned),
compared with the parent build, whose rule ignores the copies: mean KLD 0.398248 to 0.400129, paired +0.001881 (95% CI -0.000261 to
+0.004093), top-1 80.33% to 80.34% (+0.02 points, -0.20 to +0.24), PPL ratio 0.99976 (0.99648 to 1.00298).

### Prompt skip

Past layer 20, a row reads only its own 127-position window and layer 20's compressed rows. A row more than 2,668 positions from the
read's end (20 × 127 + 128) therefore stops at layer 20's compressor. `--no-prompt-skip` runs every row.

- The math is the same: an 8K read matches a full read bit for bit in the layer outputs, the last prompt token and 60 generated tokens.
- In a real read the rounding moves. The last prompt row against a full read: KL 2.4e-6, 1.7e-4 and 7.7e-5 at 8K, 32K and 64K. Another
  chunk size on a full read moves the same row by KL 3.2e-5, 8.4e-4 and 1.2e-3.
- After skipping rows toward a read's end, state can be saved and a reply decoded from 128 positions before that end onward. A read
  that gave way sooner can go on only to that end or a later one.

## Verify windows

`--spec` runs up to 8 rows at once (the default; 6 with `--suffix-draft 0`). With placement fixed (`--diag-tier-frozen --diag-tier-ram 304`), every row's logits equal plain decode's, bit for bit, in windows of 2, 3, 5 and 8 rows, for the drafter too. Sampled text at
temperature 1 matches plain decode. With tiers moving, rows round as under any placement: forced through the plain text, 15 to 25 prose
picks and 1 to 6 code picks differ over 800 tokens.

Where a promotion lands decides which experts the CPU computes later, so it moves the rounding too. Sending one to the second card
only when what it replaces there has gone unused 1,280 lookups longer than the main card's oldest (rather than any longer) scores
within noise against BF16 (100 chunks, homes main card 35, second card 45, RAM 304): KLD 0.27971 with the any-longer rule and 0.27944
with the margin, paired by chunk -0.00027 (95% CI -0.00199 to +0.00144), top-1 83.89% and 83.77% (-0.12 points, -0.32 to +0.07).

Bandwidth-proportional rank striping, load-aware peer promotion and background main-to-peer rebalancing in `--gpu-mode peer` leave
decode execution bitwise identical across the two cards (1-token decode-only prompts match 900/900 greedy tokens with frozen tiers),
but moving experts between the main card and the second card changes which experts join the peer-side prompt reduction (`PeerShare`),
which copies survive a prompt cache loan, and which misses are promoted in adaptive mode. Against `dsv41-bf16-base.kld`
(SHA-256 `f3b1a7e2d6d9ab47b98f7c18de8558a2455f907aae2f26dd53144f484aa63608`, 100 WikiText-2 chunks, 25,500 rows at `T = 3` with
256-token peer prefill and `--kv fp8`) on `DeepSeek-V4.1-Flash-1214` (two cards at 300 W each, 133 peer homes and 251 RAM homes per
layer), both frozen zero-loan striping (`--expert-cache 4000 --diag-tier-frozen`, 100 main copies, 0 loans, 0 promotions) and default
adaptive placement (116 main copies, loans and promotions active) stay within noise:

| Mode | Placement | PPL | PPL ratio (B/A) | KLD mean | Paired KLD (B - A, 95% CI) | Top-1 | Paired Top-1 (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|
| Frozen, zero loans (`--expert-cache 4000`) | banded -> striped (`42.9%/34.2% -> 34.6%/42.6%`, CPU `22.8%`) | 2.8059 -> 2.8021 | 0.99867 (0.99553 to 1.00182) | 0.22673 -> 0.22663 | -0.00010 (-0.00166 to +0.00146) | 85.68% -> 85.75% | +0.06 pp (-0.12 to +0.25) |
| Default adaptive | banded -> striped (`55.7%/42.3% -> 36.9%/61.2%`, CPU `1.7% -> 1.6%`) | 2.8072 -> 2.8093 | 1.00074 (0.99779 to 1.00371) | 0.22848 -> 0.22687 | -0.00160 (-0.00306 to -0.00015) | 85.62% -> 85.68% | +0.06 pp (-0.13 to +0.26) |

On one card, letting an STQ pack's main card homes give way to more used RAM experts of the same size also moves experts between the
CPU and the card. Fixed against moving homes, on the same base, chunks and `T`, with the 1214 STQ 2.75 bpw pack, `--kv fp8` and
nothing in the file, both KLD differences stay within noise, and Top-1 shows no drop beyond noise. The base is the 1017 checkpoint, so
the paired columns carry the result, not the means. The fixed build also kept room for a read-ahead ring it never started, which is
why it has fewer homes in the automatic row:

| Placement | Experts promoted | CPU share | PPL ratio (B/A) | KLD mean | Paired KLD (B - A, 95% CI) | Paired Top-1 (95% CI) |
|---|---|---|---:|---:|---:|---:|
| Pinned, no copy slots (`--diag-tier-vram 149 --diag-tier-ram 235`) | 0 -> 43,249 | 19.4% -> 3.9% | 1.00091 (0.99917 to 1.00260) | 0.25850 -> 0.25852 | +0.00002 (-0.00107 to +0.00115) | -0.04 pp (-0.20 to +0.11) |
| Automatic (homes 155 -> 160, copy slots 16 -> 11) | 406,208 -> 162,712 | 7.5% -> 1.8% | 0.99990 (0.99812 to 1.00174) | 0.25910 -> 0.25928 | +0.00018 (-0.00089 to +0.00122) | +0.17 pp (+0.01 to +0.33) |

## Against llama.cpp

Basalt's kernels are its own ports of the same graph. Per-layer tensors on the same weights, relative RMS: router logits 1e-7 (decode),
hyper-connection chain 1e-7 (decode) to 5e-5 (prompt), `attn_out` 4e-3 to 1.1e-2 (llama.cpp's own prompt noise is the same size). Top-512
selection overlap 0.998 over a 6,250-token prompt. Greedy decoding reproduces llama.cpp's first 16 tokens on two of three fixtures.

## Against the BF16 reference

Reference: [quality](quality.md#the-bf16-reference). 25,500 rows each; the published packs on two cards (400 W + 180 W), UD-Q2_K_XL
on one:

| Pack | PPL | KLD mean | KLD median | KLD p99 | Top-1 |
|---|---:|---:|---:|---:|---:|
| 1017 UD-IQ1_M (the published pack) | 3.0456 | 0.2779 | 0.0566 | 2.86 | 83.88% |
| UD-IQ2_XXS (published, fp16 caches) | 3.1074 | 0.2408 | 0.0408 | 2.53 | 85.15% |
| GSQ-RCO IQ2_XXS (tested, not shipped) | 3.6353 | 0.4311 | 0.0894 | 4.39 | 79.97% |
| UD-Q2_K_XL (converted, not published) | 2.7356 | 0.1501 | 0.0201 | 1.76 | 88.42% |
| [STQ-1.75bpw-Q8Trunk](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt) (1.750 bpw, 121.0 GiB active) | 2.8691 | 0.2153 | 0.0304 | 2.59 | 86.23% |
| [STQ-FullLoopCoda](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt) (2.139 bpw avg, 145.6 GiB active) | 2.7332 | 0.1518 | 0.0202 | 1.79 | 88.56% |

The UD-Q2_K_XL row is one RTX PRO 6000 Blackwell Max-Q at 300 W with 121 GiB of RAM (homes main card 153, RAM 159, file 72).
The STQ rows are two RTX 5070 Ti 16 GB cards at 300 W each with 183 GiB of RAM (`--gpu-mode split --kv fp8`, 0% spill).

The cache roundings cost nothing measurable: the same run with `--kv fp16` scores PPL 3.0387, KLD 0.2777, top-1 83.97%.

The Engram projection as one MMQ GEMM and the indexer scores on the tensor cores change the prompt's rounding, not its quality
(the same rows with and without: PPL 3.0520 and 3.0492, KLD 0.2800 and 0.2791, top-1 83.81% and 83.87%).

Decode sparse MQA on FP16 tensor cores (`--kv fp8` and `--kv fp16`) likewise preserves quality against the scalar FP32 kernel
(40 chunks / 10,200 rows at `ppl_t=4` with pinned placement: PPL 3.1531 vs 3.1546, KLD 0.25867 vs 0.25980, top-1 84.42% vs 84.47%).

Quantizing STQ CPU activations directly to `q15` (bit-exact across scalar, AVX2, AVX2-VNNI and AVX-512) and batching resident small STQ experts in prefill likewise stay within noise against the previous Q8_0 CPU path (100 chunks / 25,500 rows on STQ-1.75bpw-Q8Trunk, one RTX 5070 Ti at 300 W, `--expert-cache 520 --reproducible`, 27% CPU picks: PPL 2.8699 vs 2.8682, KLD 0.21620 vs 0.21561, paired by chunk +0.00060 with 95% CI -0.00054 to +0.00174; top-1 86.21% vs 86.22%, -0.01 points with 95% CI -0.17 to +0.15).

Prompt skip cannot be scored this way (512-token chunks). On a 64K prompt, the 200 tokens after it match `--no-prompt-skip` closely
(KL mean 6.2e-4 between the two runs).

## 1214 UD-IQ1_M

The [GGUF pack with the release's DSpark drafter](../models/deepseek41.md#pack) and BF16 projector is 242.104 GiB.
On WikiText-2 it scored **3.3746 PPL** (100 chunks, 25,500 scored tokens, one token per verify window).
The [published reference](quality.md#the-bf16-reference) is **1017 BF16**. Against it, mean KLD was 0.39776
(median 0.10294, p99 3.6053) and top-1 agreement was 80.24%. These measure both the checkpoint change and
quantization. Isolating quantization error requires a 1214 reference.

Switching IQ/`Q2_K` prompt routed experts from `moe_mmq` to the INT8 tensor-core `moe_iq` kernel stays within noise against `dsv41-bf16-base.kld` (SHA-256 `f3b1a7e2d6d9ab47b98f7c18de8558a2455f907aae2f26dd53144f484aa63608`, 100 chunks / 25,500 rows, `--kv fp8 --diag-tier-frozen`, pinned placement 235 VRAM / 149 RAM homes per layer, 80.7% VRAM / 19.3% CPU): mean KLD `0.40044 -> 0.40036` (paired `-0.00008`, chunk-paired bootstrap 95% CI `-0.00221` to `+0.00209`), median `0.10587 -> 0.10511`, p99 `3.6537 -> 3.6388`, top-1 `80.23% -> 80.17%` (`-0.06` pp, 95% CI `-0.29` to `+0.16`), and PPL `3.3791 -> 3.3844` (ratio `1.00158`, 95% CI `0.99846` to `1.00471`).

One cold decode run on an RTX 5090 at 400 W and RTX 5060 Ti at 180 W, 121 GiB RAM, FP8 KV, default drafting.
The 1214 run that scored 3.3746 PPL and this decode run both placed 37 experts per layer on the main card, 45 on the peer, 302 in RAM and none on disk.

| Fixture | Generated tokens | tok/s | ms/window |
|---|---:|---:|---:|
| Conversation | 844 | 92.4 | 21.24 |
| Structured output | 8192 | 243.5 | 26.18 |
| Prose | 1200 | 95.0 | 18.60 |

The [1017 routing measurements](#lossy-routing-flags) used a different placement and a separate session.
The two runs below reproduce the 1214 settings:

```sh
basalt-bench --model DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt --gpu 0,1 --gpu-mode peer --kv fp8 --kld 100 --kld-base dsv41-bf16-base.kld
basalt-bench --model DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt --gpu 0,1 --gpu-mode peer --kv fp8 -t conv,struct,prose --seed 1
```

Extending `moe_iq` to `MXFP4` down projections on a converted (not published) `DeepSeek-V4.1-Flash-1214-UD-IQ3_XXS-mxfp8.basalt` pack (100 chunks / 25,500 rows against the published `1017` BF16 reference `dsv41-bf16-base.kld`, base PPL `2.7314` — absolute KLD includes the `1214`-vs-`1017` checkpoint difference while the paired delta isolates the kernel change; `--kv fp8 --expert-cache 1360 --reproducible --diag-tier-frozen`, 1,360 VRAM copy slots total across 40 layers, 29–43 per layer, 1,250 active during KLD, 384 RAM homes per layer, `6,120,000` lookups with `16.2%` VRAM / `83.8%` CPU) stays within paired noise (95% CI includes 0): mean KLD `0.25119 -> 0.25189` (paired `+0.00070 ± 0.00090`, 10,000-resample chunk bootstrap 95% CI `-0.00104` to `+0.00250`), median `0.04539 -> 0.04538`, p99 `2.6611 -> 2.6741`, top-1 `84.74% -> 84.56%` (`-0.18 ± 0.11` pp, 95% CI `-0.40` to `+0.03`), and PPL `2.8956 -> 2.8924` (ratio `0.99891 ± 0.00147`, 95% CI `0.99601` to `1.00176`).

### 1214 prompt planner

On two 16 GiB cards at 360 W each, the peer-mode planner's cost estimates can move RAM experts between `moe_iq` on the main
card, MMQ on the second card and the CPU, which changes their rounding. Scored with `--kld 100` against `dsv41-bf16-base.kld`
(UD-IQ1_M, `--gpu-mode peer --kv fp8 --diag-tier-frozen`), all 25,500 rows match main's bit for bit. Those chunks prefill
257 tokens.

Longer prompts are scored against rows from the released `DeepSeek-V4.1-Flash-1214` weights run through DeepSeek's own
inference code: 20 WikiText-2 validation windows, each 8,192 prompt tokens followed by 511 teacher-forced rows of 129,280 log
probabilities (UD-IQ1_M, `--gpu 0,1 --gpu-mode peer --kv fp8 --max-context 262144 --spec 6 --peer-reserve-mib 600`). With
frozen placement the split differs from main's in 702 of 780 layer steps, and 1,157 expert placements move between `moe_iq`
and MMQ. Changes against main's first run, paired over the windows with bootstrap 95% intervals; with moving placement
each build ran twice:

| Placement | Decode window | Run | Mean KLD | Top-1, points | PPL ratio |
|---|---:|---|---|---|---|
| moving | 3 | PR 1 | -0.000818 (-0.002883 to +0.001304) | -0.088 (-0.382 to +0.176) | 0.99777 (0.99418 to 1.00139) |
| moving | 3 | PR 2 | -0.000427 (-0.002098 to +0.001275) | -0.059 (-0.352 to +0.235) | 0.99834 (0.99445 to 1.00235) |
| moving | 6 | PR 1 | +0.000083 (-0.002260 to +0.002345) | +0.010 (-0.313 to +0.391) | 0.99931 (0.99518 to 1.00317) |
| moving | 6 | PR 2 | +0.000317 (-0.001800 to +0.002414) | +0.068 (-0.196 to +0.362) | 1.00278 (0.99920 to 1.00633) |
| moving | 3 | main 2 | -0.001413 (-0.003443 to +0.000668) | -0.333 (-0.597 to -0.078) | 0.99578 (0.99271 to 0.99906) |
| moving | 6 | main 2 | -0.000419 (-0.002366 to +0.001609) | -0.284 (-0.597 to 0.000) | 1.00273 (0.99940 to 1.00605) |
| frozen | 16 requested | PR | +0.000799 (-0.000961 to +0.002844) | -0.235 (-0.519 to +0.039) | 1.00023 (0.99559 to 1.00536) |

The rule for these runs, fixed before the first comparison: pass if the mean KLD upper bound is at most +0.003, the top-1
lower bound is at least -0.50 points, the PPL ratio upper bound is at most 1.010, and neither KLD nor top-1 is worse than
main by more than one standard error. The four PR runs pass. Main's second run does not, so single pairs vary from run to
run: against main's second run the two width-3 PR runs are held, and the averages of both builds' two runs pass at both
widths (chosen after the planned results). The frozen row is held on these 20 windows: its top-1 lower bound is below
-0.50, and its top-1 mean is more than one standard error below main's. A second frozen run of each build repeats its first bit for bit. The
two builds also kept one different main-card copy in layer 19: when the prompt workspace borrows the card's copy slots, the
copies used most recently stay, and routing decides which copy was used last. Diagnostic builds of both revisions, not part
of this change, keep the lowest expert ids instead, and their placement logs show the same home for every expert in both.
Frozen comparisons over the same 20 windows:

| Frozen comparison | Mean KLD | Top-1, points | PPL ratio | Different top token | Verdict |
|---|---|---|---|---:|---|
| main run 2 against main run 1 | 0 | 0 | 1.00000 | 0 rows | PASS |
| PR against main | +0.000799 (-0.000961 to +0.002844) | -0.235 (-0.519 to +0.039) | 1.00023 (0.99559 to 1.00536) | 368 rows | HOLD |
| PR against main, both with copies kept by id | +0.000051 (-0.001684 to +0.001747) | -0.176 (-0.607 to +0.254) | 0.99882 (0.99457 to 1.00279) | 364 rows | HOLD |
| main with copies kept by id against main | -0.000933 (-0.003064 to +0.001094) | +0.068 (-0.284 to +0.411) | 0.99839 (0.99442 to 1.00221) | 378 rows | PASS |
| PR with copies kept by id against PR | -0.001681 (-0.003866 to +0.000339) | +0.127 (-0.225 to +0.489) | 0.99698 (0.99187 to 1.00179) | 402 rows | PASS |

With the same copies in both builds the PR pair is still held, so the copy difference does not account for it. Changing
only one build's copies passes, but it moves 0.19% to 0.22% of routed rows between kernels against the PR split's 0.94%,
so it does not show the PR pair to be placement noise. Neither PR pair meets a REJECT condition. Of the rows where only
one build picks the reference's top token, main has 148 and the PR 124 with the production copies, and 150 and 132 with
copies kept by id.

Two larger sets of new windows, fixed before scoring, repeat the frozen comparison with the production copies and the same
rule:

| Windows | Rows | Mean KLD | Top-1, points | PPL ratio | Verdict |
|---|---:|---|---|---|---|
| 36 | 18,396 | +0.000911 (-0.000395 to +0.002179) | -0.011 (-0.261 to +0.245) | 1.00004 (0.99752 to 1.00268) | HOLD |
| 160 | 81,760 | -0.000219 (-0.000919 to +0.000485) | -0.043 (-0.159 to +0.073) | 0.99958 (0.99825 to 1.00093) | PASS |

The 36 windows are held because mean KLD is 1.36 standard errors above main's. On the 160 windows the split differs from
main's in 5,811 of 6,240 layer steps, and 1.19% of routed rows run on a different kernel or on the CPU. An earlier run of the
160 windows also passed (mean KLD +0.000268, -0.000402 to +0.000925), but the two builds had unequal free RAM, so the run in
the table replaces it. The reference is the released FP4/FP8 weights; these runs do not establish BF16 parity.

### 1214 STQ packs

Community [1214 STQ-Trellis `v8` packs](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt) are quantized directly from `deepseek-ai/DeepSeek-V4.1-Flash-1214` while keeping the native `MXFP8/BF16` trunk, `BF16` vision projector, `Q8_0` DSpark drafter and `Q6_K` Engram (`--ple-io direct`). Scored zero-spill on `basalt-bench --kld 100 --kv fp16` (`25,500` WikiText-2 rows) against a native `DeepSeek-V4.1-Flash-1214` reference (`base PPL 2.800`, separate from the `1017 BF16` reference above whose base PPL is `2.731`):

| Pack | Avg bpw | Loaded (RAM + VRAM) | PPL | KLD mean | KLD median | KLD p99 | Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DeepSeek-V4.1-Flash-1214-STQ-3.250bpw.basalt` | 3.250 | ~217 GiB | 2.8472 | 0.0308 | 0.0054 | 0.33 | 94.25% |
| `DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt` | 2.750 | ~185 GiB | 2.9255 | 0.0519 | 0.0092 | 0.55 | 92.76% |
| `DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt` | 2.250 | ~154 GiB | 2.9730 | 0.0912 | 0.0164 | 1.02 | 90.55% |
| `DeepSeek-V4.1-Flash-1214-STQ-1.750bpw.basalt` | 1.750 | 122.1 GiB | 3.1752 | 0.1875 | 0.0398 | 1.97 | 85.92% |

Across an additional 10-domain on-policy evaluation against native `1214` (coding, tool-calling, long-context, reasoning, multilingual and chat; full domain breakdown on the [Hugging Face model card](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt)), the four tiers score `97.44%` (`0.0117` KLD), `96.71%` (`0.0185`), `95.35%` (`0.0356`) and `93.06%` (`0.0765`) top-1 respectively, with `0` severe loops across 16k-token generation checks (loop guard off, including greedy `T=0`) and verified live `--vision dynamic` and parallel tool-calling.

Reproduce the WikiText-2 KLD row for any tier with:

```sh
basalt-bench --model DeepSeek-V4.1-Flash-1214-STQ-3.250bpw.basalt --kv fp16 --ple-io direct --kld 100 --kld-base dsv41-1214-base.kld
```

On a single card while spilling (`fetch_spill_hits`), staging ready pinned RAM hits through non-evicting fetch scratch moves STQ decode work from the CPU (`q15`) to the GPU (`fp32`) without evicting permanent VRAM slots. On a spilling `1214` STQ pack (`--kv fp8 --vram-reserve-mib 1536 --expert-cache 1200 --resident-budget-gib 24 --gpu 0`, identical `30` VRAM / `55` RAM / `299` file homes per layer, `6,120,000` lookups, `0.0% -> 24.2%` bus copy, `38.2% -> 14.1%` CPU, `13.9%` file), a 100-chunk (`25,500`-row) cross-base check against the published `1017` BF16 reference (`dsv41-bf16-base.kld`, SHA-256 `f3b1a7e2d6d9ab47b98f7c18de8558a2455f907aae2f26dd53144f484aa63608`, base PPL `2.7314` — absolute KLD is higher than the native `1214` table above because of the `1214`-vs-`1017` base mismatch) yields statistically zero paired delta: mean KLD `0.44466 -> 0.44423` (paired `-0.00042 ± 0.00055`, 2,000 whole-chunk bootstrap 95% CI `-0.00150` to `+0.00071`), median `0.10700 -> 0.10726`, p99 `4.0816 -> 4.0554`, top-1 `78.64% -> 78.63%` (`-0.01 ± 0.09` pp, 95% CI `-0.18` to `+0.16`, net `-3` of `25,500` rows), and PPL `3.5044 -> 3.5055` (PPL/BF16 ratio `1.28303 -> 1.28341`, `+0.00038 ± 0.00109`, 95% CI `-0.00173` to `+0.00242`). This is consistent with a matched 16-chunk (`4,080`-row) `1214` reference check (base PPL `2.2030`): mean KLD `0.32821 -> 0.33006` (paired `+0.00185 ± 0.00175`, 95% CI `-0.00151` to `+0.00515`), top-1 `84.71% -> 84.68%` (`-0.02 ± 0.23` pp, 95% CI `-0.49` to `+0.39`), and PPL/base `1.27508 -> 1.27272` (`-0.00236 ± 0.00343`, 95% CI `-0.00929` to `+0.00427`).

```sh
basalt-bench --model DeepSeek-V4.1-Flash-1214-STQ-3.250bpw.basalt --kld 100 --kld-t 1 --kld-base dsv41-bf16-base.kld -- --kv fp8 --vram-reserve-mib 1536 --expert-cache 1200 --resident-budget-gib 24 --gpu 0
```

Ranking spilling RAM tier victims by decayed lookup count (`look_score`, active only when `homes_.file > 0` and `!visit_reads_`) shifts which experts stay resident in RAM versus refilling from disk without changing expert arithmetic. On the same pinned spilling `1214` STQ setup (`30` VRAM / `76` RAM / `278` file homes per layer, `6,120,000` lookups, `647,397 -> 610,664` file reads, `file 10.6% -> 10.0%`), a 100-chunk (`25,500`-row) paired check against `dsv41-bf16-base.kld` (SHA-256 `f3b1a7e2d6d9ab47b98f7c18de8558a2455f907aae2f26dd53144f484aa63608`, base PPL `2.7314`) shows statistically zero delta: mean KLD `0.44464 -> 0.44480` (paired `+0.00016 ± 0.00059`, 2,000 whole-chunk bootstrap 95% CI `-0.00105` to `+0.00128`), median `0.10721 -> 0.10738`, p99 `4.0706 -> 4.0740`, top-1 `78.65% -> 78.63%` (`-0.03 ± 0.08` pp, 95% CI `-0.17` to `+0.12`, net `-7` of `25,500` rows), and PPL `3.5072 -> 3.5085` (ratio `1.00038`, 95% CI `0.99859` to `1.00204`).

Extending that same single-card spill scratch path to stage landed file reads onto the GPU (`finish_reading_hybrid`) moves those decoded file experts from CPU `q15` to GPU `fp32` as well. On the same pinned spill configuration (`--kv fp8 --vram-reserve-mib 1536 --expert-cache 1200 --resident-budget-gib 24 --gpu 0`, identical `30` VRAM / `76` RAM / `278` file homes per layer, `6,120,000` lookups, `61.8%` VRAM, `27.3% -> 37.3%` bus copy, `10.8% -> 0.9%` CPU, `10.6%` file), a 100-chunk (`25,500`-row) paired check against the published `1017` BF16 reference (`dsv41-bf16-base.kld`, SHA-256 `f3b1a7e2d6d9ab47b98f7c18de8558a2455f907aae2f26dd53144f484aa63608`, base PPL `2.7314`) stays within noise: mean KLD `0.44503 -> 0.44458` (paired `-0.00045 ± 0.00060`, 2,000 chunk-bootstrap 95% CI `-0.00163` to `+0.00069`), median `0.10740 -> 0.10866`, p99 `4.0745 -> 4.0249`, top-1 `78.57% -> 78.66%` (`+0.09 ± 0.08` pp, 95% CI `-0.06` to `+0.24`, net `+23` of `25,500` rows), and PPL `3.5054 -> 3.5046` (ratio `0.99976`, 95% CI `0.99802` to `1.00163`; PPL/BF16 `1.28338 -> 1.28308`, `-0.00030 ± 0.00117`, 95% CI `-0.00254` to `+0.00210`). This is consistent with a matched 16-chunk (`4,080`-row) native `1214` reference check (`979,200` lookups, `60.1%` VRAM, `28.1% -> 38.9%` bus copy, `11.8% -> 0.9%` CPU, `11.2%` file, base PPL `2.2030`): mean KLD `0.33231 -> 0.33033` (paired `-0.00198 ± 0.00121`, 95% CI `-0.00438` to `+0.00028`), median `0.04122 -> 0.04057`, p99 `4.2125 -> 4.1248`, top-1 `84.61% -> 84.61%` (`+0.00 ± 0.19` pp, 95% CI `-0.37` to `+0.39`, net `0` of `4,080` rows), and PPL `2.80929 -> 2.80572` (ratio `0.99873`, 95% CI `0.99484` to `1.00189`). With `--diag-tier-frozen --reproducible --spec 0`, staging is off and all `5,956` dumped layer/logit tensors match byte for byte (`0` mismatches).

## Dense EXL3 (mul1) pack

On a dense EXL3 pack the prompt output projection (`dense_out`) is one segmented Q8 gemm over the eight `attn_output_a` slices, with the slice weight planes dequantized once per layer per chunk and a per-segment activation column offset (`act_col0`); it is bitwise the same as the eight separate `dense_mul1_to_q8` + `quantize` + `gemm` calls. The decode product of the dense `attn_kv` weight on the priority branch stream uses its own scratch (`exl3_br`), fixing a spec-decode scratch race; there is no numeric change on the serial path. The planner counts the dense Q8 prompt scratch in `Dims::dense_q8_bytes` (139.1 MiB, 145,833,984 bytes on DeepSeek-V4.1), added once in `fixed_bytes` and 0 for packs without dense EXL3 prompt tensors.

Measured on a dense EXL3 pack with 16,384-token chunks: the `dense_out` bracket falls from 261.49 to 192.07 ms (-26.5%), prefill rises from 6,702.6 to 6,879.4 t/s at 131k (+2.64%, +0.55% at 32k), and ttft falls from 6.709 to 6.676 s at 32k and 21.677 to 21.059 s at 131k. The q8 `dense_out` change is inert on the regular MXFP8-dense pack.

## Lossy routing flags

What the flags do: [quality](quality.md#lossy-routing-flags). Here k is 6, so `--route-tail-skip` takes R 1 to 5 (bare 5), and
`--route-prior` adds LAMBDA to `sqrt(softplus(logit)) + bias`, which runs about 0.5 to 3 (bare 0.1).

Two cards (400 W + 180 W), the default placement (RAM tier 308 of 384 experts per layer). Speed: `basalt-bench -t conv,struct,prose
--seed 1`, one cold run each (off twice, before and after the rest); ms a window is the step time, which drafting luck does not move.
CPU and bus picks: the run's `TIER final` line. Quality: the gate at 100 chunks against the BF16 base.

| Flags | CPU / bus picks | conv tok/s, ms/w | struct tok/s, ms/w | prose tok/s, ms/w | PPL | KLD | Same top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| off | 5.0% / 2.6% | 93.7, 20.80 | 245.5, 23.32 | 97.7, 17.10 | 3.0482 | 0.2803 | 83.84% |
| `--route-prior 0.1` | 2.8% / 1.1% | 112.2, 17.67 | 274.8, 21.24 | 111.9, 15.33 | 3.0446 | 0.2824 | 83.87% |
| `--route-tail-skip 5` | 4.0% / 1.9% | 110.6, 19.04 | 260.9, 22.67 | 108.5, 15.64 | 3.0457 | 0.2799 | 83.86% |
| `--route-tail-skip 3` | 2.5% / 0.8% | 132.5, 16.09 | 283.6, 20.80 | 133.5, 14.09 | 3.0421 | 0.2865 | 83.70% |
| both (0.1, 5) | 2.7% / 1.1% | 128.3, 18.33 | 274.1, 21.22 | 112.8, 14.77 | 3.0446 | 0.2808 | 83.99% |

On two cards only 7.6% of picks miss both GPUs, so each flag has less to win and less to cost than on one card: `--route-prior 0.1`
cuts conv's window by 15% for +0.002 KLD, `--route-tail-skip 5` (31% of the misses dropped) by 8% within the gate's noise, and
`--route-tail-skip 3` (77% dropped) by 23% for +0.006. A KLD step under about 0.002 is placement noise: routing follows the tiers,
which follow the run's history.

`--route-prior` on one card: UD-IQ1_M on a 32 GB card with a 123 GiB RAM tier
at 475 W, 100 chunks against the BF16 base (2.7314 PPL there), `--seed 1`, two runs per row:

| `--route-prior` | Picks in VRAM | PPL | KLD | Same top-1 | tg conv | tg struct | tg prose |
|---|---:|---:|---:|---:|---:|---:|---:|
| off | 69.8-70.9% | 3.0507 | 0.2800 | 83.77% | 66 | 108 | 70 |
| 0.1 | 81.0-81.2% | 3.0595 | 0.2847 | 83.68% | 82 | 216 | 83 |
| 0.25 | 86.3% | 3.1515 | 0.3082 | 83.24% | 93 | 284 | 96 |
| 0.5 | 91.2% | 3.4108 | 0.3787 | 81.03% | 125 | 307 | 121 |

0.1 adds 0.0047 KLD (1.7% of the pack's own error) for a quarter more speed on conv and double on struct; 0.25 costs six times
the error for little more. Prefill does not move: the batched prompt path takes no flag. The gain grows with the window's width,
since a window of five rows asks the CPU for five rows of every expert it computes. The 20-chunk quick check overstates the low
boosts by about half (its text is easier: base PPL 2.2717 there against 2.7314 over all 100).

When off-GPU experts spill to disk (`homes_.file > 0`), `--route-tail-skip` automatically shifts its per-token linear and L2
drop budget toward weak disk misses while tightening the RAM tail cap progressively with the disk fraction. On pinned `UD-IQ1_M`
at 80.6% off-GPU disk spill (`--diag-tier-frozen --diag-tier-vram 12 --diag-tier-ram 72`, 511 teacher-forced `--serve score_top=256`
rows against flag-off), mean KLD drops by 37–65% at the same `R` (`skip 5`: `0.0348 -> 0.0202`, `p99 0.695 -> 0.392`,
`max 2.77 -> 0.86`, `top-1 97.1% -> 98.2%`; `skip 4`: `0.0539 -> 0.0342`, `p99 0.872 -> 0.565`, `top-1 96.1% -> 97.7%`;
`skip 3`: `0.0965 -> 0.0337`, `p99 1.507 -> 0.595`, `max 3.95 -> 1.48`, `top-5 99.8%`). On interleaved cold-SSD ABBA (`--evict`),
`skip 3` beats rank-only `skip 4` (`conv +11.4%`, `prose +7.3%`, `-52%` disk reads at `-37.5%` KLD) and beats rank-only `skip 5`
on every quality metric while running `+26.3%` (`conv`) / `+28.7%` (`prose`) faster.

Reproduce (the base is [basalt-kld-bases](https://huggingface.co/datasets/jesdga/basalt-kld-bases)):

```sh
basalt-bench --model DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt --gpu 0,1 --gpu-mode peer --kld 100 --kld-base dsv41-bf16-base.kld -- --route-prior 0.1
basalt-bench --model DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt --gpu 0,1 --gpu-mode peer -t conv,struct,prose --seed 1 -- --route-prior 0.1
```
