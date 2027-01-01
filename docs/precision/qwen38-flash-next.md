# Qwen3.8-Flash-Next precision

Where Flash-Next rounds and what each rounding costs. Guide: [Flash-Next](../models/qwen38-flash-next.md).
Method: the [quality suite](quality-suite.md) (preferred). The KLD, PPL and top-1 figures on this page were measured with [wikitext KLD](quality.md#wikitext-kld).

Test setup: RTX 5090 at 400 W with an RTX 5060 Ti at 180 W as the peer expert tier, 128 GB of system RAM. Each number names its
build. Geometry: 2560 hidden, 4 hyper-connection streams, 48 layers (36 GDN, 12 QSA), 512 experts, top-10.

## Summary

- **Drafting does not change output** unless `--relaxed-drafting` is set. With the tiers pinned, 275 of 275 greedy prompts gave
  identical tokens on both packs tested (IQ3_XXS and IQ3_S), and every full-vocabulary logit row matched bit for bit.
- **Lossy flags are opt-in:** `--relaxed-drafting`, `--route-prior`, `--route-tail-skip`. Each is named in one start warning,
  which `basalt-bench` shows too; it marks such a run LOSSY, and a community run refuses them.
- **Closer to BF16 than llama.cpp.** Same Q8_0 weights, against the BF16 reference: llama.cpp scores KLD 0.0325, top-1 93.98%;
  the Basalt Q8_0 pack scores KLD 0.0200, top-1 95.34%.
- **Quantized once.** GGUF packs keep their blocks. The NVIDIA NVFP4 pack keeps NVIDIA's expert codes and scales bit for bit and
  quantizes each dense tensor once from BF16. A pack from an FP4-Local checkpoint keeps its expert codes and scales the same way
  (the CSF scale streams decode bit for bit), quantizes each MXFP8 projection once after an exact widening to f32, and stores the
  NVFP4 n-gram table as Q8_0.
- **Only one rounding costs measurable quality by default:** the Q6_K dense projections, about 0.006 KLD and 0.3 to 0.6 points of
  top-1 against NVIDIA's precision. Everything else costs about 0.001 or less.

## Where each stage rounds

| Stage | Format | Arithmetic |
|---|---|---|
| Routed experts (GGUF packs) | GGUF blocks, byte for byte; mixed types across layers, and within one (UD-IQ1_S: IQ2_S gate, IQ2_XXS up) | q8_1 activations, dp4a or int8 mma, fp32 scales |
| Routed experts (NVFP4) | NVIDIA's E2M1 codes and UE4M3 scales, 4.5 bits/weight; FP32 tail `{s_gate, s_up, s_down}` | q8_1 activations, exact int32 per 16-value sub-block, fp32 scales; tails applied in fp32 |
| Routed experts ([EXL3 packs](exl3.md)) | Checkpoint mul1 trellises and fp16 sign-and-scale vectors | fp32 Hadamard transforms per expert and matrix. The GPU uses fp16 hi/lo activations and fp32 MMA sums. The CPU uses int16 activations and int32 block sums. |
| Dense projections (attention, GDN qkv/z/out, QSA) | Q8_0 (or Q6_K in the NVFP4 pack; Q4_K/Q5_K/Q6_K in others) | q8_1 activations, int8 tensor-core dot, exact int32 per 32 block |
| Router, GDN alpha/beta, indexer, PLE key/value | BF16 as stored | fp32 activations and sums |
| Hyper-connections | int8 copy, one fp16 scale per 32 inputs (`hc8`); the hc read takes fp32 activations | fp32 sums; the up product uses fp16 hi/lo mma |
| Token embedding | GGUF type; one row dequantized to fp32 per token | fp32 |
| Output head | Q8_0 (NVFP4 pack) or Q6_K (IQ3_S pack) | two-stage in verify, see [head](#two-stage-verify-head) |
| Drafter | Q8_0 and BF16 dense; Q2_0 experts in VRAM | proposes only; verify decides |
| KV cache | fp16 (default), int8 (fp16 scale per 64), nvfp4, k8v4, k8v5 (experimental) | K/V dequantized to fp32; scores and softmax fp32 |
| GDN state and conv history | fp32 | fp32 |

Decode activations are int8 (q8_1) into every quantized matmul. The hc read stays fp32 (llama.cpp quantizes it to Q8_0).

### Expert tiers

GPU experts run the same kernels on every tier, so an expert gives the same bits on either card. CPU experts quantize activations with
ggml's `vec_dot_type` (Q8_K per 256 for i-quant gate/up, Q8_0 for down). They round about 1% of a layer's routed output differently, so
which experts sit where changes the last bits. Pin `--adapt-swaps 0 --peer-adapt-swaps 0` for identity checks, or run both sides with
`--reproducible`: it keeps the adaptive placement but takes its decisions from fixed costs, so greedy requests replayed one at a time
place their experts the same way. Both settings return prompt loans before decode, so a copy's completion time does not pick the
expert tier. This changes which path computes an expert, not the arithmetic of either path.

### Prefill

Prefill is a different computation from decode: fp16 and BF16 GEMMs, int8 MMQ, and FP4 tensor cores for NVFP4 experts. The gate
scores the decode path. A solo request reads a part of up to `--short-read` tokens (64) through decode windows; a batch slot reads
every part batched, so a short prompt rounds differently solo and in a slot (about 1e-3 relative in the GDN state). Decode rows
themselves have the same bits solo and batched ([greedy identity](quality.md#greedy-identity)).

| Path | Format | Rounding |
|---|---|---|
| Dense projections | fp16 weights and activations, cuBLAS, fp32 accumulate | fp16 activations |
| Routed experts, MMQ | q8_1 activations, int8 mma | int8 activation rounding (every MMQ format) |
| Routed experts, FP4 tensor cores (NVFP4, chunks of 1,024 or more) | E2M1 activations with a UE4M3 scale per 16 values and one fp32 scale per token; `mma kind::mxf4nvf4` | W4A4; numerics change against MMQ |
| Routed experts, fused int8 (native packs, chunks of 2,048 or more): IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K or Q8_0 gate/up (uniform, plus IQ2_S+IQ2_XXS on v1), Q2_0, IQ4_NL or Q8_0 down (plus Q4_K down where 256 divides expert width) | weights decoded to their exact int8 values in the mma fragments, int8 activations, int32 dot products, fp32 scales and sums | the same int8 activation rounding as MMQ, summed in another order (rel RMS 3e-5 to 6e-5 against the earlier fused kernels) |
| Routed experts, CPU pool (chunks under 2,048 tokens) | ggml dot products, the same as decode's RAM tier | the CPU rounding above |
| Attention | int8 and fp16 KV: q and p in fp16, one fp16 mma, fp32 accumulate | output within 1.5e-3 of an FP64 reference |
| GDN | chunked delta rule, 16 tokens per chunk; state and gates fp32; BF16 tensor cores | output depends on where the 16-token grid falls (about 1e-3 relative) |

Rounding moves with the chunking: the K/V rounding follows the chunk boundaries, and `--prefill auto` picks the chunk cap from the
placement (16,384 tokens on one card that holds every expert in VRAM, up to 65,536 when experts stream from RAM;
[guide](../models/qwen38-flash-next.md#long-prompts)). Prompts above the cap read in the fewest equal chunks under it. The CPU computes a fixed 0.6 of streamed prompt experts.
Split reads across cards match a main-card read: KLD mean 0.0008 (65,535 tokens) and 0.0005 (122,879), top-1 64 of 64 in both.

The dense selector checks smaller row counts against a 512-row product. The test changes the selected algorithm for the
640 × 2,560 shared expert projection. On the NVFP4-DQ6_K pack, the 100-chunk Flash-Next BF16 gate scored 25,500
positions with INT8 KV, T = 3 and frozen expert tiers. Against the original selector, mean KLD moved from 0.061902
to 0.062077, top-1 agreement from 91.8157% to 91.6980%, and the perplexity ratio to BF16 from 1.009952 to 1.010540.
The paired differences were +0.000175 ± 0.000558, −0.1176 ± 0.1192 percentage points and +0.000588 ± 0.001295
respectively (one standard error, jackknifing over chunks). The point estimates are slightly worse. This gate
does not resolve a quality difference and does not establish bitwise identity.

Measured prefill numbers (NVIDIA-checkpoint NVFP4 pack, 400 W + 180 W, T 3, int8 KV, 100-chunk gate unless noted):

| Measurement | Result |
|---|---|
| FP4 tensor cores vs MMQ, 2,049-token prompts, 24 chunks | KLD 0.0455 against 0.0437 (+0.0018 [+0.0002, +0.0035]); top-1 -0.19 points |
| FP4 vs MMQ, 8,193-token prompts, 6 chunks | KLD +0.0008 [-0.0015, +0.0030]; not resolved at 6 chunks |
| FP4 vs MMQ speed, 400 W + 180 W, cold | MMQ 17 to 19% slower: 16K 6,456 against 7,807 tok/s; 64K 8,201 against 10,126 tok/s |
| CPU share 0 (all GPU) against 1 (all CPU), NVFP4 DQ6_K, 20 chunks | PPL 2.3046 / 2.3068, KLD 0.07337 / 0.07085, top-1 93.04% / 93.12%; paired +0.0025 [-0.0005, +0.0055] |
| Fused int8 kernels for every format of a native pack, against the earlier kernels (GSQ-RCO IQ3_XXS, RTX 5080, 360 W; wikitext-2 KLD against llama.cpp on the same GGUF, 4 chunks of 16,384, 8,192 prefilled, paired) | KLD +0.00003 [-0.00032, +0.00035]; top-1 -0.09 points [-0.27, +0.12]; within noise |
| Streamed walk from 2,048-token chunks instead of 6,144 (same setup, 12 chunks of 4,096, 2,048 prefilled, paired) | KLD -0.00023 [-0.00069, +0.00018]; top-1 -0.02 points [-0.24, +0.18]; within noise |
| K-quant MMQ against the FP16 path | rel RMS 1.08e-2 against 5e-4 (MMQ carries int8 activation rounding); 100-chunk gate within run noise |

## QAD checkpoint

The [QAD pack](../model-file/qwen38-flash-next.md#flash-next-qad-pack) keeps the routed experts bit for bit and re-quantizes the checkpoint's
MXFP8 projections and NVFP4 shared experts to Q6_K. Gate: 100 chunks, 400 W + 180 W, tiers pinned, int8 KV; decode is
`basalt-bench` on two cards, int8 KV.

| Pack | PPL | KLD mean | same top-1 | decode |
| --- | --- | --- | --- | --- |
| NVFP4 | 3.3076 | 0.0628 | 91.55% | 484 tok/s |
| QAD | 3.1516 | 0.0833 | 90.49% | 470 tok/s |
| QAD, Q8_0 dense | 3.1552 | 0.0794 | 90.78% | 469 tok/s |

QAD against NVFP4, paired: dKLD +0.0205 [+0.0175, +0.0236], dNLL -0.048 [-0.055, -0.041]. The Q6_K re-quantization is
+0.0039 [+0.0025, +0.0053] of that KLD; the rest is the checkpoint, which the distillation made sharper on wikitext and
further from the BF16 model. On one RTX 5090 decode is the same (355 against 357 tok/s).

## Candidate expert quantization

Not shipped. Measured for [#37](https://github.com/jesdga95/basalt/issues/37): experts-only candidates built by swapping the
expert section of the NVFP4 pack (`tools/convert/convert.py --sections-from`); every other section byte-identical. Gate: 100
wikitext-2 chunks, int8 KV, T=3. One KLD base per table; values do not compare across bases.

Q8_0 base (base PPL 3.2306), calibration `llama-imatrix` over the same 100 chunks (per-expert `in_sum2`, 98% coverage), encoded
from the BF16 checkpoint by `llama-quantize`. The GPTQ row ran ModelOpt's group update first, with a stand-in IQ2_S-shaped
encoder in the loop rather than the real one. The NVFP4 row is re-measured on this base. The thread's GSQ Q2_0 and IQ3_S
rows are not repeated here.

| Pack | Experts | PPL | KLD mean | Same top-1 |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 (re-measured) | 63.3 GiB | 3.2643 | 0.06979 | 91.45% |
| IQ2_S gate/up, Q2_0 down, imatrix only | 34.6 GiB | 3.7118 | 0.34419 | 80.97% |
| IQ2_S gate/up, Q2_0 down, GPTQ + imatrix | 34.6 GiB | 3.9290 | 0.39327 | 79.53% |
| IQ3_XXS gate/up, Q2_0 down, imatrix only | 39.3 GiB | 3.5880 | 0.30202 | 82.50% |
| GSQ-RCO IQ3_XXS | 40.0 GiB | 3.470 | 0.2434 | 83.96% |

- The down projection cannot take an IQ2_S (or any block-256) type: at `n_ff = 640` the rows are not whole 256-value blocks,
  and the native expert format rejects non-whole blocks. Down takes a 64-block (Q2_0, 2.25 bpw) or 32-block (IQ4_NL, 4.5 bpw)
  type, which matches the shipped native packs, pairing IQ gate/up with Q2_0 or IQ4_NL down.
- Encode with `llama-quantize`, not ModelOpt's Python encoder: the same 48x512 experts take about 7 minutes in C++ against
  about 30 h in Python. Any GPTQ step runs in Python first; `llama-quantize` encodes.
- The GSQ-RCO IQ3_XXS row is not allocation-matched to the candidates. Its allocation file
  ([ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main/tensor-allocation)) gives down
  IQ4_NL on 18 of 48 layers and Q2_0 on 30, where the candidates are Q2_0 throughout, and mixes gate/up over IQ2_XXS (18),
  IQ2_XS (20), IQ2_S (20), IQ3_XXS (12) and IQ3_S (26) across the 96 fused-expert tensors, where the candidates are uniform
  IQ3_XXS. The 0.06 KLD gap at near-equal bytes (39.3 against 40.0 GiB) includes that allocation difference on top of the
  calibration difference. The GPTQ row used a stand-in encoder, so it does not settle faithful GPTQ; on this gate the cheap
  version loses to imatrix alone (0.39327 against 0.34419). No candidate replaces a shipped pack: at 34.6 GiB of experts
  under the NVFP4 dense side the file is 93 GiB in the thread's measurement, larger than the GSQ-RCO IQ3_S pack it would
  displace.

Matched-allocation rerun on the BF16 base (base PPL 3.2733): candidate encoded from BF16 with `llama-quantize` at GSQ's
per-tensor types for all 144 fused expert tensors, using the unsloth repo's imatrix for this model (45 calibration chunks)
instead of the wikitext-2 imatrix above, which was not available for the rerun. Only `experts` and `experts.layout` were
swapped into the NVFP4-DQ6_K base pack, so every other section is byte-identical to that base. The GSQ comparator was built
from the ISTA IQ3_XXS GGUF against the same base pack. Both packs carry 39.9658 GiB of experts.

| Pack | Experts | PPL | KLD mean | Same top-1 |
| --- | ---: | ---: | ---: | ---: |
| Matched allocation, unsloth imatrix | 39.9658 GiB | 4.210 | 0.4560 | 78.10% |
| GSQ-RCO IQ3_XXS | 39.9658 GiB | 3.475 | 0.2405 | 84.04% |

Matching the allocation did not close the gap in this run: mean KLD 0.4560 against 0.2405 (gap 0.22), median 0.1309 against
0.0584 (gap 0.07). A faithful GPTQ run in this setup would have to beat GSQ at matched allocation by more than the 0.07
median gap (0.22 mean), with the imatrix source held fixed. Paired intervals were not recorded for either table.

## Measured costs

Gate: 100 chunks, 400 W + 180 W, tiers pinned. Paired against the default (Q6_K dense, int8 KV),
the mean over chunks with a 95% interval. **Lossless** means the interval contains 0 or the output is bitwise equal. **Measurable**
means it excludes 0.

| Switch | Paired dKLD [95% CI] | Top-1 points | Verdict |
|---|---|---|---|
| Q6_K dense projections, against BF16 dense | -0.0072 [-0.0086, -0.0058] | +0.82 | measurable |
| Q6_K dense, against Q8_0 dense | -0.0059 [-0.0074, -0.0043] | +0.55 | measurable |
| Q8_0 dense, against BF16 dense | -0.0014 [-0.0025, -0.0003] | +0.27 | measurable |
| int8 hc copy (`hc8`) in decode | -0.0002 [-0.0014, +0.0011] | +0.02 | lossless |
| int8 activations into GDN and QSA projections | -0.0004 [-0.0014, +0.0006] | -0.04 | lossless |
| int8 activations into the shared expert | +0.0005 [-0.0004, +0.0014] | -0.02 | lossless |
| int8 activations into the head | -0.00009 [-0.00012, -0.00005] | 0.00 | measurable, 0.1% of KLD |
| int8 activations into routed experts (W4A8) | +0.0002 [-0.0008, +0.0012] | -0.15 | lossless |
| fast math and approximate intrinsics | -0.0003 [-0.0012, +0.0006] | +0.11 | lossless |
| int8 KV against fp16 KV | +0.0000 [-0.0010, +0.0010] | +0.15 | lossless |
| fp16 KV prompt attention, one fp16 mma against hi + lo parts | -0.0003 [-0.0012, +0.0006] | -0.09 | lossless |
| k8v4 KV | +0.0056 [+0.0038, +0.0073] | -0.20 | measurable |
| CPU tier against GPU tiers (98.8% of rows on the CPU) | -0.0005 [-0.0015, +0.0005] | +0.28 | lossless |
| prompt path against decode | -0.0000 [-0.0010, +0.0009] | +0.13 | lossless |
| verify window width, T 1 against T 3 | 0 | 0 | lossless, 5,100 of 5,100 rows bitwise equal |
| fp16 against fp32 indexer keys (below 2,048 tokens) | 0 | 0 | no effect, 25,500 of 25,500 rows equal |
| Q5_0 down layers on MMQ prefill and the device-planned decode tail, against the dequant GEMM and the host-planned tail: UD-Q3_K_XL (20 such layers) | -0.0005 [-0.0014, +0.0005] | +0.17 | lossless |
| the same on UD-Q2_K_XL (one such layer) | +0.0004 [-0.0006, +0.0013] | -0.03 | lossless |

All roundings off at once (BF16 dense, fp32 activations everywhere, fp16 KV, exact math): PPL 3.2866 against 3.2975 default,
KLD 0.05308 against 0.06213, top-1 92.55% against 91.59%. Removing every rounding lowers KLD by about 0.009 (15%). The Q8_0-dense
pack alone gives -0.0059 of that. The Q8_0-dense pack is about 7% slower on prose and 3% on struct than the default.

### K8V5 experiment (single RTX 5090, 475 W)

`--kv k8v5` is rotated Q8_0 K plus rotated Q5_1 V (928 bytes per cell). Measured on `Qwen3.8-FN-NVFP4.v2`, 100 wikitext
chunks of 512 tokens, T 3 verify windows, `--spec 5`, adaptation off, and `--expert-cache 9000` pinned: without a fixed slot
count the automatic tier sizes itself from free VRAM, placement moves between processes, and rows stop being comparable.

| Format | KLD mean | KLD p99.9 | Top-1 | PPL | KV pool |
|---|---:|---:|---:|---:|---:|
| fp16 | 0.06231 | 1.888 | 91.74% | 3.3008 | 2,048 B/cell |
| int8 | 0.06198 | 1.767 | 91.76% | 3.3050 | 1,056 B/cell |
| k8v5 | 0.06267 | 1.955 | 91.64% | 3.3068 | 928 B/cell |
| k8v4 | 0.06775 | 1.813 | 91.33% | 3.3173 | 816 B/cell |

Paired over the 100 chunks, 95% chunk-bootstrap interval:

- k8v5 against int8: dKLD +0.0007 [-0.0009, +0.0021], top-1 -0.12 [-0.37, +0.15] points: lossless.
- k8v5 against fp16: dKLD +0.0004 [-0.0011, +0.0017], top-1 -0.09 [-0.34, +0.17] points: lossless.
- k8v5 against k8v4: dKLD -0.0051 [-0.0068, -0.0035], top-1 +0.31 [+0.04, +0.60] points: k8v5 is better.

The allocation deltas match the format exactly: at 4,096 cells the QSA layers take 5,505,024 B more than k8v4's pools and
6,291,456 B less than int8's, i.e. 112 B and 128 B a cell over 12 layers and 4,096 cells. The p99.9 is 10.7% above int8's
while the mean is indistinguishable, and the maximum is below int8's (19.86 against 20.06). Verify-window width does not
change the output: T 1 and T 5 against T 3 are 5,100 of 5,100 rows bitwise equal, and two runs of one format with the
tiers pinned are row-for-row identical.

Throughput at the same settings (16K prefill, then the decode fixtures): prefill 7,202 tok/s against k8v4's 7,181 and int8's
7,837; struct decode 457 tok/s against 444 and 484. The 5.6% gap to int8 on struct is the fused verify-window kernel
(`qsa_dec_attn`, used for int8; k8v5 uses the batched decode reader like k8v4); the bytes
moved are 12% below int8's.

UD-IQ1_S, converted as shipped (layer 18: IQ2_S gate, IQ2_XXS up; each half on its own format's kernels, the same bits as
a uniform layer's rows): PPL 3.4049, KLD 0.2676, top-1 82.76% (100 chunks, T 3, int8 KV, resident experts).

The Q5_0 rows: KLD 0.0943 against 0.0948 on UD-Q3_K_XL, 0.1520 against 0.1517 on UD-Q2_K_XL, tiers auto-sized. The
device-planned tail runs only when every layer's expert formats are in it, so on these packs the decode rounding moves as well as
the prompt's.

IQ2_S, IQ3_XXS and IQ3_S gate/up with Q5_1 down can use the device-planned tail. On the mixed IQ3_S-Q4 pack, enabling
these pairs changes the decode path. With tiers pinned, the BF16 gate (100 chunks, T 3, INT8 KV) measured PPL 3.23857 to
3.24341, mean KLD 0.0954673 to 0.0954654, and top-1 agreement 89.8314% to 89.8471%.

## 6-bit dense projections

The NVFP4 pack's default `DQ6_K` stores attention q/k/v/o, GDN qkv/z/out and the shared experts' gate/up as Q6_K. The `DQ8` variant
stores them as Q8_0. Each tensor is quantized once from NVIDIA's BF16, never from the Q8_0 copy (which would round twice).

Speed, 400 W + 180 W, ABBA, 6 fresh processes per arm:

| Test | 8-bit dense tok/s | 6-bit dense tok/s | Change |
|---|---:|---:|---:|
| prose | 213.4 | 229.9 | +7.8% |
| conversation | 251.0 | 265.1 | +5.6% |
| structured | 420.4 | 463.5 | +10.2% |
| prefill 8K and 32K | 3,806 and 7,791 | 3,845 and 7,856 | +1% |

Quality: the Q6_K against Q8_0 dense row of [measured costs](#measured-costs).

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
quality suite in [Qwen4-35B-A3B peer-side prompt reduction](qwen4-35b-a3b-peer-reduce.md). A peer's prompt stages run each card's own
cuBLAS algorithms; `--diag-main-card-bits` gives them the main card's and the stages are then bitwise
([diagnostics](../configuration/diagnostics.md)). `gpu-mode split` against `--diag-gpu-same` is bitwise under the same flag, tokens and logits.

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

What the two flags do, on every MoE model: [quality](quality.md#lossy-routing-flags). On Flash-Next they need the device-planned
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
