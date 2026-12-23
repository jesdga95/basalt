# Muse Glimmer 1.5 precision

Where Muse Glimmer 1.5 rounds and how its output compares. Guide: [Muse Glimmer 1.5](../models/museglimmer.md). Pack:
[model file](../model-file/museglimmer.md).

## Summary

- **The weights are Meta's NVFP4 release, bit for bit.** The converter's verify step rebuilds every release tensor from
  the pack and compares bytes ([model file](../model-file/museglimmer.md#metas-bits-unchanged)).
- **Decode is A16:** every product takes the release's NVFP4 weights against bf16 activations. Teacher-forced on eight chat
  prompts, the engine's decode matches an fp32 reference of the same weights and activations to mean KLD 0.00007 (top-1
  99.6%; the misses are near-ties).
- **The prompt path runs W4A4:** the MLP's activations rounded to NVFP4 with the release's static input scales (the
  release's recipe), the attention projections' with per-token scales; the embedding stays A16 and the prompt path runs no
  head. Reading the attention's projections in 4 bits costs 0.008 KLD on the rows after a prompt and reads a 16K prompt about
  half again as fast ([guide](../models/museglimmer.md#arithmetic)).
- **Against the BF16 model** over quality suite v2 (`--kv int8`, decode), split: mean KLD 0.0493, top-1 93.09%
  ([below](#quality-suite)); an 8-bit pack of the BF16 model scores 0.0084 and 97.19% ([8-bit packs](#8-bit-packs)).
- **Tensor on two cards is not bitwise against one card and is opt-in:** on a sample of quality suite v2 it is as close to
  the same weights with fp16 cells as split is, KLD 0.0093 +- 0.0007 and 0.0090 +- 0.0006 with `--kv nvfp4`
  ([below](#tensor-parallel)).
- **Greedy tokens do not depend on batching or drafting:** alone, in any slot and beside other slots, drafted or not, a
  request gives the same tokens; a split over several cards gives one card's.

## Weights

| Tensors | Stored as | From the release |
| --- | --- | --- |
| Attention projections (q, gate, k, v stacked; o), MLP, embedding, head | NVFP4 planes (E2M1, an E4M3 scale per 16 values, the FP32 tensor scale) | the release's bytes, re-laid out losslessly |
| Norms | BF16 | as stored |
| The MLP's input scales | FP32 | as stored |

## Activations

The release trains the MLP's activations to NVFP4 (quantization-aware distillation) and serves the attention projections and
the head in BF16; it also allows W4A16 on hardware without NVFP4 activations. Both are measured here against the BF16 base
model ([meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)), fp32 on the CPU,
on eight chat-templated prompts (chat, code, a C bug fix, Spanish, Chinese, arithmetic, verse; 1,409 positions):

| NVFP4 weights with | mean KLD vs BF16 | median | p99 | top-1 vs BF16 |
| --- | ---: | ---: | ---: | ---: |
| bf16 activations (A16) | 0.171 | 0.076 | 1.72 | 80.98% |
| MLP activations NVFP4, per-token scale (the training recipe) | 0.209 | 0.092 | 1.56 | 75.80% |
| MLP activations NVFP4, the release's static input scales (as ModelOpt runtimes serve it) | 0.209 | 0.092 | 1.52 | 78.28% |

A16 is closer to the base on every prompt. Decode runs A16; a prompt chunk runs the MLP with static-scale NVFP4 activations,
which reads long prompts at several times the A16 rate.

## The prompt path

Eight prompts: the first 101 tokens through the prompt path, then the next 601 rows scored by A16 decode (teacher-forced):

| Prompt path | vs A16: KLD / top-1 | vs MLP-NVFP4 static: KLD / top-1 | vs BF16: KLD / top-1 |
| --- | --- | --- | --- |
| MLP W4A4 (static scales), attention A16 | 0.0083 / 94.3% | 0.063 / 86.7% | 0.166 / 80.9% |
| MLP and attention W4A4 (per-token scales) | 0.0297 / 91.4% | 0.090 / 85.7% | 0.181 / 80.0% |

Rounding the attention's projections too moves the rows after the prompt three to four times as far.

## KV cache

`--kv fp16` (the default) keeps the keys and values in fp16; `int8` keeps signed 8-bit codes with an fp16 scale per 64
channels (272 bytes per position and layer against 512); `fp8` unit-scale E4M3; `nvfp4` stores the 13 global layers as Meta
publishes the cache (E2M1 codes, an E4M3 scale per 16 channels, 144 bytes) and keeps the window layers' rings fp16.
Eight prompts as above, against A16:

| `--kv` | mean KLD | top-1 |
| --- | ---: | ---: |
| fp16 | 0.0083 | 94.3% |
| int8 | 0.0098 | 94.5% |
| fp8 | 0.0168 | 93.3% |

## Tensor parallel

Tensor on two cards is not bitwise against one card. In decode each card sends its partial sums as int8 codes with a BF16
scale per 32 values, and both cards add the same coded partials, so they hold the same bits. In a prompt the attention's heads
cross as the NVFP4 rows the output product reads and both cards hold its exact FP32 sum; the MLP's partial sums still cross
rounded. The tensor path is opt-in, not the default.

71 conversations of the [Quality suite](#quality-suite) (58,083 scored rows, decode windows of 16 rows, `--kv nvfp4`), run on a
fine-tune of the release (`Muse-Glimmer-1.5-30B-OBLITERATED`, NVFP4), each setup against split with `--kv fp16`:

| | mean KLD from split fp16 | same top-1 |
| --- | ---: | ---: |
| split, `--kv nvfp4` | 0.00897 +- 0.00063 | 97.190% |
| tensor, `--kv nvfp4` | 0.00926 +- 0.00072 | 97.125% |

Tensor's output differs from split's (KLD 0.0080 between them, 97.51% the same top-1), by no more than either differs from the
fp16 cells. This is a sample; the whole suite has not been run on this arithmetic.

The whole suite on the exchange before it, which summed FP32 partials in decode and BF16 ones in prompts (`--kv int8`,
`--spec 0`, decode, against the BF16 reference):

| | mean KLD | top-1 | PPL ratio |
| --- | ---: | ---: | ---: |
| split | 0.049224 +- 0.001199 | 93.0982% +- 0.1626% | 1.070625 +- 0.001895 |
| tensor | 0.049325 +- 0.001198 | 93.0855% +- 0.1635% | 1.071217 +- 0.001893 |

Paired tensor minus split: KLD +0.000101 +- 0.000085, about 0.2% of the split KLD; top-1 -0.0127% +- 0.0211%
(-0.000127 +- 0.000211 as fractions).

## Quality suite

[Quality suite v2](quality-suite.md) against the assistant reference `ref_glimmer15_bf16_assistant.safetensors` (SHA-256
`603c9e038b1296ec403dce77f44dafb4c287a8d1c761604c89d4051555e15e98`) of Meta's BF16 model
(`meta-models/Muse-Glimmer-1.5-30B`, commit `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`; the BF16 model wrote the
conversations' assistant turns and its own reference), 417 conversations, 322,164 assistant rows, `--kv int8`, `--spec 0`,
each row scored through decode. Error bars are the conversation bootstrap's. The table and PPL ratio are the split baseline;
tensor's paired cost is [above](#tensor-parallel).

| | rows | mean KLD | top-1 |
| --- | ---: | ---: | ---: |
| chat | 176,421 | 0.0587 | 91.74% |
| code | 57,777 | 0.0267 | 96.15% |
| long | 7,007 | 0.0456 | 94.38% |
| multi | 55,328 | 0.0607 | 91.98% |
| reason | 17,720 | 0.0116 | 97.57% |
| tools | 7,911 | 0.0106 | 97.62% |
| all | 322,164 | 0.0493 +- 0.0012 | 93.09 +- 0.16% |

PPL ratio 1.071 +- 0.002. With `--kv nvfp4` the same rows score mean KLD 0.0538 +- 0.0013, top-1 92.74 +- 0.16%, PPL ratio
1.077 +- 0.002 (chat 0.0636 / 91.37%, code 0.0311 / 95.70%, long 0.0567 / 93.76%, multi 0.0648 / 91.64%, reason 0.0132 /
97.45%, tools 0.0119 / 97.78%). The reference is in the
[quality dataset](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/main).

## STQ packs

Community [dense STQ-Trellis (`PAIR1`) packs](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt)
quantize all 260 attention and MLP projections across the 52 layers directly from `meta-models/Muse-Glimmer-1.5-30B` BF16
between 1.50 and 4.00 bpw (`rate_n = 24..64`, type IDs `192..212` in the `stq` section, allocating `0.50 bpw` more to
attention than MLP on average) while keeping the token embedding, output head, norms, vision tower and DFlash 2 drafter
unchanged:

- **Decode (`T = 1..64`):** trellis weights are decoded on the fly against Hadamard-128 rotated FP16 activations using
  overflow-safe FP16 block-MMA accumulation with FP32 outer folding. Outputs preserve exact 32-bit row identity across
  batch and window widths (`T = 1..64`), CUDA graph capture/replay, `--spec 16` verification, and `--gpu-mode split`.
- **Prompt (`M = 1..kChunk`):** attention and MLP projections default to block-scaled MXFP8 (`mxf8f6f4`, FP32
  accumulation) with row-invariant chunk splits (independent of chunk boundaries or split card cuts).

Measured over the full [quality suite v2](quality-suite.md) (`417` conversations, `322,164` assistant rows, same BF16
reference in [jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/main),
`--quality-max-context 36864 --kv fp16 --spec 0`, `2000` paired bootstrap resamples):

| Pack | Avg bpw | Text weights | KLD mean | KLD median | Top-1 | PPL ratio |
|---|---:|---:|---:|---:|---:|---:|
| Published `NVFP4` pack (`--kv fp16`) | ~4.5 | 14.59 GiB | 0.0491 | 0.0026 | 93.10% | 1.0707 |
| `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` | 3.59 | 11.93 GiB | 0.0353 | 0.0012 | 94.27% | 1.0386 |
| `Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt` | 3.09 | 10.47 GiB | 0.0638 | 0.0022 | 92.43% | 1.0689 |
| `Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt` | 2.59 | 9.00 GiB | 0.1201 | 0.0050 | 89.61% | 1.1404 |
| `Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt` | 2.09 | 7.54 GiB | 0.2489 | 0.0132 | 84.90% | 1.3121 |

Per-domain mean KLD / top-1 across the six domains:

| Domain | `STQ 3.50-Attn4.00` | Published `NVFP4` | `STQ 3.00-Attn3.50` | `STQ 2.50-Attn3.00` | `STQ 2.00-Attn2.50` |
|---|---:|---:|---:|---:|---:|
| `chat` (176,421) | 0.0438 / 92.96% | 0.0584 / 91.77% | 0.0797 / 90.71% | 0.1491 / 87.27% | 0.3064 / 81.70% |
| `code` (57,777) | 0.0182 / 96.84% | 0.0271 / 96.10% | 0.0325 / 95.88% | 0.0614 / 94.28% | 0.1316 / 91.43% |
| `long` (7,007) | 0.0270 / 95.93% | 0.0458 / 94.45% | 0.0450 / 94.98% | 0.0807 / 93.19% | 0.1649 / 89.75% |
| `multi` (55,328) | 0.0404 / 93.67% | 0.0604 / 91.98% | 0.0721 / 91.55% | 0.1389 / 88.36% | 0.2905 / 83.01% |
| `reason` (17,720) | 0.0054 / 98.37% | 0.0114 / 97.55% | 0.0107 / 97.77% | 0.0209 / 96.91% | 0.0485 / 95.06% |
| `tools` (7,911) | 0.0076 / 98.33% | 0.0108 / 97.59% | 0.0142 / 97.52% | 0.0269 / 96.69% | 0.0545 / 94.89% |

In paired bootstrap (`B = 2000`), `3.50bpw-Attn4.00` improves on the published `NVFP4` pack across all six domains
(`ΔKLD = -0.0138 +- 0.0004`, `-28.2%`, `Δtop-1 = +1.17 +- 0.05 pp`) in `2.66 GiB` less text weight VRAM, while
`3.00bpw-Attn3.50` improves on `NVFP4` on `long`, `reason`, and overall PPL ratio (`1.0689` vs. `1.0707`) at `4.13 GiB`
less text VRAM. Switching KV cache from `--kv fp16` to `--kv int8` changes KLD by `+0.0002 +- 0.0000` (`Δtop-1 = -0.02 +-
0.01 pp`) across all 417 conversations (which is why `--kv fp16` is used above to isolate weight error, while `--kv int8`
is recommended for serving).

Reproduce any row against `ref_glimmer15_bf16_assistant.safetensors` with:

```sh
basalt-bench --model Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt --kv fp16 --spec 0 --quality --quality-ref ref_glimmer15_bf16_assistant.safetensors --quality-max-context 36864 --quality-boot 2000
```

## 8-bit packs

An 8-bit pack rounds the BF16 checkpoint's embedding, head and projections to MXFP8: per 32 values the smallest power of
two that brings the largest magnitude within E4M3's 448, each value divided by it and rounded to the nearest E4M3 code
(nearest even). The norms, the vision tower, the drafter and the KV cache are as in the NVFP4 pack.

- **Embedding:** a token's row is its codes times their scales, exact in fp32, then the norm.
- **Decode:** a product's input rows are rounded to Q8_1 (int8 with an fp16 scale per 32 values) and multiplied with the
  MXFP8 weights on the tensor cores, each block's dot exact, the sums in fp32 in one fixed order (W8A8): a row's bits do
  not depend on the window's other rows. The MLP's SwiGLU is taken in fp32 and rounded to Q8_1 for the down projection.
- **Prompt:** a product's input rows are rounded to MXFP8 (E4M3 codes, a power-of-two scale per 32 values) and multiplied
  on the block-scaled FP8 tensor cores with FP32 accumulation. The SwiGLU is fused into the gate and up product, written
  as fp16 and rounded to MXFP8 for the down projection.
- **Quality suite:** Meta's BF16 checkpoint as an 8-bit pack, over the [suite above](#quality-suite) (417 conversations,
  322,164 assistant rows, `--kv int8`, `--spec 0`, decode): mean KLD 0.0084 +- 0.0002, top-1 97.19 +- 0.07%, PPL ratio
  1.0072 +- 0.0002. The NVFP4 pack on the same rows: 0.0493 +- 0.0012, 93.09 +- 0.16%, 1.071 +- 0.002.
