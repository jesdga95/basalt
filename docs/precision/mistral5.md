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
| Attention cache | FP8 (E4M3) or int8, 528 bytes per position and layer, with BF16 for MTP. Optional `--kv nvfp4` uses Hadamard-rotated E2M1 keys and values with one E4M3 scale per 16 channels, 288 bytes including scales, also for MTP. The FP8 indexer stays at 132 bytes in every mode. |

Nothing is rounded twice: every MXFP8 tensor comes from the BF16 checkpoint in one step, and a pack holds one copy of each tensor.

- **Decode:** the MXFP8 projections and the routed experts on the card read 8-bit activations (q8_1: int8 codes with one
  scale per 32 values), quantized from the FP32 rows once a product; experts the CPU computes read the same q8_1 activations in
  the shared CPU kernels. The card and the CPU sum the same product in a different order, so a greedy reply can depend on which
  experts sit where.
- **Prompt:** the MXFP8 projections are W8A8 products on the FP8 block-scaled tensor cores (activations rounded to E4M3 per 32
  values); the experts run grouped by expert on the int8 tensor cores against their MXFP4 bytes in place. A read of 32 rows or
  fewer runs as decode windows. A prompt chunk's DeltaProduct scan sums a row's dot products of the state in a different order from a window's scan (all of
  a row's dots together, the steps' coupling from the rows' inner products), so a prompt's states and a window's differ in the last
  FP32 bits; both are within 1e-6 of an FP64 reference.
- **Indexer:** the scores that choose each row's best 2,048 keys use the FP8 indexer keys the release specifies; the attention
  itself reads the FP8 key and value rows.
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

`--kv int8` and a second card (`--gpu-mode peer`) are not scored here; the peer's experts are the same bits and compute on the
card in the same way as the main card's.

### NVFP4 cache quality

Keep FP8 for best agreement with the reference. Use `--kv nvfp4` when the smaller cache is worth a measurable
loss of precision. At 131,072 positions with drafting off, the single-slot pool fell from 877 to 637 MiB.
Both totals include 201 MiB of fixed state. The indexer and the model weights are unchanged.

The paired run used the same 417 conversations and 491,059 assistant rows on an RTX 5090 at 475 W, with
`--spec 0`, 15 CPU workers and the same frozen expert placement (220 GPU copies per layer on average).
The baseline was `09a19e38d` and the NVFP4 build was `dafa00e94`. Each ± is one standard error from 2,000
conversation bootstrap samples. The last row uses paired samples and unrounded values.

| Cache | Mean KLD | Top-1 agreement | PPL / reference PPL |
| --- | ---: | ---: | ---: |
| FP8 | 0.006022 ± 0.000160 | 97.321 ± 0.062% | 1.005128 ± 0.000201 |
| NVFP4 | 0.011154 ± 0.000291 | 96.335 ± 0.080% | 1.010790 ± 0.000348 |
| NVFP4 minus FP8 | +0.005131 ± 0.000144 | −0.986 ± 0.032 percentage points | +0.005662 ± 0.000260 |

The scorer used the top 256 predictions plus the remaining probability mass. It bounded missing reference
IDs by the row minimum (2,736,864 occurrences for FP8 and 3,499,232 for NVFP4). All target tokens counted
toward perplexity. This comparison measures the target model. Drafting speed is covered in the
[model guide](../models/mistral5.md#speed).

## Reproduce

```sh
basalt-bench --model Mistral-5-Nano-Preview-MXFP4.basalt --quality ref_mistral5_nano_assistant.safetensors --quality-max-context 34000
```

The reference file and corpus are the `mistral5-nano-preview/` folder of
[jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) ([scoring a pack](quality-suite.md#score-a-basalt-pack)).
