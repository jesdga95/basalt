# Qwen4-35B-A3B precision

What the `qwen4exp` pack of Qwen4-35B-A3B costs against the BF16 model. Where each stage rounds is Flash-Next's
([compute detail](qwen38-flash-next.md#where-each-stage-rounds)) at this model's widths; the method is the
[quality suite](quality-suite.md).

- **Drafting:** greedy output with a drafter on is bitwise identical to plain decoding at the same expert placement. The
  drafter's VRAM can shrink the expert cache, and an expert computed on the CPU rounds differently from the GPU, so where
  not every expert is resident a greedy reply can fork after some tokens. The DFlash 2 drafter with the pack's draft
  vocabulary proposes only the listed and context-row tokens: their logits are bitwise the whole head's
  (`native_q8_0_mmvq_rows`), normalized over the scored rows, ties ranked by column. Only the proposals change; the
  target still verifies every proposal.
- **Batching:** every slot's tokens are bitwise its tokens alone (`tools/batch_identity.py` at 2, 8, 16 and 64 slots).

## Where each stage rounds

| Stage | Format |
| --- | --- |
| Routed experts | NVFP4 (E2M1 codes, UE4M3 scales per 16 values, an FP32 scale per matrix): Model Optimizer's rule from BF16, or the checkpoint's own codes and scales for an NVFP4 checkpoint |
| Dense projections (attention, GDN, QSA, shared expert) | Q6_K or Q8_0 |
| Router, GDN alpha/beta, indexer, PLE key/value | BF16 as stored |
| Hyper-connections | int8 copy, one fp16 scale per 32 inputs (`hc8`) |
| n-gram table (PLE) | Q8_0 |
| Output head, token embedding | Q8_0 |
| MTP drafter | Q8_0 and BF16 dense; Q2_0 experts |
| DFlash 2 drafter | q, k, v, o, gate, up, down NVFP4 (rounded at load from their Q8_0); fc and convolutions Q8_0; selector BF16 (drafts only: the target verifies every draft; the VRAM freed can move expert and KV placement) |
| KV cache | fp16 (default) or int8 |

## Quality against BF16

The reference is the BF16 model in transformers, teacher-forced over 28 written conversations (chat, code and reasoning
turns, thinking off, rendered with Qwen's encoder): its top-K log-probabilities at every assistant row. The pack scores
through the decode path on the RTX 5090 alone, `--kv fp16`.

| Pack | Conversations, rows | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| From Qwen's BF16 checkpoint | 28, 12,383 | 0.0230 ± 0.0028 | 0.0033 | 0.260 | 95.19 ± 0.29% | 1.0015 |
| From RadixArk's NVFP4 checkpoint (calibrated expert scales) | 28, 12,383 | 0.0196 ± 0.0022 | 0.0027 | 0.223 | 95.69 ± 0.28% | 1.0009 |

Qwen's FP8 checkpoint ([Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)) converts to a pack that scores the
same as the BF16 route within the error bars: its experts are dequantized from block FP8 and rounded to NVFP4 once, so they
carry the FP8 release's rounding as well. Measured on one reference run against the BF16-route pack (the same 28 written
conversations, 12,975 scored rows): KLD 0.0235 ± 0.0022 vs 0.0235 ± 0.0029, top-1 95.13 ± 0.39% vs 95.36 ± 0.28%.

The two packs above differ only in their experts' codes and scales: RadixArk's calibrated scales are closer to BF16. These
conversations are written text read teacher-forced, not the model's own greedy turns, so their KLD runs higher than a
reference of model-written streams ([Qwen3.6-35B-A3B's](qwen36-35b-a3b.md#quality-against-bf16) is one); compare the rows
with each other, not with another model's page.
