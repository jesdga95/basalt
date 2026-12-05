# Qwen4-35B-A3B precision

What the `qwen4exp` pack of Qwen4-35B-A3B costs against the BF16 model. Where each stage rounds is Flash-Next's
([compute detail](qwen38-flash-next.md#where-each-stage-rounds)) at this model's widths; the method is the
[quality suite](quality-suite.md).

- **Drafting:** greedy output with either drafter on is bitwise identical to plain decoding.
- **Batching:** every slot's tokens are bitwise its tokens alone (`tools/batch_identity.py` at 2, 8, 16 and 64 slots).

## Where each stage rounds

| Stage | Format |
| --- | --- |
| Routed experts | NVFP4 (E2M1 codes, UE4M3 scales per 16 values, an FP32 scale per matrix): from BF16, rounded against statistics of each expert's inputs (`--expert-stats`: weighted scales and GPTQ error feedback, the published pack), else per 16 values the scale of least squared error; or the checkpoint's own codes and scales for an NVFP4 checkpoint |
| Dense projections (attention, GDN, QSA, shared expert), indexer q and k, hyper-connection matrices | int8 rows, one FP32 scale per row (amax / 127), the only copy of the layers' attention, GDN and shared-expert projections (`--dense-i8 only`); a pack built without it holds Q6_K or Q8_0 |
| Router, GDN alpha/beta, indexer, PLE key/value | BF16 as stored |
| Hyper-connections | int8 copy, one fp16 scale per 32 inputs (`hc8`); E4M3 rows with one BF16 scale each (`hc_fp8`) for the hyper-connection reads, rounded once from BF16 |
| n-gram table (PLE) | IQ4_NL (`--ple-q iq4_nl`), else Q8_0 |
| Output head, token embedding | Q8_0; the decode windows' head reads an int8 copy of the output head (`head_i8`), one FP32 scale per row (amax / 127), rounded once from BF16 |
| MTP drafter | Q8_0 and BF16 dense, plus an int8 copy; Q2_0 experts |
| DFlash 2 drafter | fc, q, k, v, o, gate, up, down Q8_0; the convolutions' kernel projections and the selector BF16 (drafts only: the target verifies every draft) |
| KV cache | fp16 (default) or int8 |

## Quality against BF16

### Expert rounding

The reference is the BF16 model in vLLM, teacher-forced over the [quality suite](quality-suite.md)'s conversations (here the chat and
multilingual sets and 20 code conversations, 139,711 assistant rows): its top-K log-probabilities at every assistant row. The packs
score through the decode path on the RTX 5090, `--ple-io ram`. They differ only in how the routed experts are rounded and in the
n-gram table's format; their dense projections are Q6_K or Q8_0, where the published pack holds int8 rows.

| Experts | n-gram table | KLD mean | Top-1 | chat KLD | multi KLD | code KLD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Model Optimizer's rule (scale amax / 6) | Q8_0 | 0.1191 | 90.87% | 0.1230 | 0.1488 | 0.0197 |
| least-squares scales | Q8_0 | 0.1037 | 91.43% | 0.1074 | 0.1288 | 0.0178 |
| weighted scales | Q8_0 | 0.1016 | 91.56% | 0.1055 | 0.1255 | 0.0171 |
| weighted scales | IQ4_NL | 0.1029 | 91.56% | 0.1064 | 0.1281 | 0.0176 |
| error feedback (gate and up: the layer's input correlation, down: the expert's own) | IQ4_NL | 0.0966 | 91.86% | 0.0980 | 0.1256 | 0.0157 |

Paired against the first row, error feedback lowers KLD by 0.0225 ± 0.0013 and raises top-1 by 0.99 ± 0.08 points. The last row is
the published pack's expert rounding and table format. The calibration conversations come from smoltalk (chat), aya_dataset (its
non-English rows) and self-oss-instruct-sc2 (code), none of them a quality-suite source.

### The published pack, every kind

The published pack over the whole quality suite (417 conversations, 205,459 assistant rows), same reference, `--kv int8`,
`--ple-io ram`:

| Kind | Rows | KLD mean | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: | ---: |
| chat | 92,124 | 0.0974 ± 0.0055 | 91.31 ± 0.37% | 1.0660 |
| multilingual | 33,823 | 0.1233 ± 0.0085 | 91.15 ± 0.49% | 1.0819 |
| code | 59,558 | 0.0147 ± 0.0008 | 97.62 ± 0.12% | 1.0085 |
| reasoning | 10,732 | 0.0197 ± 0.0015 | 97.45 ± 0.19% | 1.0117 |
| tools | 5,211 | 0.0537 ± 0.0037 | 96.24 ± 0.27% | 1.0257 |
| long | 4,011 | 0.0611 ± 0.0034 | 94.27 ± 0.35% | 1.0385 |
| all | 205,459 | 0.0718 ± 0.0037 | 93.62 ± 0.25% | 1.0472 |

### Activations

Decode windows feed the routed experts 16-bit activations. Quantizing them to FP4 as well (W4A4, calibrated per-layer scales)
raised KLD over the whole suite from 0.0718 to 0.1074 and lowered top-1 from 93.62% to 92.08%, most of it on chat and
multilingual, so decode keeps A16. Prompt reads of 1,024 tokens or more run the experts as FP4 products, which costs nothing
measurable on the short kinds; on the long conversations' prompt reads it is KLD 0.0611 against 0.0537 with 16-bit
activations, at about twice the prompt-read speed.

### KV cache

`--kv int8` against `--kv fp16` on the same pack, paired over the chat (every third conversation) and multilingual sets: KLD
+0.0016 ± 0.0012 on chat and +0.0006 ± 0.0015 on multilingual, top-1 +0.05 ± 0.11 and +0.08 ± 0.11 points. The multilingual gap to
BF16 comes from the NVFP4 weights, not the cache.

### Written conversations in transformers

Teacher-forced over 28 written conversations (chat, code and reasoning turns, thinking off, rendered with Qwen's encoder), the
reference being the BF16 model in transformers, `--kv fp16`, RTX 5090 alone. These packs hold Model Optimizer's rule experts
and Q8_0 n-gram tables.

| Pack | Conversations, rows | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| From Qwen's BF16 checkpoint | 28, 12,383 | 0.0230 ± 0.0028 | 0.0033 | 0.260 | 95.19 ± 0.29% | 1.0015 |
| From RadixArk's NVFP4 checkpoint (calibrated expert scales) | 28, 12,383 | 0.0196 ± 0.0022 | 0.0027 | 0.223 | 95.69 ± 0.28% | 1.0009 |

Qwen's FP8 checkpoint ([Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)) converts to a pack that scores the
same as the BF16 route within the error bars: its experts are dequantized from block FP8 and rounded to NVFP4 once, so they
carry the FP8 release's rounding as well. Measured on one reference run against the BF16-route pack (the same 28 written
conversations, 12,975 scored rows): KLD 0.0235 ± 0.0022 vs 0.0235 ± 0.0029, top-1 95.13 ± 0.39% vs 95.36 ± 0.28%.

These conversations are written text read teacher-forced, not the model's own greedy turns, so their KLD runs lower than the vLLM
sets above, whose chat and multilingual turns weigh heavily; compare rows within one table, not across tables or with another
model's page.
