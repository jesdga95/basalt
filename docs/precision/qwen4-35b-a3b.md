# Qwen4-35B-A3B precision

What the `qwen4exp` pack of Qwen4-35B-A3B costs against the BF16 model. Where each stage rounds is Flash-Next's
([compute detail](qwen38-flash-next.md#where-each-stage-rounds)) at this model's widths; the method is the
[quality suite](quality-suite.md).

- **Drafting:** greedy output with either drafter on is bitwise identical to plain decoding. The DFlash 2 drafter with
  the pack's draft vocabulary proposes only the listed and context-row tokens: their scores are the whole head's, so only
  the drafts change, never what verify keeps. When a request starts from another slot's checkpoint, DFlash 2 leaves out
  the draft history that was not copied; a prompt chunk that commits only its tail moves that floor past the gap. One-slot
  serving keeps the usual draft window for checkpoint resumes and conversation restores.
- **Batching:** every slot's tokens are bitwise its tokens alone (`tools/batch_identity.py` at 2, 8, 16 and 64 slots).

## Where each stage rounds

| Stage | Format |
| --- | --- |
| Routed experts | NVFP4 (E2M1 codes, UE4M3 scales per 16 values, an FP32 scale per matrix): from BF16, rounded against statistics of each expert's inputs (`--expert-stats`: weighted scales and GPTQ error feedback, the published pack), else per 16 values the scale of least squared error; or the checkpoint's own codes and scales for an NVFP4 checkpoint |
| Dense projections (attention, GDN, QSA, shared expert), indexer q and k | int8 rows, one FP32 scale per row (amax / 127), the only copy of the layers' attention, GDN and shared-expert projections (`--dense-i8 only`); a pack built without it holds Q6_K or Q8_0 |
| Router, GDN alpha/beta, indexer, PLE key/value | BF16 as stored |
| Hyper-connection down and up matrices | E4M3 rows with one BF16 scale each (`hc_fp8`), rounded once from BF16, their only copy; the prompt path rounds its activations to E4M3 per token (amax / 448) |
| n-gram table (PLE) | IQ4_NL (`--ple-q iq4_nl`): one signed fp16 scale per 32 values, the best of 16 candidates by least squares weighted by x², so a positive peak can take the codebook's -127 end; else Q8_0 |
| Output head | int8 rows, one FP32 scale per row (amax / 127), rounded once from BF16 (`head_i8`), its only copy |
| Token embedding | Q8_0 |
| MTP drafter | Q8_0 and BF16 dense; Q2_0 experts |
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
| chat | 92,124 | 0.0970 ± 0.0055 | 91.44 ± 0.36% | 1.0661 |
| multilingual | 33,823 | 0.1273 ± 0.0089 | 91.18 ± 0.47% | 1.0834 |
| code | 59,558 | 0.0144 ± 0.0008 | 97.63 ± 0.11% | 1.0087 |
| reasoning | 10,732 | 0.0188 ± 0.0016 | 97.76 ± 0.18% | 1.0090 |
| tools | 5,211 | 0.0525 ± 0.0039 | 96.60 ± 0.27% | 1.0235 |
| long | 4,011 | 0.0590 ± 0.0027 | 94.54 ± 0.19% | 1.0404 |
| all | 205,459 | 0.0721 ± 0.0037 | 93.71 ± 0.25% | 1.0473 |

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

## EXL3 packs

The [EXL3 pack](../model-file/qwen4-35b-a3b.md#qwen4-35b-a3b-exl3-pack) at 6.08 bpw on an RTX 5080 16 GB (power limit 396 W),
by n-gram table. KLD is the [wikitext KLD](quality.md#wikitext-kld) gate, 100 chunks, against Unsloth's Q8_0 GGUF, whose own
n-gram table is the Q8_0 one; the EXL3 rounding is the same in all three, so the difference is the n-gram table. The ± is the
95% interval over the chunks.

| n-gram table | From | Pack | KLD, drafting off / DFlash 2 | Same top-1, drafting off / DFlash 2 |
|---|---|---|---|---|
| `EXL3R_8`, 19.4 GiB | the checkpoint | 47.7 GiB with the published pack as BASE | 0.0316 ± 0.0019 / 0.0316 ± 0.0020 | 92.49% / 92.52% |
| IQ4_NL, 10.7 GiB | the published pack | 39.0 GiB | 0.0360 ± 0.0023 / 0.0357 ± 0.0021 | 92.30% / 92.17% |
| Q8_0, 20.3 GiB | the GGUF | 48.6 GiB | 0.0321 ± 0.0021 / 0.0314 ± 0.0018 | 92.50% / 92.84% |

Paired over the same chunks with drafting off, `EXL3R_8` is 0.0005 ± 0.0009 KLD below the Q8_0 table and 0.0045 ± 0.0011 below
IQ4_NL. Decode without drafting is the same for all three: 179-180 tok/s from a short prompt, 161-163 after 126K tokens. With
DFlash 2, `EXL3R_8` decodes 236 tok/s from a short prompt, against 243 with IQ4_NL and 256 with Q8_0 (drafts accepted 65%, 66%
and 71%); after 126K tokens all three are 200-208 tok/s, within run-to-run noise. Decode is 800 tokens at temperature 0, two
runs of each pack in ABCCBA order on one build, with the same expert placement.
