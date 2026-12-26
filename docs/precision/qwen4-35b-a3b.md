# Qwen4-35B-A3B precision

What the `qwen4exp` pack of Qwen4-35B-A3B costs against the BF16 model. Where each stage rounds is Flash-Next's
([compute detail](qwen38-flash-next.md#where-each-stage-rounds)) at this model's widths; the method is the
[quality suite](quality-suite.md).

- **Drafting:** greedy output with either drafter on is bitwise identical to plain decoding. The DFlash 2 drafter with
  the pack's draft vocabulary proposes only the listed and context-row tokens: their scores are the whole head's, so only
  the drafts change, never what verify keeps; the same holds for the MTP drafter and for a list `--draft-vocab` gives
  (under exact verification: greedy text is identical, sampled text keeps its distribution but a seeded reply can
  differ; `--relaxed-drafting` gives no such guarantee). When a request starts from another slot's checkpoint, DFlash 2 leaves out the draft history that was not copied; a
  prompt chunk that commits only its tail moves that floor past the gap. One-slot serving keeps the usual draft window
  for checkpoint resumes and conversation restores.
  On one GPU with DFlash 2 and GPU KV, `--spec 32` lets a lone request verify repeating sequences in windows of
  up to 32 rows, even with several slots configured. Batched windows allow up to 16 rows per request. DFlash 2 keeps
  its eight-row block. The verifier checks each proposed token and commits only the accepted prefix.
- **MTP prompt K/V:** a prompt chunk that needs at least 64 of the drafter's cells computes their K/V in batched
  passes sized to the prompt workspace; a smaller chunk takes the drafter's own decode pass. Where MMQ is built and fits,
  the batched pass's input branches and K/V projections use the drafter's Q8_0 matrices through MMQ, where the drafter's
  own decode uses mmvq, so the cells are close to the decode's, not bitwise equal. The attention hyper-connection read uses the
  pack's E4M3 `hc_fp8` rows through the drafter's own FP8 read, which gives each token the same bits at any window
  width; a pack with BF16 hc matrices takes its BF16 read. Only the drafts depend on these cells: the target verifies
  every draft, so the output is unchanged.
- **Idle slot reuse:** with single-card INT8 KV and MTP batch drafting, a matching checkpoint can also supply the
  committed text that follows it from its idle slot. This requires the same next pick and a valid draft window. When
  the original suffix exceeds `--short-read`, the restore still starts at the checkpoint: replaying those rows in a
  batched prompt can round differently from the decode windows that produced the reply.
- **Prompt attention:** eight adjacent queries walk the union of their selected blocks once (FP16 MMAs, FP32
  accumulation) when that union holds at most 2,048 blocks; any other tile takes split-D per query, which sums in
  another order. On sm_89 the walk over an int8 KV pool sums the query-key products as integers over the pool's codes,
  the queries as 15-bit integers under one scale a row, and the values in FP16 for 64 keys at a time, over a power of
  two from their largest scale; among 64 keys with a value past about 1,000 the smallest probabilities round more
  coarsely than elsewhere. A query's bits depend on its tile alone; `qsa_prompt_union_parity` bounds the kernels against
  FP64.
- **Batching:** every slot's tokens are bitwise its tokens alone (`tools/batch_identity.py` at 2, 8, 16 and 64 slots).

## Where each stage rounds

| Stage | Format |
| --- | --- |
| Routed experts | NVFP4 (E2M1 codes, UE4M3 scales per 16 values, an FP32 scale per matrix): from BF16, rounded against statistics of each expert's inputs (`--expert-stats`: weighted scales and GPTQ error feedback, the published pack), else per 16 values the scale of least squared error; or the checkpoint's own codes and scales for an NVFP4 checkpoint. Below `sm_100` (`src/prefill/moe_fp4_ada.cuh`), grouped prompt batches dequantize each expert and activation row to symmetric per-row int8 (`m16n8k32`, chunked within a 256 MiB scratch cap), while long flat prompt batches on `sm_89` round weights and activations to E4M3 ([activations](#activations)) |
| Routed experts, MXFP8 pack (`--experts-mxfp8`) | MXFP8 (E4M3 codes, a UE8M0 scale per 32 values), rounded once from BF16, the scale bringing each block's largest magnitude within 448: 2.66% relative RMS against BF16 per matrix (Q8_0 0.56%, the published NVFP4 9.2%); a least-squared-error scale search gives the same codes. Decode reads them with bf16 activations, the prompt path with MXFP8 activations |
| Routed experts (STQ PAIR1, layout v8) | 16x16 Hadamard-128 rotated PAIR1 trellis tiles (types 192..212, 1.50 to 4.00 bpw): fp32 activations with fp16x2 codebook decode and fp32 accumulation on GPU (`exl3_expert_grouped_v8_dev`), Hadamard-128 rotated integer activations on CPU, fp16 dequant and fp16 GEMM on prompt |
| Routed experts (GGUF packs) | The GPU grouped and device-planned decode kernels use `q8_1` activations and keep GGUF blocks as stored. At `2048 x 512`, the device-planned tail supports `IQ4_NL`, `IQ3_S`, `IQ2_S` or `IQ4_XS` gate/up with either `Q4_K` or `Q5_K` down. It also supports the per-layer mixes of ISTA's GSQ-RCO `Q4_K_S` file: `Q2_K`, `Q3_K`, `Q4_K` or `IQ4_XS` gate/up with `IQ4_XS` down, and `Q3_K` gate/up with `Q4_K` down. The prompt path uses fused int8 v2 kernels (`IQ2`..`IQ4_XS`, `Q4_K`, `Q8_0` gate/up and `Q2_0`, `IQ4_NL`, `Q4_K`, `Q8_0` down) or MMQ. The CPU tier uses `ggml` dot products. |
| Dense projections (attention, GDN, QSA, shared expert), indexer q and k | int8 rows, one FP32 scale per row (amax / 127), the only copy of the layers' attention, GDN and shared-expert projections (`--dense-i8 only`); a pack built without it holds Q6_K or Q8_0. The prompt path runs Q8_0 on the int8 tensor cores, its 16-bit activations rounded per 32 values (amax / 127), and Q6_K as FP16 products. A pack that keeps the QSA K and V at BF16 (ISTA's GSQ-RCO builds) reads them through the BF16 GEMV in decode and the BF16 product in the prompt path, unchanged |
| Router, GDN alpha/beta, indexer, PLE key/value | BF16 as stored |
| Hyper-connection down and up matrices | E4M3 rows with one BF16 scale each (`hc_fp8`), rounded once from BF16, their only copy; the prompt path rounds its activations to E4M3 per token (amax / 448) |
| n-gram table (PLE) | IQ4_NL (`--ple-q iq4_nl`): one signed fp16 scale per 32 values, the best of 16 candidates by least squares weighted by x², so a positive peak can take the codebook's -127 end; else Q8_0 |
| Output head | int8 rows, one FP32 scale per row (amax / 127), rounded once from BF16 (`head_i8`), its only copy |
| Token embedding | Q8_0 |
| MTP drafter | Q8_0 and BF16 dense; Q2_0 experts |
| DFlash 2 drafter | fc, q, k, v, o, gate, up, down Q8_0; the convolutions' kernel projections and the selector BF16 (drafts only: the target verifies every draft) |
| KV cache | fp16 (default), int8, or nvfp4 (rotated by a FWHT-256, then E2M1 codes with an E4M3 scale per 16 values; [KV cache](#kv-cache)); `k8v4` and `k8v5` are accepted and not measured on this model |

## Tensor mode

`--gpu-mode tensor` ([GPUs](../configuration/gpus.md#tensor-mode)) splits each product between two cards and sums the halves:

- **Where the sums round:** each card's half of a product stays FP32; the two are added card 0's first and rounded to BF16
  once, where one card rounds the whole product once. A prompt half layer's sum is split by columns: each card sums its
  half of every row and sends the other the BF16 result, so both cards hold the same bits.
- **Activation scales:** a product whose input rows are split between the cards (GDN's output norm, the QSA o-projection,
  the shared expert's down product, the routed experts' down input) takes each row's int8 or FP4 scale from the whole
  row's amax, exchanged between the cards, so its codes are one card's codes.
- **What differs:** the halves split each product's dot products in another order than one card's kernels, so a few
  elements of the first sum land one BF16 ulp apart, and later layers carry that difference as any reordering would.
  Every replicated step is bitwise the same on both cards.

Forced KL over the decode fixtures and the 3,800-token prompt fixture `k38`, against an RTX 5090 alone (every expert in
VRAM), `--kv int8`, RTX 5090 + RTX 5060 Ti over host memory, each card listed first in turn:

| Fixture | Tensor, 5090 first | Tensor, 5060 Ti first | 5060 Ti alone | 5090, one BF16 ulp nudged in layer 0 |
| --- | ---: | ---: | ---: | ---: |
| `k38` (prompt path) | 0.026 | 0.023 | 0.041 | 0.233 |
| `conv` (decode) | 0.030 | 0.024 | 0.044 | |
| `prose` (decode) | 0.017 | 0.018 | 0.026 | |
| `struct` (decode) | 0.031 | 0.028 | 0.027 | |

The 5060 Ti alone holds about two thirds of the experts; its decode computes the rest on the CPU with 8-bit activations,
so a 16 GB card alone is a reference on another path than tensor mode's, which holds every expert on the GPUs.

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

### Checkpoints inside a message (`--prompt-cache-every`)

The suite's scored request takes no checkpoints, so each conversation is first sent as a plain greedy request of its scored prompt
(one new token): that read takes the stops a served request takes and leaves its checkpoints, and the scored request resumes from
them. In the "edited" run the primed prompt has its token 300 before the end replaced, so the scored request resumes from the stop
before the edit (6,144 to 28,672 tokens in) and reads the rest. All 417 conversations, 205,459 assistant rows, a self-converted
NVFP4 pack (SHA-256 `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0`), `--max-context 32768`, RTX 5090 at 600 W:

| Run | KLD mean | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: |
| the suite's request, main | 0.0711 ± 0.0038 | 93.66 ± 0.25% | 1.0467 |
| primed, `--prompt-cache-every 0` | 0.0712 ± 0.0038 | 93.69 ± 0.25% | 1.0467 |
| primed, `--prompt-cache-every 2048` | 0.0711 ± 0.0038 | 93.69 ± 0.25% | 1.0469 |
| primed and edited, `--prompt-cache-every 2048` | 0.0711 ± 0.0038 | 93.69 ± 0.25% | 1.0469 |
| primed, `--prompt-cache-every 512` | 0.0711 ± 0.0038 | 93.69 ± 0.25% | 1.0468 |

Paired against the primed run at 0, KLD moves by -0.00001 ± 0.00005 at 2048 and -0.00002 ± 0.00003 at 512. The edited run's rows
are bit-identical to the unedited run's: a read resumed at a stop gives what a fresh read with the same stops gives. Only the long
kind's seven conversations take a stop at either spacing (none lies within half a spacing of the root or of the read's end). On
their 4,011 rows the KLD is 0.0609 ± 0.0025 for the suite's request, 0.0587 ± 0.0027 primed at 0, 0.0581 ± 0.0029 at 2048 and
0.0574 ± 0.0026 at 512; row by row, 2048 keeps the primed-at-0 run's top-1 id on 96.96% of them and 512 on 97.43%. Reading the
prompt as a served request instead of a scored one moves rows too (97.60% same top-1 over all rows), also at no measurable cost.

### 8-bit packs on one ruler

Unsloth quotes KLD 0.0171 for its UD-Q8_K_XL GGUF of this model, as the mean over its own evaluation sets against a reference
of its own. The same file scored by llama.cpp over the quality suite (each conversation's prompt and assistant turns read in
ubatches of 2,048, `--kv f16`, experts and n-gram table in host memory, RTX 5060 Ti) lands where the 8-bit Basalt packs do, so
the difference to the quoted figure is the method, not the weights. Basalt packs as in the table above (`--kv int8`,
`--ple-io ram`, RTX 5090):

| Pack | Routed experts | Dense projections | Hyper-connections | Output head | KLD mean | Top-1 |
| --- | --- | --- | --- | --- | ---: | ---: |
| Unsloth UD-Q8_K_XL (llama.cpp) | Q8_0 | BF16 | BF16 up, Q8_0 down | Q8_0 | 0.0330 ± 0.0019 | 95.78 ± 0.17% |
| Basalt Q8_0 dense | Q8_0 | Q8_0 | int8, an fp16 scale per 32 values | int8 rows | 0.0345 ± 0.0018 | 95.69 ± 0.17% |
| Basalt int8-row dense | Q8_0 | int8 rows | E4M3 rows | int8 rows | 0.0401 ± 0.0021 | 95.27% |
| Basalt MXFP8 experts, Q8_0 dense | MXFP8 | Q8_0 | int8, an fp16 scale per 32 values | int8 rows | 0.0390 ± 0.0020 | 95.37 ± 0.19% |

The last row is the 8-bit pack `convert.py --experts-mxfp8 0-39 --dense-q8-0 --ple-q q8_0 --head-i8` builds (docs/model-file/qwen4-35b-a3b.md);
paired on the same rows against the Q8_0-expert pack above it, the MXFP8 experts cost KLD +0.0046 ± 0.0004 (chat +0.0065,
multilingual +0.0069, tools +0.0087 ± 0.0036, code +0.0009), in exchange for a prompt read about 16% faster than the Q8_0-expert pack's (21.3K against 18.4K tokens/s at 32,768 tokens, RTX 5090).

Paired on the same rows, int8 rows against Q8_0 blocks for the dense projections alone cost KLD +0.0035 ± 0.0004; the output head
as int8 rows against Q8_0 +0.0001 ± 0.0002; E4M3 hyper-connections against int8 blocks about +0.002. The suite weighs chat and
multilingual turns heavily (their KLD runs four to eight times that of code), which is most of the distance to a figure taken
over another mix of text.

### Activations

Decode windows feed the experts on a card 16-bit activations (the tensor-core tiles, the main card's and a peer's), and the
experts the CPU computes 8-bit activations (q8_1, one scale per 32 values), as does the main card's share beside a peer or a
layer split while experts spill: the two measure the same over the whole suite (KLD 0.0713 with 8-bit, 0.0708 with 16-bit,
top-1 about 93.65% for both). Quantizing them to FP4 as well (W4A4, calibrated per-layer scales)
raised KLD over the whole suite from 0.0718 to 0.1074 and lowered top-1 from 93.62% to 92.08%, most of it on chat and
multilingual, so decode keeps A16. Prompt reads of 1,024 tokens or more run the experts as FP4 products, which costs nothing
measurable on the short kinds; on the long conversations' prompt reads it is KLD 0.0611 against 0.0537 with 16-bit
activations, at about twice the prompt-read speed.

On sm_89 the experts of a prompt chunk of 1,024 tokens or more are FP16 products, and from the streaming threshold on they run
on the FP8 tensor cores: weights and activations as E4M3, sums in FP16. A shorter chunk keeps the int8 products with q8_1
activations. The threshold is 2,048 tokens on one card, up to 16,384 on a slow link, and 6,144 with a peer card or a layer
split. The FP8 products take experts 512, 1,024 or 2,048 values wide on each side, so the halved experts of tensor mode stay
FP16 products at every size. With every prompt read of the suite on those kernels (threshold
at 64 tokens in both builds, 417 conversations, 205,459 rows) the KLD is 0.0715 against 0.0714 with FP16 products (paired
+0.0001 ± 0.0002) and top-1 93.65% against 93.68% (paired -0.02 ± 0.03).

### KV cache

`--kv int8` against `--kv fp16` on the same pack, paired over the chat (every third conversation) and multilingual sets: KLD
+0.0016 ± 0.0012 on chat and +0.0006 ± 0.0015 on multilingual, top-1 +0.05 ± 0.11 and +0.08 ± 0.11 points. The multilingual gap to
BF16 comes from the NVFP4 weights, not the cache.

`--kv nvfp4` against `--kv int8` on one pack converted from RadixArk's NVFP4 checkpoint before the published pack's format
(Q6_K and Q8_0 dense projections), over the quality suite's `qwen4-35b-a3b/` reference in
[jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) (410 conversations of up to 5,120 tokens,
201,448 assistant rows), through the decode path with each conversation's prompt read by the prompt path, RTX PRO 4500 Blackwell
at 200 W, all experts in VRAM:

| `--kv` | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| int8 | 0.0773 ± 0.0039 | 0.00045 | 1.265 | 93.24 ± 0.26% | 1.0531 ± 0.0029 |
| nvfp4 | 0.0836 ± 0.0043 | 0.00051 | 1.354 | 93.02 ± 0.27% | 1.0593 ± 0.0032 |

Paired on the same rows, nvfp4 costs KLD +0.0063 ± 0.0005 and top-1 -0.23 ± 0.04 points against int8: the price of its
half-size cache. nvfp4 is opt-in for that reason. On quality suite v2 with the published pack the price against int8 is about +0.004 to +0.008 KLD (int8 is nearly free there); its speed is in the [guide](../models/qwen4-35b-a3b.md#kv-cache-formats).

### Published pack: INT8, NVFP4 and K8V5

The published `Qwen4-35B-A3B-NVFP4.basalt` pack, scored against the `Qwen/Qwen4-35B-A3B` BF16 assistant reference
`ref_qwen4_35b_assistant.safetensors` (SHA-256 `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`):
410 conversations, 201,448 assistant rows, and a 5,120-token context on an RTX 5090 at 475 W. Seven conversations longer
than the context limit were skipped. All experts fit in VRAM. This is the release build at `403d679576`; scoring used the
decode path with prompt-path reads, assistant rows only, 2,000 conversation-bootstrap resamples, and `--spec 0`.

| `--kv` | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| int8 | 0.07141 ± 0.00381 | 0.000409 | 1.188 | 93.66 ± 0.26% | 1.0468 ± 0.0027 |
| nvfp4 | 0.07862 ± 0.00408 | 0.000466 | 1.286 | 93.38 ± 0.26% | 1.0544 ± 0.0030 |
| k8v5 | 0.07165 ± 0.00378 | 0.000416 | 1.194 | 93.62 ± 0.25% | 1.0475 ± 0.0028 |

INT8 and K8V5 have nearly identical point scores here; NVFP4's mean is 0.00720 higher than INT8's. The per-mode error bars
are marginal conversation-bootstrap errors, not a paired interval for the difference. The engine scores the
reference's top 256 ids plus a leftover bucket; ids missing from a test row's top 256 use that row's lowest listed log-probability
as a bound (3,673,475 missing ids for INT8, 3,834,857 for NVFP4, and 3,682,961 for K8V5).

The three exact commands were:

```sh
bin/basalt-bench --model models/Qwen4-35B-A3B-NVFP4.basalt --quality /mnt/storage/kld/qwen4-35b/qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors --quality-role assistant --quality-max-context 5120 --quality-boot 2000 --logs /mnt/storage/kld/qwen4-kv-20261209/int8-rerun -o json -- --kv int8 --spec 0 --max-context 5120
bin/basalt-bench --model models/Qwen4-35B-A3B-NVFP4.basalt --quality /mnt/storage/kld/qwen4-35b/qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors --quality-role assistant --quality-max-context 5120 --quality-boot 2000 --logs /mnt/storage/kld/qwen4-kv-20261209/nvfp4 -o json -- --kv nvfp4 --spec 0 --max-context 5120
bin/basalt-bench --model models/Qwen4-35B-A3B-NVFP4.basalt --quality /mnt/storage/kld/qwen4-35b/qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors --quality-role assistant --quality-max-context 5120 --quality-boot 2000 --logs /mnt/storage/kld/qwen4-kv-20261209/k8v5 -o json -- --kv k8v5 --spec 0 --max-context 5120
```

The pack SHA-256 is `82d6bdee6ec49ecf56ba38c55265d698d0954070ca8089c368820c14bfdd9371`; the raw logs and per-row output remain under `/mnt/storage/kld/qwen4-kv-20261209/` on the measurement machine.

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

### STQ packs

Community [STQ-Trellis `v8` packs](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt) (`v3` lineup) keep the published pack's non-expert weights (`dense_i8`, `head_i8`, `hc_fp8`, `IQ4_NL` PLE, DFlash 2, MTP) and quantize routed experts per expert directly from BF16 in the PAIR1 format (2.00 to 4.00 bpw) on a single GPU. At `4.000 bpw`, STQ improves on the published NVFP4 pack in both KLD (`0.0628` vs. `0.0721`) and routed-expert VRAM footprint (`15.15` vs. `16.88 GiB`), while the `2.000–3.000 bpw` tiers trade KLD for `6–16 GB` single-GPU footprints. Scored with `--kv fp16` to isolate weight quantization error from KV cache rounding (`--kv int8` is recommended for serving in [the model guide](../models/qwen4-35b-a3b.md#community-stq-packs)) over the whole [quality suite](quality-suite.md) (`417` conversations, `205,459` assistant rows, same BF16 reference in [jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2)):

| Pack | Avg bpw | Experts | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Published `NVFP4` pack (above) | ~4.5 | 16.88 GiB | 0.0721 ± 0.0037 | — | — | 93.71 ± 0.25% | 1.0473 |
| `Qwen4-35B-A3B-STQ-4.000bpw-24GB.basalt` | 4.000 | 15.15 GiB | 0.0628 ± 0.0031 | 0.0004 | — | 94.03% | 1.0384 |
| `Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt` | 3.000 | 11.40 GiB | 0.1117 ± 0.0055 | 0.0007 | — | 91.95% | 1.0928 |
| `Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt` | 2.750 | 10.46 GiB | 0.1334 ± 0.0064 | 0.0009 | — | 91.14% | 1.1199 |
| `Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt` | 2.500 | 9.52 GiB | 0.1656 ± 0.0080 | 0.0012 | — | 90.15% | 1.1584 |
| `Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt` | 2.000 | 7.65 GiB | 0.2624 ± 0.0120 | 0.0027 | — | 87.32% | 1.2834 |

Reproduce any row against `ref_qwen4_35b_assistant.safetensors` with:

```sh
basalt-bench --model Qwen4-35B-A3B-STQ-4.000bpw-24GB.basalt --kv fp16 --ple-io ram --quality --quality-ref ref_qwen4_35b_assistant.safetensors --quality-max-context 36864 --quality-role assistant --quality-boot 2000
```

### Native GGUF `UD-IQ4_XS` (fused int8 v2 prefill and `Q4_K` decode tail)

Scored over the full [quality suite](quality-suite.md) (`417` conversations, `205,459` assistant rows, `--max-context 36864`, all experts resident, `2,000` conversation-bootstrap resamples) against `ref_qwen4_35b_assistant.safetensors` (SHA-256 `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`), comparing the fused int8 v2 prompt path and `Q4_K` device-planned decode tail against the MMQ prompt path and host-planned tail on the same `UD-IQ4_XS` pack (`IQ4_XS` gate/up, `Q4_K` down across all 40 layers):

| Path | Scope | KLD mean | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: |
| MMQ prefill + grouped decode | all 417 convs (205,459 rows) | 0.06702 ± 0.00357 | 93.85 ± 0.25% | 1.04326 ± 0.00253 |
| Fused int8 v2 prefill + `Q4_K` tail | all 417 convs (205,459 rows) | 0.06706 ± 0.00357 | 93.85 ± 0.25% | 1.04337 ± 0.00253 |
| MMQ prefill (prompts >= 2,048) | 7 long convs (4,011 rows) | 0.05056 ± 0.00426 | 94.71 ± 0.28% | 1.02763 ± 0.00416 |
| Fused int8 v2 prefill (prompts >= 2,048) | 7 long convs (4,011 rows) | 0.05258 ± 0.00403 | 94.47 ± 0.24% | — |

Paired on the same rows, fused int8 v2 against MMQ is `dKLD +0.000039 ± 0.000032` and `dtop-1 -0.005 ± 0.004` points over all 417 conversations (`+0.0020 ± 0.0013` KLD and `-0.25 ± 0.18` points on the 7 long-prompt conversations, 3 lower and 4 higher, within 95% CI); the 410 shorter conversations match identically.

### Native GGUF `UD-IQ3_XXS` (AVX-512 IQ gate/up rows without VBMI)

Scored over the [quality suite](quality-suite.md) (`410` of `417` conversations, the ones that fit `--max-context 5120`, `201,448` assistant rows, `2,000` conversation-bootstrap resamples) against `ref_qwen4_35b_assistant.safetensors` (SHA-256 `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`), comparing `main` (`d45ef318c`) against this change (`3e3c3912e`) on the same `UD-IQ3_XXS` pack, on a CPU with AVX-512 F/BW/VL/DQ/VNNI and no VBMI. Gate/up rows are `IQ3_XXS` in layers 0-23 and `IQ3_S` in layers 32-39 (`IQ4_XS` in layers 24-31, unchanged). The expert cache is capped at `3,000` MiB, so non-resident experts run on the CPU tier: on `main` through the AVX2 rows, with this change through the AVX-512 rows.

| Path | Scope | KLD mean | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: |
| `main`, AVX2 IQ rows | 410 convs (201,448 rows) | 0.09897 ± 0.00500 | 91.96 ± 0.31% | 1.09643 ± 0.00488 |
| AVX-512 IQ rows without VBMI | 410 convs (201,448 rows) | 0.09923 ± 0.00501 | 91.93 ± 0.31% | 1.09727 ± 0.00508 |

Paired on the same rows, the AVX-512 rows against `main` are `dKLD +0.00026 ± 0.00024` and `dtop-1 -0.036 ± 0.035` points, both within the 95% CI of zero. `IQ2_XXS` and `IQ2_S` are covered by the row-parity tests only.

```sh
basalt-bench --model Qwen4-35B-A3B-UD-IQ3_XXS.basalt --quality ref_qwen4_35b_assistant.safetensors \
  --quality-role assistant --quality-max-context 5120 --quality-boot 2000 -o json -- \
  --kv int8 --spec 0 --max-context 5120 --expert-cache 3000 --adapt-swaps 0
python tools/quality_suite/score.py ref_qwen4_35b_assistant.safetensors \
  --basalt main/conv_*.txt --basalt2 head/conv_*.txt --role assistant --boot 2000
```

### NVFP4 MoE prefill below `sm_100` (per-row int8 `m16n8k32`)

Below `sm_100` (`src/prefill/moe_fp4_ada.cuh`), NVFP4 MoE prompt chunks dequantize each expert's weights and each activation row to symmetric per-row int8 with one FP32 scale per row (`amax / 127`) and accumulate int32 on `m16n8k32` tensor cores, chunking experts within a 256 MiB weight scratch cap. Rows with tiny finite `amax < 1e-36` pre-scale by `2^64` before dividing so the reciprocal cannot overflow FP32; non-finite rows or underflowed scales flush to zero.

Paired check over the 7 long conversations (`410..416`, `8,095–31,527` prompt tokens, `4,011` assistant rows — the only suite conversations reaching `FP4_MIN_TOKENS = 1024`) from [jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) (`ref_qwen4_35b_assistant.safetensors`, `--kv int8`, `--expert-cache 3200`, `--max-context 32768`, comparing `7b1d1064f7` FP16 fallback against `moe-fp4-ada-int8-k32`):

| Path | Scope | KLD mean | Top-1 | PPL |
| --- | --- | ---: | ---: | ---: |
| FP16 `m16n8k16` fallback (`7b1d1064f7`) | 7 long convs (4,011 rows) | 0.049419 | 94.59% | 1.1880 (ref 1.1515) |
| Per-row int8 `m16n8k32` | 7 long convs (4,011 rows) | 0.048171 | 94.39% | 1.1855 (ref 1.1515) |

Paired on the same rows: `dKLD = -0.001248` (naive SE `0.001571`), `dtop-1 = -0.199` percentage points. Conversation-bootstrap error bars from `tools/quality_suite/score.py` are not yet recorded for this slice. The 21-conversation `--smoke` slice (all prompts below `1,024` tokens) does not exercise `moe_fp4_ada.cuh` and stayed flat (`0.056410 ± 0.012559` vs `0.056998 ± 0.013139`).
