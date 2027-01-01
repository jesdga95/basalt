# Qwen4-35B-A3B precision

What the `qwen4exp` pack of Qwen4-35B-A3B costs against the BF16 model. Where each stage rounds is Flash-Next's
([compute detail](qwen38-flash-next.md#where-each-stage-rounds)) at this model's widths; the method is the
[quality suite](quality-suite.md).

- **Drafting:** greedy output with either drafter on is bitwise identical to plain decoding. The DFlash 2 drafter with
  the pack's draft vocabulary proposes only the listed and context-row tokens: on an int8 head, a 2-bit copy screens
  those rows and the rows near each position's best approximate score are scored exactly against the int8 head (falling
  back to the exact pass when the copy does not fit); only the drafts change, never what verify keeps. The same holds
  for the MTP drafter and for a list `--draft-vocab` gives (under exact verification: greedy text is identical, sampled
  text keeps its distribution but a seeded reply can differ; `--relaxed-drafting` gives no such guarantee). When a request starts from another slot's checkpoint, DFlash 2 leaves out the draft history that was not copied; a
  prompt chunk that commits only its tail moves that floor past the gap. One-slot serving keeps the usual draft window
  for checkpoint resumes and conversation restores.
  On one GPU with DFlash 2, prompt lookup (`--suffix-draft`, on by default) and GPU KV, `--spec 32` lets a lone request verify repeating sequences in windows of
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
- **Prompt GDN:** chunked 16-token delta-rule recurrence packs the intra-chunk triangular solve and masked QK
  control matrices as BF16 MMA fragments with FP32 accumulation (`gdn_prompt.cu`), keeping state and gate
  prefixes in FP32. With the published NVFP4 pack, FP16 KV and drafting off, the full paired suite (417
  conversations, 205,459 assistant positions) measured a mean KLD change of +0.000050 ± 0.000282 and a top-1
  agreement change of −0.0535 ± 0.0351 percentage points against the previous TF32 control path (and
  +0.000031 ± 0.000729 KLD, +0.0751 ± 0.1649 pp top-1 on the 28-conversation smoke + long slice with NVFP4 KV).
- **Prompt attention:** eight adjacent queries walk the union of their selected blocks once (FP16 MMAs, FP32
  accumulation) when that union holds at most 2,048 blocks; any other tile takes split-D per query, which sums in
  another order. A query's bits depend on its tile alone; `qsa_prompt_union_parity` bounds both kernels against FP64.
- **Verify attention:** for INT8 and NVFP4 KV, both the fused kernel and the separate merge combine spans in
  order. Each step rescales the running FP32 sum and the next span to their common maximum. With three or more
  spans this can round differently from scaling every span to one global maximum. The parity test compares
  batched rows with individual rows bit for bit, including sparse windows of 256 rows.
  With the Unbound NVFP4 pack, NVFP4 KV and drafting off, the full paired suite (417 conversations, 205,459
  assistant positions) measured a mean KLD change of −0.000344 ± 0.000342 and a top-1 agreement change of
  +0.0248 ± 0.0289 percentage points against the previous merge order.
- **Batching:** every slot's tokens are bitwise its tokens alone (`tools/batch_identity.py` at 2, 8, 16 and 64 slots).

## Where each stage rounds

| Stage | Format |
| --- | --- |
| Routed experts | NVFP4 (E2M1 codes, UE4M3 scales per 16 values, an FP32 scale per matrix): from BF16, rounded against statistics of each expert's inputs (`--expert-stats`: weighted scales and GPTQ error feedback, the published pack), else per 16 values the scale of least squared error; or the checkpoint's own codes and scales for an NVFP4 checkpoint |
| Routed experts, MXFP8 pack (`--experts-mxfp8`) | MXFP8 (E4M3 codes, a UE8M0 scale per 32 values), rounded once from BF16, the scale bringing each block's largest magnitude within 448: 2.66% relative RMS against BF16 per matrix (Q8_0 0.56%, the published NVFP4 9.2%); a least-squared-error scale search gives the same codes. Decode reads them with bf16 activations, the prompt path with MXFP8 activations |
| Routed experts (STQ PAIR1, layout v8) | 16x16 Hadamard-128 rotated PAIR1 trellis tiles (types 192..212 and 213..216, 1.00 to 4.00 bpw): fp32 activations with fp16x2 codebook decode and fp32 accumulation on GPU (`exl3_expert_grouped_v8_dev`), Hadamard-128 rotated integer activations on CPU, fused on-the-fly inner-basis FP16 block-MMA (`kExpShift = 6`, FP32 outer block folding and FP32 SwiGLU) on prompt ([prefill detail](qwen4-35b-a3b-prefill.md#stq-pair1-fused-prompt-path)) |
| Routed experts (GGUF packs) | GGUF blocks kept as stored (e.g. `IQ4_XS` / `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0`): `q8_1` activations on the GPU grouped and device-planned decode tail kernels (`Q4_K` down covered on the tail at `2048 x 512`), fused int8 v2 prompt kernels (`IQ2`..`IQ4_XS`, `Q4_K`, `Q8_0` gate/up and `Q2_0`, `IQ4_NL`, `Q4_K`, `Q8_0` down) or MMQ, and `ggml` dot products on the CPU tier |
| Dense projections (attention, GDN, QSA, shared expert), indexer q and k | int8 rows, one FP32 scale per row (amax / 127), the only copy of the layers' attention, GDN and shared-expert projections (`--dense-i8 only`); a pack built without it holds Q6_K or Q8_0. The prompt path runs Q8_0 on the int8 tensor cores, its 16-bit activations rounded per 32 values (amax / 127), and Q6_K as FP16 products |
| Dense projections (STQ PAIR1, optional `meta.dense_stq`) | Optional pack-gated STQ-PAIR1 dense trunk (`attn_qkv`, `attn_gate`, `ssm_out`, `attn_q`, `attn_output`, `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`, W16/W18) sharing `libstq_dense_kernels`: FP32/BF16 decode & verify, FP16 dequant + FP16 GEMM on prompt; reduces dense trunk weights by `658.0 MiB` (`2,606.0 -> 1,948.0 MiB`) at a measured paired cost of `+0.00565 ± 0.00059` KLD and `-0.263 ± 0.048` pp top-1 against `dense_i8` on the 417-conversation suite (`--kv fp16`, same `3.000 bpw` STQ experts). Refused in `--gpu-mode tensor`; single-GPU and `--gpu-mode peer` supported |
| Router, GDN alpha/beta, indexer, PLE key/value | BF16 as stored |
| Hyper-connection down and up matrices | E4M3 rows with one BF16 scale each (`hc_fp8`), rounded once from BF16, their only copy; the prompt path rounds its activations to E4M3 per token (amax / 448) |
| n-gram table (PLE) | IQ4_NL (`--ple-q iq4_nl`): one signed fp16 scale per 32 values, the best of 16 candidates by least squares weighted by x², so a positive peak can take the codebook's -127 end; else Q8_0 |
| Output head | int8 rows, one FP32 scale per row (amax / 127), rounded once from BF16 (`head_i8`), its only copy |
| Token embedding | Q8_0 |
| MTP drafter | Q8_0 and BF16 dense; Q2_0 experts |
| DFlash 2 drafter | fc, q, k, v, o, gate, up, down Q8_0; the convolutions' kernel projections and the selector BF16; on an int8 head, the draft vocabulary is screened through a 2-bit copy with the rows near each position's best scored exactly (drafts only: the target verifies every draft) |
| KV cache | fp16 (default), int8, or nvfp4 (rotated by a FWHT-256, then E2M1 codes with an E4M3 scale per 16 values; [KV cache](#kv-cache)); `k8v4` and `k8v5` are accepted and not measured on this model |

## Tensor mode

How `--gpu-mode tensor` rounds the sums of the two cards, and what it costs: [tensor mode](qwen4-35b-a3b-tensor.md).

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

### Prompt rows on a peer

With `--gpu-mode peer`, each layer of a routed-only prompt chunk (up to 6,143 tokens) divides the peer's experts between the two
cards. With NVFP4 experts, the expert's card sets its activation precision in chunks of 1,024 tokens or more: the peer computes
with 8-bit activations (q8_1), the main card with FP4 activations (W4A4). Below 1,024 tokens both cards use 8-bit activations. An
expert that moves to the other card can then change only the rounding. Decode does not change.

The published NVFP4 pack over the whole quality suite (417 conversations, 205,459 assistant rows), `--kv fp16`, `--prefill 2048`,
RTX 5090 with an RTX 4090 peer, half of the experts on each card. The baseline (`62a3710b7`) gives the peer all of its experts in
chunks of up to 767 tokens and none in larger chunks. The balanced build uses hardware-derived analytical rates:

| Prompt rows on the peer | KLD mean | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: |
| fixed limit, 767 tokens | 0.07188 ± 0.00364 | 93.625 ± 0.243% | 1.04716 ± 0.00259 |
| balanced per layer | 0.07159 ± 0.00364 | 93.642 ± 0.249% | 1.04761 ± 0.00263 |

Paired on the same rows (2,000 conversation-bootstrap resamples, 1 SE), the balanced build changes KLD by -0.00029 ± 0.00025 and
top-1 by +0.017 ± 0.034 points: no measurable difference. Only the 7 long conversations (4,011 rows) have prompts of 1,024 tokens
or more, where the precision can change. On those, KLD changes by -0.00336 ± 0.00195 and top-1 by +0.025 ± 0.410 points (4 lower
and 3 higher, within the 95% interval), so the suite cannot show a small effect there.

Rates are derived from hardware properties and startup host-link measurements (driver-only link facts under `--reproducible`),
with no startup kernel micro-probing, so the per-layer split is deterministic across starts.

On layers where peer-side FP32 reduction (`PeerShare::Reduce`) strictly lowers modeled layer time at the fixed raw-return
expert split, the peer sums its weighted expert outputs before returning them, changing FP32 summation order without moving
experts between cards; paired 417-conversation quality-suite results are in
[peer-side prompt reduction](qwen4-35b-a3b-peer-reduce.md).

```sh
basalt-bench --model Qwen4-35B-A3B-NVFP4.basalt --quality ref_qwen4_35b_assistant.safetensors --quality-max-context 36864 -o json -- --gpu 0,1 --gpu-mode peer --expert-cache 5120 --prefill 2048 --adapt-swaps 0 --peer-adapt-swaps 0
```

### [KV cache](qwen4-35b-a3b/measurements.md#kv-cache)

### [Published pack: INT8, NVFP4 and K8V5](qwen4-35b-a3b/measurements.md#published-pack-int8-nvfp4-and-k8v5)

### [Written conversations in transformers](qwen4-35b-a3b/measurements.md#written-conversations-in-transformers)

## [EXL3 packs](qwen4-35b-a3b/measurements.md#exl3-packs)

### [STQ packs](qwen4-35b-a3b/measurements.md#stq-packs)

### [Native GGUF `UD-IQ4_XS` (fused int8 v2 prefill and `Q4_K` decode tail)](qwen4-35b-a3b/measurements.md#native-gguf-ud-iq4_xs-fused-int8-v2-prefill-and-q4_k-decode-tail)

### [Native GGUF `UD-IQ3_XXS` (AVX-512 IQ gate/up rows without VBMI)](qwen4-35b-a3b/measurements.md#native-gguf-ud-iq3_xxs-avx-512-iq-gateup-rows-without-vbmi)

### [SSD-aware `--route-tail-skip` (NVFP4, 0% to ~82% disk spill)](qwen4-35b-a3b/measurements.md#ssd-aware---route-tail-skip-nvfp4-0-to-82-disk-spill)
