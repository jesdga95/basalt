# Qwen4-35B-A3B cache and pack measurements

Back to [Qwen4-35B-A3B precision](../qwen4-35b-a3b.md).

## KV cache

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
half-size cache. nvfp4 is opt-in for that reason. On quality suite v2 with the published pack the price against int8 is about +0.004 to +0.008 KLD (int8 is nearly free there); its speed is in the [guide](../../models/qwen4-35b-a3b.md#kv-cache-formats).

## Published pack: INT8, NVFP4 and K8V5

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

## Written conversations in transformers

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

The [EXL3 pack](../../model-file/qwen4-35b-a3b.md#qwen4-35b-a3b-exl3-pack) at 6.08 bpw on an RTX 5080 16 GB (power limit 396 W),
by n-gram table. KLD is the [wikitext KLD](../quality.md#wikitext-kld) gate, 100 chunks, against Unsloth's Q8_0 GGUF, whose own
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

Community [STQ-Trellis `v8` packs](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt) (`v3` lineup) keep the published pack's non-expert weights (`dense_i8`, `head_i8`, `hc_fp8`, `IQ4_NL` PLE, DFlash 2, MTP) and quantize routed experts per expert directly from BF16 in the PAIR1 format (2.00 to 4.00 bpw) on a single GPU. At `4.000 bpw`, STQ improves on the published NVFP4 pack in both KLD (`0.0628` vs. `0.0721`) and routed-expert VRAM footprint (`15.15` vs. `16.88 GiB`), while the `2.000–3.000 bpw` tiers trade KLD for `6–16 GB` single-GPU footprints. Scored with `--kv fp16` to isolate weight quantization error from KV cache rounding (`--kv int8` is recommended for serving in [the model guide](../../models/qwen4-35b-a3b.md#community-stq-packs)) over the whole [quality suite](../quality-suite.md) (`417` conversations, `205,459` assistant rows, same BF16 reference in [jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2)):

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
basalt-bench --model Qwen4-35B-A3B-STQ-4.000bpw-24GB.basalt --kv fp16 --ple-io ram --quality ref_qwen4_35b_assistant.safetensors --quality-max-context 36864 --quality-role assistant --quality-boot 2000
```

### Native GGUF `UD-IQ4_XS` (fused int8 v2 prefill and `Q4_K` decode tail)

Scored over the full [quality suite](../quality-suite.md) (`417` conversations, `205,459` assistant rows, `--max-context 36864`, all experts resident, `2,000` conversation-bootstrap resamples) against `ref_qwen4_35b_assistant.safetensors` (SHA-256 `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`), comparing the fused int8 v2 prompt path and `Q4_K` device-planned decode tail against the MMQ prompt path and host-planned tail on the same `UD-IQ4_XS` pack (`IQ4_XS` gate/up, `Q4_K` down across all 40 layers):

| Path | Scope | KLD mean | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: |
| MMQ prefill + grouped decode | all 417 convs (205,459 rows) | 0.06702 ± 0.00357 | 93.85 ± 0.25% | 1.04326 ± 0.00253 |
| Fused int8 v2 prefill + `Q4_K` tail | all 417 convs (205,459 rows) | 0.06706 ± 0.00357 | 93.85 ± 0.25% | 1.04337 ± 0.00253 |
| MMQ prefill (prompts >= 2,048) | 7 long convs (4,011 rows) | 0.05056 ± 0.00426 | 94.71 ± 0.28% | 1.02763 ± 0.00416 |
| Fused int8 v2 prefill (prompts >= 2,048) | 7 long convs (4,011 rows) | 0.05258 ± 0.00403 | 94.47 ± 0.24% | — |

Paired on the same rows, fused int8 v2 against MMQ is `dKLD +0.000039 ± 0.000032` and `dtop-1 -0.005 ± 0.004` points over all 417 conversations (`+0.0020 ± 0.0013` KLD and `-0.25 ± 0.18` points on the 7 long-prompt conversations, 3 lower and 4 higher, within 95% CI); the 410 shorter conversations match identically.

### Native GGUF `UD-IQ3_XXS` (AVX-512 IQ gate/up rows without VBMI)

Scored over the [quality suite](../quality-suite.md) (`410` of `417` conversations, the ones that fit `--max-context 5120`, `201,448` assistant rows, `2,000` conversation-bootstrap resamples) against `ref_qwen4_35b_assistant.safetensors` (SHA-256 `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`), comparing `main` (`d45ef318c`) against this change (`3e3c3912e`) on the same `UD-IQ3_XXS` pack, on a CPU with AVX-512 F/BW/VL/DQ/VNNI and no VBMI. Gate/up rows are `IQ3_XXS` in layers 0-23 and `IQ3_S` in layers 32-39 (`IQ4_XS` in layers 24-31, unchanged). The expert cache is capped at `3,000` MiB, so non-resident experts run on the CPU tier: on `main` through the AVX2 rows, with this change through the AVX-512 rows.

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

### SSD-aware `--route-tail-skip` (NVFP4, 0% to ~82% disk spill)

When all off-GPU experts fit in RAM (`--resident-budget-gib` unset, 0% disk spill), `--route-tail-skip` runs the exact `rank >= R`
rule (`GREEDY IDENTICAL` at `R=7` and `R=5`, flat 4-leg RAM ABBA within `+0.4%..+1.4%`). When off-GPU experts spill to disk
(~82% spill with `--expert-cache 100 --resident-budget-gib 3 --adapt-swaps 0`, 511 teacher-forced `--serve score_top=256` rows
against flag-off), the progressive SSD-first budget lowers mean KLD and worst-case tail error across all ranks (`skip 7`:
`0.4908 -> 0.3838`, `p99 8.22 -> 6.70`, `max 17.87 -> 9.67`, `top-1 78.9% -> 81.6%`; `skip 6`: `0.7085 -> 0.4449`,
`p99 9.62 -> 5.40`, `max 18.14 -> 13.28`, `top-1 74.8% -> 78.9%`; `skip 5`: `0.7844 -> 0.7275`, `top-1 72.2% -> 74.6%`), with
`skip 6` beating rank-only `skip 7` on mean KLD, `p99`, `max KLD`, and cold-SSD `prose` (`+24.7%` interleaved ABBA).
