# Plain-llama precision

What the plain-llama packs (the `llama` architecture: dense attention, no GDN, no q/k norms, no experts) compute in,
where they round, and what that costs against the model's own weights. The method is shared: the
[quality suite](quality-suite.md).

## Llama-3.1-8B (Lexi Uncensored V2 Heretic), Q8_0

Built from an fp16 checkpoint (community Llama-3.1 exports such as ChiKoi7's Heretic hold fp16, not bf16). Basalt's
dense stack reads the embedding as bf16 rows, so:

| Tensors | Stored as | From the checkpoint |
| --- | --- | --- |
| attention q, k, v, o; MLP gate, up, down | `Q8_0` blocks (int8 codes, an fp16 scale per 32 values) | rounded once |
| `lm_head` | `F8_E4M3` rows, an FP32 scale per row (its amax / 448) | rounded once |
| token embedding | BF16 (page-locked host RAM) | rounded once (fp16 to bf16, to nearest with ties to even) |
| norms | F32 | exact (fp16 to fp32 is lossless) |

### Against the reference

The [quality suite](quality-suite.md) against the checkpoint served by vLLM (its fp16 weights, bf16 compute) — the
full set, assistant rows only, conversation-bootstrap error bars (2000 resamples), one RTX 5090, drafting off.
Conversations longer than 5,120 tokens (the 7 `long-*` entries of 417) are skipped at the default
`--quality-max-context`, so the row set matches the other published tables. The pack reports its top 256 rows; about
3.6 of the reference's stored top-k entries per row fall below them and are bounded by the row minimum.

| Pack | Conversations, rows | KLD mean | KLD median | KLD p99 | Top-1 | PPL ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8B, Q8_0 | 410, 192,402 | 0.00443 ± 0.00019 | 0.00006 | 0.0661 | 98.35 ± 0.05% | 1.0030 ± 0.0003 |

PPL(Q) 1.170927 ± 0.004432 against the reference's 1.167429 ± 0.004313. Top-token logit shifts relative to the
reference: mean −0.088% (± 0.012), RMS 3.12% (± 0.07). Greedy generation through the `llama3` chat protocol stays
on template: a continuation of a French-capital turn answers coherently, closes with `<|eot_id|>` and opens the next
assistant header — the head's per-row scales are read correctly.

One lesson this pack taught the converter, kept as a guard: an fp16 checkpoint read as bf16 quantizes to nothing.
bf16 bits interpreted as an fp16 value underflow to about 2e-36, so Q8_0 block scales round to 0 (their codes
saturate at ±127, and 127 × 0 = 0) and the E4M3 head codes to 0 — every logit 0, the softmax uniform: measured once,
KLD 11.29, top-1 0%, perplexity exactly the vocabulary size (128,256). `tools/quality_suite/preflight.py` now samples
the pack's quantized blocks and refuses an all-zero pack before a GPU run measures nothing.

## Nanbeige4.3-33B

The [guide](../models/nanbeige43-33b.md) records what the conversion moves from
sakamakismile/Nanbeige4.3-33B-Heretic-NVFP4:

| Tensors | Stored as | From the checkpoint |
| --- | --- | --- |
| attention q, k, v, o; MLP gate, up, down | NVFP4_PLANES (E2M1, UE4M3 per 16, FP32 per matrix) | bit for bit (the FP32 scale is 1 / weight_global_scale, rounded once) |
| lm_head | F8_E4M3 rows, an FP32 scale per row (its amax / 448) | rounded once |
| token embedding | BF16 (page-locked RAM) | bit for bit |
| norms | F32, stored as the checkpoint holds them (a plain llama's RMSNorm multiplies by its weight; the qwen35 family's 1 + w fold does not apply) | exact |

The prompt's activations are W4A4: recomputed per token, amax / (6 × 448) -- the checkpoint's
`input_global_scale` is intentionally unused.

Quality against Nanbeige/Nanbeige4.3-33B (BF16) by the [quality suite](quality-suite.md): not measured yet. The
Q8_0 8B above (KLD 0.0044, top-1 98.35%) and the 27B dense precedent on the same stack (Qwen3.8-27B: KLD 0.024-0.032,
top-1 92-93%) bound where an NVFP4 33B should land.
