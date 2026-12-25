# Hy4-flash precision

Where Hy4-flash rounds and how its output compares. Guide: [Hy4-flash](../models/hy4-flash.md).
Method: the [quality suite](quality-suite.md) (preferred). The KLD, PPL and top-1 figures on this page were measured with [wikitext KLD](quality.md#wikitext-kld).

## Hy4.1 Flash

Use the [Hy4.1 BF16 reference](https://huggingface.co/datasets/jabbatheduck/basalt-kld/tree/a9683535040db0329dc217f9b307b1bec4125136)
with the [standard Q6_K pack](../models/hy4-flash.md#hy41-flash-from-bf16). The original Hy4-flash results below use a different reference.

```sh
hf download jabbatheduck/basalt-kld hy41flash-bf16-base.kld hy41flash-bf16-base.kld.sha256 \
    --type dataset --revision a9683535040db0329dc217f9b307b1bec4125136 --local-dir .
sha256sum -c hy41flash-bf16-base.kld.sha256
bin/basalt-bench --model Hy4.1-flash-Q6_K.basalt --gpu 0,1 --gpu-mode peer \
    --kld 100 --kld-t 1 --kld-base hy41flash-bf16-base.kld --logs hy41-kld \
    -- --pool-workers 20 --peer-reserve-mib 1536
```

The RTX 5090 and RTX 5060 Ti used automatic peer placement and 20 CPU workers. The five-layer BF16
drafter was loaded. Scoring used one teacher-forced token per step across 100 chunks of 512 tokens
(25,500 predictions). These results measure the target. Expert placement varies with pack size.

| Routed experts | Engine | Loaded weights | Top-1 | Mean KLD | Median | p99 | PPL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **41 Q6_K** | `f1b3a4c4e` | 122.1 GiB | **89.39%** | **0.14432** | 0.01294 | 2.7655 | 32.4719 |
| 33 Q6_K, 8 NVFP4 | `f1b3a4c4e` | 115.1 GiB | 88.86% | 0.17103 | 0.01499 | 3.3309 | 32.4654 |
| 25 Q6_K, 16 NVFP4 | `f1b3a4c4e` | 108.2 GiB | 88.17% | 0.17364 | 0.01766 | 3.2073 | 32.4336 |
| 41 NVFP4 | `3f3ba3da0` | 86.4 GiB | 85.97% | 0.22734 | 0.02861 | 3.8803 | 32.6976 |

The standard matched 22,795 BF16 picks. Using NVFP4 on layers 9–16 saved 7 GiB but lost 136 matches.
The 25-layer experiment used Q6_K on layers 1–8 and 17–33.
The standard kept 3,608 GPU copies on the 5090 and 697 experts on the peer, compared with 5,289
and 1,107 for NVFP4. The conversion changed only routed expert precision.
The reference PPL from the saved rows is 31.7396. The original BF16 run reported 32.7118 before
the dump clipped logits more than 16 below each row maximum and encoded them as 16-bit integers.

### Hy4.1 Q6_K placement check

This is a shorter WikiText-2 check of [one card versus peer mode](../models/hy41-flash.md#port-checks)
on `86b32e230f`. Both runs scored the same 5,100 predictions in the first 20 chunks
against the Hy4.1 BF16 reference above. FP16 KV, 15 workers and 3,444 main expert copies
were fixed. Peer mode added 861 copies on the RTX 5060 Ti. Power limits were 475 W
on the RTX 5090 and 180 W on the RTX 5060 Ti. Neither run spilled experts to disk.

| Placement | Top-1 matches | Top-1 | Mean KLD | PPL / BF16 |
| --- | ---: | ---: | ---: | ---: |
| RTX 5090 | 4,535 | 88.92% | 0.16228 | 1.02466 |
| RTX 5090 + RTX 5060 Ti | 4,553 | 89.27% | 0.14744 | 1.03889 |
| Peer minus one card ± paired SE | +18 | +0.35 ± 0.42 pp | −0.01483 ± 0.01083 | +0.01424 ± 0.01685 |

Errors use 2,000 paired bootstrap draws of whole chunks. The peer run agreed more
often with the BF16 top pick and reduced mean KLD, while its PPL ratio rose.
The top-1 and PPL differences are smaller than one standard error. These numbers
do not replace the 100-chunk comparison above or the BF16 conversation suite.

```sh
for mode in solo peer; do
    if [ "$mode" = solo ]; then set -- --gpu 0; else set -- --gpu 0,1 --gpu-mode peer; fi
    bin/basalt-bench --model models/Hy4.1-flash-Q6_K.basalt "$@" --kld 20 --kld-t 1 \
        --kld-base hy41flash-bf16-base.kld --logs "wiki-$mode" -o json -- \
        --pool-workers 15 --kv fp16 --diag-tier-frozen --expert-cache 3444 || exit 1
done
```

### Hy4.1 Q6_K cache precision

FP16 remains the default. INT8 saves 448 bytes per sparse row and lost 84 top-1 matches
on the same 25,500 WikiText-2 predictions. FP8 saves 496 bytes and lost 183 matches.
The window layers keep their FP16 rings. These measurements use the same Q6_K weights throughout.

| KV | Engine | Matches | Top-1 | Mean KLD | p99 KLD | PPL / base |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | `f1b3a4c4e` | 22,795 | 89.39% | 0.14432 | 2.7655 | 1.02307 |
| INT8 | `7fe22d3af` | 22,711 | 89.06% | 0.16250 | 3.2598 | 1.02349 |
| FP8 | `6f03950e3` | 22,612 | 88.67% | 0.16968 | 3.3533 | 1.02347 |
| NVFP4 | `7fe22d3af` | 22,265 | 87.31% | 0.20445 | 3.8040 | 0.99148 |

Each difference below subtracts FP16. The uncertainty is one paired standard error from
2,000 bootstrap samples of whole chunks (seed 0).

| KV | Top-1 change (percentage points) | Mean KLD change | PPL ratio change |
| --- | ---: | ---: | ---: |
| INT8 | −0.33 ± 0.26 | +0.01818 ± 0.00809 | +0.00042 ± 0.00824 |
| FP8 | −0.72 ± 0.27 | +0.02536 ± 0.00874 | +0.00040 ± 0.00804 |
| NVFP4 | −2.08 ± 0.24 | +0.06013 ± 0.00819 | −0.03159 ± 0.00946 |

NVFP4 saved 736 bytes per sparse row but lost 530 top-1 matches. Its lower PPL reflects
the likelihood of the recorded next tokens. On the 2,835 predictions where FP16 gave the
recorded token a negative log likelihood above 10, NVFP4 reduced total negative log likelihood
by 917.32. It increased the total by 117.49 on the remaining 22,665 predictions. This split
uses the FP16 result to select the groups. It describes this sample only.

To repeat, use the Q6_K command above with separate log directories. Pass `--kv MODE`
and `--expert-cache 3608` after `--`, using the lowercase format name for MODE.
The FP16 run used auto sizing, which gave the same per-layer counts as the explicit
compressed runs. All started with 697 peer experts and
allowed promotions. Check the chunk, position, target, reference NLL and reference top pick
in both `rows.tsv` files before pairing. These checks cover short chunks. Long-context retrieval needs separate testing.

### Sparse cache timing with DFly2.1

On an RTX 5090 at 475 W, `hy4flash_kernels_parity` at `795df0e85` timed 200 calls
with 32 heads and 2,048 selected cells. Each entry gives microseconds per attention call
and effective GB/s counting each unique cache row once across the heads and queries.
Compressed rows saved capacity but took longer to read and decode in this test.

| KV | One query (µs, GB/s) | Two queries (µs, GB/s) | Six queries (µs, GB/s) |
| --- | ---: | ---: | ---: |
| FP16 | 15.97, 148 | 27.56, 86 | 46.84, 50 |
| INT8 | 16.79, 86 | 28.38, 51 | 49.44, 29 |
| FP8 | 17.15, 78 | 27.62, 49 | 48.60, 28 |
| NVFP4 | 17.46, 49 | 28.55, 30 | 51.34, 17 |

The end-to-end runs at `7fe22d3af` added an RTX 5060 Ti at 180 W with 861 peer
experts. Each process used 3,731 primary copies and live promotions. Use a fresh
log directory per run. The FP16 rows bracketed a separate scheduling experiment.
Generated lengths and accepted drafts varied, so the single compressed runs do
not establish a throughput gain.

```sh
bin/basalt-bench --model Hy4.1-flash-Q6_K.basalt --gpu 0,1 --gpu-mode peer \
    -t conv,prose --spec 8 --seed 1 --logs run-int8 -o json -- --suffix-draft 0 \
    --pool-workers 15 --peer-reserve-mib 768 --vram-reserve-mib 768 --kv int8 --expert-cache 3731
```

| KV | Conversation tok/s | ms/window | passes/s | Prose tok/s | ms/window | passes/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 run 1 | 51.01 | 35.65 | 28.05 | 56.68 | 26.80 | 37.31 |
| FP16 run 2 | 49.18 | 36.08 | 27.71 | 53.87 | 26.68 | 37.49 |
| INT8 | 49.07 | 35.70 | 28.01 | 54.29 | 27.23 | 36.72 |
| FP8 | 48.82 | 37.41 | 26.73 | 52.92 | 26.40 | 37.88 |
| NVFP4 | 50.72 | 37.55 | 26.63 | 55.25 | 26.78 | 37.34 |

### Checking DFly2.1 at long context

Compare greedy token IDs first. Use a file of space-separated token IDs for the prompt and choose a cache
count that fits **with** the drafter loaded. The Q6_K smoke test used 3,526 copies on one RTX 5090 (475 W).

```sh
for t in 0 8; do
    CUDA_VISIBLE_DEVICES=0 bin/basalt --model Hy4.1-flash-Q6_K.basalt --tokens-file "$PROMPT" \
        --max-context 16384 --max-new 256 --greedy --spec "$t" --suffix-draft 0 \
        --expert-cache 3526 --diag-tier-frozen > "tokens-$t.log" 2>&1 || exit 1
    grep '^T ' "tokens-$t.log" > "tokens-$t.ids" || exit 1
done
diff -u tokens-0.ids tokens-8.ids
```

Check the per-layer copy counts in both logs. `--diag-tier-frozen` stops promotions after placement.
The CLI's `--diag-logits` forces single-row decoding, so adding it to both commands would disable the
drafted side of the test.

With Q6_K at `f1b3a4c4eb`, the first 4,108 and 14,163 WikiText-2 tokens each gave 256 identical greedy
picks with 3,526 frozen copies. A separate diagnostic build copied logits for each accepted row with
drafting enabled. All 120,832 FP32 values matched bitwise on every emitted row at both lengths.

On the NVFP4 variant at `f1b3a4c4eb`, both the 4,108- and 14,163-token WikiText-2 prefixes gave 256 identical picks with matched
placement. With drafting disabled in both runs, raising capacity from 5,289 to 5,699 changed logits at
zero-based rows 2 and 8 respectively. Both prefixes changed their first greedy pick at row 10.

## Summary

The rest of this page covers the original Hy4-flash.

- **Against BF16:** the published pack scores mean KLD 0.209 and top-1 86.14% ([below](#against-the-bf16-reference)).
- **Placement decides rounding.** A GPU expert and a CPU expert round their activations differently, so a different tier size
  can change the text. With the tiers pinned, a fixed prompt repeats exactly.
- **Drafting does not change output.** With the tiers pinned, drafted decoding gives plain decoding's tokens.
- **The output head is Q8_0 on the card.** The pack stores it in BF16 and the engine rounds it to Q8_0 as it loads. That is
  lossy against BF16, but within placement noise ([below](#the-output-head)).

## Weights

The published pack, from Tencent's BF16 checkpoint ([model file](../model-file/hy4-flash.md#hy4-flash-nvfp4-pack)). Every rounding is
deterministic and runs once in the converter; `convert.py --verify` repeats it and compares the bytes.

| Tensors | Stored as | From the BF16 checkpoint |
| --- | --- | --- |
| Routed experts (layers 1 to 41) | NVFP4 (E2M1, a UE4M3 scale per 16 values, an FP32 scale per matrix) | tensor scale amax / (6 x 448); per 16 values the UE4M3 scale with the least squared error among half to four times amax / 6 (the 27B pack's rounding) |
| Attention, latent, shared-expert, dense-FFN, Engram and indexer projections; token embedding | Q8_0 | ggml's reference rounding, byte for byte AngelSlim's Q8_0 tensors |
| Output head | BF16 | as stored; the engine rounds it to Q8_0 as it loads (ggml's reference rounding) |
| Norms, hyper-connections, router, biases | F32 | as stored |
| Engram table | E4M3 codes, no scale | each BF16 value to the nearest code, ties to even; few of the values are E4M3 already (9% exact, 2.7% RMS error) |
| Vision encoder and projector | BF16 (convolutions and position table F32) | as stored |
| DFly2 drafter | BF16 in the file; projections rounded as they load, the attention's gate and output and the MLP to Q4_0 and the rest to Q8_0 (ggml's reference roundings; `kv_b` stays BF16), vectors widened to FP32; the drafts pick from the target's Q8_0 head through a 2-bit copy of its rows, the rows near the copy's best scored exactly | drafting only: cannot change output |

The routed experts' weight RMS error is 0.081 in NVFP4 (the Q4_K_M test pack: 0.071 gate and up, 0.077 Q4_K down, 0.018 Q6_K
down on 19 layers).

## Where each stage rounds

| Stage | Format | Arithmetic |
| --- | --- | --- |
| Routed experts | NVFP4 | q8_1 activations on the GPU, Q8_0 on the CPU; prompt chunks of 256+ rows with all layer experts on the GPU run two-term FP4 activations on FP4 block-scaled tensor cores (fp16 SwiGLU and down intermediates, clamped SwiGLU limit 10, fp32 accumulation); shorter chunks and partial-GPU layers fall back to MMQ (int8 mma) |
| Q8_0 projections | Q8_0 (2D dense projections repacked in-place to `q8_planes`) | decode: `q8_1` activations (`native_q8_planes_mmvq` / paired `native_q8_planes_mmvq_segments`, one fp32 block-chain order across all window widths); prompt: `prefill::q8` int8 tensor cores (fp32 activation block scales, fp16 weight scales transposed into scratch, fp32 accumulation; fused `mul_sigmoid_q8_planes` / `swiglu_q8_planes`); 3D per-head `attn_k_b` / `attn_v_b` stay on Q8_0 MMQ (prompt) and `q8_0_heads_gemv` (decode) |
| Output head | Q8_0 | q8_1 activations, fp32 logits |
| Engram rows | E4M3 | decoded to fp32; the per-head norms and everything after in fp32, every norm with FP32's machine epsilon ([below](#the-engram-gates-epsilon)) |
| Norms, router, hyper-connections | F32 | fp32 |
| Sparse layers' rows | fp16 or [packed rows](#attention-caches) | decode: fp32 scores, softmax and accumulation; prompt: fp16 tensor cores, fp32 accumulation |
| Window layers' rings | fp16 | as the sparse layers' rows |
| Indexer pooled keys | fp16 | a prompt scores them on tensor cores with the query in two fp16 halves |

A decode row's arithmetic does not depend on how many rows share its window.

## Attention caches

- **`--kv fp16` (default):** the rows as fp16, as Basalt's other models keep theirs and as llama.cpp's BF16 reference run kept
  its cache. The values fit fp16 with room: the latent is at most sqrt(512) x 0.652 = 14.8 and the rope values at most 89 over
  all 42 layers' weights, and fp16 has 3 more mantissa bits than BF16.
- **`--kv int8` (experimental)** stores 512 signed bytes, 16 FP32 scales (one per 32 values) and
  64 BF16 rotary values. Each sparse row occupies 704 bytes.
- **`--kv nvfp4` (experimental)** packs 512 E2M1 values into 256 bytes, even indices in the low nibble,
  followed by 32 E4M3 scales (one per 16 values) and 64 BF16 rotary values. Each sparse row occupies 416 bytes.
  Both formats encode the computed latent directly. They leave the Q6_K expert weights, FP16 window rings
  and FP16 pooled keys unchanged. DFly expands the selected rows to FP16 for draft attention.
- **`--kv fp8`:** vLLM's `fp8_ds_mla` row of 656 bytes for the sparse layers. Bytes 0 to 511 are E4M3 codes of the 512 latent
  values, rounded to BF16 first; bytes 512 to 527 four fp32 scales, one per 128 values, each
  `2^ceil(log2(max(amax / 448, 1e-4)))`; bytes 528 to 655 the 64 roped values in BF16. A code is `E4M3(v / scale)`, to nearest
  even, saturating. A code times its power-of-two scale is exact in BF16 and in fp16, so every reader decodes the row exactly:
  decode attention in fp32, prompt attention's tensor cores in fp16, the drafter's gather into its fp16 scratch. The window
  rings and the pooled keys stay fp16.
- **`--kv fp8` against BF16:** mean KLD 0.2046, top-1 86.04%, PPL 17.4371 over the 100 chunks (`--expert-cache 4800`, T 1,
  25,500 rows). The default's fp16 rows score mean KLD 0.2003, top-1 85.87% and PPL 17.4934 on the same tier size, so the
  format costs 0.0043 KLD and a heavier tail (p99 3.21 against 3.01, max 23.3 against 20.8) while top-1 and PPL do not move
  beyond their spread. It halves the cache: 8.6 KB a position against 14.6, and 8.4 GiB against 14.3 at 256K. The default stays
  fp16, the format the BF16 reference kept; `--kv fp8` is the memory choice. Both rows are against the bf16-epsilon base
  ([below](#against-the-bf16-reference)), so they compare with each other, not with that section's table.
- Needles in a 253,410-token prompt are found with both formats.
- Pin the tier when comparing formats: this model declares no `quality_flags` for the gate, so pass `--expert-cache N` (and the
  same count) to both runs. Without it the freer VRAM of fp8 moves experts onto the card and the two runs are not comparable: an
  unpinned pair reads 0.2085 against 0.2030, the opposite sign to the pinned one.

## Experts and placement

- **Tiers round differently.** An expert on the GPU and the same expert on the CPU quantize their activations differently,
  so which experts are resident can change a token. Placement follows routing, and the main card's copies refill after a long
  prompt or an image.
- **Pinned for checks.** Identity checks pin the tiers (`--diag-tier-frozen`).
- **Clamped SwiGLU** on the routed experts (limit 10), not on the shared expert.

## Prompt path

Prompt chunks run 2D dense Q8_0 projections via `prefill::q8` (int8 tensor cores over `q8_planes` weights with fp32 activation block scales, fp16 weight scales transposed on the fly into prompt scratch, fp32 accumulation, segmented multi-matrix launches, and 0-ULP fused `mul_sigmoid_q8_planes` / `swiglu_q8_planes`), 3D per-head `attn_k_b` / `attn_v_b` via Q8_0 MMQ, and attention on fp16 tensor cores; NVFP4 routed experts of 256 or more rows (when all layer experts are resident in VRAM or the prompt ring) run on the FP4 block-scaled tensor cores with two FP4 activation terms (`fp4::run(..., two=true)`, fp16 SwiGLU and down intermediates, clamped SwiGLU limit 10), while shorter chunks and partial-GPU layers stay on MMQ. Paired against the Q8_0 MMQ / `native_q8_0_mmvq` baseline over the 100-chunk wikitext KLD gate (25,500 rows, T 1, `hy4flash-bf16-base.kld`, GB10 100% VRAM residency): `prefill::q8` + `q8_planes` scores KLD mean 0.20792 vs 0.21089 (dKLD -0.00297, 95% 10k chunk-bootstrap CI [-0.01033, +0.00491]), top-1 86.17% vs 86.17% (+0.00 pp, CI [-0.33, +0.34]), PPL 17.4190 vs 17.5391 (dNLL -0.00687, CI [-0.01814, +0.00398]); all three 95% intervals include 0. Earlier, the two-term FP4 routed-expert prompt path paired against MMQ on the same gate scored KLD mean 0.21089 vs 0.20460 (dKLD +0.00629, CI [-0.00030, +0.01293]), top-1 86.17% vs 86.22% (-0.05 pp, CI [-0.40, +0.28]), PPL 17.5391 vs 17.6184 (dNLL -0.00451, CI [-0.01469, +0.00606]). The chunk size moves the rounding too: a 4,500-row prompt read in one chunk against 1,024-row chunks gives last-row KL 0.0032.

- **FP8 prompt attention:** with `--kv fp8`, a chunk of 32-head rows runs a 16-warp kernel with the same arithmetic class as
  the other chunk kernel (fp16 q and p, fp32 accumulation and softmax statistics); its rows differ from that kernel's in
  summation order only.
- **Indexer scores:** the tensor-core scores split each query into an fp16 high part, accumulated in fp32, and its rounding
  residual, accumulated in fp16; the parity test puts them within 3e-7 relative of the fp32 scores. The top-K select on
  given scores is exact, ties included.

## Drafting

`--spec` verifies up to 8 rows at once (the default; 6 with `--suffix-draft 0`). Each verify row equals plain decode's, including the indexer's pooled keys,
which are built from the same raw rows whichever window completes a group. The drafter reads the target's caches without writing
them and keeps its block's rows in scratch, so a rejected block leaves nothing behind. With the tiers pinned, drafted output is
plain decoding's token for token. The drafter's own rounding (Q8_0 and Q4_0 projections, the head's 2-bit screen, FP8 block
rows with `--kv fp8`) changes only which drafts are accepted.

## Against the BF16 reference

Reference: [quality](quality.md#the-bf16-reference), `hy4flash-bf16-base.kld` (base PPL 18.416, FP32 epsilon). 100 chunks, 25,500 rows, RTX 5090,
`--expert-cache 4800`, T 1:

| Engram gate epsilon | PPL | KLD mean | Top-1 |
|---|---:|---:|---:|
| FP32 (the engine's) | 17.484 | 0.209 | 86.14% |
| bf16 | 17.565 | 0.782 | 76.77% |

The base was built with FP32's epsilon in the llama.cpp port's Engram gate ([below](#the-engram-gates-epsilon)). An earlier
base (sha abab2c9f…, base PPL 18.572) kept bf16's. The tables below that were measured against it (`--kv fp8`, the output
head, the lossy routing flags) compare their rows with each other, not with the table above.

### Hybrid K-quant packs

Measured against the FP32-epsilon base (`hy4flash-bf16-base.kld`, base PPL 18.4162, 100 chunks, 25,500 rows, T 1, `--kv fp8`,
dual 16 GB Blackwell split):

| Pack | Disk | RAM loaded (tot.) | Mean KLD | Median KLD | p99 KLD | Top-1 | Mean `\|dlogp\|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 25L-Q6_K / 16L-NVFP4 | 169.6 GiB | 100.0 GiB (107.2) | 0.13973 | 0.01590 | 2.4752 | 89.29% | 0.21104 |
| 25L-Q5_K / 16L-Q4_K-Q5_K | 159.7 GiB | 91.0 GiB (98.2) | 0.14435 | 0.01673 | 2.4083 | 88.86% | 0.21779 |
| Official NVFP4 (above) | 147.8 GiB | 77.8 GiB (85.4) | 0.209 | - | ~3.21 | 86.14% | - |
| 25L-Q4_K / 16L-Q3_K | 139.7 GiB | 71.0 GiB (78.2) | 0.23735 | 0.03671 | 3.7949 | 85.08% | 0.32346 |

### The Engram gate's epsilon

The gate norms the stream and the key with FP32's machine epsilon, as Maya and Strata do. bf16's
(0.0078125) is what an unset `nn.RMSNorm` eps resolves to in vLLM's bf16 forward, and what the earlier base kept. That
epsilon swamps small keys. After a line end sampled as `},` `\n` ` ` instead of `},\n` ` `, the next row put 77 to 94% on
`...\n`, with byte tokens, `\x7f` and U+FEFF behind it. With FP32's epsilon the same prefix gives ` {"` at p 1.000.

Against the bf16-epsilon base, the FP32 epsilon looks far off (20 chunks: KLD 0.2498 with bf16's, 1.0072 with FP32's) while
predicting the text better (PPL 18.854 to 16.353). Against the FP32-epsilon base it is the bf16 engine that is far off
([above](#against-the-bf16-reference)).

A harness of JSON, SEO tags and a JS sitemap at temperature 0.9 and top_p 1.0 gives 3 to 4 stray answers in 48 with bf16's
epsilon and 0 in 48 with FP32's.

### The output head

The head reads 742 MB as BF16 and 394 MB as Q8_0; the room goes to the expert tier (on an RTX 5090, 137 instead of 133 copies
a layer). Measured through the gate above (T 1, tiers frozen), against the same build with the BF16 head:

| Head | Placement | Chunks | PPL | KLD mean | Top-1 |
|---|---|---:|---:|---:|---:|
| BF16 | pinned, 130 copies a layer | 50 | 14.5744 | 0.21232 | 85.99% |
| Q8_0 | pinned, 130 copies a layer | 50 | 14.5743 | 0.21233 | 85.96% |
| BF16 | auto (133) | 100 | 17.5916 | 0.20600 | 86.03% |
| Q8_0 | auto (137) | 100 | 17.4626 | 0.20485 | 86.14% |

At one placement the head moves mean KLD by +0.00001 and top-1 by 0.03 points (the largest change of one row's NLL 0.077). Placement
alone moves more: the same 50 chunks with the BF16 head score 0.21549 at 133 copies against 0.21232 at 130.

## Lossy routing flags

What the flags do: [quality](quality.md#lossy-routing-flags). Here k is 16, so `--route-tail-skip` takes R 1 to 15 (bare 15), and
`--route-prior` adds LAMBDA to the sigmoid score plus its bias, which the top 16 is taken from (bare 0.01).

Two cards (400 W + 180 W), the default placement, the BF16 head. Speed: `basalt-bench -t conv,struct,prose
--seed 1`, one cold run each (off twice, before and after the rest); ms a window is the step time. CPU and bus picks: the run's `TIER final` line. Quality: the gate at 50
chunks against the bf16-epsilon BF16 base (12,750 rows).

| Flags | CPU / bus picks | conv tok/s, ms/w | struct tok/s, ms/w | prose tok/s, ms/w | KLD | Same top-1 |
|---|---:|---:|---:|---:|---:|---:|
| off | 6.9% / 2.7% | 86.2, 24.79 | 173.8, 33.48 | 85.4, 20.22 | 0.2069 | 86.10% |
| `--route-tail-skip 15` | 6.0% / 2.2% | 97.8, 23.77 | 180.7, 32.04 | 86.9, 19.36 | 0.2056 | 86.07% |
| `--route-tail-skip 12` | 4.2% / 1.2% | 110.8, 20.50 | 208.4, 28.37 | 102.8, 17.40 | 0.2373 | 85.57% |
| `--route-tail-skip 8` | 2.2% / 0.4% | 126.1, 17.64 | 228.6, 25.86 | 111.2, 15.93 | 0.2826 | 83.94% |
| `--route-prior 0.01` | 4.4% / 1.4% | 108.1, 21.84 | 200.5, 29.27 | 98.9, 18.33 | 0.2212 | 85.70% |
| `--route-prior 0.03` | 2.6% / 0.7% | 116.5, 19.43 | 219.1, 26.76 | 108.4, 16.60 | 0.2465 | 85.33% |
| `--route-prior 0.1` | 1.0% / 0.2% | 129.9, 18.65 | 224.2, 26.42 | 115.6, 15.85 | 0.2941 | 83.82% |
| both (0.1, 12) | 1.0% / 0.2% | 130.6, 18.50 | 224.6, 26.37 | 110.0, 16.08 | 0.2965 | 83.83% |

Decode here waits on the CPU's experts and the bus copies, so dropping them pays directly: `--route-tail-skip 15` (12% of the misses
dropped) costs nothing the gate sees for 4% of conv's window, 12 (44% dropped) cuts it by 17% for +0.030 KLD, 8 (76%) by 29% for
+0.076. `--route-prior 0.01` cuts 12% for +0.014; 0.1 empties the CPU's share but costs +0.087 and 2.3 points of top-1. With the prior
on, few misses are left for the tail skip. The gate's PPL falls as the error grows (14.85 off, 13.77 at R 8), so it is no measure
of closeness here; KLD and top-1 are.

With the Q8_0 head the same steps hold (same base): off 24.0 ms a conv window (two runs, 22.5 and 25.6) and KLD 0.2060; R 15 23.1 ms and
0.2091; R 12 20.6 ms and 0.2402; LAMBDA 0.01 21.5 ms and 0.2295. A KLD step under about 0.005 is placement noise.
