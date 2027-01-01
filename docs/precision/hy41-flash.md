# Hy4.1-flash precision

How Hy4.1-flash compares with its BF16 reference. Guide: [Hy4.1-flash](../models/hy41-flash.md). Rounding by stage and the
cache row layouts are shared with [Hy4-flash](hy4-flash.md). The figures use [wikitext KLD](quality.md#wikitext-kld).

## Against the BF16 reference

Use the [Hy4.1 BF16 reference](https://huggingface.co/datasets/jabbatheduck/basalt-kld/tree/a9683535040db0329dc217f9b307b1bec4125136)
with the [standard pack](../models/hy41-flash.md#convert-from-bf16). The [Hy4-flash results](hy4-flash.md#against-the-bf16-reference) use a different one.

```sh
hf download jabbatheduck/basalt-kld hy41flash-bf16-base.kld hy41flash-bf16-base.kld.sha256 \
    --type dataset --revision a9683535040db0329dc217f9b307b1bec4125136 --local-dir .
sha256sum -c hy41flash-bf16-base.kld.sha256
bin/basalt-bench --model Hy4.1-flash-Q6_K-Q5_K.basalt --gpu 0,1 --gpu-mode peer \
    --kld 100 --kld-t 1 --kld-base hy41flash-bf16-base.kld --logs hy41-kld \
    -- --pool-workers 20 --peer-reserve-mib 1536
```

The RTX 5090 and RTX 5060 Ti used automatic peer placement and 20 CPU workers. The five-layer BF16
drafter was loaded. Scoring used one teacher-forced token per step across 100 chunks of 512 tokens
(25,500 predictions). These results measure the target. Expert placement varies with pack size.

| Routed experts | Engine | Loaded weights | Top-1 | Mean KLD | Median | p99 | PPL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 41 Q6_K | `f1b3a4c4e` | 122.1 GiB | 89.39% | 0.14432 | 0.01294 | 2.7655 | 32.4719 |
| **17 Q6_K (17–33), 24 Q5_K (standard)** | `b39626760` | 111.3 GiB | **89.32%** | **0.15431** | 0.01399 | 2.9473 | 32.4142 |
| 41 Q5_K | `b39626760` | 103.7 GiB | 88.55% | 0.16255 | 0.01567 | 2.9064 | 32.3068 |
| 33 Q6_K, 8 NVFP4 | `f1b3a4c4e` | 115.1 GiB | 88.86% | 0.17103 | 0.01499 | 3.3309 | 32.4654 |
| 25 Q6_K, 16 NVFP4 | `f1b3a4c4e` | 108.2 GiB | 88.17% | 0.17364 | 0.01766 | 3.2073 | 32.4336 |
| 41 NVFP4 | `3f3ba3da0` | 86.4 GiB | 85.97% | 0.22734 | 0.02861 | 3.8803 | 32.6976 |

The standard matched 22,776 BF16 picks and all Q6_K 22,795. Against all Q6_K, using NVFP4 on layers 9–16 saved 7 GiB but lost 136 matches.
The 25-layer experiment used Q6_K on layers 1–8 and 17–33.
All Q6_K kept 3,608 GPU copies on the 5090 and 697 experts on the peer, compared with 5,289
and 1,107 for NVFP4. The conversion changed only routed expert precision.

The standard stayed within noise of all Q6_K (`--experts-q5k none`) on top-1 but not on mean KLD. Its
speed lies between all Q6_K and all Q5_K. Each line subtracts the
second pack, with one paired standard error from 2,000 bootstrap samples of whole chunks (seed 0). The Q6_K scores come
from the older engine in the table.

| Comparison | Top-1 change (percentage points) | Mean KLD change |
| --- | ---: | ---: |
| Mix minus Q6_K | −0.07 ± 0.18 | +0.00999 ± 0.00437 |
| Q5_K minus Q6_K | −0.84 ± 0.19 | +0.01823 ± 0.00426 |
| Mix minus Q5_K | +0.76 ± 0.21 | −0.00824 ± 0.00354 |

The layer range came from the NVFP4 mixes above and is the only Q6_K and Q5_K split tested.

The reference PPL from the saved rows is 31.7396. The original BF16 run reported 32.7118 before
the dump clipped logits more than 16 below each row maximum and encoded them as 16-bit integers.

### NVFP4 and Q6_K on one card

A second run of the two packs above with the same command, reference and engine settings, on one RTX 5090 alone with no peer
card and the drafter loaded. It used engine `c7d05afe2` merged with `main`. The Q6_K pack held every expert at Q6_K, as
`--experts-q5k none` builds it. Another program held 32 GiB of RAM during that run, so 100 of 512 Q6_K experts per layer
stayed on the drive. The NVFP4 runs kept every expert in RAM or on the card. The NVFP4 pack came from the checkpoint with
`--nvfp4`.

| Routed experts | KV | Top-1 | Mean KLD | Median | p99 | PPL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 41 Q6_K | FP16 | 89.61% | 0.14065 | 0.01254 | 2.6755 | 32.2144 |
| 41 NVFP4 | FP16 | 85.98% | 0.23050 | 0.02938 | 4.0675 | 32.2742 |
| 41 NVFP4 | FP8 | 85.36% | 0.25177 | 0.03129 | 4.1619 | 32.5760 |

The FP16 rows are within 0.22 percentage points of the Q6_K and NVFP4 rows above and within 0.004 in mean KLD.
The NVFP4 pack's routed experts differ from the BF16 weights by a relative L2 error of 8.1% (layer 29, experts 0, 255
and 511); that figure does not rank packs by output.

## Placement check

This is a shorter WikiText-2 check of one card versus peer mode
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

## Cache precision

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

INT8 on the packs with Q5_K experts, at `b39626760` with automatic placement, against the same pack with FP16:

| Routed experts | INT8 top-1 | INT8 mean KLD | Top-1 change | Mean KLD change |
| --- | ---: | ---: | ---: | ---: |
| 17 Q6_K (17–33), 24 Q5_K | 88.79% | 0.16814 | −0.53 ± 0.24 | +0.01383 ± 0.00692 |
| 41 Q5_K | 88.11% | 0.17295 | −0.44 ± 0.22 | +0.01040 ± 0.00751 |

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

## Sparse cache timing with DFly2.1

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

## Checking DFly2.1 at long context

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
picks with 3,526 frozen copies. The standard pack with the Q4_0 and Q8_0 drafter did the same at both lengths with 3,700
copies. For Q6_K, a separate diagnostic build copied logits for each accepted row with
drafting enabled. All 120,832 FP32 values matched bitwise on every emitted row at both lengths.

On the NVFP4 variant at `f1b3a4c4eb`, both the 4,108- and 14,163-token WikiText-2 prefixes gave 256 identical picks with matched
placement. With drafting disabled in both runs, raising capacity from 5,289 to 5,699 changed logits at
zero-based rows 2 and 8 respectively. Both prefixes changed their first greedy pick at row 10.

## STQ-Trellis (`PAIR1` v8) packs

The community STQ-Trellis packs on [Hugging Face](https://huggingface.co/florian862-art/Hy4.1-flash-STQ-Basalt)
quantize all 41 × 512 routed experts directly from `tencent/Hy4.1-flash`'s BF16 checkpoint
(`e08355106a4203e212bc512c809912a28d2509ff`) with Hessian-calibrated STQ-Trellis (`PAIR1` v8) coding, keeping the
Q8_0 / BF16 dense trunk, SigLIP2 vision tower, E4M3 Engram table (`59.01 GiB`, read by row by default via `--ple-io direct`),
and DFly2.1 drafter intact.

Measured against the same BF16 WikiText-2 reference (`hy41flash-bf16-base.kld`, revision
`a9683535040db0329dc217f9b307b1bec4125136`, base PPL `31.7396`, 100 chunks / 25,500 predictions, `T 1`, `--kv fp16`)
on two RTX PRO 6000 Blackwell cards in `split` mode with `--ple-io ram` (100% VRAM residency, 0% CPU fallback, DFly2.1 loaded;
placement therefore differs from the RTX 5090 + RTX 5060 Ti peer runs above):

| Pack (SHA-256 prefix) | Avg bpw | Disk | Loaded (`--ple-io direct`) | Top-1 | Mean KLD | Median | p99 | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hy4.1-Flash-STQ-4.000bpw-exp.basalt` (`fc8a68ba`) | 4.000 | 139.57 GiB | ~78.2 GiB | 87.36% | 0.19599 | 0.02147 | 3.6763 | 33.3018 |
| `Hy4.1-Flash-STQ-3.500bpw-exp.basalt` (`e493fa3a`) | 3.500 | 130.92 GiB | ~69.5 GiB | 86.32% | 0.22329 | 0.02695 | 3.6531 | 33.1552 |
| `Hy4.1-Flash-STQ-3.000bpw-exp.basalt` (`3b4586ab`) | 3.000 | 122.27 GiB | ~60.9 GiB | 83.79% | 0.28973 | 0.03854 | 4.6259 | 34.2807 |

```sh
bin/basalt-bench --model Hy4.1-Flash-STQ-4.000bpw-exp.basalt --kld 100 --kld-t 1 --kld-base hy41flash-bf16-base.kld \
    -- --kv fp16 --gpu 0,1 --gpu-mode split --ple-io ram
```

Decode smoke check with DFly2.1 active on the same two RTX PRO 6000 cards (`basalt-bench --model Hy4.1-Flash-STQ-4.000bpw-exp.basalt -t conv,struct,prose --seed 1 -- --kv fp16 --gpu 0,1 --gpu-mode split --ple-io ram`):

| Pack | Conversation (tok/s, accept %, draft len) | Structured (tok/s, accept %, draft len) | Prose (tok/s, accept %, draft len) |
| --- | ---: | ---: | ---: |
| `Hy4.1-Flash-STQ-4.000bpw-exp.basalt` | 147 (57.0%, 2.32) | 353 (99.2%, 6.95) | 118 (48.2%, 1.37) |
| `Hy4.1-Flash-STQ-3.500bpw-exp.basalt` | 142 (49.2%, 2.76) | 367 (99.1%, 6.96) | 122 (45.5%, 1.47) |
| `Hy4.1-Flash-STQ-3.000bpw-exp.basalt` | 113 (57.6%, 2.19) | 286 (99.1%, 6.95) | 94 (50.8%, 1.29) |

### Prompt chunk reduction on paging drivers

On a paging driver, halving the prompt chunk width to fit physical VRAM executes the same multi-chunk loop as `--diag-rows` and non-paging `cudaMalloc` halving. On a 14,336-token WikiText-2 stream (`score=14079`, 256 full-vocabulary `score_top=0` rows, `--diag-tier-frozen --reproducible`), the auto-reduced `4,096`-row (`--expert-cache 5740`) and `8,192`-row (`--expert-cache 4920`) paths on `e5ae586d5d` matched baseline `ad2b9db880` with `--diag-rows 4096` and `--diag-rows 8192` bitwise (`256/256` top-1, `0.000000e+00` mean KL and max abs logprob diff across all 30.9M entries).

Because `hy41flash-bf16-base.kld` uses 512-token chunks (257-token prompts, which always fit in VRAM on their own), the paired BF16 check exercises a 4-way chunk split (`--diag-rows 64`, 257 -> 64-row chunks) against single-chunk prefill on `Hy4.1-Flash-STQ-3.500bpw-exp.basalt` (`e493fa3a`) with identical placement (`5,330` VRAM slots = `130` homes / `240` RAM / `142` file = `5,822` spill, `--kv fp8`, `--vram-reserve-mib 1536`, `--resident-budget-gib 32`, `--gpu 0`, reference `hy41flash-bf16-base.kld` rev `a9683535040db0329dc217f9b307b1bec4125136`, SHA-256 `39cf1147c0f7f54b4ce370c27a9974af1681c9c24d01cabb1598cc8495c0c2bf`, base PPL `31.7396`, 100 chunks / 25,500 predictions, `T=1`):

| Prompt path | Matches | Top-1 | Mean KLD | Median | p99 | PPL / BF16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline `ad2b9db880` (single 257-row chunk) | 21,981 | 86.20% ± 0.42% | 0.23879 ± 0.01483 | 0.02753 | 4.0941 | 1.03613 ± 0.01134 |
| Candidate `e5ae586d5d` (`--diag-rows 64` chunked) | 21,932 | 86.01% ± 0.42% | 0.24090 ± 0.01502 | 0.02773 | 4.2153 | 1.03488 ± 0.01280 |
| Chunked minus single-chunk ± paired SE | −49 | −0.19 ± 0.16 pp | +0.00210 ± 0.00444 | +0.00020 | +0.1212 | −0.00125 ± 0.00830 |

Uncertainties are one standard error from 2,000 paired bootstrap draws of whole chunks (seed 0; 95% CIs: top-1 `[-0.50, +0.13]` pp, mean KLD `[-0.00618, +0.01112]`, PPL ratio `[-0.01756, +0.01439]`). Mean KLD (`+0.47 SE`) and PPL ratio (`−0.15 SE`) stay within one paired SE and all 95% CIs include zero.

### Spill-mode RAM-hit staging (`fetch_spill_hits`)

When an STQ pack spills experts to disk (`file > 0`), staging ready RAM hits over the bus into non-evicting fetch scratch moves those routed experts from CPU execution to GPU execution (`0.0% -> 16.1%` bus copy, CPU share `27.4% -> 11.6%`), which changes floating-point accumulation order.

Paired check on `Hy4.1-Flash-STQ-3.500bpw-exp.basalt` (`e493fa3a`) against the same BF16 WikiText-2 reference (`hy41flash-bf16-base.kld`, revision `a9683535040db0329dc217f9b307b1bec4125136`, SHA-256 `39cf1147c0f7f54b4ce370c27a9974af1681c9c24d01cabb1598cc8495c0c2bf`, base PPL `31.7396`, 100 chunks / 25,500 predictions, `T=1`, `--kv fp8`, `--expert-cache 5330`, `--resident-budget-gib 32`, `--vram-reserve-mib 1536`, `--gpu 0`, active SSD spill `2.8%` file lookups on both runs):

| Build | Bus copy | Matches | Top-1 | Mean KLD | Median | p99 | PPL / BF16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`ad2b9db880`, CPU only during spill) | 0.0% | 21,981 | 86.20% ± 0.42% | 0.23879 ± 0.01483 | 0.02753 | 4.0941 | 1.03613 ± 0.01134 |
| Candidate (`b83bb0d9ad`, `fetch_spill_hits`) | 16.1% | 21,968 | 86.15% ± 0.41% | 0.24236 ± 0.01526 | 0.02749 | 4.2303 | 1.03683 ± 0.01168 |
| Candidate minus baseline ± paired SE | +16.1 pp | −13 | −0.05 ± 0.18 pp | +0.00357 ± 0.00364 | −0.00004 | +0.1362 | +0.00070 ± 0.00401 |

Uncertainties are one standard error from 2,000 paired bootstrap draws of whole chunks (seed 0; 95% CIs: top-1 `[-0.42, +0.29]` pp, mean KLD `[-0.00379, +0.01032]`, PPL ratio `[-0.00673, +0.00884]`). Top-1 agreement, mean KLD, and PPL ratio all stay within one paired standard error of baseline.

### STQ prompt prefill and peer execution

All-STQ prompt chunks use the same 16K/32K chunk ladder above `--max-context 262144` as below it (the 8K cap applies only to
NVFP4 layers). Under `--gpu-mode peer`, `StqPeerPrefill` batches peer-resident small experts (`<= 24` rows) with
`exl3_expert_grouped_v8`, runs larger experts through the same FP16-dequant GEMM path as the primary card, and returns FP32
outputs through the weighted sum (staged via double-buffered pinned host memory when direct P2P is unavailable). Both primary
and peer/split STQ FP16 expert GEMMs execute through `cublasLtMatmul` (`stq_gemm_lt.{hpp,cpp}`) with explicit zero workspace
(`split-K = 1`, `REDUCTION_SCHEME = NONE`), matching sub-chunk slicing (`std::min(kStqChunkRows, sp->chunk_rows())`), and
per-bucket `cublasLtMatmulAlgo_t` selected once on the primary card within a single `algoId` family and checked on both cards
via `cublasLtMatmulAlgoCheck` (`StqPeerTuner` is disabled under `--reproducible`).

- **Paired WikiText-2 check (`hy41flash-bf16-base.kld`, 100 chunks / 25,500 predictions, `T 1`, `--kv fp16`):** on an asymmetric
  peer setup (RTX 5090 + RTX 5060 Ti, matched `4,920` primary slots and `1,025` peer experts, zero spill), moving experts
  between cards before the `cublasLt` pinning fix moved K-reduction order without moving quality: mean KLD `−0.00217 ± 0.00449`,
  top-1 `+0.071 ± 0.158` percentage points, PPL/BF16 `−0.00179 ± 0.00674` (all within 1 paired bootstrap standard error).
- **Long-prompt, peer-tuner, and chunk-budget invariance (`Hy4.1-Flash-STQ-4.000bpw-exp.basalt`, `14,151`-token prompt, `256`
  greedy tokens, two RTX 5070 Ti cards, CUDA 13.1, matched placement):** with pinned zero-workspace `cublasLtMatmul`, `peer`
  (`--kv int8`, `1,271` primary copies + `4,100` peer experts) produces **0 / 30,932,992** differing logit floats (`sha256`
  `69a4c460f7b48678`, `256 / 256` identical greedy tokens) across `--max-context 262144` (`--reproducible`), `--max-context 524288`
  (`--reproducible`), and `--max-context 524288` with `StqPeerTuner` active (`23,742` expert rows / `213` experts shifted between
  cards), matching `98e36aad2` bit-for-bit. `split` (`--kv fp16`, matched `191 + 118` copies/layer) likewise produces **0 / 30,932,992**
  differing logit floats (`sha256` `964fbec439224031`) between `--max-context 262144` and `524288`. Standalone multi-GPU
  `stq_gemm_lt` checks confirm 0 differing bits across `N = 1..2048`, cross-GPU execution, `600` vs. `256+256+88` slicing, and
  concurrent two-thread dispatch, with flat same-session ABBA throughput vs. `98e36aad2` (`pp65536` `2,055.0 → 2,053.5` t/s,
  `−0.07%`; `pp16384` `2,037.6 → 2,033.8` t/s, `−0.19%`; `conv` `63.26 → 62.11` ms/window at `300 W`). Unlike-SM-count
  verification (e.g. RTX 5090 + RTX 5060 Ti on CUDA 13.3) requires testing on heterogeneous hardware.

## Dense EXL3 projections and the EXL3 routed-expert prompt path

Hybrid hy4flash packs may store dense projections as EXL3 mul1 blobs (type 224 + k2, with k2 = 2 to 8, 10, 12, 14 or 16 for K 1 to 8 and 1.5, 2.5 and 3.5): inputs are whole 128-value blocks, outputs 64-row blocks with a 64-row tail stored at 128 rows, and the pack's `meta.exl3` names the format. Prompt calls of 32 rows or more dequantize the matrix once to Q8 planes in scratch and run `prefill::q8::gemm`; smaller calls decode the trellis on tensor cores in blocks of at most 256 rows. The parity suite compares the dense prompt Q8 path against a double-precision reference (measured NMSE 0.81% on the 1536-row fixture, within its 2% bound) and the decode path (NMSE 0.000%), with row invariance bitwise.
Card-resident EXL3 experts of uniform-rate layers (gate, up and down at one EXL3 type) with more than 24 pair rows can take a grouped MXFP8 prompt path behind `--exl3-mxfp8-prompt`, which is off by default: a batch of up to 16 experts and 4,096 pair rows decodes its trellises once to block-MXFP8 weight blocks (E4M3 codes with a power-of-two scale per 32 values) in a scratch reused batch to batch and layer to layer, the normalized Hadamard transforms stay on the activations and outputs in fp32, and `prefill::mxfp8::run` computes gate, up and down with the clamped SwiGLU between them. With the flag off, those experts keep the fp16 dequant ring, which is lossless; with it on, this E4M3 rounding replaces the ring for them, and experts of 24 rows or fewer, RAM and peer-staged experts and mixed-rate layers keep the fused or fp16 dequant path. The EXL3 routed-expert MXFP8 prompt path is compared against the same reference at its E4M3 block-scaled floor (3.8% RMS for gate and up, 9.7% for down in the parity fixture). Its measured cost on the Hy4.1-flash FULL-MUL1 pack at 600 W against the default: mean KLD +0.01343 +/- 0.00391 (95 % CI +0.00576..+0.02110), top-1 -0.02 +/- 0.15 pp, PPL ratio 1.0008; prompt throughput pp8192 +23 %, pp32768 -1.1 %, pp131072 -1.3 %, decode unchanged (about 129 to 140 tok/s solo). With the flag on, prompt throughput measured:

| Prompt | Before (tok/s) | After (tok/s) |
| --- | ---: | ---: |
| 8K | 2,811 | 4,356 |
| 32K | 3,775 | 5,245 |
| 128K | 3,762 | 5,188 |
