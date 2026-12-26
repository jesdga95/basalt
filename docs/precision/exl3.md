# EXL3 packs

Packs built with `convert.py --exl3` run routed experts in EXL3 form. Guides: [Flash-Next](../models/qwen38-flash-next.md), [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md).
Conversion: [Flash-Next EXL3 pack](../model-file/qwen38-flash-next.md#flash-next-exl3-pack),
[Qwen4-35B-A3B EXL3 pack](../model-file/qwen4-35b-a3b.md#qwen4-35b-a3b-exl3-pack). The measurements below are Flash-Next's.
Method: [wikitext KLD](quality.md#wikitext-kld); the [quality suite](quality-suite.md) has no Flash-Next reference yet.

Test setup: RTX 5080 16 GB (PCIe 4.0 x16) at 396 W, Ryzen 9 5900X, 62 GB of system RAM, one card, default flags. Each number names its pack.

EXL3 layers run the device-planned decode tail on the main card, as the other native formats do. A single-stream window
has no PCIe share, so the experts the card does not hold run on the CPU; batch windows and the route flags
(`--route-tail-skip`, `--route-prior`) apply. EXL3 packs have no CPU warm-up.

## Routed experts

Each blob keeps the checkpoint's three mul1 trellises and six fp16 `suh` / `svh` vectors. The converter reorders tiles
by output and preserves their words. A matrix represents `W = diag(suh) H inner H diag(svh)`, where `H` is a
normalized 128-wide Hadamard transform and `inner` contains fp16 mul1 codebook values.

The converter and kernels support integer K from 1 through 8 and half-integer K of 1.5, 2.5 and 3.5. K measures
trellis bits per weight. Gate and up share a K. Down may use a different K. Each pair applies to every expert in
the layer. [File layout](../model-file/qwen38-flash-next.md#flash-next-exl3-pack)

EXL3 experts run on Arm64 with NEON kernels and on x86-64 with AVX kernels. A second GPU in `--gpu-mode peer` holds experts and computes their rows in every decode window: uniform-rate layers run on the device-planned tail through the peer's persistent kernel (the same trellis products as the grouped kernels, bit for bit), while mixed-rate layers and windows wider than that tail's table run their share through the host-planned path (then the CPU pool); during prompts the peer's experts are computed on the main card from their blobs (no peer prompt share yet). `split` is refused.

| Path | Weights | Activations and accumulation |
|---|---|---|
| GPU decode | Exact fp16 codebook values | fp32 transform per expert and matrix. A power-of-two scale per 128 inputs and two fp16 values (`hi + lo`). Tensor-core MMA in fp32 with separate `hi` and `lo` sums. |
| CPU | Codebook's affine form before rounding to fp16 | fp32 transform per expert and matrix. Int16 activations with one scale per 128 inputs. Exact int32 sums per block, combined in fp32. |
| Prompt | `W` in the original basis, computed in fp32 and rounded once to fp16 | fp16 GEMM. |

Both decode paths treat a transformed block of 128 inputs with `amax < 2^-100` as zeros.

## Other tensors

| Tensor | Pack format |
|---|---|
| Dense projections, shared experts | Reconstruct `W` in double. Use Q8_0 when source EXL3 K > 6. For K ≤ 6, use Q6_K on rows made of whole 256-value blocks and Q8_0 elsewhere. `--dense-q8-0` forces Q8_0 for all these projections. |
| Output head, token embedding | Q8_0. |
| Indexer q/k projections, router, hyper-connection matrices, GDN alpha/beta, PLE key/value projections | BF16. |
| Norms, GDN state tensors, convolution weights | F32 or F16. |
| N-gram table | With `ngram_embedding.safetensors` in the checkpoint: its EXL3 rows and head biases, as stored ([below](#n-gram-table)). Otherwise, or with `--ngram-from-base`, the base pack's. |
| Tokenizer, drafter, vision | Copied from the base pack. |

## N-gram table

A checkpoint's `ngram_embedding.safetensors` holds the table as EXL3 ring rows: an fp16 scale and `row_dim` steps of K bits
(K = 1 to 8; `row_dim` = `n_embd` / 16, 160 for Flash-Next and 128 for Qwen4-35B-A3B; `2 + row_dim K / 8` bytes), type
`180 + K`, and a vector of `row_dim` fp16 biases per hash head, 16 heads (`per_layer_token_embd.head_bias`). The converter copies
the rows byte for byte after checking the file's byte ranges, its row count and its hash constants against the base pack; the
table may end in padding rows past the last head's vocabulary, which take the last head's bias and which no hash reaches.
`meta.exl3.n_gram_table` records which table the pack has, and the conversion prints it. A table whose row width is not the
base pack's is refused; `--ngram-from-base` takes the base pack's instead.

The CPU decodes a row as the mul1 codebook value at the step's state, times the scale, plus the head's bias, in fp32.
Rows are read like any other table type.

## Measured

The EXL3 packs below were converted with the NVFP4-DQ8 pack as base. Except the EXL3R_8 row of the n-gram table, they use its
Q8_0 n-gram table, not the checkpoint's.

### N-gram table rows

The 3.68 bpw pack with the base pack's Q8_0 table (Qwen3.8-FN-EXL3-3.68) against the same pack with the checkpoint's
EXL3R_8 table (Qwen3.8-FN-EXL3-3.68-ng8). Quality is the [wikitext KLD](quality.md#wikitext-kld) gate, 100 chunks, `--t 3`,
both at the same expert placement (`pcie_frac` 0.55). Speed is `basalt-bench -t conv,struct,prose -p 16384 --seed 1` at a 396 W power
limit on an RTX 5080, one build and session, two alternating rounds (first / second).

| Table | Table size (B) | Mean KLD | Top-1 agreement | PPL | 16K prompt (tok/s) | conv (tok/s) | struct (tok/s) | prose (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base's Q8_0 | 54,400,261,120 | 0.06300 | 91.99% | 3.3182 | 2,971 / 2,977 | 69 / 70 | 106 / 108 | 75 / 74 |
| Checkpoint's EXL3R_8 | 51,840,248,832 | 0.06090 | 92.06% | 3.3091 | 2,948 / 2,951 | 73 / 72 | 108 / 108 | 73 / 73 |

Paired over the same rows, the checkpoint's table lowers mean KLD by 0.0021 (95% interval 0.0010 to 0.0033, bootstrap over
chunks); top-1 agreement is the same within +0.07 points (-0.17 to +0.32). The engine decodes a row to fp32 where ExLlamaV3
rounds it to fp16, a difference of at most half an fp16 step. `exl3_ngram_parity` (bit-identical to its oracle at K = 1 to 8,
and to `tools/convert/exl3.py`'s checksums): passes.

### Quality against BF16

[Wikitext KLD](quality.md#wikitext-kld) gate, 100 chunks, `--t 3`. BF16 PPL 3.2733.

| Pack | Mean KLD | Median KLD | KLD p99 | Top-1 agreement | PPL |
|---|---:|---:|---:|---:|---:|
| EXL3 3.18 bpw | 0.09678 | 0.02094 | 1.1101 | 90.00% | 3.3464 |
| EXL3 3.68 bpw | 0.06239 | 0.01338 | 0.7550 | 91.95% | 3.3154 |
| NVFP4-DQ8 | 0.05580 | 0.01207 | 0.6404 | 92.15% | 3.2886 |

### GLM-5.3-Flash packs

Wikitext KLD gate, 100 chunks, `--t 3`, against the BF16 base file (BF16 PPL 3.2260 over the same chunks), engine `49dbbe091`. The NVFP4 pack ran in peer mode on cards 2,0 (`CUDA_DEVICE_ORDER=PCI_BUS_ID`); repeated 20-chunk runs moved its mean KLD between 0.1175 and 0.1211, so the last digits carry peer-tier cache-residency noise. EXL3 experts refuse peer mode and the model refuses split, so the EXL3 pack ran on card 2 alone (500 W) over the RAM expert tier.

| Pack | Mean KLD | Median KLD | KLD p99 | Top-1 agreement | PPL |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 0.12361 | 0.03101 | 1.4590 | 88.11% | 3.4359 |
| EXL3 3.0 bpw | 0.16750 | 0.04181 | 1.9672 | 86.58% | 3.5587 |

### Speed

`basalt-bench -t conv,struct,prose --seed 1` and `-p 16384` at a 396 W power limit, so each pack places its expert
tiers as it would for a user. The EXL3 rows use `--kv int8`, and their 16K prompt and decode numbers come from separate
commands. Each run is a fresh engine; two alternating rounds (first / second).

The EXL3 rows below predate the prompt dequantizer's four-expert launch, which on an RTX 5090 at 475 W raised the 16K
prompt from 4,830 to 5,108 tok/s at the default chunk and from 4,058 to 4,403 with `--prefill 8192`, leaving decode as
it was. Their prompt column is therefore low by about 5%.

| Pack | 16K prompt (tok/s) | conv (tok/s) | struct (tok/s) | prose (tok/s) | Experts on the SSD |
|---|---:|---:|---:|---:|---:|
| EXL3 3.18 bpw | 3,017 / 3,131 | 104 / 104 | 171 / 172 | 107 / 109 | none |
| EXL3 3.68 bpw | 2,952 / 3,104 | 87 / 88 | 136 / 136 | 92 / 92 | none |
| UD-IQ4_XS | 887 / 916 | 74 / 74 | 107 / 107 | 77 / 78 | 0.7 GiB |
| NVFP4-DQ8 | 1,103 / 1,203 | 52 / 51 | 74 / 72 | 49 / 47 | 13 GiB |

With about 57 GiB of RAM free at start, both EXL3 packs hold every expert the GPU does not in RAM. The 3.68 bpw pack is
at the limit: with a little less, the RAM budget has no room for the adaptive tier's swap places (the start log says
so), the VRAM hit rate falls from about 80% to 20-55%, and decode drops by about a third.

The route flags run on EXL3 packs, and both are lossy. On 3.18 bpw, conv / struct / prose: `--route-tail-skip 9`
118 / 191 / 118 tok/s; `--route-prior 0.5` 136 / 392 / 138 tok/s; 108 / 172 / 109 tok/s without (one run each, quality
not measured).

### Where decode time goes

`--decode-timing` on the serve engine the bench drives (conv and prose, `--seed 1`, RTX 5090 at 475 W), ms per token,
from the per-window line divided by its tokens: `pool` is the host's expert-pool call for a layer (the non-resident
experts' CPU decode), `wait` is the host waiting for the GPU to reach the next layer, `draft` is the MTP window. Every
ms of a window is one of these: the host alternates between the pool and waiting for the GPU.

| Pack | fixture | ms/token | pool | wait | draft | tokens/window |
|---|---|---:|---:|---:|---:|---:|
| EXL3 3.68 | conv | 5.00 | 2.58 | 1.91 | 0.23 | 2.48 of 3.23 rows |
| NVFP4-DQ8 | conv | 4.68 | 2.45 | 1.62 | 0.21 | 2.82 of 3.46 rows |
| EXL3 3.68 | prose | 4.90 | 2.16 | 2.21 | 0.24 | 2.21 of 2.94 rows |
| NVFP4-DQ8 | prose | 4.09 | 1.55 | 1.96 | 0.24 | 2.25 of 2.87 rows |

The pool is at least half of every row, and it is where EXL3 loses. Two things scale it: how many experts a layer must
decode on the CPU, and what one costs.

| Pack | cache | bytes per slot | misses per layer-window (conv / prose) | pool per miss (conv / prose) |
|---|---:|---:|---:|---:|
| EXL3 3.68 | 10,575 slots, 21.84 GiB | 2.21 MB | 1.95 / 1.36 | 68 / 73 µs |
| NVFP4-DQ8 | 8,743 slots, 22.51 GiB | 2.64 MB | 2.97 / 1.57 | 48 / 46 µs |

EXL3's blobs are *smaller* and it misses *less*, and it still pays 1.5 to 1.6x per miss: 32 GB/s of blob against
NVFP4's 55 GB/s, because a trellis expert costs about 550 µs of one core (see [CPU kernel time](#cpu-kernel-time);
331 µs when the expert serves a single token, see below) while an i-quant one is a shift-and-multiply, and this class
of CPU has no AVX-512 to widen either. The pool is
therefore compute-bound in the trellis decode, not memory-bound, and with 1-2 experts per layer it reaches only about
half of the 15-worker ideal (550 µs / 15).

That is the whole gap: `--adapt-swaps`, which trades nothing but residency, moves it end to end on EXL3 conv. Hit rate
83.3% (4.38 misses a layer-window, 11.71 ms/window of pool) gives 161 tok/s; the default 96 swaps, 92.7% and 6.41 ms,
gives 200; 256 swaps, 93.1% and 6.02 ms, gives 208. Every miss bought back is about 0.4 ms a token.

`gdn_commit_lazy` is not a cost of its own. It runs on a second stream beside the MoE block, and once its commit
items are claimed its L2 prefetch loop turns on the combine's `cseen` markers (`ring | 0x80000000` while the combine
waits for the CPU pool, `ring | 0x40000000` for the peers' rows) and ends when they clear, so its launch time measures
the pool wait: 64 µs against NVFP4's 35 on a launch of the same kernel, the same binary and the same count. A fix has to
make the CPU decode cheaper or rarer; nothing that reorders the GPU side moves it.

#### Can the pool wait be hidden?

No, on one sequence. `--wait-stats` on EXL3 conv, 200 windows: 48 layers a window, the wait kernel waits on 68.8%
of layers, 123.15 µs a layer when it does (122.67 of that the pool), 5.911 ms a window, and CUDA0's work is done
52.05 µs after the doorbell. So the wait is exposed in front of the GPU, not queued behind it.

The chain a layer cannot break is `attention + hc + router` -> the pool's rows -> the combine -> the next layer.
`start_split_multi_native` would only buy overlap with GPU work that does not read those rows, and the hit path is
the only such work; `HitPhase::Launch` already puts it in front of the pool, which is the 52 µs above. Removing the
wait would take conv from 5.03 to 2.46 ms a token (about 400 tok/s), and there is nothing on the GPU to put beside
it; moving the doorbell to a device word only moves the wait.

#### What one miss costs, instruction by instruction

`perf` over the whole engine under the conv bench (`--seed 1`, 475 W), so the shares cover prefill and load too and
say where the pool's cycles go rather than what a window costs: the trellis rows kernel is 85% of the pool's work
(`rows_nt1` 25.7% of every cycle the process spent, `rows_nt<2>` 5.5%, `rows_nt<3>` 1.4%), `prep_avx2` 1.1%, the
activation and output rows moving as `memmove` 3.2%, `wait_ready` 9.1%, and the worker's own claim-and-park time
38.5%. Everything else is under the noise: the quantize of the expert's down input and the per-expert dispatch are
0.5% each.

`exl3_cpu_parity --bench` on this machine (Core Ultra 9 285K, no AVX-512), 3.5 bpw, one thread, one expert:

| tokens | µs per expert | GB/s of weights | marginal µs a token |
|---:|---:|---:|---:|
| 1 | 330.7 | 6.56 | 331 |
| 2 | 393.1 | 5.52 | 62 |
| 3 | 448.0 | 4.84 | 55 |
| 4 | 500.9 | 4.33 | 53 |

The first token costs 331 µs and every further one only 53 to 62, so **83% of a one-token miss is the per-expert
trellis state decode** — the part that does not depend on how many tokens the expert serves: 276 µs shared, 55 µs a
token. A decode window has 2.5 tokens and 1.95 misses a layer, so most of what the pool does is the shared part.

That shared part cannot be made cheaper by a kernel change. `perf stat` over the bench: 196.6 G instructions in 42.3 G
cycles, **4.64 instructions a cycle**, L1 load misses 0.011% of loads, 1.2 M LLC misses across those instructions. The
kernel is issue-bound with no memory stall left to remove, so a wider gather, an aligned window in place of a
`boff`-offset one, one pass over a tile instead of eight, or a copy avoided would buy nothing: none of them is where a
cycle goes. An issue-bound trellis decode can only be cut by issuing fewer instructions per weight, and both routes
are closed — a layout that feeds the madds directly is a different pack, and the same expert bits have to decode to
the same values, so the bytes cannot change; AVX-512, which would halve the instructions per 16 weights, does not
exist on this CPU class. What is left is 2 window loads, a `palignr`/`pshufb` pair and 4 `mullo`/`maddubs`/`madd`
triples per 16 weights per group, 8 groups a tile. That is the format, not waste.

So the miss stays: 645 µs of core time a layer-window (1.95 experts at 330.7) turned into 123 µs of wall time, a 5.2x
speedup where a perfect split of one expert alone is 22 µs. The rest of that gap is the pool's scheduling, which
[the section above](#can-the-pool-wait-be-hidden) shows no ordering can hide.

#### The dequantizer runs beside the GEMMs

The prompt path turns each routed expert's trellis into fp16 before its GEMMs (13 MB of gate/up and 3.3 MB of down a
expert). That transform used to sit on the compute stream between the previous expert's GEMMs and its own, so none of it
was hidden. The dequantized ring is now two batches deep (`DQ = 8`) and the dequantizer runs on its own stream: a
batch's slots are made while the batch before still reads the other half of the ring, the compute stream waits on a
slot's `dq_done` event before that slot's first GEMM, and the dequantizer waits on its `dq_free` event, recorded after
the slot's last GEMM, before writing the slot again — so no launch reads a slot before it is written, or writes one
that is still being read.

`--prefill 16384`, EXL3 3.68, interleaved A/B, six pairs, `--seed 1`: **6,379 6,383 6,384 6,408 6,414 6,411** with the
overlap against **6,223 6,213 6,231 6,253 6,242 6,246** serial — +2.6%, and every pair separates: the slowest overlap
run beats the fastest serial one. Decode is untouched, as a prefill change should leave it: 68.4 against 66.5 ms a conv
window, 65.9 against 64.2 prose, 100.0 against 98.8 struct. Prompt processing is still about a third behind an i-quant
pack's (9,367 and 9,471 in the same session), so the overlap narrows EXL3's own prompt time rather than the format gap.

### Device-planned tail quality

EXL3 3.18 bpw, [wikitext KLD](quality.md#wikitext-kld) gate, 100 chunks, `--t 3`. The device-planned tail moves the
experts that the host-planned path read over PCIe to the CPU, so the GPU and CPU kernels round different experts.
Paired against that path, with the same placement: the device-planned tail has mean KLD 0.09752, top-1 agreement
89.87% and PPL 3.3501. The paired difference (device-planned minus host-planned) is KLD +0.0003 (95% interval -0.0006
to +0.0014) and top-1 +0.12 points (-0.09 to +0.33).

### Kernel parity

Decode parity uses Flash-Next expert geometry and a double-precision reference. Aggregate relative error is
`sum(abs(got - ref)) / sum(abs(ref))`.

| Path | Coverage | Pass condition |
|---|---|---|
| GPU decode | All 11 K values and 7 mixed gate/down pairs | Aggregate relative error < 1e-4 and element relative error < 1e-3. Bit-identical across pass widths and positions. |
| GPU prompt dequantization | EXL3 weights reconstructed to fp16 | Within 0.52 ulp of the double-precision weights. |
| CPU decode | All 11 K values, scalar and AVX2 | Aggregate relative error < 1e-3 and per-row error < 1e-2. AVX2 bit-identical to scalar, and across batch positions. |

There is no AVX-512 kernel: AVX-512 CPUs run the AVX2 one.

### CPU kernel time

One expert (gate, up and down at that K), 4 tokens, one thread, AVX2 on a Ryzen 9 5900X, median of 5 runs
(`exl3_cpu_parity --bench`).

| K | Time per expert (µs) |
|---:|---:|
| 3.0 | 538.0 |
| 3.5 | 547.5 |
| 4.0 | 551.8 |
