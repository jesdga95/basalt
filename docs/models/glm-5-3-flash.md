# GLM-5.3-Flash

Architecture id `glm5next`, file architecture `glm5-next`. One `.basalt` file: 45 model blocks and the pack's
next-n drafter as the last one, KDA (linear attention) blocks with sparse-MLA blocks between them, 288 routed
experts a layer with one shared expert, and mHC hyper-connections over four streams. What it supports next to
the others: [models](index.md).

## Pack

No published pack. Packs are converted from Unsloth's GGUFs with

```sh
python3 tools/convert/convert.py --gguf GLM-5.3-Flash-UD-IQ1_S-00001-of-0000N.gguf --out GLM5.3-Flash-UD-IQ1_S.basalt
```

(the shards after the first are found by name, the architecture is read from the GGUF, and the next-n block is
kept as the last block). The quantisations this page's numbers come from are UD-IQ1_S, 93,332,244,714 bytes for
the whole file, and UD-IQ2_XXS. A tiny runnable pack for the tests - 28 MiB, four blocks of hidden 256, its
routed experts IQ2_XXS over IQ3_XXS down:

```sh
python3 tools/convert/glm5next_tiny_pack.py
```

A pack keeps the source GGUF's `general.architecture`, `glm5-next`, and that is the name `basalt-bench` looks a
model's own fixtures up by: they live in `data/bench/glm5-next`, not under the build id.

Geometry: hidden 4,096; vocab 154,880; 288 experts a layer, 8 routed plus one shared 2,048 wide; indexer 32
cells of 128 over pools of 4, top-2,048; mHC 4 streams, 20 Sinkhorn steps; SwiGLU clamp 10; the first three
blocks dense. The dense part is 1,282 tensors and 5.88 GiB (the load line's 6,021 MiB), and stays on the
card; the routed experts are 78.0 GiB (about 6 MiB each) and live in RAM, with the card holding copies of
26 of the 288 a layer by default (7.04 GiB).

## Drafting

`--spec` is not raised for this model: it stays at 0, so the pack's next-n block (`blk.45`) drafts only when
asked, as `--spec 5`. It reads the model's own indexer cells and its
own latents, and its experts get a tier of their own; a card that cannot compute them warns at load and runs
every token as a full forward rather than failing the start. `--batch` takes one slot: there is no batch window,
and the KDA state and conv window belong to one sequence, so a start asking for more is refused.

Drafting does not pay while the routed experts live in CPU RAM. With a `Q4_K_M` pack on an RTX 5090 at 475 W,
`--spec 0` gives 13.4 / 15.0 tok/s on the `conv` / `prose` fixtures, `--spec 2` 13.3 / 14.2 and `--spec 5`
13.3 / 14.4 - the next-n block's row costs more than the token it predicts.

## Memory and the expert tier

The tier is the model's, not a variant: experts are homed in RAM when RAM takes them all, and the main card
fills the rest of its free memory with copies (`expert homes of 288 per layer: main card 0, ... RAM 288`,
`VRAM expert tier 7.04 GiB, 26 of 288 experts per layer`). A decode window's routed experts are then split
between the card's grouped kernels and the CPU pool, and the line `TIER final: N lookups: A% VRAM, B% bus copy, C%
CPU` says how it went. `ModelSession::expert_counts()` also reports the per-request VRAM, peer/PCIe, and CPU
routed-expert counts when a request finishes.

A prompt chunk (a window of more than eight tokens) does not go through the tier's lookups: its pairs are grouped by
expert, each expert is staged on the card once and multiplied over all of its rows through the MMQ products
(`prompt_moe.hpp`), so every prompt row is a card row whatever the tier's placement. A prompt of 1,024 tokens or more
reads its experts through a ring of two layer slots, the next layer's copied while this one multiplies; the room for
the ring and an 8,192-token chunk is lent from the tier's copies and taken back when the prompt ends (`VRAM expert
tier lends ...`, then `takes back ...`). The window reads its sparse attention 64 rows at a time and its KDA
recurrence 256 tokens a launch, each row's arithmetic the same as a launch of its own.

**The two paths are not the same numbers, and the tier's choice between them is not a function of the input.**
The card multiplies a `q8_1` activation quantized on the device; the pool multiplies the activation
`kernels::cpu::native_quant_act` makes on the host. Each sits a few `1e-3` from the float reference, in its own
direction ([`tests/kernels/native_expert_parity.cpp`](../../tests/kernels/native_expert_parity.cpp)), and the
model's own pass test measures the consequence at the logits: **0.4% at the first token, 2.5% two positions
in**, against a card capped at `--diag-tier-vram n_used` so that the pool computes the rest
([`tests/models/glm5next/forward_test.cpp`](../../tests/models/glm5next/forward_test.cpp)). Which path an
expert takes follows which expert holds one of the card's slots, and the tier exchanges slots as it goes, so a
greedy run is not reproducible: two runs of one 128-token command parted at pick 6, with `TIER final` reading
26.9%/14.7%/58.4% in one and 33.6%/14.7%/51.7% in the other.

Pin it when the number has to be read across runs:

- `--diag-tier-vram 8` (the pack's `n_used`, which is also the floor the tier enforces: fewer is refused)
  leaves exactly a token's worth of slots, so nothing is left for the clock to decide. Measured deterministic,
  128 picks of 128 the same, and 71.8% of the lookups still go to the CPU: the cap removes the slack, not the
  pool.
- `--diag-tier-frozen` exchanges nothing after the start (`9.3% VRAM, 0.0% bus copy, 90.7% CPU; promoted 0`).
  Measured deterministic too.

The same holds for every tiered model; GLM only shows it more plainly because its experts are quantized so hard.

Within one process a pin fixes only the *starting* placement - the tier keeps adapting as it goes - so it is not
enough for comparing two requests inside a run. Measured with the cap on: two prefills of one 512-token chunk in
the same process differ at 162 of the 255 scored rows by more than 0.01 nats (worst 1.23), while their means
agree to 0.01 nats; the aggregate is stable and the individual row is not. Two separate processes with either
pin agree pick for pick, which is why every number in this page is quoted with one of them.

## Two cards

`--gpu 0,1 --gpu-mode peer` deals a second card a block of layers' expert homes, in the shared tier the other
mixture-of-experts models use ([several GPUs](../configuration/gpus.md)). The start adds `peer GPU 1: 2205 experts` -
the peer's CUDA ordinal, which is 1 inside the narrowed view however `nvidia-smi` numbers that card and whatever
order the two were given in - and reads `expert homes of 288 per layer: main card A, second card B, RAM C, file D`;
`TIER final` gains a `B% second card` term between VRAM and bus copy.

The peer computes its experts with the card's own grouped kernels, over a `q8_1` copy of the same block activations
the card quantizes on the device, so its rows are card rows rather than pool rows: the difference between the two
paths above is card-versus-pool, not one card versus another. Its share of a block goes out before the lookup, so the
peer works while the main card's launches and the pool's rows are in flight, and its rows land in the same pinned
block the pool writes into: `cudaDeviceCanAccessPeer` is 0 between consumer cards (checked on a GeForce RTX 4070 Ti
SUPER and a 5080, both ways), so every row a peer computes comes home over the host. In a prompt chunk the peer takes
its own experts and, priced against its link, a share of the RAM ones, through the prompt share the other expert
models use (`prefill::PeerShare`); its rows join the main card's before the weighted sum.

An sm_89 (Ada) card is accepted as the peer of a `-DPEER_ADA=ON` build ([an older peer
card](../configuration/gpus.md#an-older-peer-card)); the tier's kernels this path uses are among those it compiles for
sm_89. The drafter's tier stays on the main card whatever the cards: a draft is one row, and its block would compete
with 45 model layers for the peer's slots.

Peer speed, measured against the RTX 5080 alone with a GeForce RTX 4070 Ti SUPER as its peer - IQ1_S pack,
`--max-context 4096 --max-new 128 --diag-tier-frozen`, one 6-token prompt: 128 tokens in **8,288 ms** against
**7,369 ms** with the peer, 15.4 against **17.4 tok/s (+12.5%)**, and those five prompt rows in 323 against 295 ms.
The peer took `peer GPU 1: 2205 experts`: 49 of the 288 a layer across layers 0-44, 12.9 GiB of its 16 GiB at the
default `--peer-reserve-mib 600`. `TIER final` read `10.4% VRAM, 0.0% second card, 89.6% CPU` on one card and
`10.6% VRAM, 15.5% second card, 73.8% CPU` with it - the 6,977 lookups the peer took are the ones the pool gave up,
and the pool is the bottleneck path, so the move pays almost as much as it costs: two thirds of the ideal gain. The
shortfall is the per-block handshake - the activation copy into pinned memory and the `arm`/`raise`/`run_fetched`/
`finish` launches that go with it - and not the host's wait for the writers: the block's sum now queues behind a word
the host raises once those rows land (`core::JoinWord`), which is all that wait could be hidden behind while the pass
runs one stream and one block per window.

Pin the tier when a number has to read across runs; the arms never agree pick for pick, because a peer takes homes
the main card or RAM would otherwise have had:

```
bin/basalt --model GLM5.3-Flash-UD-IQ1_S.basalt --gpu 0              --diag-tier-frozen ...
bin/basalt --model GLM5.3-Flash-UD-IQ1_S.basalt --gpu 0,1 --gpu-mode peer --diag-tier-frozen ...
```

Both arms name the main card first. Where the Blackwell card is not ordinal 0, its ordinal goes first: `--gpu 1`
alone and `--gpu 1,0 --gpu-mode peer` reach the same two arms on such a machine.

`--diag-tier-vram` is the other pin, but it caps the main card's slots only: it leaves the deal of the peer's homes
alone, so use `--diag-tier-frozen` across a peer comparison. It is also a different regime, because frozen switches
off the promotions - and with them the peer's scratch slots, where it computes experts it does not hold. On live
promotions the peer does far more than the frozen run's 15.5%: over the 20 chunks of the
[perplexity gate](#parity), with the main card capped at 8 copies a layer, `TIER final` read
`2691066 lookups: 20.9% VRAM, 0.0% second card, 12.2% bus copy, 66.9% CPU` on one card against
`2691027: 8.2% VRAM, 51.6% second card, 8.1% bus copy, 32.1% CPU` with it. Wall time 586.5 s against **422.4 s**:
the 256-token prompts 8,325 against 5,259 ms a chunk, the scored decode 20,999 against 15,858. Perplexity did not
move (Parity), which is what makes the offload worth having; whether the cap flatters the peer is measured below.

**Nothing pinned, which is what a user runs, the peer is worth about the gate's 28% and far more than the frozen
run's 12.5%.** `bin/basalt-bench -t conv,prose --seed 7` over two 1,200-token fixtures, one process per measurement,
arms alternated one card, peer, peer, one card, both at the engine's defaults (`--max-context 8192`, no tier flag):

| fixture | one card | peer | | ms a window |
| --- | ---: | ---: | ---: | ---: |
| tg conv | 15.22 (15.20, 15.25) | **20.11** (20.07, 20.15) | +32.1% | 65.7 → 49.7 |
| tg prose | 16.78 (16.67, 16.90) | **23.16** (22.85, 23.47) | +38.0% | 59.6 → 43.2 |

`TIER final` reads `46.9% VRAM, 0.0% second card, 18.1% bus copy, 35.0% CPU` on one card against
`24.9% VRAM, 48.3% second card, 10.0% bus copy, 16.8% CPU` with it, the peer taking `peer GPU 1: 2430 experts` -
54 of the 288 a layer over layers 0-44 - and the RAM tier down from 78.0 to 63.4 GiB. tok/s and passes a second are
the same figure in these rows: `--spec` is 0 for this arch (Drafting), so a window is one row.

The pinned arm, `--diag-tier-vram 8`, reads the same way in the same alternating order: conv 12.53 (12.51, 12.55)
against **16.72** (16.71, 16.73) and prose 13.21 (13.19, 13.23) against **19.74** (19.72, 19.76), +33.5% and +49.4%.
Two processes of one pinned arm land 0.3% apart and their `TIER final` lines come out byte-identical - the cap makes
the whole trajectory repeatable, as the section above claims - and that 0.3% is the floor these deltas clear by two
orders of magnitude. So the cap is not what makes the peer look good: conv gains 33.5% capped against 32.1%
unpinned. It reads larger on prose only because the cap costs the one-card run 18-21% - conv falls from 15.22 to
12.53, since the cap keeps 8 of the 288 a layer on the card where the default tier keeps 26 (`TIER final` 19.4%
against 46.9% VRAM on one card) - and a lower base makes a gain look larger. At the default tier the placement does
move between processes (46.9% against 48.0% of the lookups on the card) while the throughput does not, by the same
0.3%.

## Parity

- Against the original checkpoint, tensor by tensor: every F32 tensor of all 46 blocks (norms, conv taps,
  biases, `A_log`, `dt_bias`, router and indexer weights, mHC bases and scales) at 0.0000% relative rms, none
  unmapped - the checkpoint's tensors read over HTTP, each against the pack's stored row.
  `tools/convert/verify_pack.py` reports
  1412 of 1412 tensors equal to the source GGUF for IQ2_XXS. Outside the routed experts the pack is
  byte-identical to the GGUF it came from.
- The routed experts carry the loss: against the checkpoint's FP8 weights times `weight_scale_inv`, the gate/up
  rows of the IQ1_S pack differ by 48.8% relative rms (correlation 0.891) and the IQ2_XXS pack by 34.5%
  (0.943); the shared expert, IQ3_XXS down, 18.8% (0.983).
- Every kernel against a double-precision CPU reference on the model's own geometry, in
  [`tests/models/glm5next/kernels/`](../../tests/models/glm5next/kernels): the KDA recurrence and its front and
  output norm, the key pooling, the indexer's scores and selection, the sparse-MLA read, the cell expansion. The
  engine against the checkpoint's own forward pass over the tiny pack, teacher-forced on the ids the reference
  itself fed: the prefill row's logits at cosine 0.9998 with the same top-5, so KDA, the indexer, the MoE, mHC and
  the head are right across a window
  ([`tests/models/glm5next/forward_test.cpp`](../../tests/models/glm5next/forward_test.cpp)).
- Engine against **llama.cpp over the same IQ1_S bytes** - two engines, one set of weights, so this measures
  Basalt's decode path and not the quantisation. `tools/ppl_gate.py`, 20 chunks of wikitext-2, 255 scored rows
  each, the tier pinned (`--diag-tier-vram 8`), the drafter off the scored rows:

  | | PPL | KLD mean (median, p99) | top-1 vs the base |
  | --- | --- | --- | --- |
  | llama.cpp's own rows (the base file) | 5.5144 ± 0.1813 | - | - |
  | Basalt, IQ1_S pack | **5.5217 ± 0.1821** | 0.0447 (0.0179, 0.378) | 91.84% |
  | Basalt, IQ1_S pack, peer on an RTX 4070 Ti SUPER | 5.5328 ± 0.1827 | 0.0464 (0.0198, 0.3688) | 91.57% |

  A perplexity 0.13% off llama.cpp's, and per chunk between ×0.94 and ×1.04 with no trend: the decode path
  reproduces the other engine's distribution over the same weights. The 91.84% is agreement between two
  engines, not accuracy - llama.cpp's own top-1 against the corpus token is 60.06% on these rows. How far the
  pack sits from the original model is a separate measurement against a BF16 base: [against the BF16
  reference](#against-the-bf16-reference).

  The peer row is the gate's control for *where* an expert gets computed: the second card took 51.6% of the main
  tier's 2.69M lookups ([two cards](#two-cards)) and perplexity stayed inside the noise of the tier itself. Two
  one-card runs of these rows - a fresh process, same arguments - agree on 92.55% of chunk 0's picks and differ by
  0.137 nats a row on average; the peer arm against the one-card arm agrees on 94.90% and differs by 0.110. A row
  the peer computed is a grouped card kernel over a q8_1 activation where the pool's is fp32 CPU arithmetic, so a
  small per-row difference is the expected result; a row wired to the wrong expert or summed without the SwiGLU clamp
  is what would move perplexity by a multiple, and it does not.
  Reproduce it with
  `python3 tools/ppl_gate.py --model GLM5.3-Flash-UD-IQ1_S.basalt --base <llama.cpp's .kld> --out <dir> --architecture other --chunks 20`
  and the engine's own flags after it, which the gate hands to the engine: `--gpu 0 --vram-reserve-mib 512
  --diag-tier-vram 8` for the run above. Name the card even when one is enough: the gate puts the model on
  `--gpu 0,1 --gpu-mode peer` by itself when it sees two cards. The rows above give the gate the main card on its own
  for the first Basalt arm, and that card first with `--gpu-mode peer` for the peer arm, both with
  `--vram-reserve-mib 512`.

## Against the BF16 reference

The reference is the model in BF16: unsloth's BF16 GGUF (14 shards, 597.6 GiB) scored by `llama-perplexity` over 100
chunks of wikitext-2, `glm5-bf16-base.kld` ([Hugging Face](https://huggingface.co/yomgui1/GLM-5.3-Flash-Basalt),
sha256 `374d93d6e2719f2de50cfb0076d2c040f9039f1ad6fb0e029cf8bc073f98de48`). Its perplexity is 3.2276, and 3.2260 over
the 25,500 rows the gate scores: `tools/ppl_gate.py --base-stats` reading the file on its own, which is the figure the
engine's own base column reproduces.

| Pack | PPL | KLD mean | KLD median | KLD p99 | Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| UD-IQ1_S (100 chunks, base 3.2260) | 6.3141 ± 0.0958 | 0.75052 | 0.26630 | 6.0599 | 69.35% |
| Q4_K_M (20 chunks, base 2.2714) | 2.3693 ± 0.0609 | 0.08056 | 0.00806 | 1.1767 | 92.75% |
| NVFP4 (`nvidia/GLM-5.3-Flash-NVFP4`, 20 chunks, base 2.2714) | 2.4069 ± 0.0618 | 0.10742 | 0.01206 | 1.4997 | 91.49% |

An NVFP4 pack (170.1 GiB, 159.5 GiB routed experts) can be built from `nvidia/GLM-5.3-Flash-NVFP4` against any existing
`glm5next` base pack with:

```sh
python3 tools/convert/convert.py --sections-from BASE.basalt --checkpoint NVFP4_DIR --out GLM-5.3-Flash-NVFP4.basalt
```

`basalt-bench` on `GLM-5.3-Flash-NVFP4.basalt` (RTX 5090 32 GB at 475 W, `-p 16384 -t conv,struct,prose -r 1 --seed 7`):

| test | before | now | ms a window | passes a second |
| --- | ---: | ---: | ---: | ---: |
| pp16384 | 24 | 23 | - | - |
| tg conv | 14.9 | 16.6 | 60.2 | 16.6 |
| tg struct | 14.1 | 16.8 | 59.5 | 16.8 |
| tg prose | 16.9 | 19.0 | 52.6 | 19.0 |

`before` is the branch point. The pp16384 row runs last in that set, with three decode fixtures behind it; measured alone
on an idle card the same stage is 25.2 t/s here against 24.3 at the branch point (15055 tokens, 598.5 s against 619.7 s),
so prefill did not regress - the 23 is the state the full set leaves the card in, not the code.

Decode is host-bound on this pack. A token is 58.1 ms of wall time (400 tokens, 17.2 tok/s); nsys traces the same 400 at
59.1 ms/token, 17.9 ms of it kernels over 2,019 launches, and the rest is waiting: 14.8 ms in `cudaEventSynchronize` (123
calls), 10.6 ms in `cudaStreamSynchronize` (43), 5.1 ms of launch calls, 2.5 ms of copies. The branch took those 400
tokens from 64.3 ms/token to 58.1 by issuing one copy and one 4-byte memset per expert promotion instead of one of each per
1 MB piece, and by moving the indexer key's LayerNorm on-device. Placement is unchanged: instrumented traces of every
claim and every apply are byte-identical before and after on this pack at 100, 200 and 400 tokens and on Hy4-flash at 60,
so the packs see the same experts in the same order.

Those waits are not API overhead left on the table. A token promotes 1.53 GiB, the bus sustains 18.6 GB/s, so the copies
themselves are most of it and the `eventSync`/`streamSync` time is the host blocked behind them; collapsing the waits does
not shorten a transfer. Capping the merged copy does not pay either, even though a long transfer holds up the small copies
queued behind it: at 4 MB per transfer placement moved to 46.2% VRAM and 36.3% CPU from 53.2 and
30.3 and decode cost 0.7 ms a token (23.89-24.19 s against 23.23 s per 400 tokens), so a 12.58 MB expert still goes in
one transfer.

The 30.3% the CPU pool serves is the tier's second link, not a leak. The card holds 39 of each layer's 288 experts, 14% of
them and 53.2% of the lookups, as copies of the RAM tier, so 47% of lookups miss it; `bus_count` hands half of those
misses to the link and half to the pool, and the copies the per-token claim cap refuses (31 a token) fall to the pool too,
so the pool sits near twice the bus's 16.5%. The pool is exposed but small. Its 108 experts a token are about 50 ms of
core time, 3.4 ms of wall at the 15 workers the start picks, and the sweep agrees: 4 workers cost 9.3 ms a token, 23 do
not help, and 31 - more workers than the machine's 24 cores - cost 27. Re-splitting does not pay either: two thirds to
the pool is 9% slower, and a third through a fifth is 2-3% faster only while the claim cap refuses two to three times as
many copies (6,422 to 17,319 over a 200-token request).

An nsys trace of the same 400 tokens puts the token on the host's memory rather than on the card. The GPU is busy 24% of
the window and the link 75%; what moves is 2.96 GB a token - 1.36 GB read from the RAM tier for the CPU's 30%, 1.6 GB
over the link for the fetched and promoted experts - in 58 ms, about 51 GB/s of host memory, which the pool's reads and
the DMA both draw on. That shared ceiling is why re-splitting the two tiers is flat: the bytes only move between them.
The card stalls where a block waits for a tier: 16.5 ms a token in `cudaEventSynchronize`, every promotion of a layer
landed before a lookup that reads about 3% of them, and about 28 ms in the pool's `finish_cpu`. Those waits buy the
placement that keeps the CPU's share at 30%, and the ways around them measured worse or unstable: landing a promotion
only at the lookup that reads it, 24.08 s per 400 tokens; starting promotions before the sum's gap, 24.27 s; a per-token
claim cap of 256, 24.26-25.08 s; against 23.28 s here. A version that skipped the wait whenever the copy happened to have
landed read 21.8-22.5 s, but its placement, and so its sampled tokens, moved from run to run, so it is not taken.

Fusing the RMS norm with the q8_1 quantization behind it is exact and still not worth it: the fused kernels wrote the
two-call path's bytes, fp16 scales and sums included and with the reference kernel's fast-math division, but the barrier
and the re-read of the row inside the norm cost 0.9 ms a token more than the separate quantization launch they removed
(23.26-23.31 s against 22.94 s per 400 tokens). The kernels and their parity sections are gone rather than left unwired;
`row_norm_parity` keeps the check the norm that stayed needs, that the device LayerNorm is the host loop's bits.

`kda_attention` quantized `normed` once for six projections and handed the shared block to all of them, but two of those
products quantize their own inputs in between, so `ssm_g_a` and `ssm_beta` read another activation's blocks. Running all
six readers first fixes that. It changes the sampled tokens, and the corrected routing puts 0.6 points more lookups on the
CPU tier (54.0 to 53.2% VRAM, 29.7 to 30.3% CPU at the same 141,914 lookups, 45,543 to 46,047 promotions): that is the
0.7 ms a token between the stale-block path's 57.4 ms and the 58.1 ms here, and it is kept.

T 1, 100 chunks, the tier pinned (`--diag-tier-vram 8`: a token's worth of slots on the card, 8 of the 288 experts a
layer in 2.17 GiB, the whole 78.0 GiB pool in RAM), 18.5 tokens/s on an RTX 5080 at `--gpu 0 --vram-reserve-mib 512`,
`TIER final` reading 20.5% VRAM, 12.1% bus copy and 67.4% CPU. It is the largest gap of any pack in the
[gate](../precision/quality.md): 0.671 nats a row over the base, where the published packs sit at 0.003 (Inkling 2 Mini's
NVFP4), 0.020 (Flash-Next's Q8_0), 0.209 (Hy4-flash) and 0.278 (DeepSeek-V4.1-Flash). IQ1_S is the most aggressive
quantisation on that table, and the number agrees with the tensor audit above, where the gate/up rows of the same pack's
experts sit 48.8% relative rms from the FP8 source at correlation 0.891.

The gap is quantisation, not state carried between requests, and these rows separate the two signatures. Excess nll over
the base is flat across the scored window: +0.639 at positions 256-287, +0.724 at 288-319, +0.668 at 480-511. Carried
state is worst at the first scored row and decays, and it does not appear. Per-chunk KL runs against the base's own
confidence instead of against the chunk index, r = -0.72 against the base's nll: ×1.15 on chunk 43, where the base itself
sits at nll 1.765, and ×4.93 on chunk 8, where the base sits at 0.617. KL weights the base's high-probability region, so
a lossy expert layer shows up largest exactly where the base is sure.

Reproduce it with
`python3 tools/ppl_gate.py --model GLM5.3-Flash-UD-IQ1_S.basalt --base glm5-bf16-base.kld --out <dir> --architecture other --chunks 100`
and the engine's own flags after it, `--gpu 0 --vram-reserve-mib 512 --diag-tier-vram 8`. Over the first 20 chunks these
same rows give PPL 5.5217, the perplexity the pack scores against the llama.cpp IQ1_S base above: a pack's own nll does
not depend on which base it is read against, so the two runs reproduce to the last digit.

## Not measured

`gpu-mode split`; idle sleep and wake; `--kv` alternatives; pictures; prompt skip. `--logprobs` with
`K` is refused: the session reads a window's rows for the perplexity gate (`copy_logits`) but does not
implement `row_logprobs`, so a request asking for `K` gets "this model keeps no logits".
