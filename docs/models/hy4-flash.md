# Hy4-flash

Tencent's Hy4-flash (`tencent/Hy4-flash`). Runs with the same command as any model: `basalt serve PACK`. What it supports next
to the others: [models](index.md). Rounding and quality: [precision](../precision/hy4-flash.md).

Hy4.1-flash runs on the same architecture: [guide](hy41-flash.md).

## Pack

The pack is `Hy4-flash-NVFP4.basalt` (158.7 GB), built from Tencent's BF16 checkpoint (Tencent Hy License 1.0) with the vision
projector and the DFly2 drafter:

- Routed experts: NVFP4, rounded once from BF16 (83.6 GB).
- Attention, latent, shared-expert, dense-FFN, Engram and indexer projections and the token embedding: Q8_0 of the BF16 values.
- Output head: BF16 in the file; the engine rounds it to Q8_0 as it loads. Norms, hyper-connections, router and biases: F32,
  as stored.
- Engram table: E4M3 codes, one byte per value, rounded once from BF16 (63.4 GB). It stays in the file and is read by row.
- Vision projector (BF16, 1.0 GB) and the drafter (BF16 in the file, 1.7 GB), whole.

Download it from [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt)
(`hf download jesdga/Hy4-flash-Basalt Hy4-flash-NVFP4.basalt --local-dir models`), or build the same file yourself:
[model file](../model-file/hy4-flash.md#hy4-flash-nvfp4-pack). A test pack from AngelSlim's Q4_K_M GGUF converts too
([model file](../model-file/hy4-flash.md#hy4-flash-test-pack)).

### Community hybrid packs

Three deterministic, uncalibrated hybrid packs built directly from Tencent's BF16 checkpoint keep the 25 most sensitive MoE
layers (`L01..08`, `L17..33`) at higher precision than the 16 less sensitive layers (`L09..16`, `L34..41`). All three keep the
same Q8_0 dense weights, E4M3 Engram table (59.0 GiB in the file, not in loaded RAM), BF16 head, vision projector and DFly2
drafter. Precision figures: [precision](../precision/hy4-flash.md#hybrid-k-quant-packs).

| Pack | Sensitive 25L / Other 16L | Disk | RAM loaded (+ ~7.2 GiB GPU) | System RAM |
|---|---|---:|---:|---|
| [25L-Q6_K / 16L-NVFP4](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q6_K-NVFP4-Basalt) | Q6_K / NVFP4 | 169.6 GiB | 100.0 GiB (107.2 tot.) | 192 GB (128 GB tight) |
| [25L-Q5_K / 16L-Q4_K-Q5_K](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q5_K-Q4_K-Basalt) | Q5_K / Q4_K gate+up, Q5_K down | 159.7 GiB | 91.0 GiB (98.2 tot.) | 128 to 192 GB |
| Official [Hy4-flash-NVFP4](https://huggingface.co/jesdga/Hy4-flash-Basalt) | NVFP4 / NVFP4 | 147.8 GiB | 77.8 GiB (85.4 tot.) | 128 GB (96 GB tight) |
| [25L-Q4_K / 16L-Q3_K](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q4_K-Q3_K-Basalt) | Q4_K / Q3_K | 139.7 GiB | 71.0 GiB (78.2 tot.) | 96 GB (64 GB with SSD spill or 2-GPU `--peer-exclusive`) |
| [STQ-Trellis 4.000 bpw (`v2`)](https://huggingface.co/florian862-art/Hy4-flash-STQ-Basalt) | STQ `PAIR1` v8 (per-expert) | 138.6 GiB | 69.6 GiB (79.6 tot.; `split`: 71.2 GiB RAM) | 96 to 128 GB (0 % spill) |

### Community STQ packs

STQ-Trellis (`PAIR1`, `experts.layout` v8) packs quantize each of the 41 × 512 routed experts individually —
Hessian-calibrated trellis coding over Hadamard-rotated tiles with activation-error compensation — directly from
Tencent's BF16 checkpoint. The dense trunk (Q8_0 / BF16), the Engram table (59.01 GiB E4M3, kept in the file and read
by row), the SigLIP2 vision tower and the DFly2 drafter stay as the hybrid packs keep them. Published on
[Hugging Face](https://huggingface.co/florian862-art/Hy4-flash-STQ-Basalt)
([precision](../precision/hy4-flash.md#stq-trellis-pair1-v8-pack)):

| Pack | Routed experts avg bpw | Disk | Active RAM + VRAM | System RAM |
|---|---:|---:|---|---|
| `Hy4-Flash-STQ-4.000bpw-v2.basalt` | 4.000 (69.55 GiB experts) | 138.59 GiB | 79.6 GiB total (`split` 2× 16 GB: 5,945 VRAM slots, 71.2 GiB RAM; `peer`: compact slots) | 96 to 128 GB (0 % disk spill) |

SHA-256: `f0ab6e8d9929df6c2cc9a32eea3d679359deb81abfd7ce0eeed274ddbfd53be8` *(previous `v1` pack archived under Git tag `v1`)*

```sh
hf download florian862-art/Hy4-flash-STQ-Basalt Hy4-Flash-STQ-4.000bpw-v2.basalt --local-dir models
```

Runs on one GPU, two GPUs in `split` mode, or multi-GPU `peer` mode — on `peer`, compact per-expert slots hold each
expert at its own size, and prompt chunks of 64 rows or more run through `StqPeerPrefill` beside the main card
([cards](#cards)):

```sh
bin/basalt serve models/Hy4-Flash-STQ-4.000bpw-v2.basalt
bin/basalt serve models/Hy4-Flash-STQ-4.000bpw-v2.basalt --gpu 0,1 --gpu-mode split
bin/basalt serve models/Hy4-Flash-STQ-4.000bpw-v2.basalt --gpu 0,1 --gpu-mode peer
```

## Architecture

The `hy4flash` architecture (code in `src/models/hy4flash`): 42 layers over four identity hyper-connection streams.

- **Attention:** MLA over one shared latent. A position's cache row is 576 values (the normed 512-value latent and 64 roped
  values); attention has a learnable sink and a sigmoid output gate. 12 sparse layers (0, 1, 5, 9, ..., 41; 32 heads) keep
  every position's row, and an indexer picks the 2,048 positions each row attends: it pools one key per 4 positions and keeps
  the best 511 groups plus the current one. Up to 2,048 positions it keeps them all. Beyond that point, a small difference
  in scores can change which four positions make the cutoff. Verification windows of up to eight rows score each row
  in the same FP32 accumulation order as single-token decoding. The 30 sliding-window layers (64 heads) attend the last
  512 positions.
- **MoE:** layer 0 is a dense FFN; layers 1 to 41 have 512 routed experts (top 16) and one shared expert. The routed experts
  run in a 1,536-wide latent: the layer projects its input down to it and the experts' sum back up, so an expert's three
  matrices are 1,536 x 1,536.
- **Engram:** layers 1, 11, 21 and 31 add rows of a hashed n-gram table, 16 rows of 96 values per token and layer.

## Memory

- **Experts:** the shared expert tier, placed as DeepSeek's ([memory](deepseek41.md#memory)): the main card holds copies of
  the most routed experts, each peer card holds experts of its own, and system RAM holds the rest (the routed experts are
  77.8 GiB), computed there by the CPU. The start line `expert homes of 512 per layer: ...` gives the split. The start places
  experts by the shipped routing profile `data/profiles/hy4flash-42x512.prof`, so the first request after a start finds the
  most routed ones resident. The early layers route more widely and get more of the main card's copies (layers 0 to 3 about
  1.4 times the mean, the quietest 0.73), the same total.
- **Experts beyond RAM:** when RAM cannot take every expert (the start warns `N experts on SSD`), the least routed stay in the
  pack. Decode reads the ones a token routes to into the RAM tier and the CPU computes them there; on a single card with STQ
  layers, ready pinned RAM hits can be staged over PCIe through non-evicting fetch scratch under the adaptive PCIe/CPU split
  while preserving delayed VRAM promotions. A prompt chunk reads its
  file experts through two pinned buffers of 16 blobs straight to the card, one buffer filling while the other's copies run.
  A long prompt rereads them every chunk, so it reads slower than with every expert in RAM.
- **STQ `v8` packs:** each expert keeps its own size in a compact slot — peer cards included, with no widest-blob padding —
  and a prompt whose layers are all STQ stays out of the uniform expert ring: its layers stage or fuse their experts per
  chunk (file experts through the same two 16-blob pinned buffers, overlapped with the resident and RAM experts), and the tier's copies are not copied into a ring.
- **Copies give way by use:** an expert that earns a main card slot takes the one whose expert was looked up least lately (every
  lookup counts, up to 15; the counts halve every 256 tokens and start again with each prompt), the one used longest ago among
  equals. An expert that recurs every few tokens keeps its copy through runs of experts that come once, and the experts of an
  earlier topic do not hold the card through the next one. DeepSeek's slots give way by age alone.
- **Cards:** the main card holds the dense weights (6.76 GiB with the Q8_0 head), the caches and the drafter (0.87 GiB); the other cards
  are peers ([cards](#cards)).
- **Waits:** while a decode layer's expert sum waits for the CPU's and a peer's rows, the main card's memory is idle
  once its own experts are done. It then reads the next layer's attention gate and output products (the head after the last
  layer) into its L2, up to 56 MB, and stops when the rows are in; those products then read L2 instead of memory.
- **Engram table:** read by row from the pack by default (`--ple-io direct`), so it takes no RAM of its own; `--ple-io ram`
  reserves its RAM before the expert tier is sized, then stages the table sequentially into 2 MiB-aligned anonymous memory
  (hugetlb / transparent huge pages via `MADV_HUGEPAGE`, reading unbuffered where supported) and locks it in RAM once the
  experts load, falling back to a read-only file mapping if anonymous allocation fails.
- **Context:** `--max-context` from 1,024 up to 1,048,576, default 8,192. The 12 sparse layers keep a row of every position;
  the window layers' rings do not grow.
- **Host-resident KV (`--kv-resident host`):** keeps the 12 sparse layers' pooled indexer keys and the 30 window rings in VRAM
  while backing the sparse latent KV rows in pinned host NUMA VMM RAM (works on one card, `peer`, and `split`), freeing VRAM
  for expert homes at deep contexts (numeric `N > 0` and `auto` are refused; falls back to VRAM if host NUMA VMM is unavailable).
- **Cache precision** defaults to `--kv fp16`. Choose `--kv fp8` or the experimental `--kv int8` and `--kv nvfp4`
  to compress the sparse rows. The window rings and pooled keys stay in FP16. See the
  [layouts](../precision/hy4-flash.md#attention-caches) and [Hy4.1 quality results](../precision/hy41-flash.md#cache-precision).
  With the pooled indexer keys, a position takes:

  | | Per position | 128K | 256K | 1M |
  | --- | ---: | ---: | ---: | ---: |
  | `--kv fp16` | 14.6 KB | 1.8 GiB | 3.6 GiB | 14.3 GiB |
  | `--kv fp8` | 8.6 KB | 1.1 GiB | 2.1 GiB | 8.4 GiB |
  | `--kv int8` | 9.2 KB | 1.1 GiB | 2.3 GiB | 9.0 GiB |
  | `--kv nvfp4` | 5.8 KB | 0.7 GiB | 1.4 GiB | 5.6 GiB |

- **KV pool:** every conversation backs its caches, and its slot's rings and logits, from each card's KV pool as it grows
  ([continuous batching](../architecture/continuous.md)). The pool holds one conversation of the whole `--max-context`; the
  expert tier gives its copies way to the caches as they grow and takes the room back once idle conversations leave VRAM. A
  prompt whose positions the pool cannot back is refused.
- **VRAM:** `--vram-reserve-mib` and `POST /v1/vram` set what stays free, as for DeepSeek.

## Cards

`gpu` names the cards and `gpu-mode` what they do ([GPUs](../configuration/gpus.md)): `"gpu": "all", "gpu-mode": "peer"` on a
machine with several. The model runs `peer` on up to four cards (the main card and three peers) and `split` on two; `tensor` is
refused with the modes it runs.

- **Peer:** the shared expert tier as DeepSeek's: each peer holds the experts of one block of layers, sized to its free memory (or by
  `gpu-share`), computes them in every decode window and takes its share of each prompt chunk. A peer that would hold nothing is
  refused. An sm_89 peer is taken in a `-DPEER_ADA=ON` build, and an sm_86 or sm_80 peer in a `-DPEER_AMPERE=ON` build ([older peer card](../configuration/gpus.md#an-older-peer-card)). Best for
  asymmetric pairs (such as a 32 GB main card paired with a 16 GB peer) or three to four cards. On STQ `v8` packs the peer holds its
  experts in compact per-expert slots, and prompt chunks of 64 rows or more run `StqPeerPrefill`: the peer computes its own experts
  plus a share of the RAM ones priced by the measured link and compute rates — taking the chunk's activations in FP16 when every
  expert it runs is large enough — and returns their rows beside the main card's.
- **Split:** a two-card layer split: the first card runs embeddings, vision, and layers `0..cut-1`, the second runs layers `cut..41`
  with the output head, sampling, and the DFly2 drafter; each card runs its own expert tier over one shared CPU expert pool and
  its own KV pool, and the slots work across both cards. The automatic cut weights each routed layer by its share of both cards' leftover
  expert VRAM so both cards balance expert hit rates; a cut past layer 25 is refused while drafting (the drafter reads target layers
  25..41 on the second card). STQ `v8` packs run the same split, the cut weighting each layer by its own blob bytes. Best for two
  symmetric smaller Blackwell cards (such as two 16 GB cards), where splitting dense weights, caches, and expert slots raises
  per-layer VRAM residency over `peer`; on a single 32 GB card or strongly asymmetric dual-GPU setups, single-GPU or `peer` remains faster.

## Long prompts

- Chunks are up to 16,384 tokens, halved to fit memory. Inside a chunk the attention runs in steps of 2,048 rows; the window
  layers' rings and the indexer's rows of the last positions take a step's rows 256 at a time, so a slot's rings stay small.
- A prompt of 1,024 tokens or more borrows only the tier slots its buffers and the expert ring need; the ring copies the next
  layer's experts to the card while a layer computes. The slots it leaves keep their experts, and the next turn finds them. A
  shorter prompt keeps the card's slots and puts its buffers beside them; the CPU takes RAM experts of 8 rows or fewer.
- With a peer, each chunk's experts split between the cards: the peer computes its own and the RAM experts its
  link prices lower.
- An STQ `v8` layer runs its VRAM-resident experts of 24 rows or fewer in grouped launches, and stages the rest per
  expert: fused over the compressed blob when small, or dequantized to FP16 for the gate/up product, the clamped SwiGLU
  and the down product when large.
- Dense projections stored as EXL3 mul1 blobs (a hybrid pack's type 224 + k2 tensors, declared in `meta.exl3`) run
  prompts of 32 rows or more as Q8 planes through `prefill::q8`, and smaller calls as a trellis tensor-core product
  ([precision](../precision/hy41-flash.md#dense-exl3-projections-and-the-exl3-routed-expert-prompt-path)).
- On uniform-rate EXL3 layers, card-resident experts of more than 24 pair rows run a grouped block-MXFP8 prompt path
  behind `--exl3-mxfp8-prompt` (default off: they keep the fp16 dequant ring, lossless): a batch of up to 16 experts
  decodes its trellises once to E4M3 weight blocks (a power-of-two scale per 32 values), the Hadamard transforms stay on
  the activations and outputs in fp32, and the gate, up and down products run on the block-scaled FP8 tensor cores. The
  flag changes output: mean KLD +0.01343 +/- 0.00391, top-1 -0.02 +/- 0.15 pp, PPL ratio 1.0008, pp8192 +23 %, pp32768
  -1.1 %, pp131072 -1.3 % (Hy4.1-flash FULL-MUL1 pack, 600 W). Experts of 24 rows or fewer, RAM and peer-staged
  experts, and mixed-rate layers keep the fused or FP16 dequant path.
- The indexer scores every pooled key for every row, so its cost grows with the context. At 1,015,207 tokens with `--kv fp8`
  the prompt read in 486 s (2,090 tok/s, both cards at their default power limits) and a needle at 50 % was found. Needles at
  10, 50 and 90 % of a 253,410-token prompt were found with either cache format.

## Drafting

On when the pack has the DFly2 drafter. One block pass drafts up to 5 tokens and states each one's chance of acceptance, and the
draft policy picks the window by expected tokens per millisecond, as for DeepSeek
(`include/basalt/spec/draft_policy.hpp`). The heads run one draft at a time, each draft's chance before its pass over the
vocabulary's rows, and stop at the first draft no window could hold. `--spec N` caps the window (default 8; 6, the last
accepted token plus the whole block, with `--suffix-draft 0`); `--spec 0` turns it off.

The drafter is five dense MLA layers that read target layers 25, 29, 33, 37 and 41: each attends the positions that target layer's
indexer selected, in that layer's cache, so its cost does not grow with the context. It keeps no cache of its own, and
the target checks every draft: output is plain decoding's ([precision](../precision/hy4-flash.md#drafting)). Its projections
are rounded as they load, the attention's gate and output and the MLP to Q4_0 and the rest to Q8_0. Its drafts pick from the
target's own Q8_0 head through a 2-bit copy of every row (116 MB): the rows near the copy's best are scored exactly, as the
target scores them. DFly can read FP16, FP8, INT8 and NVFP4 sparse rows. The start line:

```
basalt hy4flash: drafter: 5 layers reading target layers 25..41, 0.66 GiB on the GPU (Q8_0 and Q4_0 projections)
```

## Parallel slots

Slots come from the KV pool: one request runs at a time unless `--max-running N` (the server's `max-running`) asks for up to 64
([continuous batching](../architecture/continuous.md)). An idle slot holds
nothing: its rings, logits and drafter are made with its first position and go with its last. The busy slots decode together
in batch windows of 8 rows a slot up to 64 (sized for N at start), the experts of a window asked of the tier once for all its rows, so an expert's weights are
read once for every row that routed to it. A prompt reads alone, the other slots waiting between its chunks (its chunks lend
the expert tier and the CPU pool). With experts in RAM a row's expert can run on the card in a batch and on the CPU alone, so
a request's tokens are not guaranteed the same alone and batched (as DeepSeek's).

## Images

`--vision dynamic` only ([vision](../running.md#vision---vision)). The encoder (a SigLIP2-derived ViT and its projector, 928 MiB)
is staged once in pinned RAM; a request's pictures borrow room on the main card from the expert tier while they are encoded,
and the tier takes it back. A picture is resized (Pillow's bicubic, as transformers' processor) to 4 to 4,096 merged tokens; one
more than 200 times longer than wide is refused. Its rows take three-axis rotary positions, and the Engram rows of picture
positions are masked.

## Chat, thinking and tools

- **Template:** the pack's own Jinja template. Its special tokens carry a suffix (`:opensource` in Tencent's release, another in
  AngelSlim's), which the server reads from the template, so the stop token, thinking tags, tool tags and image tokens follow the
  pack. Token text inside a message stays text.
- **Thinking** with `reasoning_effort` set to `none` renders `no_think` (an empty `<think></think>`). The levels
  `low`, `medium` and `high` render `high`. `max` renders `max`, or `high` on [Hy4.1-flash](hy41-flash.md#chat), whose
  template has no `max`. Both refuse numbers. `chat_template_kwargs.preserve_reasoning` is the template's
  `preserved_thinking`. A thinking budget closes the thinking with `</think>`.
- **Tools:** the model writes
  `<tool_calls><tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call></tool_calls>`. Each value is read by the
  request's schema for that parameter (text where a string is allowed, JSON otherwise); several calls per turn are supported.
  When the request offers no tools, a call stays in the thinking or answer as text.
- **Sampling:** the pack's defaults are temperature 0.9, top_p 1.0 and no top_k; a request's fields win.

## Lossy flags

Off by default. `--route-prior` and `--route-tail-skip` change output, and each is named in one start warning. What they do on
every MoE model: [quality](../precision/quality.md#lossy-routing-flags); what they cost and gain here:
[precision](../precision/hy4-flash.md#lossy-routing-flags). Without them, output still depends on which experts are resident, so a
different tier size can change the text ([precision](../precision/hy4-flash.md#experts-and-placement)).

## Limits

- No video.
- `split` takes two cards; three or four cards use `peer`.
- After a very long prompt the main card holds fewer expert slots, as the caches took their room: 75 of 129 per layer after
  1,015,207 tokens with `--kv fp8`, against 114 to 122 after 253,410. Decode then computes more experts on the CPU.

## Speed

Serve `bench.sh` (the second pass of a server), RTX 5090 at 400 W with an RTX 5060 Ti at 180 W, the published pack:

| | Result |
| --- | --- |
| Decode: conversation, struct, prose | 92.2, 171.5, 83.8 tok/s |
| Prompt read | 3,454 tok/s |

### STQ `4.000 bpw` pack

Production `v2` (`Hy4-Flash-STQ-4.000bpw-v2.basalt`, SHA-256 `f0ab6e8d…`, 2× RTX 5070 Ti 16 GB `split`, `--kv fp16`, DFly2 on,
5,945 VRAM slots, 71.2 GiB RAM, 0% disk spill): `pp8192` 1,441 tok/s, `pp16384` 1,801 tok/s, decode `conv` 52.0 / `struct`
95.9 / `prose` 51.9 tok/s (DFly2 acceptance 73.5% / 98.2% / 59.8%); 100-chunk wikitext gate (`hy4flash-bf16-base.kld`, `--kv
fp16`): mean KLD 0.1601 (median 0.0220), top-1 87.82%, PPL 19.83 (BF16 18.42).

Archived `v1` (`Hy4-Flash-STQ-4.000bpw-FullLDLQ.basalt`, SHA-256 `661502de…`, Git tag `v1`) placement comparison across modes
(`basalt-bench -p 8192 -t conv,struct,prose --seed 1 --kv fp8 --max-context 16384`, DFly2 on, 2× RTX 5070 Ti 16 GB at 300 W):

| Mode | VRAM slots (GPU 0 + peer) | RAM tier | `pp8192` | `conv` | `struct` | `prose` |
|---|---:|---:|---:|---:|---:|---:|
| Single GPU | 1,476 | 71.2 GiB | 1,431.1 tok/s | 33.9 tok/s | 52.0 tok/s | 33.3 tok/s |
| 2-GPU `split` | 5,945 | 71.2 GiB | 1,464.7 tok/s | **59.5 tok/s** | **115.3 tok/s** | **61.1 tok/s** |
| 2-GPU `peer` | 5,740 (1,476 + 4,264) | 56.8 GiB | **1,518.0 tok/s** | 43.0 tok/s | 59.8 tok/s | 44.2 tok/s |

Archived `v1` wikitext gate (`--kv fp8`): 100 chunks (`split`) mean KLD 0.1741 (median 0.0241), top-1 87.05%, PPL 19.66 (BF16
18.42); 20 chunks (`peer`) mean KLD 0.1830 (median 0.0228), top-1 88.10%, PPL 19.38 (BF16 17.60); verified with `--vision
dynamic`, continuous batching (`--max-running 2`), and a long-context needle pass
([precision](../precision/hy4-flash.md#stq-trellis-pair1-v8-pack)).
