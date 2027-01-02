# DeepSeek-V4.1-Flash

Runs with the same command as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md). Rounding and
quality: [precision](../precision/deepseek41.md).

## Pack

The 1214 pack on [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt) is `DeepSeek-V4.1-Flash-1214-UD-IQ1_M`
(about 260 GB), with the DSpark drafter and vision. [Unsloth's 1214 GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) convert from the first shard with
the others beside it. For UD-IQ1_M, keep all five shards, including the metadata-only first shard and the Engram table
in the last. The GGUF has the DSpark settings but no drafter weights. To include drafting and vision:

```sh
python3 tools/convert/convert.py --gguf UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf \
    --dspark DeepSeek-V4.1-Flash-1214 --mmproj mmproj-BF16.gguf --out DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt
```

Use Unsloth's projector and the [matching DeepSeek release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
for the drafter. The directory needs only `config.json`, `model.safetensors.index.json`, `tokenizer.json`,
`tokenizer_config.json` and the shards containing `mtp.*` (44 to 46 of 48). Omit `--dspark` for plain decode or
`--mmproj` for text only. A standalone drafter GGUF also works with [`--dspark`](../model-file/deepseek.md#deepseek-pack).

1017 packs on [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt), built from Unsloth's GGUFs:
`DeepSeek-V4.1-Flash-1017-UD-IQ1_M` (about 260 GB) and `-UD-IQ2_XXS` (about 285 GB, closer to BF16, slower when experts spill to disk). Its layout and the DSpark section: [model file](../model-file/deepseek.md#deepseek-pack).

Unsloth's `-UD-Q2_K_XL` (about 343 GB, MXFP4 and IQ3_S down experts, a Q5_K Engram table) has no published pack; it converts
from the GGUF and is the closest to BF16 ([precision](../precision/deepseek41.md#against-the-bf16-reference)):

```sh
python3 tools/convert/convert.py --gguf DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL-00001-of-00007.gguf --dspark DRAFTER.gguf \
    --out DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL.basalt
```

An NVFP4 pack, `DeepSeek-V4.1-Flash-1017-NVFP4` (about 428 GB, made from NVIDIA's NVFP4 checkpoint), loads too: NVFP4
routed experts, the FP8 projections as Q8_0, the MXFP4 Engram table (a UD set's Engram may be IQ4_NL, Q2_0, Q4_K,
Q5_K, Q6_K, MXFP4 or MXFP8). It is meant for
machines whose RAM holds most of its experts (about 320 GB or more); with less, most experts are read from the SSD and decode
is slow (2.8 tok/s with 172.8 GiB of experts on the SSD, 121 GiB of RAM, 400 W + 180 W).

A native pack is built from DeepSeek's release itself (`deepseek-ai/DeepSeek-V4.1-Flash-1214` or `-1017`, about 476 GiB):
MXFP4 routed experts bit for bit, the FP8 projections as MXFP8 with their own codes and scales, the FP8 Engram table, the
BF16 embedding and head, and the release's drafter and vision tower ([how](../model-file/deepseek.md#deepseek-native-pack)):

```sh
python3 tools/convert/convert.py --checkpoint DeepSeek-V4.1-Flash-1214 --stream-shards --out DeepSeek-V4.1-Flash-1214.basalt
```

### Dense EXL3 (mul1) packs

A dense EXL3 (mul1) pack stores the attention projections (`attn_kv`, `attn_q_a`, `attn_q_b`, `attn_output_b` and the
eight `attn_output_a.slice.0..7.weight` tensors), the three shared-expert matrices (`ffn_gate_shexp.weight`,
`ffn_up_shexp.weight`, `ffn_down_shexp.weight`) and `output.weight` as EXL3 mul1 tensors (type 224+k2, k2 12 or 16).
Each tensor is one blob: output-major trellis tiles followed by fp16 `suh` (inputs) and `svh` (outputs). The pack's
`meta.exl3` must carry `format` `exl3 dense mul1 v1`, `codebook` `mul1`, `tile_order` `output_major`, `mult`
`83dcd12d` and `hadamard` 128; the geometry's `embedding_length` must be 5120, every layer must carry the seven
common projections and the eight output-a slices (a single dense EXL3 `attn_output_a.weight` is refused), and
`output.weight` must be dense EXL3. Decode and windows decode each blob on the mul1 tensor cores (`dense_mul1_gemm`,
with `ld_x` and `ld_y` row strides for the grouped attention output), prompt chunks dequantize it once to Q8 planes
(`dense_mul1_to_q8`) and run the `prefill::q8` INT8 gemm, and the output head and the DSpark drafter's head run
`dense_mul1_gemm` over fp32 rows. The prompt output projection is one segmented Q8 gemm over the eight
`attn_output_a` slices: the slice planes are dequantized once per layer per chunk and each segment reads its
activation columns through `act_col0`. The dense `attn_kv` decode product on the priority branch stream uses its
own scratch (a spec-decode scratch race fix, no numeric change on the serial path), and the prompt scratch is
counted in `Dims::dense_q8_bytes`.

### Community STQ packs

STQ-Trellis (`PAIR1`, `experts.layout` v8) packs use Hadamard-rotated trellis coding and per-expert mixed-bitrate allocation (1.50 to 4.00 bpw) to reduce loaded RAM + VRAM footprint while keeping KLD low (see measured WikiText-2 KLD and sizes in [precision](../precision/deepseek41.md#1214-stq-packs)). PAIR1 experts may use a 16-bit codeword window (`192..212`, plus appended sub-24 rates `213..216`), an 18-bit window at rates 44..64 (`217..227`), or both per expert in a `16+18` pack; all three forms decode bit-exactly on GPU and CPU.

**1214 checkpoint packs** — directly quantized from `deepseek-ai/DeepSeek-V4.1-Flash-1214`, keeping the native `MXFP8/BF16` trunk, `BF16` vision projector, `Q8_0` DSpark drafter and a `Q6_K` Engram table (`150.2 GiB`, streamed directly from NVMe with `--ple-io direct`, `0 GiB` RAM). Published on [Hugging Face](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt) ([precision](../precision/deepseek41.md#1214-stq-packs)):

| Pack | Routed experts avg bpw | Disk *(incl. `150.2 GiB` Engram)* | Loaded (RAM + VRAM) | Target system RAM |
|---|---:|---:|---:|---|
| `DeepSeek-V4.1-Flash-1214-STQ-3.250bpw.basalt` | 3.25 | 374.4 GiB | ~217 GiB | 256 GB+ / multi-GPU |
| `DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt` | 2.75 | 342.8 GiB | ~185 GiB | 192 to 256 GB |
| `DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt` | 2.25 | 311.1 GiB | ~154 GiB | 192 GB |
| `DeepSeek-V4.1-Flash-1214-STQ-1.750bpw.basalt` | 1.75 | 279.5 GiB | 122.1 GiB | 128 to 192 GB (Linux) |

**1017 checkpoint packs** — Q8_0 trunk, Q6_K output head, Q5_K Engram table (read from disk), Q8_0 DSpark drafter and vision projector. Published on [Hugging Face](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt) ([precision](../precision/deepseek41.md#against-the-bf16-reference)):

| Pack | Routed experts avg bpw | Disk | Loaded (RAM + VRAM) | System RAM |
|---|---:|---:|---:|---|
| `DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt` | 1.75 | 254.1 GiB | 121.0 GiB | 128 to 192 GB |
| `DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt` | 2.14 | 278.7 GiB | 145.6 GiB | 192 GB |

Run on one GPU, two GPUs in `split` mode (matched pairs), or two or more GPUs in `peer` mode (asymmetric pairs or 3+ cards):

```sh
bin/basalt serve DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt --ple-io direct
bin/basalt serve DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt --gpu 0,1 --gpu-mode split --ple-io direct
bin/basalt serve DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt --gpu 0,1 --gpu-mode peer --ple-io direct
```

On one card or in `--gpu-mode peer` with every other expert in RAM, the main card's homes follow use: in layers with per-expert
sizes a main-card home gives way to an expert of its own size, which takes one free RAM place per layer for each size found both on
the main card and in RAM (compact peer-card homes stay fixed). Without the RAM for those, such homes stay fixed and only the copy
slots beside them adapt. The engine logs which at the start; no flag.

## Memory

- **Start:** experts are dealt out in routing order and loaded once per start, the same way on one card and two. A peer card
  ([cards](#cards)) holds experts nowhere else has. When RAM cannot take the rest, the main
  card holds the most routed ones too (homes, sized to stay through a prompt at the full context); then RAM, most routed first; the
  rest are read from the pack by the CPU. When RAM takes them all, the main card's slots copy the RAM tier's head instead. Either way
  the main card fills the rest of its memory with copies, down to what a short prompt needs. The start line
  `expert homes of 384 per layer: ...` gives the split.
- **RAM:** the checkpoint blocks (`--prompt-cache` + 1 per slot, about 3 MB each) are allocated page-locked at start, with a
  spare VRAM buffer of the same size, before the RAM tier is sized. The prompt path's host buffers are allocated at
  start, before the RAM tier: the pinned ring of file
  reads (only when experts may stay in the file, at most 240 experts), the staging of a short read, a peer card's prompt
  rows, and a chunk's Engram reads. A picture's decoded pixels and patch rows are ordinary memory that grows while a request's pictures are read and
  is freed after them (the largest picture takes a few hundred MiB); with `--vision dynamic` nothing is held for pictures at rest — the
  plan still charges the vision room, because a request's pictures can open the encoder, while `--vision off` takes it back (see
  **VRAM** below). The tier then leaves `--ram-reserve-mib` free beside the driver's tracking of its
  pinned pages (`RAM floor X GiB of N GiB free`). The tier reserves the VRAM mapping of its pinned pages on every card
  before it places its slots. In a split each card's tier reads the free RAM less what the tiers
  before it planned, so the two share one machine's RAM: the second sizes itself against what is left, and what still
  falls short goes to the file. N places short puts N experts of every layer in the file, with a warning naming
  the RAM to free.
- **Engram table:** read by row from the pack by default (`--ple-io direct`), so it takes no RAM of its own; `--ple-io ram`
  reserves its RAM before the expert tier is sized, then stages the table sequentially into 2 MiB-aligned anonymous memory
  (hugetlb / transparent huge pages via `MADV_HUGEPAGE`, reading unbuffered where supported) and locks it in RAM once the
  experts load, falling back to a read-only file mapping if anonymous allocation fails.
- **Slots follow routing:** an expert that keeps missing takes the slot used longest ago, on either card.
- **Experts in the file:** The pinned RAM tier caches file experts. A decode step starts each file read in a RAM slot that
  holds a least recently used expert outside the lookup. On a single card with compact IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S or
  STQ/EXL3 experts, ready RAM hits can be staged over PCIe through non-evicting fetch scratch under the adaptive PCIe/CPU split
  while preserving delayed VRAM promotions. The CPU handles its share and waits for the read before computing each file miss.
  The final TIER report gives the share of GPU bus copies and the count of experts read into RAM.
- **Context:** `--max-context` from 1,024 up to the pack's 1,048,576, default 8,192. Caches grow with position (a short chat maps
  a few MiB, a 1M context about 0.97 GiB) into the memory the tier leaves free. A value past the maximum, or whose caches need more
  than half the free memory, is refused; a quarter or more gives a warning.
- **CPU copies:** on one card with every expert in RAM, a CPU with AVX-512 VNNI and without VBMI keeps a second, lossless copy of
  the experts it computes most as bit planes, which it reads faster than IQ1_S, IQ2_XXS, IQ2_XS or IQ2_S blocks. The copies take
  three quarters of the RAM left above `--ram-reserve-mib` once the tier is planned, at most a quarter of each layer's experts (`ready
  experts: ... a layer as bit planes` at the start), and are written while the CPU computes the expert. The output is the same, bit
  for bit. The final TIER report gives the share of CPU experts computed from them.
- **VRAM:** the tier is sized once, at the start, and its size does not change while serving: a prompt borrows slots inside that
  total and gives the same number back. `--expert-cache` is a count per all layers (divided by the layer count): honoured exactly,
  or the start is refused with one line (what fits, the free VRAM, the reserve); `auto` takes what fits. `--vram-reserve-mib` or
  `POST /v1/vram` sets what stays free and plans the size again once, from the free memory then. The caches, prompts and images
  take the tier's copies first (homes stay) and halve their chunks to fit above the reserve.
  `--vision dynamic` has no card memory at rest: a request's pictures borrow the encoder's weights and work buffers from the tier's copies
  beside the homes (all the copies when those do not hold them), and the tier takes them back and refills them when the pictures are read.
  The homes keep 1.5 GiB free beside them when the pack carries a projector and vision is on — `dynamic` counts as on, since a
  request's pictures can open the encoder at any time. `--vision off` reclaims that room: the homes keep shrinks by it, so where
  homes are live an off start plans more homes per layer than a dynamic one, and in copies-only regimes both flags plan alike.
  Packs with a `Q6_K` output head allocate an optional 2-bit verify-head proxy (`q6k_vhead`, about 197 MiB at `5120 x 129280`) only **after** the expert tier attaches and only on a card where every layer's experts are already GPU-resident with spare headroom above the reserve floor, remaining KV growth reserve, and kernel-module reserve (shared in place by DSpark on the head card, or packed on card 0 in `split` mode when card 0 also meets the headroom gate). Tight or partially GPU-resident cards pay 0 bytes and lose 0 expert slots, staying on full exact `native_mmvq`.
- **Cache precision:** `--kv fp8` (default) stores the caches as the model's reference rounds them, 920 bytes per position;
  `--kv fp16` keeps the unrounded values, 3,200 bytes per position (a 1M context about 3.2 GiB). [precision](../precision/deepseek41.md#where-each-stage-rounds)
- **Refused flags:** `--rope-*`, `--yarn-*` (YaRN is part of the model).

## Cards

`gpu` names the cards and `gpu-mode` what they do ([GPUs](../configuration/gpus.md)); `"gpu": "0,1", "gpu-mode": "peer"`, or `"gpu":
"all"`. The model runs `peer` on up to nine cards (the main card and eight peers) and `split` on two; `tensor` is refused with the
modes it runs.

- **Peer:** each card after the main one holds the second-card experts of one contiguous block of layers, the blocks sized to each
  card's free memory (or by `gpu-share`) so that every layer keeps the same number of peer slots. A peer that would hold nothing is
  refused. The peer computes its experts in every decode window and its share of each prompt chunk. An sm_89 peer is taken in a
  `-DPEER_ADA=ON` build, and an sm_86 or sm_80 peer in a `-DPEER_AMPERE=ON` build ([older peer card](../configuration/gpus.md#an-older-peer-card)). Best for strongly asymmetric pairs (such as a large main card with a smaller/slower peer) or
  three to nine cards.
- **Split:** a two-card layer split: the first card runs embeddings, vision, and layers `0..cut-1`, the second runs layers `cut..39`
  with the output head and sampling; each card runs its own expert tier over one shared CPU expert pool, and the DSpark drafter is
  placed dynamically on whichever card balances memory better (streaming target features asynchronously across the cut). The cut is
  chosen automatically from live free VRAM on cache-owning layer boundaries. Best for two symmetric smaller cards (such as two 16 GB
  cards), where splitting dense weights and KV caches raises per-layer VRAM residency on both cards; on strongly asymmetric pairs,
  `peer` stays faster because the slower card paces its layers.
- **Quality:** against one card a peer differs at CPU-against-GPU expert rounding (KLD 0.01 on the reference's own picks, BF16 KLD gate
  0.2805 against 0.2794); the same text with the tier frozen.
- **STQ (`v8`) packs:** supported on single GPU, two-GPU `split`, and multi-GPU `peer` (including `-DPEER_ADA=ON` for sm_89 and `-DPEER_AMPERE=ON` for sm_86 / sm_80 peer cards). When host RAM holds the remaining experts with zero file spill, peer slots pack to each expert's exact 256-byte-aligned blob size; prompts >= 64 tokens split peer-homed and rate-balanced RAM experts across the cards in parallel (`StqPeerPrefill`), falling back to single-card staging if peer VRAM is tight.

## Long prompts

- Chunks are 16,384 tokens, halved down to 256 to fit memory.
- A read of more than 2,048 tokens normally gives back the copies the main card holds beside the short-prompt workspaces; from 4,096 tokens,
  a main card without homes gives back all its slots. Afterwards the planned slots reopen, empty, and refill from routing
  order; if the card cannot hold them all beside the prompt workspaces and KV growth, it opens the number that fits and
  leaves the rest closed until room returns.
- On one integrated GPU with all-STQ experts spilling directly to SSD, the read keeps the extra experts that fit beside
  its workspace, KV growth and memory reserve. With virtual memory it can release just the tail of that allocation.
  Returning to decode reuses the weights in compatible slots and reads the remaining experts from disk.
- With a peer card, each layer of a chunk splits its experts: the card holding that layer computes its own and a share of the
  RAM ones, read over its own PCIe link, while the main card computes the rest; the share is priced from each card's link and SM
  clock. Each peer card's prompt buffers come out of its own memory before its slots are sized.
- Under `--gpu A,B --gpu-mode split`, prompts of at least 128 tokens automatically open temporary split-mode `PeerShare` helpers
  borrowing the idle partner GPU (`2048`-row / 3-buf, falling back to `1024`-row / 2-buf or off when free VRAM is tight) and close
  them at prompt end so decode retains full VRAM. No extra flag is required. Prefill gains scale with host DRAM and PCIe
  bandwidth: largest on multi-channel workstations (quad- or octa-channel DDR5 with dual x16 PCIe links and ample VRAM headroom),
  and smaller on dual-channel desktop systems or x8+x8 split topologies where host RAM or shared PCIe root bandwidth caps
  concurrent expert streaming.
- On one discrete card, prompt chunks of at least 128 tokens below the read-ahead threshold can split pinned RAM
  experts between the GPU and CPU. The planner measures CPU costs once per format during model attach (and again only
  if the active worker count changes), so the first eligible prompt incurs no calibration latency. It considers experts
  with fewer rows first, copies only distinct input tokens and charges for each returned output row. Peer or split
  configurations, packs containing any STQ/EXL3 layer, single-worker pools and `--reproducible` keep the fixed
  small-row rule. Outside `--reproducible`, that rule skips experts already being copied to the card. Read-ahead and
  decode use their own schedules.
- On one card with an all-STQ pack whose off-card experts are all in RAM, a prompt chunk of at least 1,536 tokens copies experts
  of the next layer to the card while that layer's attention runs: the ones the last chunk routed most rows to, then the
  expert profile's order (expert number order without a profile). As many as the link brings in 0.8 of the time it had before the
  last layers read theirs, both measured as the read goes (`prefillp::stq_ahead_fit`; one for every 256 tokens before anything
  is measured); at most 64 where the layer has no last chunk to go by, 128 where it has, and one for every 32 tokens of the
  chunk (`prefillp::stq_ahead_count`). The last chunk counts while the prompt's workspace stays open: a read that gives way to
  other slots' windows between chunks, or continues after a picture, is back at the limit of 64. The count follows the
  machine's times, the output does not depend on it. The buffer (128 expert blobs) is taken last, only when it fits beside the margin a prompt leaves free:
  then the log says `copies ahead`, and `no copies ahead` when it did not fit. Not with a peer card, and not while the pack's experts are read from the file.
- Short prompts and chunk tails under 48 tokens run through batched decode windows beside the hot VRAM expert tier without
  lending it (`lends=0`), avoiding tier eviction and refill overhead on short multi-turn or agentic follow-ups.
- The engine reads experts that neither a card nor the RAM tier holds from the pack file. On Linux it bypasses the OS
  file cache when supported. Below the long-chunk read-ahead threshold, supported IQ layers with at least 2,048 rows
  can start a small batch of reads during attention. They try the previous chunk's first launches in expert ID
  order, then the startup ranking. If the reader cannot start or the batch fails, routing still proceeds. The
  engine reads missing experts in launch order. Unused predictions cost a file read but no GPU copy.
- `--no-prompt-skip` runs every row through every layer, the last one up to its attention (nothing reads its experts' output in a prompt). Without it, rows further than 2,668 positions from the read's end stop
  at layer 20 (the math is the same; rounding differs; [precision](../precision/deepseek41.md#prompt-skip)).
- On one card with prompt-skip on and native non-STQ experts, two consecutive prompt chunks whose leading chunk stops whole at the prompt-skip layer
  (each at least 128 tokens, at the read-ahead threshold, with headroom for `dual_extra_bytes` and the read-ahead pool) run layers below that skip layer
  two chunks at a time: attention and routing run per layer in causal order, then one read-ahead pass stages each expert group for both chunks. The
  tier lends the extra second-chunk workspace for the prompt and gets it back at prompt end; without headroom, or on image reads, chunks stay single.
- A next turn that starts with the held tokens (or the checkpoint) reads only the new tail. After a long read gives way and its
  request goes away, a shorter prompt may need to read part or all of the held tokens again. `pp=N/Mc` in
  the `done` line shows how many tokens were kept.

## Tool calls

With tools offered, the server discards a DSML call block whose first parameter has no enclosing invocation.
Text after the block remains visible. An unrecognized opening marker can still arrive as text. Never execute
tool syntax extracted from prose. Use the API's structured calls and validate the tool name and arguments.
When the request offers no tools, a call stays in the thinking or answer as text.

Use `tool_choice: "required"` only on turns that must call a tool. With automatic choice, prose remains valid.
Setting `strict: true` enables the tools grammar when it is off. It adds no second grammar when already on.
`--force-call-on-reopen` applies to block-based thinking dialects and has no effect here.

### A reply that opens with `</think>`

With thinking on, a reply may start with a close tag. The server holds the text after it until it can tell an empty
thinking block from reasoning that started late: a second `</think>` makes the held text the reasoning, and an offered tool's call or
the end of the reply releases it as the answer. Leading whitespace before the first tag counts as no reasoning.
The tag cannot settle every case, so the characters around the second one decide. A tag between quotes or backticks,
or with a space on both sides or a space before it and punctuation after it (`the </think> tag`, `Use </think>.`), is
a literal tag in the answer, and the text before it stays in the answer. A space on one side only, or none, ends the
reasoning. A genuinely empty block with no later boundary holds its answer until the reply ends.

## Drafting

On when the pack has the DSpark drafter. One block pass drafts up to 5 tokens and states each one's chance of acceptance. Under
unseeded stochastic sampling (`temperature > 0`, `top_k <= 64`), the drafter draws drafts stochastically from its own proposal
distribution and verifies them with lossless rejection sampling against the target logits, raising acceptance on sampled prose
and conversation without changing the output distribution; seeded and greedy runs use deterministic argmax drafting. Each
window takes the drafts that pay: of the windows of 1 to 6 rows, the one with the most expected tokens per millisecond, from those
chances (calibrated by how often drafts of that chance were accepted) and the round times this machine measured for each window
size (`include/basalt/spec/draft_policy.hpp`). The block drafts at most one token more than the last window used, and at least 2.
`--spec N` caps the window (default 8, the most; 6, the last accepted token plus the whole block, with `--suffix-draft 0`).
`--spec 0` turns it off. Each drafter stage keeps its 32 most routed experts (`--draft-experts`, default 32; 64, 96, 128
or 0 for all). The ranking in `data/profiles/deepseek41-dspark-3x128.prof` applies even to packs with fewer target experts.
If you request fewer than 128 experts and the ranking is missing, empty or invalid, startup and `--gpu-plan` warn and
account for all 128 experts per stage. This can take several GiB more VRAM. The startup line shows the number actually loaded.

```
basalt deepseek41: drafter on GPU 0: 2.41 GiB, 32 of 128 experts per stage, windows of at most 6 tokens (--spec 0: off)
```

The drafter uses a 128-token attention window and a SwiGLU clamp of 10 for routed and shared experts. The router uses
sqrtsoftplus (GGUF gate ID `4`), normalizes the selected expert weights and scales them by 1.5. Older GGUFs may omit
these settings. The loader rejects conflicting values, target layer or mask IDs outside the target model's ranges, and
overlapping tensor data.

### What it costs

Measured on the UD-IQ1_M pack, 400 W + 180 W, 121 GiB of RAM, `--pool-workers 8`:

- The drafter takes 2.41 GiB of the main card with 32 experts per stage, 7.47 GiB with all 128 (which leaves 28 to 29 experts per
  layer in the file). A block takes 1.4 ms. On `Q6_K`-head packs, the drafter reuses the main model's ~197 MiB `q6k_vhead` proxy in place when on the head card (0 extra VRAM), or packs its own ~197 MiB proxy copy after expert-tier attachment when placed off the head card in `split` mode and that card has full expert residency plus spare headroom (0 bytes and 0 displaced slots on tight cards).
- Greedy, 800 tokens, cold, tok/s (tokens per window):

| | Code | Conversation | Prose |
|---|---|---|---|
| Plain | 62.2 | 64.7 | 65.2 |
| `--spec 3`, 32 experts | 82.6 (2.64) | 78.1 (2.26) | 69.6 (1.96) |
| `--spec 3`, all 128 | 56.4 (2.69) | | 51.8 (1.89) |

- Long conversation (125 to 141K tokens, thinking and tools, temperature 1, turns after the first): plain 62.15 tok/s, `--spec 3` with
  32 experts 63.15.
- **Where it pays:** code and structured output. On long prose at temperature 1 it is about even.

## Parallel slots

Slots share one decode stream through the shared batch driver ([batching](../architecture/batching.md)), as on every model: a round
runs the busy slots' windows as one batch of 8 rows a slot up to 64 (sized for `--max-running` at start), each slot's window at most 8. The attention's projections (window latent,
query path, grouped output) run once over every row, each slot's ring, compressor, indexer and sparse attention on its own
conversation; the routed experts of the batch are one lookup, each distinct expert computed once over the rows that routed to it.
The lossy routing flags route a batch's rows as they route a solo window. Each slot drafts as a single stream does, from the
drafter's window rows of its own conversation, and a calibrated window cost model (`measured_rounds` + `routed_experts`) prices
each draft row by its acceptance chance against the round's measured cost, pruning low-value drafts down to one row per slot while
keeping high-confidence drafts in one unsplit batch window. The slots share one drafter.

One request runs at a time unless `--max-running N` asks for up to 64 slots, on one card or two alike. A slot costs nothing idle: its
rings, compressor state, logits and drafter rows are one region of the card's KV pool, mapped with its first position, and its
compressed caches come from the same pool as the conversation grows; the expert tier is sized beside one conversation of the whole
context, as with one slot. A slot's prompt reads in 4,096-token chunks of the canonical grid with the other slots' windows between
them ([continuous batching](../architecture/continuous.md#experts-in-ram)). With experts in RAM a batch's rows reach other experts
than one slot's window, so a request's tokens are not the same alone and batched.

## Lossy flags

Off by default. `--route-prior` and `--route-tail-skip` change output, and each is named in one start warning. What they do on
every MoE model: [quality](../precision/quality.md#lossy-routing-flags); what they cost and gain here:
[precision](../precision/deepseek41.md#lossy-routing-flags). Without them, output still depends on which experts are resident, so a
different RAM tier size can change the text ([precision](../precision/deepseek41.md#experts-and-placement)).

## Limits

- **Two-card idle sleep** (peer mode) happens only when the GPU state fits in free RAM with 8 GiB to spare. On 121 GiB of RAM, two cards held
  38 GiB of GPU state against 21 GiB free, so the model stayed awake. One card slept in 1.9 s.
- **Not measured:** restore drift from the disk tier, and second-card sleep on a larger machine.
