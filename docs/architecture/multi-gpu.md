# Several GPUs

How a run uses more than one card, for engine contributors. The user picks the cards and the mode; shared code places the work
and reports it; each model fills a small contract per mode. The engine never prices or picks a mode, and a card is never left
idle without the user having named it. Batching is built the same way (see [batching](batching.md)). The user-facing side is
[configuration/gpus.md](../configuration/gpus.md).

## The settings

`gpu` says which cards, `gpu-mode` what they do together, `gpu-share` in what proportions where the mode takes them (refused
with `tensor`). The same three names are used by the flags (`--gpu`, `--gpu-mode`, `--gpu-share`) of `basalt` and
`basalt-bench`, and by the entry options of the
server config (`serve/config.py` `MODEL_OPTIONS`), so each model in a config sets its own.

| Setting | Values | Default | Meaning |
| --- | --- | --- | --- |
| `gpu` | `0`, `0,1`, `1,0,2`, ..., `all` | GPU 0 alone, with one warning that names the other visible cards | The cards, numbered as `nvidia-smi` numbers them. The first card listed is the main card. `all` is every visible card in order, so GPU 0 is the main card. |
| `gpu-mode` | `peer`, `split`, `tensor` (Qwen4-35B-A3B, Mistral 5 Nano and Muse Glimmer 1.5: exactly two cards) | none | Required when `gpu` names two or more cards; an error with one card. |
| `gpu-share` | positive numbers, one per card, such as `3,1` | see [shares](#shares) | Relative shares in the order of `gpu`; an error with one card; refused with `tensor`. |

- **peer:** the main card runs every layer and the others help: experts and prompt stages in a mixture-of-experts model, prompt
  stages in a dense one.
- **split:** the layers are divided between the cards in order; each layer's KV and state stay on its card; the cuts follow the
  shares.
- **tensor:** every layer sharded across two cards in equal halves. Qwen4-35B-A3B, Mistral 5 Nano and Muse Glimmer 1.5 run it
  on exactly two cards; other models refuse it. An explicit `gpu-share` is refused.

One mode per run: a split with a peer on a third card does not exist. Inside peer mode the models keep their per-operation splits
(Flash-Next's head and GDN splits, which follow the cards' bandwidth) and overlapped split windows; those are mechanics of the
mode, not part of the shared layer.

### Parsing and refusals

Parsing is `program/gpu_select.cpp`, before any CUDA call. The server asks the engine for the same checks with `--gpu-plan` (one
JSON line with the cards, mode and shares; it takes the model, so the model's modes are checked too), so a config error stops the
start before any load. `choose_gpus` checks the cards and `check_gpu_modes` the model's `gpu_modes()`; the shared deal and cut
(`model/multi_gpu.cpp`) refuse what needs the shares. Texts, as printed (`gpu` is the setting as written, the model its registry name):

```
gpu "auto": expected a card number like 0, a list like 0,1 (the first is the main card), or all
gpu 0,1: GPU 0 is listed twice
gpu-mode "auto": expected peer, split or tensor
gpu-mode peer: gpu names one card (gpu "0"); a mode needs two or more
gpu-share: gpu names one card (gpu "0"); shares need two or more
gpu-share is unavailable with gpu-mode tensor: each card holds an equal half
gpu-mode split: GLM-5.3-Flash does not run it; it runs peer
gpu-mode tensor: Muse Glimmer 1.5 takes at most 2 cards; gpu names 3
gpu-mode peer: Hy4-flash takes at most 4 cards (the main card and 3 peers); gpu names 5
gpu-mode peer: GPU 1 (RTX 5060 Ti) would hold nothing: ...; use gpu 0
gpu-mode split: GPU 1 (RTX 5060 Ti) would hold nothing: its share ...
gpu 1,0: GPU 1 (RTX 4060 Ti) is sm_89; the main card must be sm_120
```

- The main card must be sm_120. Split and tensor need every card sm_120. Peer also takes an sm_89 card in a `-DPEER_ADA=ON` build,
  or an sm_86 or sm_80 card in a `-DPEER_AMPERE=ON` build, and only for a model whose `GpuModes::peer_ada` is true (its peer
  kernels are among those that build compiles for the older card).
- The `--vision` sidecar may be an older card too, in a build whose encoder is compiled for it: like the peer, it runs no model
  layers, so the main card and every split and tensor card stay sm_120.
- A part that still does not fit its card is refused with its numbers (what it needs, what is free) and the settings to lower
  (`gpu-share`, `max-context` or `max-running`). A split cut that already fits is the share of every byte. Without `gpu-share`, one
  that does not fit moves layers onto a card with room before that. A peer that would hold nothing is refused, with `use gpu 0`.
- A visible card `gpu` does not name is no error: when `gpu` is unset every model warns once at start, in the CLI, the server and
  the bench: `GPU 1 (RTX 5060 Ti) unused; to use more cards set gpu (0,1 or all) and gpu-mode`.
- In the config `gpu` and `gpu-share` may be a number, a list or a string; the server forwards `--gpu-mode` and `--gpu-share`
  beside a `--gpu` narrowed to the chosen cards (`CUDA_VISIBLE_DEVICES` is set to them before any CUDA call, so inside the
  engine the main card is CUDA device 0).

### The start line

One line before the load and one after, the same for every model:

```
gpus: peer; <name> (nvidia-smi 0) main, share <s0>; <name> (nvidia-smi 1) peer, share <s1> (bandwidth)
gpus: <name> dense, KV, <n> experts (<size>); <name> <n> experts (<size>), prompt layers <a>-<b>
```

The tag says where the shares came from (`gpu-share`, `free VRAM`, `bandwidth`, or `equal` when nothing is known); peer shows the
prompt stages' shares, split the layers'. Each card's part of the second line is the model's `gpu_report(card)`; the shared layer
prints it. One card prints `gpus: <name> (nvidia-smi 0)`.

## Shares

Shares are normalized to sum to 1 and stay fixed for the run. `shares_for(cards, ShareUse)` returns them with their origin. A
given `gpu-share` is used for every use except tensor, which refuses it; otherwise the default depends on what is divided:

| Mode, part | What the share divides | Default without `gpu-share` |
| --- | --- | --- |
| split | each card's bytes: its layers' weights plus their KV and state at the context and slots, and what the card holds whatever its layers; the cut is the layer boundary nearest the shares. Without `gpu-share`, a part that does not fit moves layers onto a card with room. With `gpu-share`, a part that does not fit is refused | free VRAM at start; a model whose `GpuModes::split_main_first` is set (Muse Glimmer, except on a two-card multi-slot start without `gpu-share`, which balances by free VRAM) fills the main card first and gives each later card what the cards before it cannot hold, and its start line names no shares |
| peer, experts | the experts outside the main card, dealt hottest first to the peers by share; the main card always fills first | the peers' measured host links when the model gives one for every peer, otherwise their free VRAM |
| peer, prompt stages | the layers of a long prompt's chunk: the main card reads the first part, each stage card the next part by share | memory bandwidth (a slow card must not take a large part of a chunk's layers); with two cards the cut then moves toward the main card by what long reads show (`model::StageTuner`) |
| peer, the main card's hot share | only when `gpu-share` is given (Flash-Next): the hottest experts are interleaved between the main card and a peer by share | off: the main card keeps the hottest |
| tensor | each card's equal half of each layer's sharded weights (Qwen4-35B-A3B, Mistral 5 Nano and Muse Glimmer 1.5) | equal; an explicit `gpu-share` is refused |

## The shared layer

| Piece | Where |
| --- | --- |
| Parsing `gpu`, `gpu-mode`, `gpu-share`; `GpuMode`, `GpuModes` and their refusals; the card table; `CUDA_VISIBLE_DEVICES` narrowing; the `--gpu-plan` JSON | `include/basalt/program/gpu_select.hpp`, `src/program/gpu_select.cpp` |
| The `--gpu-plan` memory section: `ModelAdapter::plan_memory`, the verdict and the largest contexts | `include/basalt/model/memory_plan.hpp`, `src/model/memory_plan.cpp`, each model's `plan_memory` |
| `GpuCards` (the cards main first, the mode, the shares, the diagnostic cut), `shares_for`, `split_cut`, `deal_experts`, `stage_cuts`, the start lines | `include/basalt/model/multi_gpu.hpp`, `src/model/multi_gpu.cpp` |
| Peer's driver | `include/basalt/model/peer_hooks.hpp` |
| Split's driver | `include/basalt/model/split_hooks.hpp`, `src/model/split_hooks.cpp` |
| Transfers: peer access for every pair, device-to-device or host-staged copies, link probes | `include/basalt/core/card_link.hpp` |
| Prompt stages and peer expert storage | `core/prompt_stage.hpp`, `core/peer_experts.hpp`, `core/expert_tier.cpp` |
| The conformance check | `include/basalt/model/gpu_check.hpp`, `--diag-gpu-check`, `tools/gpu_identity.py` |

Peer and split share the flow: parse and narrow the cards; check `gpu_modes()` (an unsupported mode, or more cards than the
mode takes, is refused before the load and in `--gpu-plan`); the model states what it can divide, the shared layer deals or cuts
it (a split cut that fits is kept; without `gpu-share`, one that does not fit moves layers onto a card with room, and a
part that still does not fit is refused with its numbers); the model's `*_open` places its part; both start lines print.
A tensor model opens its own cards and places every layer itself; the shared layer only checks `gpu_modes()`.

Host VMM mappings for a RAM expert tier and its direct-staging ring are scoped to the model's cards (`ExpertTierSpec::gpus`):
the access descriptors, cumulative pin budget (`host_vmm_pin_budget`) and mapped-VRAM limit
(`min_mapped_vram`) cover only those cards, and each allocation is tracked per card when only one model card reads it.
An extra host-mappable card visible to the process for an offloaded encoder or drafter is not a reader, so mapping the
arena into it would consume that card's residency for nothing. With no card list, the helpers fall back to the previous
behavior over the active host-mappable cards.

### What a model declares

```cpp
// ModelAdapter (model/adapter.hpp): the most cards each mode takes, 0 = the model does not run it
virtual program::GpuModes gpu_modes() const = 0;   // {peer, split, tensor, peer_ada}
// LoadedModel: the peer hooks; null for a model that runs no peer
virtual PeerHooks* peer() const { return nullptr; }
// the card's part of the start line after the load; by default the peer hooks' report
virtual std::string gpu_report(int card) const;
```

A model that runs split derives `SplitHooks` and calls `split_open` itself during its load; tensor has no hook class and is
the model's own (Qwen4-35B-A3B, Mistral 5 Nano and Muse Glimmer 1.5). `gpu_modes()` is what makes the shared layer refuse the
modes the model lacks, so every model states it, including one that runs a single card only (all zeros).

### Peer

`PeerHooks` (`model/peer_hooks.hpp`) is a driver over the hooks a model writes. `peer_open` runs `peer_card` on every peer, reads
each `peer_room`, takes `peer_spec`, deals it with `deal_peers` (which refuses a peer that would hold nothing), and calls
`peer_place` with the result; `peer_report(card)` is the card's part for the start line.

| Hook | Contract |
| --- | --- |
| `peer_card(card, device, err)` | Open the peer's own buffers, whatever it is dealt (a prompt share's staging, ring buffers). |
| `peer_room(card)` | The bytes left for the deal once every peer is open. |
| `peer_spec()` | What is divided (`PeerSpec`): `deal` is `None`, `Blocks` or `Experts`; `unit` the bytes per layer (`Blocks`) or per expert hottest first (`Experts`); `block_most`; `reserve` (left free past what is dealt); `main_holds_all`; and `stage_layers`/`stage_lo` for prompt stages (0: none). |
| `peer_place(placement, err)` | Take the `PeerPlacement`: the layer range and expert count per card (blocks), each expert's owner and each card's held count and bytes (experts), the stage cuts. |
| `peer_main()` | The main card's part of the start line. |

`Blocks` gives each peer a contiguous block of layers and the same number of experts in every layer of it, sized to its room
(`core::policy::split_by_bytes`), capped at its share when `gpu-share` is given. `Experts` deals one by one, hottest first, each to
the open peer with the fewest for its share, a peer closing at the first expert that no longer fits (`deal_experts`). When the
model gives every peer's measured host link and `gpu-share` is unset, those shares are the links, and a peer that would then
hold nothing is still refused. Stages are cut by `stage_cuts` over `[stage_lo, stage_layers)` from the bandwidth (or given)
shares. `peer_drop_stages()` clears the stages when their buffers turn out not to fit.

### Split

`SplitHooks` (`model/split_hooks.hpp`): `split_open` cuts the layers with `split_cut` over the model's `split_spec`. The cut is
the share of every byte. Without `gpu-share`, a cut that does not fit moves layers onto a card with room; a card that would
hold nothing, or whose part still does not fit, is refused. Then it calls `split_place`.

| Hook | Contract |
| --- | --- |
| `split_spec(cards)` | `SplitSpec`: per layer its weights plus its KV and state at the context and slots; per card what it holds whatever its layers (head, drafter, scratch); per card the bytes it has past its reserves. |
| `split_place(cut, devices, err)` | Card `i` runs layers `[cut.first[i], cut.first[i+1])` on `devices[i]`. |
| `split_part(card)` | The card's own part beside its layers for the start line; empty: nothing more to say. |

`split_report(card)` prefixes `layers a-b` to the model's part. The cut is the layer boundary where the cumulative bytes come
nearest the shares of every card's bytes, fixed included. With `GpuCards::main_first` (the model's `GpuModes::split_main_first`) and no `gpu-share`, the cut is made instead by filling
each card in turn from the main one, every later card holding a layer at least: a dense model whose later cards are slower keeps
its layers on the main card as far as they fit. Without `gpu-share`, when that cut does not fit, layers move onto a
card with room. `gpu-share` and `--diag-gpu-cut` stay as given, and a part that does not fit is refused. A saved checkpoint
does not record the layer placement. Restoring one after the cut has moved reads each card's GDN state and the drafter rings
at the old sizes, so those bytes are swapped.

### Tensor

Qwen4-35B-A3B, Mistral 5 Nano and Muse Glimmer 1.5 run tensor on exactly two cards; each model owns the mode, so there is no
shared hook class like `PeerHooks` or `SplitHooks`. The shared layer parses `tensor`, checks `GpuModes::tensor` (2 for these
three, 0 for every other model), and refuses an explicit `gpu-share`.

**Qwen4-35B-A3B** splits every layer and every expert between the two cards: half the attention heads and half of every
expert's rows on each, summed after each half layer. Both cards exchange FP32 partials and BF16 sums through peer access or
pinned host memory; the first card holds half of every expert and runs the drafters whole. Its tensor mode needs a pack with
`dense_i8` and `hc_fp8` rows and a server or bench start, and its output is not bitwise against one card
([precision](../precision/qwen4-35b-a3b.md#tensor-mode)).

**Muse Glimmer 1.5** runs its release NVFP4 pack in tensor; STQ-Trellis and 8-bit (MXFP8) packs and `--kv-resident host` run on one card or with `--gpu-mode split` only.
It splits each layer's attention heads, KV heads and MLP width in half (each must be even), repeats the norms and input scales
on both cards, and gives each card its half of every layer's KV cache. Every sharded projection must be NVFP4 on its tile
boundaries: `n_embd`, the local query width (`(n_head / 2) * hd`) and the local feed-forward width (`n_ff / 2`) must be
multiples of 256 for the prompt products; other shapes are refused. Decode windows (a tree draft's too) launch their kernels
directly, a layer on both cards at a time, and exchange partial sums as 10-bit codes with a BF16 scale per 32 values; an exchange
starts while the product that makes its values still runs. Prompts run two chunks at once over the sharded W4A4 projections,
one computing while the other's rows cross: the attention's heads as the NVFP4 rows its output product reads, for which each
card holds that whole projection (0.37 GiB more a card), and the MLP's partial sums as 10-bit codes too, in four parts. With CUDA peer
access both ways each card writes into the other card's VRAM; otherwise the rows go through page-locked memory. At the start it
copies test data over each pair's direct link first; a pair that returns wrong data is named in a warning and uses host memory.
The embedding, the head of the model's own rows, the final norm and the drafter's attention stay on the main card, and the image
encoder runs there. A draft block's MLPs run half on each card, and so does its head: each card scores its part of the
vocabulary and the main card merges their best. The main card is the first of `--gpu`: with links of different speed, measure
both orders. Its output is not bitwise against one card ([precision](../precision/museglimmer.md#tensor-parallel)).

## Which model runs what

The most cards each mode takes, from each adapter's `gpu_modes()`. A model also refuses a mode with its reason.

| Model | peer | split | tensor |
| --- | --- | --- | --- |
| Qwen3.8-Flash-Next | 4 cards: experts dealt one by one, and prompt stages | 8 cards | refused |
| DeepSeek-V4.1-Flash | 9 cards: experts by layer block | 2 cards | refused |
| Hy4-flash and Hy4.1-flash | 4 cards: experts by layer block | 2 cards | refused |
| Qwen4-35B-A3B | 4 cards: experts and prompt layers | 8 cards | 2 cards: every layer and expert sharded in half |
| ERNIE-5.5-Flash | 6 cards: experts by layer block | 2 cards | refused |
| Qwen3.8-27B | 2 cards: one prompt stage; decode stays on the main card | 8 cards | refused |
| Inkling 2 Mini | 2 cards: the experts that spilled from the main card, held on the peer | 2 cards | refused |
| Muse Glimmer 1.5 | refused (dense: no experts to lend) | 8 cards | 2 cards: every layer sharded 50/50 |
| Gemma 4 (single card only) | refused | refused | refused |
| GLM-5.3-Flash | 2 cards: experts by layer block, computed in every expert block; no prompt share | refused | refused |
| Mistral 5 Nano | 6 cards: experts by layer block | refused | refused |

`peer_ada` is set for Flash-Next and GLM-5.3-Flash. The block-deal models (DeepSeek, Hy4, ERNIE, GLM, Mistral 5) share `core::ExpertTier`,
which is their `PeerHooks`. Flash-Next's peer is `TierPeers` and its split `LayerSplit` (`src/models/qwen4exp/load`); the 27B's `Loaded`
and Inkling's `InklingModel` derive both hooks.

Model-specific peer behaviour worth knowing when extending:

- **Flash-Next** takes its prompt stage cuts over layers 2..n and splits a part into stages only while no other slot decodes; a
  peer computes a per-layer balanced share of a routed-only prompt chunk's experts (up to `kStreamAllMinPeer - 1` tokens, with
  prompt-split deferral kept at `kPeerSplitDeferMax`), using hardware-derived throughput rates and measured host links (driver-only
  link rates under `--reproducible`). The peer prompt share preallocates an FP32 reduction buffer (`PeerShare::Dims::reduce_tokens`)
  counted in the peer's prompt budget; per layer, the balancer keeps its baseline raw-return expert prefix unchanged and enables
  peer-side weighted FP32 reduction (`PeerShare::Reduce`) only when it strictly lowers modeled layer time at that fixed assignment
  (ties stay raw).
  `--diag-main-card-bits` makes a stage on another card compute
  the main card's bits (its cuBLAS algorithms and the main card's SM count in kernel planning) so a peer or split is comparable
  bitwise against one card.
- **27B** peer: the prompt stage reads within the last layers of the model (`stage_lo`); a peer that would read nothing
  (`--kv-resident`, no prompt long enough at the context, no room for its layers) is refused. Split keeps each layer's cells and
  state on its card.
- **Muse Glimmer** split: each card runs its layers after the preceding card's CUDA event. The fp32 residual and bf16
  attention input cross in mapped page-locked memory. A final graph on the main card handles the head and any returning
  drafter taps. On a two-card multi-slot start, decode overlaps two microbatches across the cards (`batch_stage0` /
  `batch_stage1`) when drafted or past half a batch window. For a two-card NVFP4 text prompt, the main card can start
  the next chunk once the second has taken the current input if no draft can reach the chunk or if the second card
  has room to hold its taps.
  A stop drains the started chunk and reports the completed rows.
  Other prompts and pictures run each card's prompt path in turn. Window products plan by the main card's SM count and
  later prompt products run the
  main card's cuBLAS algorithm (the 5060 Ti's own choice differs for short chunks), so the split is bitwise against one card
  without a flag. Prompts are read between the windows, not beside them. The drafter stays on the main card: a tap on a
  later card's layer comes back with the window's rows (or, in a prompt chunk a draft can reach, to the main card's prompt path) and runs
  there after the main card's own taps, in their order, so the drafts are those of one card.
  A lone request's window verifies the drafter's tree, each card on its own layers' cells.
- **Inkling** peer: spilled experts live on the peer's VRAM only, with host copies only for the layers the peer
  prefill arena holds; `core::PeerExperts` computes those pairs beside the CPU pool in decode, and a prompt layer's
  rows with a pair on the peer go to a second lane whose partial sums come back.

## Conformance

`model/gpu_check.hpp` checks a mode against a reference through the session interface only, so it names no model, in two runs
since a mode and its reference are two loads. `basalt --tokens-file P --max-new N --diag-gpu-check --diag-gpu-trace T` reads the
prompt in one prefill call (a long one takes the model's chunks and any prompt stage), then N greedy steps, and writes each step's
logits and pick to T. The same command on the reference with `--diag-gpu-ref T` feeds T's picks (no step on two texts) and
compares: bitwise steps, greedy identity, KLD (mean, worst), top-1; exit 0 only when bitwise.

- `tools/gpu_identity.py` compares greedy tokens through the serving engine (`--ref-engine`: another build) for each fixture
  prompt; `--logits` also compares every accepted row's logits bitwise (Flash-Next). It is the only check Flash-Next's serving
  engine offers.
- `--diag-gpu-same` with `gpu-mode split` and `--diag-gpu-cut L` puts every part of a split on the main card: the split's
  bitwise reference when the model does not fit one card.
- `--diag-fixed-experts` (Flash-Next) fixes expert placement so runs agree: a prompt's experts all run on the GPU and a window's
  verifiers see none in VRAM. Without it a decode's missed experts run on the CPU pool in one run and on a card in the other.
- `--diag-tier-frozen` (the block-deal models) freezes the peers' expert tier for comparisons.

| Mode, part | Reference | Bar |
| --- | --- | --- |
| peer, prompt stages (27B; Flash-Next under `--diag-main-card-bits`) | the same chunks with every layer on the main card, same placement | bitwise: KLD 0, top-1 100%, greedy identical |
| peer, prompt stages, Flash-Next normal run | one card | KLD and top-1 the same or better |
| peer, experts | per expert: its rows on the main card | bitwise rows (a kernel parity test per expert format) |
| peer, experts, whole model | the same mode with the tier frozen; a single card is not bitwise, its spill runs on the CPU | greedy identical; decode-path KLD against the BF16 base and top-1 the same or better |
| peer, Inkling | one card (CPU experts) | KLD and top-1 the same or better; a peer's rows equal the main card's for the same experts; every spilled expert copied back: bitwise |
| split | one card where the model fits at the check's context; otherwise the same split with every part on one GPU (`--diag-gpu-same`) | bitwise: KLD 0, greedy identical |
| tensor (Qwen4-35B-A3B, Mistral 5 Nano, Muse Glimmer 1.5) | one card | KLD and top-1 the same or better; not bitwise if partial sums meet with a different rounding |

KLD is [wikitext KLD](../precision/quality.md#wikitext-kld) through the decode path; the preferred quality check is the
[quality suite](../precision/quality-suite.md). A peer's expert sum can reorder against one card's, which shows as rounding-level
KLD, not a bug.

## Adding a mode to a model

1. State `gpu_modes()` (the most cards per mode, 0 for a mode it lacks; `peer_ada` only if the peer kernels are built for sm_89).
2. Derive the hooks of the mode and write the contract above; keep what a card computes in the model, leave the deal, cut,
   shares, refusals and start line to the shared layer. If another model already deals the same thing, reuse its driver input
   (`Blocks` or `Experts`) rather than a new deal. Tensor has no shared hook class: a model that runs it opens and divides the
   cards itself.
3. Override `gpu_report` when the model has a split or extra words for a peer.
4. Check it against its reference in the table above with `--diag-gpu-check`, and with `tools/gpu_identity.py` through the server.
