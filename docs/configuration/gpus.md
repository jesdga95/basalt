# GPUs

Three settings say how a run uses its cards. The engine never picks a mode or a cut for you: `gpu-mode` decides, `gpu-share` sets
the proportions, and a mode the model cannot run, or a card that would hold nothing, is refused with the reason before the load.

They mean the same in the server (`"gpu"`, `"gpu-mode"` and `"gpu-share"` in a model entry, or `--gpu`, `--gpu-mode`, `--gpu-share`),
in `basalt` itself and in `basalt-bench`. The server also supports `gpu-mode pool`.

| Setting | Values | Default |
| --- | --- | --- |
| `gpu` | a number (`0`), a list (`0,1`, `1,0,2`) or `all` | GPU 0 alone; one warning at start names the other visible cards (only when `gpu` is unset) |
| `gpu-mode` | `peer`, `split`, `tensor` (Qwen4-35B-A3B and Mistral 5 Nano, two cards), `pool` (server) | none; required when `gpu` names two or more cards, an error with one |
| `gpu-share` | one positive number per card, in the order of `gpu` (`3,1`) | by the mode ([shares](#shares)); an error with one card |

- Cards are numbered as `nvidia-smi` numbers them. The first card listed is the main card; `all` is every visible card in order, so
  GPU 0 is the main card. When `CUDA_VISIBLE_DEVICES` is set, the numbers count within its list.
- The main card must be Blackwell (sm_120). A later card must be sm_120 too, except a peer card of sm_89 (Ada) in a build with
  `-DPEER_ADA=ON`, or of sm_86 (Ampere) in one with `-DPEER_AMPERE=ON` ([older peer card](#an-older-peer-card)).
- A number past the visible cards or a card listed twice stops the start with an error.
- **Idle cards:** with `gpu` unset and more cards visible, every model warns once at start (`GPU 1 (RTX 5060 Ti) unused; to use
  more cards set gpu (0,1 or all) and gpu-mode`), in the CLI, the server and the bench. It is a warning, not an error. Naming a
  card (`gpu 0`) is a choice and prints nothing.
- **Refused values:** `gpu: auto`, a `gpu` list without a `gpu-mode`, and per-card tuning flags are errors, with the
  valid forms in the message ([upgrading](../changelog/0.5.7.md#upgrading)).

```
gpus: peer; RTX 5090 (nvidia-smi 0) main, share 0.80; RTX 5060 Ti (nvidia-smi 1) peer, share 0.20 (bandwidth)
```

The start prints this line before the load and each card's part after it. The direct engine's `--gpu-plan` checks the model's modes,
prints the choice and shares as one JSON object, and exits. The `basalt serve` subcommand starts the Python server.

### [What fits: the plan's memory section](gpus/memory.md#what-fits-the-plans-memory-section)

#### [A start that replaces a running server](gpus/memory.md#a-start-that-replaces-a-running-server)

## Modes

- **peer:** the main card runs every layer and decodes; the other cards help. What they do depends on the model: hold and compute
  experts of a mixture of experts, read the last layers of a long prompt, or both.
- **split:** the layers are divided between the cards in order; each card holds its layers' weights and their KV cache and
  recurrent state, and a window or prompt chunk crosses from one card to the next. The cut follows the shares.
- **tensor:** every layer sharded across two cards, each holding half of every weight; both cards compute every token
  ([tensor mode](#tensor-mode)).

| Model | peer | split | tensor |
| --- | --- | --- | --- |
| [Qwen3.8-Flash-Next](../models/qwen38-flash-next.md#memory) | up to 4 cards: experts and prompt layers | up to 8 cards | refused |
| [DeepSeek-V4.1-Flash](../models/deepseek41.md#cards) | up to 5 cards: experts, a block of layers each | 2 cards | refused |
| [Hy4-flash](../models/hy4-flash.md#cards) | up to 4 cards: experts, a block of layers each | 2 cards: layers up to a cut, the rest with the head | refused |
| [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md#memory-and-cards) | up to 4 cards: experts and prompt layers | up to 8 cards | 2 cards |
| [Qwen3.8-27B](../models/qwen38-27b.md#cards) | 2 cards: the last layers of long prompts | up to 8 cards | refused |
| [Inkling 2 Mini](../models/inkling2.md#two-cards) | 2 cards: the experts that spill from the main card | 2 cards | refused |
| [ERNIE-5.5-Flash](../models/ernie55.md#cards) | up to 6 cards: experts, a block of layers each | 2 cards | refused |
| [Mistral 5 Nano](../models/mistral5.md#two-cards) | up to 6 cards: experts, a share of every layer each; an sm_86 peer with `-DPEER_AMPERE=ON` | refused | 2 cards |
| [GLM-5.3-Flash](../models/glm-5-3-flash.md#two-cards) | 2 cards: experts, a block of layers sized to the peer's room; an sm_89 peer with `-DPEER_ADA=ON` | refused | refused |

A mode a model refuses is an error that names the modes it runs, for example `gpu-mode split: GLM-5.3-Flash does not run it; it runs
peer`. More cards than a mode takes is refused with the most it takes. One mode per run.

## Request pooling

With `basalt serve --gpu 0,1 --gpu-mode pool`, the server runs one single-GPU engine per selected card. In a config file
set `"gpu": "0,1", "gpu-mode": "pool"` in the model entry. `gpu: all` uses every visible card. Each card needs room for
its own model and KV cache. The slot limit `max-running` applies per replica; a list gives each card its own, in the
order of `gpu` (`"max-running": "16,8"` runs 16 slots on the first card and 8 on the second), for cards of different
sizes. Pool mode has no `gpu-share` setting. A cold pool load may start its replicas at once (Linux, when memory
headroom covers a private copy per replica); otherwise replicas load one after another, as before.
For mistral5 and DeepSeek-V4.1-Flash, replicas whose RAM expert tier is complete (and copies-only) may
share one host-RAM backing region for the expert payload across the pool instead of one private copy per
replica (each replica still registers its own mapping of the region), so host RAM grows by one payload
plus small per-replica tracking rather than one payload per replica. A per-expert layout shares the same
way: each layer starts on a 2 MiB boundary and its experts sit at their exact sizes. A replica that is
not eligible to share, or is refused admission, keeps a private tier, as before.

Clients use the same model alias for every request. The server sends each request to the least full replica (its
outstanding requests over its slots; with equal slots, the one with the fewest) when it has no affinity, and among
replicas with room it prefers one that is reading no prompt: an engine reads one prompt at a time, so a request sent to a
reading replica waits for that read even with free slots. A session ID keeps the conversation on the last replica that served it.
Without a session ID, the default is to prefer the replica with the longest recently seen prompt prefix, unless that
replica is reading a prompt and another with room is not. Both preferences use a
less busy replica when the preferred replica is full and the other has room. Replicas tied on both load and slot count take turns receiving new session IDs.
When every replica is full, a request waits in the server's queue without a replica and takes the first slot that frees:
on its preferred replica when that one has room, else on the replica that freed it.

With `--pool-spread` (config `"pool-spread": true` in `server`), requests without a session ID go to a replica with
room, one reading no prompt first, then the one with the fewest outstanding requests. If those are equal, the longest
shared prefix still wins. Session routing
uses the same policy with or without this option. Spreading can require reading a prompt again on a colder replica.

Each response is generated on one GPU. `/metrics` reports the aggregate generation rate and each replica's GPU and
state. When the router switches to another configured model, it waits for requests on every replica to finish.

## Shares

Give one positive decimal weight per card. The engine reduces the ratio to whole numbers before normalizing the shares
to sum to 1. Equivalent inputs such as `91,37` and `9.1,3.7` therefore give the same layer cut even at a rounding boundary.
Shares stay fixed for the run. What a share divides depends on the mode.

| Mode, part | What the share divides | Default without `gpu-share` |
| --- | --- | --- |
| split | each card's bytes: its layers' weights plus their KV and state at the context and slots, and what the card holds whatever its layers; the cut is the layer nearest the shares. Without `gpu-share`, a part that does not fit moves layers onto a card with room. With `gpu-share`, a part that does not fit is refused | free VRAM at start |
| peer, experts | the experts the main card does not hold, dealt hottest first to the peers; the main card fills first. Flash-Next and Qwen4-35B-A3B then deal copies of the main card's coldest experts until the peers' room is gone | the peers' measured host links when the model measured every peer, otherwise their free VRAM |
| peer, prompt layers | the layers of a long prompt's chunk: the main card reads the first part, each card the next by share | memory bandwidth |
| peer, the main card's hot share | only with `gpu-share`: Flash-Next interleaves the hottest experts between the main card and a peer by share | off: the main card keeps the hottest |

A part that still does not fit its card is refused with the numbers (what it needs, what is free); lower that card's `gpu-share`,
`max-context` or `max-running`. A split cut that already fits is left as the share of every byte. Without `gpu-share`, one that does
not fit moves layers onto a card with room before the refusal. A peer that would hold nothing (the main card holds every expert,
or its room is gone) is refused too, with `use gpu 0`. Flash-Next and Qwen4-35B-A3B refuse a peer only when its room is gone: beside a
main card that holds every expert a peer holds copies only.

## Peer mode

- **Experts (Flash-Next, DeepSeek, Hy4-flash, Inkling, ERNIE-5.5, GLM-5.3-Flash).** Each peer holds experts the main card does not and computes their rows in
  every decode window, following the conversation like the main card's cache. The rows are the main card's kernels' rows, so where an
  expert sits does not change them. Flash-Next and Inkling deal the experts one by one, hottest first; DeepSeek, Hy4-flash, ERNIE-5.5 and
  GLM-5.3-Flash give each peer a contiguous block of layers, sized to its room - for one GLM peer that is the whole model, holding as
  many experts of every layer as its VRAM pays for (`expert homes of 288 per layer: main card 0, second card 49, RAM 239`).
- **Prompt rows.** A peer also computes its experts' share of each prompt chunk: Flash-Next balances each routed-only layer
  (below `kStreamAllMinPeer`) between the peer and main card from hardware throughput rates and host links (driver-only under `--reproducible`).
  A model whose session reads no prompt stages has no share to take, and its peer computes expert rows only - GLM-5.3-Flash is that
  model, and it asks for no prompt-staging buffers at all. Inkling prices each layer's take with the shared `peer_take` price. At
  load, an estimated row distribution decides which layers the peer prefill arena holds host copies of (filled at load); at prompt
  time, the take of a chunk is computed from that chunk's real routed rows, and the second card computes that share of the layer's
  rows; the main card runs the rest (from the spill arena where the layer is held, from its own copies otherwise). The arena is
  taken for a layer only when the second card's host link is the slower of the two and the arena's future is clearly faster; a layer
  that declines crosses to the second card as it does without it. The second card's prompt lane and its page-locked row buffers are
  opened once, on the first layer of a read that needs a non-zero share, and stay open for every read after them, until the prompt
  path is torn down; a read whose shares are all zero never opens them. If the lane cannot be opened for a layer the arena does not
  cover, the whole prompt read fails (a `basalt::log::warn` line with the reason is the operator's clue) - a large prompt can fail
  on a card that is out of room rather than run slower.
- **Prompt layers (Flash-Next, Qwen3.8-27B).** A long fresh part of a prompt is read as a pipeline over the cards while no other
  conversation decodes: the main card reads the first layers of a chunk and hands it on, a peer reads the next layers while the cards
  before it read the next chunks, and the main card reads the last chunk whole. Decode never uses the stage.
  - Flash-Next's cuts come from the shares over layers 2 to the last. With two cards and no `gpu-share`, the share's cut is the most
    layers the stage reads: after each long read the cut moves toward the main card when the stage was the pipeline's long pole
    (a `prompt split:` line says so), so a card slower than its memory bandwidth suggests does not hold the read back. A given
    `gpu-share` is kept exactly. A part shorter than a chunk, a chunk under 4,096 tokens, a
    chunk short enough to be read routed-only on a slower peer, and a prompt that arrives while other slots decode stay on the main
    card.
  - A peer's weights, prompt state and buffers go into its tier's last slots for the read, so outside a prompt decode does not change.
- **Per-operation splits (Flash-Next).** A peer whose memory is faster than the main card's takes a share of each GDN mixer and of the
  head ([the GDN split](../precision/qwen38-flash-next.md#gdn-split-across-two-cards)). The head share prices its two crossings
  at the peer card measured host link rate and the solo window width, so a peer on a narrow link takes no head share.
- **Copies of the main card's experts (Flash-Next, Qwen4-35B-A3B).** A peer fills the room left after the experts the main card
  does not hold (all of it, beside a main card that holds every expert) with copies of the main card's experts, coldest first. The
  elastic KV takes the main card's coldest slots as a context grows, in steps of any size; an expert with a copy stays on a GPU,
  where without one it would be read from RAM, and its rows are computed on the peer in the next window. A copy serves no route
  while the main card holds its expert, so an idle peer costs a window nothing, and it is the first to give its slot to an expert
  the adaptive rounds or the KV move to the peer. When the KV gives its cells back, the main card takes experts a peer holds into
  its slots again, at a lower weight than ones nothing holds. The start line says how many there are (`peer GPU 1: N experts, ...
  M of them copies`). Copies come from the RAM copy, so there are none with `peer-exclusive`. A peer shared with another service
  needs a larger `peer-reserve-mib`, since the start fills the card to it.
- **Tuning:** `peer-reserve-mib` (default 600) is the VRAM each peer keeps free beside its experts and prompt buffers: one value
  for every peer, or a comma-separated list (a JSON array in a config file) with one value per peer in `gpu` order. `peer-exclusive`
  keeps the peer's experts out of RAM when RAM is short. For Qwen4-35B-A3B, `no-prompt-split` reads long prompts entirely on the
  main card while the peer still computes its experts' rows. This helps when the peer takes longer to read its share of the layers.
  `gpu 0` keeps everything on the main card.

What a peer does and does not change:

- **Qwen3.8-27B:** a long prefill reads faster than on one card; decode stays on the main card.
- **Inkling 2 Mini:** a peer helps only when experts spill beyond what the main card's elastic copies cover. At default settings one
  card is fastest, and a peer is refused when the main card holds every expert
  ([Inkling](../models/inkling2.md#two-cards)).
- **GLM-5.3-Flash:** over the perplexity gate's real text a GeForce RTX 4070 Ti SUPER peer took 51.6% of the main tier's expert lookups
  and ran the gate 28% faster (422.4 against 586.5 s), with perplexity inside the tier's own run-to-run band - 5.5328 against 5.5217,
  where two one-card runs of the same rows agree on 92.55% of the picks. Nothing pinned, which is what a user runs,
  `basalt-bench` over two 1,200-token fixtures in alternating arms reads 15.2 against **20.1** tok/s over `conv` and
  16.8 against **23.2** over `prose` (+32% and +38%), the peer taking 48% of the lookups off the host's path. With the
  tier frozen, so the peer computes only the experts it holds, a decode run is 12.5% faster - the frozen arm
  understates the peer by 3x ([GLM-5.3-Flash](../models/glm-5-3-flash.md#two-cards)).
- **Rounding:** a peer's prompt reads differ from one card's at summation-order rounding, the
  same as any reordering of the experts' sum. `--diag-main-card-bits` makes Flash-Next's other cards compute the main card's bits,
  and the prompt stages are then bitwise ([diagnostics](diagnostics.md)).

## [Split mode](gpus/split-and-tensor.md#split-mode)

## [Tensor mode](gpus/split-and-tensor.md#tensor-mode)

## Two 16 GB cards

`gpu "0,1"` with `gpu-mode "peer"` on two cards of 16 GB (two RTX 5080s, say) has each card hold experts in what its VRAM has left. The
engine sizes the second card to leave room for its prompt buffers (about 200 MiB, computed) and `peer-reserve-mib` more (default
600 MiB, at least 128). If the start prints `prefill peer: the peer's buffers do not fit`, raise `peer-reserve-mib` (a display or
another program may be using the card) and its experts shrink by the same amount. `peer GPU 1: N experts` says how many it holds, and on
Flash-Next and Qwen4-35B-A3B how many of them are copies of the main card's experts.
For Hy4-flash on two equal 16 GB Blackwell cards, `gpu-mode "split"` is an alternative that splits both the layers' dense/KV footprint
and the expert tiers across both cards.

## An older peer card

Two older architectures can be built for the peer's kernels, each beside an sm_120 main card: sm_89 (Ada) with the
`-DPEER_ADA=ON` build flag and sm_86 or sm_80 (Ampere) with `-DPEER_AMPERE=ON` (both off by default to keep build times down). Without it, or for any other pre-Blackwell card, the card is refused at the start.
What such a peer does:

- It holds experts and computes their rows with the standard-CUDA kernels (Q8_1/Q2_0, NVFP4 and the GGUF i-quant rows, dp4a
  arithmetic), in a decode window and in a prompt's expert blocks alike. Its rows reach the main card over the host: no
  consumer card can read another card's memory, and the tier scatters them into the pinned block the main card already
  reads. A model that stages its prompts lets the peer read a share of its experts' rows in each routed-only prompt chunk; a model
  that states no prompt chunk gives its peer no staging buffers.
- It does not run the main card's work: the dense weights, the KV cache, the drafter, TMA and the FP4 tensor-core expert kernels stay
  on the Blackwell card. Flash-Next's and Hy4-flash's NVFP4 experts run on the peer through the integer NVFP4 rows (the per-16-scale
  dot of `mmq_nvfp4`); another model's NVFP4 experts are main-card only. From 1,024 rows Flash-Next's main card reads its NVFP4
  experts on the FP4 tensor cores, so Flash-Next's per-layer balancer automatically keeps light-row experts on the peer while
  spilling heavy-row experts to the main card instead of dropping the peer at a fixed token cutoff.
- Flash-Next's two-stage verify head gives the peer its share of the vocabulary (`q80p_vhead`), as on an sm_120 peer.
- Flash-Next, GLM-5.3-Flash, DeepSeek and Hy4-flash take an sm_89 or sm_86 peer (DeepSeek and Hy4-flash stage their prompt-share
  activation there too); the 27B and Inkling refuse the card (`gpu-mode peer: GPU 1 (RTX 4060 Ti) is sm_89; Qwen3.8-27B runs peer on sm_120 cards`).
  Split and tensor need sm_120 cards
  (`gpu-mode split: GPU 1 (RTX 4060 Ti) is sm_89; split and tensor run on sm_120 cards`).

Three or more cards are community-tested: the path is checked on two cards. Reports from machines with three to six cards
are welcome ([community](../community.md)).
