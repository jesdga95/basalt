# Batched decoding

How several conversations share one pass through the weights, for engine contributors. A model that follows this page gets
batched slots from the shared engine; the rest of it is the model's state and its stateful kernels.

## The idea

Every model already runs windows of 2 to 8 rows for speculative verify: the anchor and its drafts go through the weights in
one pass. The products, the experts, the head, the norms and the mixes are row-agnostic: a row's result does not depend on
the other rows of its call. A batch is the same window with rows from several conversations. Only what a row reads of its
own conversation differs:

- attention reads its conversation's K/V at its own positions;
- per-conversation state (recurrent state, short convolutions' rings, window rings, compressor state) is read and written per
  conversation;
- each conversation accepts or rejects its own drafts and keeps its own bookkeeping.

## The interface

The interface is `include/basalt/model/adapter.hpp`; the shared serve rounds (`src/program/serve/batch_round.cpp`) drive it,
from the shared engine (`session_engine.cpp`) and from a model's own serving runtime alike. Every model batches through it:
one batching path, no model-specific batching mode.

- **Sessions are slots.** A model makes one `ModelSession` per slot (`LoadRequest::sessions`). A session owns its
  conversation's state: caches, rings, recurrent state, the drafter's context, its sampler and its last logits.
- **`int batch_rows()`** is the rows one batched pass holds in all, 0 for a model that does not batch;
  **`round_rows(slots)`** the rows a round of that many slots shares among drafts (batch_rows() by default): with one
  row a slot no slot drafts, and a one-row segment's recurrent state is written in place (no state commit).
- **`decode_batch(sessions, reqs, n)`** runs the windows `reqs[i]` of the distinct sessions `sessions[i]` as one pass. Each
  session ends exactly as after its own `decode_window(reqs[i])`: its picks, its last logits, its drafter's context.
- **`decode_kept(sessions, kept, n)`**, after the accept and before any drafts: the rows each window keeps. A model that
  settles a window's state at once (a verifier that rolls the rejected rows back) commits here; by default the next
  window's position says it.
- **`draft_batch(peers, anchors, pos, n, count)`** starts the drafts of several sessions in one pass where the drafter can
  (the default runs them in turn).

### The row-tagged window

A batch window is a list of segments. Segment i is one session's window: rows `row0[i] .. row0[i + 1] - 1`, tagged with that
session and positions `pos0[i]`, `pos0[i] + 1`, ... A drafted window is a segment of several rows; a batch of plain decodes
is segments of one row each. Rows of a segment always sit at consecutive positions of one conversation, which is what the
short convolutions and recurrences need: a row's convolution reads the rows before it in its own segment, then its
conversation's ring. Arbitrary per-row tags would buy nothing (a conversation's rows are always a run) and cost every
convolution a search.

Positions and tokens are staged on the card per row, so a captured graph replays at any positions. The segment table
(which rows belong to which session, and each session's cache addresses) is fixed per composition: the sessions and their
row counts. A model captures one graph per composition and keeps the most recently used ones: 16 a slot of the start, up to 128 (`BatchShared::graph_cap`), which is what a start that charges for the graphs sets aside.

### Scheduling slots x draft rows

The shared engine schedules; a model only states its cap and its most slots (`ModelAdapter::max_slots`, the segments of one
window): a start asking for more slots (`--max-running`) is refused, naming the model and the limit. A start's windows hold
`model::batch_window_rows(slots, a slot's window, cap)` rows, the cap only at enough slots to fill it, so the buffers a window's
rows take are paid for the slots the start runs. Each round, every busy slot drafts its next window. With no more
slots than rows one pass serves every slot (`batch_confident_shares`, after ingine-batch): each slot verifies its leading drafts
while the joint of their calibrated chances stays above half the busy share of the slots, at least 2 and at most 4; past the cap
the least likely drafts beyond each slot's first 2 come off first. A lone slot takes the policy's window (`batch_shares`). A
drafter that sets its own windows' length (`own_window`: a stop rule in its chain) states no chances to weigh: each window
takes the rows it would take alone, shared max-min fairly when they do not fit (`batch_fair_shares`: the windows wanting
least served in full, the others splitting what is left), and the policy only weighs a lookup proposal against its drafts.
With more slots than rows each may take the cap and the windows are packed first fit into passes of at most `cap` rows
(`batch_groups`). A lone window runs as `decode_window`, the solo path. The engine keeps one draft policy for solo windows and
one for batch windows, whose rounds cost differently. A runtime may hold a slot out of a round (`slot_ready`, Flash-Next's
elastic KV beside a prompt read); it keeps its place.

Single-card Muse Glimmer with NVFP4 weights, NVFP4, INT8 or FP16 KV and a full DFlash block budgets eight rows
per slot for four active slots, ten for three and sixteen for two (INT8 and FP16 only). A reading slot keeps the ordinary planner.

With device-resident INT8 or FP16 KV and no adapters, an unconstrained slot can verify a tree with up to
sixteen nodes at two slots, ten at three or eight at four, including the anchor. Grammar and penalty slots can share the window with linear drafts. The attention table
maps a node's ancestors to their cache cells. Sampling counters follow depth. After the draw, the accepted
path selects the borrowed logits and the rows the server keeps. A single grid compacts those cache cells
across layers and slots, then the drafter projects the kept rows together. Linear-only rounds still project
the whole window inside the verify graph.

In a packed round, a slot can skip its next neural draft if a matching suffix of at least 16 committed tokens
supplies its entire share. A tool grammar must accept every proposed token in a preview that leaves the parse
state unchanged. The target still verifies each proposed token. Other slots can draft in the same round.

A short text part before a prompt's last token (`Request::kWindowReadMax`, a model with `prompt_fold_window` above 1) is
read as decode windows of forced rows. A batch admission leaves it to its slot (`BSlot::pend`), so many prompts share
one pass over the weights. A solo request reads the same windows itself (`read_windows`). When another slot is running
or another admission is waiting for a separate slot, a fresh short text prompt can share both parts of its read.
Its first stop must be the turn checkpoint within `prompt_fold_turn_limit`. A window ends exactly at that checkpoint
and the slot saves it before reading the reply header. Groups containing these prefix windows split at the model's
preferred width for one slot (`round_rows(1)`) so the forced rows keep the same expert plan. With all experts
resident the full batch still fits. A model can set the rows of one forced window (`prompt_fold_rows`; Mistral 5 uses
its solo read's 16) and ask to fold only beside company (`prompt_fold_with_company`): the read then goes to the slot when
the server says another request waits (`BGEN ... more=1`) or another slot still reads its prompt, and a request that
arrives alone reads in one go as before. Only a read that goes to a batch slot folds, and only a prompt that the model's
own read cuts into windows too (`prompt_fold_read_limit`; Mistral 5 returns the rows its read runs as windows, so a
longer prompt keeps reading as chunks). `prompt_fold_at` answers for the rows themselves (Muse Glimmer reads a chunk's
first 16 rows as windows, so only a tail that ends among them folds). A model whose forced rows' picks are never used
(`prompt_fold_headless`) asks for no head on them, so a window made only of such rows skips the head.
A tail past the turn checkpoint that fits the model's `first_window_rows` (`tail_in_first_window`) is not read apart: the
first decode window holds it whole, its rows before the last forced and the last one giving the first token.

## Shared code and what a model provides

Shared code never names a model (`tools/check_model_layering.sh`).

| Piece | Where |
| --- | --- |
| The session interface: `batch_rows`, `decode_batch`, `decode_kept`, `draft_batch`, `own_window` | `model/adapter.hpp` |
| Rounds, row shares by the drafts' chances, groups, per-slot accept and output, for every runtime | `src/program/serve/batch_round.cpp`, `batch_plan.hpp` |
| Slot admission and the slots' conversations | `src/program/serve/request_finish.cpp`, `request_restore.cpp` |
| The driver: `decode_batch` for any model (checks, segments, head rows, graph per composition, stream order, one sync, picks) | `model/batch_driver.hpp` (`BatchSession`) |
| A batch window's segments (rows, per-row positions and tokens) and the graph cache keyed by composition | `model/batch_window.hpp` |
| The device form of the segment table and a row's segment lookup, for any model's kernels | `kernels/window_segs.hpp` |
| Segment-aware shared kernels: attention (`gqa_decode_attn_segs`), GDN recurrence (`dec_gdn_rec_seg`) | `kernels/gqa_attn.hpp`, `kernels/gdn_window.hpp` |
| The conformance check: each session's windows alone from a fresh start against the same windows in company, bitwise | `model/batch_check.hpp`, `--diag-batch-check` |
| Serve identity and throughput across slot counts against one slot | `tools/batch_identity.py` |

### Per-slot state and shared scratch

A session holds only its conversation: caches, rings, recurrent state, the drafter's context, its sampler and its last
logits. Everything one forward call needs and drops when it ends (row buffers, activations, expert staging, attention and
product workspaces, the prompt path's chunk buffers, a drafter's tap) is the model's shared scratch, allocated once for every
session. That is safe because the engine runs one call at a time: each session call syncs its stream before it returns, and
the driver syncs every session's stream before a batch runs on the leader's. A model sizes its memory as per-session state
times the slots plus the shared scratch once, so more slots cost only their caches.

### The KV pool

Every slot reaches the whole `--max-context`; there is no per-slot share. A model may back its sessions' per-position cells
from one pool per card (`core::KvPool`): each cache reserves the address range of the whole context (`core::ElasticArray`,
one allocation granule a step) and maps it as the conversation grows, so addresses, kernels and captured graphs are those of
a contiguous cache and a row's bits do not change. The model sizes the pool at start from what its weights, the sessions' own
buffers (rings, small state), the shared scratch and the spare leave: at least one session at the whole context or every
session at its first granule, whichever is more, spilling experts only below that. The session hooks are `ModelSession::kv_back` (Refused, nothing
changed, when the pool is short), `kv_trim` and `kv_pool_line`; a model without a pool keeps the defaults and sizes every
session at the whole context.

The session runtime (`session_engine.cpp`) backs a request's prompt and first window before it reads (`admit_room`) and every
active slot's next window before each round (`next_batch_window`). A short pool parks idle conversations first, the longest
idle first, into the RAM tier (`ConversationCache::put_slot`) or only on disk, else they are dropped; then a batch admission
answers `BWAIT <slot>` and the server asks again after the next `BDONE`, no admission runs while a slot waits, and a slot
that cannot grow sits out (`slot_ready`). A parked conversation can extend beyond the KV that the
admission backed: when its restore is refused and it covers more than half of the prompt, the runtime tries to park eligible
idle conversations for it, and the admission can answer `BWAIT` too, before the prompt is read from its start. A request the pool cannot back with nothing running that could give room back
ends with `ERR context_kv_room` and the pool's own reason (`protocol.hpp`), which the server answers as it answers a prompt
over the context: a 400. When every running slot waits, the newest ends with finish `room` and keeps its
conversation, which the next round parks. Cached KV also gives way to experts: before a session backs cells, while
`kv_room_wanted` says experts that gave their room to caches (expert copies, an expert tier's slots) want it, or the grow
would send some back, idle conversations park the same way and `kv_room_take` puts the experts back on the card; a request's
start also gives the pool the cells past its prompt and first window. For the experts a conversation leaves only after
`kParkAfterBusy` seconds of work beside it (measured against decode busy time during decode windows so a long prefill
does not stall the following decode), or earlier ahead of a cold prompt when keeping it would degrade that prompt
(`prompt_preempt_wanted`: narrower chunk, cache floor breach, >50% live-cache collapse, or decode-window fallback); one no
tier keeps stays after its first refusal (dropped after `kDropRefusedAfterBusy` s of busy pressure while experts stay short),
and a copy's live source (`park_keep`, including solo slot 0) stays until the copy finishes. Nothing parks between backs: an
idle conversation stays in VRAM until a back asks for its room, as vLLM's cached blocks go only when a new block needs them.

With `--kv-pool full|N` (the server's `kv-pool` entry key) a floor of the
pool is held from start. One `core::KvReservoir` per card sits under `SharedKvPool`: `PooledKv::back` and `trim` pass it to
`ElasticArray`, which takes a granule-sized physical page from the reservoir's free pages first and creates a new one only above the
floor, and gives pages back to the floor until it is whole and to the driver above it. The model sizes the floor from its sessions'
`kv_floor_bytes` (full: every slot at the whole context; N tokens: whole conversations of the context and the rest in one), holds it
(`core::hold_kv_floor`) before the expert tier takes what the card has left, and refuses a floor that does not fit with the largest
N that does. That N leaves the card what the start still places once the floor is held (`ModelSession::kv_floor_after`: the expert
tier's least placement, `ExpertTier::least_free`, and the staging made before it) and the slots' own buffers; on a split it is the N
both cards hold, and a floor is never cut to fewer slots than `--max-running`. The tier counts a held floor free up to one conversation of the
whole context and the room it leaves beside its slots for prompt workspaces and caches (`ExpertTierSpec::kv_floor_bytes`,
`kv_floor_one_conv`), where a conversation's pages map without a floor, so a floor that fits there leaves homes, copies and extension
slots as without one; a larger one sizes the tier from the rest less and keeps the prompt workspaces' room, and the start log says
which. Without a floor the reservoir holds nothing and every page is mapped and released as before. The cells and bits are
those of the elastic pool, whatever the floor.

qwen4exp's elastic KV has no pool budget: a grow takes the card's free memory above the reserve and the window graphs'
headroom, then the expert cache's tail down to the slots a prompt chunk needs (`Engine::kv_fit_side`). Its `core::KvArena` is
the layout of a layer's pool arrays over `ElasticArray` ranges, and with a floor the arenas of a card take their pages from that
card's `KvReservoir` (`KvArena::set_card_reservoir`, opened before the first session backs a cell). The floor is held at the end
of the start (`Engine::hold_pool_floor`, from `Session::prepare`), when its room is exactly what the card can still give
(`pool_floor_room.hpp`: the pages its sessions hold, the free memory, and the cache's tail in the whole segments a shrink gives
back), so the count a refusal names starts. The cache is sized as without a floor: a floor that fits the free memory leaves the
placement as it is, a larger one takes the cache's tail (`graph_room_side`), as a conversation of that size would. While serving, a grow counts the floor's free
pages before any device memory (`kv_fresh_bytes`), and so do the ceiling and the reproducible budget. An idle conversation
does not leave VRAM for a read's buffers while every page out is inside the floor (`park_frees_vram`): its cells would go back
to the floor, not to the card. When one slot copies a shared prompt prefix from another (`Engine::slot_copy_cells`), complete
immutable VMM granules strictly below the prefix boundary are multi-mapped read-only (`CU_MEM_ACCESS_FLAGS_PROT_READ`) into
the destination's virtual range (`ElasticArray::share_prefix_from` / `KvArena::share_prefix_from`) with zero copy and zero
extra physical VRAM; empty batch slots defer KV backing until `restore()` checks for a live slot prefix so no temporary
private VRAM is allocated for the shared span, `conversation_kv_copy` copies only the remaining partial-granule tail, and any
subsequent rewind or reset into the shared range privatizes affected granules copy-on-write (flipping sole-owner granules back
to read-write in place). Only shareable ranges and reservoir-backed arrays map per granule; ordinary arrays keep one
mapping per grow. If teardown cannot establish that a mapping is idle and unmapped, its physical page stays pinned
rather than becoming available for another slot. A start with eager KV (tensor parallelism, disk streaming, `--vram-elastic`, a dense
pack, a context the base cells cover or a card without CUDA VMM) reports the floor already held. For `--kv-resident` with elastic KV,
see [Qwen3.8-Flash-Next](../models/qwen38-flash-next.md#memory).

### Adding batching to a model

1. Split the session's allocations: per-slot state in the session, the forward scratch in one object the sessions share.
2. Make each stateful kernel take a `kernels::WindowSegs` beside each segment's state: attention over that segment's cache,
   convolutions that stop at the segment's first row, recurrences from the segment's own state. Prove each with a kernel
   parity test: several conversations in one call bitwise equal to each alone.
3. Derive the session from `model::BatchSession` and write its hooks: `batch_rows` (the widest row-invariant window),
   `batch_name`, `batch_context`, `batch_shared`, `batch_stream`, `batch_reserve` (room for positions), `batch_stage` (rows'
   tokens and positions to the card, the launch bounds into the graph key), `batch_forward` (the layers over the segments and
   the head; false with an error when the window fails), `batch_take` (a segment's logits rows into its session, its
   history) and `batch_draw` (its draws, queued). Two hooks are optional: `batch_draw_together` (a host check before the
   takes) and `batch_draw_all` (every session's draw queued as one call after the takes, which then replaces the `batch_draw`
   calls); both default to false, so a model that does not write them draws slot by slot. A model whose forward only launches
   is captured by the driver, a graph per composition. A model whose host steers its forward between launches (Hy4 places its experts between per-layer graphs)
   returns false from `batch_captured`: the driver runs its forward directly every window and the model replays its own
   graphs of the stretches between. A session whose state the batch path does not cover yet returns false from
   `batch_ready`, and the batch's windows run in turn. `batch_end` (optional) runs once on every exit after `batch_stage`,
   with the status of the stream's sync after every draw (none on an earlier exit); false withholds the window's results.
4. Run the checks: `basalt --model FILE --max-running 4 --tokens-file PROMPT --diag-batch-check` (every row of every composition
   bitwise its alone run from a fresh start, and a control pass that repeats the company pass), then `tools/batch_identity.py ENGINE --model FILE --slots 1,2,4,8` (every slot's tokens, alone
   and together, equal to a one-slot engine's).

## Models on the driver

Every model batches through the shared driver and the shared rounds: no separate batching path.

- **Qwen3.8-27B and Qwen3.6-35B-A3B** (the dense stack, `src/dense`) are on the driver. A window holds up to 128 rows
  (`kBatch`, two of the window gemm's 64-row groups); a decode window's routed experts run on tensor cores whatever its rows
  (W4A16, FP32 chains, `moe_tile.cu`); its kernels read device-resident segment tables (GDN's `BatchTable` through
  `dec_gdn_rec_seg_split`, attention's `AttnBatchMeta` and per-layer `AttnSegKv` through `attn_qk_prepare_segs_dev` and
  `gqa_decode_attn_segs_dev`), which carry each segment's cache and recurrent-state addresses beside its rows. `batch_reserve`
  settles a session (the last window's GDN commit on its side stream; the driver readies every session before it waits on any,
  so the commits run side by side) and prepares its draw; `batch_stage` packs the rows' tokens, rope positions (each session's
  offset), segment table and per-layer KV addresses (`stage_batch`); `batch_forward` is the layer walk and the head over every
  row into `WindowScratch` (`batch_body`, keyed by launch shape alone via `batch_key_per_seg` and `batch_key_sessions` false);
  `batch_take` copies each segment's logits, MTP hidden and block-drafter rows into its session and updates bookkeeping;
  `batch_draw` runs its sampler (or `batch_draw_all` once for the window). The window scratch is the model's, shared by every session. A layer split runs its two cards'
  graphs itself (`batch_captured` false: `forward_batch` keeps each card's shape-keyed graphs in its model's `BatchShared`).
  The block drafter's batched pass (`draft_batch`) stays the model's.
- **Gemma 4** (`src/models/gemma4`) is on the driver. A window holds 16 rows a slot (`kRows`) up to 64 (`kBatchRows`); a pack with
  experts keeps 16 without the KV pool or with experts off the card; the attention runs a window's rows in groups of 16 (its split scratch), each group with its rows'
  segments (`KvSegs`).
- **Qwen3.8-Flash-Next** (`src/models/qwen4exp`) keeps its own serving runtime (prompt split, elastic KV arena, peer
  expert tier, conversation cache); its slots batch through the shared rounds and driver (see Retrofits).

## Retrofits

How each model sits on the driver: its state, the kernels that read it, its cap and what its sessions share.

### Inkling 2 Mini

- **State:** per visit (48 layer applications, the loop's core three times) a `VisitCache`: K/V (a window ring on sliding
  layers, a cell per position on full ones) and four convolution rings (key and value inputs, attention output, experts'
  sum), all indexed by position. The block-attention mixes, loop controllers and messages live inside one forward: no state.
  The DSpark drafter's context is per session.
- **Kernels that read state:** the attention's preparation (key and value convolutions, cache and ring writes), the attention
  itself, `post_attn` (the attention output's convolution), `moe_finish` (the experts' sum's convolution), and `mix_norm`'s
  L2 read-ahead of older cells. Each takes a segment table (`Segments` in its args: per segment its first row and its caches);
  without one (n = 0) the call is one conversation's.
- **The fused small-window attention** (1 to 3 rows, one cluster kernel) stays solo-only; a batch takes the prepare, split
  and combine kernels, which give the same bits.
- **Cap:** 320 rows (`kBatchRows`; 16 a slot below 20 slots) and 64 slots, the segments one window holds (`kWindowSegsMax`).
- **On the driver:** `batch_stage` stages every row's token and position, `batch_forward` runs the visits with each
  segment's caches, then the head over every row into the shared batch logits, and commits each session's drafter context
  from its rows of the shared tap; `batch_take` copies a segment's head rows into its session's logits; `batch_draw` samples
  with the session's own sampler into its pinned picks; Mistral 5 draws a window of one row a slot in one wide sampler call
  (`batch_draw_all`) when every slot samples a list longer than 64 and shares its settings but for the seed and draw index. With experts on the CPU, `batch_stage` takes the CPU experts'
  admission and `batch_end` gives it up at the driver's sync, withholding a window the CPU experts' abort interrupted.
- **Shared:** the forward's row buffers and expert scratch, the prompt path (its chunk buffers) and the drafter's tap.

### Hy4-flash

- **State:** MLA latent rows per sparse layer and the indexer's pooled keys (one per 4 positions), sliding-window rings, the
  indexer's rows of the last positions, the Engram history (the conversation's own tokens), the DFly2 drafter's tap, the
  sampler and the logits. Hyper-connections are stateless.
- **Kernels:** they already take a position per row (`mla_query`, the row spans of `mla_attend`); only a cache's base is per
  conversation. The batch runs each segment's cache write, attention and indexer (ring rows, pooled keys, selection) as one
  launch of its rows over its own state; every other launch takes every row. The Engram's lookups read each row's own
  history on the host.
- **On the driver:** `batch_captured` is false: the host waits for the router's ids and places each layer's experts between
  three graphs a layer. The graphs hold no session state (the per-segment launches run between them), so they are the card's,
  keyed by a row bucket. `batch_ready` is false for a session holding a picture's rotary table.
- **Cap:** 64 rows (8 a slot below 8 slots); a window wider than a session's own (8) asks the tier once for all its rows. With frozen tiers every row's
  pick and logits equal its solo window's.
- **Checks:** both with the tier frozen and its size pinned (`--diag-tier-frozen --expert-cache N`): each running slot costs
  VRAM, so an unpinned tier holds fewer experts at more slots; a frozen tier never gives its slots to growing caches (a slot
  the card cannot back waits for room; Mistral 5 keeps every slot's state free at the start of a frozen tier, so none waits for that). The serve check runs on one card: with a second card a
  prompt's experts split between the cards by measured rates, so two engine starts can differ (in turn as well); together
  equals alone on two cards too.
- **Experts:** one tier shared by every session. Most decode time goes to experts on the bus and in RAM, so the MoE caveat
  below decides whether more rows pay.

### DeepSeek-V4.1-Flash

- **State:** the window ring, the compressed KV rows and index keys of the kv-source layers, and the compressor's partial-group
  state (`st_kv`, `st_sc`): order-dependent, so a segment's rows update its own state in order, like a recurrence. Engram as
  Hy4.
- **Kernels:** the compressor and the indexer take segments the way GDN does (`dec_gdn_rec_seg`: each segment from its own
  state); the window and compressed attention take per-segment caches.
- **On the driver:** the session derives `BatchSession`, `batch_rows` 8 a slot (a decode window's `kMaxT`) up to 64 (`kMaxRows`), `batch_captured` false
  (the host places experts layer by layer, so the forward runs directly every window). Per segment: the attention through
  that session's own ops (caches, ring, compressor state: the same call as its solo window of that many rows), the Engram
  reads and projection, the DSpark feature rows. Every row: the mixes, norms, router, shared and routed experts and the
  head. `draft_batch` runs each session's DSpark block in turn (one shared drafter) and holds its drafts for `draft_end`.
- **Experts:** mostly in RAM and in the file on most machines. Batching is slower than the windows in turn when most
  experts are in RAM (the MoE caveat below): a batch's rows reach a wider union of RAM experts, and past 8 slots the 64-row cap
  trims each slot's drafts. That is a limit of the hardware, accepted for one batching path. One slot runs its solo window, the
  same code, so it is unchanged.

### Qwen3.8-Flash-Next

- **State:** per slot a session state carved like the solo session's (on one card slot 0 is the solo session): the GDN
  recurrences and convolution histories, the QSA layers' INT8 K/V (elastic: cells backed out of the expert cache's tail on
  demand) with the indexer's tails and pooled rows, and the PLE history. The drafter's K/V is the drafter's store of the
  slot.
- **Kernels:** the verifier's batch window (`Verifier::run_slot_segs`) runs segments of several slots over their own
  states, one graph per row count; a segment's rows are its slot's window.
- **On the driver:** a slot is a `Session` (`serve/session.cpp`), `batch_captured` false (the host serves each
  layer's CPU experts). `batch_forward` runs the window on the verifier, which draws every row with its slot's sampling, and
  `batch_draw` hands back the picks. A window's kept rows are committed at `decode_kept`, beside the drafts when drafts
  follow. `draft_batch` runs the draft chain of each slot that goes on, stopped by its own length rule (`own_window`, so the
  windows take max-min fair shares); when the window holds as many rows as slots, the slots likeliest to use drafts make
  them and the others only advance their draft K/V. Between rounds the runtime backs each slot's next cells (a slot whose
  cells wait for a prompt read beside it sits the round out, `slot_ready`) and steps the adaptive tier. The runtime's own
  serving (prompt split, peer tier, conversation cache, the solo loop) stays its own.
- **Cap:** Each slot contributes up to 16 rows (`kSegMaxT`) to a batch. A solo window can take up to 32 rows
  (`kVerifySegMaxT`). A batch holds up to 64 rows with host planning (`kVerifyHostMaxT`) or 256 when every expert
  is resident (`kVerifyMaxT`). The batch identity tool uses `--max-running 1` with `--kv int8` as its reference.
- **Checks:** `--diag-batch-check` runs in the serving engine, where the slots exist; a slot reads the check's prompt
  through its own windows.
- **Row invariance:** a window's CPU experts take a kernel by the window's row count, so a row's bits can depend on the
  other rows when its experts are in RAM. Solo windows against the same windows batched agree bitwise (the batch check);
  a slot decoding beside others can part from its tokens alone.
- **Gate:** no slot count slower than Flash-Next's own rounds, measured with int8 KV, a pinned expert cache and adapting
  tiers, on the bench fixtures in turn (A/B order alternated). Results are on the benchmark pages.

## The MoE caveat

Rows from different conversations route independently. With k of E experts a row, R independent rows touch about
`E (1 - (1 - k / E)^R)` distinct experts a layer: for Inkling (8 of 128) 8 at one row, 15.5 at 2, 29 at 4, 51 at 8. Draft rows of
one conversation overlap more than rows of different conversations, so 4 slots x 1 row reads more experts than 1 slot x 4
rows.

- **Experts on the card:** a window's cost is mostly fixed (launches, dense weights, attention); the union grows the expert
  reads only. Inkling's decode is far from the card's bandwidth at one row, so a batch is close to free.
- **Experts in RAM (Hy4, DeepSeek):** a RAM expert costs a bus copy or a CPU product per distinct expert touched, and the CPU
  cost grows with its rows. The union grows those directly, so a batch costs close to linear in its slots where most routed
  pairs land in RAM. Such a model still batches every round, through the same path: a batch's wider union
  raises the CPU lookups and tier drops, so it can run slower than its windows in turn did (see DeepSeek-V4.1-Flash).

## Lossless identity

- **Row invariance** is the contract every kernel in a window keeps: a row's bits do not depend on how many rows share its
  call, where it sits among them, or which conversations the others belong to. Products take a fixed reduction order per row
  whatever the column count; experts compute per (row, expert) entry; attention splits a row's keys by its own key count,
  never by the launch's bound; convolutions read only their own segment.
- **Scope:** batch identity holds when every routed expert of a token is computed on one side: all on the GPU (Qwen4-35B-A3B
  resident, any fully resident pack) or all on the CPU. A routed expert's bits depend on the kernel that computes it, and the
  GPU's and the CPU's differ in activation rounding and summation order. With experts split between VRAM and RAM (an expert
  cache, the CPU pool, the PCIe share of a wide window) a token's bits can depend on where its experts ran, which follows the
  cache's contents and history: outputs can then differ in the last bits between two runs and between a request alone and
  the same request batched. The kernels' row invariance above still holds on each side.
- **A request alone in its slot** runs the solo path: one busy slot is a group of one, which runs `decode_window`, the same
  code as one slot. Its tokens are bitwise those of one slot.
- **Concurrent requests** each give the tokens they give alone, greedy: their rows' logits are bitwise the same, and verify
  keeps exactly the greedy tokens, whatever drafts a smaller row share left in the window.
- **Sampling:** each session draws with its own sampler, counter and history, so a seeded request draws the same alone or
  beside others; in one wide call each row still takes its own seed and draw index, and its pick is the one its own call makes.
- **No new defaults:** KV formats (fp8, 4-bit) stay opt-in; batching changes no flag's default.

## Tests and bench

- **Kernel parity:** each segment-aware kernel against the same segments run one call each, bitwise
  (`<model>_kernels_parity`).
- **Batch check** (`--diag-batch-check`, `model/batch_check.hpp`): through the session interface only, each
  session runs windows of one to three rows up to its own draft limit. With drafting off it runs one row per window.
  Each session runs alone twice, reading the prompt from position 0 each time. The check reports any session whose
  results differ between these two runs. It then repeats the same windows with all sessions starting fresh and batched
  in order, in reverse order and in pairs. Every pick and each window's logits must match the solo run bit for bit. A
  window is compared only with one that followed the same windows: a session's state moves with each window it runs, so a
  solo window and a batch window run one after the other on the same state are not comparable.
  The control pass reruns the company pass from a fresh start and must match it bitwise: it shows a late commit.
- **CLI identity:** greedy tokens of the branch against main, plain and drafted (`--spec 1` and default), short and 16K
  prompts: one slot is unchanged.
- **Serve identity** (`tools/batch_identity.py`): each prompt first in a one-slot engine, then in an engine
  of N slots (`--max-running N`) alone in slot 0 and all together, one per slot; every slot's tokens must equal the one-slot run's, greedy,
  at 2, 4 and 8 slots; `--prompt-tokens N` cuts the prompts short, so they take the windowed read.
- **Throughput:** the same tool's aggregate tokens per second (every slot's tokens over the wall time from the first slot's
  start to the last one's end) at 1, 2, 4 and 8 slots, drafting on and with `--spec 1`, main against the branch, the bench
  fixtures (conv, struct, prose). Label every result with its cards and power limits. Main's numbers are the in-turn
  windows. Results live on the benchmark pages, not here.
- **CTest:** `model_layering` and the CPU tests without a GPU.
