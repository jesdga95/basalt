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

With four active slots, single-card Muse Glimmer with NVFP4 weights and KV and a full DFlash block packs up to eight
rows per slot. With three active slots on the same start, each can use up to ten rows. This keeps both rounds within
32 rows. A reading slot keeps the ordinary planner.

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
longer prompt keeps reading as chunks). A model whose forced rows' picks are never used (`prompt_fold_headless`) asks
for no head on them, so a window made only of such rows skips the head.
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

## [Models on the driver](batching/models.md#models-on-the-driver)

## [Retrofits](batching/models.md#retrofits)

### [Inkling 2 Mini](batching/models.md#inkling-2-mini)

### [Hy4-flash](batching/models.md#hy4-flash)

### [DeepSeek-V4.1-Flash](batching/models.md#deepseek-v41-flash)

### [Qwen3.8-Flash-Next](batching/models.md#qwen38-flash-next)

## [The MoE caveat](batching/models.md#the-moe-caveat)

## [Lossless identity](batching/models.md#lossless-identity)

## [Tests and bench](batching/models.md#tests-and-bench)
