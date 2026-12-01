# Continuous batching

How a model's requests share the card without fixed slots, for engine contributors: requests are admitted as the KV pool
has room, prompts read beside running requests' windows, and a short pool preempts the newest request instead of ending
one. It builds on [batched decoding](batching.md): the rounds, the driver and the row-tagged window are those.

## What changes for a model

- **Slots are state slots.** A model whose sessions back their cells from a pool (`ModelSession::kv_back`) has slots that
  cost their recurrent state and small buffers alone. Such an engine says `continuous=1` and runs every request in a slot,
  a lone one too (its window is the solo window), so no request moves between the solo session and a slot.
- **A slot costs nothing idle.** A session's own device buffers (the dense stack's recurrent state and window buffers, Gemma 4's
  window rings and logits) are a fixed region of the pool (`core::PooledKv::add_fixed`), mapped with its first position and
  given back with its last; its window graphs go with them and are counted in the pool's budget meanwhile
  (`PooledKv::set_unmapped`). A running slot costs at least its region and one allocation step of every cache.
- **No `--parallel` needed.** A model makes up to 64 slots (`--max-running` caps them) while the pool keeps room for a slot
  running beside a conversation of 65536 positions (the dense stack) or for one conversation of the whole context (Gemma 4);
  the pool always holds one conversation of the whole context. Requests past the slots, or past the pool, queue.
- **Admission by pages.** A request is admitted when the pool backs its prompt and first window (`admit_room`); otherwise it
  waits (`BWAIT`) for a slot's end. Idle conversations leave VRAM for it first, to RAM or disk.
- **Swap preemption.** When the pool cannot back a running slot's next window, the newest running slot is preempted: its
  cells (`save_cells`) and its running state (`running_state`) go to RAM and its pages back. A request longer than every
  running conversation that the pool cannot back preempts the newest running slots; a shorter one waits for a slot's end.
  Preempted slots resume oldest first once the pool backs them (`restore_cells`, the state written back and
  `running_restored`), and no admission runs while one waits. A swapped slot's tokens are the ones it gives unpreempted:
  the cells and the state come back as they were, and nothing is read again.
- **Counts.** After each round the engine says `INFO running=N preempted=N preemptions=N preempted_slots=...`; the server
  shows running, queued and preempted in `/v1/status` and marks a preempted slot in `/slots`.

## Row classes

A step holds two classes of rows, and each class keeps one arithmetic whatever the rows beside it:

- **Prompt rows** run a prompt chunk's path (the model's prefill kernels), in chunks of the **canonical grid**: a chunk ends
  at the next multiple of the model's chunk (`prefill_window_rows`) of the absolute position, or at the read's end. A
  prompt's chunks are the same alone, beside other requests, after a yield or a resumed read.
- **Decode rows** run the window path (`decode_window`, `decode_batch`): row-invariant products, per-segment attention and
  recurrences.

A kernel never picks its arithmetic by row count when that would change a row's bits: the dense stack's routed experts run
grouped FP4 products for prompt rows and W4A16 tensor-core products for decode rows at any count. Gemma 4 reads a prompt in
pieces of the grid in one call or one call a piece: a piece of a decode window's rows (16) runs decode windows, a longer one
the prompt path.

## Reading beside decode windows

A batch admission reads its prompt one grid chunk at a time on a worker thread while the serving thread runs the other
slots' rounds. The model's `prefill_chunk` makes its card current itself (`PrefillRequest::beside` says windows run beside
it) and shares no scratch, stream or session with decode windows. The step policy is vLLM's chunked prefill: after each
round the chunk may read `model::step_tokens(rows)` prompt tokens' worth of its layers (`model/beside.hpp`), then the next
round runs. The chunk runs at the greatest stream priority and the windows at the lowest; the chunk holds its next layers
while a round's drafts run (`beside_yield`), so short launches never queue behind its long blocks. The rounds go on whatever
waits in the engine's queue behind the read (the next request's command is taken once the read is done either way). A model
spends the budget between slices of its layers with `model::beside_take`; Gemma 4's short pieces beside windows run on a
side scratch of their own. A model that cannot read
beside windows returns 0 from `prefill_window_rows`: its reads stay exclusive.

## The hooks a model provides

| Hook | What it does |
| --- | --- |
| `kv_back(positions)`, `kv_trim(positions)`, `kv_pool_line()`, `kv_bytes()` | the session's cells from the model's pool; `core::PooledKv` and `core::SharedKvPool` do the work |
| `save_cells(kv, positions)`, `restore_cells(kv, positions)` | swap preemption, the conversation cache |
| `running_state(pos, save, rs)`, `running_restored(pos, head)` | the recurrent state's checkpoints |
| `prefill_window_rows()`, `prefill_chunk(r)` with `r.beside` | the canonical grid and reads beside windows |
| `batch_rows()`, `round_rows(slots)`, `ModelAdapter::max_slots()` | the rows a batch window holds, the draft rows a round of that many slots fills, the most slots |
| `BatchSession` hooks (`batch_stage`, `batch_forward`, ...) | the decode rows, as in [batched decoding](batching.md) |
| `draft_batch(peers, anchors, pos, n, count)` | every slot's drafts in one pass where the drafter can |

## Porting a model

1. Back the per-position caches from a `core::PooledKv` (one `add` per cache over the whole context) and implement `kv_back`
   and `kv_trim` on it; size the pool at start from what the weights, the slots' own state and the scratch leave.
2. Make `prefill_chunk` read on any thread: its own scratch, streams and product contexts; `core::OnDevice` at its entry.
3. Cut prompt chunks on the canonical grid and pick prompt-row arithmetic by class, not count.
4. Pace a beside read: between slices of layers, wait on `beside_credit` and `beside_yield` (`model/beside.hpp`).
5. Batch the drafter's steps across sessions (`draft_batch`).
6. Run `--diag-batch-check` (it runs the mixed-step check too: a prompt read beside rounds, every window bitwise its solo run)
   and the serve identity with prompts arriving mid-decode.
