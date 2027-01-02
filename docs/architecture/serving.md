# Persistent serving

`Runtime` (`state.hpp`) holds what every model shares: the input, the conversation chain, the slots. `Request`
(`request.hpp`) runs one request's phases in order. A model answers through their virtual calls, which run per request,
per command or per batch window; `Request::decode_loop` (`decode_loop.hpp`) is instantiated once per model, so a window
pays no indirect call. `Flow::next` returns to command dispatch; `Flow::error` ends serving; `Flow::quit` runs shutdown.

| Concern | Implementation |
| --- | --- |
| Lifecycle and shutdown | `runtime.cpp` |
| Command dispatch and scheduling | `commands.cpp` |
| Input framing, tokenization and watchdog | `protocol.cpp` |
| Request order | `request.cpp` |
| Request keys, token ids and grammar | `request_parse.cpp` |
| Prompt limits | `request_image.cpp` |
| Which source holds the prompt's start, and the model's own pieces for the same bytes | `request_restore.cpp`, `prefix_anchor.hpp` |
| Prompts held by handle and what each slot holds of them | `prompt_handles.cpp` |
| Sampling setup, turn and root parts | `request_prefill.cpp` |
| The window's order | `decode_loop.hpp`, `reply_rows.hpp` |
| The batch slots' rounds: windows, shared rows, groups, accept, drafts | `batch_round.cpp`, `batch_plan.hpp` |
| Completion, slot admission and reports | `request_finish.cpp` |
| A model that offers only sessions | `session_engine.cpp` |
| The console's figures once the server sends `STATS` (XSLOT, XMAP, INFO cards=) | `console_stats.hpp`, `commands.cpp` |

A model with its own serving derives from both classes in its own folder; see `src/models/qwen4exp/serve/`.

The protocol text and error paths are shared contracts with the Python server and the benchmark client. A structural
change preserves those contracts and is checked against a frozen engine with fixed expert placement, including batch
slots, cancellation and conversation restoration.

On the Python side, `ProcessEngine` keeps the admission queue and its locks across restarts.
Each launch gets an `EngineRun` with its own pipes, write lock, reply queues and telemetry.
Readers and outstanding solo requests stay attached to that run through shutdown. If a pipe
is still blocked when shutdown stops waiting, the last reader closes the streams when it exits.

Every line a request waits in is ordered by its `priority`, then by arrival. In the line for prompt reads, a much shorter read
of the same priority can go first. Pictures and videos are encoded as if `priority` were 0.
A reply can need another engine pass. That pass goes before the other requests of its priority. Until it runs, no new
request takes the reply's slot unless it is more urgent. If the client stops reading the stream between two passes, the slot is
free again after `Reply.KEEP_S` seconds. A pass that already waits for the engine keeps the slot until it runs or its request ends.
A request waiting for a free batch slot keeps its place while sending a heartbeat every ten seconds.
It holds neither the slot lock nor the control channel during a heartbeat. Client cancellation wakes the
waiter without waiting for another request to finish.

When `SessionRequest` reports a fatal model read, KV admission or checkpoint error directly,
`ERR engine_exit: <message>` tells the server to retire the run before waking the caller and
any batch slots. The server does not replay the failed request. The next request waits for
teardown before starting a fresh child. A prompt refused for lack of room still gets an
ordinary request error and leaves the engine available.

## Shared prompt admission

An engine with several slots, at least two prompt checkpoints, and a transferable slot-copy path (either direct adapter `copies_cells()` or an enabled RAM tier via `--conversation-cache-mib`) advertises `INFO prefix_min=N`; otherwise it advertises `INFO prefix_min=0` so followers do not wait.
The minimum is the larger of the configured root boundary and its default. Shorter prompts retain ordinary admission.
`PHEAD` compares immutable held token arrays on the input thread, independently of the model's control lines.
`PFREE` also frees the held prompt handle there so freeing precedes the next hold even while the model reads a prompt; slot partial-owner release still runs on the main loop.

The Python scheduler records pending prefixes in handle order. A request waits only for an earlier compatible request
with a longer reusable prefix than any already ready one. Compatibility includes the session and pinning boundary,
control-vector and thinking keys, and the immutable media bytes. A request at most half its leader's length keeps the
ordinary shorter-prompt yield priority, and one that already holds the start itself waits for no one's. Waiting followers own no control lock, busy slot or admission ticket, emit
keepalive heartbeats, and wake on cancellation, failure, readiness or a new engine generation. A yielded leader keeps
its prefix claim while unrelated work runs. A shared start is ready once the leader's read has passed it, all of the
prompt at the first output token; deferred prompt windows can still be pending at admission. Restarting registers fresh
leaders before acquiring control again.

Held-prompt permits use the engine's existing handle-table bound. They last until the owning process receives `PFREE`,
including retries and restarts. A request waiting for a permit remains cancellable without holding control or a slot.

Long prompt reads keep the exact common boundaries of other prompts already held when the read starts, leaving lone requests
unsplit so ordinary prompt chunking stays unchanged. Periodic sharing cuts use the stride checkpoint budget without displacing a declared system root or turn ends.
Folded tails restored from a shared prefix stay within `round_rows(1)` when that width is below `batch_rows()`. Boundaries never split an
image. A late arrival may therefore reuse a shorter checkpoint than its full common prefix, but never an approximate
token or media match. Checkpoint eviction and insufficient memory remain ordinary cache misses.

Session adapters copy positional cells through `ModelSession::copy_cells_from`; the matching running checkpoint then
restores rings, recurrences, position metadata and draft context, followed by token history. Eligibility is a pure check
of owner, geometry, devices, valid extents and mode. A shared copy plan drains both owners, backs the destination before
writing, and drains every queued transfer before returning. Host-authoritative streamed cells use the RAM path.

The existing `--diag-batch-check` also checks native session copies. One source reads the prompt; every other slot copies
its current checkpoint and then the same checkpoint after the source continues. Each copy must reproduce the running
checkpoint, greedy picks, full float logits and native logprob bits. Outputs are read before the next session can replace
shared head buffers. The report names both cases and the maximum logprob difference; an unavailable native logprob hook
fails this phase. A mode without positional copies reports that the phase did not run.

Adapters implementing `copies_cells()` share prefixes directly across slots with no extra flag. For adapters or modes that cannot copy directly (for example host-streamed cells or models without direct slot copy), enabling `--conversation-cache-mib` lets the RAM tier capture an active checkpoint once and share that image.
Parallel restores return borrowed RAM images, including deepest-checkpoint and live matches. The return uses the usual
global byte budget and slot accounting; an existing image replaces the loan only if it covers every restorable boundary.
Returning a loan preserves displaced branches sharing only a shallow root. New captures still remove superseded turns.
A borrowed image can stay in the cache while its receiver runs. When the receiver's conversation is parked and replaces that
image, the park can take over its K/V buffers (see Restored conversation buffers). A sole slot keeps its existing
exchange policy. Disk readers retain their existing ownership and lifetime, and incompatible running-state layouts are
discarded before use.

A prompt with multiple media blocks also checkpoints immediately before the final block, alongside the existing
checkpoint after it. Changing that block can resume from the earlier boundary; changing only the following question
can resume from the later one. Image keys include both content and token position. The checkpoint uses the model's
ordinary running-state save/restore, while positional KV cells below it remain unchanged.
A batch slot may retain this one extra media boundary through turn rotation. It shares the existing checkpoint pool
and count limit; neither reservation grows. Pool pressure can evict it, and restoration then uses a shorter valid prefix.
Media boundaries do not change text-only retention. An image block is never split by either boundary.

A client that keeps only its last pictures, such as an agent that sends its last few screenshots, takes one out of the
history with every new one. Its prompt then changes at that picture's message, in front of both media boundaries, and only
the system prompt is left to resume from. Where a prompt parts in this way from a conversation held here, the read also
stops where the message with the next picture begins, at least `--prompt-cache-root` tokens on, so the next step resumes
there. This state is kept as a stride and takes no place of a turn's checkpoint. A chat that only appends messages has no
such stop.

`ModelSession::prefill_yieldable()` opts an adapter into cooperative prompt reads. `PrefillRequest::yield`
asks for a return before another chunk is queued. The adapter fills its committed token count only after all queued
work, running state and draft context have landed and shared prompt workspaces have been returned. A cancellation's
`stop` callback does not provide that guarantee. The resumed part keeps its original chunk partition.

The session driver parks a solo read in its own slot with the prompt cache enabled. A projected image block runs
to completion before a yield, including a checkpoint that ends at its boundary. The parked prefix carries the image
keys for committed rows, and the chunk partition is reused only when all image keys and token IDs match.
Batch slots retain the checkpoint at the final media block's end alongside the root and recent turn ends, so a
changed text suffix can reuse the projected rows. This anchor shares the ordinary checkpoint pool and may be evicted
under pressure. Text-only requests use the shared-prefix policy above.
`INFO prefill_yield_media=1` allows the Python scheduler to request a yield for a prompt with embeddings.
A resumed image admission can yield again if the first turn went to the image encoder.
Before the parked read continues, newly admitted slots with zero or one output token get a turn of up to sixteen tokens, so framing tokens
can pass through the server's stream parser too. A parked partition belongs to the exact
prompt; a changed suffix can reuse its valid prefix but does not inherit the partition. The extra turn runs at most
sixty-four batch rounds and applies leading active-slot stops; a slot preempted for KV room does not hold it. Before a read that
yields inside a chunk (single-GPU Inkling) the turn gives pending control commands their place. A read can also park at a
chunk's end (BYIELD), on any adapter with a chunk grid, more than one slot and the prompt cache on. On a model without
cooperative reads such a read gets the turn on the terms of a fresh read (slots running, a model that reads between rounds,
at least `prefill_between_min_rows` or a window of rows left), and like a fresh read's turn it lets control commands wait.

## Restored conversation buffers

A parked image and the slot's checkpoints hold the same running states: a park and a restore share those bytes instead
of copying them, with any number of slots. A pending save finishes before the park. Code that writes to a shared state
gets its own copy first. The RAM budget counts a shared state once for each parked checkpoint or live state that holds
it. The free RAM check adds only the checkpoint entries and their token ids to the capture cost.

Qwen4, Muse Glimmer, and Mistral 5 outgoing conversation captures can retain host K/V buffers physically restored into
the same session. Qwen4 reuses complete pages and index rows before the first rewritten token; Mistral 5 reuses the
restored prefix up to 16 tokens before the prior tail (covering the MTP row rewritten at `pos - 1`) in both host-VMM
and packed VRAM layouts and copies only the moving tail.
The retained buffers count against the conversation RAM budget alongside the capture peak (so keeping reuse requires
headroom for both the retained image and the capture peak, plus other parked conversations).
Retained captures reserve at most 256 KiB of spare payload per buffer when extending a loaded tail. If the retained peak
would exceed the RAM tier budget or host RAM floor, or if `--kv-resident host` growth, idle parking, or disk restore
hits host RAM pressure, the server drops the optional retained buffers and falls back cleanly.
When a required RAM-only park would already release retained K/V, its optional stride checkpoints may
use the room left after that release. The checkpoints cannot cause a release or displace another park.
Other capture paths save fresh buffers. Disk snapshots keep the same format. After a successful restore, the loaded
image becomes reusable with the restored token extent as its initial unchanged prefix.
With more than one slot an image restored from RAM returns to the cache for other requests. The cache records which image
each session was restored from and the first token the session has rewritten since. When another request displaces that
conversation from its slot, the park reuses the image's buffers up to that token instead of dropping them. The park copies
the whole conversation in these cases:

- The image has left the cache or its deepest checkpoint has rotated out of the outgoing chain.
- The session's cells were overwritten.
- The RAM budget or the free RAM needs the image's bytes for the new capture.
- The slot was idle when it was parked.

### Pictures and videos a conversation has read

Clients send a conversation's pictures and videos with every turn. A request's embeddings file (`GENI`) holds a head per
picture or video, with its identity (from the digest of its rows), and behind it the encoder's records. The identity stands
for the rows in the conversation's picture keys, so a picture the engine has read in an earlier request goes as its head
alone: the server neither encodes, reads nor writes its rows, and the engine allocates none. A turn then costs its new
pictures, however many the history holds.

If the engine rejects a named media file with `bad embeddings file`, or the model sees portrait photos on their side,
check the engine version in `/props` (`build_info`). Releases before 0.11.0 cannot read the `SVI1` header, and an engine
older than the server may not turn a photo by its EXIF tag. Install the matching release binaries or rebuild the engine
when updating the Python server.

The engine looks for the longest start of the prompt it holds before anything moves. When a picture past it came without its
rows (the conversation was dropped, or the history changed ahead of it), it answers `ERR media rows needed <place,...>`,
and the server sends the request again with those rows, from its cache or encoded again.

When the same picture appears several times in a batch, `--debug` reports the encoding time once.
Later uses of those rows show `cache=hit ms=0.0` and keep the picture's token count and canvas size.

With batch slots a model says when other conversations may go on while a request's pictures are encoded (`encode_turns`):

| `encode_turns` | Their windows run | Used by |
| --- | --- | --- |
| `None`, the default | once all the pictures are encoded | |
| `BetweenImages` | before each picture; a video is one piece | Qwen4-35B-A3B on one card |
| `InsideImage` | every few layers of the encoder, in a video too | Muse Glimmer on one card |

Unless it is `None` (`INFO encode_yields=1`), an encode also gives way as a long prompt read does. The server weighs it in
tokens, and sends `EYIELD` when a request under half of that, or one with a priority below 0, waits. The engine ends the encode with the pictures or video
groups under way and answers `ENC YIELDED <n>`; the server admits the other request and then sends the rest. A video's
frames stay in RAM until its encode goes on.

A request's pictures go to the engine in commands of up to 64 pictures and 32 megapixels (three A4 pages scanned at 300 dpi).
Each command has the time limit of 300 s for itself. Before each one the server adds up the tokens of the pictures it knows.
Once they alone are more than the context, it refuses the request without encoding the others.
`/v1/messages/count_tokens` encodes them all.

A picture weighs the prompt tokens its size makes, by the model's `image_tokens` (`INFO image_tokens_mp` for a megapixel, at most
`image_tokens_most`), or 2,048 where the size is not known. A video weighs 32,768.

### Image embedding handles

The server's opt-in diagnostic `--media-cache` reuses immutable image embeddings with
`--vision dynamic`. `INFO media_cache=1` advertises `ENCM`, which writes the same
verified SVE output as `ENC` and adds an opaque `media=<handle>` to each reply.
`GENI` also accepts an `SVM1` file: its first line is `SVM1`, followed by one
handle per image in prompt order. The engine retains up to 256 MiB in an LRU.
Active requests share ownership of the rows independently of that budget.
When `INFO media_references=1` is advertised, a mixed embeddings file can contain `SVH1` image references
(two little-endian uint32 fields for magic and handle length, followed by 1–256 handle bytes) beside video
identity records. Images keep their canonical hashes across image-only and mixed requests. A video already
held by KV needs only its identity header; a missing image handle or video prefix asks for the verified rows
before generating output. The server retains the ordinary image manifest path for image-only requests.


A missing handle returns `ERR media cache miss` before prompt evaluation. The
server retries once from the immutable bytes verified when the encoder published
them, then drops the affected handles so later requests use those bytes directly.
Attaching another engine also drops handles. The verified Python bytes share the
existing image cache budget and eviction lifetime. Engines without the capability,
sidecar vision and videos retain the SVE protocol. Mixed image/video requests use
SVE for every record. With the option on, no picture goes by its identity alone. The
existing KV checkpoint policy applies.
