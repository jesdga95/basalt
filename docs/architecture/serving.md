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

A prompt with multiple media blocks also checkpoints immediately before the final block, alongside the existing
checkpoint after it. Changing that block can resume from the earlier boundary; changing only the following question
can resume from the later one. Image keys include both content and token position. The checkpoint uses the model's
ordinary running-state save/restore, while positional KV cells below it remain unchanged.
A batch slot may retain this one extra media boundary through turn rotation. It shares the existing checkpoint pool
and count limit; neither reservation grows. Pool pressure can evict it, and restoration then uses a shorter valid prefix.
Text-only slot retention is unchanged. An image block is never split by either boundary.

`ModelSession::prefill_yieldable()` opts an adapter into cooperative prompt reads. `PrefillRequest::yield`
asks for a return before another chunk is queued. The adapter fills its committed token count only after all queued
work, running state and draft context have landed and shared prompt workspaces have been returned. A cancellation's
`stop` callback does not provide that guarantee. The resumed part keeps its original chunk partition.

The session driver parks a solo read in its own slot with the prompt cache enabled. A projected image block runs
to completion before a yield, including a checkpoint that ends at its boundary. The parked prefix carries the image
keys for committed rows, and the chunk partition is reused only when all image keys and token IDs match.
Batch slots retain the checkpoint at the final media block's end alongside the root and recent turn ends, so a
changed text suffix can reuse the projected rows. This anchor shares the ordinary checkpoint pool and may be evicted
under pressure. Text-only requests retain their existing checkpoint policy.
`INFO prefill_yield_media=1` allows the Python scheduler to request a yield for a prompt with embeddings.
A resumed image admission can yield again if the first turn went to the image encoder.
Before the parked read continues, newly admitted slots with zero or one output token get a turn of up to sixteen tokens, so framing tokens
can pass through the server's stream parser too. A parked partition belongs to the exact
prompt; a changed suffix can reuse its valid prefix but does not inherit the partition. The extra turn runs at most
sixty-four batch rounds, applies leading active-slot stops, and gives pending control commands their place. It is
best-effort when a slot waits for KV room. Only single-GPU Inkling reads opt in; other adapters keep their
existing prompt scheduling.

## Restored conversation buffers

When a single slot switches to a different text conversation with the disk tier off, it can transfer its
checkpoint buffers to the outgoing RAM image. The save finishes first. The image takes the buffers only
after capture succeeds and returns them if the RAM cache refuses it. The cache charges the same bytes as
for a copy. The free RAM check adds the new checkpoint entries to the capture cost and excludes the buffers
already in RAM.
A request resuming part of the live chain keeps that chain in the session.

Qwen4's outgoing conversation capture can retain host K/V buffers physically restored into the same session.
Capture reuses complete pages and index rows before the first rewritten token and copies the moving tail and draft.
The retained buffers count against the conversation RAM budget, and capture admission includes their allocation peak.
Retained captures reserve at most 256 KiB of spare payload per buffer when extending a loaded tail.
Other capture paths save fresh buffers. Disk snapshots keep the same format. After a successful restore, the loaded
image becomes reusable with the restored token extent as its initial unchanged prefix.

### Pictures and videos a conversation has read

Clients send a conversation's pictures and videos with every turn. A request's embeddings file (`GENI`) holds a head per
picture or video, with its identity (from the digest of its rows), and behind it the encoder's records. The identity stands
for the rows in the conversation's picture keys, so a picture the engine has read in an earlier request goes as its head
alone: the server neither encodes, reads nor writes its rows, and the engine allocates none. A turn then costs its new
pictures, however many the history holds.

The engine looks for the longest start of the prompt it holds before anything moves. When a picture past it came without its
rows (the conversation was dropped, or the history changed ahead of it), it answers `ERR media rows needed <place,...>`,
and the server sends the request again with those rows, from its cache or encoded again.

### Image embedding handles

The server's opt-in diagnostic `--media-cache` reuses immutable image embeddings with
`--vision dynamic`. `INFO media_cache=1` advertises `ENCM`, which writes the same
verified SVE output as `ENC` and adds an opaque `media=<handle>` to each reply.
`GENI` also accepts an `SVM1` file: its first line is `SVM1`, followed by one
handle per image in prompt order. The engine retains up to 256 MiB in an LRU.
Active requests share ownership of the rows independently of that budget.

A missing handle returns `ERR media cache miss` before prompt evaluation. The
server retries once from the immutable bytes verified when the encoder published
them, then drops the affected handles so later requests use those bytes directly.
Attaching another engine also drops handles. The verified Python bytes share the
existing image cache budget and eviction lifetime. Engines without the capability,
sidecar vision and videos retain the SVE protocol. Mixed image/video requests use
SVE for every record. With the option on, no picture goes by its identity alone. The
existing KV checkpoint policy applies.
