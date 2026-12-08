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

`ModelSession::prefill_yieldable()` opts an adapter into cooperative prompt reads. `PrefillRequest::yield`
asks for a return before another chunk is queued. The adapter fills its committed token count only after all queued
work, running state and draft context have landed and shared prompt workspaces have been returned. A cancellation's
`stop` callback does not provide that guarantee. The resumed part keeps its original chunk partition.

The session driver parks a solo read in its own slot with the prompt cache enabled. A projected image block runs
to completion before a yield, including a checkpoint that ends at its boundary. The parked prefix carries the image
keys for committed rows, and the chunk partition is reused only when all image keys and token IDs match.
`INFO prefill_yield_media=1` allows the Python scheduler to request a yield for a prompt with embeddings.
A resumed image admission can yield again if the first turn went to the image encoder.
Before the parked read continues, newly admitted slots with zero or one output token get a turn of up to sixteen tokens, so framing tokens
can pass through the server's stream parser too. A parked partition belongs to the exact
prompt; a changed suffix can reuse its valid prefix but does not inherit the partition. The extra turn runs at most
sixty-four batch rounds, applies leading active-slot stops, and gives pending control commands their place. It is
best-effort when a slot waits for KV room. Only single-GPU Inkling reads opt in; other adapters keep their
existing prompt scheduling.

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
SVE for every record. The existing KV checkpoint policy applies.
