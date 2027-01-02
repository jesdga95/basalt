# Mistral 5 Nano

Mistral's **Mistral 5 Nano Preview** ([Hugging Face](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
under the Mistral 5 Ecosystem Open-Weight License, a modified MIT: see the checkpoint's `LICENSE.md` for its commercial
terms): 95B parameters, about 7B active a token, text and images. Runs with the same command as any model:
`basalt serve PACK`. What it supports next to the others: [models](index.md).

## Pack

The pack is [jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) on Hugging Face:

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

Or build it yourself from Mistral's consolidated release (`consolidated-*.safetensors`, `params.json`, `tekken.json`):

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./Mistral-5-Nano-Preview
python3 tools/convert/convert.py \
  --checkpoint ./Mistral-5-Nano-Preview \
  --out models/Mistral-5-Nano-Preview-MXFP4.basalt \
  --workers 16
```

`--no-vision` leaves the image encoder out. The pack is 55.15 GiB with vision.

- Routed experts: MXFP4 as released (the release's E2M1 values and power-of-two scales, packed bit-exact), each expert
  one blob of its up rows and its down rows (no gate).
- Projections the release stores with power-of-two scales per 32 values (attention, shared experts, dense MLPs, the
  indexer's queries, the MTP input projection): MXFP8 with those scales, one rounding from BF16. The DeltaProduct
  projections and the output head: MXFP8 with the smallest power-of-two scale per 32 values, one rounding from BF16.
- Routers, latent projections, decay and beta projections, the indexer's keys and head weights, the token embedding and
  the vision tower: BF16 as stored. Norms, convolutions, residual logits and router biases: F32.
- The tokenizer (Tekken) and the model's settings come from `tekken.json` and `params.json`.

## Architecture

The `mistral5` architecture (code in `src/models/mistral5`):

- **Residual:** three streams. Each sublayer reads a normed mix of them and writes its update back through learned
  read, write and retain weights (a stream forgets at most a tenth a sublayer).
- **Sublayers:** 72 in a fixed pattern: 32 DeltaProduct mixers, 8 sparse attention layers, 28 expert layers (each run
  right after the mixer before it) and 4 dense MLPs.
- **DeltaProduct:** a linear-attention state per head, three Householder steps a token, a short causal convolution in
  front, a gated group norm behind. Its state is the cache: its size does not grow with the context.
- **Sparse attention:** 16 query heads of 256 over one key and value row a position, no rotary positions. A small
  indexer (4 heads of 128) scores every earlier position and the attention reads the best 2,048 of them.
- **Experts:** 512 a layer, sigmoid router, top 10. The experts work in a latent of 768 values: the input projected down,
  each chosen expert's up rows, a capped squared ReLU, its down rows, the weighted sum normed and projected back up,
  beside a shared expert.
- **Head:** the final norm and an untied output head. A one-request decode window that needs only a greedy pick, a list of
  at most 64 tokens, or a `min_p` of 0.001 or more with no `top_k` and no `top_p`, scores every row from a 2-bit copy (240 MiB
  on the card), then exactly the rows that can be picked, with a margin ([precision](../precision/mistral5.md)).
  Other requests, batch windows, log probabilities and grammar redraws read the whole head. The start skips the copy where
  the experts, or a given `--expert-cache`, would not fit beside it.
- **Drafter:** the release's MTP block: the anchor's embedding beside the model's last state, one attention and expert
  layer of its own, the same head; it chains up to three drafts.
- **Vision:** Pixtral: 30 layers of 2,048 wide on 14 x 14 patches with 2D rotary positions; each 2 x 2 block of patches
  merged to one row and projected to the model's width. A picture's rows stand in for its `[IMG]` tokens, one row of
  `[IMG_BREAK]` closing each line and `[IMG_END]` closing the picture. Pictures keep their aspect ratio, up to 1,540
  pixels a side.

## Prompt and decode

- **Prompt:** a read longer than 320 rows on one card or with off-card experts, 1,024 rows beside a peer when the cards start
  with most of the experts (at least 75% of all, and at least 25% of a layer's on the peers), or 96 rows on fully resident TP2
  runs in chunks of up to 16,384 rows. A pass takes the rows of up to three full chunks, in as many chunks as the room beside the buffers
  (counted as they are allocated) holds residual streams for, about 0.56 GiB a full chunk; when a full chunk cannot fit,
  more, smaller chunks share it. Each layer stages its experts once for the pass while each chunk keeps its own residual
  streams and positions. If even one chunk cannot fit, the engine halves its width and tries to fit the extra streams
  again at that width.
  A final tail of up to that many rows stays on the decode windows. `--reproducible` keeps the 320 rows on fully resident TP2
  and, with `--diag-tier-frozen`, beside a peer too.
  A last piece above that, of up to 4,096 rows, is not counted among the three chunks: it joins the read's last pass as one more
  chunk, with a stream of its own sized to it (at most about 0.14 GiB), so it does not make a pass, and a sweep of the staging, of its own.
  With every off-card expert in RAM on one card, a read of at most one chunk (also a tail that joins no pass) can be a
  routed read. Each layer's choices come back to the host first. The experts with the most rows are copied in and the CPU
  pool computes the others from RAM, as it does for a decode window, split by the measured link and pool times so that
  both end together. While the card works towards a layer's choices the link already brings the experts that layer most likely
  needs, by the reads before, as many as fit into the time the link was free there. The mixer beside the experts reads the same
  input, so it runs while they arrive.
  The expert copies on the card stay where they are. The engine reads a prompt this way when the times
  it measured (the link, the pool, the card) and the experts its earlier reads chose put it below the time to copy every
  off-card expert in. A pass's copies have their own measured time, as they run back to back, and what the last pass borrowed from the
  card's copies counts among them. A slow link makes that true for most reads, a fast one for short reads only. Until a read was routed
  the engine has only a pass's time to go by, which holds the copies too: so the first read of up to 2,048 rows is tried as one,
  once the pool has computed anything, which the first reply after a start sees to. A length the estimate refuses is tried again now
  and then. The choices, the rows and the pool's results need about 160 MiB of
  RAM, which the start takes once from what the experts leave above the reserve, and `--gpu-plan` counts there. No expert gives up
  its place for it: with less left the log says so and every read copies the off-card experts in. So does every read of a start
  that held all experts on the card, also when the KV later takes some of their places, and of a card that shares the host's memory.
  A layer the driver did not page-lock is routed too, its copies timed by themselves. What the driver still backs is asked first: where
  that is less than the routed reads page-lock at the start, or a driver that refused a layer does not tell, the reads stay passes. The
  log gives the reason whenever they do.
  With more than one slot the chunks end at multiples of 16,384 positions wherever the read starts. While no slot decodes, the server
  hands the read over a pass at a time rather than a chunk at a time, so its chunks share passes as with one slot.
  The MXFP8 projections are W8A8 products on the FP8 block-scaled tensor cores (activations rounded to E4M3 per 32 values); the experts are grouped by expert on the
  int8 tensor cores against their MXFP4 bytes in place; the DeltaProduct state is kept as the rows go. Shorter reads run
  as decode windows.
- **Decode:** windows of up to 16 rows by default; one configured slot drafting three tokens verifies up to 32 rows
  in one-card, tensor, and peer modes. The projections read their weights once a window, the experts run grouped by
  expert, the attention splits each row's chosen keys in chunks and merges them, so a row's result does not depend on the
  rows beside it: drafting gives plain decoding's tokens. Where the fused greedy pick cannot run (a device
  without thread-block clusters), the drafter takes the same pick unfused instead of failing the window.

## Memory

The projections, the head and the caches sit on the main card. The embedding stays in RAM. With ample RAM, the card
can cache copies of experts held in RAM (about 270 of 512 a layer on a 32 GB card). With less RAM, the shared expert
tier can give some experts a permanent home on the card.

If the startup log shows expert homes on the main card and long prompts fall back to decode windows, a smaller
`--expert-cache` can leave room for prompt staging. This can move more experts to the file tier and slow decode.

- **Decode:** the card computes its resident experts from a table of their weights. When all experts are on the main
  card, windows skip the host hand-off and the copy of routing choices to the CPU. If the tier gives up slots,
  subsequent windows resume the hand-off as needed. Fully resident windows count one hit per selected
  expert per verification row, including rejected rows. The host path counts each distinct expert once
  per layer and window. Absolute lookup counts can therefore differ with drafting. The card itself counts the
  fully resident windows for the console's expert map. Rows routed to the CPU pool go
  through mapped memory while the card computes its own. When there is room for copies, experts a conversation keeps
  routing to can replace cached copies of experts it stopped using.
  For sustained drafting on one discrete GPU with automatic placement, spare VRAM can
  temporarily hold the drafter's remaining RAM experts, then those of up to four early routed layers.
  Each layer switches over after its copies finish. Prompt staging, KV pressure and sleep return the space.
  Fixed expert placement, file-backed experts and `--reproducible` disable these copies.
- **Experts in the file:** on one card with its own memory, the window that needs such an expert reads it into RAM, in
  place of the expert of that layer the CPU was asked for longest ago. A layer's reads run side by side while the CPU pool
  computes its experts already in RAM; each late one is computed as it lands. If a read fails, the request ends with an
  error. These reads go around the OS file cache, unless `--resident-budget-gib` leaves enough free RAM to cache every
  expert left in the file ([on Windows](../platforms.md#windows-limitations)). A start with the free RAM to keep the whole file
  cached computes these experts from there instead.
- **Prompt:** a chunk reads every expert on the card. Each layer's off-card experts are copied to staging on the card
  two layers ahead of the products. Experts on a second card travel directly when peer access and a test copy succeed,
  otherwise through a page-locked host buffer. When direct peer copies are active, staging uses `cudaMalloc` memory outside
  the borrowed arena when free memory above the tier floor allows it, falling back to the borrowed arena when memory is tight.
  The expert hidden rows reuse the mixer's projection buffer, and DeltaProduct and
  sparse attention share scratch because only one runs in each block. The buffers and staging can borrow VRAM from
  cached copies until decode starts. Expert homes stay in place. If even a 512-row chunk cannot fit, the engine
  returns the borrowed memory and reads the remaining rows in smaller decode windows. This is slower and logs a warning.
  When experts keep homes on the main card, the tier reserves room for at least an 8,192-row chunk plus the staging of
  the experts off the card (two layers' copies ahead), as DeepSeek41 and ERNIE55 do for their homes, and
  elastic KV growth tries to leave that room free above `--vram-reserve-mib` (less what an open prompt's buffers already
  hold), shrinking cached copies first, and uses that room down to `--vram-reserve-mib` rather than refusing a
  conversation when no borrowable copies remain;
  16,384-row chunks run when more free memory is available. On a card where the reserve does not fit beside every
  expert, fewer experts keep VRAM homes and the rest move to RAM or the file tier; `--expert-cache` still caps the homes
  exactly. A card holding only copies keeps no such room: a prompt borrows the copies.
  For text-only loads with one GPU and one running slot, if even two layers of staging cannot fit after loading the weights,
  the planner skips the prompt reserve and can keep expert homes for decode. Prompts then use decode windows.
  The context budget and VRAM floor still apply. With `--vision dynamic`, the planner keeps the staging reserve
  because the image encoder can borrow VRAM from expert copies but cannot borrow it from fixed homes.
- **Repeated documents** can use one extra checkpoint in a single text session with room for at least four checkpoints
  (`--prompt-cache` at least 4) and `--prompt-cache-root` from 1 to 256. On the first read of a single user turn, the
  server saves the prefix through the newline before a final line of 4 to 64 tokens that contains `?` or starts
  with `Task:`, `Query:` or `Request:` followed by one space and text, as in `Task: Return the invoice total.` The prefix must
  span at least 384 tokens from the user marker and the newline must end a token. After restoring a system prompt of
  at least 256 tokens, the server saves a repeated prefix of at least 256 more tokens when the changed suffix is
  1 to 128 tokens long. A later question can reuse that prefix if the tokens match exactly. This uses an existing cache slot and can change
  prompt chunk boundaries, so reproducible mode skips the extra checkpoint.
- **Edits near the end of a document** can reuse an earlier pass with `--late-edit-checkpoint` (off by default).
  This requires the repeated-document settings above, a spare checkpoint block, no separate system checkpoint
  and no RAM or disk conversation tier. On a first read from the start, the server can save one completed pass
  covering at least 32,768 tokens with 8,192 to 49,152 tokens left before the question. This adds a synchronous
  copy of the running state to host memory even if the document is never edited. The server also keeps the
  prefix IDs. After an edit beyond that point the unchanged prefix can be restored and the revised document
  reused for another question. With the option off, ordinary document checkpoints work as before.
- **Context** Each sparse attention layer stores a 528-byte FP8 or INT8 row and a 132-byte FP8 indexer row
  (padded to 144 bytes in the pool). With either format, MTP adds a 1,024-byte BF16 row and its own indexer row.
  `--kv nvfp4` rotates keys and values with a Hadamard transform and stores each layer's row, including MTP, in
  288 bytes. The indexer stays FP8. See [precision](../precision/mistral5.md) for the quality cost.
  With FP8 and MTP, the pool uses about 6.4 KB per position (106 MiB at 16,384 positions, 1.6 GiB at 262,144
  and 6.4 GiB at 1,048,576) plus 201 MiB of fixed state per slot. When parking a
  conversation previously restored into the same slot and retained buffers fit the cache budget and host RAM floor,
  Mistral 5 reuses the restored cell buffers up to 16 tokens before the prior tail (covering the MTP row rewritten at
  `pos - 1`) and copies only the tail delta, in both `--kv-resident host` and packed VRAM layouts. With one slot on one card or
  in tensor mode, or beside a peer, automatic expert copies can use the space for cells beyond 32768 positions a slot until
  a conversation needs it (a peer primary only when its card supports lazy VMM backing for the KV array). The
  engine checks that the full context fits at startup. Fixed placements and expert homes still reserve the full amount.
  Extra copies can speed up decode, but reclaiming their space for a long prompt can delay the first token.
- **Host KV (`--kv-resident host`)** keeps the indexer keys and a 4-way set-associative cache of 16,384 rows per layer
  in VRAM. Each slot uses about 67 MiB for the row cache with FP8 or INT8 (83 MiB with MTP), or 37 MiB with NVFP4
  (41 MiB with MTP). The full SDSA KV rows live in pinned host RAM
  mapped via NVIDIA host NUMA VMM. The engine stages them incrementally during prompt prefill. At `--max-context 1048576` with
  `--kv fp8`, this shrinks the KV pool from `5,581` to `1,361 MiB` (`-4.12 GiB`), freeing VRAM for more resident expert homes
  (e.g., `133` -> `185` experts/layer on a 32 GiB card). Tradeoff: reads over PCIe add latency during long-context prefill
  and decode (~`10%` prefill and ~`14–31%` decode slower depending on placement and context length), so use it when you need
  more VRAM for experts or longer contexts rather than peak single-slot speed. With multiple slots on non-TP2 VMM starts, the
  shared KV pool cap grows lazily across slots up to `slots × max_context` (startup still reserves one context), so pinned
  host RAM grows with live conversations within the host RAM budget. It is also accepted with `--gpu-mode peer` (where the
  peer holds only experts, with indexer keys on the main GPU and SDSA rows in pinned host RAM), with the same
  speed-for-VRAM tradeoff.
- **Reserve:** 512 MiB of the card stay free beside the copies (`--vram-reserve-mib`), for the kernels loaded at their
  first launch, the prompt products' pools and the graphs. When RAM holds all experts and only some copies fit back
  after a prompt, the tier leaves room for kernel modules without reserving the session a second time.

### Lending VRAM

With one running slot and a segmented, unfrozen expert cache, the server advertises `vram.elastic` in
`GET /v1/status`. Send `{"reserve_mib": 5376}` to [`POST /v1/vram`](../running.md#lending-vram-post-v1vram)
to ask for 5376 MiB of free space on the main card. Wait for the resize to apply before starting the other
workload. Send `{"reserve_mib": null}` after it finishes to return to the startup reserve.

Raising the reserve above the startup value first backs the slot's full context. A large context leaves fewer
expert copies to lend and can make the request too large. While the reserve is raised, prompt staging borrows
from the remaining copies one layer at a time. Long prompts can slow down or fall back to decode windows.
The reserve is a free-memory target at resize time. Other processes can use that memory.

## Chat format

The v15 Mistral format: `[SYSTEM_PROMPT]`, the tools as JSON in `[AVAILABLE_TOOLS]` and the reasoning effort in
`[MODEL_SETTINGS]` before the first user turn, `[INST]` user turns, the reply's reasoning between `[THINK]` and `[/THINK]`,
tool calls as `[TOOL_CALLS]name[ARGS]{json}`, and tool results in `[TOOL_RESULTS]`. Earlier replies keep their reasoning.
Consecutive user messages are one `[INST]` turn and consecutive assistant messages one reply, their texts a blank line
apart. A user turn of text and then one picture is rendered with the picture first. A system message after the first is a
`[SYSTEM_PROMPT]` of its own in its place, also after a reply or a tool result, where the release's tokenizer refuses one.

- Reasoning effort: `low`, `high` (the default) and `max`. `minimal` is `low`, `medium` is `high`, `xhigh` is `max`. The
  model always reasons first; `none` asks for `low`.
- Tool calls: one `[TOOL_CALLS]name[ARGS]{json}` per call, several in one reply; the reply's thinking comes back as
  `reasoning_content` and the calls as `tool_calls`, whole or streamed. `tool_choice` `required` or a named function opens the
  call for the model; `none` leaves the tools out of the prompt. When the request offers no tools, a call stays in the
  thinking or answer as text. By default, in a stream, each call is sent when the next call
  starts or the reply ends. A streaming request with `stream_tool_args: true` instead sends `tool_start` and argument
  deltas as the model writes them. The final call is still validated; a malformed or cut call can therefore have
  partial deltas without becoming a completed tool call. Only JSON `true` enables this; other values leave buffering in place
  and produce one server warning. Non-streaming requests always send the validated call whole. At a normal stop, missing or malformed arguments, including non-finite numbers and a key
  repeated in one object, fall back to answer text, as does a call naming no tool of the request. If all calls were
  rejected and one swallowed a second `[TOOL_CALLS]` and `[ARGS]` control-token
  header, the server leaves the rejected calls out of the retry prompt, keeps the preceding reasoning and prose,
  and asks the model to try again once. Neither fragment runs. A valid call anywhere in the reply prevents the retry.
  The retry needs room for the note and at least 64 more tokens, with no forced call or stop strings.
  If the retry stops or hits the token limit without an answer or a call, the original rejected text appears once.
  If the server already closed the thinking block, it keeps the text fallback. Quoting the same characters
  as ordinary text is fine.
  The server drops a call cut short by the token cap. A call with no parameters needs an explicit `{}`.
  While a call is buffered, Chat Completions sends empty deltas and Messages sends `ping` events to keep the stream alive.
  With `stream_tool_args: true`, the argument deltas themselves keep the stream alive.
- Structured output: a `json_schema` response format writes the request's schema into `[MODEL_SETTINGS]` beside the effort,
  and `json_object` the schema of any object or array, as the release's tokenizer does. The grammar holds the reply to the
  format as before.
- Stops: `</s>` ends a reply. Sampling options are the server's (`temperature`, `top_p`, `min_p`, `seed`, penalties, `logit_bias`,
  `stop`); greedy is `temperature` 0.

## Vision

`--vision dynamic` is the one image mode: the encoder runs in the engine, on the main card, with its weights (3.1 GiB) staged in
page-locked RAM; a picture borrows up to 0.85 GiB of the card from the expert copies while it is encoded and gives them back
when the answer starts. `--vision cpu` and a GPU number (the sidecar) are refused; without `--vision` a request with an image
gets a 400. A picture is read at its own aspect ratio, up to 1,540 pixels a side, one row of the model's width for each 28 x 28
pixel cell, so a 448 x 336 picture is 192 rows plus 12 line breaks, and a 1,316 x 1,080 one about 1,900.

With one configured slot and experts on a peer, two pictures of the same shape can share an expert pass with the text
between them. Each picture and the text must be longer than the active decode-window cutoff and use the same rounded
chunk width. If a cache checkpoint falls at the start of the second picture, only the first picture and text share
the pass. The next read owns the second picture. Short text, different widths and insufficient workspace keep their
separate reads.

Checked on a short set of pictures (shapes and colours, printed text, a chart, a CPU graph, a diagram, a 56-pixel square): every
answer names what the picture shows; two pictures in one turn keep their order; a picture in an earlier turn is answered from two
turns later; decode speed after the pictures is within a few percent of what it was before them. `tools/mistral5_vision_gate.py`
runs them against a server; the encoder's rows against a float32 reference of the tower
([precision](../precision/mistral5.md#where-each-stage-rounds)) with `tools/mistral5_vision_parity.py`.

## Long prompts

A passphrase hidden in numbered filler text and asked for at the end came back exactly at about 100K, 250K and 1,035,000
tokens of prompt (at 10%, 50% and 90% of the filler at the first two, 30% at the last), greedy, with `--max-context` set to the
length. `tools/mistral5_long_gate.py` runs it against a server. The DeltaProduct layers carry no cache that grows with the
context, and each sparse attention layer reads its best 2,048 keys, so a long read costs the cells above and a prompt-read
rate that falls with the length.

## Two cards

`--gpu-mode peer` puts the experts on up to five peer cards beside the main one; the speed tables below use one peer. With
one peer it holds every layer's experts it has room for. With two or more, each peer holds a share of every layer's experts, the
bytes it would hold in a block of layers, so a layer's work runs on all the peers at once. A layer split (`--gpu-mode split`) is not available, and a start that asks for it or for a seventh card is refused.
A peer trades activations with the main card over PCIe on every token, so its link sets what it adds: the tables below have
both cards on PCIe 5.0 x8, where the peer adds about 7% to conversation decode, and a [community run](../community.md) with the
peer on PCIe 4.0 x4 (6.8 GB/s) decoded 17% slower than the main card alone.

`--gpu 0,1 --gpu-mode tensor` splits every layer between two cards ([tensor mode](../configuration/gpus.md#tensor-mode)): half
the DeltaProduct heads and half the sparse attention's query heads on each (the KV and indexer rows whole on both), half the
MLP and shared-expert rows, the latent up-projection by its inner dimension, and the output head in 128-row stripes. The
draft head is split the same way, its spare context rows on the second card. Each routed expert lives whole on one card or
the other (the hot ones, half the drafter's layer on each), every expert stays in pinned RAM, and the first card's CPU pool
computes the ones neither card holds. Both cards read every token; the sums cross over P2P, or pinned host memory when CUDA
reports no peer access (`--diag-tensor-link host|p2p` picks one). It runs one slot (`--max-running 1`), no batch windows,
no `--vision` and no `--kv-pool`; with the drafter it needs the subset draft vocabulary (not `--draft-vocab none`).
For an unseeded sampled request the drafter draws its drafts from the draft-head distribution (top-4 screened
candidates per shard) and the verifier accepts them by speculative sampling; seeded and greedy requests keep the
top-1 draft path, so replay stays reproducible.
`mistral5_tp2_parity <pack>` checks it against one card (it skips without two GPUs).

On Windows the RAM experts are pinned through host VMM, and the shared mapping's limit follows the cards' free memory
(`(free - 512 MiB) x 24`). A peer filled to its reserve leaves room for only part of the RAM tier, and the layers left pageable
are copied to the main card at about half the rate in every prompt chunk and keep their experts on the CPU in decode. So with
one peer and the default `--peer-reserve-mib`, the start leaves the peer enough extra headroom for the limit to cover the RAM
tier, or as much of it as the host budget allows (the log line `peer headroom for prompt copies: N MiB extra`). On two 16 GB
cards that is about 550 MiB, 174 fewer experts on the peer. An explicit `--peer-reserve-mib` is used as given.

With ample RAM the main card holds copies only, made from RAM. Beside a peer, RAM also holds the hottest experts the peer homes, as many a
layer as the main card has copy slots and the free RAM at the start has room for, so every copy slot fills and the main card serves more
lookups itself. That takes more RAM (the start line "RAM expert tier" gives it); a start with less free RAM holds fewer, and says so.

## Flags

- `--max-context N`: default 8,192, 1,024 up to 1,048,576 (the model's training length; there is no scaling to go past it).
- `--spec N`: the verify window with the MTP drafter (default 4: the anchor and three drafts); below 2 the drafter is off
  and not loaded. A request that runs alone can use a longer window for greedy lookup when the KV pages are already mapped.
  On one card or beside a peer it can propose up to 31 tokens (15 with several slots) from a matching suffix or a repeating
  sequence in the reply, including cycles and numbers that advance by a constant step. In tensor mode at `--spec 2` or `3`,
  a greedy request without a grammar or script filter can verify up to 15 repeating-series drafts (ordinary suffix copies
  keep the one- or two-draft cap); at `--spec 4` tensor mode keeps its existing adaptive caps. On one card, unless
  `--reproducible` is set, a repeating row can also follow the numeric tokens in the last 2,048 prompt tokens when
  the previous three identify a unique next numeric token, and three completed rows can identify a table's input
  columns in the last 4,096 prompt tokens (the mapping must be unique and agree with the start of any unfinished
  row). The model verifies every token and keeps only the matching prefix. Sampling and grammars keep the ordinary window.
- `--kv fp8|int8|nvfp4`: the attention cache's rows (default fp8).
- `--diag-tensor-link host|p2p`: with `--gpu-mode tensor`, the link the two cards' sums use (default: P2P when both cards
  have peer access, else host memory).

## Speed

`basalt-bench`, `--kv int8`, `--seed 1`, the default `--max-context`, one request at a time, each row a cold engine (the mean of
two runs). RTX 5090 at 400 W alone, and with an RTX 5060 Ti at 180 W as a peer (`--gpu 0,1 --gpu-mode peer`).
Decode, tok/s (the fixtures are `conv`, `struct` and `prose`):

| Cards | Drafter | Conversation | Structured output | Prose |
| --- | --- | ---: | ---: | ---: |
| 5090 | off (`--spec 0`) | 269 | 269 | 271 |
| 5090 | MTP (`--spec 4`, the default) | 401 | 1,770 | 372 |
| 5090 + 5060 Ti | off (`--spec 0`) | 255 | 255 | 252 |
| 5090 + 5060 Ti | MTP (`--spec 4`, the default) | 366 | 1,222 | 367 |

Prompt read, tok/s (the same tool and flags, the default drafter, `-p 16384` and `-p 65536`):

| Cards | 16K tokens | 64K tokens |
| --- | ---: | ---: |
| 5090 | 14,565 | 15,986 |
| 5090 + 5060 Ti | 13,730 | 15,894 |

The 5090 alone is the faster choice on this PC, whose RAM holds every expert: the smaller second card slows decode and the 16K
read. Drafted conversation rows move by about 5% between two runs.

The 5060 Ti alone (`--gpu 1`, same flags) decodes 87 / 86 / 87 tok/s without the drafter and 115 / 503 / 109 with it, and reads a
16K prompt at 5,627 tok/s.

### FP8 and NVFP4 with MTP

One RTX 5090 at 475 W, `--spec 4`, 131,072 positions, 15 CPU workers and the same frozen expert placement
(220 GPU copies per layer on average). Each row is a fresh engine in run order, with `basalt-bench --seed 1`,
the three decode fixtures and `-p 16384` (14,856 actual prompt tokens with this tokenizer). Values are tokens/s.
The single-slot pool, including 201 MiB of fixed state, used 1,023 MiB with FP8 and 691 MiB with NVFP4.

| Run | Cache | Conversation | Structured output | Prose | Prompt read |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | FP8 | 144.3 | 143.2 | 209.7 | 10,295 |
| B1 | NVFP4 | 155.7 | 137.4 | 208.3 | 10,281 |
| B2 | NVFP4 | 155.9 | 137.8 | 208.7 | 10,288 |
| A2 | FP8 | 144.4 | 142.2 | 208.7 | 10,295 |

NVFP4 gained 7.9% on conversation and lost 3.6% on structured output. The structured replies differed
(7,447 tokens with FP8 and 7,680 with NVFP4), and draft acceptance fell from 92–93% to about 90%.
Prose and prompt read changed by less than 1%. Frozen placement leaves the saved memory unused.
See [cache quality](../precision/mistral5.md#nvfp4-cache-quality) for the precision cost.
