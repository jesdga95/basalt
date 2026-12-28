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
  layer of its own and the same head. It chains up to three drafts. Solo timed decoding can shorten a
  chain after a miss or a weak first pick. Eligible unseeded requests can sample a draft from up to
  four rescored candidates. The target checks every proposal and corrects for the draft probabilities.
- **Vision:** Pixtral: 30 layers of 2,048 wide on 14 x 14 patches with 2D rotary positions; each 2 x 2 block of patches
  merged to one row and projected to the model's width. A picture's rows stand in for its `[IMG]` tokens, one row of
  `[IMG_BREAK]` closing each line and `[IMG_END]` closing the picture. Pictures keep their aspect ratio, up to 1,540
  pixels a side.

## Prompt and decode

- **Prompt processing** normally switches from decode windows to chunks above 320 rows. A fully resident
  tensor pair (TP2) switches above 32 rows. With peer expert storage, the threshold rises to 1,024 rows
  when the GPUs start with at least 75% of all experts and the peers hold at least a quarter of a layer's
  experts. Later expert moves leave this decision unchanged. `--reproducible` and `--diag-tier-frozen`
  keep the peer threshold at 320 rows. The same thresholds apply to a separate final tail.
  Short reads can share batch windows with other requests. A short solo read may keep a ready set
  of decode copies instead.
- **Prompt passes** let adjacent chunks of up to 16,384 rows share a sweep over the experts. Each chunk
  keeps its own residual streams and positions. If one chunk cannot fit, the engine halves the width and
  retries the extra streams at that width. When room permits, a final piece above the window threshold
  and up to 4,096 rows can join the last pass in a separate, smaller buffer.
  With several slots, chunks end on the 16,384-position grid. When no slot is decoding,
  the server can hand over several chunks in one pass, even after a cached prefix or an image.
  Grouping a tail into a prompt pass can change [where rounding occurs](../precision/mistral5.md#where-each-stage-rounds).
- **Routed reads** let a short prompt or a single remaining chunk use the CPU pool alongside a discrete
  GPU. Each layer sends back its choices. The busiest experts move to the card and the pool computes the
  remaining pairs in RAM. The engine compares measured transfer and compute times with the cost of
  staging a full pass. A fast link can favor a full pass even for short prompts.
  This needs a single GPU, all off-card experts in RAM, and enough space for the routed buffers
  (about 160 MiB of host memory). The startup log explains when the driver cannot pin enough memory.
  Integrated devices, fixed diagnostic placements and reproducible runs keep the ordinary pass.
  [The precision notes](../precision/mistral5.md#where-each-stage-rounds) explain how routing affects rounding.
- **Long text reads** can use the empty tail of an already backed, private GPU KV allocation
  for more prompt streams. With a 1M context and at least 524,288 new rows, eligible passes
  of two to four 4,096-row chunks can share staged experts across two passes. A guard chunk
  separates the live cells from the borrowed space. The last pass keeps its usual shape.
  At depths above 524,288, eligible attention panels sample keys to set a cutoff, score all
  visible keys and keep candidates as they go. A row with too few candidates or an overflow
  falls back to full selection.
- **Prompt reuse** saves intermediate checkpoints for repeated text, appends and edits. With enough
  slots and scratch space, a staged read can save a midpoint in the last pass of a long document.
  An early edit may require a full read.
  A single text session with GPU-resident KV can share immutable storage between branches in the RAM cache. After an edit,
  only intact rows before the affected draft key can be reused. The cache counts the whole allocation
  once and still checks available RAM for a full capture. Restores finish on the session stream before
  the next write.
- **Verification** can use 32 positions for a single text session at `--spec 4` on one card, with peer
  experts or in tensor mode. Without thread-block clusters the drafter makes the same greedy pick
  in separate steps. A long suffix match or a repeating record supplies up to 31 proposals after the
  anchor. Repeated fields can also supply tokens from nearby records with the same structure. The neural
  draft limit stays at three. A confident chain can match a previous passage and extend to 8 or 16 positions.
  A partial acceptance replays only the kept prefix from the recorded inputs. The remaining proposals
  are discarded. Batched sessions retain the ordinary per-session width.
- **Memory pressure** limits long history windows to 16 positions while the RAM guard is active. If a cached
  32-position window takes over 1.5 times its rolling average after off-card misses, the next four windows
  also use that limit. Then the engine retries full width. The policy uses request-local observations.
  It cannot prevent the first stall or distinguish paging from other delays.

## Memory

The projections, the head and the caches sit on the main card. The embedding stays in RAM. With ample RAM, the card
can cache copies of experts held in RAM (about 270 of 512 a layer on a 32 GB card). With less RAM, the shared expert
tier can give some experts a permanent home on the card.

If the startup log shows expert homes on the main card and long prompts fall back to decode windows, a smaller
`--expert-cache` can leave room for prompt staging. This can move more experts to the file tier and slow decode.

- **Startup** can prepare the resident MXFP4 layout one layer at a time while later weights load. This
  requires one slot, MTP, an SM 120 device, compatible CPU workers and independent RAM and GPU homes.
  The draft layer keeps its original layout. An unsupported exponent restores the original target layout.
- **Decode** runs the resident experts on the card while the worker pool handles the remaining rows.
  When all experts reside on the main card, decode skips the host hand-off until a placement change
  moves experts off the card. Such windows count one hit per selection per row, including rejected
  rows. With a host hand-off the counters count each distinct expert once per layer and window.
  With one slot, one GPU and automatic placement, spare VRAM can hold extra copies of draft experts and
  frequently missed routed experts. The main table changes only after the transfers complete. A prompt or
  growing KV cache can reclaim the copies. The extra copies stay off for fixed budgets, file-backed
  refills, integrated devices and `--reproducible`.
  With multiple slots, automatic placement on a discrete GPU can also keep completed copies
  of the draft layer and up to four early routed layers. Prompt staging and KV growth can reclaim them.
  A long prompt can reuse a finished staging bank to refill the drafter while the last layer runs.
  If the split buffers do not fit, the ordinary staging path stays available.
- **File-backed experts** can load into RAM on demand during a decode window on a single discrete GPU.
  For each layer, the CPU pool starts on resident experts while the engine reads the missing ones in
  parallel. When choosing which expert to replace, the engine can weigh both how often and how
  recently each expert was requested. A failed read ends the request with an error.
  On Linux these reads bypass the OS file cache unless `--resident-budget-gib` leaves enough free RAM
  to cache all the experts still on disk. If the entire file fits in RAM at startup, the engine can
  use the file cache directly.
- **Prompt staging** normally copies off-card experts two layers ahead. With peer GPUs, the first router
  queues only layer zero. Each layer launches its expert products before queuing the next transfer.
  A single text chunk above 10,240 rows on one slot uses the same schedule when the remaining experts
  are in RAM and the pass has no draft refill. A long read that starts with a packed SDSA router can
  load its kernel before the dense blocks so the first transfer can overlap their work.
  Eligible shorter chunks can reuse complete layers from decode and transfer only
  the missing experts they need. Eight warps group routes by expert in stable pair order. Two small
  offset tables track ready and late experts. With enough independent transfers, a pool with AVX-512, VNNI and
  VBMI can compute small groups using the device's quantized inputs.
  The host takes up to eight rows per active worker, capped at 128 rows per layer. Unsupported groups and
  interrupted batches run on the GPU. Peer and file transfers stage all off-card experts in each layer.
  Direct peer transfers use dedicated `cudaMalloc` staging outside the borrowed tier.
  The engine can shrink the chunk size or fall back to decode windows when staging space runs out.
  When the GPU holds permanent expert weights, the engine tries to keep room for prompt staging.
  As the KV cache grows, it releases temporary expert copies first. If needed it can then use the
  staging allowance while keeping `--vram-reserve-mib` free.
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
- **Context:** the cache is small: the DeltaProduct state does not grow, and each attention layer (the MTP block's too) keeps
  one FP8 row of 528 bytes and one indexer row of 132 bytes a position. The pool's cells take about 6.4 KB a position:
  16,384 positions 106 MiB, 262,144 positions 1.6 GiB, 1,048,576 positions 6.4 GiB, besides 201 MiB of state a slot.
  `--kv int8` stores the attention rows as int8 with the same scales and bytes instead of FP8. With one slot on one card,
  beside a peer, or in tensor mode, automatic expert copies can use the space for cells beyond 32768 positions until
  the conversation needs it (a peer primary only when its card supports lazy VMM backing for the KV array). The
  engine checks that the full context fits at startup. Fixed placements and expert homes still reserve the full amount.
  Extra copies can speed up decode, but reclaiming their space for a long prompt can delay the first token.
- **Host KV (`--kv-resident host`):** keeps the small indexer keys in VRAM and backs the larger SDSA KV rows in pinned host
  RAM mapped via NVIDIA host NUMA VMM, staging them incrementally during prompt prefill. At `--max-context 1048576` with
  `--kv fp8`, this shrinks the KV pool from `5,581` to `1,361 MiB` (`-4.12 GiB`), freeing VRAM for more resident expert homes
  (e.g., `133` -> `185` experts/layer on a 32 GiB card). Tradeoff: reads over PCIe add latency during long-context prefill
  and decode (~`10%` prefill and ~`14–31%` decode slower depending on placement and context length), so use it when you need
  more VRAM for experts or longer contexts rather than peak single-slot speed.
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
  thinking or answer as text. In a stream, each call is sent when the next call
  starts or the reply ends. At a normal stop, missing or malformed arguments, including non-finite numbers and a key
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
  and not loaded. With one slot and three drafts, greedy lookup can use a longer window when the KV pages are
  already mapped. On one card it can propose up to 31 tokens from a matching suffix or a repeating sequence in
  the reply, including cycles and numbers that advance by a constant step. Unless `--reproducible` is set,
  a repeating row can also follow the numeric tokens in the last 2,048 prompt tokens when the previous
  three identify a unique next numeric token. For a table with several changing fields, three completed
  rows can identify the input columns in the last 4,096 prompt tokens. The mapping must be unique and
  agree with the start of any unfinished row. The model verifies every token and keeps only the matching
  prefix. This multi-field lookup is limited to greedy decoding without a grammar.
  Eligible sampled requests can still extend single-series matches.
- `--kv fp8|int8`: the attention cache's rows (default fp8).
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
