# Muse Glimmer 1.5

Meta's Muse Glimmer 1.5 30B (Apache-2.0): text, images and video, with Meta's DFlash 2 drafter. Runs with the same command
as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md). Rounding and quality:
[precision](../precision/museglimmer.md).

## Pack

`Muse-Glimmer-1.5-30B-NVFP4.basalt` ([Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt), 17.98 GiB),
or build it from Meta's NVFP4 release and its `assistant` checkpoint (the drafter) with `tools/convert/convert.py
--checkpoint DIR --drafter DIR` (16.24 GiB without `--drafter`). Every tensor in it is the release's bytes, the vision
tower's included, and `convert.py --verify` checks that ([model file](../model-file/museglimmer.md)).

### STQ packs

On one card you can [use a separate LoRA trained on another quantization](../configuration/adapters.md#using-a-lora-with-another-quantization)
of the same Muse Glimmer checkpoint.

Dense STQ-Trellis (`PAIR1`) packs use Hadamard-rotated trellis coding and adaptive per-projection mixed-bitrate
allocation directly from `meta-models/Muse-Glimmer-1.5-30B` BF16 (1.50 to 4.00 bpw, type IDs 192..212 in the `stq`
section) while keeping the token embedding, output head (`1.41 GiB`), norms, ViT-G/14 vision tower (`1.61 GiB`) and
DFlash 2 drafter (`1.74 GiB`) in their original formats ([model file](../model-file/museglimmer.md#stq-packs),
[precision](../precision/museglimmer.md#stq-packs)). They run on a single card or across cards with `--gpu-mode split`,
including `--spec 16`, `--max-running` continuous batching, and `--vision dynamic`. Published on
[Hugging Face](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) (4-tier lineup):

| Pack | Avg bpw *(MLP / Attn)* | Text weights | File size | Target GPU tier |
|---|---:|---:|---:|---|
| `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` | 3.59 *(3.50 / 4.00)* | 11.93 GiB | 15.32 GiB | 24 GB / 2× 16 GB split *(or 1× 16 GB `--spec 0`)* |
| `Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt` | 3.09 *(3.00 / 3.50)* | 10.47 GiB | 13.86 GiB | 16 GB all-in *(+DFlash 2 + Vision + 128K KV)* |
| `Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt` | 2.59 *(2.50 / 3.00)* | 9.00 GiB | 12.39 GiB | 12 GB *(text + 128K KV)* / 16 GB *(all-in + 256K+ KV)* |
| `Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt` | 2.09 *(2.00 / 2.50)* | 7.54 GiB | 10.93 GiB | 12 GB all-in *(+DFlash 2 + Vision + 128K KV)* |

Each `.basalt` file bundles both the `1.74 GiB` DFlash 2 drafter (loaded only when `--spec > 0`) and the `1.61 GiB`
vision tower (staged in pinned host RAM with `--vision dynamic`, falling back to pageable RAM if pinning fails, `0 GiB` idle VRAM). Prefer `--kv int8` (`~0.31 GiB`
at 32K, `~0.95 GiB` at 128K) over `--kv nvfp4` to preserve STQ fidelity:

```sh
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt --gpu 0,1 --gpu-mode split --kv int8 --max-context 524288 --spec 16 --vision dynamic
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt --gpu 0 --kv int8 --max-context 131072 --spec 16 --vision dynamic --vram-reserve-mib 300
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt --gpu 0 --kv int8 --max-context 131072 --spec 0
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt --gpu 0 --kv int8 --max-context 131072 --spec 16 --vision dynamic --vram-reserve-mib 300
```

### 8-bit packs

`tools/convert/convert.py --checkpoint BF16_DIR --drafter DIR --vision-from NVFP4_DIR` builds an MXFP8 pack (type 46) from
Meta's BF16 checkpoint: the token embedding, the head and every layer's projections rounded to E4M3 codes with a
power-of-two scale per 32 values, the norms as the checkpoint stores them. The BF16 checkpoint's tower is not converted:
the vision tower comes from the NVFP4 release named by `--vision-from` and the drafter from its own checkpoint, both byte
for byte as in the NVFP4 pack (30.14 GiB with both). It is served with the same command and the same options; the engine
takes the format from the pack's tensor types ([model file](../model-file/museglimmer.md#8-bit-packs),
[precision](../precision/museglimmer.md#8-bit-packs)). It is closer to the BF16 model than the NVFP4 pack (mean KLD 0.0084
against 0.0493) and decodes at about half the speed ([speed](#8-bit-and-nvfp4-packs)).

## Architecture

The `museglimmer` architecture (code in `src/models/museglimmer`): 52 layers, 6,656 wide, dense.

- **Attention:** 32 query heads, 2 key/value heads of 128. Every fourth layer (3, 7, ..., 51) attends every position with
  no rotary positions; the other 39 attend a window of 2,048 with NeoX rotary positions. Queries and keys pass a weightless
  RMS norm, the queries scaled by a learned constant; a sigmoid gate per query channel on the attention's output.
- **MLP:** SwiGLU, 19,968 wide.
- **Norms:** centered RMS norms (weight 1 + w) before and after the attention and the MLP; the embedding's rows pass a
  weightless RMS norm.
- **Head:** 202,048 tokens, softcapped (`20 tanh(x / 20)` after a fixed scale).

## Arithmetic

- **Weights:** every product reads the release's NVFP4 codes, E4M3 scales and FP32 tensor scale as stored.
- **Decode:** the projections and the head read their weights once per window of up to 16 rows against bf16 activations;
  the attention splits each row's keys in chunks by its own position on the fp16 tensor cores (the query as two fp16 terms)
  and merges them, so a row's result does not depend on the rows beside it. A global layer has at most 56 to 64 chunks, the
  count whose blocks take the fewest waves a chunk on the card; a split over several cards takes its main card's.
- **Prompt:** chunks of up to 4,096 positions (or 2,048, below), ending on a grid of that size (a piece that ends within its chunk's
  first 16 rows runs as a decode window), so a prompt's rows get the same arithmetic in one call or in parts, unless a
  part ends within a chunk's first 16 rows. Two cards that overlap the chunks of an NVFP4 or STQ pack (`--gpu-mode split`) use
  chunks and a grid of 2,048; STQ overlaps its plain reads, while chunks that take drafter taps do not start the next
  chunk early. Every product runs W4A4 on the FP4 tensor cores: the MLP's activations
  rounded to NVFP4 with the release's static input scales (the SwiGLU and its rounding in one kernel), the attention
  projections' (the normed residual, the gated attention) with per-token scales. The attention runs flash style on the
  fp16 tensor cores. A global layer sums 32 channels of a score and one tile of values in fp16 before adding the
  partial sums in fp32. A window layer sums in fp32 throughout. The chunk does not run the head.
- **Chunk of a `--kv-resident auto` start:** the engine tries 4,096, 2,048 and 1,024 rows in order. It uses the
  largest chunk that leaves room for every global layer in VRAM. If all three would spill, it uses 4,096
  rows for throughput. Available VRAM and the reserve still determine whether the full cache fits.
- **Prompt precision, measured:** rows whose context was read as a prompt (every 32nd assistant row of the quality
  suite's conversations, 10,151 rows, `--kv int8`), against Meta's BF16 model and against the NVFP4 release
  as vLLM serves it (mean KLD over the top 256 / its p99 / same top-1):

  | prompt attention projections | vs BF16 | vs the NVFP4 release in vLLM |
  | --- | --- | --- |
  | W4A4, per-token scales (this path) | 0.0612 / 0.691 / 92.32% | 0.0430 / 0.472 / 93.60% |
  | A16 (the release's recipe) | 0.0534 / 0.618 / 92.77% | 0.0354 / 0.383 / 94.37% |

  Decode is A16 either way.
- **STQ packs (`PAIR1`):** decode windows (`T = 1..64`) decode trellis weights on the fly against FP16 activations using
  overflow-safe FP16 block-MMA accumulation with FP32 outer folding, preserving exact 32-bit row identity across batch and
  window widths, CUDA graph replay, and `--gpu-mode split`. Prompt chunks run block-scaled MXFP8 (`mxf8f6f4`, FP32
  accumulation) with row-invariant chunk splits and alias STQ activation scratch onto dead attention buffers. On a two-card
  split, INT8 prompt reads stage the cache to fp16 as the NVFP4 pack does, and a longer read unpacks weight strips on a
  side stream into two scratch banks, overlapping the next strip's unpack with the current MXFP8 product.

## Memory

Weights 14.6 GiB on the main card (26.8 GiB for an 8-bit pack). Each slot's caches: the 39 window layers keep rings of
6,144 positions (the window and a chunk, 4,128 with the smaller one, 234 MiB with fp16 keys and values), and the 13 global layers grow with
`--max-context`, up to 1,048,576:

| `--kv` | per position (13 global layers) | a cell (a layer's keys, or values, at one position) |
| --- | --- | --- |
| `fp16` (default) | 13 KiB | 512 bytes |
| `int8` | 6.9 KiB | 272 bytes: 256 signed codes, an fp16 scale per 64 channels |
| `fp8` | 6.5 KiB | 256 bytes, unit-scale E4M3 |
| `nvfp4` | 3.7 KiB | 144 bytes: 128 bytes of E2M1 codes (two channels a byte) and 16 E4M3 scale bytes, a scale per 16 channels |

`nvfp4` is Meta's recipe for the release (its model card and GETTING_STARTED: global layers NVFP4 in 1x16 blocks without a
tensor scale, sliding-window layers BF16): only the 13 global layers' cells are quantized, and the 39 rings stay fp16. A
group's scale is its largest magnitude divided by 6 rounded to E4M3, and each channel takes the nearest E2M1 code
(0, 0.5, 1, 1.5, 2, 3, 4 or 6, ties to the even code) against that scale; a decoded value is exact in fp16. `fp8` and `int8`
quantize the rings too. Every reader decodes the cells to fp16 tiles for the same attention: a decode window, a prompt chunk
(the same tensor-core kernel), the slots' batch windows, a split's cards, a parked conversation's cells (stored as
quantized) and a tree window's kept path. A conversation on disk belongs to the cards that saved it: under another `--gpu-mode`
or another cut of the layers its rings would lie in another order, so it is not used there and the prompt is read again.

For late corrections to a long tool result, `--late-edit-checkpoint` (off by default) saves the last complete
4,096-token chunk boundary before the turn when it is still in the sliding rings. The boundary must cover at least
8,192 new tokens and lie at most 4,096 tokens behind the completed read. The extra save copies the window state
and prefix IDs using spare checkpoint capacity. It adds no prompt stop. An edit can reuse it only when the
whole saved prefix matches. The ordinary turn and root checkpoints have priority.

This applies to single-slot text on one card with `--kv-resident host`, prompt caching enabled and no RAM or
disk conversation tier. Automatic KV placement keeps the normal checkpoint schedule.
A nonzero `--prompt-cache-every` takes precedence. Intervals that fall between full chunks use a 2,048-token grid. At 2,048 that interval can stop the
read up to four times and covers earlier edits, but skips boundaries within 1,024 tokens of the turn.
For example, with a turn at position 66,558, the single late save can keep 65,536 and the interval ends at 63,488.

## Slots

One request runs at a time by default. [`--max-running N`](../running.md#concurrent-requests) allows up to 64 and sizes batch scratch for N slots.
Active slots draw caches, logits and drafter rings from the [KV pool](../architecture/continuous.md). Idle slots keep only a few small buffers.
A start must fit one full `--max-context` conversation and any floor set by `--kv-pool N` or `--kv-pool full`.

With one slot and card, `--kv-resident host --kv int8` and a RAM conversation cache, a restore can retain the original global KV in the cache budget. Only changed positions need copying on the next switch.
Sliding windows are saved in full. Global KV is also saved in full if the retained buffers stop fitting or under `--kv-resident auto`, even if all global layers use host memory.

A batch reads the weights once per window of up to 64 rows. Greedy tokens and log probabilities match a lone request. Draft blocks include the anchor and round up to even widths.
On one card with NVFP4 weights, the original DFlash 2 drafter at `--spec 16`, device FP16 KV and no adapters, 16 running slots can each verify three drafts and 17–24 slots can each verify one.
From 25 slots (16 on other single-card layouts and in tensor mode, 32 on a pipelined split), a round takes only anchors and skips the drafter's context.

## Drafter

`--drafter` adds Meta's five-layer DFlash 2 (`dflash.*`, 1.74 GiB). It reads hidden rows at layers 1, 13, 25, 37 and 49 and drafts 16 tokens in one pass. The target checks every proposal. Use `--spec 16` (default) or `--spec 0` for plain decode.
With one slot at `--spec 16`, greedy NVFP4 can check 32 rows of repeated text or 64 rows of a series at once. STQ checks up to 32 rows of either on one card. Sampling and grammars keep the regular window.
Both packs use the wider NVFP4 widths on a two-card split if they fit at the same layer cut. Copies stay within a regular block's KV pages on each card. A partial series on a split keeps the usual lookup policy.
When a repeated passage and neural drafts differ, the drafts keep a window if the last draft was fully accepted. A fully matched series that fills another window skips the intervening DFlash pass.

## Images and video

`--vision dynamic` (the only mode) reads pictures and video with the release's vision tower (a 50-layer ViT: its attention and
second MLP products MXFP8 as released, the first MLP's NVFP4 codes widened to BF16 on the card). The tower's weights stay in page-locked RAM (or 4 KiB-aligned pageable RAM if CUDA refuses pinning) and
stream in two layers at a time, once for as many pictures or frame pairs as fit the largest picture's room; each gets the rows it
gets alone. The text model reads their rows inside the text's chunks (with two cards, as a read of their own). The encoder reuses the idle prompt buffers in place when the picture or frame pair fits.
For a larger picture the prompt buffers go back to the driver while the encoder uses their space and the room kept free
beside the caches. The tower holds no weights in VRAM between requests. What staging its kernels leaves on the
card comes out of the card's spare (at most half of it), so `--gpu-plan` and the start size the same context. Pictures
are sized and cut as Meta's processor does (cells of 28 pixels, 56 for a video); a video is sampled at 2 frames a second (at most 600), each two-frame group
one picture with its time in the prompt, each 2 x 2 square of its patches averaged as the release's video compression ratio asks
([video](../running.md#video)). The tower's 32 x 32 position table is resampled to the patch grid by row and column (`use_ij_pos_encoding`).

The main card normally reads the pictures. With a single session split across two cards, two consecutive
pictures that each need a separate pass can run at the same time, one per card. Both cards read the same
weights from host RAM. If either card lacks room, the main card takes both passes. Pictures that fit in
one pass stay together. Video keeps its usual grouping on the main card. With `--gpu-mode tensor` the main
card reads every picture.

## Several cards

`--gpu 0,1 --gpu-mode split` (up to 8 cards) divides the layers in order: each card holds its layers' weights and their
cells, the main card also the embedding, the head, sampling and the drafter. Without `--gpu-share`, one slot (or three or more
cards) fills the main card first so a model that nearly fits one card keeps its decode speed there; two cards with
`--max-running` above 1 balance layers by free VRAM across both cards and overlap two decode microbatches across the cards when
drafted or past half a batch window. `--gpu-share` divides by the shares instead. The split's tokens and logits are bitwise
those of one card, at every `--kv` ([several GPUs](../architecture/multi-gpu.md)). Uses: a context whose cells do not fit one
card (1,048,576 positions with fp16 cells), or two 16 GB cards for the pack.

For one slot on two cards with NVFP4 weights and device-resident INT8 KV, a long linear verification window can
split each global layer's attention between both cards. Each card computes one of the two KV groups. The first
eligible window copies the missing history for the second group. Later windows send only new cells and queries
and return the attention output. A rewind invalidates the affected part of the copy.

The split keeps its layer placement and the full KV reservation. A second copy of one group costs 288 bytes
per position per shared layer. Only layers whose copies fit in spare memory use both cards. The rest run on the
card that owns the layer. This applies from position 65,536 for 5–16 rows and 262,144 for 2–4 rows.
Copying a full prefix needs at least 512 reply tokens left in the request budget. With half the prefix
already present, 256 suffice. A current copy or one behind by at most 16 positions stays usable even
at the end of a reply. Rewinding discards the copy from the first rewritten position onward.

The release NVFP4 pack runs tensor with `--gpu 0,1 --gpu-mode tensor` on exactly two cards; STQ-Trellis and 8-bit (MXFP8)
packs, packs with an STQ_PAIR1 drafter and `--kv-resident host` run on one card or with `--gpu-mode split` only. The shard is 50/50 (an explicit `--gpu-share` is refused):
each card holds half the attention heads, KV heads and MLP width, and half of every layer's KV cache; the norms, input scales
and the attention's output projection are whole on both. The embedding, head, final norm and drafter stay on the main card, but
for half of the drafter's MLPs and of the head it scores its candidates with, which the second card holds and runs (0.86 GiB);
the image encoder runs on the main card. Decode windows run both cards (the drafter's tree is verified over both halves) and
prompt chunks run two at a time over the sharded W4A4 projections. They stay at 2,048 positions (and the rings at 4,096): with two
sets of buffers on each card, 4,096 took 1.3 GiB from the KV pool and read prompts no faster. Partial sums cross as 10-bit codes with a BF16
scale per 32 values, a prompt's attention as NVFP4 rows: straight into the other card's memory when CUDA peer access works both
ways, through page-locked memory otherwise. Weights stay the pack's NVFP4, and decode stays A16. It takes the same `--kv`
values (`fp16`, `int8`, `fp8` and
`nvfp4`); the halves' partial sums meet with a different rounding, so it is not bitwise against one card. The sharded
projections need NVFP4 tile boundaries: the heads, KV heads and MLP width must divide in half, and `n_embd`, the local query
width (`(n_head / 2) * hd`) and the local feed-forward width (`n_ff / 2`) must be multiples of 256; other shapes are refused.

## Chat

The dialect (`serve/models/museglimmer.py`) renders the checkpoint's template, its `Current date` line included, except that
`<|`, `<image>` and `<video>` inside a text stay as written (the template puts a space in them). A reply
is addressed: `<|start|>assistant to=self<|message|>` holds reasoning, `to=user` the answer, `to=commentary` an update,
and `to=NAME` a call of tool NAME written as `<atem:function_calls>`, `<atem:invoke name="...">` and
`<atem:parameter name="...">` blocks; the parser turns them into JSON arguments, a parameter the tool's schema types as
other than a string read as JSON. The tool grammar holds a call from its message's start: from a header that names one of the
request's tools, read as the parser reads it, or from a message that opens with `<atem`. So a tag cannot break off into `<|message|>` or
lose its colon, a value's closing tag included, a framing token cannot stand in a parameter's value, and a message to a tool cannot end
without its call. With tools offered every message begins with its recipient, as in training: the model may leave it out, and then tends to
make up a tool's result in place of the call, or writes the call's arguments as its answer. A reply ends only after it has begun a message to
the user or a tool, and not in an open header, where the model stops now and then after announcing a call. Fine-tunes need this most: in 256
tasks with a tool an abliterated one broke the form in 135 replies and ended 44 with neither an answer nor a call, and in none with the
grammar; the release pack keeps the form by itself. The schema of a `json_schema` response format is stated in the system message, as the template
writes it. Reasoning effort `low`, `medium`, `high` and `xhigh` (8, 32, 256 and 512 in the template); `max`
is `xhigh`, `none` and `minimal` are `low`, and a number picks the nearest.

The first `</atem:parameter>` ends a string value. Stray text before the next parameter or invoke close leaves the call
incomplete. A streaming client may already have seen part of the arguments. Wait for a complete call before running the tool.

With tools offered, a call drafted after prose in a `to=self` message stays plain text. To keep tags from repeating after
`</atem:function_calls>`, the guard rules out `<` as the next nonblank character. The message can still end, and the
answer can quote a call.

A JSON response format holds the answer's message: the model reasons before it as always, with tools offered it may call one
instead, and an update it writes first is returned with the reasoning, so the content is the JSON value alone.

When a request names a session (a session header such as `x-opencode-session-id`, or `session_id`), the server pins
the date of its first render for that session and writes the pinned date on every later render, so the prompt prefix
and its cached KV survive midnight. A request with no session identity uses the server's date on each render. An
explicit `"chat_template_kwargs": {"current_date": "2026-01-02"}` wins over the pin and becomes the pin for later
requests without one; an omitted or null date uses the pinned or current date. A supplied date must be a calendar
date in `YYYY-MM-DD` form. The server persists pins in its session-date store when available (at most
1024 sessions): a restart reloads them, while an eviction costs one re-read. The store is intended for
one writer; concurrent server processes sharing it are not coordinated and may overwrite pins. Without
a configured store, or if writing the store fails, new changes remain in memory only. A request that never
gets an answer pins nothing: a refusal, or an engine that
died before it answered. `/apply-template` and
`/v1/messages/count_tokens` show the pinned date when the session has one but never create a pin. If the
conversation crosses midnight, include the new date in a later message when the answer depends on it.

## Quality

Against Meta's BF16 model over [quality suite v2](../precision/quality-suite.md) (417 conversations, 322,164 assistant
rows, `--kv int8`, decode): mean KLD 0.0493, top-1 agreement 93.09% (`--kv nvfp4`: 0.0538, 92.74%); the prompt path's rows and the per-kind numbers are on
the [precision](../precision/museglimmer.md) page. An 8-bit pack of the BF16 model over the same rows: mean KLD 0.0084,
top-1 agreement 97.19%.

## Speed

`basalt-bench`, `--kv int8`, `--seed 1`, one RTX 5090 at 400 W, each row a cold engine (the mean of two runs). Decode, one
request at a time, tok/s (the fixtures are `conv`, `struct` and `prose`):

| Drafter | Conversation | Structured output | Prose |
| --- | ---: | ---: | ---: |
| off (`--spec 0`) | 91 | 89 | 90 |
| DFlash 2 (`--spec 16`, the default) | 292 | 999 | 199 |

The drafter's acceptance on the three: 22% of the drafts in conversation, 97% in structured output, 13% in prose, about 15
drafts a window.

Prompt read, tok/s (`-p`):

| Prompt | 2K | 4K | 8K | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tok/s | 9,637 | 11,715 | 10,964 | 10,268 | 9,154 | 7,409 | 5,295 |

Several requests at once (`--slots`, `tools/batch_identity.py`: each slot decodes 256 tokens of one of the three fixtures,
all slots together), tok/s of all of them; every slot's tokens are the ones it decodes alone:

| Requests | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| drafter on (`--spec 16`) | 236 | 388 | 476 | 635 | 921 | 1,276 | 1,545 |
| drafter off (`--spec 0`) | 90 | 176 | 336 | 620 | 985 | 1,277 | 1,433 |

The drafter pays most where its drafts are taken: structured output accepts nearly every draft, conversation about one in
five, prose about one in eight. From 8 requests on the drafter adds little: the two stay within 8% of each other.

### 8-bit and NVFP4 packs

The 8-bit pack beside the NVFP4 pack: `basalt-bench`, `--kv int8`, `--seed 1`, one RTX PRO 6000 at 600 W, each row a cold
engine. Decode, one request at a time, tok/s (the mean of two runs):

| Pack | Drafter | Conversation | Structured output | Prose |
| --- | --- | ---: | ---: | ---: |
| NVFP4 | off (`--spec 0`) | 99 | 97 | 99 |
| NVFP4 | DFlash 2 (`--spec 16`) | 292 | 1,128 | 235 |
| MXFP8 | off (`--spec 0`) | 53 | 52 | 53 |
| MXFP8 | DFlash 2 (`--spec 16`) | 178 | 638 | 127 |

A decode window reads 26.8 GiB of MXFP8 weights where the NVFP4 pack reads 14.6: 18.9 ms a window against 10.1 without
the drafter, 23.6 against 13.2 with it. The drafter's acceptance on the three fixtures is 22%, 97% and 13% with the 8-bit
pack and 19%, 97% and 14% with the NVFP4 pack.

Prompt read, tok/s (`-p`, one run):

| Pack | 2K | 4K | 8K | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | 11,218 | 14,940 | 14,554 | 13,496 | 12,356 | 10,170 | 7,484 |
| MXFP8 | 5,443 | 6,271 | 6,220 | 6,063 | 5,823 | 5,283 | 4,452 |

## Not supported

- `--gpu-mode peer`: a dense model has no experts to lend; it runs split or tensor.
