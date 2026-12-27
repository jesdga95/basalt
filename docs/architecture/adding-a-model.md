# Adding a model

A model lives in `src/models/<arch>/` and `include/basalt/models/<arch>/`. Shared code never names it
(`tools/check_model_layering.sh` checks this).

## What a model writes

- An adapter (`include/basalt/model/adapter.hpp`): validate the file, describe it, make its `LoadedModel`, name its tokens,
  pre-tokenizer and tool-call form. It is `basalt::models::<arch>::make_adapter()`, in the library `model_<arch>`.
- A `ModelSession` with `decode_window`, `prefill_chunk` and the state calls it supports.
  A model whose conversations resume from checkpoints lists its running state in `running_state` (device regions, in a fixed
  order, and a host head) and takes the head back in `running_restored`; the shared engine copies it through page-locked blocks
  (`core/checkpoint_transfer.hpp`) and never reads the model's memory itself.
  A model whose caches hold state that only moves forward - a recurrent state, a conv history - has to restart that state when a read
  starts at `pos == 0`: the engine keeps one session per slot across conversations, and a model that keeps no checkpoints gets no other
  signal that a conversation begins (there is no reset hook on `ModelSession`, and the two calls that could bring a parked conversation
  back - `running_state` and `save_cells` - are the ones such a model declines; serve reads a declined restore as its cue to drop the
  resume and read the prompt from the start, `restore_image` in `serve/session_engine.cpp`, so `pos == 0` really is where a fresh
  conversation arrives). Skipping it does not corrupt one conversation, only every later one in that slot, so it is a
  perplexity number and not a crash (`glm5next`: `GlmCaches::reset` from both `prefill_chunk` and `decode_window`; `deepseek41` trims
  its ops at the same place).
  Not every forward-only buffer needs it, only the ones a read takes before it writes, so ask that of each in turn: a cache written at
  every position a window reaches cannot serve a stale row, and neither can a handoff keyed by absolute position that every window
  rewrites (`glm5next`'s MLA latents and indexer pool, and the drafter's kept tail in `mtp_prev_*`, which `mtp_keep_row` selects by
  position and `mtp_rows` overwrites on every drafting window).
- A dialect in `serve/models/`: prompt rendering, output parsing, stop texts. The effort tiers and default effort in `/v1/models`
  are read from what the template renders for each client tier, so the dialect lists none: it maps a client tier to its template's
  level in `effort_level` (and sets `minimal_effort` and `none_effort` when the template has those levels). Add its chat template to
  `dialect_services()` in `serve/tests/test_reasoning_effort.py` (as a fixture under `serve/tests/fixtures` if the pack's template is
  not built in); a test fails for a dialect missing there.

Registering it is one word: the id in `BASALT_BUILTIN_MODELS` (`cmake/models.cmake`), which adds it to `-DBASALT_MODELS`
([building](../building.md#building-only-some-models)) and to the registration in `src/models/builtin.cpp`. Everything of the model in
`CMakeLists.txt` (its libraries, kernels, tests and tools) sits under `if(BASALT_MODEL_<ARCH>)`, so a build without it compiles none of it.

The router then needs one config entry. Nothing in the server names a model.

Its entry in [models.json](../models/models.json) states what it supports, under the name of its registry entry (below):
`type` (`moe` or `dense`), `maxContext` (the trained length), `input` (`text`, `image`, `video`, `audio`), `maxGpus` (the most
cards any `gpu-mode` takes), `expertsInRam`, `pack` (a Hugging Face URL, or `null`) and `guide`. An entry with a pack also has `packs`, the file names of the packs published there (one model's files only, smallest first), and `recommend`: `kv` (the `--kv` values the model takes, in the order to try) and `context` (at most `maxContext`). An entry may also have `successor`, the id of the newer model that replaces this one (same `type`, with a pack): tools that suggest a model should prefer the successor when it runs.

## What the core holds for a session

A session forwards these to the shared pieces and writes none of them itself:

- The requests on a window's head rows, `core::HeadDraws` (`basalt/core/head_draws.hpp`): a request's logit bias on the card, a row
  drawn again under a grammar mask or a bias, and the logprobs of a window's rows. The session holds one, gives it its own
  allocation once (`init`), says where its last window left the rows in a `core::HeadRows` (logits, stream, the penalties' history,
  a row map when its rows are not in request order) and forwards `set_logit_bias`, `resample_row` and `row_logprobs`. Its own draw
  passes `bias()` to the sampler. The session words a failure with its own prefix.
- The expert tier reports (`basalt/core/tier_reports.hpp`): `expert_counts`, `experts_by_card`, `expert_map` and the tier words of
  `info_words`, over the session's tiers in layer order (one for each card that runs layers).
- Small load helpers: a device buffer into its owner's list (`core::device_take`), the meta readers of `basalt/model/pack_json.hpp`
  (`numbers`, `ints`, `num_or`, `int_array`, `tensor_layer`) and BF16 widening (`kernels::f32_from_bf16`).

The prompt read, the windows and their draw, the caches with their parked form, and the placement stay the model's: each port's
grid, yield points, sync points and cache layout differ.

## The KV floor

`--kv-pool full|N` holds a floor of KV pages from start, and `--gpu-plan` lays out the same floor. A model with a KV pool
writes one pure function per card that both use, from the pack and the flags alone (no session, no device memory):

```cpp
core::KvFloorShape kv_floor_shape(/* pack, flags, card */);
// label: the card's name in a refusal ("CUDA1"), empty on one card
// plan:  {slots, context, conv(p)}: the bytes of pages one conversation of p positions maps, drafter included, each
//        cache's granules whole (core::kv_pages); `first` when the first slot maps differently
// after: what opens after the floor on the card and must still fit (the expert tier's least placement), 0 when none
```

The start holds it with `core::hold_kv_floor(pool, floor, shape, budget, err)` (`core/pooled_kv.hpp`). The plan lays it
with `model::plan_kv_floor` and `model::lay_kv_floor` (`model/memory_plan.hpp`), giving each card its free memory, the
pool's budget and the pages its start holds already. Both refuse a floor with the same text and the same count that fits
(`core::kv_floor_refusal`); a context one conversation does not fit is refused first, floor or not
(`core::kv_pool_context_refusal`). A floor the expert tier counts as placed is passed to it through `TierAsk`.

The room a refusal names is the same sum in both. The start reads the card's free memory once its buffers are placed; the
plan subtracts the same buffers from the free memory it reads, each from the pure function its start allocates through:

- a buffer's device memory is `core::cuda_malloc_bytes` of its size, one call per allocation the start makes (an arena is
  one allocation, not the sum of what it carves);
- the slots past the first take their own buffers out of the pool's budget by a pure function the plan calls too
  (`slot_buffer_bytes` in `deepseek41` and `hy4flash`, `attach_bytes` in `gemma4`), never by a measured drop in free memory;
- a check the start defers to its attach (`gemma4`: the pool's budget once the tier and the sessions are placed) is
  checked by the plan as well, after the check before the tier;
- what the pool keeps free beside the reserve is one rule both read (`qwen4exp`: `serve::pool_graph_headroom`).

What stays apart is memory with no shape: the CUDA runtime's own (streams, graphs, kernel modules, the page tables of
mapped host memory) and what the start's process holds before it reads the card. The start reads it in its free memory;
the plan cannot, and names a room larger by that much. `qwen4exp` sizes what its start allocates after the expert cache
with one function both call (`load/late_bytes.hpp`: the verify windows' arenas, the slots' window buffers, the drafter's
bound head, the checkpoint spare, the mapping of the host memory it locks), from the pack's geometry and the flags; only
the CUDA runtime's share (the window graphs, the prompt path's handle) comes from the measured figures of
`runtime_figures.hpp`. Its KV floor's room is cut along the expert cache's own segments (`ExpertCache::segments`) down to
the slots a prompt loan keeps, as the start's hold cuts it.

A model whose caches are allocated whole at start (`glm5next`, `qwen35` with `--kv-resident`) has no pool and no shape: its
floor is held already, and `--kv-pool full|N` changes nothing.

## The model registry

`src/models/registry_table.cpp` is the one list of every supported model, and `src/program/model_registry.cpp` matches a pack against it and reads its quant. The pack's display name is read nowhere. The table sits under `src/models/` because shared code may not name a model; it is data only and lists every model whether or not the build has it, so a build of one model reads another's pack the same way. A new model needs:

- A line in the table with the community name, architecture (`general.architecture` and an optional second spelling),
  `gguf_kv` prefix and shape fingerprint (layer count, width and routed expert count, `0` for none).
  Use the dimensions the adapter and loader check. A pack that matches no line is "Unknown".
- If releases share those dimensions, put the more specific entry first and give it an additional
  integer dimension from the pack's `hf_config`. Hy4.1-flash uses the logit correction rank.
  Test both the specific entry and the fallback with the same backbone shape.
- The KV format a community row passes when the model does not take int8 or marks it experimental, in the same line, if any.
- Nothing for the quant. It is read from the pack's tensor formats: the routed experts' gate/up type with the most bytes in `experts.layout`, else the quantized dense type with the most bytes. A converter that mixes expert types by layer records the main one in `meta.quantized_from.expert_variant`, and the label names them all (`Q6_K-Q5_K`). A new tensor type needs its label in `format_label` only when its ggml name is not how the format is written.
- A test entry in `tests/program/model_registry_test.cpp` (the shape, and a case for any new quant rule).
- The name in `MODELS` of `tools/check_benchmarks.py` and in [models.json](../models/models.json); `tools/test_model_registry.py` and `tools/test_model_metadata.py` fail when either differs from the table.

Check a real pack with `model_registry_test PACK`, which prints the model and quant it reads.

## Fixtures, flags and loading

- Benchmark token ids go in `data/bench/<arch>`. Quality is measured against a BF16 reference with the [quality suite](../precision/quality-suite.md) (`basalt-bench --quality REF.safetensors`; `--kld --kld-base FILE` runs the wikitext KLD gate).
- Flags are declared in `data/flags.toml`: a flag of some models names them in `models`, a flag every model takes but a few in
  `except`; `python3 tools/flags/gen.py` then writes the files made from the table. The parser reads the value; the adapter stores a
  flag of its own in `apply_flag` and checks the set in `finish_flags`. A flag a model lacks is the normal unknown-argument error.
  Token id flags default to the pack's tokens.
- The start (`ModelAdapter::start`) runs in three steps. The model's `plan` decides and allocates everything, in the order its
  sizing depends on (weights, then what is sized from the memory left: caches, tiers, a peer's prompt stages), and queues every
  range of the file it reads in one `LoadPlan` (`basalt/core/loader.hpp`), with copies of bytes the plan itself places (a second
  home, a stage's image) as memory sources; nothing is placed yet. The start announces the plan's bytes as the one total, places
  them in one unbuffered pass on a thread pool (the ranges bound for a card first, the main card then the others, each streamed
  through small pinned staging; then the ranges bound for RAM; the one bar names the stage and its own part: `loading model
  weights: cuda0 3.1/12.5`, ..., `ram`; each destination's share is summed from the plan and the result line splits the
  total by it: `loaded 76.8GiB 30.1s  cuda0=12.5GiB ram=64.3GiB`), then calls the model's `attach`: what needs the bytes landed (packed forms,
  checks, timing a peer's cards) and the sessions, when nothing was sized after them. A model makes its sessions in
  `plan` instead when a cache or tier sizes itself from the memory they leave. `core/ram_load` allocates and pins the RAM tier:
  `plan` allocates it and reads populate its pages. Host file ranges that share a `LoadItem::ready` callback run it once
  on the worker that finishes their last piece. The expert tier uses one group per layer so registration can overlap the
  remaining reads. A tier with a shared registration budget or under CMA pressure waits for the whole pass. Under host VMM a
  tier on one card is backed, and so pinned, by a thread beside the pass: each read waits for its layer (`LoadItem::span`).
  Other consumers can pin in `attach` or in `LoadPlan::after_reads` before copies from RAM. Sizing must leave room for the
  mapping on the card (`pin_mapping_bytes`). A peer's prompt stages take the shared `core::PromptStage` and its start lines
  (`basalt/core/prompt_stage.hpp`).
- Conversations: `save_cells` and `restore_cells` give the RAM and disk tiers what they need.
- Several GPUs: `ModelAdapter::gpu_modes()` states the most cards each `gpu-mode` takes (0: not run; the shared code refuses it
  before the load, listing the modes the model runs). Peer and split are hook classes the loaded model derives from, like
  batching: `model::PeerHooks` (what a peer holds, its room, what the model does with the shared deal) and `model::SplitHooks`
  (what each layer needs and what each card has; the shared driver cuts by the shares); tensor has no hook class and the model
  opens it itself (Qwen4-35B-A3B, Mistral 5 Nano and Muse Glimmer 1.5). The model receives `GpuCards` in its `LoadRequest` and
  writes each card's part of the start line; it never prices a mode or picks a cut. A model may price the prompt share of the second
  card inside the mode it was given - the shared `peer_take` price, not a flag; a layout gate decides which layers are eligible at
  all. A model whose experts are scattered across every layer has no contiguous peer block. Check it with `--diag-gpu-check` and
  `tools/gpu_identity.py` against one card ([several GPUs](multi-gpu.md)).
- Slots in one pass through the weights: derive the session from `model::BatchSession`, write its hooks and run the batch
  check, see [batched decoding](batching.md#adding-batching-to-a-model); then back the caches from a KV pool, say so in
  `ModelAdapter::pooled_slots` and size the batch windows from `model::batch_window_rows`, see
  [continuous batching](continuous.md#porting-a-model).
- A model with its own fast path derives from `serve::Runtime` and `serve::Request`; see `src/models/qwen4exp/`.
- A dense model of GDN and gated attention layers (the Qwen3.5 family) needs only its pack read into `dense::Geometry` and
  `dense::Weights` (`include/basalt/dense/model.hpp`): the shared dense stack runs the layers, the drafters (MTP layer or DFlash
  2 block drafter), images and video, and gives the session engine its sessions. See `src/models/qwen35/`.
- A Qwen chat model takes the shared pre-tokenizer, tool form and token names (`basalt/program/qwen_forms.hpp`) and the
  shared Qwen dialect (`serve/models/qwen.py`).
- Kernels: shared kernels stay in `src/kernels/`. Every new kernel gets a parity test and a microbench line.
