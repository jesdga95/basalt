# Build, load and run the target

[Adding a model](../adding-a-model.md) · Next [Drafting](drafting.md) or [serving](serving.md)

## Register an architecture once

Keep model code under `src/models/<arch>/` and `include/basalt/models/<arch>/`. Shared engine code
accesses the model through the [adapter](../../../include/basalt/model/adapter.hpp). Run
`tools/check_model_layering.sh`. A new release using an existing adapter usually needs only a
[registry entry](conversion.md#the-model-registry) and changes for its new behavior.

For a new architecture add its ID to `BASALT_BUILTIN_MODELS` in `cmake/models.cmake`.
This drives `-DBASALT_MODELS` and generated registration in `src/models/builtin.cpp`.
Guard the libraries, kernels, tests and tools with `if(BASALT_MODEL_<ARCH>)`. Build with the
[model selected and omitted](../../building.md#building-only-some-models).

- Export `basalt::models::<arch>::make_adapter()` from `model_<arch>`. Validate and describe the pack,
  name the tokens, pre-tokenizer and tool form, and create the `LoadedModel`. Test aliases separately.
  [Hy4's factory](../../../src/models/hy4flash/adapter.cpp) also registers the test pack's spelling.
- Implement `ModelSession::decode_window`, `prefill_chunk` and the supported state operations.
  Check [conversation state](serving.md#conversation-state) before enabling slot reuse.
- For a compatible dense GDN and gated attention model, supply `dense::Geometry` and `dense::Weights`
  to the [dense stack](../../../include/basalt/dense/model.hpp). See `src/models/qwen35/` for shared
  layer execution, sessions, MTP or DFlash 2 and vision.
- For an applicable existing flag, update `models` or `except` in `data/flags.toml`. Regenerate with
  `python3 tools/flags/gen.py`. The parser reads values, `apply_flag` stores model-specific settings
  and `finish_flags` checks combinations. Unsupported flags get the usual unknown-argument error.
  Default token IDs come from the pack.

## Plan, read, attach

Follow `ModelAdapter::start` and [LoadPlan](../../../include/basalt/core/loader.hpp).

1. In `plan` decide and allocate in dependency order. Place fixed weights before sizing caches, tiers
   and peer stages from remaining room. Create sessions here if later allocations depend on their size.
   Queue each file range once and describe second copies or staged images as memory sources.
2. Announce the plan's total and run the shared unbuffered pass. Card ranges stream through pinned
   staging, main card first, then other cards, then RAM. Reconcile the total and per-destination
   progress with the final loaded bytes. Keep the shared progress protocol intact.
3. In `attach` handle transforms and checks requiring landed bytes, peer timing and sessions whose
   allocation does not affect earlier sizing. Clean up partial allocations on refusal or read failure.

`core/ram_load` allocates and pins the RAM tier. Reads populate its pages. The worker finishing the
last piece of a shared `LoadItem::ready` group runs the callback once. Grouping by expert layer lets
registration overlap reads. A shared registration budget or CMA pressure can require waiting for the pass.
Under host VMM a separate thread can back the single-card tier while reads wait on each layer's
`LoadItem::span`. Other consumers can pin in `attach` or `LoadPlan::after_reads` before RAM copies.
Budget `pin_mapping_bytes` on the card. Reuse `core::PromptStage` for peer prompt stages and reporting.

## Allocate by lifetime

| Lifetime | Count on each owning card and in host memory |
| --- | --- |
| Process and model | Runtime overhead, reserve, weights after transforms, replicas, expert tier, pinned mappings, drafter and vision weights |
| Slot | Verification arenas, graphs, sampling, recurrent buffers and checkpoint spare |
| Conversation | Growing KV, position state, parked cells and host checkpoint storage |
| Prompt or request | Scratch, staging, vision inputs, borrowed expert room and peak overlap |

Reconcile `--gpu-plan` with actual startup, including the same flags, per-card free memory and placement.
Test the last fitting context, one beyond it, additional slots, growth, loan return and allocation failure.
After a refusal check that the next request can make progress and the tier recovers its expected capacity.

## The KV floor

For a pooled cache, `--kv-pool full|N` reserves pages at startup. Compute one
[`core::KvFloorShape`](../../../include/basalt/core/kv_floor.hpp) per card from pack geometry and flags
alone. Startup and `--gpu-plan` must call the same pure function, without reading a session or allocating
device memory.

| Field | Meaning |
| --- | --- |
| `label` | Card name in a refusal, such as `CUDA1`, or empty on a single card |
| `plan.slots` and `plan.context` | Requested slots and context length |
| `plan.conv(p)` | Bytes mapped for one conversation of p positions, including the drafter. Round each cache to whole granules with `core::kv_pages` |
| `plan.first` | Override for the first slot when its mapping differs |
| `after` | Minimum placement still needed after the floor, including staging and the expert tier. Zero when the floor comes last |

Startup calls `core::hold_kv_floor(pool, floor, shape, budget, err)` in `core/pooled_kv.hpp`.
The planner uses `model::plan_kv_floor` and `model::lay_kv_floor` in `model/memory_plan.hpp`.
Supply each card's free memory, the pool budget and the pages already held. Pass a floor counted
as placed to the expert tier through `TierAsk`.

Check that one conversation fits before checking the floor, even without a requested floor
(`core::kv_pool_context_refusal`). For the same available room both paths should give the same
`core::kv_floor_refusal` text and token count. Reconcile any difference in room as follows.

- Startup reads free memory after placing buffers. The plan subtracts those same buffers using
  `core::cuda_malloc_bytes` once per device allocation. Count an arena once.
- Subtract additional slots from the pool budget using shared sizing functions. Examples include
  `slot_buffer_bytes` in `deepseek41` and `hy4flash` and `attach_bytes` in `gemma4`.
- Mirror any deferred attach check after the pre-tier check, as in Gemma 4. Share reserve and graph
  headroom calculations, such as Qwen4's `serve::pool_graph_headroom`.
- Qwen4's `load/late_bytes.hpp` accounts for verify arenas, slot buffers, bound draft head,
  checkpoint spare and locked host mappings after the expert cache. Cut the floor's room along
  `ExpertCache::segments` down to the slots retained during a prompt loan.
- Free memory also reflects process allocations, streams, graphs, kernel modules and page tables.
  The plan may report more room. Identify the unmodeled portion before changing sizing rules.
  Qwen4 uses `runtime_figures.hpp` for measured runtime costs such as graphs and the prompt handle.

A cache allocated in full at startup already holds its floor. Examples include `glm5next` and
`qwen35` with `--kv-resident`. They need no pool shape and `--kv-pool full|N` has no effect there.

## Session helpers

- Give `core::HeadDraws` its own allocation with `init`. Describe the last window with `core::HeadRows`
  including logits, stream, penalty history and a row map for reordered requests. Forward `set_logit_bias`,
  `resample_row` and `row_logprobs`. Pass `bias()` to the sampler and prefix failures with the model name.
- Use `basalt/core/tier_reports.hpp` for `expert_counts`, `experts_by_card`, `expert_map` and the tier
  fields in `info_words`. Supply tiers in layer order for each card running layers.
- Reuse `core::device_take` for owned device buffers, `numbers`, `ints`, `num_or`, `int_array` and
  `tensor_layer` in `basalt/model/pack_json.hpp` for metadata and `kernels::f32_from_bf16` for widening.
  Keep prompt grids, yields, synchronization, cache layout and window execution in the model.

## Kernels, slots and cards

Keep shared kernels in `src/kernels/`. For every new or changed kernel follow
[parity, profiling and compile requirements](../../../CONTRIBUTING.md#what-every-change-must-include).
Compare against the CPU reference and the replaced operation where one exists. Cover random data,
real geometry, tail padding and every relevant row position and width. Report maximum absolute and
relative errors, frozen hashes for operations intended to preserve every bit, time per call and
effective GB/s or TFLOP/s. Check compilation time, stack frames and [end-to-end performance](performance.md).

For [several GPUs](../multi-gpu.md#adding-a-mode-to-a-model), return the maximum card count per
mode in `ModelAdapter::gpu_modes()`. Zero lets shared code refuse the mode before load. The loaded
model exposes `model::PeerHooks` for peer contents, room and placement, or `model::SplitHooks` for
layer costs and card capacity. The shared driver chooses the cut. Read `GpuCards` from `LoadRequest`
and report each card's part of startup. Use shared `peer_take` pricing for the second card's prompt
share when applicable. Check layout eligibility first. Scattered experts may have no contiguous peer
block. Compare with one card using `--diag-gpu-check` and `tools/gpu_identity.py`.

For [batched decoding](../batching.md#adding-batching-to-a-model), derive from `model::BatchSession`
and run the batch check. For [continuous batching](../continuous.md#porting-a-model), back caches
with a KV pool, report `ModelAdapter::pooled_slots` and size windows with `model::batch_window_rows`.
A specialized fast path integrates with `serve::Runtime` and `serve::Request` as in `src/models/qwen4exp/`.
