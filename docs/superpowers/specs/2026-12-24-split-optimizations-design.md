# Mistral5 split-mode throughput optimizations

Status: implemented (landed subset only); deferred tasks remain unimplemented
Date: 2026-12-24  
Base revision: 31d9088acc4bf08c4c5a1c3fe3fc5ed4aa0d9cf9

## Intent

Implement all eight recommendations from the split-mode advisor report, using the selected phased approach: establish a hardware baseline, prototype the risky graph and pipeline paths, then integrate the optimizations in small logical commits.

The target is higher decode, prefill, and multi-slot throughput on Basalt's Blackwell split mode without changing model numerics or adding user-facing tuning knobs.

## Goals

1. Add per-card CUDA graph capture and replay to split decode, speculative verify, and split batch windows.
2. Replace decode/batch mapped-host hand-offs with direct device P2P copies when peer access is available, and make non-P2P prefill staging asynchronous.
3. Enable split-mode `mx_vhead`, `mxfp4_sector_layers`, and `automatic_copies` where their existing correctness and hardware preconditions hold.
4. Overlap eligible GDP+MoE `moe_finish` work and move expert copy/window finalization earlier without host-side serialization.
5. Pipeline split prefill across cards and chunks while preserving chunk boundaries and recurrent state ordering.
6. Add two-way micro-batch pipeline parallelism for multi-slot split serving.
7. Preserve the existing serial path as an automatic fallback only where a capability or measured row-count constraint requires it.

## Non-goals

- No new backend, user flag, environment variable, or alternative kernel selected by the user.
- No intentional change to model arithmetic, quantization, checkpoint format, or public serving protocol.
- No push or PR publication without separate user approval.
- No performance claim without the project's required ABBA evidence.

## Constraints

- Blackwell CUDA only; reuse existing model and core primitives where possible.
- One automatic fast path per topology/capability. Existing P2P versus mapped-host selection is topology-driven, not a user setting.
- Cross-device work is never captured into one CUDA graph. Cross-card waits and records remain outside per-card graphs.
- `--diag-gpu-same` remains synchronous and serial.
- Automatic expert promotion remains disabled for reproducible requests.
- Exact-logit fallback and PDL ordering must remain intact.
- Every new or changed kernel needs parity and microbench evidence. Bitwise-neutral paths need greedy identity against the previous build.
- Performance comparisons use ABBA runs in one session, pinned expert placement, the same power limit, and raw output or durable artifacts.
- Optional speedup buffers never cause automatic context, slot, KV-cache, or prompt-chunk shrink and never displace resident experts. On tight card-0 VRAM, disable batch/prefill pipelining and optional buffers first, then optional fast paths; required model state remains unchanged.
- All eight recommendations are implementation scope, but a change that fails parity or ABBA is not merged. Report and defer a neutral or regressed recommendation rather than forcing it into the default path.
- Each commit builds. Documentation stays within the repository's size and style rules.

## Approaches considered

### Direct integrated implementation

Implement all eight recommendations together. This has fewer iterations but makes graph, transport, expert-finalization, and pipeline failures difficult to isolate. Rejected.

### Phased prototype then integrate — selected

Build the missing GPU test targets and capture a baseline. Prototype per-card graphs, source-stream P2P transport, asynchronous staging, multi-chunk prefill, and micro-batch scheduling in scratch. Integrate only after the prototypes establish ordering and parity. Then implement all eight recommendations in small commits. This is the selected approach because it preserves the full scope while reducing correctness risk.

### Capability-gated implementation

Enable pipelining only for P2P, VRAM-resident experts, and suitable row counts, with serial fallback elsewhere. This is safer but can leave large configurations unoptimized. Its useful guards are incorporated into the selected phased approach as automatic capability and row-count checks, not as a scope reduction.

## Design

### 1. Split transport and hand-off state

Extend `SplitShared` transport state with per-card source/destination device hand-off storage, per-hop events, and pinned double buffers for the non-P2P path. Size storage from the actual window or prompt chunk in use and include it in split memory planning.

Use a capturable device-to-device P2P write kernel on the source card's stream when `can_access_peer()` succeeds. The receiving card waits on the corresponding event. This avoids destination-stream copies racing with later writes to the source buffer and gives graphs a capturable operation. Retain mapped-pinned `copy_from_mapped` only for topologies without peer access. The existing peer-enable and integrity probe remains the capability test. Select P2P versus mapped-host independently for each adjacent hop and the return hop so partial P2P meshes are supported.

For non-P2P prefill, replace per-slice synchronous copies with async D2H and H2D copies between pinned double buffers. Record source completion events and wait on destination streams instead of calling `cudaStreamSynchronize` per slice. Buffer lifetime and error draining remain explicit.

### 2. Per-card graph capture

Reuse the per-card `SplitGraph` pattern from Museglimmer and the existing single-card `CapturedGraph` cache behavior.

- Capture each card's in-card copy, body range, and copy-out separately; never capture another device's work in the graph.
- Keep cross-card event waits and records outside graph capture.
- Give card 0 separate body and finish-head graphs where the current two `body_range` calls require it.
- Key caches by card, shape, `all_on_card()`/`off_card()` state, head, rows, vhead, and adapted state, with stale-bucket eviction and direct/nocapture handling equivalent to single-card decode.
- Apply the same per-card capture to split batch windows while keeping `batch_captured()==false` on split. Manage those graphs internally in `Session::batch_forward` and its stage hooks, matching Museglimmer/deepseek41/hy4flash. Do not flip the shared driver's gate or capture cross-device work in one driver-owned graph; the false value also preserves `split_pipeline_capable()`.
- Leave split MTP drafting on its existing card-0 path unless a prototype proves a safe capture point.

### 3. Split fast paths

- Allocate and pack `vproxy_`/`vhead_scr_` on split card 0, budget their storage in `split_plan.cpp`, pass `vhead` through split decode/batch head execution, and make `ensure_exact_logits` use the correct split card-0 buffers.
- Generalize MXFP4 sector initialization for per-card layer slices while retaining the existing single-slot, drafter-present, and all-resident preconditions. Address the shared-pool and final-layer assumptions in `ExpertTier::init_mxfp4_sectors`; preserve the current unpacked path when hardware or layer preconditions genuinely fail. Multi-slot and non-drafter split runs keep the existing layout.
- Extend automatic decode copies to per-card tier layer counts and split budget/lendable accounting. Keep reproducible requests on the existing path.

### 4. Kernel overlap and expert finalization

Extend the existing `moe_finish` overlap condition to eligible GDP+MoE blocks when experts are `all_on_card()`, initially limited to small row counts if ABBA shows contention at larger widths. Keep `pdl_state().plain = 1` and existing prefetch throttling.

Separate expert window finalization into nonblocking enqueue and required host-drain phases. Issue each card's copy/window work at its safe per-card point, while retaining host synchronization only where later logic requires it. Do not call the current blocking `issue_copies()` per card without first removing its host waits from the launch path. Preserve `abort_window`, reproducibility, and error behavior.

### 5. Pipelined split prefill

Reuse the single-card multi-chunk pass buffers and per-card `PromptPath` state where possible. Build a chunk-major cross-card schedule with per-chunk event rings rather than reusing one `Card::done` event.

Order the peer copy on the source stream and make the destination wait on its event, preventing later source chunks from overwriting data still being read. Preserve the existing chunk row boundaries and `--diag-gpu-same` serial behavior.

Keep card 0's finish-head and MTP history in strict chunk order. Use per-chunk parity storage or a dedicated card-0 head stream/Work only where needed to overlap head work with the next body chunk; size any additional buffers in the split planner. Do not duplicate full `Work.streams` storage unless the prototype shows it is necessary for correctness or measured latency hiding.

Remove the per-chunk all-card drain. Drain at pass completion and before checkpoints, running-state export, or error handling. Coalesce `live` and `progress` callbacks to pass boundaries after the drain, and check `stop` only between passes. A stopped pass leaves the session stale and commits no partial-pass rows; extra chunks already in that pass may finish before cancellation. Error paths still drain every enqueued chunk consistently.

### 6. Two-way micro-batch pipeline

Reuse the generic stage0/stage1 pipeline contract and the existing deepseek41/hy4flash model pattern rather than creating a second serving loop.

Because Mistral5's head and logits live on card 0, stage 1 needs a dedicated card-0 head stream/Work so it does not overwrite the next stage 0's card-0 body. Make batch staging stage-scoped or double-buffered so the worker thread and main thread do not share mutable `BatchScratch`, segment tables, logits, picks, or row tables.

`include/basalt/kernels/pdl.hpp` defines `pdl_state` and `pdl_count` as `thread_local`, so the generic worker-thread stage0/stage1 path is selected; no internal scheduler fallback is needed. Two-way micro-batching is implemented for two-card split. Configurations with more than two cards retain serial execution until a balanced multi-stage pipeline is separately validated.

Enable two-way micro-batching only when row count preserves the existing kernel paths, initially at least `2*kRows`, and expert tiers are VRAM-resident. Off-card expert tiers and smaller batches retain the serial path until ABBA evidence supports automatic enablement.

## Implementation sequence

1. Build the GPU test targets and record the unmodified baseline, including split decode, prefill, and multi-slot batch behavior.
2. Prototype and integrate transport changes: source-stream P2P hand-off and asynchronous non-P2P staging.
3. Prototype and integrate per-card decode/verify graphs, then split batch graph capture.
4. Enable split `mx_vhead`, sector packing, and automatic copies; add eligible `moe_finish` overlap.
5. Refactor expert finalization into nonblocking and drain phases and issue it earlier.
6. Implement and validate multi-chunk prefill pipelining.
7. Implement and validate two-way micro-batch pipelining.
8. Run the complete verification matrix and address review findings.

Each step remains small enough to build and test independently. No step is declared complete solely because its CPU tests pass.

## Verification

- Build `model_mistral5`, `mistral5_split_gpu_test`, `mistral5_tp2_parity`, relevant kernel parity tests, and batch pipeline tests.
- Run all affected CPU tests, flag generation checks, and existing split GPU parity tests, including chunked prompt and multi-card cases.
- Compare greedy identity against the previous build with expert placement pinned. Run the quality suite for any changed numerics; unchanged numerics require bitwise evidence.
- Profile with `nsys` before and after graph and pipeline changes to verify that launches, host waits, and cross-card idle time actually decrease.
- Run ABBA `basalt-bench` measurements for single-slot decode, speculative decode, multi-slot decode, and long prefill at 176 W on the available RTX 5060 Ti pair, with raw output retained outside the repository or as a durable artifact.
- Report any configuration that cannot be runtime-tested as unverified. Docker verification is currently unavailable and must not be claimed as passing.

## Builder decisions still open

The implementation plan must resolve exact cache interfaces, async expert-finalization boundaries, card-0 head/Work sizing, and prompt buffer budgets. Graph-driver ownership, PDL thread safety, deferred callbacks, VRAM shedding priority, per-hop transport selection, two-card topology scope, sector gates, and the ABBA landing rule are settled above.
