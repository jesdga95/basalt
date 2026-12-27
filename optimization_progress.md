# Basalt Hy4.1 NVFP4 SM120 optimization progress

## Baseline
- Branch: `p16/opt-hy41-nvfp4-sm120`
- Baseline commit: `8c9c1a2469055ec076235474bca3fb4ad7c05ab2`
- Active model: `Hy4.1-flash-NVFP4.basalt`
- GPU: RTX PRO 6000 Blackwell, SM120, 450 W
- Configuration: NVFP4 experts all resident, INT8 KV, 1,048,576 session cap, elastic KV pool, `max-running=12`, `ple-io ram`, 15 CPU pool workers.
- Native BasaltBench: conv 157±12, struct 337±2, prose 124±2 tok/s.
- BetterBench: C1 150.6 aggregate, C12 255.2 aggregate tok/s.

## Active execution path
- `src/models/hy4flash/session_run.cpp` -> `layer_replayed` / `layer_batched`.
- `src/models/hy4flash/session_moe.cpp` -> routing, `doorbell_publish`, host-side `tier_->join()`/`moe_plan`, then Graph 2.
- NVFP4 resident decode path uses `src/kernels/cuda/mxfp4_resident.cuh`, `nvfp4_grouped_mma.cuh`, `moe_ffn.cu`, `expert_plan.cu`, `quantize_act.cu`, `router.cu`.

## First investigation: Issue #4966 relevance
- The active NVFP4 path still has mapped doorbell synchronization and explicit graph boundaries (comments in `session_moe.cpp`: Graph 0, host expert placement, Graph 2).
- Routing expert IDs are produced on GPU, but the expert plan is built on host for the resident tier. `#4966` is therefore potentially relevant; STQ-specific device MoE symbols are not present in this NVFP4 path and require an equivalent, not a blind port.

## Profiling state
- Nsight Systems and Nsight Compute are not installed in the VM or host toolkit image.
- CUDA `compute-sanitizer` is available.
- Next: inspect `session_moe.cpp` around replayed graph boundaries and identify the smallest host synchronization trace; install/use profiler only if available without replacing runtime dependencies.

## Changes
- Persistent request and progress files created.

## Rejected experiments
- Direct source changes not started: profile first.
- PCIe optimization rejected as primary path: measured traffic 100–200 MB/s, experts resident.

## Next action
1. Trace `layer_replayed` and batch `moe` host/D2H synchronization exactly.
2. Quantify one-layer replay timeline/launch count with source instrumentation or Nsight Systems if available.
3. Rank five dominant measured costs before changing kernels.

## Dynamic observations 2026-12-27
- BasaltBench C1 repeated visible: conv 157±12, struct 337±2, prose 124±2 tok/s; build reported `d2c6d8db8f`, but was repeated on the pre-rebuild service while source branch is `8c9c1a24`. Keep these as operational reference only; the controlled optimization baseline must use the newly built `8c9c1a24` binary for all A/B tests.
- BetterBench REV9 C3 207.9, C4 227.9, C5 231.2 aggregate tok/s. C4 is the practical scale knee around +9.6% from C3; C5 adds only +1.4%, while TTFT rises and per-request decode falls.
- BetterBench original C1/C4/C8/C12 telemetry: C1 150.6, C4 219.1, C8 243.6, C12 255.2 aggregate tok/s; remote P16 GPU averaged 446.5 W, 80.4 C, 97.5% utilization, peak 462 W, 85 C. No Xid/AER/link loss during the campaign.
- `request_v1` explicitly prioritizes Step 1 and no broad sweep. Next benchmark scope after kernel changes: C1/C4/C8/C12, with native fixture retained separately.
- VM currently 110 GiB; no ballooning; 16 GiB inactive swap; 41–43 GiB remains after model+PLE load. At the next controlled restart, 100 GiB is a candidate but is not changed in this profiling turn.

## Issue #4966 source trace
- `Session::layer_replayed` captures three replay segments around a host join: graph 0 before MoE routing, `moe_head`, `doorbell_publish`, `tier_->join()`/`tier_->place()` for resident experts, then graph 1/2 depending layer type.
- `ensure_tier` uses mapped host staging and `doorbell`; routing IDs are GPU-resident until publish. The CPU still creates/plans the dispatch and joins expert completion for every replay.
- This is a real host/device synchronization boundary, not inferred from utilization. A device-side MoE plan equivalent can be justified, but STQ symbols in #4966 cannot be copied directly into the NVFP4 `mxfp4_resident` path.

## Instrumentation patch 2026-12-27
- Added opt-in host timing `BASALT_PROFILE_NVFP4_PLAN=1` around NVFP4 non-EXL3 decode: router ID wait, CSR/lookup setup, and plan upload/grouped launch enqueue.
- No added CUDA synchronization and no timing work when disabled. Build passed with `cmake --build --preset release -j16`.
- `ctest -R 'hy4|expert|nvfp4|moe'` found no registered tests in the current build; this is a test inventory gap, not a pass claim.
- Patch commit follows after human source review and before runtime profiling.

## Instrumentation patch 2026-12-27
- Added opt-in host timing `BASALT_PROFILE_NVFP4_PLAN=1` around NVFP4 non-EXL3 decode: router ID wait, CSR/lookup setup, and plan upload/grouped launch enqueue.
- No added CUDA synchronization and no timing work when disabled. Build passed with `cmake --build --preset release -j16`.
- `ctest -R 'hy4|expert|nvfp4|moe'` found no registered tests in the current build; this is a test inventory gap, not a pass claim.
- Patch commit follows after human source review and before runtime profiling.
