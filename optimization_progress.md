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


## Independent browser review – 2026-12-27 (branch e90a59770f023644068a866b05bf2f66ff1374e2)

Compared against upstream 52948855ebd085f9630eb9b051bb34ab4e431bac: four local commits, five upstream commits behind, common base 8c9c1a2469055ec076235474bca3fb4ad7c05ab2. Only source change is 38 added instrumentation lines in session_moe_prompt.cpp; no performance fix or controlled ABBA evidence yet. Do not mix the operational d2c6d8db8f binary with the new baseline.

**Review of instrumentation (L14–16, 648–654, 718–719, 870–884):**
- Environment presence check activates even for BASALT_PROFILE_NVFP4_PLAN=0 and violates CONTRIBUTING.md (no environment knobs). Convert to existing diagnostic CLI/config mechanism or remove after experiment. Gate on actual type 40 for gate/up/down, all-main/no-peer/no-lossy; !exl3 alone includes Q4_K/MXFP4 etc.
- thread_local lifetime cumulative means mix R, layer, warmup, sessions and configurations; unique/entries/layer/rows in each log describe only the last sample, not the averages. Reset at capture start, aggregate by actual R/bucket and phase; record count, sum and useful percentiles. Keep log outside hot path / compare instrumentation-on overhead.
- await_us includes preceding queued GPU work and overlap with shared expert; it is NOT pure avoidable host overhead. plan_us ends before make_plan; enqueue_us includes CPU plan building, launches and optional fetch waits, not GPU duration. Weighted sum and graph launch GPU costs are not measured. Capture CUDA timelines or sampled CUDA events without synchronization per layer; do not sum overlapping time as an Amdahl fraction.
- No tests registered is not a pass. Build with BUILD_TESTING=ON and run actual expert/kernel parity plus model greedy identity. No performance claim until ABBA evidence.

**TASK-QUESTION-001 answered:** #4966 is conceptually applicable; active source is moe_head -> publish/await_ids -> host CSR/lookup/fetch/put_words -> native_expert_grouped_clamped -> weighted_sum_window, not STQ v8. SWA solo Graph0/host/Graph2; sparse Graph0/cells/Graph1/host/Graph2; batch actual R differs from bucket Rb. Reuse kernels::moe_plan and qwen4exp device-planning patterns. Preserve q8_1, clamped SwiGLU, FP32 accumulation and slot-order weighted sum. Guard actual residency and stable per-layer device pointer tables; invalidate on prompt/vision/KV lending/reclaim, slot/sleep changes, or pointer generation mismatch; fallback host for nonresident/mixed/lossy. Warm moe_plan and shared memory before capture. Test R=1/4/8 and real wide batch separately. Never let padded rows route; preserve storage/alias contract and kernel dispatch (cap_groups vs real groups). Source: https://github.com/jesdga95/basalt/issues/4966, https://github.com/jesdga95/basalt/blob/52948855ebd085f9630eb9b051bb34ab4e431bac/src/models/hy4flash/session_moe_prompt.cpp#L490-L850 .

**TASK-QUESTION-002 partial:** NVIDIA official Download Center lists standalone Nsight Systems 2026.6.1 Linux installer and Nsight Compute 2026.4.1 (CUDA 13.5 Update 1): https://developer.nvidia.com/tools-downloads/ . Install only standalone profiler / CLI in guest after checking distro and driver requirements; use nsys status -e, nsys --version, ncu --version. CUDA trace usually works as current user when launching own process; CPU perf events/GPU counters may require permissions, especially ncu ERR_NVGPUCTRPERM. Do not change VFIO or driver. Exact local package filename/checksum and permissions still to verify; do not invent. If install stalls, use existing CUDA events and window_sync instrumentation first.

**TASK-QUESTION-003 answered for admission, not speed:** FlashInfer PR #6504 merged SM120a W4A4 Frost grouped GEMM; no packed FP4 fused FC1 on SM120; reported geometric mean 1.137x vs CUTLASS for <=16 rows on 600 W server edition, not Basalt. Hy4.1 H=1536, I=1536 passes Frost 128 alignment (also low-latency H/512, I/128), E=512 top16; activation clamp, scale/layout and BF16 final output not interchangeable with Basalt q8_1/FP32. CONTRIBUTING explicitly rejects W4A4 decode, so no production integration of Frost W4A4; only evaluate compatible W4A8/W4A16 with original precision and full parity/quality. Do not relax SM100 guards. https://github.com/flashinfer-ai/flashinfer/pull/6504 ; https://docs.flashinfer.ai/api/fused_moe.html .

**Important new candidate: upstream draft PR #4749** (https://github.com/jesdga95/basalt/pull/4749) explicitly targets real Hy4.1 square 1536x1536 NVFP4 geometry. Kernel parity 120 cases, 17.3% lower NVFP4 time in 24 groups/1 entry, median -5.76%, reported +2.72% end-to-end on partly-resident 5090 at 600 W; greedy whole-engine diverged, not production-ready. Review cherry-pick only in isolated branch and prove whole-model identity/residency. Existing 2304x1152 grouped MMA specialization is not the active Hy4.1 square kernel. Trace actual native_expert_grouped_clamped->grouped_impl->launch_gu/down (type40), rather than listing all available kernels. Model docs and PR confirm 1536x1536.

## NVFP4 theoretical roofline (decimals GB; not benchmark claims)
Expert weights: Hy 41*16*3*1536*1536=4.643094528B active, 2.611740672 GB per plain target row; all 41*512 experts=148.579024896B/83.575701504 GB. Nano 28*10*2*768*4096=1.76160768B active, 0.99090432 GB; all experts 90.194313216B/50.734301184 GB (hypothetical NVFP4; released Nano MXFP4 4.25b/w). Qwen FN 48*10*3*2560*640=2.359296B active/1.327104 GB; all 120.7959552B/67.9477248 GB. The 59 GiB Hy Engram lookup table is not scanned per token, only selected rows and projection. Ignore lookup capacity, measure actual lookup latency; no PLE optimization without evidence.

Nominal active counts 12/7/6B are approximate, not a byte manifest. Fully all-active NVFP4 hypothetical plain-row read ceilings at 1792 GB/s: Hy 265, Nano 455, Qwen 531 target rows/s. Real mixed checkpoints use higher precision dense; example proxy dense=(nominal_active-routed_active)*1.0625 bytes, experts at .5625 bytes: Hy 10.42845 GB/row ~172 raw rows/s, Nano 6.5567 ~273, Qwen 5.19535 ~345. Not exact because embeddings, attention, recurrent state, drafter, lookup, head, quant and workspace differ. Verify against local pack tensor manifest and measured DRAM bytes.

For R target verify rows in one pass, independent uniform routes expected distinct experts/layer U=512*(1-(1-k/512)^R), weights GB/step=L*U*bytes_per_expert/1e9 + D, target rows/s=1792*R/GB_step. Cache, skew and dense reuse change actual; emitted t/s=target rows/s*(emitted/R) after draft and non-weight overhead. Example Hy mixed proxy R=1/4/8/12/16/32/64/96 -> 172/403/540/627/698/938/1426/1968 raw target rows/s. At full 8 verify rows per request, 3.6 emitted/8 rows and 70-90% effective weight bandwidth, model-only illustrative C1 170–219, C4 295–380, C8 449–578, C12 620–797 output t/s before additional non-weight costs. Not hard targets, nor benchmark claims. C12 1000 requires higher acceptance/reuse/effective BW; use actual R, acceptance and measured U to explain rather than demand 1000 blindly.

Sources: https://github.com/jesdga95/basalt/pull/4749 ; https://github.com/jesdga95/basalt/issues/3690 ; https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json ; https://github.com/jesdga95/basalt/blob/main/docs/precision/qwen38-flash-next.md ; https://www.nvidia.com/en-eu/products/workstations/professional-desktop-gpus/rtx-pro-6000/ .

No local GPU execution by browser reviewer. 
## Step-1 measured result
- Opt-in timing captured on 17,280 NVFP4 `moe_rows` samples during concurrent decode.
- Cumulative averages at the last sample: `await_ids≈629 µs/layer`, host CSR/lookup/setup `≈1.56 µs/layer`, plan upload/grouped launch enqueue `≈10.31 µs/layer`.
- Host planning is NOT the C4 bottleneck. Device-side CSR implementation would at best address ~1.6 µs/layer (~64 µs across 41 layers), versus ~629 µs/layer waiting for router IDs.
- The likely target is therefore `await_ids`: determine whether those ~0.6 ms are useful overlapped GPU routing/attention time, or an avoidable host/device synchronization bubble.
- Next measurement must use GPU events/Nsight timeline. Do not implement `dev_moe` yet.

## Step ordering update
1. Profile timing and GPU idle around `await_ids` / graph0/graph1 boundary.
2. If GPU is busy during await, preserve and avoid device-plan rewrite.
3. If GPU idle, remove/reduce doorbell D2H dependency or combine graph/planning.
4. Only then rank NVFP4 grouped GEMM kernels.


## Follow-up — accelerated upstream coordination and Astra review (2026-12-27)
Owner asked for a strict 8-hour submission-ready deadline and a second independent architecture review, plus broader upstream research. Task list revised in 7dec0ff8432d50bdf211fe7a885bba141be187dd; new upstream_review.md committed c767953b5e2af2e6b4bbd93490cea4874e2eb299. Upstream main checked at d9ec2585bd5d389a593e0f605656d37ca10c16fa, 11 commits beyond original local base; 168 distinct open PRs returned and screened, targeted descriptions and changed files reviewed. No safe equivalent landed for full-resident Hy NVFP4 device planning found; #4097 directly touches this file and synchronization; #4749 draft and #3719 overlap shared kernel, #4610 window GEMM, #3658 rounding, #3923 concurrent benchmarking. Do not duplicate. Full list, direct overlap decisions and Astra design constraints: upstream_review.md. Snapshot not exhaustive across future PRs; refresh every 30 minutes and immediately before submitting.

Astra flagged concrete safety bugs that must be prevented: moe_plan blob[x] unchecked (-1 invalid), start[cap+2], true R vs Rb capture, publish includes Q8_1 quantization, no seq increment without actual publish, stable output-row table, pointer-lifetime proof beyond backing_epoch. First implement exact-R plan outside graph capture, then guarded solo/sparse/batch variants with proof. No source patches or local GPU tests performed in this review; no performance results claimed. Use only independently validated small PRs by T+8h, keep unproven work draft and report blocker honestly. Local Hy4.1 primary subagent; independent local reviewer plus free Beam Contributor (public/non-sensitive only; training and 30-day retention per official Go docs), exclusive GPU for benchmarks. Owner controls upstream submission.

### Concurrent local-agent update observed during final verification
Head advanced to `413fd58bd09b4c22c2f052e7ba4d4445dbd06292` (“Tighten NVFP4 plan timing instrumentation”). Reviewed its actual diff: it now enables only exact "=1" and checks both el.gu_type/d_type == 40, addressing two earlier guard defects. However getenv is evaluated on EVERY call before the static initializer guard; even with instrumentation disabled this adds unnecessary hot-path work and results are fixed by the first call. For a temporary local instrument only, move the getenv inside a once-initialized lambda, or preferably use existing diagnostics; remove the env setting entirely from any upstream patch. Per-shape/session/phase aggregation, last-sample labeling, GPU wait vs CPU cost separation, and real tests still open. No benchmark or correctness evidence in that commit. Do not mark complete; retain local work and continue P0. User-facing 8h timer starts with local execution, not this review.
