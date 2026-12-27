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


## Follow-up code review and decisions — head f3cd8c2d (2026-12-27)
- Reviewed actual new source diff in f3cd8c2d1ab3d511344eb633801dedd98763e57e. Once-initialized lambda correctly avoids repeated getenv calls, exact "=1" and GU/down type40 guards retained. Accept **temporary diagnostic guard fix only**, not a performance patch or upstream-ready diagnostic. Env knob must not be submitted. No new test or benchmark result in this commit; keep P0 open until shape/window attribution, instrumentation overhead and registered tests pass.
- Compared branch from common base: only source changes are 41 inserted lines in session_moe_prompt.cpp (instrumentation); no device MoE path or kernel speedup yet. No separately committed QUESTIONS.md or new task-question document found in the diff; TASK-QUESTION-001/003 have answers above. Local agent's 17,280-sample progress finding is valuable. 629µs is not pure CPU overhead. 1.56µs setup is tiny; 41×1.56µs=64µs if each routed layer is visited once, NOT a measured per-token cost; 10.31µs enqueue includes several actions, not GPU compute. Investigate only nonoverlapped critical-path ready-to-consumer interval, including lost graph-launch opportunities and new device-plan overhead, before changing architecture.
- **Decision:** the task is evidence-driven, not mandatory graph redesign. If measured savings plausibly exceed 5% of whole verify-window time, implement minimal resident path with Astra invariants. Otherwise skip P2 within the 8h series and go immediately to actual square native expert kernels or batching/draft bottleneck. Select overlapping upstream patches by numerical/architecture compatibility and measured value, not by popularity. Existing contributor rules unchanged. Upstream main rechecked at d9ec2585bd5d389a593e0f605656d37ca10c16fa, unchanged from prior inventory. Recheck PRs before edit/submit.

### TASK-QUESTION-002 — actionable answer, no driver changes
Official NVIDIA Nsight Systems 2026.6.1 x86_64 CLI packages directly listed on https://developer.nvidia.com/nsight-systems/get-started :
- deb: https://developer.nvidia.com/downloads/assets/tools/secure/nsight-systems/2026_6/nsightsystems-linux-cli-public-2026.6.1.251-39333969.deb
- rpm: https://developer.nvidia.com/downloads/assets/tools/secure/nsight-systems/2026_6/nsightsystems-linux-cli-public-2026.6.1.251-39333969.rpm
The links are from NVIDIA's own download page; download access and file contents/checksum were NOT verified by browser reviewer. Verify in Linux VFIO guest, not on host; use installed existing nsys if compatible. Check /etc/os-release, uname -m, nvidia-smi, nsys --version, nsys status -e. Prefer distro-appropriate signed official package/repository or unpack to a private directory with dpkg-deb -x or equivalent when appropriate (inspect package metadata, locate nsys executable and check ldd; no sudo necessary for extraction). Record sha256sum of retrieved file for reproducibility; compare only to an independently published trusted vendor checksum/signature if available; a locally generated hash alone is not authenticity. Do not execute a downloaded installer without verification. Do not update NVIDIA driver, system CUDA, kernel, VFIO, sysctl, or relax security settings just to profile. Avoid host changes. If download/install/permission is blocked, spend at most 20 min and switch to event/NVTX fallback.
 
Official Nsight Systems User Guide https://docs.nvidia.com/nsight-systems/UserGuide/index.html confirms graph/node tracing, sampling-off and capture-range behavior. Example run template (replace variables with the actual already-validated engine/benchmark invocation; if engine launched separately, instrument the engine process, not merely HTTP client):
```bash
nsys status -e
nsys profile --trace=cuda,nvtx --cuda-graph-trace=graph --sample=none --cpuctxsw=none -o profile/hy41-graph "$BENCH_OR_ENGINE" "${ARGS[@]}"
# Use a short warm steady-state capture window via supported --delay/-y and --duration/-d
# or a temporary NVTX/CUDA profiler API start-stop around the warm decode window.
# Separate focused repeat with --cuda-graph-trace=node, if version supports it.
nsys stats profile/hy41-graph.nsys-rep
nsys export --type sqlite --output profile/hy41-graph.sqlite profile/hy41-graph.nsys-rep
```
Graph view first (lower overhead), node view short separate trace; confirm actual collection contains GPU kernel activities, decode not loading/prefill, and expected C1/C4/C12 slots. If hardware trace in guest unavailable, check supported --trace=cuda-sw with graph-level or host-only node options; check local --help. Use CPU NVTX ranges to correlate await/plan/enqueue with GPU producer and consumer; avoid per-layer sync. Mark profile data separate from unprofiled throughput. If GPU counter access denied (NCU), do not modify permissions; proceed with timeline and focused CUDA microbench. If Nsight unavailable, record preallocated CUDA events on existing streams outside graph capture surrounding actual graph launches; query only after naturally completed verify window, no event or sync per routed layer in production. This measures segment cost, not exact cross-stream critical-path gaps; if ambiguous use conservative bounds and advance to known dominant kernels. For NCU optional after timeline identifies exact kernel names, use --kernel-name regex:<actual-name>, --launch-skip and --launch-count 1 plus SpeedOfLight, MemoryWorkloadAnalysis, Occupancy/SchedulerStats; inspect --list-sections, no full engine replay or huge capture. Official: https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html .
 
**Remaining question:** actual installer availability, signature/hash, guest runtime permissions and trace evidence remain local-agent checks, not pre-verified. No new upstream submission or GPU execution by this reviewer. Do not request further approval for ordinary authorized profiling unless it requires sensitive changes, paid services, driver changes or disruption beyond the planned exclusive benchmark window.
## Nsight Systems decode trace — 2026-12-27 13:xx
- Exclusive one-shot C1 run with 4,096 context; service restored after trace.
- Native resident NVFP4 kernels dominate GPU kernel time: GU 117,000,495 ns (37.8%), down 61,208,858 ns (19.8%), combined 57.6%. q8 projections 16.6%, next 4.7%/4.4%. Doorbell publish 969,102 ns (0.3% total), 41 calls; D2H total 401,624 ns / 377 calls, about 2 KiB aggregate.
- Therefore device-side host-plan removal has a ceiling far below kernel optimization. `await_ids` host delay is mostly queued GPU dependency/overlap, not 0.6 ms pure bubble; do not implement #4966 device plan as first performance patch.
- Host timing remains useful only as synchronization placement evidence. The measured next candidate is direct NVFP4 grouped GEMM kernel specialization (PR #4749, 1536x1536 active Hy path).



## Owner handoff — upstream quality gate and final review
Created upstream.md (commit 3f9f41784f4edd7694937f34a9a338185fa109f7), made it mandatory in task.md (557c99c6d96b1707571e4ccfe0dcdb1a4ade844b), refreshed upstream_review.md (39722b3b7d145b06e4b69236a4b073a8ad1d5876). Current contributor rulebook and actual PR template were read from latest upstream main. Candidate selection and evidence are mandatory: compare equivalent alternatives on identical base/configuration, coordinate overlaps, reject unsupported superiority. After local/free implementation/review and successful initial tests/benchmarks, every relevant upstream candidate receives owner-authorized independent GPT-6.2 Sol Medium review and English PR preparation; rebuild/revalidate any review edits on the final SHA. Reserve time in eight-hour plan, do not claim readiness without complete evidence and reviewer verdict. No automatic upstream submission; owner approval unchanged. Snapshot still has only temporary profiling changes, no qualifying speed patch yet, so final Sol review is not triggered yet. Keep per-candidate stages in this progress file and complete small validated subset as soon as possible.


## Owner clarification — architecture-first, no hard optimization thresholds
The previous 5% P2 prioritization threshold/automatic skip decision and any other fixed numeric gain/loss gate are **superseded** by the owner's explicit instruction. Current upstream.md, task.md and upstream_review.md have been updated; the older analysis above is preserved as history, not a binding instruction. Every patch is a case-specific architecture/evidence/tradeoff decision. A standalone slowdown, neutral refactor or foundational change can be necessary for more substantial improvements later. Identify the actual dependencies and justify why alternatives are insufficient; benchmark original main, each incremental commit and the integrated series with all native conv/struct/prose and the applicable latency/prefill metrics. Show negative as well as positive percentages. Expected but not measured follow-up gains are hypotheses; never misstate a slower foundation as an immediate win. Do not silently submit slowed default behavior in violation of CONTRIBUTING; coordinate dependent coherent series with maintainer and prove integrated benefit where possible. Sol Medium final reviewer explicitly assesses whole architecture not isolated percentages.
 
Latest local Nsight result (recorded above): GU and down together 57.6% of recorded GPU kernel time in C1, doorbell publish ~0.3%; this supports direct kernel investigation as the current first performance opportunity, but aggregate GPU kernel time is not the critical path and cannot disqualify resident planning as architecture groundwork. No fixed automatic decision; revisit with C4/C12 profiles and concrete dependency evidence. No new GPU run performed by this reviewer.

## Compact handoff — 2026-12-27 14:xx
- Session context is large; preserve this checkpoint before compaction. No paid model fallback was used; local HY4.1 and local tools carry the implementation.
- VM is 100 GiB (`104857600 KiB`), 16 GiB inactive swap; baseline Basalt was disabled for exclusive PR #4749 benchmark, with the service to be re-enabled after the run.
- PR #4749 isolated worktree: `/srv/community-repos/basalt-pr4749`, SHA `7a3fce611d84b7f8a172b6126db76fcd6fe65545`, clean 30-line delta in `iq_kernels_launch.cuh`; kernel/1536 parity needs final validated command/output, not the invalid `--bench` invocation.
- Main branch `p16/opt-hy41-nvfp4-sm120` currently ends at `dc18d90fc`; architecture-first rules supersede fixed 5% cutoff. P1: direct NVFP4 square kernels; P2: resident-plan only if architecture/dependency evidence, not numeric automatic gate.
- Active exclusive ABBA is launched in guest output dir `/var/tmp/hy41-pr4749-abba-20261227-final`: order A1/B1/B2/A2 for conv, struct, prose. If incomplete, resume from missing files only. Do not compare against interrupted 110/100 GiB or mixed runs.
- Nsight C1 evidence: GU 37.8%, down 19.8%, combined 57.6%; doorbell 0.3%; D2H ~2 KiB. Therefore P3 kernel patch is the next measured performance candidate.
- After ABBA: calculate isolated kernel absolute/% delta, each fixture absolute/% delta and cumulative stack delta; record raw JSON. Run C1/C4/C8/C12 only after parity/greedy and native ABBA qualify. Then final GPT-6.2 Sol Medium review is required for candidate PR.
- SSH VM normal access is `ssh -J p16 z000g9hu@192.168.250.100`; P16 host port 2222 remains network-policy-sensitive and is not a VM authorization issue. Do not disable SSH authentication.

## PR #4749 controlled conv ABBA result — 2026-12-27
- VM 100 GiB, service disabled, VRAM empty before run. Same model, 450 W, INT8 KV, PLE RAM, 15 workers, `r=2`, conv fixture.
- A1 154.370/152.098 (mean 153.234, 1033/1154 tokens); B1 156.474/156.437 (mean 156.455, 1134/1008); B2 161.362/144.057 (mean 152.710, 1200/1046); A2 152.447/165.693 (mean 159.070, 1150/1200).
- A arm mean = 156.152 tok/s; B arm mean = 154.583 tok/s; delta = -1.569 tok/s (-1.00%). Acceptance A=56.590%, B=55.990%. Result is not a robust speed gain; B2 has 11.4% internal spread and EOS token counts differ.
- Native C1 whole-model qualification fails for #4749 on the current 450 W SM120 target. Keep as parity/reference evidence only; do not prepare production PR. Isolated kernel specialization may still be architecturally useful, but the current diff is not qualified as an end-to-end optimization.

## PR #4749 controlled conv ABBA result — 2026-12-27
- VM 100 GiB, service disabled, VRAM empty before run. Same model, 450 W, INT8 KV, PLE RAM, 15 workers, `r=2`, conv fixture.
- A1 154.370/152.098 (mean 153.234, 1033/1154 tokens); B1 156.474/156.437 (mean 156.455, 1134/1008); B2 161.362/144.057 (mean 152.710, 1200/1046); A2 152.447/165.693 (mean 159.070, 1150/1200).
- A arm mean = 156.152 tok/s; B arm mean = 154.583 tok/s; delta = -1.569 tok/s (-1.00%). Acceptance A=56.590%, B=55.990%. Result is not a robust speed gain; B2 has 11.4% internal spread and EOS token counts differ.
- Native C1 whole-model qualification fails for #4749 on the current 450 W SM120 target. Keep as parity/reference evidence only; do not prepare production PR. Isolated kernel specialization may still be architecturally useful, but the current diff is not qualified as an end-to-end optimization.

## Candidate ledger update — #3719
- #3719 modifies `native_down_sub8_kernel` and only selects for NVFP4 `n_ff=1152` or `512` via `down_sub8<TD>()`.
- Active Hy4.1 geometry is `n_ff=1536`, so the active `launch_down` branch remains generic `native_down_multi`; #3719 cannot affect current decode. Classified `defer/not active`, no GPU benchmark required.
- Candidate #4749 remains active because its new specialization condition exactly matches NVFP4 1536x1536.
- Controlled C1 conv ABBA for #4749 completed after VM=100 GiB reset and no competing service: A1=153.234, B1=156.455, B2=152.710, A2=159.070 tok/s; arm means A=156.152, B=154.583, delta=-1.00%. This is not a robust whole-engine gain; hold patch as architecture/reference only until stronger isolated kernel evidence and another workload qualify it.

## Local reviewer availability and PR #4749 decision
- Nano review over Mistral5-95B-4000 failed in the engine (VRAM ExpertCache allocation after 99/100 slots; queue/restart), then timed out. The review package was copied and public-only, but no final verdict was produced. Qwen4 endpoint on P16 was tested but the LiteLLM/OpenCode route did not connect. These are reviewer-infrastructure blockers, not code findings.
- Controlled C1 conv ABBA is the deciding evidence: PR B arm 154.583 vs baseline A 156.152 tok/s (-1.00%), with large per-run variation; struct earlier neutral -0.69%, prose +1.69%. No reproducible whole-engine gain.
- Current decision: reject #4749 as a production performance patch for this target. Keep as existing upstream draft and do not create a competing PR. Any future correction belongs to the existing draft and requires a demonstrated measured gain plus whole-model identity.

## NVFP4 1536 grouped-kernel phase measurement

- Added a benchmark-only 1536x1536 NVFP4 case to `iq_multi_parity --bench`, using the observed active rows 2/3/4/8/10 and entries-per-group 1/2/3. This is a diagnostic extension; the engine path is unchanged.
- VM/SM120 run passed `iq_multi_parity: 0 failures`. The raw phase log is `/var/tmp/iq1536-phase-20261227.log` in the guest.
- Old/new grouped totals (microseconds; old per-column decode / new decode-once) were mixed:
  - G=2, m=2: 10.9/9.7 (-11.0% new); GU 7.1/7.0 (-1.4%); Down 5.0/3.8 (-24.0%).
  - G=3, m=2: 13.3/11.6 (-12.8%); GU 9.0/8.3 (-7.8%); Down 5.4/4.5 (-16.7%).
  - G=8, m=1: 15.9/17.7 (+11.3% new); GU 10.6/12.2 (+15.1%); Down 6.4/6.7 (+4.7%).
  - G=10, m=1: 18.5/20.4 (+10.3% new); GU 12.1/13.9 (+14.9%); Down 7.5/7.7 (+2.7%).
- Active values vary by row/entry geometry, so no global old/new switch qualifies. The isolated evidence explains the earlier whole-engine ABBA instability: a local win at low groups/m=2 can coexist with a regression at G=8..10/m=1. Further changes need a phase- and geometry-adaptive dispatch hypothesis, not the fixed specialization from PR #4749.

## NVFP4 1536 grouped-kernel phase measurement

- Added a benchmark-only 1536x1536 NVFP4 case to `iq_multi_parity --bench`, using the observed active rows 2/3/4/8/10 and entries-per-group 1/2/3. This is a diagnostic extension; the engine path is unchanged.
- VM/SM120 run passed `iq_multi_parity: 0 failures`. The raw phase log is `/var/tmp/iq1536-phase-20261227.log` in the guest.
- Old/new grouped totals (microseconds; old per-column decode / new decode-once) were mixed:
  - G=2, m=2: 10.9/9.7 (-11.0% new); GU 7.1/7.0 (-1.4%); Down 5.0/3.8 (-24.0%).
  - G=3, m=2: 13.3/11.6 (-12.8%); GU 9.0/8.3 (-7.8%); Down 5.4/4.5 (-16.7%).
  - G=8, m=1: 15.9/17.7 (+11.3% new); GU 10.6/12.2 (+15.1%); Down 6.4/6.7 (+4.7%).
  - G=10, m=1: 18.5/20.4 (+10.3% new); GU 12.1/13.9 (+14.9%); Down 7.5/7.7 (+2.7%).
- Active values vary by row/entry geometry, so no global old/new switch qualifies. The isolated evidence explains the earlier whole-engine ABBA instability: a local win at low groups/m=2 can coexist with a regression at G=8..10/m=1. Further changes need a phase- and geometry-adaptive dispatch hypothesis, not the fixed specialization from PR #4749.

- Orthogonal dependent-launch check (same new kernels, PDL off/on): every geometry favored on by 0.0-0.7 us; representative totals were G=2/m=2 10.4/9.7 us (-0.7 us, -6.7%), G=8/m=1 18.1/17.6 us (-0.5 us, -2.8%), and G=10/m=3 34.0/33.6 us (-0.4 us, -1.2%). Raw log: `/var/tmp/iq1536-pdl-20261227.log`.
- PDL is already the active default on this path, so this result is confirmation, not a candidate patch. It removes disabling PDL or a PDL-only dispatch change from the optimization set.

## HY4.1 1536 NVFP4 GU unroll candidate

- Added `native_gu_multi_kernel<40, false, 96>` for NVFP4 rows with `n_embd == 1536`. NVFP4 has 64 values/block and 4 calls/block, so 1536 is exactly 24 blocks / 96 calls. The existing 2304 and 2048 specializations use the same mechanism.
- The branch is geometry-specific in the host launch only: all formats and widths except NVFP4 1536 remain on their prior paths. No arithmetic or reduction order changes; the unrolled row preserves the same call/lane sequence.
- Rejected the adjacent Down-96 experiment: Down improved in several cases but regressed at G=3/m=3 (6.6 to 7.2 us) and G=10/m=3 (13.3 to 14.3 us). Its code was removed before qualification.
- Final `iq_multi_parity --bench`: 0 failures. Raw log: `/var/tmp/iq1536-gu96-final-20261227.log` in the VM.
  - G=4/m=2 GU: 10.0 to 8.6 us (-1.4 us, -14.0%); total 14.8 to 12.6 us (-14.9%).
  - G=8/m=2 GU: 15.0 to 12.3 us (-2.7 us, -18.0%); total 22.4 to 18.6 us (-16.9%).
  - G=10/m=2 GU: 17.3 to 14.2 us (-3.1 us, -17.9%); total 26.3 to 21.8 us (-17.1%).
  - Across the 15 measured G=2/3/4/8/10 and m=1/2/3 cases, GU was neutral or faster. Total is not monotonic only because the unchanged Down phase varies between runs.
- Real pack parity, layers 20 and 40: `native_expert_parity: 0 failures`, gate/up decode-once output equals per-entry output, GPU dequant differs in 0 of 7,077,888 values. Raw log: `/var/tmp/native-expert-gu96-final-20261227.log`.
- Qualification status: isolated kernel candidate only. Full native A1/B1/B2/A2 conv/struct/prose, C1/C4/C8/C12, greedy/quality, reviewer gates, and whole-engine correctness remain open.

## P16 joint-memory stabilization — 2026-12-27
- Owner authorized reducing the live VFIO guest from 100 GiB to 90 GiB and reducing Qwen4 caches. The live domain and repository renderer now use 90 GiB (`94371840 KiB`); helper commits are `f01d201`, `71417cd`, and `1065017` on `wip/p16-vm90-memory`.
- Qwen4's generated user-unit drop-in sets `resident-budget-gib 5`, `prompt-cache 2`, `checkpoint-pool-mib 2048`, and `conversation-cache-mib 2048`. Model, context, slots, PLE RAM, and GPU are unchanged. Before the cap, automatic placement loaded 16.8 GiB RAM experts and left about 9 GiB host `MemAvailable`; with the cap it loaded 5.5 GiB and placed 4,945 experts (8.1 GiB) on SSD.
- With both engines loaded, host and guest each had about 21 GiB available and swap did not increase. No new RAM-critical or stall message followed the smoke. Qwen4 and Hy4.1 both returned HTTP 200 with `OK` in reasoning-free C1 smokes (2.261 s and 0.114 s respectively); these are functional checks, not benchmark results. Raw responses are `/tmp/opencode/c1-qwen4-no-reasoning.json` and `/tmp/opencode/c1-hy41-no-reasoning.json` on the agent host.
- The valid GU96 ABBA directory `/var/tmp/hy41-gu96-abba-valid-20261227` contains only the four `conv` JSONs (A1/A2 baseline `99968ff6cc`, B1/B2 candidate `19191c59f5`). `struct` and `prose` are missing, so the required 12-file ABBA remains incomplete; no aggregate performance claim is made. The stale-B archive remains invalid.
- The Hy4.1 service is currently loaded. An exclusive native ABBA requires stopping that service and a fresh owner go-ahead. Because the VM/cache configuration changed after the four `conv` runs, those runs are historical for the current target; do not mix them with new `struct`/`prose` results. A new complete 12-run ABBA under the current 90-GiB/cap configuration is required for current qualification unless the owner explicitly accepts a separately labelled historical comparison. Quality/greedy and the mandatory reviewer gates remain open. Gen4 remains prepared but not applied.

## P16 Gen4 combined-fixture screen — 2026-12-27
- Gen4 x4 was activated after the controlled VM stop and `safe-reboot`; both link ends report 16.0 GT/s x4, the GPU limit remains 450 W, and both APIs passed reasoning-free health checks.
- The owner authorized an A1/B1 screening run with one engine process per arm and all `conv,struct,prose` fixtures in fixed order (`-r 2`, seed `20261227`). Build IDs: A `99968ff6cc`, B `19191c59f5`.
- Results (mean tok/s; ranges in raw JSON): conv A 156.0325, B 156.8400, delta +0.8075 tok/s (+0.5175%); struct A 336.9460, B 338.4035, delta +1.4575 tok/s (+0.4326%); prose A 125.5155, B 126.2490, delta +0.7335 tok/s (+0.5844%).
- Validation passed: two combined files, six normalized fixture files, exact commit prefixes, two repetitions per fixture, matching token counts, and all finishes `stop`. Service restoration reached API `loaded`.
- Raw archive: `/srv/llm-tools/p16-gen4-health-20261227/hy41-gu96-screen-combined-gen4-20261227.tar.gz`; SHA-256 `322aea4e5360e537ad9a9ae7b96fb08e96c00aaa100c99f83cc8466224114cc3`.
- This is only an A1/B1 screen with a combined-fixture warm/cold history. It is not ABBA, not a robust GU96 win, and must not be mixed with older separate-cold-start results. Full A1/B1/B2/A2, C1/C4/C8/C12, quality/greedy, and independent review gates remain open.
- The operational runner is `scripts/p16-native-abba.py` on infra branch `wip/p16-gen4-applied` (commit `4eb7c98` adds the fail-closed GPU guard). No Basalt upstream push is authorized by this entry.
