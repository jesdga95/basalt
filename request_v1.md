Basalt Hy4.1 Flash: GPU Kernel Optimization Request V1

## 0. MANDATORY: Persist this request

Immediately create the file:

`request_v1.md`

in the root of the current Basalt repository.

Save this entire request verbatim.

This file is the persistent specification for the optimization project.

Rules:

1. Read `request_v1.md` before starting work.
2. Re-read it after context compaction, session restart, or substantial implementation changes.
3. Do not silently modify or weaken its requirements.
4. Maintain a separate `optimization_progress.md` containing measurements, changes, failures, and next actions.
5. Preserve both files throughout the project.
6. Do not replace this request with a shorter summary.
7. If implementation decisions conflict with this request, follow the request unless doing so would cause a correctness or safety problem.

The primary goal is measurable inference performance improvement.

Do not spend the project merely researching or writing reports.

---

# 1. Target system

Hardware:

- NVIDIA RTX PRO 6000 Blackwell Workstation Edition
- Compute capability SM120
- 96 GB GDDR7
- 1,792 GB/s theoretical memory bandwidth
- 450 W configured power limit
- Intel Core i9-139xx HX
- ThinkPad P16 Gen 2
- Thunderbolt 4, PCIe Gen3 connection
- 15 CPU pool workers

Model:

- Tencent Hy4.1 Flash
- NVFP4 experts
- All experts GPU-resident
- Approximately 8 GB VRAM free for KV cache
- Pinned host RAM
- No CPU expert execution
- No expert offloading
- No swap

Measured PCIe traffic: approximately 100–200 MB/s during C1–C12.

Do not waste time optimizing PCIe transfers without evidence that they affect decode latency.

Power limit must remain 450 W.

## Existing measurements

Native BasaltBench C1:

123–338 output tokens/s depending on workload.

BetterBench:

- C1: 150.6 aggregate tokens/s
- C12: 255.2 aggregate tokens/s

GPU:

- 98–99% utilization
- 446.5 W average power
- 462 W reported peak
- 80.4°C average
- 85°C peak

No new Xid, AER, or link failures.

These measurements are the initial reference, not a substitute for controlled local baselines.

---

# 2. FIRST PRIORITY: Inspect GPU-resident MoE CUDA Graph execution

Source:

https://github.com/jesdga95/basalt/issues/4966

This is the most important existing optimization proposal to investigate first.

The issue describes a GPU-resident STQ v8 MoE execution path that eliminates CPU-side doorbell synchronization.

Relevant functions and concepts:

- `Session::layer_replayed`
- `moe_head`
- `moe_plan`
- `exl3_expert_grouped_v8_dev`
- `weighted_sum_window`
- `ensure_dev_moe`
- `dev_moe_ok`
- `dev_moe_run`

Relevant source files:

- `src/models/hy4flash/session_internal.hpp`
- `src/models/hy4flash/session.cpp`
- `src/models/hy4flash/session_moe.cpp`

The proposal eliminates unnecessary host synchronization between graph segments.

For fully resident STQ v8 layers, it allows:

- SWA layers to execute inside Graph 0.
- Full-attention layers to use Graph 0, kCells, and Graph 1.
- No host doorbell.
- No additional Graph 2.

### Required investigation

Trace the current NVFP4 Hy4.1 execution path.

Determine:

1. Is routing performed entirely on the GPU?
2. Does any MoE layer require device-to-host synchronization?
3. Does the CPU select or dispatch experts during decode?
4. How many CUDA Graph replays occur per generated token?
5. Can routing and expert execution be captured together?
6. Are there unnecessary graph boundaries?

IMPORTANT:

Issue #4966 targets STQ v8.

Do not assume its patch directly applies to NVFP4.

Verify the active NVFP4 implementation.

If the same synchronization problem exists, implement an equivalent device-side solution.

If it does not exist, record that fact and move on immediately.

Do not spend hours adapting an irrelevant patch.

---

# 3. SECOND PRIORITY: Profile existing NVFP4 expert kernels

Basalt kernel directory:

https://github.com/jesdga95/basalt/tree/main/src/kernels/cuda

Inspect these files first:

`src/kernels/cuda/nvfp4_grouped_mma.cuh`

`src/kernels/cuda/mxfp4_resident.cuh`

`src/kernels/cuda/moe_ffn.cu`

`src/kernels/cuda/expert_plan.cu`

`src/kernels/cuda/expert_tile.cuh`

`src/kernels/cuda/quantize_act.cu`

`src/kernels/cuda/router.cu`

`src/kernels/cuda/window_gemm_nvfp4.cu`

Trace the exact functions invoked by the active Hy4.1 NVFP4 decode path.

Do not optimize inactive kernels.

## Measure

For the dominant expert kernels:

- Execution time
- Number of launches
- DRAM throughput
- Tensor Core utilization
- SM utilization
- Occupancy
- Register pressure
- Local memory spills
- Warp stalls
- Memory access efficiency

Determine whether the bottleneck is:

A. Memory bandwidth

B. Tensor Core throughput

C. Inefficient GEMM dimensions

D. Routing overhead

E. Launch overhead

F. Synchronization

G. Register spilling

H. Unnecessary intermediate memory traffic

Do not infer the bottleneck from GPU utilization or power consumption.

---

# 4. THIRD PRIORITY: Compare FlashInfer SM120 Fused MoE

Primary source:

https://github.com/flashinfer-ai/flashinfer

Specific SM120 implementation:

https://github.com/flashinfer-ai/flashinfer/issues/6504

This development targets cuDNN Frost MoE grouped GEMM on SM120.

Relevant capabilities:

- NVFP4 grouped GEMM
- SM120 support
- Swap-AB orientations
- Block-scaled matrix multiplication
- Fused intermediate quantization for supported formats
- FC1 and FC2 expert stages

Investigate whether the implementation can replace or improve Basalt's current NVFP4 expert kernels.

### Important compatibility investigation

https://github.com/flashinfer-ai/flashinfer/issues/2723

This issue documents SM120 grouped NVFP4 GEMM problems.

Specific concerns:

- Incorrect output from certain CUTLASS kernels
- Architecture capability checks
- Slow fallback tactics
- CUDA architecture target differences
- `compute_120a` versus `compute_120f`
- CUDA 13 compatibility

Do not copy SM100 kernels and assume they work on SM120.

Do not use a fallback kernel merely because it produces correct output.

### Required procedure

1. Identify the current Basalt expert GEMM dimensions.
2. Identify the active weight and activation layouts.
3. Check the FlashInfer/cuDNN Frost supported layouts.
4. Check scaling-factor compatibility.
5. Verify SM120 compilation.
6. Build a minimal standalone kernel comparison if feasible.
7. Benchmark the same matrix dimensions and batch sizes.
8. Compare latency against Basalt's existing kernel.
9. Integrate only if the result justifies the complexity.

Focus on C1 and C12.

A kernel optimized for large batches may perform worse at C1.

Do not integrate FlashInfer as a large dependency unless necessary.

Prefer extracting or adapting a suitable kernel while respecting its license.

---

# 5. FOURTH PRIORITY: Fused MoE operations

Inspect whether Basalt unnecessarily separates:

- Expert routing
- Expert planning
- Activation quantization
- Expert GEMM
- Activation
- Down projection
- Expert scaling
- Output reduction

Look for opportunities to eliminate intermediate global-memory writes.

Potential improvements:

1. Fuse activation quantization into GEMM preparation.
2. Fuse activation functions with expert projections.
3. Fuse expert scaling with output reduction.
4. Reduce temporary tensor allocations.
5. Reuse existing buffers.
6. Reduce unnecessary CUDA kernel launches.

Use the current Basalt implementation as the baseline.

Do not perform a major rewrite without profiling evidence.

Estimate the maximum possible end-to-end speedup before implementing.

---

# 6. FIFTH PRIORITY: DFly2.1 speculative decoding

Official Hy4.1 information:

https://github.com/Tencent-Hunyuan/Hy4-flash

SGLang implementation reference:

https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash

Hy4.1 Flash includes a built-in speculative drafter.

Investigate the current Basalt implementation.

Determine:

- Whether DFly2.1 is enabled
- Draft length
- Verification strategy
- Acceptance rate
- Draft latency
- Verification latency
- Number of target-model passes
- Additional VRAM consumption

Compare speculation enabled versus disabled.

Do not optimize draft generation unless its cost or acceptance behavior materially limits throughput.

Preserve output correctness and supported sampling behavior.

Test C1 and C12 separately.

---

# 7. SIXTH PRIORITY: Attention kernels

Basalt:

`src/kernels/cuda/window_gemm_nvfp4.cu`

Also inspect the actual Hy4.1 sparse-attention and sliding-window decode implementations.

FlashInfer:

https://github.com/flashinfer-ai/flashinfer

SGLang:

https://github.com/sgl-project/sglang

Investigate:

- Sparse attention index selection
- MLA decode
- Sliding-window attention
- KV-cache reads
- Top-K selection
- RoPE operations
- Kernel fusion

Check whether attention is a significant part of total decode time.

If attention contributes only a small percentage, do not prioritize it.

Preserve Hy4.1-specific attention semantics.

---

# 8. Additional Basalt optimization reference

https://github.com/jesdga95/basalt/issues/4965

This issue proposes:

- Fused STQ expert dequantization
- Four-slot dequantization ring
- Improved expert interleaving

These optimizations target specific STQ/prefill operations.

Do not blindly apply them to GPU-resident NVFP4 decode.

Only investigate further if the relevant code path is active or the technique can be adapted with clear benefit.

---

# 9. Profiling instructions

NVIDIA documentation:

https://docs.nvidia.com/nsight-compute/ProfilingGuide/

Use Nsight Systems first for the execution timeline.

Identify:

- CPU/GPU synchronization
- CUDA Graph boundaries
- Kernel launch gaps
- GPU idle periods
- Stream dependencies
- Dominant kernel groups

Then use Nsight Compute on only the most expensive kernels.

Collect:

- SpeedOfLight
- ComputeWorkloadAnalysis
- MemoryWorkloadAnalysis
- Occupancy
- SchedulerStats
- WarpStateStats

Use available equivalent metric sections if names differ in the installed version.

Do not run full profiling over thousands of decode iterations.

Profile representative iterations after warmup.

If profiler replay is expensive, reduce the target kernel set.

Avoid unnecessary instrumentation overhead.

Produce a ranked list of the five largest measured costs.

---

# 10. Benchmark protocol

Use existing BasaltBench and BetterBench.

Test:

- C1
- C4
- C8
- C12

Use identical workloads before and after each change.

Preserve:

- Model
- Quantization
- Context
- Sampling
- Power limit
- Benchmark configuration

For each optimization:

1. Build.
2. Run focused correctness tests.
3. Run a short warmup.
4. Benchmark the affected workload.
5. Compare against baseline.
6. Keep or revert.

Use ABBA testing for promising changes.

Avoid extensive sweeps.

Record:

- Output tokens/s
- Per-request TPOT
- TTFT
- GPU power
- GPU clocks
- Temperature
- VRAM usage
- Errors

Do not confuse aggregate throughput with per-request throughput.

Do not compare unrelated benchmark categories.

---

# 11. Implementation workflow

Work in a dedicated Git branch.

Preserve unrelated local changes.

Create:

`request_v1.md`

`optimization_progress.md`

The progress file must contain:

- Baseline commit
- Current commit
- Active model configuration
- Active kernel paths
- Measured bottlenecks
- Changes implemented
- Benchmark results
- Rejected experiments
- Next action

After every successful optimization, update the progress file.

Do not rewrite the original request.

Implement changes incrementally.

Prefer small patches that can be independently benchmarked.

Do not modify the GPU power limit.

Do not alter quantization or sampling to artificially improve throughput.

Do not merge untested external kernels.

---

# 12. Strict prioritization

Start with these exact investigations:

**Step 1**

Inspect Issue #4966 and determine whether the NVFP4 path contains equivalent host synchronization.

**Step 2**

Profile the active NVFP4 MoE kernels.

**Step 3**

Compare Basalt's grouped GEMM against the SM120 cuDNN Frost candidate from FlashInfer Issue #6504.

**Step 4**

Implement the highest-value low-risk improvement.

**Step 5**

Benchmark C1 and C12.

**Step 6**

Keep the improvement if correctness and performance is satisfactory.

**Step 7**

Continue with the next measured bottleneck.

Do not spend excessive time on speculative optimizations.

If a candidate does not produce useful improvement after two focused attempts, document it and move on.

---

# 13. Final objective

Improve real Hy4.1 Flash NVFP4 inference performance on the single RTX PRO 6000 Blackwell Workstation GPU.

The existing baseline is approximately:

- BetterBench C1: 150.6 tok/s
- BetterBench C12: 255.2 tok/s

These are not guaranteed achievable values for every workload.

The objective is measurable improvement over equivalent baselines.

Prioritize:

1. C1 decode throughput.
2. C12 aggregate throughput.
3. Correctness.
4. Stable execution at 450 W.
5. Minimal implementation complexity.

Do not use B300 TP4 benchmark results as targets.

Do not waste time on PCIe optimization without evidence.

Do not assume GPU utilization means optimal efficiency.

Do not stop after producing a report.

**Save this request to `request_v1.md` immediately, inspect the real Basalt execution path, profile the dominant kernels, implement the highest-impact optimization, and benchmark it.**
