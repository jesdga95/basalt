# Basalt-T4: NVIDIA Tesla T4 (`sm_75`, Turing) Compatibility Report & Porting Plan

> **Hardware validation status:** This repository was analyzed and ported in a Linux build environment **without** an NVIDIA Tesla T4 GPU or `nvcc` CUDA Toolkit installed. Every item below distinguishes **static compatibility checks** from **hardware validation on physical Tesla T4 GPUs**. No benchmark numbers or runtime GPU test passes are claimed here.

## 1. Upstream Baseline

- **Upstream repository:** `jesdga95/basalt` (v0.11.0, MIT license)
- **Original target:** NVIDIA Blackwell (`sm_120` discrete, `sm_121` integrated DGX/RTX Spark), optional peer-tier kernels for Ada (`sm_89`) and Ampere (`sm_80`/`sm_86`).
- **Original CUDA requirement:** `CUDA_VERSION: "13.0.2"` in `.github/workflows/release.yml`, enforced by `cmake/requirements.cmake`.
- **Host compiler requirement:** GCC 13+ on Linux, MSVC 19.44+ on Windows, CMake 3.24+, C++20.
- **API server:** Python-based OpenAI & Anthropic compatible server under `serve/` (`GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, SSE streaming, web console, `basalt doctor`).

## 2. Target Hardware Constraints (NVIDIA Tesla T4 / `sm_75`)

| Feature | Blackwell (`sm_120`/`sm_121`) | Ampere (`sm_80`/`sm_86`) | Turing / Tesla T4 (`sm_75`) |
| --- | --- | --- | --- |
| Compute Capability | 12.0 / 12.1 | 8.0 / 8.6 | **7.5** |
| VRAM | 24–192+ GB GDDR7/LPDDR5X | 24–80 GB | **16 GB GDDR6** (320 GB/s) |
| Max Dynamic Shared Memory / SM | 99 KiB (opt-in) | 164 / 99 KiB | **64 KiB** (48 KiB default, 64 KiB opt-in) |
| FP16 Tensor Core MMA | `mma.sync.m16n8k16` | `mma.sync.m16n8k16` | **`mma.sync.m16n8k8`** (2x `k8` for `k16`) |
| INT8 Tensor Core MMA | `mma.sync.m16n8k32` | `mma.sync.m16n8k32` | **`mma.sync.m8n8k16`** (or `__dp4a`) |
| `ldmatrix.sync.aligned.m8n8` | Yes | Yes | **Yes** (`x1`, `x2`, `x4`, `trans`) |
| `cp.async` (global → shared) | Yes | Yes | **No** (synchronous copy fallback) |
| `mbarrier` / `cp.async.bulk` / TMA (`CUtensorMap`) | Yes | No | **No** |
| Hardware FP4 (`cvt.rn.f16x2.e2m1x2`) | Yes (`sm_120a`) | No | **No** (software LUT fallback) |
| Hardware FP8 (`cvt.rn.f16x2.e4m3x2`) | Yes (`sm_120a`) | No | **No** (software LUT / bit-unpack fallback) |
| Native BF16 Tensor Core / MMA | Yes | Yes | **No** (FP32 / clamped FP16 path) |
| Thread-Block Clusters (`cluster`) | Yes | No | **No** |
| Programmatic Dependent Launch (`griddepcontrol`) | Yes | No | **No** (standard stream launch) |
| CUDA Graphs | Yes | Yes | **Yes** |
| `dp4a` (`__dp4a` INT8 dot product) | Yes | Yes | **Yes** |

## 3. Dependency Audit Summary

### 3.1 Reusable Components (No Hardware-Specific PTX Changes Required)
- `src/platform/*` — OS abstraction, direct/mapped file I/O, memory advisory, dynamic cuBLAS loader (`cublas_library.cpp`).
- `src/core/*` (host parts) — conversation pool/cache, tier policy, KV floor, host planner, protocol.
- `src/program/*` (most) — CLI, tokenizer, grammar/JSON schema, OpenAI/Anthropic server runtime bridge.
- `serve/*` — OpenAI-compatible HTTP/SSE API (`GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`), config validation, web UI.
- `src/kernels/cpu/*` — AVX2 / AVX-512 / NEON CPU kernels for MoE expert offloading and CPU prefill.
- `src/spec/*` — speculative decoding controller and suffix drafter.

### 3.2 Architecture-Specific Blockers Identified
1. **Build system (`cmake/target_arch.cmake`, `CMakeLists.txt`, `cmake/requirements.cmake`)**:
   - Previously rejected any `CMAKE_CUDA_ARCHITECTURES` other than `120` or `121`.
   - Always appended `a-real` (`BASALT_CUDA_ARCH_A="${BASALT_CUDA_CC}a-real"`), which is invalid for `sm_75` (`nvcc` does not define `sm_75a`).
   - Enforced CUDA `13.0.2+` strictly; for Tesla T4 / Turing deployments, CUDA `12.x` (e.g., `12.4+` / `12.8`) is commonly deployed alongside Linux drivers `550+` (note: CUDA 13.x also requires checking whether `sm_75` is supported by the installed toolkit version).
2. **Core capability dispatch (`include/basalt/core/cuda_cc.hpp`)**:
   - Assumed `kCudaCC` is always `120` or `121`.
   - `cuda_cc_peer_compiled` and `cuda_cc_package_hint` did not know about `sm_75` Turing.
3. **PTX async / barrier / TMA helpers (`include/basalt/kernels/ptx_async.cuh`)**:
   - `cp_async_*` guarded with `__CUDA_ARCH__ >= 800`, silently becoming **no-ops** on `sm_75` instead of synchronous memory copies! That would cause silent data corruption if called on Turing without a fallback copy!
   - `mbarrier_*`, `bulk_g2s*`, `fence_proxy_async_cta` are `sm_90+` only.
4. **FP16 Tensor Core helpers (`include/basalt/kernels/mma_f16.cuh`)**:
   - Uses `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`sm_80+`).
   - Turing requires two `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` instructions to cover the same `k=16` dimension!
   - `mma_smem_ready` rejected devices with `cc_major < 8` (blocking `sm_75`).
   - `__nv_cvt_fp8x2_to_halfraw2` needs a pure software E4M3 → FP16 decode on `sm_75` (`__CUDA_ARCH__ < 890`).
5. **FP4 / E2M1 / E4M3 conversion helpers (`src/kernels/cuda/fp4_cvt.cuh`)**:
   - Uses `cvt.rn.f16x2.e2m1x2` and `cvt.rn.f16x2.e4m3x2` (`sm_100a`/`sm_120a` only).
   - On `sm_75`, software bit-accurate E2M1/E4M3 → packed FP16 conversion routines are required so no unsupported PTX is emitted.
6. **INT8 MMQ tensor-core helpers (`src/prefill/mmq/mma.cuh`)**:
   - Uses `mma.sync.aligned.m16n8k16.s32.s8.s8.s32` and `mma.sync.aligned.m16n8k32.s32.s8.s8.s32` (`sm_80+`).
   - On `sm_75`, `sm_75` only supports `mma.sync.aligned.m8n8k16.s32.s8.s8.s32` (so an `m16n8` tile splits vertically into two `m8n8k16` ops, and `k32` splits into four `m8n8k16` ops).
7. **Programmatic Dependent Launch (`include/basalt/kernels/pdl.hpp`)**:
   - `griddepcontrol.wait` / `griddepcontrol.launch_dependents` are `sm_90+`; `pdl_wait` and `pdl_launch_dependents` already compile to no-ops below `sm_90`. Runtime check `pdl_kernel_ok` safely disables PDL on `sm_75`.
8. **Shared memory 64 KiB cap on Tesla T4**:
   - Several upstream kernels (e.g., `mx_vhead.cu`, `q6k_vhead.cu`, `moe_tile.cu`, `qsa_prompt_union_split_d.cuh`) have `static_assert`s or tile sizes targeting Blackwell's 99 KiB opt-in shared memory limit. Those kernels need `sm_75` tile limits or reduced staging depth (`<= 64 KiB`).
9. **Heavy Blackwell-only prompt/prefill TMA kernels**:
   - `include/basalt/kernels/fp8_tma/*`, `src/prefill/moe_fp4_tma.cuh`, `src/kernels/cuda/expert_tma.cuh`, `src/kernels/cuda/stq_prompt_mxfp8_tma.cuh`, `src/prefill/fp8_gemm.cu`, `src/prefill/q8_gemm.cu`, `src/prefill/i8_gemm.cu`, `src/prefill/fp4_dense.cu`, `src/prefill/mx8_dense.cu`.
   - These require non-TMA Turing kernels or dispatch to Turing-compatible `cuBLAS` FP16/INT8 GEMM + `__dp4a` MMQ paths.

## 4. Phased Porting Plan

### Phase 1 (Implemented in this fork)
- Add `sm_75` (Turing) as a first-class `CMAKE_CUDA_ARCHITECTURES=75` target in `cmake/target_arch.cmake`, `CMakeLists.txt`, and `include/basalt/core/cuda_cc.hpp`.
- Introduce `include/basalt/backend/cuda/turing/`:
  - `turing_arch.cuh` — Turing (`sm_75`) constants, compile-time/runtime capability flags, shared memory cap (`64 KiB`), warp/MMA geometry.
  - `turing_fp_cvt.cuh` — Exact software E2M1 (FP4) → `half2`, E4M3 (FP8) → `half2`, BF16 → clamped `half2` conversions (zero `sm_89+`/`sm_120a` PTX).
  - `turing_mma.cuh` — Native Turing Tensor Core wrappers (`mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` and `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`) plus `m16n8k16` FP16 and `m16n8k16`/`m16n8k32` INT8 decomposition helpers.
  - `turing_copy.cuh` — Safe synchronous global→shared copy replacements for `cp.async` (fixes the upstream silent no-op on `sm_75`!).
- Introduce `include/basalt/backend/cuda/dispatch/arch_dispatch.hpp` — Compile-time and runtime GPU backend dispatch (`Turing`, `Ampere`, `Ada`, `Hopper`, `Blackwell`) with explicit unsupported-feature errors (never silently falling back to CPU).
- Wire Turing fallbacks directly into:
  - `include/basalt/kernels/ptx_async.cuh` (synchronous copy fallback on `__CUDA_ARCH__ < 800`, preventing silent no-op data corruption)
  - `include/basalt/kernels/mma_f16.cuh` (Turing `m16n8k8` FP16 Tensor Core decomposition, software E4M3 → FP16 decode, and `sm_75` support in `mma_smem_ready` with 64 KiB guard)
  - `src/kernels/cuda/fp4_cvt.cuh` (software E2M1 / E4M3 → FP16 decode on `__CUDA_ARCH__ < 1000`)
  - `src/prefill/mmq/mma.cuh` (Turing `m8n8k16` INT8 Tensor Core decomposition for `m16n8k16` and `m16n8k32`)
- Add `BASALT_CUDA_ARCHITECTURES` / `PEER_TURING` option and keep `sm_80`/`sm_86`/`sm_89`/`sm_120`/`sm_121` support intact.
- Add `scripts/build_t4.sh` helper build script and `docs/tesla-t4-setup.md` setup/running guide.
- Add static compatibility checker (`tools/t4_compat_check.py`) and CPU-runnable unit tests for Turing software FP4/FP8 conversion accuracy and architecture dispatch (`tests/cuda/turing_compat_test.cpp`).

### Phase 2 (Requires physical Tesla T4 GPU + CUDA Toolkit)
- Compile full engine with `nvcc` and `CMAKE_CUDA_ARCHITECTURES=75`.
- Audit and fix any remaining model-specific `.cu` files that use `static_assert(... <= 99 * 1024)` or raw inline `cp.async` / `mbarrier` / `fence.mbarrier_init.release.cluster` outside the shared headers.
- Run `cuobjdump --dump-ptx` verification to assert zero unsupported PTX instructions in `sm_75` cubins.
- Run real inference tests on a small dense model (e.g. FP16 / INT8 / Q4_K), then MoE offloading tests within 16 GB VRAM.
- Collect real prompt prefill tok/s, decode tok/s, peak VRAM, and CPU RAM benchmarks.
