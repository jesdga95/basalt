# Core CUDA & Prefill Kernel Audit for Tesla T4 (`sm_75`)

Scope: exhaustive static audit of all **609** files under `include/basalt/` (398), `src/kernels/cuda/` (147), and `src/prefill/` (64) on branch `basalt-t4` (HEAD commit `47ffaab`).

> **Verification boundary:** This is a static source audit supplemented by targeted single-intrinsic `nvcc 13.0 -arch=sm_75 -cubin` checks (listed in [Section 2](#2-cuda-130-sm_75-intrinsic-verification)). No full repository build or Tesla T4 GPU execution has been run yet.

## 1. Executive Summary

Each flagged file is assigned to a single **mutually exclusive** primary bucket (worst finding wins); mixed files also call out lower-severity or properly guarded sub-items inline.

- **(A) Properly guarded / valid `sm_75` path** — `#if __CUDA_ARCH__ >= ...` or runtime CC/SMEM gate with a valid `sm_75` fallback (`sync_copy`, `m16n8k8`/`m8n8k16` emulation, software FP4/FP8 LUT, host-guarded `__trap()`, clean `return false`, or CUDA 13.0 verified software-fallback intrinsic).
- **(B) Silently broken guards** — `#if __CUDA_ARCH__ >= ...` falls back to an **empty / no-op** body on `sm_75` without trapping or falling back to a working implementation (silent data loss or missing synchronization if reached).
- **(C) Unguarded incompatibilities** — fails `nvcc -arch=sm_75` (unsupported PTX, hard `#error`, or missing symbols under `DM_REC_NO_CLUSTERS`), traps at runtime (device `__trap()` without a host CC check), or hard-aborts (`std::exit(1)` / `std::abort()` / `throw_runtime`) on `> 64 KiB` dynamic shared-memory opt-in on Tesla T4.

| Directory | Total Files | (A) Guarded / Valid | (B) Silently Broken | (C) Unguarded / Hard Fail | Total Flagged | Clean / Host-Only / PDL-Only |
|---|---:|---:|---:|---:|---:|---:|
| `include/basalt/` | 398 | 9 | 1 | 5 | 15 | 383 |
| `src/kernels/cuda/` | 147 | 21 | 0 | 33 | 54 | 93 |
| `src/prefill/` | 64 | 3 | 1 | 14 | 18 | 46 |
| **Total** | **609** | **33** | **2** | **52** | **87** | **522** |

Key highlights:
- **9 shared files** were already patched/added for Turing in commit `47ffaab` (`cuda_cc.hpp`, `arch_dispatch.hpp`, `turing/{turing_arch,turing_copy,turing_fp_cvt,turing_mma}.cuh`, `mma_f16.cuh`, `fp4_cvt.cuh`, `src/prefill/mmq/mma.cuh`).
- **2 silently broken (B) files** require careful handling so future callers do not silently drop copies/barriers on `sm_75`: `include/basalt/kernels/ptx_async.cuh:91-182` and `src/prefill/moe_iq_dev.cuh:506-517`.
- **Top blockers for compiling & running a dense model on Tesla T4 (`sm_75`) with Tensor Cores active** are detailed in [Section 3](#3-priority-1-core-dense-model-blockers).

## 2. CUDA 13.0 `sm_75` Intrinsic Verification

Targeted compile-only checks run with `/usr/local/cuda-13.0/bin/nvcc -arch=sm_75 -cubin` (CUDA 13.0, V13.0.88) to avoid false positives and confirm true blockers:

| Construct / Intrinsic | `sm_75` Result | Note |
|---|---|---|
| `__nv_cvt_float_to_fp8`, `__nv_cvt_fp8_to_halfraw`, `__nv_cvt_fp8x2_to_halfraw2`, `__nv_cvt_float2_to_fp8x2` | **OK** | CUDA 13.0 `cuda_fp8.hpp` guards native PTX with `__CUDA_ARCH__ >= 890` and emits software fallbacks on `sm_75` |
| `__bfloat1622float2`, `__floats2bfloat162_rn`, `__halves2bfloat162` | **OK** | Bit-conversion / software lowering on `sm_75` (still no native BF16 Tensor Cores or BF16 arithmetic) |
| `__hmax2` | **OK** | Compiles cleanly on `sm_75` in CUDA 13.0 |
| `ld.global.nc.L1::no_allocate.v4.u32` | **OK** | Compiles cleanly on `sm_75` |
| `prefetch.global.L2` | **OK** | Compiles cleanly on `sm_75` |
| `movmatrix.sync.aligned.m8n8.trans.b16` | **OK** | Introduced on `sm_75` (Turing) |
| `tanh.approx.f32` | **OK** | Compiles cleanly on `sm_75` |
| `ldmatrix.sync.aligned.m8n8.{x2,x4}[.trans].shared.b16` | **OK** | Introduced on `sm_75` (Turing) |
| `cvt.rn.bf16x2.f32` | **FAIL** | `ptxas`: `.bf16x2` / `cvt.bf16x2.f32` requires `sm_80+` |
| `mul.rn.bf16x2` | **FAIL** | `ptxas`: `mul.bf16x2` requires `sm_90+` (`.bf16x2` requires `sm_80+`) |
| `max.f16x2` (inline PTX) | **FAIL** | `ptxas`: `max.f16 or max.f16x2` requires `sm_80+` |
| `cvt.rna.tf32.f32` | **FAIL** | `ptxas`: `.tf32` requires `sm_80+` |
| `ld.global.nc.L2::256B.b32` | **FAIL** | `ptxas`: `.L2::256B` requires `sm_80+` |
| `cudaTriggerProgrammaticLaunchCompletion()` / `cudaGridDependencySynchronize()` | **FAIL** | Lowers directly to `griddepcontrol.*`, requires `sm_90+` |
| `cp.async.bulk.prefetch.L2.global` | **FAIL** | `ptxas`: `cp.async.bulk.prefetch` requires `sm_90+` |

Additional PTX hardware requirements confirmed from ISA/project targets:
- `cp.async.{ca,cg,commit_group,wait_group}`: `sm_80+`
- `mma.sync.aligned.m16n8k16.{f16,bf16}`, `mma.sync.aligned.m16n8k8.tf32`, `mma.sync.aligned.m16n8k{16,32}.{s8,u8}`: `sm_80+`
- `mbarrier.*`, `cp.async.bulk.*`, `CUtensorMap`/`cuTensorMapEncodeTiled`, `fence.mbarrier_init.release.cluster`, `__cluster_dims__` / `cg::this_cluster()`, `fence.proxy.async.shared::cta`, `setmaxnreg.*`, `griddepcontrol.*` / `cudaLaunchAttributeProgrammaticStreamSerialization`, `cudaLaunchAttributeClusterDimension`: `sm_90+`
- `cvt.rn.f16x2.{e2m1x2,e4m3x2}`, `cvt.rn.satfinite.e2m1x2.f32`, `mma.sync.aligned.kind::mxf8f6f4.*`, `mma.sync.aligned.kind::mxf4nvf4.*`: `sm_100a` / `sm_120a` (`sm_100+` family-specific)
- Dynamic shared memory per SM cap: **64 KiB (65,536 B)** max opt-in on Tesla T4 (`sm_75`) vs 99 KiB on `sm_86`/`sm_89`/`sm_120`

## 3. Priority 1: Core Dense Model Blockers

These are the highest-priority blockers in `libkernels.a`, `libkernels_tile.a`, `libmmq.a`, and shared headers required to compile and execute a dense model natively on Tesla T4 (`sm_75`) with Tensor Cores (`mma.sync.aligned.m16n8k8.f16` and `m8n8k16.s8`):

1. **`src/prefill/mmq/mmq_common.cuh:27-29`** — Hard `#error` rejects `__CUDA_ARCH__ < 800`, even though commit `47ffaab` already patched `src/prefill/mmq/mma.cuh:91-108` with exact Turing `m8n8k16` emulation.
2. **`src/kernels/cuda/gqa_mma.cuh:25,32,38`** + **`gqa_prompt_common.cuh:18,27,30`** + **`gqa_prompt_f16.cuh:77`** + **`gqa_prompt_i8.cuh:319,343`** — Core attention (`libkernels_tile.a`) has unguarded `m16n8k16.{f32.f16,f16.f16}`, `m16n8k32.{s8,u8}`, and `cp.async`.
3. **`src/kernels/cuda/gqa_attn.cu:281`** + **`gqa_prompt_i8.cuh:568,590`** — With `HD = 256` (`gqa_common.cuh:18`), dynamic shared memory opt-in is **84,480 B (82.5 KiB)** for `PromptSmem16` (`prompt_f16_kernel` and `prompt_k8v5_kernel`), **83,968 B (82.0 KiB)** for `i8_smem<4>()`, and **100,352 B (98.0 KiB)** for `i8_smem<8>()`. All three exceed T4's 64 KiB cap and call `std::exit(1)`. (Note: `gqa_decode_mma.cuh` is 49,664 B and checks `cudaDevAttrMaxSharedMemoryPerBlockOptin` cleanly.)
4. **`src/kernels/cuda/dense_ops_rows.cuh:126,148,151,171,192,199,201,216,219,269,276-278,284,430,486,503,506,518-534`** (compiled via `dense_ops.cu` in `libkernels.a`) — Unguarded `cvt.rna.tf32.f32`, `tf32` MMA, `bf16` `m16n8k16` MMA, `cp.async`, and `sm_90` thread-block clusters (`__cluster_dims__`, `cg::this_cluster()`, `map_shared_rank`).
5. **`src/kernels/cuda/mhc.cu:367,408,416,417,423`** (`libkernels.a`) — Unguarded `cp.async.cg.shared.global`, `cp.async.commit_group`, `cp.async.wait_group` (can route directly through `ptx_async.cuh`).
6. **`src/kernels/cuda/native_bf16.cu:489`** (`libkernels.a`) — Unguarded `cp.async.bulk.prefetch.L2.global` (`sm_90+`, verified FAIL on `sm_75`).
7. **`src/kernels/cuda/q8_mma.cu:25,38,64,307,323,392,413`** (`libkernels_tile.a`) — Unguarded `cp.async`, `bf16` `m16n8k16` MMA, and `99 * 1024` stage sizing without a 64 KiB cap.
8. **`src/kernels/cuda/gdn_window.cu:29-31,52,55`**, **`gdn_window_seg.cu:56-59`**, **`gdn_window.cuh:214,217,227`**, **`gdn_segmented.cuh:6,9,10`**, and **`gdn_prompt.cu:63,79,86,92,298-314,510`** (`libkernels.a`, required for hybrid GDN models) — `DM_REC_NO_CLUSTERS` removes cluster kernels and `#include "gdn_segmented.cuh"` on `sm_75`, breaking compilation of `gdn_window.cu` and `gdn_window_seg.cu`; meanwhile `gdn_window.cuh` leaves `cp.async` unguarded inside `rec_split_kernel`, and `gdn_prompt.cu` leaves `cvt.rn.bf16x2.f32`, `bf16`/`tf32` MMA, `cp.async`, `mbarrier`, and `fence.mbarrier_init.release.cluster` unguarded.
9. **`src/kernels/cuda/native_mmvq_planes.cuh:390-397,418-463`** and **`src/kernels/cuda/native_mmvq_mx.cu:597-614,836-855,910-945`** — Device kernels guard `< sm_80` with `__trap()`, but the **host launchers lack `major >= 8` checks** (and `kQcSmemBytes<1,1,4>=88,192 B`, `<1,2,4>=97,536 B` exceed 64 KiB), causing runtime traps or opt-in throws if dispatched on `sm_75`.
10. **`include/basalt/kernels/kv_fp4.cuh:69-72`**, **`include/basalt/kernels/narrow_bf16.cuh:30,41,51-54,97`**, and **`include/basalt/kernels/cuda_launch.hpp:125-144`** — Shared headers with unguarded `e2m1x2`/`e4m3x2`/`bf16x2` PTX or missing `cudaDevAttrMaxSharedMemoryPerBlockOptin` validation.
11. **`src/kernels/cuda/head_topk.cu:31-37,48`** and **`src/kernels/cuda/head_topk_screen.cu:225`** (`libkernels_tile.a`) — Unguarded `cp.async`, `bf16` `m16n8k16`, and `u8.s8` `m16n8k32` MMA unconditionally compiled with `libkernels_tile.a`.

## 4. Shared Helpers Patched in Commit `47ffaab`

| File | Class | Details & Audit Notes |
|---|---|---|
| `include/basalt/core/cuda_cc.hpp` | **A** | Recognizes `kCudaCC == 75`, adds `cuda_cc_is_turing()`, `BASALT_PEER_TURING`, and Turing messages in `cuda_cc_package_hint()`. |
| `include/basalt/backend/cuda/dispatch/arch_dispatch.hpp` | **A** | `GpuArch::Turing` capability table accurately sets `64 KiB` opt-in SMEM, `ldmatrix=true`, `m16n8k8=true`, `m8n8k16=true`, and `false` for `cp.async`/BF16/FP8/FP4/TMA/mbarrier/clusters/PDL. |
| `include/basalt/backend/cuda/turing/turing_arch.cuh` | **A** | `sm_75` compile-time constants (`kMaxOptInSmemBytes = 64u * 1024u`) and truth table. |
| `include/basalt/backend/cuda/turing/turing_copy.cuh` | **A** | Valid synchronous 4/8/16-byte global-to-shared copy fallbacks (`sync_copy_{4,8,16}`). |
| `include/basalt/backend/cuda/turing/turing_fp_cvt.cuh` | **A** | Bit-exact software LUT conversions for E2M1 and E4M3FN → FP16 (`__host__ __device__`). |
| `include/basalt/backend/cuda/turing/turing_mma.cuh` | **A** | Native `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` and `m8n8k16.row.col.s32.s8.s8.s32`; PTX ISA fragment layouts for `mma_m16n8k16_f32_f16_emu`, `mma_m16n8k16_s32_s8_emu`, and `mma_m16n8k32_s32_s8_emu` match Ampere register layouts. |
| `include/basalt/kernels/mma_f16.cuh` | **A** | `ldsm4`/`ldsm4t` (`sm_75+`, lines 35–46); `mma16816h` (50–60) emulates on `sm_75`; `e4m3x2_to_h2*` (77–102) use `turing::e4m3x2_to_f16x2_bits` below `sm_89`; `mma_smem_ready` (120–149) allows `cc >= 75` and enforces `smem_fits_turing()` (64 KiB). `bf2_to_h2` (68–73) uses `__bfloat1622float2` (OK on `sm_75`). |
| `include/basalt/kernels/ptx_async.cuh` | **B** *(mixed A+B)* | Lines 15–89, 184–191 are **(A)** (`smem_u32` `>=750`, `cp_async_{ca,cg}_*` → `turing::sync_copy_*`, `cp_async_commit`/`wait` legitimately no-ops for sync copies, `evict_first_policy` returns `0ull`, `bulk_prefetch_l2` hint no-op). Lines 91–182 are **(B) silently broken**: `mbarrier_init`, `mbarrier_arrive`, `cp_async_mbarrier_arrive`, `mbarrier_expect_tx`, `mbarrier_arrive_expect_tx`, `mbarrier_wait`, `fence_proxy_async_cta`, `bulk_g2s`, and `bulk_g2s_hint` compile to **empty no-ops** below `sm_90`! |
| `src/kernels/cuda/fp4_cvt.cuh` | **A** | `e2m1x8_f16x2` (18), `e4m3x4_f16x2` (28) guard native PTX under `>= 1000` with `turing::*` LUT fallbacks; `nv4_scale_pair` (39) guards `__nv_cvt_fp8x2_to_halfraw2` under `>= 890` with `turing::e4m3x2_to_f16x2_bits`. |
| `src/prefill/mmq/mma.cuh` | **A** | `m16n8k16.s8` (91–97) and `m16n8k32.s8` (102–108) guard native PTX under `>= 800` with `#elif >= 750` calling `turing::mma_m16n8k{16,32}_s32_s8_emu`. Currently blocked at compile time by `src/prefill/mmq/mmq_common.cuh:27-29`. |

## 5. Complete File-by-File Audit

### 5.1 `include/basalt/` (15 flagged files of 398)

| File | Class | Key Lines | Findings & Fallback Status |
|---|---|---|---|
| `include/basalt/core/cuda_cc.hpp` | **A** | 16–61 | Patched in `47ffaab`: supports `sm_75` (`kCudaCC = 75`). |
| `include/basalt/backend/cuda/dispatch/arch_dispatch.hpp` | **A** | 10–136 | Added in `47ffaab`: Turing capability table & compile-time dispatch. |
| `include/basalt/backend/cuda/turing/turing_arch.cuh` | **A** | 10–54 | Added in `47ffaab`: `sm_75` limits & compile-time truth table. |
| `include/basalt/backend/cuda/turing/turing_copy.cuh` | **A** | 12–22 | Added in `47ffaab`: sync copy fallbacks. |
| `include/basalt/backend/cuda/turing/turing_fp_cvt.cuh` | **A** | 18–90 | Added in `47ffaab`: exact E2M1/E4M3 → FP16 software LUTs. |
| `include/basalt/backend/cuda/turing/turing_mma.cuh` | **A** | 17–72 | Added in `47ffaab`: native `m16n8k8.f16`, `m8n8k16.s8`, and verified emulations. |
| `include/basalt/kernels/mma_f16.cuh` | **A** | 32–149 | Patched in `47ffaab`: `m16n8k8` emulation, software E4M3 LUT, 64 KiB cap in `mma_smem_ready`. |
| `include/basalt/kernels/pdl.hpp` | **A** | 62–74, 101–138 | `pdl_wait`/`pdl_launch_dependents` guarded `>= 900`; `launch_pdl`/`pdl_will_launch` check `pdl_kernel_ok()` (`src/core/pdl.cpp:25-31`, `major >= 9 && ptxVersion >= 90 && binaryVersion >= 90`). Minor gap: `pdl_launch_wanted()` (83–96) omits `pdl_kernel_ok()` (0 callers in audited dirs). |
| `include/basalt/prefill/mxfp8_scale.cuh` | **A** | 37 | `__nv_cvt_float_to_fp8` (CUDA 13.0 software fallback on `sm_75`). |
| `include/basalt/kernels/ptx_async.cuh` | **B** | 91–182 *(A: 15–89, 184–191)* | `mbarrier_*`, `cp_async_mbarrier_arrive`, `fence_proxy_async_cta`, `bulk_g2s`, `bulk_g2s_hint` silently become empty no-ops on `< sm_90`. |
| `include/basalt/kernels/cuda_launch.hpp` | **C** | 125–144 | `ensure_dynamic_smem` calls `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes)` with no `cudaDevAttrMaxSharedMemoryPerBlockOptin` / 64 KiB check. |
| `include/basalt/kernels/fp8_tma/common.cuh` | **C** | 80, 111, 125, 140–220, 342–380 | Unguarded `createpolicy.L2::evict_last`, `bf16` `m16n8k16`, `mxf8f6f4` `m16n8k32`, `cp.async.*`, `mbarrier.*`, `fence.proxy.async`, `fence.mbarrier_init.release.cluster`, `cp.async.bulk.tensor.2d`/`CUtensorMap`, `cudaLaunchAttributeProgrammaticStreamSerialization`/`cudaLaunchKernelEx`, `cudaTriggerProgrammaticLaunchCompletion`/`cudaGridDependencySynchronize` (FAIL on `sm_75`), and `prepare_shared` `static_assert(Bytes <= 99 * 1024)` (369). (`cvt.rn.bf16x2.e4m3x2` at 309 is CUDA `>= 13.2` guarded; CUDA 13.0 takes `#else`.) |
| `include/basalt/kernels/fp8_tma/fp8_gemm.cuh` | **C** | 64, 86, 396–402, 487–528 | `static_assert(kSharedBytes <= 99 * 1024)` (64, 86); unguarded `CUtensorMap`, `cta_mbarrier_*`, `tma_load_2d` calls via `fp8_tma/common.cuh`. |
| `include/basalt/kernels/kv_fp4.cuh` | **C** | 69–72 | Unguarded `cvt.rn.f16x2.e2m1x2` (`sm_100a`/`sm_120a`) in `kv4_decode8()`. (`__nv_cvt_*fp8*` at 14, 18, 62 are OK via CUDA 13.0 software fallback.) |
| `include/basalt/kernels/narrow_bf16.cuh` | **C** | 30, 41, 51–54, 97 | Unguarded `cvt.rn.bf16x2.f32` (`sm_80+`), `cvt.rn.f16x2.{e4m3x2,e2m1x2}` (`sm_100a`/`sm_120a`), and `mul.rn.bf16x2` (`sm_90+`). `BASALT_CVT_BF16X2_NARROW` (12–17) only guards CUDA 13.2 vs 13.0/13.1, not `__CUDA_ARCH__`. |

*Note on remaining `include/basalt/` files (383 clean):* `include/basalt/kernels/sampler.hpp`, `gdn_window.hpp`, `q8_mma.hpp`, `mhc.hpp`, `models/qwen4exp/kernels/{dense_tc,fused_gr,qsa_select}.hpp`, `models/qwen4exp/prefill/moe_fused_iq.hpp`, `models/inkling2/kernels.hpp`, `prefill/{fp4_dense,moe_iq,moe_mxfp8,mx8_dense}.hpp`, and `models/ernie55/cache_layout.hpp` contain only doc-comments or unrelated `static_assert`s (no inline PTX/CUDA attributes).

### 5.2 `src/kernels/cuda/` (54 flagged files of 147)

| File | Build Lib | Class | Key Lines | Findings & Fallback Status |
|---|---|---|---|---|
| `dense_ops_attn_gate.cuh` | `kernels` | **A** | 93–94 | `__nv_cvt_float2_to_fp8x2` (CUDA 13.0 software fallback on `sm_75`). |
| `exl3_band_pair.cuh` | `kernels` | **A** | 23–54 | `createpolicy`, `cp.async.cg.L2::cache_hint`, `commit`/`wait` all guarded `#if >= 800` (`0ull` / `__ldg` fallback). |
| `exl3_mul1_band_pair.cuh` | `kernels` | **A** | 96–101 | `cp.async.cg` guarded `#if >= 800` (`__ldg` fallback). |
| `fp4_cvt.cuh` | header | **A** | 18, 28, 39 | Patched in `47ffaab`: software LUT fallbacks for E2M1/E4M3. |
| `gqa_decode_mma.cuh` | `kernels_tile` | **A** | 34–46, 553–582 | `DecodeDynSmem<256, 2>` (`CHUNK=32`) = **49,664 B (48.5 KiB <= 64 KiB)**; checks `cudaDevAttrMaxSharedMemoryPerBlockOptin` and returns `false` on refusal. (Depends on `gqa_mma.cuh` fix.) |
| `iq_kernels_dequant.cuh` | `kernels` | **A** | 355 | `__nv_cvt_fp8x2_to_halfraw2` (CUDA 13.0 software fallback). |
| `iq_kernels_formats.cuh` | `kernels` | **A** | 791–794 | `__nv_cvt_fp8x2_to_halfraw2` (CUDA 13.0 software fallback). |
| `iq_kernels_launch.cuh` | `kernels` | **A** | 64–79 | `sm90_usable()` host check (`major >= 9 && ptxVersion >= 90 && binaryVersion >= 90`). |
| `iq_kernels_vecdot.cuh` | `kernels` | **A** | 671–672 | `__nv_cvt_fp8x2_to_halfraw2` (CUDA 13.0 software fallback). |
| `mx_mma.cuh` | header | **A** | 54, 58–71 | `mma_f16_k16`/`mma_bf16_k16` guarded `#if >= 800`; `e4m3x2_half2` uses `__nv_cvt_fp8x2_to_halfraw2` (OK on `sm_75`). |
| `mxfp4_resident.cuh` | `kernels` | **A** | 89 | Requests **69,632 B (68.0 KiB > 64 KiB)** dynamic SMEM; returns `false` cleanly on refusal (fails attach, no trap/abort). |
| `native_mmvq_mx_cpasync.cuh` | `kernels` | **A** | 17–26, 37–211 | Device helpers & kernel guarded `#if >= 800` with `#else __trap()`. (**Host caller** `native_mmvq_mx.cu` lacks CC check — tracked as **C** below.) |
| `native_mmvq_mx_ext.cuh` | `kernels` | **A** | 52–115, 146–244 | Device kernels guarded `#if >= 800` with `#else __trap()`. (**Host caller** `native_mmvq_mx.cu` lacks CC check — tracked as **C** below.) |
| `native_mmvq_q80_mma.cuh` | `kernels` | **A** | 58, 78, 204–206, 233–237 | Device MMA/`cp.async` guarded `#if >= 800` with `#elif __trap()`; host `mmvq_mma_sms()` checks `major >= 8 && ptxVersion >= 80` and returns `0` (clean fallback). |
| `native_mmvq_wide_common.cuh` | `kernels` | **A** | 58–65 | `wide_mma_s8` guarded `#if >= 800`. |
| `native_mmvq_wide_kquant.cu` | `kernels` | **A** | 44, 169–170, 197, 344–345, 371–395 | Device guarded `#if >= 800` (`__trap()`); host checks `major >= 8 && ptxVersion >= 80`. `wide_part_smem_bytes<4>()` = **65,536 B** (exact 64 KiB cap; graceful `v = 1` on failure). |
| `native_mmvq_wide_q80.cu` | `kernels` | **A** | 34, 126–127, 150–165 | Device guarded `#if >= 800` (`__trap()`); host checks `major >= 8 && ptxVersion >= 80`. `wide_part_smem_bytes<4>()` = **65,536 B**. |
| `nvfp4_grouped_mma.cuh` | header | **A** | 15, 52–65, 172, 197, 272, 400 | All MMA / `ptx::mbarrier_*` / kernel bodies guarded `#if >= 800` / `>= 900` with `#else __trap()`. |
| `nvfp4_planes.cu` | `kernels` | **A** | 106, 135–136 | `__nv_cvt_fp8_to_halfraw` / `__nv_cvt_float_to_fp8` (CUDA 13.0 software fallback). |
| `sampler.cu` | `kernels` | **A** | 97–105, 140–148, 185 | Guards `cudaLaunchAttributeClusterDimension` + `cudaLaunchKernelEx` with `major >= 9 && ptxVersion >= 90 && binaryVersion >= 90 && cudaOccupancyMaxActiveClusters >= 1`, returning `false` on `sm_75`. |
| `sampler_greedy.cuh` | `kernels` | **A** | 112–116, 180, 261 | `AM_CLUSTER` compiles cluster kernels to `__trap()` on `< sm_90`; host-guarded by `sampler.cu`. |
| `dense_ops_rows.cuh` | `kernels` | **C** | 126, 148–151, 171, 192–201, 216–219, 269–284, 430, 486–506, 518–534 | **Core dense blocker**: unguarded `cvt.rna.tf32.f32`, `tf32` `m16n8k8`, `bf16` `m16n8k16`, `cp.async.*`, and `sm_90` `__cluster_dims__` / `cg::this_cluster()` / `map_shared_rank`. |
| `exl3_rows_dev.cuh` | `kernels` | **C** | 57 *(A: 24–43)* | `rows_cp_async_ca_4`/`commit`/`wait` are guarded `>= 800` (`__ldg` fallback), but `mma16816` (57) has unguarded `m16n8k16.f16` MMA (called at 148–149, 201–202, 429–430). |
| `expert_tile.cuh` | `kernels_tile` | **C** | 71, 81, 85, 97–98 *(A-trap: 375, 501)* | `gate_up_kernel`/`down_kernel` guarded `>= 900` (`__trap()`), but non-template `__device__` helpers `cp_async16_ef` (71, `cp.async.cg.L2::cache_hint`) and `ue4m3_f16x2` (97–98, `cvt.rn.f16x2.e4m3x2` + `max.f16x2`) and template `mma16816` (81 bf16, 85 f16) are unguarded. |
| `expert_tma.cuh` | `kernels_tile` | **C** | 48–55, 183, 207, 314 *(A-trap: 326, 354)* | Kernels guarded `>= 900` (`__trap()`); `bar_*`/`cp_arrive` call `ptx_async.cuh` (**B** silent no-ops `< sm_90`); template `init_bars` (314) contains unguarded `fence.mbarrier_init.release.cluster`. |
| `fp8_gemm.cu` | `fp8_tma` | **C** | 16–35 | Unguarded `CUtensorMap` / `cuTensorMapEncodeTiled` (includes `fp8_tma/fp8_gemm.cuh`). |
| `gdn_prompt.cu` | `kernels` | **C** | 63, 79, 86, 92, 298–314, 510, 699 | **Core GDN blocker**: unguarded `cvt.rn.bf16x2.f32`, `bf16` `m16n8k16`, `tf32` `m16n8k8`, `cp.async.cg`, `mbarrier.*`, `fence.mbarrier_init.release.cluster`. (`movmatrix` at 318 OK; `__nv_cvt_float_to_fp8` at 623 OK; `ChunkShared` = 22.25–56.5 KiB <= 64 KiB.) |
| `gdn_segmented.cuh` | `kernels` | **C** | 6, 9, 10 | **Core GDN blocker**: unguarded `cp.async.ca`, `commit_group`, `wait_all`. Excluded indirectly when `DM_REC_NO_CLUSTERS == 1`, which breaks `gdn_window_seg.cu`. |
| `gdn_window.cu` | `kernels` | **C** | 29–31, 52, 55 | **Core GDN compile break**: unconditionally references `rec_kernel`, `rec_pair_kernel`, `rec_tree32_kernel` (undefined when `DM_REC_NO_CLUSTERS == 1`); `RecSmem<20,32>` = 64,256 B (62.75 KiB, fits T4 for `NJ <= 20` / `n_embd <= 5120`, no CC check). |
| `gdn_window.cuh` | `kernels` | **C** | 214, 217, 227 *(A: 174–180, 479–503, 538–568)* | `DM_REC_NO_CLUSTERS` removes cluster kernels and `gdn_segmented.cuh` on `< sm_90`, but `cp.async.cg` / `commit_group` / `wait_all` (214, 217, 227) sit **outside** the guard inside `rec_split_kernel` (506). |
| `gdn_window_seg.cu` | `kernels` | **C** | 56–59 | **Core GDN compile break**: unconditionally references `rec_split_seg_kernel`, excluded by `gdn_window.cuh:550` when `DM_REC_NO_CLUSTERS == 1`. |
| `gqa_attn.cu` | `kernels_tile` | **C** | 281–285 | **Core dense blocker**: `prompt_f16_kernel` opts in to `PromptSmem16` = **84,480 B (82.5 KiB > 64 KiB)** with `std::exit(1)`. |
| `gqa_mma.cuh` | `kernels_tile` | **C** | 25, 32, 38 | **Core dense blocker**: unguarded `m16n8k16.{f32.f16,f16.f16}` and `m16n8k32.s8`. (`ldsm_*` are `sm_75+` OK.) |
| `gqa_prompt_common.cuh` | `kernels_tile` | **C** | 18, 27, 30 | **Core dense blocker**: unguarded `m16n8k32.u8.s8` and `cp.async.{cg,ca}`. |
| `gqa_prompt_f16.cuh` | `kernels_tile` | **C** | 27–31, 77 | **Core dense blocker**: unguarded `cp.async.commit_group; wait_group 0`; `PromptSmem16` = **84,480 B (82.5 KiB > 64 KiB)** at `HD=256`. |
| `gqa_prompt_i8.cuh` | `kernels_tile` | **C** | 50, 319, 343, 568, 590 | **Core dense blocker**: unguarded `cp.async.{commit_group,wait_group}`; `i8_smem<4>()` = **83,968 B (82.0 KiB)**, `i8_smem<8>()` = **100,352 B (98.0 KiB)**, `prompt_k8v5_kernel` = **84,480 B (82.5 KiB)**, all `std::exit(1)` on T4. (`__hmax2` at 445–451 OK on `sm_75`.) |
| `gu2.cuh` | header | **C** | 490–502 | `launch_dependent_smem` uses `cudaLaunchAttributeProgrammaticStreamSerialization` + `cudaLaunchKernelEx` with no `sm_90` / `pdl_kernel_ok()` check. (`prefetch.global.L2` at 486 OK.) |
| `head_topk.cu` | `kernels_tile` | **C** | 31–37, 48, 596 | Unguarded `cp.async.{ca,cg,commit_group,wait_group}` and `bf16` `m16n8k16`. (`Storage<120,128>` = 55,296 B <= 64 KiB.) |
| `head_topk_screen.cu` | `kernels_tile` | **C** | 225 | Unguarded `m16n8k32.u8.s8`. |
| `mhc.cu` | `kernels` | **C** | 367, 408, 416–417, 423 | **Core dense blocker**: unguarded `cp.async.cg`, `commit_group`, `wait_group`. |
| `mx_vhead.cu` | `kernels` | **C** | 634, 700–716 *(A-trap: 56, 72/152, 210/362, 391/551)* | Device guarded `#if >= 800` (`__trap()`), **but** host `vscore_dispatch` lacks `major >= 8` check → runtime trap on `sm_75` (and aborts on SMEM failure). (`vscore_wide_smem<4096>(64)` = 32,768 B dynamic + static fits 64 KiB; `static_assert` says 99 KiB.) |
| `mxfp4_down_sparse.cuh` | header | **C** | 296–306 | Uses `cudaLaunchAttributeProgrammaticStreamSerialization` + `cudaLaunchKernelEx` with no `sm_90` / `pdl_kernel_ok()` check. |
| `native_bf16.cu` | `kernels` | **C** | 489 | **Core dense blocker**: unguarded `cp.async.bulk.prefetch.L2.global` (FAIL on `sm_75`). (`prefetch.global.L2` at 106, 422 OK.) |
| `native_mmvq_mx.cu` | `kernels` | **C** | 597–614, 836–855, 910–945 *(A-trap: 39–441)* | Device guarded `#if >= 800` (`__trap()`, including `ld.global.nc.L2::256B.b32` at 54), **but** host launchers lack `major >= 8` check → runtime trap on `sm_75`. |
| `native_mmvq_planes.cuh` | `kernels` | **C** | 390–397, 418–463 *(A-trap: 76–92, 108–234)* | Device guarded `#if >= 800` (`__trap()`; `ld.global.nc.L1::no_allocate.v4.u32` at 299 OK on `sm_75`), **but** host `launch_q8p_chain`/`launch_q8p_chain_as` lack `major >= 8` check, and `kQcSmemBytes<1,1,4>` = **88,192 B (86.1 KiB)** / `<1,2,4>` = **97,536 B (95.25 KiB)** exceed 64 KiB → throw or runtime trap for `ncols > 3` / `tiles=true`. |
| `q6k_vhead.cu` | `kernels` | **C** | 117, 672–679 | Unguarded `m16n8k32.s8`; `vrescore_smem<20>(8)` = **90,112 B (88.0 KiB > 64 KiB)** with `std::abort()` and no CC check. (`vscore_wide_smem<20>(64)` = 40,960 B dynamic.) |
| `q80_screen.cu` | `kernels` | **C** | 317 | Unguarded `m16n8k32.u8.s8`. |
| `q8_mma.cu` | `kernels_tile` | **C** | 25, 38, 64, 307, 323, 392, 413 | **Core dense quant blocker**: unguarded `cp.async.{cg,ca,wait_group}` and `bf16` `m16n8k16`; `static_assert(kSharedBytes <= 99 * 1024)` / `kStages` assume 99 KiB. |
| `stq_pair_common.cuh` | `stq_dense_kernels` | **C** | 74, 81, 107, 110, 114 | Unguarded `m16n8k16.{f32.f16,f16.f16}` and `cp.async.{cg,commit_group,wait_group}`. |
| `stq_prompt_mxfp8.cu` | `stq_dense_kernels` | **C** | 38, 54, 64, 490–491, 552–565 | Unguarded `cp.async.ca`, `mxf8f6f4` `m16n8k32`, `CUtensorMap`/`cuTensorMapEncodeTiled`; `kMxSmemBytes` = **67,584 B (66.0 KiB)** and `kTmSmem` = **98,336 B (96.0 KiB)** both exceed 64 KiB and throw. (`__nv_cvt_*fp8*` OK.) |
| `stq_prompt_mxfp8_tma.cuh` | `stq_dense_kernels` | **C** | 12, 20, 28–41, 69, 143 | Unguarded `CUtensorMap`, `mbarrier.*`, `cp.async.bulk.tensor.2d`, `fence.mbarrier_init.release.cluster`, `fence.proxy.async`; `kTmSmem` = **98,336 B (96.0 KiB > 64 KiB)**. |
| `window_gemm.cu` | `window_gemm` | **C** | 251, 333–360 | Unguarded `CUtensorMap`/`cuTensorMapEncodeTiled` and `cudaFuncSetAttribute(..., k.smem)` with no 64 KiB cap. |
| `window_gemm.cuh` | `window_gemm` | **C** | 94–132, 228, 292–293 *(A: 148–155)* | Unguarded `cp.async.*`, `mbarrier.*`, `createpolicy.L2::evict_first`, `cp.async.bulk.*`, `bf16` `m16n8k16`, `cvt.rn.bf16x2.f32`, `fence.proxy.async`, `fence.mbarrier_init.release.cluster`. (`ld_nc32` `ld.global.nc.v8.u32` at 148 IS guarded `>= 1000`.) |
| `window_gemm_sliced.cuh` | `window_gemm` | **C** | 40 | Unguarded `cp.async.ca.shared.global`. |

*Note on remaining `src/kernels/cuda/` files (93 clean/PDL-only):* Pure `pdl_wait()`/`pdl_launch_dependents()`/`launch_pdl()` callers (`adapter.cu`, `adapter_experts.cu`, `elementwise.cu`, `exl3_{in_out.cuh,kernels.cu,launch.cuh,pair_launch.cuh,pair_rates.cu,pair_rows.cuh,rows.cuh}`, `expert_plan.cu`, `iq_kernels_down.cuh`, `iq_kernels_multi.cuh`, `iq_mmvq.cu`, `moe_ffn.cu`, `moe_tile.cu`, `mxfp4_{cpasync,expert_staged}.cuh`, `native_mmvq.cu`, `native_mmvq_kq.cuh`, `native_mmvq_{small,staged}.cuh`, `router*.{cu,cuh}`, `row_norm.cu`, `stq_dense{,_ws}.cu`, `stq_prompt.cu`, `tp_{allreduce,head,rows}.cu`) route through `include/basalt/kernels/pdl.hpp` (**A**); `prefetch.global.L2` in `exl3_rows.cuh`, `iq_kernels_down.cuh`, `native_bf16.cu` (lines 106, 422), and `native_mmvq_mx.cu` (493) compiles cleanly on `sm_75`.

### 5.3 `src/prefill/` (18 flagged files of 64)

| File | Build Lib | Class | Key Lines | Findings & Fallback Status |
|---|---|---|---|---|
| `src/prefill/mmq/mma.cuh` | `mmq` | **A** | 91–108 | Patched in `47ffaab`: `m16n8k{16,32}.s8` guarded `>= 800`, `#elif >= 750` → `turing::mma_m16n8k{16,32}_s32_s8_emu`. |
| `src/prefill/moe_fp4_batch.cuh` | `prefill_fp4` | **A** | 236–237 | `__nv_cvt_float_to_fp8` / `__nv_cvt_fp8_to_halfraw` (CUDA 13.0 software fallback). |
| `src/prefill/moe_iq.cu` | `prefill_iq` | **A** | 210–216 | Host `major >= 8` check prevents launching `moe_iq_kernel` on `sm_75` and returns `false`. |
| `src/prefill/moe_iq_dev.cuh` | `prefill_iq` | **B** | 506–517 *(A: 40–68, 193–505)* | Device `#else` branch is a **silent empty no-op** on `< sm_80` rather than `__trap()` (safe only when entered through `moe_iq.cu:211`). `kSmemMax = 99 * 1024` (162). |
| `src/prefill/fp4_dense.cu` | `prefill_fp4` | **C** | 60–129, 162–163, 291, 302–328, 367 | Unguarded `mbarrier.*`, `fence.proxy.async`, `cp.async.bulk.tensor.2d`/`commit`/`wait`, `cp.async.cg`, `mxf4nvf4` `m16n8k64`, `CUtensorMap`/`cuTensorMapEncodeTiled`, `cvt.rn.satfinite.e2m1x2.f32`; `kSmem` = **89,152 B (87.1 KiB > 64 KiB)** with `std::exit(1)`. (`__nv_cvt_*fp8*` at 282–283 OK.) |
| `src/prefill/fp4_dense_quant.cu` | `prefill_fp4` | **C** | 41 | Unguarded `cvt.rn.satfinite.e2m1x2.f32`. (`__nv_cvt_*fp8*` at 32–33 OK.) |
| `src/prefill/fp4_dense_tile.cuh` | `prefill_fp4` | **C** | 16–26, 44, 49, 89–90, 132, 348 | Unguarded `CUtensorMap`, `fence.mbarrier_init.release.cluster`, `setmaxnreg.{dec,inc}` (`sm_90+`), `cp.async.{commit_group,wait_group}`, `cvt.rn.satfinite.e2m1x2.f32`. (`prefetch.global.L2` at 103 OK.) |
| `src/prefill/fp8_gemm.cu` | `prefill_fp8` | **C** | 49, 66–67, 96–130, 164, 188–189, 262, 305, 464–498, 521–522 | Unguarded `CUtensorMap`/`cuTensorMapEncodeTiled`, `mxf8f6f4` `m16n8k32`, `mbarrier.*`, `cp.async.bulk.*`, `cp.async.*`, `fence.mbarrier_init.release.cluster`, `fence.proxy.async`; `SMEM` = **98,864 B (96.5 KiB > 64 KiB)**. (`__nv_cvt_float2_to_fp8x2` at 414–415 OK; `prefetch.global.L2` at 203 OK.) |
| `src/prefill/i8_gemm.cu` | `prefill_i8` | **C** | 42, 107–108, 121–147, 226, 328, 536–554, 653 | Unguarded `CUtensorMap`/`cuTensorMapEncodeTiled`, `m16n8k32.s8`, `mbarrier.*`, `cp.async.bulk.tensor.2d`, `cp.async.ca`, `cp.async.mbarrier.arrive.noinc`, `fence.mbarrier_init.release.cluster`, `fence.proxy.async`. SMEM: `Big` = **99,880 B (97.5 KiB > 64 KiB)**, `Small` = **74,552 B (72.8 KiB > 64 KiB)**, `Tiny` = **62,136 B (60.7 KiB)**. |
| `src/prefill/i8_planes_gemm.cu` | `prefill_i8` | **C** | 57–89, 102–108, 292–310 *(A-trap: 121–258)* | Kernel guarded `#if >= 900` (`__trap()`), **but** non-template `__device__` helpers (57–89) contain unguarded `m16n8k32.s8`, `mbarrier.*`, `tma_load_2d`, `createpolicy`, `bulk_g2s*`; host `launch_cfg` lacks `major >= 9` check; `Planes128` SMEM = **65,600 B (64.1 KiB > 64 KiB)** with `std::exit(1)`. (`Planes32` = 41,024 B, `Planes64` = 49,216 B.) |
| `src/prefill/mmq/mmq_common.cuh` | `mmq` | **C** | 27–29, 60 *(A: 82–90)* | **Core MMQ blocker**: hard `#error` on `__CUDA_ARCH__ < 800` blocks `mmq/mma.cuh`'s Turing emulation. Line 60 (`CUDA_SET_SHARED_MEMORY_LIMIT`) hard-aborts if `nbytes > 64 KiB`. (`ggml_cuda_pdl_sync`/`ggml_cuda_pdl_lc` at 82–90 are **(A)** guarded `>= 900`.) |
| `src/prefill/moe_fp4.cu` | `prefill_fp4` | **C** | 139, 152 | Opts in to `smem_bytes<1>()` = **77,824 B (76.0 KiB)** and `smem_bytes<2>()` = **86,016 B (84.0 KiB)** (> 64 KiB) with `core::end_engine(1)` and no CC check. |
| `src/prefill/moe_fp4_common.cuh` | `prefill_fp4` | **C** | 49, 57–63 | Unguarded `mxf4nvf4` `m16n8k64` and `cp.async.{ca,cg,commit_group,wait_group}`. |
| `src/prefill/moe_fp4_quant.cuh` | `prefill_fp4` | **C** | 83, 215 | Unguarded `cvt.rn.satfinite.e2m1x2.f32`. (`__nv_cvt_*fp8*` at 170–171, 182–183, 287–288, 295–296 OK.) |
| `src/prefill/moe_fp4_tma.cuh` | `prefill_fp4` | **C** | 53, 61–66, 87–115, 136, 161, 346–405, 423 | Unguarded `CUtensorMap`/`cuTensorMapEncodeTiled`, `mbarrier.*`, `cp.async.mbarrier.arrive.noinc`, `cp.async.bulk.tensor.2d`, `fence.proxy.async`, `fence.mbarrier_init.release.cluster`. `Shape<true>::smem` = **98,336 B (96.0 KiB)**, `Shape<false>::smem` = **92,192 B (90.0 KiB)** (> 64 KiB). |
| `src/prefill/moe_mxfp8.cu` | `prefill_mxfp8` | **C** | 30, 65–71, 83, 89, 866 | Unguarded `cp.async.*` and `mxf8f6f4` `m16n8k32`; `kSmemBytes` = **70,656 B (69.0 KiB > 64 KiB)** (`kSmemBytes4` = 45,824 B <= 64 KiB). (`__nv_cvt_float2_to_fp8x2` at 147–148, 657 OK.) |
| `src/prefill/mx8_dense.cu` | `prefill_mxfp8` | **C** | 55–56, 74, 115–126, 161–289, 416–434, 536 | Unguarded `CUtensorMap`/`cuTensorMapEncodeTiled`, `mxf8f6f4` `m16n8k32`, `cp.async.bulk.tensor.3d`, `ft::cta_mbarrier_*`/`ft::tma_load_2d`; `Tile::SMEM` = **86,048 B (84.0 KiB > 64 KiB)**. (`__nv_cvt_float2_to_fp8x2` at 330 OK.) |
| `src/prefill/q8_gemm.cu` | `prefill_q8` | **C** | 44–45, 75, 81–100, 164, 268, 298–338, 480, 613–635, 759–760 | Unguarded `CUtensorMap`/`cuTensorMapEncodeTiled`, `m16n8k32.s8`, `mbarrier.*`, `cp.async.mbarrier.arrive.noinc`, `cp.async.ca`, `cp.async.bulk.tensor.2d`, `fence.mbarrier_init.release.cluster`, `fence.proxy.async`; `P_SMEM` = **92,240 B (90.1 KiB > 64 KiB)** (`smem_bytes<64,64>()` = 35,888 B <= 64 KiB). |

## 6. Shared-Memory Allocations Exceeding Turing's 64 KiB Limit

| File & Line | Symbol / Kernel | Bytes | KiB | `sm_75` Behavior |
|---|---|---:|---:|---|
| `src/kernels/cuda/gqa_prompt_i8.cuh:50,568` | `i8_smem<8>()` (`HD=256`) | 100,352 | 98.0 | `std::exit(1)` |
| `src/prefill/i8_gemm.cu:107,653` | `Big::SMEM` (`128x256x128`) | 99,880 | 97.5 | Hard fail on opt-in (`<= 99 KiB = 101,376 B`, `> 64 KiB`) |
| `src/prefill/fp8_gemm.cu:49,521` | `SMEM` (`128x256x128`) | 98,864 | 96.5 | Hard fail on opt-in |
| `src/kernels/cuda/stq_prompt_mxfp8_tma.cuh:12` / `.cu:491` | `kTmSmem` | 98,336 | 96.0 | `throw_runtime` |
| `src/prefill/moe_fp4_tma.cuh:53,423` | `Shape<true>::smem` (`GATE`) | 98,336 | 96.0 | `core::end_engine(1)` |
| `src/kernels/cuda/native_mmvq_planes.cuh:104,391` | `kQcSmemBytes<1,2,4>` | 97,536 | 95.3 | `throw_runtime` |
| `src/prefill/q8_gemm.cu:298,760` | `P_SMEM` (`128x128`, `PST=5`) | 92,240 | 90.1 | Ignored opt-in failure → launch error |
| `src/prefill/moe_fp4_tma.cuh:53,423` | `Shape<false>::smem` (`DOWN`) | 92,192 | 90.0 | `core::end_engine(1)` |
| `src/kernels/cuda/q6k_vhead.cu:604,672` | `vrescore_smem<20>(8)` | 90,112 | 88.0 | `std::abort()` |
| `src/prefill/fp4_dense.cu:162,367` | `kSmem` (`sizeof(Shared)`) | 89,152 | 87.1 | `std::exit(1)` |
| `src/kernels/cuda/native_mmvq_planes.cuh:104,391` | `kQcSmemBytes<1,1,4>` | 88,192 | 86.1 | `throw_runtime` |
| `src/prefill/moe_fp4.cu:28,139` | `smem_bytes<2>()` | 86,016 | 84.0 | `core::end_engine(1)` |
| `src/prefill/mx8_dense.cu:55,536` | `Tile::SMEM` (`192x128`) | 86,048 | 84.0 | Hard fail on opt-in |
| `src/kernels/cuda/gqa_attn.cu:281` / `gqa_prompt_i8.cuh:590` | `PromptSmem16` (`HD=256`) | 84,480 | 82.5 | `std::exit(1)` |
| `src/kernels/cuda/gqa_prompt_i8.cuh:50,568` | `i8_smem<4>()` (`HD=256`) | 83,968 | 82.0 | `std::exit(1)` |
| `src/prefill/moe_fp4.cu:28,139` | `smem_bytes<1>()` | 77,824 | 76.0 | `core::end_engine(1)` |
| `src/prefill/i8_gemm.cu:107,653` | `Small::SMEM` (`64x128x128`) | 74,552 | 72.8 | Hard fail on opt-in |
| `src/prefill/moe_mxfp8.cu:30,866` | `kSmemBytes` | 70,656 | 69.0 | Hard fail on opt-in |
| `src/kernels/cuda/mxfp4_resident.cuh:89` | `resident_kernel` | 69,632 | 68.0 | Returns `false` cleanly |
| `src/kernels/cuda/stq_prompt_mxfp8.cu:38,490` | `kMxSmemBytes` | 67,584 | 66.0 | `throw_runtime` |
| `src/prefill/i8_planes_gemm.cu:102,298` | `Planes128::SMEM` | 65,600 | 64.1 | `std::exit(1)` |

*(Borderline `<= 64 KiB` configs that DO fit T4: `native_mmvq_wide_{q80,kquant}.cu` `NTILES=4` = 65,536 B; `gdn_window.cuh` `RecSmem<NJ=20,32>` = 64,256 B; `i8_gemm.cu` `Tiny` = 62,136 B; `head_topk.cu` `Storage<120,128>` = 55,296 B; `gqa_decode_mma.cuh` `DecodeDynSmem<256,2>` = 49,664 B; `i8_planes_gemm.cu` `Planes64` = 49,216 B; `q8_gemm.cu` `64x64` = 35,888 B.)*

## 7. Recommended Remediation Order for Core Dense on T4

1. **Unblock `libmmq.a`**: relax `src/prefill/mmq/mmq_common.cuh:27-29` from `__CUDA_ARCH__ < 800` to `__CUDA_ARCH__ < 750` (and verify MMQ dynamic SMEM stays `<= 64 KiB` on `sm_75`).
2. **Unblock `libkernels_tile.a` (`gqa_attn.cu`)**: route `gqa_mma.cuh` and `gqa_prompt_common.cuh` through `mma_f16.cuh` / `turing_mma.cuh` (`m16n8k8.f16` / `m8n8k16.s8`), route `cp.async` through `ptx_async.cuh`, and add `<= 64 KiB` prompt tiles (smaller `PBN`/`I8BC`/`PROWS` or `HD=128` path) for `sm_75`. Guard or emulate `q8_mma.cu`, `head_topk.cu`, and `head_topk_screen.cu` so `libkernels_tile.a` compiles under `-arch=sm_75`.
3. **Unblock `libkernels.a` dense/core files**: route `mhc.cu` `cp.async` through `ptx_async.cuh`; guard `native_bf16.cu:489` (`cp.async.bulk.prefetch.L2.global`); add `#if __CUDA_ARCH__ >= 800`/`900` guards or Turing fallbacks in `dense_ops_rows.cuh`, `gdn_window.cuh`/`gdn_window.cu`/`gdn_window_seg.cu`, and `gdn_prompt.cu`; add `major >= 8` host guards in `native_mmvq_planes.cuh`, `native_mmvq_mx.cu`, and `mx_vhead.cu`; fix `kv_fp4.cuh` (use `turing::e2m1x8_to_f16x2_bits`) and `narrow_bf16.cuh`.
4. **Fix silently broken (B) guards**: replace empty `#else` no-ops in `ptx_async.cuh:91-182` and `moe_iq_dev.cuh:506-517` with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900` `__trap()` (or valid sync equivalents) so accidental `sm_75` dispatch fails loudly instead of corrupting memory.
5. **Gate optional/Blackwell-only targets (`stq_dense_kernels`, `prefill_{fp4,fp8,i8,mxfp8,q8}`, `fp8_tma`, `window_gemm`, `expert_tile`, `expert_tma`)**: exclude them from `sm_75` builds or guard their device code + host launchers cleanly behind `major >= 9` / `>= 10` (note `cmake/core_libs.cmake` currently hard-wires `kernels_tile` and `stq_dense_kernels` to `BASALT_CUDA_ARCH_A`).
