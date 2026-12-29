# Tesla T4 (`sm_75`) Full `nvcc` Build Probe Error Report

Empirically collected by running a full `ninja -k 0` build of `basalt-t4` targeting `CMAKE_CUDA_ARCHITECTURES=75` with CUDA 13.0 (`build-t4/`).
No source files, CMake files, or scripts were modified during this probe.

## 1. Environment & Commands

| Item | Value |
|---|---|
| Compiler | `nvcc` release 13.0, `V13.0.88` (`/usr/local/cuda-13.0/bin/nvcc`) |
| Host compiler | `g++` (Ubuntu 13.3.0-6ubuntu2~24.04.1) `13.3.0` |
| Generator / build tool | Ninja (`/usr/bin/ninja`) |
| Configure command | `cmake -S /home/antigravity/basalt-t4 -B /home/antigravity/basalt-t4/build-t4 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_TESTING=OFF` |
| Configure status | **Succeeded** in 2.3s (`CMAKE_CUDA_ARCHITECTURES=75`, `BASALT_CUDA_CC=75`, `BASALT_MODELS=all`, zero `sm_80`/`sm_89`/`sm_90`/`sm_120`/`sm_120a` flags emitted in `build.ninja`) |
| Build command | `ninja -C /home/antigravity/basalt-t4/build-t4 -k 0 -j 4` |
| Full raw log | `/tmp/t4_build.log` (85,541 lines; Ninja exit code `1`) |

> Note on `cmake/requirements.cmake`: `.github/workflows/release.yml` pins `CUDA_VERSION: "13.0.2"`, and `requirements.cmake` compares `major.minor` only (`13.0`), so apt's `13.0.88` passed configure cleanly.
> Note on `build.ninja` arch flags: `613` `BASALT_CUDA_CC=75`, `393` `compute_75`, `231` `sm_75` (no higher arch flags found). Models configured: `qwen4exp;deepseek41;qwen35;hy4flash;inkling2;ernie55;gemma4;glm5next;mistral5;museglimmer`.

## 2. Build Target Summary

Total Ninja build graph edges: **696** (**658** attempted, **557** succeeded, **101** failed, **38** skipped due to failed dependencies).

| Category | Total | Attempted | Succeeded | Failed | Blocked/Skipped |
|---|---:|---:|---:|---:|---:|
| CUDA compilations (`.cu.o`) | 230 | 230 | **129** | **101** | 0 |
| C++/PCH compilations (`.o` + `.gch`) | 380 | 379 | **379** | 0 | 1 (`kernel_stack.cpp.o`) |
| C compilations (`.c.o`) | 3 | 3 | **3** | 0 | 0 |
| Static libraries (`.a`) | 72 | 41 | **41** | 0 | 31 |
| Executables | 8 | 3 | **3** | 0 | 5 |
| Custom commands (`git_stamp`, `.venv`, `qwen4exp_kernel_stack.hpp`) | 3 | 2 | **2** | 0 | 1 (`qwen4exp_kernel_stack.hpp`) |
| **Total** | **696** | **658** | **557** | **101** | **38** |

Zero C++ or C compilation failures occurred; **100% of the 101 failed edges are `.cu.o` files**: **61** failed in `ptxas` assembly for `sm_75`, **25** failed on the explicit `#error` in `src/prefill/mmq/mmq_common.cuh:28`, and **15** failed in the CUDA/C++ frontend (undefined `__reduce_*_sync`, `cooperative_groups::cluster_group`, incomplete WMMA BF16 fragment, or `__CUDA_ARCH__` guard mismatch).


### CMake CUDA Target Breakdown (35 Targets Containing `.cu` Sources)

| CMake Target | `.cu.o` OK | `.cu.o` Failed | Total | Library Status |
|---|---:|---:|---:|---|
| `mmq` | 0 | 25 | 25 | Blocked |
| `kernels` | 31 | 14 | 45 | Blocked |
| `model_qwen4exp_kernels` | 43 | 11 | 54 | Blocked |
| `inkling2_kernels` | 1 | 6 | 7 | Blocked |
| `mistral5_kernels` | 4 | 5 | 9 | Blocked |
| `kernels_tile` | 1 | 4 | 5 | Blocked |
| `stq_dense_kernels` | 0 | 4 | 4 | Blocked |
| `model_qwen4exp_prompt_attn` | 0 | 3 | 3 | Blocked |
| `prefill_fp4` | 0 | 3 | 3 | Blocked |
| `deepseek41_attn` | 3 | 2 | 5 | Blocked |
| `hy4flash_kernels` | 1 | 2 | 3 | Blocked |
| `model_qwen4exp_peer` | 1 | 2 | 3 | Blocked |
| `model_qwen4exp_prefill` | 0 | 2 | 2 | Blocked |
| `museglimmer_kernels` | 2 | 2 | 4 | Blocked |
| `prefill_mxfp8` | 0 | 2 | 2 | Blocked |
| `window_gemm` | 1 | 2 | 3 | Blocked |
| `deepseek41_kernels` | 1 | 1 | 2 | Blocked |
| `ernie55_kernels` | 4 | 1 | 5 | Blocked |
| `fp8_tma` | 0 | 1 | 1 | Blocked |
| `gemma4_kernels` | 2 | 1 | 3 | Blocked |
| `model_deepseek41` | 5 | 1 | 6 | Blocked |
| `model_qwen4exp_hc_fp8_mix` | 0 | 1 | 1 | Blocked |
| `model_qwen4exp_peer_tiles` | 0 | 1 | 1 | Blocked |
| `museglimmer_vision` | 0 | 1 | 1 | Blocked |
| `prefill_fp8` | 0 | 1 | 1 | Blocked |
| `prefill_i8` | 1 | 1 | 2 | Blocked |
| `prefill_q8` | 0 | 1 | 1 | Blocked |
| `vision_cuda` | 1 | 1 | 2 | Blocked |
| `core` | 4 | 0 | 4 | Built |
| `deepseek41_vision` | 1 | 0 | 1 | Built |
| `hy4flash_dfly_kernels` | 1 | 0 | 1 | Built |
| `inkling2_experts` | 1 | 0 | 1 | Built |
| `model_glm5next` | 10 | 0 | 10 | Built |
| `model_qwen4exp_moe_fused` | 2 | 0 | 2 | Built |
| `prefill_iq` | 8 | 0 | 8 | Built |

## 3. Error Categories (Root-Cause Grouping)

All **69** unique normalized compiler error messages across the **101** failed `.cu.o` files fall cleanly into 12 categories (`0` unmatched). A single file often hits multiple categories.

| Category | Files Hit | Distinct Error Strings | Root Cause |
|---|---:|---:|---|
| 1. `mma.sync` `m16n8k16` / `m16n8k32` / `m16n8k8` (`sm_80+`) | 41 | 3 | Ampere tensor core MMA shapes (`m16n8k16`, `m16n8k32`, `m16n8k8`) lack `sm_75` (`m16n8k8` f16 / `m8n8k16` s8 / DP4A) fallback. |
| 2. `cp.async` async copy pipeline (`sm_80+`) | 40 | 5 | Unguarded `cp.async`, `cp.async.commit_group`, `cp.async.wait_group`, `cp.async.wait_all`, and `cp.async.mbarrier.arrive`. |
| 3. MMQ explicit `#error` arch gate (`__CUDA_ARCH__ < 800`) | 25 | 1 | `src/prefill/mmq/mmq_common.cuh:28` hard-errors on all `< sm_80` builds across all 25 MMQ TUs. |
| 4. TMA / `cp.async.bulk*` & cluster scope (`sm_90+`) | 21 | 10 | Hopper TMA (`cp.async.bulk`, `cp.async.bulk.tensor`, `cp.async.bulk.prefetch`, `cp.async.bulk.commit_group`, `cp.async.bulk.wait_group`, `.tile`, `.bulk_group`, `.read`) and cluster memory ordering (`.cluster scope`, `.op_restrict`). |
| 5. FP4 / MXFP8 block-scaled MMA & FP4/FP8 `cvt` (`sm_89+` / `sm_100+` / `sm_120+`) | 18 | 9 | Blackwell/Ada FP4 (`cvt.e2m1x2`, `.kind::mxf4nvf4`, `.scale_vec::4X`), MXFP8 (`.kind::mxf8f6f4`, `.block_scale`, `.scale_vec::1X`, `mma with block scale`), and FP8 (`cvt.e4m3x2/e5m2x2`, FP8 MMA). |
| 6. `mbarrier` / async transaction barriers (`sm_80+` / `sm_90+`) | 17 | 7 | `mbarrier.init`, `mbarrier.arrive`, `mbarrier.arrive.expect_tx`, `mbarrier.try_wait.parity`, `.mbarrier_init`, `.mbarrier::complete_tx::bytes`, and `.async` modifier. |
| 7. Native BF16 arithmetic & WMMA BF16 (`sm_80+` / `sm_90+`) | 10 | 6 | `.bf16`, `.bf16x2`, `cvt.bf16x2.f32`, `mul.bf16x2` (`sm_90+`), and incomplete `nvcuda::wmma::fragment<..., __nv_bfloat16, ...>`. |
| 8. Warp-level `__reduce_*_sync` intrinsics (`sm_80+`) | 8 | 4 | Unguarded `__reduce_max_sync`, `__reduce_min_sync`, `__reduce_add_sync`, `__reduce_or_sync` (need `__shfl_xor_sync` fallback on `sm_75`). |
| 9. Cooperative Groups `cluster_group` / `this_cluster` (`sm_90+`) | 5 | 2 | Unguarded `cooperative_groups::cluster_group` / `cooperative_groups::this_cluster()` calls. |
| 10. PDL (`griddepcontrol`), `setmaxnreg`, L2 cache hints & `max.f16` (`sm_80+` / `sm_90+`) | 4 | 9 | `griddepcontrol` / `.launch_dependents` / `.wait` (`sm_90+`), `setmaxnreg.{inc,dec}` (`sm_90+`), `createpolicy.fractional` / `.L2::evict_first` / `.L2::cache_hint` (`sm_80+`), and `max.f16` (`sm_80+`). |
| 11. TF32 MMA (`.tf32`) (`sm_80+`) | 3 | 1 | Unguarded TF32 tensor-core MMA (`mma.sync...tf32`). |
| 12. Partial guard / host-device declaration mismatches (`__CUDA_ARCH__ < 800` / `< 900`) | 3 | 12 | Kernels hidden inside `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800` (`mla_dsa_indexer.cuh:33`, causing host/device mismatch) or `#if !DM_REC_NO_CLUSTERS` (`gdn_window.cuh:174`, leaving `gdn_window.cu` and `gdn_window_seg.cu` referencing undefined symbols). |

### Complete List of All 69 Unique Normalized Compiler Errors

| # Files | Error Message |
|---:|---|
| 40 | `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher` |
| 34 | `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher` |
| 34 | `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher` |
| 32 | `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher` |
| 25 | `error: #error "the MMQ kernels are built for compute capability 8.0 / 8.6 / 8.9 (an older peer) and 12.0 only"` |
| 17 | `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher` |
| 17 | `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher` |
| 17 | `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher` |
| 17 | `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher` |
| 17 | `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher` |
| 16 | `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher` |
| 16 | `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher` |
| 16 | `ptxas: error : Modifier '.async' requires .target sm_90 or higher` |
| 14 | `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher` |
| 13 | `ptxas: error : Feature '.tile' requires .target sm_90 or higher` |
| 13 | `ptxas: error : Feature 'cp.async.bulk.tensor' requires .target sm_90 or higher` |
| 10 | `ptxas: error : Feature '.m16n8k32' requires .target sm_80 or higher` |
| 9 | `ptxas: error : Feature '.bf16' requires .target sm_80 or higher` |
| 9 | `ptxas: error : Instruction 'cvt with .e2m1x2' not supported on .target 'sm_75'` |
| 8 | `ptxas: error : Feature '.block_scale' not supported on .target 'sm_75'` |
| 8 | `ptxas: error : Instruction 'mma with block scale' not supported on .target 'sm_75'` |
| 6 | `ptxas: error : Feature '.kind::mxf8f6f4' not supported on .target 'sm_75'` |
| 6 | `ptxas: error : Feature '.scale_vec::1X' not supported on .target 'sm_75'` |
| 6 | `ptxas: error : Feature 'cp.async.bulk' requires .target sm_90 or higher` |
| 6 | `ptxas: error : Feature 'cp.async.bulk.prefetch' requires .target sm_90 or higher` |
| 6 | `ptxas: error : Feature 'cp.async.mbarrier.arrive' requires .target sm_80 or higher` |
| 5 | `error: identifier "__reduce_max_sync" is undefined` |
| 5 | `error: namespace "cooperative_groups" has no member "cluster_group"` |
| 5 | `error: namespace "cooperative_groups" has no member "this_cluster"` |
| 4 | `error: identifier "__reduce_add_sync" is undefined` |
| 4 | `error: identifier "__reduce_min_sync" is undefined` |
| 4 | `ptxas: error : Feature '.bf16x2' requires .target sm_80 or higher` |
| 4 | `ptxas: error : Feature 'cvt.bf16x2.f32' requires .target sm_80 or higher` |
| 3 | `ptxas: error : Feature '.m16n8k8' requires .target sm_80 or higher` |
| 3 | `ptxas: error : Feature '.tf32' requires .target sm_80 or higher` |
| 3 | `ptxas: error : Feature 'cp.async.wait_all' requires .target sm_80 or higher` |
| 3 | `ptxas: error : Feature 'cvt with .e4m3x2/.e5m2x2' requires .target sm_89 or higher` |
| 2 | `error: no instance of function template "basalt::kernels::launch_pdl" matches the argument list` |
| 2 | `ptxas: error : Feature '.bulk_group' requires .target sm_90 or higher` |
| 2 | `ptxas: error : Feature '.kind::mxf4nvf4' not supported on .target 'sm_75'` |
| 2 | `ptxas: error : Feature '.scale_vec::4X' not supported on .target 'sm_75'` |
| 2 | `ptxas: error : Feature 'cp.async.bulk.commit_group' requires .target sm_90 or higher` |
| 2 | `ptxas: error : Feature 'cp.async.bulk.wait_group' requires .target sm_90 or higher` |
| 2 | `ptxas: error : Feature 'mul.bf16x2' requires .target sm_90 or higher` |
| 2 | `ptxas: error : Modifier '.read' requires .target sm_90 or higher` |
| 1 | `<tmp> error: ‘dsa_indexer_score_fast128_kernel’ is not a member of ‘basalt::models::ernie55::_GLOBAL__N__b48f6bbb_10_mla_dsa_cu_4e97c096’; did you mean ‘dsa_indexer_score_tc128_kernel’?` |
| 1 | `error: expected a declaration` |
| 1 | `error: expected an expression` |
| 1 | `error: identifier "__reduce_or_sync" is undefined` |
| 1 | `error: identifier "gates_kernel" is undefined` |
| 1 | `error: identifier "rec_kernel" is undefined` |
| 1 | `error: identifier "rec_pair_kernel" is undefined` |
| 1 | `error: identifier "rec_seg_kernel" is undefined` |
| 1 | `error: identifier "rec_split_seg_kernel" is undefined` |
| 1 | `error: identifier "rec_tree32_kernel" is undefined` |
| 1 | `error: identifier "seg_conv_kernel" is undefined` |
| 1 | `error: incomplete type "nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major>" is not allowed` |
| 1 | `error: incomplete type "nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major>" is not allowed` |
| 1 | `error: ‘void basalt::models::ernie55::_GLOBAL__N__b48f6bbb_10_mla_dsa_cu_4e97c096::dsa_indexer_score_fast128_kernel(const float*, const float*, const uint8_t*, const int32_t*, int, int, int, bool, float*, int)’ should have been declared inside ‘basalt::models::ernie55::_GLOBAL__N__b48f6bbb_10_mla_dsa_cu_4e97c096’` |
| 1 | `ptxas: error : Feature 'createpolicy.fractional' requires .target sm_80 or higher` |
| 1 | `ptxas: error : Feature 'max.f16 or max.f16x2' requires .target sm_80 or higher` |
| 1 | `ptxas: error : Feature 'mma with FP8 floating point type' requires .target sm_89 or higher` |
| 1 | `ptxas: error : Instruction 'griddepcontrol' requires .target sm_90 or higher` |
| 1 | `ptxas: error : Instruction 'setmaxnreg.dec' not supported on .target 'sm_75'` |
| 1 | `ptxas: error : Instruction 'setmaxnreg.inc' not supported on .target 'sm_75'` |
| 1 | `ptxas: error : Modifier '.L2::cache_hint' requires .target sm_80 or higher` |
| 1 | `ptxas: error : Modifier '.L2::evict_first' on 'createpolicy.fractional' requires .target sm_80 or higher` |
| 1 | `ptxas: error : Modifier '.launch_dependents' requires .target sm_90 or higher` |
| 1 | `ptxas: error : Modifier '.wait' requires .target sm_90 or higher` |

## 4. Notable Non-`ptxas` Frontend & Guard Bugs

1. **MMQ hard `#error` gate (25 files):** `src/prefill/mmq/mmq_common.cuh:28` aborts with `#error "the MMQ kernels are built for compute capability 8.0 / 8.6 / 8.9 (an older peer) and 12.0 only"` under `defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800`.
2. **Warp-level `__reduce_*_sync` (8 files, `sm_80+`):**
   - `src/kernels/cuda/logprobs.cu:26-27` (`__reduce_max_sync`, `__reduce_min_sync`)
   - `src/kernels/cuda/q6k_vhead.cu:303,483` (`__reduce_add_sync`)
   - `src/kernels/cuda/dense_ops_candidates_entry.cuh:241-242` (`__reduce_max_sync`, `__reduce_min_sync`, compiled via `dense_ops.cu`)
   - `src/models/mistral5/kernels/sdsa_scores.cuh:208` & `sdsa_panels.cuh:108,313,314` (`__reduce_max_sync`, `__reduce_add_sync`, via `sdsa.cu`)
   - `src/models/qwen4exp/kernels/native_router.cu:67,107,169,196` (`__reduce_max_sync`, `__reduce_min_sync`)
   - `src/models/qwen4exp/kernels/q80_screen.cuh:166` (`__reduce_add_sync`, via `q80_vhead.cu`)
   - `src/models/qwen4exp/kernels/qsa_topk_part.cu:98,172,278` (`__reduce_or_sync`, `__reduce_max_sync`, `__reduce_min_sync`)
   - `src/models/qwen4exp/kernels/i8p_head.cu:161` (`__reduce_add_sync`)
3. **Cooperative Groups clusters (5 files, `sm_90+`):**
   - `src/models/mistral5/kernels/streams.cu:116`
   - `src/models/inkling2/kernels/attn_window.cuh:329` (via `attn.cu`)
   - `src/models/deepseek41/kernels/attn_index_window.cuh:308` (via `attn_index.cu`)
   - `src/kernels/cuda/dense_ops_rows.cuh:518` (via `dense_ops.cu`)
   - `src/models/qwen4exp/kernels/hc8_gr.cu:100`
4. **Incomplete WMMA `__nv_bfloat16` fragments (1 file, `sm_80+`):**
   - `src/models/deepseek41/kernels/attn_index_batch.cuh:99,105` (via `attn_index.cu`).
5. **`__CUDA_ARCH__` guard / host-device stub mismatch bugs (3 files):**
   - `src/models/ernie55/kernels/mla_dsa_indexer.cuh:33-105` (via `mla_dsa.cu:160-176`): `dsa_indexer_score_fast128_kernel` is wrapped in `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800`, hiding its `__global__` declaration during the host compilation pass (`__CUDA_ARCH__` undefined) while the device pass compiles it (`__CUDA_ARCH__ == 750`), breaking `nvcc` host stub generation. Fix requires guarding with `#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800` (or keeping its declaration visible on host).
   - `src/kernels/cuda/gdn_window.cuh:174-180,236,260,448-475,479-503,538-568` (via `gdn_window.cu:29-31,52,55` and `gdn_window_seg.cu:8,34,56-59,197`): defines `DM_REC_NO_CLUSTERS 1` when `defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900` and hides `rec_kernel`, `rec_pair_kernel`, `rec_tree32_kernel`, `rec_seg_kernel`, `gates_kernel`, `seg_conv_kernel`, and `rec_split_seg_kernel`, yet the `.cu` host/launcher TUs still instantiate and call `launch_pdl(...)` and `load_module<gates_kernel<8, false>>()` unconditionally.

## 5. Per-File Failure Inventory (All 101 Failed `.cu.o` Targets)

| # | CMake Target | Source File | Categories | Log Lines | Unique Errors |
|---:|---|---|---|---:|---:|
| 1 | `model_qwen4exp_peer_tiles` | `src/models/qwen4exp/kernels/dec_moe_peer_tile.cu` | cp.async, mma-k16, fp8-cvt, max.f16 | 74 | 6 |
| 2 | `model_qwen4exp_peer` | `src/models/qwen4exp/kernels/dec_moe_peer_mix.cu` | cp.async | 10 | 3 |
| 3 | `model_qwen4exp_peer` | `src/models/qwen4exp/kernels/dec_moe_peer_exl3.cu` | cp.async, mma-k16 | 634 | 4 |
| 4 | `hy4flash_kernels` | `src/models/hy4flash/kernels/indexer.cu` | cp.async, mma-k16 | 161 | 4 |
| 5 | `hy4flash_kernels` | `src/models/hy4flash/kernels/mla.cu` | fp4-cvt | 57 | 1 |
| 6 | `gemma4_kernels` | `src/models/gemma4/kernels/attn_mma.cu` | cp.async, mma-k16, fp4-cvt | 1581 | 5 |
| 7 | `ernie55_kernels` | `src/models/ernie55/kernels/mla_dsa.cu` | guard-bug | 17 | 2 |
| 8 | `mistral5_kernels` | `src/models/mistral5/kernels/streams.cu` | cg-cluster | 11 | 2 |
| 9 | `mistral5_kernels` | `src/models/mistral5/kernels/ops.cu` | mbarrier, TMA/bulk, cluster-scope | 209 | 10 |
| 10 | `mistral5_kernels` | `src/models/mistral5/kernels/sdsa.cu` | reduce_sync | 17 | 2 |
| 11 | `mistral5_kernels` | `src/models/mistral5/kernels/gdp_scan_tc.cu` | cp.async, mma-k16, mbarrier, TMA/bulk, cluster-scope, bf16 | 1013 | 14 |
| 12 | `mistral5_kernels` | `src/models/mistral5/kernels/prefill_tp2_ops.cu` | cp.async, mbarrier, TMA/bulk, cluster-scope | 673 | 12 |
| 13 | `museglimmer_kernels` | `src/models/museglimmer/kernels/attn_prompt.cu` | mma-k16, mbarrier, TMA/bulk, cluster-scope, fp4-cvt | 1301 | 13 |
| 14 | `museglimmer_vision` | `src/models/museglimmer/vision/kernels.cu` | cp.async, mma-k16 | 121 | 4 |
| 15 | `inkling2_kernels` | `src/models/inkling2/kernels/ops.cu` | TMA/bulk | 2 | 1 |
| 16 | `inkling2_kernels` | `src/models/inkling2/kernels/attn.cu` | cg-cluster | 9 | 2 |
| 17 | `museglimmer_kernels` | `src/models/museglimmer/kernels/attn_mma.cu` | cp.async, mma-k16, fp4-cvt | 1553 | 5 |
| 18 | `inkling2_kernels` | `src/models/inkling2/kernels/glue.cu` | TMA/bulk | 3 | 1 |
| 19 | `inkling2_kernels` | `src/models/inkling2/kernels/attn_prompt.cu` | cp.async, mma-k16 | 1112 | 4 |
| 20 | `inkling2_kernels` | `src/models/inkling2/kernels/prompt_ops.cu` | cp.async, mma-k8, tf32 | 1040 | 5 |
| 21 | `inkling2_kernels` | `src/models/inkling2/kernels/dspark.cu` | cp.async, mma-k32 | 30 | 4 |
| 22 | `deepseek41_kernels` | `src/models/deepseek41/kernels/attn_index.cu` | cg-cluster, wmma-bf16 | 25 | 4 |
| 23 | `deepseek41_attn` | `src/models/deepseek41/kernels/prefill_attn.cu` | mma-k16 | 129 | 1 |
| 24 | `deepseek41_attn` | `src/models/deepseek41/kernels/attn_mqa.cu` | mma-k16 | 65 | 1 |
| 25 | `kernels` | `src/kernels/cuda/logprobs.cu` | reduce_sync | 9 | 2 |
| 26 | `kernels` | `src/kernels/cuda/q6k_vhead.cu` | reduce_sync | 14 | 1 |
| 27 | `kernels` | `src/kernels/cuda/q80_screen.cu` | mma-k32 | 321 | 1 |
| 28 | `kernels` | `src/kernels/cuda/native_bf16.cu` | TMA/bulk | 20 | 1 |
| 29 | `kernels` | `src/kernels/cuda/gdn_window.cu` | guard-bug | 32 | 4 |
| 30 | `kernels` | `src/kernels/cuda/gdn_window_seg.cu` | guard-bug | 61 | 7 |
| 31 | `kernels` | `src/kernels/cuda/dense_ops.cu` | cg-cluster, reduce_sync | 17 | 4 |
| 32 | `kernels` | `src/kernels/cuda/gdn_prompt.cu` | cp.async, mma-k16, mma-k8, mbarrier, cluster-scope, bf16, tf32 | 5465 | 14 |
| 33 | `kernels` | `src/kernels/cuda/mhc.cu` | cp.async | 65 | 3 |
| 34 | `kernels` | `src/kernels/cuda/exl3_kernels.cu` | mma-k16 | 847 | 1 |
| 35 | `kernels` | `src/kernels/cuda/exl3_pair_rates.cu` | mma-k16 | 1729 | 1 |
| 36 | `kernels` | `src/kernels/cuda/exl3_pair_w5.cu` | mma-k16 | 1965 | 1 |
| 37 | `kernels` | `src/kernels/cuda/exl3_pair_w4.cu` | mma-k16 | 1965 | 1 |
| 38 | `kernels` | `src/kernels/cuda/exl3_pair_w8.cu` | mma-k16 | 1185 | 1 |
| 39 | `kernels_tile` | `src/kernels/cuda/head_topk_screen.cu` | mma-k32 | 225 | 1 |
| 40 | `kernels_tile` | `src/kernels/cuda/head_topk.cu` | cp.async, mma-k16, bf16 | 1251 | 5 |
| 41 | `kernels_tile` | `src/kernels/cuda/q8_mma.cu` | cp.async, mma-k16, bf16 | 2034 | 4 |
| 42 | `stq_dense_kernels` | `src/kernels/cuda/stq_dense.cu` | cp.async, mma-k16 | 209 | 4 |
| 43 | `stq_dense_kernels` | `src/kernels/cuda/stq_dense_ws.cu` | cp.async, mma-k16 | 781 | 4 |
| 44 | `stq_dense_kernels` | `src/kernels/cuda/stq_prompt.cu` | cp.async, mma-k16 | 265 | 4 |
| 45 | `kernels_tile` | `src/kernels/cuda/gqa_attn.cu` | cp.async, mma-k16, mma-k32, fp4-cvt | 2587 | 6 |
| 46 | `stq_dense_kernels` | `src/kernels/cuda/stq_prompt_mxfp8.cu` | cp.async, mbarrier, TMA/bulk, cluster-scope, blk-scale-mma | 825 | 18 |
| 47 | `model_qwen4exp_kernels` | `src/models/qwen4exp/kernels/native_router.cu` | reduce_sync | 21 | 2 |
| 48 | `model_qwen4exp_kernels` | `src/models/qwen4exp/kernels/fused_gr.cu` | cp.async | 211 | 3 |
| 49 | `model_qwen4exp_kernels` | `src/models/qwen4exp/kernels/q80_vhead.cu` | reduce_sync | 9 | 1 |
| 50 | `model_qwen4exp_kernels` | `src/models/qwen4exp/kernels/qsa_topk_part.cu` | reduce_sync | 14 | 3 |
| 51 | `model_qwen4exp_kernels` | `src/models/qwen4exp/kernels/qsa_select.cu` | cp.async, mma-k16, mma-k8, bf16, tf32 | 1985 | 9 |
| 52 | `model_qwen4exp_kernels` | `src/models/qwen4exp/kernels/i8p_head.cu` | reduce_sync | 51 | 1 |
| 53 | `model_qwen4exp_kernels` | `src/models/qwen4exp/kernels/verify_kernels.cu` | TMA/bulk | 4 | 1 |
| 54 | `model_qwen4exp_kernels` | `src/models/qwen4exp/kernels/dense_sk.cu` | cp.async, mma-k32 | 805 | 4 |
| 55 | `model_qwen4exp_kernels` | `src/models/qwen4exp/kernels/hc8_gr.cu` | cg-cluster | 11 | 2 |
| 56 | `model_qwen4exp_prompt_attn` | `src/models/qwen4exp/kernels/qsa_prompt_attn.cu` | cp.async, mma-k16 | 1589 | 4 |
| 57 | `model_qwen4exp_prompt_attn` | `src/models/qwen4exp/kernels/qsa_dec_attn.cu` | cp.async, mma-k16 | 815 | 4 |
| 58 | `model_qwen4exp_prompt_attn` | `src/models/qwen4exp/kernels/qsa_prompt_union.cu` | cp.async, mma-k16 | 1069 | 4 |
| 59 | `model_qwen4exp_hc_fp8_mix` | `src/models/qwen4exp/kernels/hc_fp8_mix.cu` | cp.async, mbarrier, TMA/bulk, cluster-scope, blk-scale-mma, pdl | 1785 | 21 |
| 60 | `model_qwen4exp_prefill` | `src/models/qwen4exp/prefill/gemm.cu` | cp.async, mma-k16, bf16 | 191 | 5 |
| 61 | `model_qwen4exp_kernels` | `src/models/qwen4exp/kernels/hc_fused_a3b.cu` | mma-k16, mma-k32, mbarrier, TMA/bulk, cluster-scope | 2437 | 14 |
| 62 | `mmq` | `src/prefill/moe_mmq.cu` | mmq-#error | 5 | 1 |
| 63 | `mmq` | `src/prefill/mmq/mmq_host.cu` | mmq-#error | 4 | 1 |
| 64 | `mmq` | `src/prefill/mmq/mmq_fixup.cu` | mmq-#error | 4 | 1 |
| 65 | `mmq` | `src/prefill/mmq/quantize.cu` | mmq-#error | 6 | 1 |
| 66 | `mmq` | `src/prefill/mmq/instances/mmq_q2_0.cu` | mmq-#error | 5 | 1 |
| 67 | `mmq` | `src/prefill/mmq/instances/mmq_iq1_s.cu` | mmq-#error | 5 | 1 |
| 68 | `mmq` | `src/prefill/mmq/instances/mmq_iq1_m.cu` | mmq-#error | 5 | 1 |
| 69 | `mmq` | `src/prefill/mmq/instances/mmq_iq2_xxs.cu` | mmq-#error | 5 | 1 |
| 70 | `mmq` | `src/prefill/mmq/instances/mmq_iq2_xs.cu` | mmq-#error | 5 | 1 |
| 71 | `mmq` | `src/prefill/mmq/instances/mmq_iq2_s.cu` | mmq-#error | 5 | 1 |
| 72 | `mmq` | `src/prefill/mmq/instances/mmq_iq3_xxs.cu` | mmq-#error | 5 | 1 |
| 73 | `mmq` | `src/prefill/mmq/instances/mmq_iq3_s.cu` | mmq-#error | 5 | 1 |
| 74 | `mmq` | `src/prefill/mmq/instances/mmq_iq4_nl.cu` | mmq-#error | 5 | 1 |
| 75 | `mmq` | `src/prefill/mmq/instances/mmq_iq4_xs.cu` | mmq-#error | 5 | 1 |
| 76 | `mmq` | `src/prefill/mmq/instances/mmq_mxfp4.cu` | mmq-#error | 5 | 1 |
| 77 | `mmq` | `src/prefill/mmq/instances/mmq_q8_0.cu` | mmq-#error | 5 | 1 |
| 78 | `mmq` | `src/prefill/mmq/instances/mmq_q5_0.cu` | mmq-#error | 5 | 1 |
| 79 | `mmq` | `src/prefill/mmq/instances/mmq_q5_1.cu` | mmq-#error | 5 | 1 |
| 80 | `mmq` | `src/prefill/mmq/instances/mmq_q2_k.cu` | mmq-#error | 5 | 1 |
| 81 | `mmq` | `src/prefill/mmq/instances/mmq_q3_k.cu` | mmq-#error | 5 | 1 |
| 82 | `mmq` | `src/prefill/mmq/instances/mmq_q4_k.cu` | mmq-#error | 5 | 1 |
| 83 | `model_qwen4exp_kernels` | `src/models/qwen4exp/kernels/hc_fused.cu` | mma-k16, mma-k32, mbarrier, TMA/bulk, cluster-scope | 2631 | 14 |
| 84 | `mmq` | `src/prefill/mmq/instances/mmq_q5_k.cu` | mmq-#error | 5 | 1 |
| 85 | `mmq` | `src/prefill/mmq/instances/mmq_q6_k.cu` | mmq-#error | 5 | 1 |
| 86 | `mmq` | `src/prefill/mmq/instances/mmq_nvfp4.cu` | mmq-#error | 5 | 1 |
| 87 | `mmq` | `src/prefill/mmq/quantize_swiglu.cu` | mmq-#error | 6 | 1 |
| 88 | `model_qwen4exp_prefill` | `src/models/qwen4exp/prefill/kernels.cu` | cp.async, mma-k16, mma-k32, fp8-mma, bf16 | 973 | 7 |
| 89 | `prefill_fp8` | `src/prefill/fp8_gemm.cu` | cp.async, mbarrier, TMA/bulk, cluster-scope, blk-scale-mma | 2144 | 22 |
| 90 | `fp8_tma` | `src/kernels/cuda/fp8_gemm.cu` | mbarrier, TMA/bulk, cluster-scope, blk-scale-mma | 2301 | 15 |
| 91 | `window_gemm` | `src/kernels/cuda/window_gemm_f8.cu` | cp.async, mma-k16, fp8-cvt, bf16 | 2737 | 9 |
| 92 | `prefill_fp4` | `src/prefill/fp4_dense_quant.cu` | fp4-cvt | 25 | 1 |
| 93 | `window_gemm` | `src/kernels/cuda/window_gemm_nvfp4.cu` | cp.async, mma-k16, mbarrier, TMA/bulk, cluster-scope, fp4-cvt, fp8-cvt, bf16, L2-hint | 17082 | 24 |
| 94 | `prefill_fp4` | `src/prefill/fp4_dense.cu` | cp.async, mbarrier, TMA/bulk, cluster-scope, fp4-cvt, blk-scale-mma, setmaxnreg | 4329 | 25 |
| 95 | `prefill_fp4` | `src/prefill/moe_fp4.cu` | cp.async, mbarrier, TMA/bulk, cluster-scope, fp4-cvt, blk-scale-mma | 4358 | 20 |
| 96 | `prefill_mxfp8` | `src/prefill/mx8_dense.cu` | mbarrier, TMA/bulk, cluster-scope, blk-scale-mma | 826 | 15 |
| 97 | `prefill_mxfp8` | `src/prefill/moe_mxfp8.cu` | cp.async, blk-scale-mma | 3142 | 7 |
| 98 | `prefill_q8` | `src/prefill/q8_gemm.cu` | cp.async, mma-k32, mbarrier, TMA/bulk, cluster-scope | 174 | 14 |
| 99 | `prefill_i8` | `src/prefill/i8_gemm.cu` | cp.async, mma-k32, mbarrier, TMA/bulk, cluster-scope | 692 | 14 |
| 100 | `model_deepseek41` | `src/models/deepseek41/dspark_moe.cu` | cp.async | 68 | 3 |
| 101 | `vision_cuda` | `src/vision/vision_kernels.cu` | cp.async, mma-k16 | 189 | 4 |

### Detailed Unique Errors for Non-MMQ Failures (76 Files)

*(All 25 `mmq` files share the single error `src/prefill/mmq/mmq_common.cuh:28:2: error: #error "the MMQ kernels are built for compute capability 8.0 / 8.6 / 8.9 (an older peer) and 12.0 only"`.)*

- **`[model_qwen4exp_peer_tiles] src/models/qwen4exp/kernels/dec_moe_peer_tile.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_all' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cvt with .e4m3x2/.e5m2x2' requires .target sm_89 or higher`
  - `ptxas: error : Feature 'max.f16 or max.f16x2' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[model_qwen4exp_peer] src/models/qwen4exp/kernels/dec_moe_peer_mix.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_all' requires .target sm_80 or higher`
- **`[model_qwen4exp_peer] src/models/qwen4exp/kernels/dec_moe_peer_exl3.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_all' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[hy4flash_kernels] src/models/hy4flash/kernels/indexer.cu`**
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
- **`[hy4flash_kernels] src/models/hy4flash/kernels/mla.cu`**
  - `ptxas: error : Instruction 'cvt with .e2m1x2' not supported on .target 'sm_75'`
- **`[gemma4_kernels] src/models/gemma4/kernels/attn_mma.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
  - `ptxas: error : Instruction 'cvt with .e2m1x2' not supported on .target 'sm_75'`
- **`[ernie55_kernels] src/models/ernie55/kernels/mla_dsa.cu`**
  - `<tmp> error: ‘dsa_indexer_score_fast128_kernel’ is not a member of ‘basalt::models::ernie55::_GLOBAL__N__b48f6bbb_10_mla_dsa_cu_4e97c096’; did you mean ‘dsa_indexer_score_tc128_kernel’?`
  - `error: ‘void basalt::models::ernie55::_GLOBAL__N__b48f6bbb_10_mla_dsa_cu_4e97c096::dsa_indexer_score_fast128_kernel(const float*, const float*, const uint8_t*, const int32_t*, int, int, int, bool, float*, int)’ should have been declared inside ‘basalt::models::ernie55::_GLOBAL__N__b48f6bbb_10_mla_dsa_cu_4e97c096’`
  - *(loc)* `<tmp> error: ‘dsa_indexer_score_fast128_kernel’ is not a member of ‘basalt::models::ernie55::_GLOBAL__N__b48f6bbb_10_mla_dsa_cu_4e97c096’; did you mean ‘dsa_indexer_score_tc128_kernel’?`
  - *(loc)* `src/models/ernie55/kernels/mla_dsa_indexer.cuh:35:327: error: ‘void basalt::models::ernie55::_GLOBAL__N__b48f6bbb_10_mla_dsa_cu_4e97c096::dsa_indexer_score_fast128_kernel(const float*, const float*, const uint8_t*, const int32_t*, int, int, int, bool, float*, int)’ should have been declared inside ‘basalt::models::ernie55::_GLOBAL__N__b48f6bbb_10_mla_dsa_cu_4e97c096’`
- **`[mistral5_kernels] src/models/mistral5/kernels/streams.cu`**
  - `error: namespace "cooperative_groups" has no member "cluster_group"`
  - `error: namespace "cooperative_groups" has no member "this_cluster"`
  - *(loc)* `src/models/mistral5/kernels/streams.cu(116): error: namespace "cooperative_groups" has no member "cluster_group"`
  - *(loc)* `src/models/mistral5/kernels/streams.cu(116): error: namespace "cooperative_groups" has no member "this_cluster"`
- **`[mistral5_kernels] src/models/mistral5/kernels/ops.cu`**
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
- **`[mistral5_kernels] src/models/mistral5/kernels/sdsa.cu`**
  - `error: identifier "__reduce_max_sync" is undefined`
  - `error: identifier "__reduce_add_sync" is undefined`
  - *(loc)* `src/models/mistral5/kernels/sdsa_scores.cuh(208): error: identifier "__reduce_max_sync" is undefined`
  - *(loc)* `src/models/mistral5/kernels/sdsa_panels.cuh(313): error: identifier "__reduce_add_sync" is undefined`
  - *(loc)* `src/models/mistral5/kernels/sdsa_panels.cuh(314): error: identifier "__reduce_max_sync" is undefined`
  - *(loc)* `src/models/mistral5/kernels/sdsa_panels.cuh(108): error: identifier "__reduce_max_sync" is undefined`
- **`[mistral5_kernels] src/models/mistral5/kernels/gdp_scan_tc.cu`**
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.mbarrier.arrive' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.bf16' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher`
- **`[mistral5_kernels] src/models/mistral5/kernels/prefill_tp2_ops.cu`**
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.mbarrier.arrive' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
- **`[museglimmer_kernels] src/models/museglimmer/kernels/attn_prompt.cu`**
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.tensor' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.tile' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher`
  - `ptxas: error : Instruction 'cvt with .e2m1x2' not supported on .target 'sm_75'`
- **`[museglimmer_vision] src/models/museglimmer/vision/kernels.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[inkling2_kernels] src/models/inkling2/kernels/ops.cu`**
  - `ptxas: error : Feature 'cp.async.bulk.prefetch' requires .target sm_90 or higher`
- **`[inkling2_kernels] src/models/inkling2/kernels/attn.cu`**
  - `error: namespace "cooperative_groups" has no member "cluster_group"`
  - `error: namespace "cooperative_groups" has no member "this_cluster"`
  - *(loc)* `src/models/inkling2/kernels/attn_window.cuh(329): error: namespace "cooperative_groups" has no member "cluster_group"`
  - *(loc)* `src/models/inkling2/kernels/attn_window.cuh(329): error: namespace "cooperative_groups" has no member "this_cluster"`
- **`[museglimmer_kernels] src/models/museglimmer/kernels/attn_mma.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Instruction 'cvt with .e2m1x2' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[inkling2_kernels] src/models/inkling2/kernels/glue.cu`**
  - `ptxas: error : Feature 'cp.async.bulk.prefetch' requires .target sm_90 or higher`
- **`[inkling2_kernels] src/models/inkling2/kernels/attn_prompt.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[inkling2_kernels] src/models/inkling2/kernels/prompt_ops.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.tf32' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k8' requires .target sm_80 or higher`
- **`[inkling2_kernels] src/models/inkling2/kernels/dspark.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k32' requires .target sm_80 or higher`
- **`[deepseek41_kernels] src/models/deepseek41/kernels/attn_index.cu`**
  - `error: namespace "cooperative_groups" has no member "cluster_group"`
  - `error: namespace "cooperative_groups" has no member "this_cluster"`
  - `error: incomplete type "nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major>" is not allowed`
  - `error: incomplete type "nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major>" is not allowed`
  - *(loc)* `src/models/deepseek41/kernels/attn_index_window.cuh(308): error: namespace "cooperative_groups" has no member "cluster_group"`
  - *(loc)* `src/models/deepseek41/kernels/attn_index_window.cuh(308): error: namespace "cooperative_groups" has no member "this_cluster"`
  - *(loc)* `src/models/deepseek41/kernels/attn_index_batch.cuh(99): error: incomplete type "nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major>" is not allowed`
  - *(loc)* `src/models/deepseek41/kernels/attn_index_batch.cuh(105): error: incomplete type "nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major>" is not allowed`
- **`[deepseek41_attn] src/models/deepseek41/kernels/prefill_attn.cu`**
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[deepseek41_attn] src/models/deepseek41/kernels/attn_mqa.cu`**
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[kernels] src/kernels/cuda/logprobs.cu`**
  - `error: identifier "__reduce_max_sync" is undefined`
  - `error: identifier "__reduce_min_sync" is undefined`
  - *(loc)* `src/kernels/cuda/logprobs.cu(26): error: identifier "__reduce_max_sync" is undefined`
  - *(loc)* `src/kernels/cuda/logprobs.cu(27): error: identifier "__reduce_min_sync" is undefined`
- **`[kernels] src/kernels/cuda/q6k_vhead.cu`**
  - `error: identifier "__reduce_add_sync" is undefined`
  - *(loc)* `src/kernels/cuda/q6k_vhead.cu(483): error: identifier "__reduce_add_sync" is undefined`
  - *(loc)* `src/kernels/cuda/q6k_vhead.cu(303): error: identifier "__reduce_add_sync" is undefined`
- **`[kernels] src/kernels/cuda/q80_screen.cu`**
  - `ptxas: error : Feature '.m16n8k32' requires .target sm_80 or higher`
- **`[kernels] src/kernels/cuda/native_bf16.cu`**
  - `ptxas: error : Feature 'cp.async.bulk.prefetch' requires .target sm_90 or higher`
- **`[kernels] src/kernels/cuda/gdn_window.cu`**
  - `error: identifier "rec_kernel" is undefined`
  - `error: identifier "rec_pair_kernel" is undefined`
  - `error: identifier "rec_tree32_kernel" is undefined`
  - `error: no instance of function template "basalt::kernels::launch_pdl" matches the argument list`
  - *(loc)* `src/kernels/cuda/gdn_window.cu(29): error: identifier "rec_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window.cu(30): error: identifier "rec_pair_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window.cu(31): error: identifier "rec_pair_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window.cu(52): error: identifier "rec_tree32_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window.cu(55): error: identifier "rec_tree32_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window.cu(55): error: no instance of function template "basalt::kernels::launch_pdl" matches the argument list`
- **`[kernels] src/kernels/cuda/gdn_window_seg.cu`**
  - `error: identifier "rec_seg_kernel" is undefined`
  - `error: identifier "gates_kernel" is undefined`
  - `error: expected an expression`
  - `error: no instance of function template "basalt::kernels::launch_pdl" matches the argument list`
  - `error: expected a declaration`
  - `error: identifier "seg_conv_kernel" is undefined`
  - `error: identifier "rec_split_seg_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window_seg.cu(8): error: identifier "rec_seg_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window_seg.cu(34): error: identifier "gates_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window_seg.cu(34): error: expected an expression`
  - *(loc)* `src/kernels/cuda/gdn_window_seg.cu(34): error: no instance of function template "basalt::kernels::launch_pdl" matches the argument list`
  - *(loc)* `src/kernels/cuda/gdn_window_seg.cu(197): error: identifier "gates_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window_seg.cu(197): error: expected a declaration`
  - *(loc)* `src/kernels/cuda/gdn_window_seg.cu(56): error: identifier "seg_conv_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window_seg.cu(56): error: identifier "rec_split_seg_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window_seg.cu(57): error: identifier "seg_conv_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window_seg.cu(57): error: identifier "rec_split_seg_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window_seg.cu(58): error: identifier "seg_conv_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window_seg.cu(58): error: identifier "rec_split_seg_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window_seg.cu(59): error: identifier "seg_conv_kernel" is undefined`
  - *(loc)* `src/kernels/cuda/gdn_window_seg.cu(59): error: identifier "rec_split_seg_kernel" is undefined`
- **`[kernels] src/kernels/cuda/dense_ops.cu`**
  - `error: identifier "__reduce_max_sync" is undefined`
  - `error: identifier "__reduce_min_sync" is undefined`
  - `error: namespace "cooperative_groups" has no member "cluster_group"`
  - `error: namespace "cooperative_groups" has no member "this_cluster"`
  - *(loc)* `src/kernels/cuda/dense_ops_candidates_entry.cuh(241): error: identifier "__reduce_max_sync" is undefined`
  - *(loc)* `src/kernels/cuda/dense_ops_candidates_entry.cuh(242): error: identifier "__reduce_min_sync" is undefined`
  - *(loc)* `src/kernels/cuda/dense_ops_rows.cuh(518): error: namespace "cooperative_groups" has no member "cluster_group"`
  - *(loc)* `src/kernels/cuda/dense_ops_rows.cuh(518): error: namespace "cooperative_groups" has no member "this_cluster"`
- **`[kernels] src/kernels/cuda/gdn_prompt.cu`**
  - `ptxas: error : Feature '.bf16' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.mbarrier.arrive' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.bf16x2' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cvt.bf16x2.f32' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.tf32' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k8' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher`
- **`[kernels] src/kernels/cuda/mhc.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
- **`[kernels] src/kernels/cuda/exl3_kernels.cu`**
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[kernels] src/kernels/cuda/exl3_pair_rates.cu`**
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[kernels] src/kernels/cuda/exl3_pair_w5.cu`**
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[kernels] src/kernels/cuda/exl3_pair_w4.cu`**
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[kernels] src/kernels/cuda/exl3_pair_w8.cu`**
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[kernels_tile] src/kernels/cuda/head_topk_screen.cu`**
  - `ptxas: error : Feature '.m16n8k32' requires .target sm_80 or higher`
- **`[kernels_tile] src/kernels/cuda/head_topk.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.bf16' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[kernels_tile] src/kernels/cuda/q8_mma.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.bf16' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[stq_dense_kernels] src/kernels/cuda/stq_dense.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[stq_dense_kernels] src/kernels/cuda/stq_dense_ws.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[stq_dense_kernels] src/kernels/cuda/stq_prompt.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[kernels_tile] src/kernels/cuda/gqa_attn.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
  - `ptxas: error : Instruction 'cvt with .e2m1x2' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.m16n8k32' requires .target sm_80 or higher`
- **`[stq_dense_kernels] src/kernels/cuda/stq_prompt_mxfp8.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Instruction 'mma with block scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.kind::mxf8f6f4' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.block_scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.scale_vec::1X' not supported on .target 'sm_75'`
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.tensor' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.tile' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher`
- **`[model_qwen4exp_kernels] src/models/qwen4exp/kernels/native_router.cu`**
  - `error: identifier "__reduce_max_sync" is undefined`
  - `error: identifier "__reduce_min_sync" is undefined`
  - *(loc)* `src/models/qwen4exp/kernels/native_router.cu(67): error: identifier "__reduce_max_sync" is undefined`
  - *(loc)* `src/models/qwen4exp/kernels/native_router.cu(107): error: identifier "__reduce_min_sync" is undefined`
  - *(loc)* `src/models/qwen4exp/kernels/native_router.cu(169): error: identifier "__reduce_max_sync" is undefined`
  - *(loc)* `src/models/qwen4exp/kernels/native_router.cu(196): error: identifier "__reduce_min_sync" is undefined`
- **`[model_qwen4exp_kernels] src/models/qwen4exp/kernels/fused_gr.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
- **`[model_qwen4exp_kernels] src/models/qwen4exp/kernels/q80_vhead.cu`**
  - `error: identifier "__reduce_add_sync" is undefined`
  - *(loc)* `src/models/qwen4exp/kernels/q80_screen.cuh(166): error: identifier "__reduce_add_sync" is undefined`
- **`[model_qwen4exp_kernels] src/models/qwen4exp/kernels/qsa_topk_part.cu`**
  - `error: identifier "__reduce_min_sync" is undefined`
  - `error: identifier "__reduce_max_sync" is undefined`
  - `error: identifier "__reduce_or_sync" is undefined`
  - *(loc)* `src/models/qwen4exp/kernels/qsa_topk_part.cu(278): error: identifier "__reduce_min_sync" is undefined`
  - *(loc)* `src/models/qwen4exp/kernels/qsa_topk_part.cu(172): error: identifier "__reduce_max_sync" is undefined`
  - *(loc)* `src/models/qwen4exp/kernels/qsa_topk_part.cu(98): error: identifier "__reduce_or_sync" is undefined`
- **`[model_qwen4exp_kernels] src/models/qwen4exp/kernels/qsa_select.cu`**
  - `ptxas: error : Feature '.tf32' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k8' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.bf16x2' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cvt.bf16x2.f32' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.bf16' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
- **`[model_qwen4exp_kernels] src/models/qwen4exp/kernels/i8p_head.cu`**
  - `error: identifier "__reduce_add_sync" is undefined`
  - *(loc)* `src/models/qwen4exp/kernels/i8p_head.cu(161): error: identifier "__reduce_add_sync" is undefined`
- **`[model_qwen4exp_kernels] src/models/qwen4exp/kernels/verify_kernels.cu`**
  - `ptxas: error : Feature 'cp.async.bulk.prefetch' requires .target sm_90 or higher`
- **`[model_qwen4exp_kernels] src/models/qwen4exp/kernels/dense_sk.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k32' requires .target sm_80 or higher`
- **`[model_qwen4exp_kernels] src/models/qwen4exp/kernels/hc8_gr.cu`**
  - `error: namespace "cooperative_groups" has no member "cluster_group"`
  - `error: namespace "cooperative_groups" has no member "this_cluster"`
  - *(loc)* `src/models/qwen4exp/kernels/hc8_gr.cu(100): error: namespace "cooperative_groups" has no member "cluster_group"`
  - *(loc)* `src/models/qwen4exp/kernels/hc8_gr.cu(100): error: namespace "cooperative_groups" has no member "this_cluster"`
- **`[model_qwen4exp_prompt_attn] src/models/qwen4exp/kernels/qsa_prompt_attn.cu`**
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
- **`[model_qwen4exp_prompt_attn] src/models/qwen4exp/kernels/qsa_dec_attn.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[model_qwen4exp_prompt_attn] src/models/qwen4exp/kernels/qsa_prompt_union.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
- **`[model_qwen4exp_hc_fp8_mix] src/models/qwen4exp/kernels/hc_fp8_mix.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Modifier '.launch_dependents' requires .target sm_90 or higher`
  - `ptxas: error : Instruction 'griddepcontrol' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.wait' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Instruction 'mma with block scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.kind::mxf8f6f4' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.block_scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.scale_vec::1X' not supported on .target 'sm_75'`
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.tensor' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.tile' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher`
- **`[model_qwen4exp_prefill] src/models/qwen4exp/prefill/gemm.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.bf16' requires .target sm_80 or higher`
- **`[model_qwen4exp_kernels] src/models/qwen4exp/kernels/hc_fused_a3b.cu`**
  - `ptxas: error : Feature '.m16n8k32' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.tensor' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.tile' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.bulk' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.prefetch' requires .target sm_90 or higher`
- **`[model_qwen4exp_kernels] src/models/qwen4exp/kernels/hc_fused.cu`**
  - `ptxas: error : Feature '.m16n8k32' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.tensor' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.tile' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.prefetch' requires .target sm_90 or higher`
- **`[model_qwen4exp_prefill] src/models/qwen4exp/prefill/kernels.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.bf16' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k32' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'mma with FP8 floating point type' requires .target sm_89 or higher`
- **`[prefill_fp8] src/prefill/fp8_gemm.cu`**
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.tensor' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.tile' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
  - `ptxas: error : Instruction 'mma with block scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.kind::mxf8f6f4' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.block_scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.scale_vec::1X' not supported on .target 'sm_75'`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.bulk_group' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.commit_group' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.read' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.wait_group' requires .target sm_90 or higher`
- **`[fp8_tma] src/kernels/cuda/fp8_gemm.cu`**
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.tensor' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.tile' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
  - `ptxas: error : Instruction 'mma with block scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.kind::mxf8f6f4' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.block_scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.scale_vec::1X' not supported on .target 'sm_75'`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher`
- **`[window_gemm] src/kernels/cuda/window_gemm_f8.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cvt with .e4m3x2/.e5m2x2' requires .target sm_89 or higher`
  - `ptxas: error : Feature '.bf16x2' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cvt.bf16x2.f32' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.bf16' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'mul.bf16x2' requires .target sm_90 or higher`
- **`[prefill_fp4] src/prefill/fp4_dense_quant.cu`**
  - `ptxas: error : Instruction 'cvt with .e2m1x2' not supported on .target 'sm_75'`
- **`[window_gemm] src/kernels/cuda/window_gemm_nvfp4.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cvt with .e4m3x2/.e5m2x2' requires .target sm_89 or higher`
  - `ptxas: error : Feature '.bf16x2' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cvt.bf16x2.f32' requires .target sm_80 or higher`
  - `ptxas: error : Instruction 'cvt with .e2m1x2' not supported on .target 'sm_75'`
  - `ptxas: error : Feature 'mul.bf16x2' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.bf16' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'createpolicy.fractional' requires .target sm_80 or higher`
  - `ptxas: error : Modifier '.L2::evict_first' on 'createpolicy.fractional' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.tensor' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.tile' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.L2::cache_hint' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.bulk' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
- **`[prefill_fp4] src/prefill/fp4_dense.cu`**
  - `ptxas: error : Instruction 'cvt with .e2m1x2' not supported on .target 'sm_75'`
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Instruction 'setmaxnreg.dec' not supported on .target 'sm_75'`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.tensor' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.tile' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
  - `ptxas: error : Instruction 'setmaxnreg.inc' not supported on .target 'sm_75'`
  - `ptxas: error : Instruction 'mma with block scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.kind::mxf4nvf4' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.block_scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.scale_vec::4X' not supported on .target 'sm_75'`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.bulk_group' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.commit_group' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.read' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.wait_group' requires .target sm_90 or higher`
- **`[prefill_fp4] src/prefill/moe_fp4.cu`**
  - `ptxas: error : Instruction 'cvt with .e2m1x2' not supported on .target 'sm_75'`
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Instruction 'mma with block scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.kind::mxf4nvf4' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.block_scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.scale_vec::4X' not supported on .target 'sm_75'`
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.tensor' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.tile' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.mbarrier.arrive' requires .target sm_80 or higher`
- **`[prefill_mxfp8] src/prefill/mx8_dense.cu`**
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.tensor' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.tile' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
  - `ptxas: error : Instruction 'mma with block scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.kind::mxf8f6f4' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.block_scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.scale_vec::1X' not supported on .target 'sm_75'`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher`
- **`[prefill_mxfp8] src/prefill/moe_mxfp8.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Instruction 'mma with block scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.kind::mxf8f6f4' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.block_scale' not supported on .target 'sm_75'`
  - `ptxas: error : Feature '.scale_vec::1X' not supported on .target 'sm_75'`
- **`[prefill_q8] src/prefill/q8_gemm.cu`**
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.tensor' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.tile' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.mbarrier.arrive' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k32' requires .target sm_80 or higher`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher`
- **`[prefill_i8] src/prefill/i8_gemm.cu`**
  - `ptxas: error : Feature 'mbarrier.init' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.op_restrict' requires .target sm_90 or higher`
  - `ptxas: error : Modifier '.mbarrier_init' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.cluster scope' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.try_wait.parity' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive.expect_tx' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async.bulk.tensor' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.tile' requires .target sm_90 or higher`
  - `ptxas: error : Feature '.mbarrier::complete_tx::bytes' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.mbarrier.arrive' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k32' requires .target sm_80 or higher`
  - `ptxas: error : Modifier '.async' requires .target sm_90 or higher`
  - `ptxas: error : Feature 'mbarrier.arrive' requires .target sm_80 or higher`
- **`[model_deepseek41] src/models/deepseek41/dspark_moe.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
- **`[vision_cuda] src/vision/vision_kernels.cu`**
  - `ptxas: error : Feature 'cp.async' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.commit_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature 'cp.async.wait_group' requires .target sm_80 or higher`
  - `ptxas: error : Feature '.m16n8k16' requires .target sm_80 or higher`

## 6. Targets That Already Succeeded for `sm_75`

### Executables Built (3 / 8)
- `/home/antigravity/basalt-t4/bin/basalt-device` (`cuobjdump --list-elf`: `basalt-device.1.sm_75.cubin`; `--dump-ptx`: `.target sm_75`, 0 unsupported PTX hits)
- `basalt-dequant` (host-only, no CUDA device code)
- `basalt-plan` (host-only, no CUDA device code)

### Executables Blocked (5 / 8)
- `/home/antigravity/basalt-t4/bin/basalt`
- `/home/antigravity/basalt-t4/bin/basalt-bench`
- `/home/antigravity/basalt-t4/bin/basalt-vision`
- `basalt-gguf`
- `basalt-load`

### Static Libraries Built (41 / 72)

CUDA libraries with **all** `.cu` files compiling cleanly for `sm_75`:
- `libcore.a` (4/4 `.cu.o` OK, all emit `sm_75` PTX)
- `libmodel_glm5next.a` (10/10 `.cu.o` OK, all emit `sm_75` PTX)
- `libmodel_qwen4exp_moe_fused.a` (2/2 `.cu.o` OK, all emit `sm_75` PTX)
- `libhy4flash_dfly_kernels.a` (1/1 `.cu.o` OK, emits `sm_75` PTX)
- `libdeepseek41_vision.a` (1/1 `.cu.o` OK, emits `sm_75` PTX)
- `libinkling2_experts.a` (1/1 `.cu.o` OK — **0 PTX emitted**, see §7)
- `libprefill_iq.a` (8/8 `.cu.o` OK — **0 PTX emitted**, see §7)

All 41 built static libraries (alphabetical):
`libadapter_bank.a`, `libadapter_files.a`, `libartifact.a`, `libcore.a`, `libcore_host.a`, `libcublas_library.a`, `libdeepseek41_vision.a`, `libdense.a`, `libengine_session.a`, `libexpert_tier.a`, `libggml_quants.a`, `libgrammar.a`, `libhy4flash_dfly_kernels.a`, `libinkling2_experts.a`, `libjson.a`, `libkernels_cpu.a`, `libmodel.a`, `libmodel_ernie55.a`, `libmodel_file.a`, `libmodel_gemma4.a`, `libmodel_glm5next.a`, `libmodel_hy4flash.a`, `libmodel_inkling2.a`, `libmodel_mistral5.a`, `libmodel_museglimmer.a`, `libmodel_qwen35.a`, `libmodel_qwen4exp_engine.a`, `libmodel_qwen4exp_moe_fused.a`, `libmuseglimmer_vision_prep.a`, `libpeer_share.a`, `libplatform.a`, `libprefill_iq.a`, `libserve_policy.a`, `libserve_shared.a`, `libsession_core.a`, `libspec.a`, `libtiers.a`, `libtokenizer.a`, `libtrace.a`, `libtrace_recorder.a`, `tools/vision/libvision_core.a`

### Static Libraries Blocked (31 / 72)
`libdeepseek41_attn.a`, `libdeepseek41_kernels.a`, `libernie55_kernels.a`, `libfp8_tma.a`, `libgemma4_kernels.a`, `libhy4flash_kernels.a`, `libinkling2_kernels.a`, `libkernels.a`, `libkernels_tile.a`, `libmistral5_kernels.a`, `libmmq.a`, `libmodel_deepseek41.a`, `libmodel_qwen4exp.a`, `libmodel_qwen4exp_hc_fp8_mix.a`, `libmodel_qwen4exp_kernel_stack.a`, `libmodel_qwen4exp_kernels.a`, `libmodel_qwen4exp_peer.a`, `libmodel_qwen4exp_peer_tiles.a`, `libmodel_qwen4exp_prefill.a`, `libmodel_qwen4exp_prompt_attn.a`, `libmodels.a`, `libmuseglimmer_kernels.a`, `libmuseglimmer_vision.a`, `libprefill_fp4.a`, `libprefill_fp8.a`, `libprefill_i8.a`, `libprefill_mxfp8.a`, `libprefill_q8.a`, `libstq_dense_kernels.a`, `libwindow_gemm.a`, `tools/vision/libvision_cuda.a`

## 7. `cuobjdump --dump-ptx` Verification on All 129 Succeeded `.cu.o` Files

Ran `/usr/local/cuda-13.0/bin/cuobjdump --dump-ptx` across **all 129** succeeded `.cu.o` object files:
- **With PTX (`sm_75`):** **103** objects (`2,427,412` total PTX lines; every `.target` directive is `sm_75`).
- **Unsupported PTX hits:** **0** (`cp.async*`, `mbarrier.*`, `wgmma.*`, `tcgen05.*`, `utccp.*`, `griddepcontrol`, `clusterlaunchcontrol`, `setmaxnreg.*`, `fence.proxy.tensormap`, `tensormap.replace`, `elect.sync`, `redux.sync`, FP4/FP8/UE8M0 `cvt`, `mma.sync` `m16n8k16`/`m16n8k32`/`tf32`/`bf16`/`fp8`/`fp4`/block-scale, `max.f16`/`max.f16x2`, `mul.bf16x2`, `cvt.rn.bf16x2.f32`, `createpolicy.fractional`, `L2::cache_hint`, `L2::evict_first`).
- Built executable `/home/antigravity/basalt-t4/bin/basalt-device`: contains `basalt-device.1.sm_75.cubin` and `.target sm_75` PTX with **0** unsupported PTX instructions.

> **Warning — 26 succeeded `.cu.o` files emitted ZERO PTX for `sm_75`!**
> Two spot-checked cases are **compiled out behind `__CUDA_ARCH__ >= 800/900` guards** (not pure host code):
> - `src/prefill/moe_iq_dev.cuh:40,193` guards the kernels under `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800`, so all 7 `moe_iq_*.cu.o` specialization TUs in `libprefill_iq.a` produce empty device code on `sm_75` (`moe_iq.cu` is host dispatch).
> - `src/prefill/i8_planes_gemm.cu:121` guards its device code under `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900`, producing zero PTX on `sm_75`.
>
> Full list of the 26 zero-PTX `.cu.o` files (verify host-only vs silently compiled-out stub during audit):
> - `CMakeFiles/deepseek41_attn.dir/src/models/deepseek41/kernels/attn_out.cu.o`
> - `CMakeFiles/deepseek41_attn.dir/src/models/deepseek41/kernels/attn_out_grouped.cu.o`
> - `CMakeFiles/deepseek41_attn.dir/src/models/deepseek41/kernels/q_path.cu.o`
> - `CMakeFiles/deepseek41_kernels.dir/src/models/deepseek41/kernels/engram.cu.o`
> - `CMakeFiles/gemma4_kernels.dir/src/models/gemma4/kernels/attn.cu.o`
> - `CMakeFiles/gemma4_kernels.dir/src/models/gemma4/kernels/glue.cu.o`
> - `CMakeFiles/hy4flash_kernels.dir/src/models/hy4flash/kernels/ops.cu.o`
> - `CMakeFiles/inkling2_experts.dir/src/models/inkling2/kernels/experts.cu.o`
> - `CMakeFiles/inkling2_kernels.dir/src/models/inkling2/kernels/dflash2.cu.o`
> - `CMakeFiles/kernels_tile.dir/src/kernels/cuda/moe_tile.cu.o`
> - `CMakeFiles/mistral5_kernels.dir/src/models/mistral5/kernels/moe_ring.cu.o`
> - `CMakeFiles/mistral5_kernels.dir/src/models/mistral5/kernels/peer.cu.o`
> - `CMakeFiles/mistral5_kernels.dir/src/models/mistral5/kernels/tp_ops.cu.o`
> - `CMakeFiles/mistral5_kernels.dir/src/models/mistral5/kernels/vision.cu.o`
> - `CMakeFiles/museglimmer_kernels.dir/src/models/museglimmer/kernels/attn.cu.o`
> - `CMakeFiles/museglimmer_kernels.dir/src/models/museglimmer/kernels/glue.cu.o`
> - `CMakeFiles/prefill_i8.dir/src/prefill/i8_planes_gemm.cu.o`
> - `CMakeFiles/prefill_iq.dir/src/prefill/moe_iq.cu.o`
> - `CMakeFiles/prefill_iq.dir/src/prefill/moe_iq_iq1s.cu.o`
> - `CMakeFiles/prefill_iq.dir/src/prefill/moe_iq_iq2s.cu.o`
> - `CMakeFiles/prefill_iq.dir/src/prefill/moe_iq_iq2xs.cu.o`
> - `CMakeFiles/prefill_iq.dir/src/prefill/moe_iq_iq2xxs.cu.o`
> - `CMakeFiles/prefill_iq.dir/src/prefill/moe_iq_iq3s.cu.o`
> - `CMakeFiles/prefill_iq.dir/src/prefill/moe_iq_iq3xxs.cu.o`
> - `CMakeFiles/prefill_iq.dir/src/prefill/moe_iq_q2k.cu.o`
> - `CMakeFiles/window_gemm.dir/src/kernels/cuda/window_gemm.cu.o`

## 8. Caveats

- This probe verifies **compile/PTX assembly compatibility only** (`build-t4/` on a CPU-only VM). No Tesla T4 hardware is attached, so no runtime or inference tests were run.
- Compiling `sm_75` PTX cleanly does not prove runtime correctness or kernel presence (see the 26 zero-PTX `.cu.o` files above, and note `BUILD_TESTING=OFF` was used for this probe).
