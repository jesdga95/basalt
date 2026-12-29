# Basalt-T4 Model, Vision & CMake Kernel Audit (`sm_75` / Turing)

> **Validation status:** This is a **static source-code audit** performed on branch `basalt-t4` of `/home/antigravity/basalt-t4` without a physical NVIDIA Tesla T4 GPU. No model inference tests or benchmark numbers are claimed here. Live `nvcc` compilation output for CUDA 13.0 is owned separately by the build-probe report (`docs/t4-nvcc-errors.md`). **No MoE model (and no dense model) is claimed supported on Tesla T4 until real inference tests pass on physical `sm_75` hardware.**

## 1. Executive Summary

- **Scope audited:** All **11 model architecture IDs** declared in [`cmake/models.cmake`](file:///home/antigravity/basalt-t4/cmake/models.cmake#L6) (15 model entries in [`src/models/registry_table.cpp`](file:///home/antigravity/basalt-t4/src/models/registry_table.cpp#L18-L34), 10 directories under `src/models/`, plus shared [`src/dense/`](file:///home/antigravity/basalt-t4/src/dense/) used by `qwen35`/`qwen35moe`), shared [`src/vision/`](file:///home/antigravity/basalt-t4/src/vision/), shared [`src/model/`](file:///home/antigravity/basalt-t4/src/model/), and all CMake build definitions (`CMakeLists.txt`, `cmake/*.cmake`, and all 9 model `.cmake` files).
- **Files counted:** 247 `.cu`/`.cuh` files across `src/models/` (242) and `src/vision/` (5), plus 29 `.inc` kernel body files (`qwen4exp`: 19, `mistral5`: 10) and 14 `.cpp` files in `src/dense/`.
- **Classification scheme:**
  - **(A) Properly guarded with valid `sm_75` fallback** — compiles cleanly for `sm_75` and executes a valid non-trapping fallback path.
  - **(B) Guarded with `__trap()` / empty fallback or runtime `major >= N` gate** — compiles for `sm_75`, but the guarded device path traps if reached (relies on host-side CC checks or unconditional smem opt-in staying safe).
  - **(C) Unguarded incompatibility** — emits Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`), or Blackwell (`sm_120`/`sm_120a`) PTX/CUDA features without `__CUDA_ARCH__` guards (fails `nvcc -arch=sm_75`), or hard-requires `> 64 KiB` dynamic shared memory (Tesla T4 opt-in cap is **64 KiB = 65,536 B**).
- **Headline findings:**
  1. **Zero `wgmma` or `tcgen05` instructions** appear anywhere in `src/models/`, `src/dense/`, or `src/vision/`.
  2. **Only 1 of 10 model CUDA trees (`ernie55`)** guards its `sm_80+`/`sm_90+` inline PTX with valid `sm_75` fallbacks (Category A). **1 model (`glm5next`)** has zero arch-specific PTX in its own 10 `.cu` files, though it relies on shared `mmq` and `mqa_chunk.cuh`. **2 models (`qwen35`/`qwen35moe`)** contain zero `.cu` files and delegate all GPU kernels to `src/dense/` + shared `kernels`, `window_gemm`, `mmq`, `prefill_fp4`, `prefill_fp8`. The remaining **7 model CUDA trees** (`deepseek41`, `gemma4`, `hy4flash`, `inkling2`, `mistral5`, `museglimmer`, `qwen4exp`) and **`src/vision/`** all contain **unguarded (C)** `cp.async`, `mma.sync`, TMA/`mbarrier`, cluster, FP4/FP8 block-scaled MMA, or `> 64 KiB` shared-memory blockers.
  3. **28 CMake targets** set `CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A}`. While [`cmake/target_arch.cmake`](file:///home/antigravity/basalt-t4/cmake/target_arch.cmake#L33-L37) properly maps `BASALT_CUDA_ARCH_A` to `75-real` (no invalid `75a-real`), **no hardcoded `sm_120a` literal remains in CMake**; the risk is instead that all 28 targets were split out specifically because they contain `sm_90a`/`sm_120a`/block-scaled/E2M1 code.
  4. **Best first real-inference target for a 16 GB Tesla T4:** **`Gemma-4-12B` (`gemma4`, `Gemma-4-12B-it-F8.basalt`)** — the smallest dense model by parameter count (12B), text-only (no vision tower), **11.5 GiB weights on card** (13.4 GiB file), and the smallest model-specific kernel surface (only 4 `.cu`/`.cuh` files).
  5. **No MoE model is validated or claimed supported on Tesla T4.** All 11 MoE models have unverified runtime paths and/or unguarded kernels or >16 GB VRAM footprints requiring host RAM expert offloading tests on physical T4 hardware.

---

## 2. Classification Legend & Architecture Feature Support Reference

| Feature | Turing / Tesla T4 (`sm_75`) | Category Impact if Unguarded |
| --- | --- | --- |
| `cp.async.{ca,cg}.shared.global`, `commit_group`, `wait_group` | **Unsupported** (`sm_80+`) | **(C)** PTX compile error |
| `cp.async.bulk*`, `mbarrier.*`, `fence.proxy.async*`, `CUtensorMap` / TMA | **Unsupported** (`sm_90+`) | **(C)** PTX compile error / missing driver entry |
| `cp.async.bulk.prefetch.L2.global` | **Unsupported** (`sm_90+`) | **(C)** PTX compile error (note: `ernie55` and `hy4flash` guard it) |
| `__cluster_dims__`, `cg::cluster_group`, `fence.mbarrier_init.release.cluster`, `st.async.weak.shared::cluster`, `cudaLaunchAttributeClusterDimension` | **Unsupported** (`sm_90+`) | **(C)** Compile error or runtime launch failure |
| `griddepcontrol` / PDL (`pdl_wait`, `pdl_launch_dependents`) | **Unsupported** (`sm_90+`), **handled in core header** | **(A)** `include/basalt/kernels/pdl.hpp` compiles to no-ops below `sm_90` and `src/core/pdl.cpp:25` checks `major >= 9` |
| `cvt.rn.{f16x2,satfinite}.e2m1x2` / `kind::mxf4nvf4` / `kind::mxf8f6f4` / `kind::f8f6f4` | **Unsupported** (`sm_100a`/`sm_120a`) | **(C)** PTX compile error (unless using `fp4_cvt.cuh` software fallback) |
| `__nv_cvt_fp8*_to_halfraw*`, `__nv_cvt_float*_to_fp8*`, `__nv_fp8_e4m3` | **No HW FP8** (`sm_89+`); CUDA 12/13 `<cuda_fp8.hpp>` provides software emulation | Compiles on `sm_75` (slow software path; verify with `nvcc`) |
| `mma.sync.aligned.m16n8k16` (f16) | **Unsupported** (`sm_80+`); `sm_75` has `m16n8k8` | **(C)** PTX compile error (unless split into 2× `m16n8k8`) |
| `mma.sync.aligned.m16n8k16` / `m16n8k32` (s8/u8) | **Unsupported** (`sm_80+`); `sm_75` has `m8n8k16` | **(C)** PTX compile error (unless split into 2× or 4× `m8n8k16`) |
| `mma.sync.aligned.m16n8k16` (bf16), `mma.sync.aligned.m16n8k8` (tf32), `wmma::* __nv_bfloat16` | **Unsupported** (`sm_80+`) | **(C)** PTX/WMMA compile error |
| `ldmatrix.sync.aligned.m8n8.{x2,x4}{,.trans}.shared.b16` | **Supported** on `sm_75` | OK on `sm_75` (verify `.shared` address space syntax) |
| `__dp4a` | **Supported** on `sm_75` | OK on `sm_75` |
| `cublasGemmEx` with `CUDA_R_16BF` | **No native BF16 Tensor Cores** on `sm_75` | Runtime risk / `CUBLAS_STATUS_NOT_SUPPORTED` or slow fallback (must test on real T4 + cuBLAS 13.0) |
| Dynamic shared memory `> 64 KiB` (65,536 B) | **Unsupported** on `sm_75` (48 KiB default, 64 KiB opt-in) | **(C)** `static_assert` failure or runtime `cudaFuncSetAttribute` abort/error |

---

## 3. Dense vs. MoE Breakdown & First Tesla T4 Target Recommendation

All **15 models** across **11 architecture IDs** from [`src/models/registry_table.cpp`](file:///home/antigravity/basalt-t4/src/models/registry_table.cpp#L18-L34), [`cmake/models.cmake`](file:///home/antigravity/basalt-t4/cmake/models.cmake#L6), [`docs/models/index.md`](file:///home/antigravity/basalt-t4/docs/models/index.md), and [`docs/models/models.json`](file:///home/antigravity/basalt-t4/docs/models/models.json):

### 3.1 Dense Models (4 models across 3 architectures)

| Model | Arch ID | Layers / Hidden | Smallest Pack (File / VRAM Weights) | Vision | Fits 16 GB T4? | Model `.cu`/`.cuh` |
| --- | --- | --- | --- | --- | --- | --- |
| **`Gemma-4-12B`** | `gemma4` | 48 / 3,840 | `Gemma-4-12B-it-F8.basalt` (**13.4 GiB file / 11.5 GiB card**) | Text only | **Yes** (~4.5 GiB left for KV/workspace) | 4 (shared w/ 26B/31B) |
| `Qwen3.8-27B` | `qwen35` | 64 / 5,120 | `Qwen3.8-27B-QUASAR-NVFP4.basalt` (16.0 GiB w/ drafter, **14.0 GiB w/o drafter**, 2.4 GiB embd in RAM) | Yes (BF16 tower) | **Borderline** (only `--spec 0`; very tight KV room) | 0 (`src/dense/` + `qwen4exp` GDN/QSA) |
| `Gemma-4-31B` | `gemma4` | 60 / 5,376 | `Gemma-4-31B-it-NVFP4-F8.basalt` (24.3 GiB / 20.6 GiB card) | Yes (1.1 GiB) | **No** (docs explicitly state >16 GB) | 4 |
| `Muse-Glimmer-1.5-30B` | `museglimmer` | 52 / 6,656 | Official NVFP4: 17.98 GiB (16.24 GiB w/o drafter); MXFP8: 30.14 GiB; Community STQ-2.00bpw: **10.93 GiB file / 7.54 GiB text weights** | Yes (1.61 GiB) | Official: **No**. Community STQ 2.00–3.00 bpw: **Yes in size, blocked by TMA/FP4/STQ kernels** | 7 (incl. vision `kernels.cu`) |

### 3.2 MoE Models (11 models across 9 architectures; **none validated on T4**)

| Model | Arch ID | Layers / Hidden / Experts | Published/Documented Pack Sizes | Experts in RAM? | Model `.cu`/`.cuh` | T4 Status |
| --- | --- | --- | --- | --- | --- | --- |
| `Qwen4-35B-A3B` | `qwen4exp` | 40 / 2,048 / 256 | NVFP4, MXFP8, EXL3 (local), STQ 2.0–4.0 bpw (22.8–30.3 GiB file; 7.65–15.15 GiB experts + ~4.0–4.5 GiB fixed) | Yes | 120 (shared) | **Not tested / blocked** |
| `Qwen3.8-Flash-Next` | `qwen4exp` | 48 / 2,560 / 512 | `UD-IQ1_S` (70.4 GB) .. `Q8_0`, `NVFP4-DQ6_K`, `NVFP4-DQ8`, EXL3 | Yes | 120 (shared) | **Not tested / blocked** |
| `Qwen3.6-35B-A3B` *(deprecated)* | `qwen35moe` | 40 / 2,048 / 256 | `NVFP4` (21.1 GiB, single-card only) | **No** (>16 GB!) | 0 (`src/dense/`) | **Does not fit / not tested** |
| `Gemma-4-26B-A4B` | `gemma4` | 30 / 2,816 / 128 | `NVFP4-F8` (17.2 GiB w/ vision, 16.0 w/o; 2.6 GiB dense + experts) | Yes (RAM offload) | 4 (shared) | **Not tested / blocked** |
| `Inkling-2-Mini` | `inkling2` | 24 / 2,304 / 128 | `NVFP4-MX8` (19.6 GB), `NVFP4-DQ8` (19.7 GB) | Yes | 26 | **Not tested / blocked** |
| `DeepSeek-V4.1-Flash` | `deepseek41` | 40 / 5,120 / 384 | `UD-IQ1_M` (~260 GB), `UD-IQ2_XXS` (~285 GB), `UD-Q2_K_XL` (~343 GB), `NVFP4` (~428 GB) | Yes (+ disk) | 22 | **Not tested / blocked** |
| `Hy4.1-flash` | `hy4flash` | 42 / 3,072 / 512 | `NVFP4` (~85.4 GiB), `Q6_K-Q5_K` (110.3 GiB), STQ 3.0–4.0 bpw (60.9–78.2 GiB) | Yes | 6 (shared) | **Not tested / blocked** |
| `Hy4-flash` | `hy4flash` | 42 / 3,072 / 512 | `NVFP4` (158.7 GB incl. 63.4 GB Engram), Q4_K_M test, hybrid K-quants, STQ | Yes | 6 (shared) | **Not tested / blocked** |
| `ERNIE-5.5-Flash` | `ernie55` | 43 / 4,096 / 512 | `MXFP4` (155.27 GiB), STQ 2.750 bpw (108.51 GiB) | Yes | 20 | **Not tested** (cleanest guards, huge RAM) |
| `GLM-5.3-Flash` | `glm5next` | 46 / 4,096 / 288 | No published pack; local `UD-IQ1_S` (~93.3 GB), `UD-IQ2_XXS` | Yes (5.88 GiB dense) | 10 | **Not tested** (depends on `mmq` + `mqa_chunk`) |
| `Mistral-5-Nano` | `mistral5` | 72 / 3,072 / 512 | `MXFP4` (55.15 GiB w/ vision) | Yes | 27 | **Not tested / blocked** |

### 3.3 Recommended First Tesla T4 Real-Inference Target

**Primary recommendation: `Gemma-4-12B` (`-DBASALT_MODELS=gemma4`, pack `Gemma-4-12B-it-F8.basalt`).**

Why `Gemma-4-12B` is the best first real-inference target:
1. **Smallest dense model by parameter count** (12B vs 27B/30B/31B) and **no vision tower** (text-only pack, eliminating `src/vision/` from first bring-up).
2. **Fits comfortably in 16 GB VRAM** (`11.5 GiB` card weights, leaving ~4.5 GiB for KV cache and workspace; docs estimate `~73,700` ctx with `--kv fp16` or `~192,500` ctx with `--kv fp8` on a 16 GB card, though T4 peak VRAM and achievable context must be measured on real hardware). Use `--spec 0` for the very first run to avoid loading the assistant drafter.
3. **Smallest model-specific CUDA footprint** of any model: only 4 files (`attn.cu`, `attn_mma.cu`, `attn_split.cuh`, `glue.cu`).
4. **Minimal quant format surface**: dense `F8_E4M3` weights (no NVFP4/MXFP4/MXFP8/STQ/EXL3/IQ needed for the 12B pack), token embedding BF16 in RAM, norms/scalars F32.
5. **Known, bounded bring-up blockers** (see §8):
   - Port `src/models/gemma4/kernels/attn_mma.cu` (unguarded `cp.async`, `mma.sync.m16n8k16`, and `HD=512` smem `> 64 KiB`).
   - Provide `sm_75` Turing software-dequant + FP16 MMA/cuBLAS paths for `prefill_fp8` (`src/prefill/fp8_gemm.cu`) and `window_gemm_f8` (`src/kernels/cuda/window_gemm_f8.cu`).

Why not the other small-disk dense models first?
- **`Muse-Glimmer-1.5-30B-STQ-2.00bpw`** is smaller on disk (`10.93 GiB`, `7.54 GiB` text weights), but it is a **30B model** relying on community STQ-Trellis (`PAIR1`) weights (`stq_dense_kernels`), full Hopper/Blackwell TMA (`CUtensorMap` + `mbarrier` + `fence.mbarrier_init.release.cluster`) in `attn_prompt.cu`, `cvt.rn.f16x2.e2m1x2` in `attn_mma.cu`/`kv_fp4.cuh`, and `99 KiB` `static_assert`s. Much higher porting effort than `gemma4`.
- **`Qwen3.8-27B`** (`14.0 GiB` without drafter) leaves <2 GB on a 16 GB T4 before KV/workspace, requires `NVFP4_PLANES` + `F8_E4M3` + `Q8_0` + BF16 vision, and pulls in `src/dense/` + `prefill_fp4` + `prefill_fp8` + `window_gemm` + `qwen4exp` shared GDN/QSA kernels.

> **Important note on MoE models:** Every MoE model in this repository uses either huge packs requiring >32–256 GB host RAM offloading or Blackwell/Hopper kernels not yet ported to `sm_75`. After `Gemma-4-12B` passes real inference on T4, the cleanest MoE candidate to evaluate next would be `Gemma-4-26B-A4B` (same 4-file `gemma4` CUDA tree, adding NVFP4 experts + RAM offloading) or `GLM-5.3-Flash` (no model-specific `.cu` blockers, if `mmq` + `mqa_chunk.cuh` pass on `sm_75` and sufficient host RAM exists). Neither is claimed working today.

---

## 4. Quantization Formats per Model & Turing (`sm_75`) Kernel Path

Legend: **DP4A** = `__dp4a` (native `sm_75`); **m8n8k16** = Turing INT8 Tensor Core via `src/prefill/mmq/mma.cuh` emulation; **m16n8k8** = Turing FP16 Tensor Core via `include/basalt/kernels/mma_f16.cuh`; **SW Dequant** = software unpack/LUT to FP16/FP32 (`turing_fp_cvt.cuh` / `<cuda_fp8.hpp>`); **Blocked** = requires unported `sm_80+`/`sm_90+`/`sm_120a` kernel.

| Architecture | Quant Formats Available (Weights / Experts / KV) | Turing (`sm_75`) Kernel Path Status |
| --- | --- | --- |
| **`gemma4`** | Dense/Proj/Head: `F8_E4M3` (type 44); 31B opt: `NVFP4_PLANES` (type 45); Experts: `NVFP4` (type 40), opt `MXFP8` (type 46); Emb: `BF16`; Norms/Router: `F32`. KV: `fp16`, `fp8`, `nvfp4` | **Blocked on prefill/decode GEMM**: `prefill_fp8` (`fp8_gemm.cu`), `window_gemm_f8`, `prefill_fp4`, `prefill_mxfp8` target `${BASALT_CUDA_ARCH_A}` (FP8/FP4/MXFP8 tensor cores). KV `fp8` uses `<cuda_fp8.hpp>` SW decode; KV `nvfp4` uses `kv_fp4.cuh` / `__nv_cvt_fp8x2_to_halfraw2` + `m16n8k16` (blocked in `attn_mma.cu`). |
| **`qwen35`** *(dense)* | Proj: `NVFP4_PLANES` (45), `Q8_0` (8), or `F8_E4M3` (44) per [`loaded.cpp:779`](file:///home/antigravity/basalt-t4/src/models/qwen35/loaded.cpp#L779); Head: `F8_E4M3`; `ssm_a/b`, Emb: `BF16`; Drafter: `Q8_0` → `NVFP4`. KV: `fp16`, `int8`, `nvfp4`, `k8v5` | **Blocked**: `src/dense/` links `prefill_fp4`, `prefill_fp8`, `window_gemm`, `mmq`. `Q8_0` has **DP4A** / `mmq` **m8n8k16** paths; `NVFP4_PLANES` and `F8_E4M3` GEMMs lack ported `sm_75` tensor-core/dequant paths. |
| **`qwen35moe`** *(deprecated)* | Same `src/dense/` trunk + `NVFP4` routed experts + `MTP` | **Blocked**: `prefill_fp4` / `prefill_fp8` / `window_gemm` + >16 GB single-card footprint (21.1 GiB). |
| **`museglimmer`** | Official: `NVFP4` (`NVFP4_PLANES`); 8-bit: `MXFP8` (46); Community: `STQ_PAIR1` (type IDs 192..212, 217..227, 1.5–4.0 bpw). KV: `fp16`, `int8`, `fp8`, `nvfp4` | **Blocked**: `stq_dense_kernels` (`stq_prompt_mxfp8.cu`), `prefill_fp4`, `prefill_mxfp8`, `attn_prompt.cu` (TMA/`mbarrier`), `attn_mma.cu` & `kv_fp4.cuh` (`cvt.rn.f16x2.e2m1x2`). |
| **`qwen4exp`** | `NVFP4` experts, `MXFP8` experts, `Q2_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `EXL3`, `STQ_PAIR1`, `kNativeI8Row` (`dense_i8`), `hc_fp8` (`E4M3`). KV: `fp16`, `int8`, `nvfp4`, `k8v4`, `k8v5` | **Partial (`mmq` / DP4A) / Mostly Blocked**: `mmq` covers all 20 ggml types (`q2_0..nvfp4`) via `mmq/mma.cuh` **m8n8k16** emulation on `sm_75`, and `dec_moe_peer` / `q5k_head` / `q80_vhead` use **DP4A**. However, `moe_fused*` skips `major < 8`, and `dense_tc`/`hc_fp8_mix`/`prefill_fp4`/`prefill_mxfp8`/`prefill_i8`/`prefill_q8`/`prefill_iq`/`qsa_prompt_*` are **blocked** (TMA, `m16n8k32`, `e2m1x2`, 99 KiB smem). |
| **`deepseek41`** | Experts: `UD-IQ1_M`, `IQ2_XXS`, `IQ3_S`, `MXFP4`, `NVFP4`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `MXFP8`, `IQ4_NL`; Engram: `MXFP4`/`IQ4_NL`/`Q2_0`/`Q4_K`/`Q5_K`/`Q6_K`; Dense: `Q8_0`, `F32`/`BF16`. KV: `fp8`, `fp16`, `fp4` compressed | **Partial / Blocked**: `mmq` covers ggml types (**m8n8k16**) and `dspark_kernels.cu`/`dspark_moe.cu` use **DP4A** (though `dspark_moe.cu` has unguarded `cp.async`). `attn_index_score.cuh` (`kind::mxf4nvf4`), `attn_index_batch.cuh` (`wmma` BF16), `attn_index_window.cuh` (cluster), `prefill_attn.cu` (75.9 KiB smem), and `prefill_iq` are **blocked**. |
| **`hy4flash`** | Experts: `NVFP4`, `Q6_K`/`Q5_K`, `Q4_K_M`, hybrid K-quants, `EXL3`/`STQ_PAIR1` (`v8`); Dense/Emb/Head: `Q8_0` (`q8_planes`), `BF16`→`Q8_0`; Engram: `F8_E4M3`. KV: `fp16`, `fp8`, `int8`, `nvfp4`, `f32` | **Partial / Blocked**: `mla.cu` uses **DP4A** and `mmq` supports K-quants/`Q8_0`/`NVFP4` (**m8n8k16**); `dfly_kernels.cu`/`mla_rows.cuh` use `<cuda_fp8.hpp>` **SW dequant**. Blocked by `indexer.cu` (`cp.async`, `m16n8k16`), `prefill_fp4`, `prefill_q8`, and `stq_peer_prefill.cpp` (`peer_major < 12`). |
| **`inkling2`** | Experts: `NVFP4`, `MXFP8`, `Q8_0` (`DQ8`), `IQ1_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S` (`gu`); Dense/Head: `Q8_0` or `BF16`. KV: `fp16`, `fp8`, `int8`, `nvfp4` | **Partial / Blocked**: `dspark_head.cuh`/`dflash2_rescore.cuh` use **DP4A**; `mmq` supports `IQ*`/`Q8_0`/`NVFP4` (**m8n8k16**). Blocked by `attn_window.cuh` (cluster), `attn_prompt.cu`/`attn_common.cuh`/`attn_mma.cuh`/`dspark_batch.cuh`/`prompt_ops.cu` (`cp.async`, `m16n8k16`, `m16n8k32`, TF32 MMA), `glue.cu`/`ops.cu` (L2 prefetch), `prefill_fp4`, `prefill_mxfp8`, `prefill_q8`. |
| **`ernie55`** | Experts: `MXFP4` (type 39), `EXL3`/`STQ_PAIR1` (`v8`); Dense: `Q8_0` (rounded from 128×128 FP8); Router: `F32`/`BF16`. KV: `fp8` (HCA/MLA-DSA + MXFP4 indexer), `fp16` | **Best-guarded model CUDA tree (A)**, using `q8x.cu` (**DP4A**), `mmq` (**m8n8k16**), and scalar fallbacks in `hca.cu`/`mla_dsa.cu`. Still depends on `cublasGemmEx(CUDA_R_16BF)` (no native BF16 TC on `sm_75`), and `stq_peer_prefill.cpp:158` hard-rejects `peer_major < 12`. |
| **`glm5next`** | Experts: `IQ1_S`, `IQ2_XXS`, `IQ3_XXS` (via `mmq` — any `mmq::fits` ggml format); Dense: `Q5_K`/`F32` (rejects BF16 pool in [`pack.cpp:124-125`](file:///home/antigravity/basalt-t4/src/models/glm5next/pack.cpp#L124-L125)). KV: `fp32` only | **Cleanest model `.cu` files** (zero arch-specific PTX in `src/models/glm5next/kernels/`). Relies on `mmq` (**m8n8k16** emulation on `sm_75`), `kernels`, `expert_tier`, and `include/basalt/kernels/mqa_chunk.cuh`. Needs real T4 verification (plus `core` audit fixes). |
| **`mistral5`** | Experts: `MXFP4` (39) only ([`pack.cpp:157-158`](file:///home/antigravity/basalt-t4/src/models/mistral5/pack.cpp#L157-L158)); Dense/Head: `MXFP8` (46). KV: `fp8`, `int8` | **Blocked**: `sdsa_scores.cuh` (`kind::mxf8f6f4`), `bench_mma_peak.cu` (`kind::mxf8f6f4`), `gdp_scan.cuh`/`gdp_scan_tc.cu`/`prefill_tp2_ops.cu` (TMA/`mbarrier`/`fence.mbarrier_init.release.cluster`/BF16 MMA/75.8 KiB smem), `streams.cu` (cluster), `sdsa_attend.cuh` (BF16 MMA), `sdsa_attend_tc.cuh` (`m16n8k32`), `prefill_mxfp8`. Note: `sdsa_attend_tc.cuh` guards `kind::f8f6f4` with `>= 1200` but leaves `s8`/`u8` `m16n8k32` unguarded. |

---

## 5. CMake Build-System Audit

### 5.1 Global Architecture & Requirements Files

| File | Finding | Status |
| --- | --- | --- |
| [`CMakeLists.txt`](file:///home/antigravity/basalt-t4/CMakeLists.txt#L35-L37) | Defines `PEER_TURING`, `PEER_ADA`, `PEER_AMPERE` options (all `OFF`). Note stale comments at lines 85–88 still say `"compile for sm_120 only"` / `"12.0 or 12.1"`. | Minor comment drift |
| [`cmake/target_arch.cmake`](file:///home/antigravity/basalt-t4/cmake/target_arch.cmake#L27-L42) | Accepts `75`, `80`, `86`, `89`, `90`, `120`, `121`. Sets `BASALT_CUDA_ARCH_A` to `"${BASALT_CUDA_CC}a-real"` for `90|120|121` and `"${BASALT_CUDA_CC}-real"` (i.e., **`75-real`**) for `75|80|86|89`. Defines `BASALT_CUDA_CC=75` and `BASALT_TURING=1`. | **OK** (no invalid `sm_75a`) |
| [`cmake/requirements.cmake`](file:///home/antigravity/basalt-t4/cmake/requirements.cmake#L21-L28) & [L99-L102](file:///home/antigravity/basalt-t4/cmake/requirements.cmake#L99-L102) | Enforces `CUDA >= BASALT_CUDA_MIN` read from `.github/workflows/release.yml` (`13.0.2` → `13.0`). Blocks CUDA `12.x` builds on Turing deployments (note: CUDA 13.0 still supports `sm_75` compilation via `nvcc`). | Policy blocker for CUDA 12.x hosts |
| [`cmake/core_libs.cmake`](file:///home/antigravity/basalt-t4/cmake/core_libs.cmake#L62-L128) & [L253-L263](file:///home/antigravity/basalt-t4/cmake/core_libs.cmake#L253-L263) | Defines `BASALT_PEER_TURING=1` and `--generate-code=arch=compute_75,code=sm_75` for peer-tier sources (MMQ, `dec_moe*.cu`, `iq_*.cu`, `exl3_*.cu`, `mistral5/kernels/peer.cu`, `deepseek41/prefill_ffn.cu`, `hy4flash/kernels/ops.cu`, `q5k_head.cu`, `q80_vhead.cu`, `native_mmvq*.cu`). | **Risk**: `deepseek41/prefill_ffn.cu` and `q80_vhead.cu` contain `sm_80+` features (see §7). |
| [`cmake/long_compiles.cmake`](file:///home/antigravity/basalt-t4/cmake/long_compiles.cmake#L15-L16) | `model_qwen4exp_peer_tiles` sets `CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A}` (comment: `cvt.rn.f16x2.e2m1x2`). | `75-real` on T4; relies on `fp4_cvt.cuh` |
| [`cmake/cpu_prefill_libs.cmake`](file:///home/antigravity/basalt-t4/cmake/cpu_prefill_libs.cmake#L179-L309) | Builds `mmq` (all 20 quant types, uses `--use_fast_math` + `mmq/mma.cuh`), `model_qwen4exp_moe_fused` (lines 205–209), and 7 `${BASALT_CUDA_ARCH_A}` prefill/GEMM libs (listed below). | See §5.2 |
| [`cmake/model_libs.cmake`](file:///home/antigravity/basalt-t4/cmake/model_libs.cmake) | Declares `model_qwen4exp`, `model_hy4flash`, `model_gemma4`, `model_inkling2`, `model_deepseek41`, `dense`, `model_qwen35`, `model_qwen35moe`, `model_glm5next`, and includes `ernie55.cmake`, `mistral5.cmake`, `museglimmer.cmake`. | See §5.2 |

### 5.2 All 28 Targets Using `CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A}`

None hardcode `sm_120a`; all resolve to `75-real` when `-DCMAKE_CUDA_ARCHITECTURES=75`. Every target below must be audited/compiled for `sm_75` because upstream isolated them for `a`-variant instructions:

- **Core / Shared libraries (10):**
  1. `kernels_tile` (`cmake/core_libs.cmake:183`) — `moe_tile.cu`, `head_topk*.cu`, `q8_mma.cu`, `gqa_attn.cu`
  2. `stq_dense_kernels` (`cmake/core_libs.cmake:191`) — `stq_dense*.cu`, `stq_prompt*.cu`
  3. `prefill_fp8` (`cmake/cpu_prefill_libs.cmake:213`) — `src/prefill/fp8_gemm.cu` *(needed by `gemma4`, `qwen35`)*
  4. `fp8_tma` (`cmake/cpu_prefill_libs.cmake:236`) — `src/kernels/cuda/fp8_gemm.cu` *(needed by `qwen4exp`)*
  5. `window_gemm` (`cmake/cpu_prefill_libs.cmake:251`) — `window_gemm*.cu` *(needed by `gemma4`, `qwen35`, `museglimmer`, `qwen4exp`, `hy4flash`, `inkling2`)*
  6. `prefill_fp4` (`cmake/cpu_prefill_libs.cmake:255`) — `moe_fp4.cu`, `fp4_dense*.cu`
  7. `prefill_mxfp8` (`cmake/cpu_prefill_libs.cmake:259`) — `moe_mxfp8.cu`, `mx8_dense.cu`
  8. `prefill_i8` (`cmake/cpu_prefill_libs.cmake:280`) — `i8_gemm.cu`, `i8_planes_gemm.cu`
  9. `prefill_q8` (`cmake/cpu_prefill_libs.cmake:291`) — `q8_gemm.cu`
  10. `prefill_iq` (`cmake/cpu_prefill_libs.cmake:307`) — `moe_iq*.cu`
- **Model libraries (11):**
  11. `model_qwen4exp_peer_tiles` (`cmake/long_compiles.cmake:16`)
  12. `model_qwen4exp_prompt_attn` (`src/models/qwen4exp/qwen4exp.cmake:73`)
  13. `model_qwen4exp_hc_fp8_mix` (`src/models/qwen4exp/qwen4exp.cmake:78`)
  14. `hy4flash_kernels` (`cmake/model_libs.cmake:277`)
  15. `gemma4_kernels` (`cmake/model_libs.cmake:338`)
  16. `inkling2_kernels` (`cmake/model_libs.cmake:397`)
  17. `inkling2_experts` (`cmake/model_libs.cmake:401`)
  18. `museglimmer_kernels` (`src/models/museglimmer/museglimmer.cmake:4`)
  19. `deepseek41_kernels` (`src/models/deepseek41/kernels/kernels.cmake:8`)
  20. `deepseek41_attn` (`src/models/deepseek41/kernels/attn.cmake:10`)
  21. `mistral5_kernels` (`src/models/mistral5/mistral5.cmake:10`)
- **Test / bench executables (7):**
  22. `fp8_a8_gemm_test` (`cmake/cpu_prefill_libs.cmake:243`)
  23. `silu_parity` (`cmake/tests_prefill_cpu.cmake:171`)
  24. `narrow_bf16_parity` (`cmake/tests_runs_kernels.cmake:226`)
  25. `hc_fp8_mix_ref_parity` (`cmake/tests_runs_kernels.cmake:556`)
  26. `tp_allreduce_parity` (`cmake/tests_runs_kernels.cmake:564`)
  27. `kv_stream_disk_bench` (`cmake/tests_runs_kernels.cmake:896`)
  28. `mistral5_kernels_parity` (`src/models/mistral5/mistral5.cmake:30`)

*(Total: 10 shared libs + 11 model libs + 7 test/bench targets = **28** targets. Also note: `deepseek41/vision/vision.cmake`, `museglimmer/vision/vision.cmake`, `museglimmer/split.cmake`, and `ernie55/ernie55.cmake` do NOT override `CUDA_ARCHITECTURES` — they inherit `CMAKE_CUDA_ARCHITECTURES`, i.e., `75`.)*

---

## 6. Runtime Compute-Capability Checks (`BASALT_CUDA_CC`, `cuda_cc_is_ours`, `major < N`)

| File:Line | Check | Behavior on `sm_75` Build (`BASALT_CUDA_CC=75`) | Behavior on `sm_120` Build w/ T4 Card |
| --- | --- | --- | --- |
| [`include/basalt/core/cuda_cc.hpp:21-39`](file:///home/antigravity/basalt-t4/include/basalt/core/cuda_cc.hpp#L21-L39) | `cuda_cc_is_ours`, `cuda_cc_peer_compiled` | **Passes** for `7.5` (`BASALT_PEER_TURING` supported) | Rejects T4 unless `-DPEER_TURING=ON` (hint updated at lines 57–58) |
| [`src/program/gpu_select.cpp:281,287,371-372,411`](file:///home/antigravity/basalt-t4/src/program/gpu_select.cpp#L371-L372) | `gpu_main_supported`, `flag` hint | **Passes** when `BASALT_CUDA_CC=75` | **Missing `-DPEER_TURING=ON` hint** (only suggests `-DPEER_ADA=ON` / `-DPEER_AMPERE=ON`!) |
| [`src/core/device.cu:306-307`](file:///home/antigravity/basalt-t4/src/core/device.cu#L306-L307) | `!cuda_cc_is_ours` | **Passes** for `sm_75` build | Rejects T4 with package hint |
| [`src/core/peer_experts_run.cpp:39-45`](file:///home/antigravity/basalt-t4/src/core/peer_experts_run.cpp#L39-L45) | `major >= 12` (`tile_layer()`) | Disables Blackwell tile-product fast path (falls back to `q8_1`/grouped peer path) | Disables tile fast path (falls back to grouped) |
| [`src/core/expert_tier_ram.cpp:368`](file:///home/antigravity/basalt-t4/src/core/expert_tier_ram.cpp#L368) | `prop.major != 12 \|\| prop.minor != 0` | Skips parity check on `sm_75` (returns `true`) | Skips on `sm_75` |
| [`src/core/pdl.cpp:25`](file:///home/antigravity/basalt-t4/src/core/pdl.cpp#L25) | `major >= 9` | Correctly disables PDL on `sm_75` | Disables PDL |
| [`src/models/ernie55/stq_peer_prefill.cpp:158`](file:///home/antigravity/basalt-t4/src/models/ernie55/stq_peer_prefill.cpp#L158) | `peer_major < 12` | **Rejects `sm_75` peer** (`"peer card requires sm_120+"`) | Rejects `sm_75` |
| [`src/models/hy4flash/stq_peer_prefill.cpp:207`](file:///home/antigravity/basalt-t4/src/models/hy4flash/stq_peer_prefill.cpp#L207) | `peer_major < 12` | **Rejects `sm_75` peer** (`"peer card requires sm_120+"`) | Rejects `sm_75` |
| [`src/models/qwen35/loaded.cpp:501`](file:///home/antigravity/basalt-t4/src/models/qwen35/loaded.cpp#L501) | `!cuda_cc_is_ours` | Passes for two `sm_75` cards | Rejects `sm_75` peer |
| [`src/models/qwen4exp/load/adapters.cpp:38`](file:///home/antigravity/basalt-t4/src/models/qwen4exp/load/adapters.cpp#L38) | `!cuda_cc_is_ours` | Passes for `sm_75` peer | Rejects `sm_75` peer |
| [`src/models/qwen4exp/load/engine_run.cpp:205,231`](file:///home/antigravity/basalt-t4/src/models/qwen4exp/load/engine_run.cpp#L205) | `!cuda_cc_is_ours` | Passes for `sm_75` build (tensor / prompt split) | Rejects `sm_75` |
| [`src/models/qwen4exp/load/memory_plan.cpp:530`](file:///home/antigravity/basalt-t4/src/models/qwen4exp/load/memory_plan.cpp#L530) | `!cuda_cc_is_ours` | Passes for `sm_75` build (tensor dry run) | Rejects `sm_75` |
| [`src/models/qwen4exp/load/prompt_split.cpp:45`](file:///home/antigravity/basalt-t4/src/models/qwen4exp/load/prompt_split.cpp#L45) | `!cuda_cc_is_ours` | Passes for `sm_75` build | Rejects `sm_75` |
| [`src/models/qwen4exp/kernels/hc_fused_wide_hc8.cuh:373`](file:///home/antigravity/basalt-t4/src/models/qwen4exp/kernels/hc_fused_wide_hc8.cuh#L373) | `cuda_cc_is_ours && optin >= SMEM + 1024` | Safely returns `d.ok = false` (`SMEM = 98 KiB > 64 KiB`) | Returns `false` |
| [`src/models/qwen4exp/kernels/dense_sk_q8.cu:377`](file:///home/antigravity/basalt-t4/src/models/qwen4exp/kernels/dense_sk_q8.cu#L377) | `major >= 9` | Safely skips `__trap()` kernel on `sm_75` | Skips |
| [`src/models/qwen4exp/kernels/qsa_select_entry.cuh:124,289`](file:///home/antigravity/basalt-t4/src/models/qwen4exp/kernels/qsa_select_entry.cuh#L124) | `major < 8` (TF32 TC), `major >= 9` (cluster) | Safely skips TF32 TC and cluster kernels | Skips |
| [`src/models/qwen4exp/prefill/moe_fused_iq.cu:124`](file:///home/antigravity/basalt-t4/src/models/qwen4exp/prefill/moe_fused_iq.cu#L124) | `major < 8` | Safely disables `moe_fused_iq` on `sm_75` | Disables |
| [`src/models/qwen4exp/prefill/peer.cpp:150`](file:///home/antigravity/basalt-t4/src/models/qwen4exp/prefill/peer.cpp#L150) | `peer_major < 10` | Marks `peer_no_fp4 = true` (MMQ balance) | Marks `true` |
| [`src/models/mistral5/kernels/gdp_scan_tc.cu:659`](file:///home/antigravity/basalt-t4/src/models/mistral5/kernels/gdp_scan_tc.cu#L659) | `major >= 9 && max_smem >= kStageBSmemBytes` | Safely disables `StageB` (75.8 KiB) at runtime | Disables |
| [`src/models/hy4flash/kernels/kernels_parity.cpp:559`](file:///home/antigravity/basalt-t4/src/models/hy4flash/kernels/kernels_parity.cpp#L559) | `prop.major < 12` | Runs expert-tier-only test subset | Runs subset |
| [`src/models/deepseek41/prefill_ffn_parity.cpp:601`](file:///home/antigravity/basalt-t4/src/models/deepseek41/prefill_ffn_parity.cpp#L601) | `prop.major >= 12` | Skips Engram test on `< sm_120` | Skips |

---

## 7. Exhaustive Per-Architecture & `src/vision/` Kernel Audit

### 7.1 `gemma4` (4 `.cu`/`.cuh` files — **Dense 12B/31B + MoE 26B A4B**)

- **(C) Unguarded PTX / CUDA:**
  - [`src/models/gemma4/kernels/attn_mma.cu:97`](file:///home/antigravity/basalt-t4/src/models/gemma4/kernels/attn_mma.cu#L97): unguarded `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`sm_80+`). Needs Turing 2× `m16n8k8` helper (`mma_f16.cuh` / `turing_mma.cuh`).
  - [`src/models/gemma4/kernels/attn_mma.cu:102,104,105`](file:///home/antigravity/basalt-t4/src/models/gemma4/kernels/attn_mma.cu#L102-L105): unguarded `cp.async.cg.shared.global`, `cp.async.commit_group`, `cp.async.wait_group 0` (`sm_80+`). Replace via `ptx_async.cuh` / `turing_copy.cuh` synchronous fallback.
- **(C) Shared Memory `> 64 KiB` on `HD=512` full-attention layers (used by `Gemma-4-12B` and `31B`):**
  - `Cfg::smem` ([`attn_mma.cu:81-84`](file:///home/antigravity/basalt-t4/src/models/gemma4/kernels/attn_mma.cu#L81-L84)) launched via `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, smem)` at [`attn_mma.cu:676`](file:///home/antigravity/basalt-t4/src/models/gemma4/kernels/attn_mma.cu#L676) *(note: return value of `cudaFuncSetAttribute` is NOT checked!)*:
    - `HD=256` sliding layers (all instantiations): **34.5 – 45.8 KiB** (fits `<= 48 KiB` default).
    - `HD=512` prompt `RG=4, NS=4`: `F16 !one` = **87,040 B (85.0 KiB)**; `F8 one` = **70,144 B (68.5 KiB)**; `F8 !one` / `F16 one` = **86,528 B (84.5 KiB)** — **ALL EXCEED 64 KiB!**
    - `HD=512` prompt-SEG `RG=3, NS=4`: **81,920 B (80.0 KiB)** — **exceeds 64 KiB!**
    - `HD=512` decode `F16 one` (2-term): `RG=1` = **87,808 B (85.8 KiB)**, `RG=2` = **92,928 B (90.8 KiB)** — **exceeds 64 KiB!**
    - `HD=512` decode `F16 !one` (2-term): `RG=1` = **71,680 B (70.0 KiB)**, `RG=2` = **76,800 B (75.0 KiB)**, `RG=4` = **87,040 B (85.0 KiB)** — **exceeds 64 KiB!**
    - `HD=512` decode `F8 one`: `RG=1` = **53.5 KiB**, `RG=2` = **58.5 KiB** *(fit T4 opt-in!)*; `RG=4` = **68.5 KiB** *(exceeds 64 KiB)*.
  - `glue.cu:404` `ffn_end`: `2 * width * 4` = **30 KiB** (12B) / **42 KiB** (31B) — fits `<= 48 KiB`.
- **OK / SW emulation on `sm_75`:** `ldmatrix.x4{,.trans}` (`attn_mma.cu:89,93`); `__nv_cvt_fp8*` / `__nv_fp8_e4m3` (`attn.cu:79-81,260-261`, `attn_mma.cu:121,131-132,142`, `glue.cu:187-188,216-217`); `pdl_wait`/`pdl_launch_dependents` (no-ops below `sm_90`); `kv_fp4.cuh` LUT calls (`attn_mma.cu:127-128`).
- **External deps blocking `Gemma-4-12B`:** `prefill_fp8` (`src/prefill/fp8_gemm.cu`), `window_gemm` (`window_gemm_f8.cu`).

### 7.2 `qwen35` & `qwen35moe` (0 `.cu`/`.cuh` in `src/models/qwen35/`, 14 `.cpp` in `src/dense/`)

- Zero model-local CUDA files. All GPU ops flow through `src/dense/` into shared libraries (`kernels`, `window_gemm`, `mmq`, `prefill_fp4`, `prefill_fp8`).
- `qwen35/loaded.cpp:501` rejects non-matching peer card CC via `cuda_cc_is_ours`.
- `src/dense/internal.hpp:29` `65536` is `kMtpVocab`, not smem.

### 7.3 `glm5next` (10 `.cu`, 0 `.cuh`)

- **Zero arch-specific PTX / smem opt-in / CC checks** in any of its 10 `.cu` files (`cell_expand.cu`, `expert_sum.cu`, `head_transpose.cu`, `idx_score.cu`, `idx_select.cu`, `kda.cu`, `kda_front.cu`, `kda_norm.cu`, `kpool.cu`, `mla_sparse.cu`).
- Uses `include/basalt/kernels/mqa_chunk.cuh` (covered by core audit), `kernels`, `expert_tier`, and `mmq` (`src/models/glm5next/prompt_moe.cpp`).
- `glm5next/adapter.cpp:68-69` notes `peer_ada` (`-DPEER_ADA=ON`), no prompt stage, no split.

### 7.4 `ernie55` (5 `.cu`, 15 `.cuh` — **Best-guarded model CUDA tree**)

- **(A) Properly guarded with valid `sm_75` fallbacks:**
  - `hca_mma512.cuh:43-263`, `hca.cu:116-136` (`#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800`, falls back to `hca_attention_gqa512_kernel`).
  - `hca_split.cuh:283-498,503-552` (`>= 800` guard + `mma_smem_ready`).
  - `mla_dsa_mma512.cuh:33-236`, `mla_dsa.cu:239-262` (`>= 800` guard, falls back to `dsa_mla_attention_preabsorbed_gqa512_kernel`).
  - `mla_dsa_indexer.cuh:33-105` (`__CUDA_ARCH__ < 800` scalar/fast128 fallback) vs `:107-300` (`>= 800` `ldmatrix` + BF16 `m16n8k16`), dispatched at `mla_dsa.cu:160-176`.
  - `ops_elementwise.cuh:89-91` (`#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` around `cp.async.bulk.prefetch.L2.global`).
- **Remaining caveats:**
  - Uses `cublasGemmEx(..., CUDA_R_16BF, ...)` in `session_forward.cpp:525` and `session_moe.cpp:70-71` (no native BF16 TC on `sm_75`).
  - `stq_peer_prefill.cpp:158` hard-rejects `peer_major < 12`.
  - `q8x.cu` uses `__dp4a` (OK); 10 `__nv_fp8*` reads use `<cuda_fp8.hpp>` SW decode; 53 `pdl_wait`/`pdl_launch_dependents` calls are no-ops below `sm_90`.

### 7.5 `hy4flash` (4 `.cu`, 2 `.cuh`)

- **(A) Guarded:** `src/models/hy4flash/kernels/ops.cu:144-154` guards `cp.async.bulk.prefetch.L2.global{,.L2::cache_hint}` behind `#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900`.
- **(C) Unguarded PTX:**
  - [`src/models/hy4flash/kernels/indexer.cu:113,118`](file:///home/antigravity/basalt-t4/src/models/hy4flash/kernels/indexer.cu#L113-L120): unguarded `mma.sync.aligned.m16n8k16` (`f32.f16` and `f16.f16`).
  - [`src/models/hy4flash/kernels/indexer.cu:125,129,134`](file:///home/antigravity/basalt-t4/src/models/hy4flash/kernels/indexer.cu#L125-L135): unguarded `cp.async.cg.shared.global`, `commit_group`, `wait_group`.
- **OK:** `mla.cu` uses `__dp4a` (8 hits) and checks `<= 48 * 1024` (`mla.cu:215,218`); `dfly_kernels.cu:116` and `mla_rows.cuh:58` use `__nv_cvt_fp8_to_halfraw`.
- **Runtime blocker:** `stq_peer_prefill.cpp:207` rejects `peer_major < 12`.

### 7.6 `deepseek41` (15 `.cu`, 7 `.cuh`)

- **(B) Guarded with empty fallback (silently no-op on `sm_75`!):**
  - [`src/models/deepseek41/kernels/attn_index_batch.cuh:135-184`](file:///home/antigravity/basalt-t4/src/models/deepseek41/kernels/attn_index_batch.cuh#L135-L184): `index_weights_stage` wraps its BF16 `mma_bf16_k16` body in `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800` with **no `#else` fallback** — compiles to an empty kernel on `sm_75`!
- **(C) Unguarded PTX / CUDA / `> 64 KiB` smem:**
  - [`src/models/deepseek41/kernels/attn_index_batch.cuh:66-121`](file:///home/antigravity/basalt-t4/src/models/deepseek41/kernels/attn_index_batch.cuh#L99-L112): unguarded `wmma::fragment<..., __nv_bfloat16, ...>` + `wmma::mma_sync` (`sm_80+` only; line 135 guard starts *after* this kernel!).
  - [`src/models/deepseek41/kernels/attn_index_score.cuh:139,143,147,156,168-171`](file:///home/antigravity/basalt-t4/src/models/deepseek41/kernels/attn_index_score.cuh#L139-L171): unguarded `cp.async.cg`, `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64...e2m1...ue8m0` (`sm_120a`), and `cvt.rn.satfinite.e2m1x2.f32` (`sm_100a`/`sm_120a`).
  - [`src/models/deepseek41/kernels/attn_index_window.cuh:300,308,320`](file:///home/antigravity/basalt-t4/src/models/deepseek41/kernels/attn_index_window.cuh#L300-L320): unguarded `__cluster_dims__(kKeyBlocks, 1, 1)`, `cg::this_cluster()`, `cl.map_shared_rank` (`sm_90+`).
  - [`src/models/deepseek41/kernels/mqa_tc_helpers.cuh:47`](file:///home/antigravity/basalt-t4/src/models/deepseek41/kernels/mqa_tc_helpers.cuh#L47): unguarded `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` (`sm_80+`).
  - [`src/models/deepseek41/dspark_moe.cu:57,61,66`](file:///home/antigravity/basalt-t4/src/models/deepseek41/dspark_moe.cu#L55-L67): unguarded `cp.async.ca.shared.global`, `commit_group`, `wait_group` (`sm_80+`).
  - [`src/models/deepseek41/kernels/prefill_attn.cu:51,348`](file:///home/antigravity/basalt-t4/src/models/deepseek41/kernels/prefill_attn.cu#L51): `kSmemBytes = (32*520 + 32*520 + 32*40)*2 + (2*32*32 + 2*32)*4 + 32*4` = **77,696 B (75.9 KiB > 64 KiB T4 cap)**.
- **Other notes:** `vision/encoder.cu:326,375-404` uses `cublasGemmEx(CUDA_R_16BF)`. `dspark_kernels.cu` & `dspark_moe.cu` use `__dp4a` (OK). `attn_index_batch.cuh:306` asserts `kSmem <= 49152` (OK). `mqa_tc_helpers.cuh:24` includes `fp4_cvt.cuh` (patched in core).

### 7.7 `inkling2` (11 `.cu`, 15 `.cuh`)

- **(C) Unguarded PTX / CUDA (0 `__CUDA_ARCH__` guards in entire `src/models/inkling2/`!):**
  - [`src/models/inkling2/kernels/attn_window.cuh:51,88,106,170,329,335`](file:///home/antigravity/basalt-t4/src/models/inkling2/kernels/attn_window.cuh#L51): `__cluster_dims__(1, 1, kClusterSplits)`, `cg::this_cluster()`, `cluster.map_shared_rank` (`sm_90+`), plus `cp.async.{commit,wait}_group`.
  - [`src/models/inkling2/kernels/attn_common.cuh:80`](file:///home/antigravity/basalt-t4/src/models/inkling2/kernels/attn_common.cuh#L80): `cp.async.ca.shared.global`.
  - [`src/models/inkling2/kernels/attn_mma.cuh:21`](file:///home/antigravity/basalt-t4/src/models/inkling2/kernels/attn_mma.cuh#L21): `mma.sync.aligned.m16n8k16` (f16).
  - [`src/models/inkling2/kernels/attn_mma_split.cuh:35,57,65,69-71`](file:///home/antigravity/basalt-t4/src/models/inkling2/kernels/attn_mma_split.cuh#L35-L71): `cp.async.{cg,ca}`, `commit_group`, `wait_group`.
  - [`src/models/inkling2/kernels/attn_prompt.cu:93,340-376,478-499`](file:///home/antigravity/basalt-t4/src/models/inkling2/kernels/attn_prompt.cu#L93): `cp.async.cg`, `commit_group`, `wait_group`.
  - [`src/models/inkling2/kernels/attn_split.cuh:62,80,196`](file:///home/antigravity/basalt-t4/src/models/inkling2/kernels/attn_split.cuh#L62): `cp.async.{commit,wait}_group`.
  - [`src/models/inkling2/kernels/dspark_batch.cuh:212,218,290,301`](file:///home/antigravity/basalt-t4/src/models/inkling2/kernels/dspark_batch.cuh#L212-L218): `mma.sync.aligned.m16n8k32` (s8) + `cp.async.cg`.
  - [`src/models/inkling2/kernels/prompt_ops.cu:82,88,91,127,138,140,237`](file:///home/antigravity/basalt-t4/src/models/inkling2/kernels/prompt_ops.cu#L82-L91): `cp.async.cg` + `mma.sync.aligned.m16n8k8` (TF32, `sm_80+`).
  - [`src/models/inkling2/kernels/glue.cu:235,252`](file:///home/antigravity/basalt-t4/src/models/inkling2/kernels/glue.cu#L235) and [`ops.cu:505`](file:///home/antigravity/basalt-t4/src/models/inkling2/kernels/ops.cu#L505): unguarded `cp.async.bulk.prefetch.L2.global` (`sm_90+`).
- **OK:** `__dp4a` (18 hits in `dflash2_rescore.cuh`, `dspark_*.cuh`); `ldmatrix` (6 hits); `__nv_cvt_fp8*` (SW fallback). Dynamic smem opt-ins in `attn.cu`, `attn_mma_plan.cuh`, `attn_prompt.cu`, `dspark_batch.cuh`, `glue.cu` should be checked at runtime against 64 KiB.

### 7.8 `mistral5` (10 `.cu`, 17 `.cuh`, 10 `.inc`)

- **(A) Guarded:** `sdsa.cu:353` and `sdsa_attend_tc.cuh:89,318,451,574,663,693,709` guard FP8 `kind::f8f6f4.m16n8k32` behind `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200`.
- **(C) Unguarded PTX / CUDA / `> 64 KiB` smem:**
  - [`src/models/mistral5/kernels/bench_mma_peak.cu:22`](file:///home/antigravity/basalt-t4/src/models/mistral5/kernels/bench_mma_peak.cu#L22): test-only `kind::mxf8f6f4.block_scale...e4m3.e2m1` (`sm_120a`).
  - [`src/models/mistral5/kernels/sdsa_scores.cuh:6,52,55,57-58`](file:///home/antigravity/basalt-t4/src/models/mistral5/kernels/sdsa_scores.cuh#L6-L58): `kind::mxf8f6f4.block_scale...e4m3.e4m3` (`sm_120a`) + `cp.async`.
  - [`src/models/mistral5/kernels/sdsa_attend.cuh:46`](file:///home/antigravity/basalt-t4/src/models/mistral5/kernels/sdsa_attend.cuh#L46): BF16 `mma.sync.aligned.m16n8k16` (`sm_80+`). (`AttnSmem` asserts `<= 22528` / `<= 20480` — OK for T4.)
  - [`src/models/mistral5/kernels/sdsa_attend_tc.cuh:29,32,34-35,76,83`](file:///home/antigravity/basalt-t4/src/models/mistral5/kernels/sdsa_attend_tc.cuh#L29-L83): `cp.async` + `s8`/`u8` `mma.sync.aligned.m16n8k32` (`sm_80+`, outside the `>= 1200` guard!). `AttnTcSmem` asserts `<= 24576` / `<= 32768` (OK per CTA, lower occupancy on T4).
  - [`src/models/mistral5/kernels/sdsa_panels.cuh:67,70,143,151,158`](file:///home/antigravity/basalt-t4/src/models/mistral5/kernels/sdsa_panels.cuh#L67-L70): `cp.async.{ca,cg}`.
  - [`src/models/mistral5/kernels/gdp_scan.cuh:192-235,324`](file:///home/antigravity/basalt-t4/src/models/mistral5/kernels/gdp_scan.cuh#L192-L235): `mbarrier.*`, `cp.async.bulk`, `fence.mbarrier_init.release.cluster`, `fence.proxy.async` (`sm_90+`).
  - [`src/models/mistral5/kernels/gdp_scan_tc.cu:44-80,446,627,646`](file:///home/antigravity/basalt-t4/src/models/mistral5/kernels/gdp_scan_tc.cu#L44-L80): TMA/`mbarrier`/`cp.async.mbarrier.arrive.noinc`/`fence.mbarrier_init.release.cluster`/BF16 `m16n8k16` + `static_assert(kStageBSmemBytes <= 101376)` (actual struct comment: **77,632 B = 75.8 KiB > 64 KiB**, though runtime check at line 659 gates `major >= 9 && max_smem >= kStageBSmemBytes`).
  - [`src/models/mistral5/kernels/prefill_tp2_ops.cu:78-131,269,279`](file:///home/antigravity/basalt-t4/src/models/mistral5/kernels/prefill_tp2_ops.cu#L78-L131): `mbarrier.*`, `cp.async.bulk`, `cp.async.cg`, `cp.async.mbarrier.arrive.noinc`, `fence.mbarrier_init.release.cluster`, `fence.proxy.async` (`sm_90+`).
  - [`src/models/mistral5/kernels/streams.cu:116,145`](file:///home/antigravity/basalt-t4/src/models/mistral5/kernels/streams.cu#L116-L145): `cg::this_cluster()` + `__cluster_dims__(kSplit, 1, 1)` (`sm_90+`).
- **Other:** `prompt_products.cpp:121`, `prompt_tp2_helpers.hpp:361`, `vision.cpp:498-544` use `cublasGemmEx(CUDA_R_16BF)`.

### 7.9 `museglimmer` (5 `.cu`, 2 `.cuh`, incl. `vision/kernels.cu`)

- **(C) Unguarded PTX / CUDA / `> 64 KiB` smem (0 `__CUDA_ARCH__` guards in `src/models/museglimmer/`!):**
  - [`src/models/museglimmer/kernels/attn_mma.cu:101,106-117,316,585`](file:///home/antigravity/basalt-t4/src/models/museglimmer/kernels/attn_mma.cu#L101-L117): `mma.sync.aligned.m16n8k16` (f16), `cp.async.{cg,ca}`/`commit`/`wait`, raw inline `cvt.rn.f16x2.e2m1x2` (`sm_100a`/`sm_120a`), and `static_assert(kMaxSmem <= 99 * 1024)` + unconditional `cudaFuncSetAttribute(..., kMaxSmem)` at line 588.
  - [`src/models/museglimmer/kernels/attn_prompt.cu:43,65-87,271,361-554,595,643`](file:///home/antigravity/basalt-t4/src/models/museglimmer/kernels/attn_prompt.cu#L43-L87): full Hopper/Blackwell warp-specialized TMA attention — `mma.sync.m16n8k16`, `mbarrier.*`, `cp.async.bulk.tensor.{2d,3d}`, `CUtensorMap` / `cuTensorMapEncodeTiled`, `fence.mbarrier_init.release.cluster`, `fence.proxy.async`, and `static_assert(C::smem() <= 99 * 1024)` + opt-in at line 677.
  - [`src/models/museglimmer/kernels/kv_fp4.cuh:49-52`](file:///home/antigravity/basalt-t4/src/models/museglimmer/kernels/kv_fp4.cuh#L49-L52): 4× unguarded inline `cvt.rn.f16x2.e2m1x2` (`sm_100a`/`sm_120a`).
- **Other:** `glue.cu` and `vision/kernels.cu` have zero PTX blockers (just `<cuda_fp8.hpp>` SW decode/encode). `prompt.cpp:342`, `split_blas.cpp:40`, `vision/encoder.cpp:827-867` use `CUDA_R_16BF` cuBLAS.

### 7.10 `qwen4exp` (66 `.cu`, 54 `.cuh`, 19 `.inc` — largest surface)

- **(A) Guarded with valid `sm_75` fallback:**
  - `kernels/kv_disk_prefetch.cu:48-56,245-344` (`>= 900` guard around `m16n8k32`, explicit `< sm_90` `__dp4a` fallback at line 346).
  - `kernels/native_router.cu:363-395` (`>= 900` guard with `#else` fallback).
  - `prefill/moe_fused.cu:170-187,199-349` (`>= 800` guard; host checks `if (d.cc < 80) return d;` at line 373 and falls back to MMQ).
  - `prefill/moe_fused_iq_dev.cuh:47-333`, `moe_fused_iq_native.cuh:30-264`, `moe_fused_iq_v2.cuh:74-449` (`>= 800` guard, runtime `major < 8` check at `moe_fused_iq.cu:124`, though `V2_SMEM_MAX = 99 * 1024` at `moe_fused_iq_v2.cuh:30`).
- **(B) Guarded with `__trap()` (compiles on `sm_75`, traps if called without runtime guard):**
  - `kernels/dense_sk_q8.cu:32-324` (`>= 900`, `#elif __trap()`, host-guarded by `major >= 9` at line 377).
  - `kernels/dense_tc_dot.cuh:49-349`, `dense_tc_pair.cuh:38-280`, `dense_tc_ring.cuh:21-436`, `dense_tc_wide.cuh:24-293` (`>= 900`, `#elif __trap()`).
  - `kernels/i8p_head.cu:276-459,471-578` (`>= 900`, `#else`).
  - `kernels/qsa_mid.cu:16-143` (`>= 900`, `#elif __trap()`) — **note:** `launch_half` at line 176 unconditionally calls `opt_in_check(cudaFuncSetAttribute(..., 99 * 1024))` which calls `std::abort()` on `sm_75`!
  - `kernels/qsa_select_cluster.cuh:50-126,140-165` (`>= 900` gate via `SEL_CLUSTER`, including `fence.mbarrier_init.release.cluster;` at line 160 inside `#if SEL_CLUSTER`), host-gated by `major >= 9` at `qsa_select_entry.cuh:289` (**Cat B only**).
  - `kernels/mid_chain.cu:125-158,169-713` (`>= 900` guard on main body, **but** lines 46–48 `cp.async.ca`/`wait_all` and line 117 `cp.async.bulk` sit *outside* line 125 → see **(C)**!).
- **(C) Unguarded PTX / CUDA / `> 64 KiB` smem:**
  - `kernels/attn_chain_bound.cuh:18` (`mbarrier.try_wait`) & `kernels/attn_chain_kernel.cuh:15,90,103,143` (`SMEM_MAX = 101376`, `fence.proxy.async`, `cp.async.bulk.prefetch.L2`, `cp.async.bulk`).
  - `kernels/dense_sk.cu:156,171-178,410,416` (`mma.sync.m16n8k32`, `cp.async`, `99 * 1024` opt-in).
  - `kernels/dense_tc.cu:116,141,172,189,208,355` (`99 * 1024` opt-in + `opt_in_check` abort!).
  - `kernels/fused_gr_body.inc:373-377` (`cp.async.cg`, `commit_group`, `wait_group`).
  - `kernels/hc8_gr.cu:100,180,195` (`__cluster_dims__`, `cg::this_cluster()`, `map_shared_rank`).
  - `kernels/hc_fp8_mix.cu` + `hc_fp8_mix_encoded.cuh` + `hc_fp8_mix_up.cuh` + `hc_fp8_mix_io.cuh` (TMA `fp8_tma`, `cta_mbarrier_*`, `cp_async_zfill`, `fp8_tma/fp8_gemm.cuh`).
  - `kernels/hc_fused.cu` + `hc_fused_common.cuh:39` (`SMEM = 98 * 1024`) + `hc_fused_i8.cuh:199,263` (`m16n8k16` f16, `m16n8k32` s8) + `hc_fused_kernel.cuh:119` (`fence.proxy.async`) + `hc_fused_prims.cuh:19-62` (`mbarrier`, `fence.mbarrier_init.release.cluster`, `cp.async.bulk*`, `tma_{2,3,4}d`) + `hc_fused_wide.cuh:102,228` (`m16n8k32`) + `hc_fused_wide_hc8.cuh` (uses `mbar_expect_tx`).
  - `kernels/i8p_head.cu:65-92` (`mbarrier`, `fence.proxy.async`, `cp.async.bulk`, `m16n8k32` helper defs outside `>= 900` guard — verify with `nvcc`).
  - `kernels/mid_chain.cu:46,48,117` (`cp.async.ca`, `cp.async.wait_all`, `cp.async.bulk` helper defs outside `>= 900` guard).
  - `kernels/q80_vhead.cu:247` (`mma.sync.m16n8k32` — **also in `BASALT_PEER_ARCH_FLAGS`!**).
  - `kernels/qsa_dec_attn_body_chunk.inc:49-55`, `qsa_dec_attn_body_draft.inc:29-34`, `qsa_dec_attn_body_verify.inc:450` (`cp.async`, `m16n8k16` f16).
  - `kernels/qsa_prompt_attn_body.inc:17`, `qsa_prompt_attn_body_warp.inc:80-92` (`cp.async`, `m16n8k16` f16).
  - `kernels/qsa_prompt_union_common.cuh:79-94,109` (`cp.async`, `m16n8k16` f16); `qsa_prompt_union_split_d.cuh:38` & `qsa_prompt_union_nvfp4.cuh:30` assert `<= 50176` (fits 1 CTA/SM on T4, **not** 2 CTAs/SM as comment assumes for `sm_120`).
  - `kernels/qsa_select_scores.cuh:159,298` (TF32 `m16n8k8` + BF16 `m16n8k16`), `qsa_select_seg.cuh:43-47` (`cp.async`), `qsa_stream.cuh:77` (BF16 `m16n8k16`).
  - `kernels/verify_kernels_gdn.cuh:487` (`cp.async.bulk.prefetch.L2.global`).
  - `prefill/gemm.cu:64,75,80,121-135` (`cp.async`, f16 & bf16 `m16n8k16`, plus `CUDA_R_16BF` cuBLAS at lines 501, 551, 649).
  - `prefill/kernels_body_hc.inc:76-86,150,231,237,295` (`cp.async`, bf16 `m16n8k16`, s8 `m16n8k32`, `e4m3` `m16n8k32`).
- **Note on `qsa_select_entry.cuh:256,334`, `native_moe.cu:283`, `qsa_prompt_union.cu:209`:** `cudaLaunchAttributeClusterDimension` / `cudaLaunchAttributeProgrammaticStreamSerialization` compile as CUDA Runtime 12/13 API structs and are runtime-gated (`major >= 9` / `pdl_kernel_ok`).

### 7.11 `src/vision/` (2 `.cu`, 3 `.cuh` — shared vision encoder)

- **(C) Unguarded PTX:**
  - [`src/vision/attention.cuh:15`](file:///home/antigravity/basalt-t4/src/vision/attention.cuh#L15): unguarded `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`sm_80+`).
  - [`src/vision/attention.cuh:35,37,87,108`](file:///home/antigravity/basalt-t4/src/vision/attention.cuh#L35-L108): unguarded `cp.async.cg.shared.global`, `commit_group`, `wait_group 0` (`sm_80+`).
- **Other:** `src/vision/encoder_cuda.cu:262` calls `cublasGemmEx(..., CUDA_R_16BF, ...)` (no native BF16 TC on `sm_75`). `ldmatrix` at `attention.cuh:102,158,167` is supported on `sm_75`. Not required for text-only `Gemma-4-12B`.

---

## 8. Summary Matrix (All 11 Architectures + Shared `src/dense/` & `src/vision/`)

| Area / Arch | Type | `.cu`/`.cuh` | `(A)` Guarded OK | `(B)` Trap / Empty / Opt-in Risk | `(C)` Unguarded Files | T4 Bring-Up Priority |
| --- | --- | ---: | --- | --- | --- | --- |
| **`gemma4`** | Dense (12B/31B) + MoE (26B) | 4 | — | — | **1** (`attn_mma.cu`: `cp.async`, `m16n8k16`, `HD=512` >64 KiB) | **P0 — First Target (`Gemma-4-12B`)** |
| **`qwen35`** | Dense (27B) | 0 | — | — | 0 in dir (blocked by shared `prefill_fp4`/`prefill_fp8`/`window_gemm`) | P1 (borderline 14 GiB w/o drafter) |
| **`qwen35moe`** | MoE (35B, deprecated) | 0 | — | — | 0 in dir (blocked by shared libs + 21.1 GiB > 16 GB) | Out of scope (16 GB) |
| **`glm5next`** | MoE (GLM-5.3-Flash) | 10 | — | — | **0** in dir (depends on `mmq`, `mqa_chunk.cuh`) | P2 (untested; needs large RAM) |
| **`ernie55`** | MoE (ERNIE-5.5-Flash) | 20 | **7 files** | 1 runtime gate (`peer_major < 12`) | **0** PTX (uses `CUDA_R_16BF` cuBLAS) | P2 (untested; huge 108–155 GiB pack) |
| **`hy4flash`** | MoE (Hy4/Hy4.1-flash) | 6 | 1 (`ops.cu`) | 1 runtime gate (`peer_major < 12`) | **1** (`indexer.cu`) | P3 (untested; huge pack) |
| **`deepseek41`** | MoE (DeepSeek-V4.1-Flash) | 22 | — | 1 (`attn_index_batch.cuh:135` empty) | **6** (`attn_index_batch.cuh`, `attn_index_score.cuh`, `attn_index_window.cuh`, `mqa_tc_helpers.cuh`, `dspark_moe.cu`, `prefill_attn.cu`) | P3 (untested; 260–428 GB pack) |
| **`museglimmer`** | Dense (30B) | 7 | — | — | **3** (`attn_mma.cu`, `attn_prompt.cu`, `kv_fp4.cuh`) | P2 (STQ 2.0–3.0 bpw fits VRAM, heavy TMA/FP4 port) |
| **`inkling2`** | MoE (Inkling-2-Mini) | 26 | — | — | **10** (`attn_common.cuh`, `attn_mma.cuh`, `attn_mma_split.cuh`, `attn_prompt.cu`, `attn_split.cuh`, `attn_window.cuh`, `dspark_batch.cuh`, `glue.cu`, `ops.cu`, `prompt_ops.cu`) | P3 (untested; 19.6 GB) |
| **`mistral5`** | MoE (Mistral-5-Nano) | 27 | 1 (`sdsa.cu`) + partial `sdsa_attend_tc.cuh` | 1 (`gdp_scan_tc.cu:659` runtime gate) | **9** (`bench_mma_peak.cu`, `gdp_scan.cuh`, `gdp_scan_tc.cu`, `prefill_tp2_ops.cu`, `sdsa_attend.cuh`, `sdsa_attend_tc.cuh`, `sdsa_panels.cuh`, `sdsa_scores.cuh`, `streams.cu`) | P3 (untested; 55 GiB) |
| **`qwen4exp`** | MoE (Qwen4-35B-A3B, FN) | 120 | 6 (`kv_disk_prefetch.cu`, `native_router.cu`, `moe_fused.cu`, `moe_fused_iq_{dev,native,v2}.cuh`) | 9 (`dense_sk_q8.cu`, `dense_tc_{dot,pair,ring,wide}.cuh`, `qsa_select_cluster.cuh`, `i8p_head.cu`*, `qsa_mid.cu`*, `mid_chain.cu`*) | **30** (+3 B/C files marked `*`; see §7.10) | P2/P3 (untested; massive refactor) |
| **`src/vision/`** | Shared ViT | 5 | — | — | **1** (`attention.cuh`; plus `CUDA_R_16BF` in `encoder_cuda.cu`) | P2 (not needed for `Gemma-4-12B`) |

*\*`qwen4exp` files `i8p_head.cu`, `qsa_mid.cu`, and `mid_chain.cu` guard their main kernel body (`>= 900` with `#elif __trap()`), but also contain unguarded helper lines or unconditional `99 KiB` `opt_in_check` calls (`qsa_mid.cu:176`). `qsa_select_cluster.cuh` is Cat B only (line 160 sits inside `#if SEL_CLUSTER` opened at line 140).*

---

## 9. Actionable Blockers to Unlock First Real T4 Inference (`Gemma-4-12B`)

1. **Port `src/models/gemma4/kernels/attn_mma.cu`** for `sm_75`:
   - Route `cp16` / `cp_commit` / `cp_wait_all` (lines 101–105) through synchronous copies (`turing_copy.cuh` / `ptx_async.cuh`).
   - Route `mma16816` (line 97) through `turing_mma.cuh` (2× `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`).
   - Add `sm_75` tile/staging reduction so `HD=512` full-attention prompt and decode kernels stay **`<= 64 KiB`** (currently 68.5–90.8 KiB!), and check the return value of `cudaFuncSetAttribute` at line 676.
2. **Add `sm_75` FP8 GEMM paths** in shared libraries required by `Gemma-4-12B`:
   - `prefill_fp8` (`src/prefill/fp8_gemm.cu`) — software E4M3→FP16 decode + `m16n8k8` Tensor Cores or `cublasGemmEx(CUDA_R_16F)`.
   - `window_gemm` (`src/kernels/cuda/window_gemm_f8.cu`) — software E4M3→FP16 decode for decode windows.
3. **Fix core/shared `sm_75` blockers** flagged in `docs/audit-core-kernels.md` and `docs/t4-nvcc-errors.md` (especially `include/basalt/kernels/*`, `src/kernels/cuda/*`, and `src/program/gpu_select.cpp:371-372` for `-DPEER_TURING=ON`).
4. **Optional (if deploying on CUDA 12.x hosts):** relax `cmake/requirements.cmake:99-102` for Turing builds while keeping CUDA 13.0.2+ default for Blackwell.
5. **Re-check `src/models/{ernie55,hy4flash}/stq_peer_prefill.cpp` (`peer_major < 12`):** replace hardcoded `peer_major < 12` checks with `cuda_cc_peer_compiled` / capability checks once peer kernels compile for `sm_75`. *(Note: `src/core/peer_experts_run.cpp:39-45` `tile_layer()` returning `false` for `major < 12` only disables the Blackwell tile-product fast path and falls back to the `q8_1`/grouped peer path.)*
6. **Hardware validation gate:** Once built cleanly with `-DCMAKE_CUDA_ARCHITECTURES=75 -DBASALT_MODELS=gemma4`, verify zero forbidden PTX via `cuobjdump --dump-ptx`, then run `Gemma-4-12B-it-F8.basalt --spec 0` on a physical 16 GB Tesla T4 and check greedy token parity against a BF16/FP32 reference before touching any MoE model.
