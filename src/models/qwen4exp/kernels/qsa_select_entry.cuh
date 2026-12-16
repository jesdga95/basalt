// src/models/qwen4exp/kernels/qsa_select_entry.cuh - the entry points of qsa_select.cu's scorers and top-k: the
// reference, tensor-core, BF16, segmented and cluster launches and the device checks behind them.
#pragma once

#include "qsa_select_cluster.cuh"
#include "qsa_select_common.cuh"
#include "qsa_select_scores.cuh"
#include "qsa_select_seg.cuh"
#include "qsa_select_topk.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "smem_opt_in.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace basalt::kernels {

void qsa_block_scores(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                      bool skip_identity, const uint8_t* pooled_fp8) {
    if (nq <= 0) return;
    if (s.idx_dim == 256) {   // Qwen4-MoE's indexer head: the wide kernel (qsa_select_wide.cu)
        qsa_block_scores_wide(pooled, pooled_stride, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks,
                              pooled_fp8);
        return;
    }
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 || pooled_stride < IDX_DIM) {
        basalt::log::error("basalt", "qsa_block_scores: unsupported indexer geometry or pooled row stride");
        std::exit(1);
    }
    // a block past a query's n_bid returns at once: the grid need only reach the batch's largest n_bid (C-1)
    if (nq <= MQ && active_blocks <= 0) {   // no active count: decode (captured or not) and prefill's pooled16
        static std::atomic<int> grid_of[64];   // two CTAs per multiprocessor
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); dev = 0; }
        int gx = grid_of[dev].load(std::memory_order_acquire);
        if (gx == 0) {
            int sms = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            gx = 2 * (sms > 0 ? sms : 64);
            grid_of[dev].store(gx, std::memory_order_release);
        }
        const dim3 g((unsigned) gx);
        const void* pk = pooled_fp8 != nullptr ? (const void*) pooled_fp8 : (const void*) pooled;
        const auto go = [&](auto kernel, dim3 grid) {
            launch_pdl(kernel, grid, dim3(SCORE_WARPS * 32), 0, (cudaStream_t) stream, pk, pooled_stride, dead, q_idx, steps,
                       (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        };
        if (nq == 1) {
            if (pooled_fp8 != nullptr) go(block_scores_rg_kernel<1, 0, true>, g);
            else go(block_scores_rg_kernel<1, 0>, g);
        } else if (nq <= 2) {
            if (pooled_fp8 != nullptr) go(block_scores_rg_kernel<2, 0, true>, g);
            else go(block_scores_rg_kernel<2, 0>, g);
        } else if (nq <= 4) {
            if (pooled_fp8 != nullptr) go(block_scores_rg_kernel<4, 0, true>, g);
            else go(block_scores_rg_kernel<4, 0>, g);
        } else {   // rows of four queries side by side, the grid's CTAs split between them, reading the same key rows: each
                   // lane keeps four rows in flight
            const unsigned rows = (unsigned) ((nq + 3) / 4);
            const dim3 gg(g.x / rows > 0 ? g.x / rows : 1u, rows);
            if (pooled_fp8 != nullptr) go(block_scores_rg_kernel<4, 4, true>, gg);
            else go(block_scores_rg_kernel<4, 4>, gg);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores rg: %s", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
    const void* pk = pooled_fp8 != nullptr ? (const void*) pooled_fp8 : (const void*) pooled;
    if (pooled_fp8 != nullptr)
        block_scores_kernel<true><<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pk, pooled_stride, dead, q_idx,
                                                                                        steps, max_blocks, scores);
    else
        block_scores_kernel<<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pk, pooled_stride, dead, q_idx, steps,
                                                                                  max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores: %s", cudaGetErrorString(e)); std::exit(1); }
}

void qsa_block_scores_seg(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                          const QsaShapes& s, float* scores, void* stream, bool skip_identity, const uint8_t* pooled_fp8) {
    if (nq <= 0) return;
    if (s.idx_dim == 256) {
        qsa_block_scores_seg_wide(t, q_idx, steps, nq, max_blocks, s, scores, stream, pooled_fp8);
        return;
    }
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * MQS || t.n_rows < nq) {
        basalt::log::error("basalt", "qsa_block_scores_seg: unsupported indexer geometry or row count");
        std::exit(1);
    }
    const dim3 grid(256, (unsigned) ((nq + MQS - 1) / MQS));
    if (pooled_fp8 != nullptr)
        launch_pdl(block_scores_seg_kernel<true>, grid, dim3(SCORE_WARPS * 32), 0, (cudaStream_t) stream, t, q_idx, steps,
                   (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
    else
        launch_pdl(block_scores_seg_kernel<false>, grid, dim3(SCORE_WARPS * 32), 0, (cudaStream_t) stream, t, q_idx, steps,
                   (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_seg: %s", cudaGetErrorString(e)); std::exit(1); }
}

namespace {
// This card runs block_scores_tc_kernel: TF32 MMA needs a recent card (an older one keeps the warp kernel), and the
// kernel's shared memory is opted in per device (a layer split runs it on several).
bool tc_device_ok() {
    static std::atomic<int> cc_major[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int major = cc_major[dev].load(std::memory_order_acquire);
    if (major == 0) {
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc_major[dev].store(major, std::memory_order_release);
    }
    if (major < 8) return false;
    static std::atomic<bool> attr[64];
    if (!attr[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!attr[dev].load(std::memory_order_relaxed)) {
            // both instantiations opt in: the FP32 one and the E4M3-pooled one (--indexer-fp8), whichever launches
            const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
            if (cudaFuncSetAttribute(block_scores_tc_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
                    cudaSuccess ||
                cudaFuncSetAttribute(block_scores_tc_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
                    cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            attr[dev].store(true, std::memory_order_release);
        }
    }
    return true;
}
}  // namespace

bool qsa_block_scores_tc(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                         const uint8_t* pooled_fp8) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
    if (!tc_device_ok()) return false;
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t per = (int64_t) TC_NB * TC_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TC_QT - 1) / TC_QT));
    const void* pk = pooled_fp8 != nullptr ? (const void*) pooled_fp8 : (const void*) pooled;
    if (pooled_fp8 != nullptr)
        block_scores_tc_kernel<true><<<grid, 128, bytes, (cudaStream_t) stream>>>(pk, pooled_stride, q_idx, steps, nq,
                                                                                  max_blocks, reach, scores);
    else
        block_scores_tc_kernel<<<grid, 128, bytes, (cudaStream_t) stream>>>(pk, pooled_stride, q_idx, steps, nq,
                                                                            max_blocks, reach, scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_tc: %s", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_block_scores_bf16_ready(const QsaShapes& s) {
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || !tc_device_ok()) return false;
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        // both instantiations opt in: the FP32 one and the E4M3-pooled one (--indexer-fp8), whichever launches
        if (cudaFuncSetAttribute(block_scores_bf16_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) !=
                cudaSuccess ||
            cudaFuncSetAttribute(block_scores_bf16_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) !=
                cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

bool qsa_block_scores_bf16(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                           const uint8_t* pooled_fp8) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * BF_QT) return false;
    if (!tc_device_ok()) return false;
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        // both instantiations opt in: the FP32 one and the E4M3-pooled one (--indexer-fp8), whichever launches
        if (cudaFuncSetAttribute(block_scores_bf16_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) !=
                cudaSuccess ||
            cudaFuncSetAttribute(block_scores_bf16_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) !=
                cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    // stripes of key stages per query tile: about four CTAs an SM over the call (NInfer's worker count)
    const int64_t tiles = (nq + BF_QT - 1) / BF_QT, stages = (reach + BF_NB - 1) / BF_NB;
    int64_t stripes = (4 * (int64_t) sms + tiles - 1) / tiles;
    if (stripes > stages / 8) stripes = stages / 8;   // at least eight stages a CTA: its queries' fragments amortized
    if (stripes < 1) stripes = 1;
    const void* pk = pooled_fp8 != nullptr ? (const void*) pooled_fp8 : (const void*) pooled;
    if (pooled_fp8 != nullptr)
        block_scores_bf16_kernel<true><<<dim3((unsigned) stripes, (unsigned) tiles), 256, BF_SMEM, (cudaStream_t) stream>>>(
            pk, pooled_stride, q_idx, steps, nq, max_blocks, reach, scores);
    else
        block_scores_bf16_kernel<<<dim3((unsigned) stripes, (unsigned) tiles), 256, BF_SMEM, (cudaStream_t) stream>>>(
            pk, pooled_stride, q_idx, steps, nq, max_blocks, reach, scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_bf16: %s", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        basalt::log::error("basalt", "qsa_block_topk: unsupported geometry or cap");
        std::exit(1);
    }
    block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_topk: %s", cudaGetErrorString(e)); std::exit(1); }
}

namespace {
bool topk_cluster_launch(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return true;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s) || nq > 65535 || max_blocks <= 0) return false;
    const int64_t per_cta = (max_blocks + CL_N - 1) / CL_N;
    if (per_cta > 0xffff) return false;   // at most this many blocks can land in a single 16-bit bin
    const auto kern = block_topk_cluster_kernel;
    // Per device (a layer split runs on several): 1 the cluster kernel runs here, 2 it does not. It needs thread-block clusters (the
    // card's) AND code built for it: a build with only older code JIT-compiles their PTX, whose
    // copy of this kernel is a trap - the function's PTX version says which.
    static std::atomic<int> ok[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int okv = ok[dev].load(std::memory_order_acquire);
    if (okv == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool code = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          major >= 9 &&
                          cudaFuncGetAttributes(&fa, kern) == cudaSuccess && fa.ptxVersion >= 90 &&
                          fa.binaryVersion >= 90;
        cudaGetLastError();
        okv = code ? 1 : 2;
        ok[dev].store(okv, std::memory_order_release);
    }
    if (okv != 1) return false;
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL_N;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(CL_N, (unsigned) nq, 1);
    cfg.blockDim = dim3(CL_T, 1, 1);
    cfg.stream = (cudaStream_t) stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (pdl_launch_wanted()) {   // a dependent of the scores kernel
        at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs = 2;
    }
    const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, scores, steps, max_blocks, cap, ids);
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_topk cluster: %s", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
}  // namespace

bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream) {
    return topk_cluster_launch(scores, steps, nq, max_blocks, cap, s, ids, stream);
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    // keys in registers when every query's blocks fit (contexts up to ~135K cells), else the same threads reading
    // them from memory; the same ids
    if (nq <= 0) return;
    // a cluster of CL_N CTAs per query for the calls of a few queries (decode windows); the same ids
    if (nq <= CL_MAXQ && qsa_block_topk_cluster(scores, steps, nq, max_blocks, cap, s, ids, stream)) return;
    const int64_t reach = max_blocks;
    const int64_t fit = (int64_t) TK_T * TK_PER;
    constexpr int64_t kWideMinBlocks = 4608;   // a prompt batch below ~18K cells is faster on the reference kernel
    if (reach > fit && active_blocks > 0 && active_blocks < kWideMinBlocks) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        basalt::log::error("basalt", "qsa_block_topk: unsupported geometry or cap");
        std::exit(1);
    }
    if (reach > fit)   // past the register kernel's reach
        block_topk_wide_kernel<<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    else
    if (reach <= (int64_t) TK_T * TK_PER)
        block_topk_reg_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    else
        block_topk_reg_kernel<TK_PER_MAX><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_topk: %s", cudaGetErrorString(e)); std::exit(1); }
}

// ==== The selection watch (--diag-qsa-watch): see qsa_select.hpp.  The kernel re-reads what the
// scorer and the selection of the same call wrote - the scores row, the step counts, the ids - and derives
// the watched block's rank and the cut from them; it writes nothing but its own mapped pinned rows. ====
namespace {

constexpr int WATCH_ROWS = 32, WATCH_LAYERS = 64, WATCH_SLOTS = WATCH_ROWS * WATCH_LAYERS;

__device__ __forceinline__ float order_key_value(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__global__ void __launch_bounds__(TOPK_T) block_watch_kernel(const float* __restrict__ scores,
                                                             const int32_t* __restrict__ steps,
                                                             const int32_t* __restrict__ ids, int64_t max_blocks,
                                                             int64_t cap, int64_t watch, int64_t layer,
                                                             int64_t slot0, int64_t nrows,
                                                             QsaWatchOut* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    if (qi >= nrows) return;
    const int t = threadIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    const float* sc = scores + qi * max_blocks;
    const int32_t* row_ids = ids + qi * cap;
    __shared__ float s_watch;
    __shared__ unsigned s_cut;
    __shared__ int s_gt, s_eqlo, s_hit, s_nsel;
    if (t == 0) {
        s_watch = 0.0f;
        s_cut = 0xffffffffu;   // the order key of "nothing selected yet"
        s_gt = 0;
        s_eqlo = 0;
        s_hit = 0;
        s_nsel = 0;
    }
    __syncthreads();
    // the watched block's rank among the completed blocks [0, n_bid): its cells are the width-th through
    // width+3rd when 4*rank + ties fit the budget; the spare row n_bid (the tail cells' block) is not a rival
    if (watch >= 0 && watch < n_bid) {
        if (t == 0) s_watch = sc[watch];
        const unsigned wk = order_key(sc[watch]);
        int gt = 0, eqlo = 0;
        for (int64_t b = t; b < n_bid; b += TOPK_T) {
            if (b == watch) continue;
            const unsigned k = order_key(sc[b]);
            if (k > wk) ++gt;
            else if (k == wk) ++eqlo;   // ties go to the lowest index: these rank ahead
        }
        atomicAdd(&s_gt, gt);
        atomicAdd(&s_eqlo, eqlo);
    }
    // the cut and the membership from the selection's own ids: the lowest full-block score among the selected
    // cells' blocks (the tail cells' block n_bid is the spare, never a full block)
    for (int64_t j = t; j < width; j += TOPK_T) {
        const int64_t cell = row_ids[j];
        const int64_t b = cell / R;
        if (b != n_bid) {
            atomicMin(&s_cut, order_key(sc[b]));
            if (b == watch) s_hit = 1;
            if (j == 0 || row_ids[j - 1] / R != b) atomicAdd(&s_nsel, 1);
        }
    }
    __syncthreads();
    if (t != 0) return;
    QsaWatchOut& o = out[slot0 + qi];
    o.watch_score = watch >= 0 && watch < n_bid ? s_watch : __uint_as_float(0x7fffffffu);
    o.cut_score = s_cut == 0xffffffffu ? __int_as_float(0x7f800000) : order_key_value(s_cut);
    o.rank = s_gt;
    o.tied_below = s_eqlo;
    o.sel_blocks = s_nsel;
    o.watch_sel = s_hit;
    o.n_bid = (int32_t) n_bid;
    o.n_kv = (int32_t) n_kv;
    o.width = (int32_t) width;
    o.pos = st[kStepPos];
    o.layer = (int32_t) layer;
    o.row = (int32_t) qi;
}

struct WatchState {
    QsaWatchOut* host = nullptr;   // mapped pinned: the device writes, the host reads after the window's sync
    QsaWatchOut* dev = nullptr;
    int64_t block = -1;
    bool tried = false;            // the allocation attempted once
    bool configured = false;       // qsa_watch_configure ran (a negative block keeps the watch off)
    bool said_refused = false;     // the too-wide window logged its refusal once
    bool verbose = false;          // --diag-qsa-watch-scores: every row, not the last one per layer
};

WatchState& watch_state() {
    static WatchState w;
    return w;
}

}  // namespace

void qsa_watch_configure(int64_t block, bool verbose) {
    WatchState& w = watch_state();
    w.block = block;
    w.verbose = verbose;
    w.configured = true;
}

bool qsa_watch_on() {
    WatchState& w = watch_state();
    if (w.tried) return w.host != nullptr;
    w.tried = true;
    if (!w.configured || w.block < 0) return false;
    if (cudaHostAlloc((void**) &w.host, (size_t) WATCH_SLOTS * sizeof(QsaWatchOut), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &w.dev, w.host, 0) != cudaSuccess) {
        basalt::log::error("basalt qsa watch", "the mapped watch rows failed: %s", cudaGetErrorString(cudaGetLastError()));
        w.host = nullptr;
        return false;
    }
    std::memset(w.host, 0, (size_t) WATCH_SLOTS * sizeof(QsaWatchOut));
    basalt::log::info("basalt qsa watch", "watching block %lld (cell %lld) of every qsa layer, rows %d, verbose %d",
                      (long long) w.block, (long long) (w.block * R), WATCH_ROWS, (int) w.verbose);
    return true;
}

int64_t qsa_watch_block() {
    WatchState& w = watch_state();
    return w.host != nullptr ? w.block : -1;
}

void qsa_block_watch(int64_t layer, int64_t slot0, const float* scores, const int32_t* steps, const int32_t* ids,
                     int64_t nq, int64_t max_blocks, int64_t cap, void* stream) {
    if (!qsa_watch_on() || scores == nullptr || ids == nullptr || nq <= 0 || nq > WATCH_ROWS || layer < 0 ||
        layer >= WATCH_LAYERS || slot0 < 0 || slot0 + nq > WATCH_ROWS)
        return;
    WatchState& w = watch_state();
    if (slot0 < kQsaWatchPrefillSlot && slot0 + nq > kQsaWatchPrefillSlot) {
        // the prompt path's slot sits inside the row file: a window that would reach it goes unwatched, and
        // says so once (the rows are [0, 31) for the decode calls; --spec 32 and the widest batch windows
        // land here)
        if (!w.said_refused) {
            w.said_refused = true;
            basalt::log::info("basalt qsa watch", "a window of %lld rows does not fit the watch's rows [0, %d): its windows go unwatched",
                              (long long) nq, (int) kQsaWatchPrefillSlot);
        }
        return;
    }
    block_watch_kernel<<<(unsigned) nq, TOPK_T, 0, (cudaStream_t) stream>>>(scores, steps, ids, max_blocks, cap,
                                                                            w.block, layer, slot0, nq,
                                                                            w.dev + (std::size_t) layer * WATCH_ROWS);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::log::error("basalt qsa watch", "layer %lld: %s", (long long) layer, cudaGetErrorString(e));
}

void qsa_watch_flush(int rows, const char* tag) {
    static unsigned long long windows = 0;
    static bool prefill_said = false;
    WatchState& w = watch_state();
    if (!qsa_watch_on() || rows <= 0) return;
    ++windows;
    // the prompt path's last-row rows (slot kQsaWatchPrefillSlot of every layer) go out once, at the first
    // decode flush after the prompt: the first window's own rows overwrite only [0, rows)
    if (!prefill_said) {
        prefill_said = true;
        for (int64_t l = 0; l < WATCH_LAYERS; ++l) {
            const QsaWatchOut& o = w.host[(std::size_t) l * WATCH_ROWS + kQsaWatchPrefillSlot];
            if (o.n_kv > 0)
                basalt::log::raw("basalt qsa watch: %s w0 prefill l%lld pos %d/%d rank %d tie %d of %d blocks, "
                                 "width %d cells, score %.6g cut %.6g, sel %d (%d blocks)\n",
                                 tag, (long long) l, o.pos, o.n_kv, o.rank, o.tied_below, o.n_bid, o.width,
                                 (double) o.watch_score, (double) o.cut_score, o.watch_sel, o.sel_blocks);
        }
    }
    for (int64_t l = 0; l < WATCH_LAYERS; ++l) {
        const QsaWatchOut* base = w.host + (std::size_t) l * WATCH_ROWS;
        const int last = rows - 1;   // the call's last row: the position whose forward emits the next token
        for (int r = 0; r < rows; ++r) {
            const QsaWatchOut& o = base[r];
            if (o.n_kv <= 0) break;   // a layer that wrote nothing (not a qsa layer, or a stale row past its call)
            if (!w.verbose && r != last) continue;
            basalt::log::raw("basalt qsa watch: %s w%llu l%lld r%d pos %d/%d rank %d tie %d of %d blocks, "
                             "width %d cells, score %.6g cut %.6g, sel %d (%d blocks)\n",
                             tag, windows, (long long) l, r, o.pos, o.n_kv, o.rank, o.tied_below, o.n_bid,
                             o.width, (double) o.watch_score, (double) o.cut_score, o.watch_sel, o.sel_blocks);
        }
    }
}



}  // namespace basalt::kernels
