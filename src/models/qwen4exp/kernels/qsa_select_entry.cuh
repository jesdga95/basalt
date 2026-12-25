// src/models/qwen4exp/kernels/qsa_select_entry.cuh - the entry points of qsa_select.cu's scorers and top-k: the
// reference, tensor-core, BF16, segmented and cluster launches and the device checks behind them.
#pragma once

#include "qsa_select_cluster.cuh"
#include "qsa_select_common.cuh"
#include "qsa_select_scores.cuh"
#include "qsa_select_seg.cuh"
#include "qsa_select_topk.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "smem_opt_in.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>

namespace basalt::kernels {

namespace {
int score_grid_ctas() {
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
    return gx;
}
}  // namespace

void qsa_block_scores(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                      bool skip_identity) {
    if (nq <= 0) return;
    if (s.idx_dim == 256) {   // Qwen4-MoE's indexer head: the wide kernel (qsa_select_wide.cu)
        qsa_block_scores_wide(pooled, pooled_stride, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks);
        return;
    }
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 || pooled_stride < IDX_DIM) {
        basalt::log::error("basalt", "qsa_block_scores: unsupported indexer geometry or pooled row stride");
        core::end_engine(1);
    }
    // Captured decode has no host count of live blocks. Keep the grid bounded at every solo width and
    // up to 64-query wide decode windows, reading the extent from steps on device. A grid sized for
    // max_blocks would launch work for unused KV. The prompt path still has its own active bound.
    if (active_blocks <= 0 && (nq <= kVerifySegMaxT || (skip_identity && nq <= 64))) {
        const dim3 g((unsigned) score_grid_ctas());
        const auto go = [&](auto kernel, dim3 grid) {
            launch_pdl(kernel, grid, dim3(SCORE_WARPS * 32), 0, (cudaStream_t) stream, pooled, pooled_stride, dead, q_idx, steps,
                       (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        };
        if (nq == 1) go(block_scores_rg_kernel<1, 0>, g);
        else if (nq <= 2) go(block_scores_rg_kernel<2, 0>, g);
        else if (nq <= 4) go(block_scores_rg_kernel<4, 0>, g);
        else {   // rows of four queries side by side, the grid's CTAs split between them, reading the same key rows: each
                 // lane keeps four rows in flight
            const unsigned rows = (unsigned) ((nq + 3) / 4);
            go(block_scores_rg_kernel<4, 4>, dim3(g.x / rows > 0 ? g.x / rows : 1u, rows));
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores rg: %s", cudaGetErrorString(e)); core::end_engine(1); }
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
    block_scores_kernel<<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, pooled_stride, dead, q_idx, steps, max_blocks,
                                                                              scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores: %s", cudaGetErrorString(e)); core::end_engine(1); }
}

void qsa_block_scores_seg(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                          const QsaShapes& s, float* scores, void* stream, bool skip_identity) {
    if (nq <= 0) return;
    if (s.idx_dim == 256) {
        qsa_block_scores_seg_wide(t, q_idx, steps, nq, max_blocks, s, scores, stream);
        return;
    }
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * 16 || t.n_rows < nq ||
        (reinterpret_cast<uintptr_t>(q_idx) & 15u) != 0) {
        basalt::log::error("basalt", "qsa_block_scores_seg: unsupported indexer geometry, row count or alignment");
        core::end_engine(1);
    }
    if (max_blocks <= 0) return;
    const unsigned gx = (unsigned) score_grid_ctas();
    for (int64_t off = 0; off < nq; off += kSegPlanMax) {
        QsaSegTable sub = t;
        sub.rows = t.rows + off;
        sub.n_rows = t.n_rows - (int) off;
        const int chunk = (int) (nq - off < kSegPlanMax ? nq - off : kSegPlanMax);
        launch_pdl(block_scores_seg_kernel, dim3(gx), dim3(SEG_WARPS * 32), 0, (cudaStream_t) stream, sub,
                   q_idx + (size_t) off * IDX_HEADS * IDX_DIM, steps + (size_t) off * kStepCount, chunk, max_blocks,
                   scores + (size_t) off * max_blocks, skip_identity ? 1 : 0);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_seg: %s", cudaGetErrorString(e)); core::end_engine(1); }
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
            const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
            if (cudaFuncSetAttribute(block_scores_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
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
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
    if (!tc_device_ok()) return false;
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t per = (int64_t) TC_NB * TC_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TC_QT - 1) / TC_QT));
    block_scores_tc_kernel<<<grid, 128, bytes, (cudaStream_t) stream>>>(pooled, pooled_stride, q_idx, steps, nq, max_blocks, reach,
                                                                         scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_tc: %s", cudaGetErrorString(e)); core::end_engine(1); }
    return true;
}

bool qsa_block_scores_bf16_ready(const QsaShapes& s) {
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || !tc_device_ok()) return false;
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(block_scores_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

bool qsa_block_scores_bf16(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * BF_QT) return false;
    if (!tc_device_ok()) return false;
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(block_scores_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) !=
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
    block_scores_bf16_kernel<<<dim3((unsigned) stripes, (unsigned) tiles), 256, BF_SMEM, (cudaStream_t) stream>>>(
        pooled, pooled_stride, q_idx, steps, nq, max_blocks, reach, scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        const auto& p = core::progress();
        basalt::log::error("basalt", "qsa_block_scores_bf16: %s at %s (%lld), chunk %lld, queries %lld, blocks %lld/%lld",
                           cudaGetErrorString(e), p.where.load(), (long long) p.detail.load(), (long long) p.chunk.load(),
                           (long long) nq, (long long) reach, (long long) max_blocks);
        core::end_engine(1);
    }
    return true;
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        basalt::log::error("basalt", "qsa_block_topk: unsupported geometry or cap");
        core::end_engine(1);
    }
    block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_topk: %s", cudaGetErrorString(e)); core::end_engine(1); }
}

namespace {
struct ClusterCaps {
    int cap8 = 0;
    int cap4 = 0;
    int cap2 = 0;
    int max_cap() const {
        const int m = cap8 > cap4 ? cap8 : cap4;
        return m > cap2 ? m : cap2;
    }
};

enum class ClusterProbe { kOk, kUnsupported, kTransientError };

// Caller must ensure the target device is the current CUDA device.
template <int CL_N>
ClusterProbe query_active_clusters(int& out_cap) {
    out_cap = 0;
    cudaFuncAttributes fa{};
    const auto kern = block_topk_cluster_kernel<CL_N>;
    const cudaError_t ae = cudaFuncGetAttributes(&fa, kern);
    if (ae != cudaSuccess) {
        if (ae == cudaErrorNoKernelImageForDevice || ae == cudaErrorInvalidDeviceFunction) {
            (void) cudaGetLastError();
            return ClusterProbe::kUnsupported;
        }
        return ClusterProbe::kTransientError;
    }
    if (fa.ptxVersion < 90 || fa.binaryVersion < 90) return ClusterProbe::kUnsupported;
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL_N;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(CL_N, 1, 1);
    cfg.blockDim = dim3(CL_T, 1, 1);
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int max_cl = 0;
    const cudaError_t oe = cudaOccupancyMaxActiveClusters(&max_cl, kern, &cfg);
    if (oe != cudaSuccess) {
        if (oe == cudaErrorInvalidClusterSize || oe == cudaErrorNotSupported) {
            (void) cudaGetLastError();
            return ClusterProbe::kUnsupported;
        }
        return ClusterProbe::kTransientError;
    }
    if (max_cl <= 0) return ClusterProbe::kUnsupported;
    out_cap = max_cl > 65535 ? 65535 : max_cl;
    return ClusterProbe::kOk;
}

// Per device (a layer split runs on several): packs state (bits 0..1: 0=uninit, 1=ok, 2=unsupported) and the
// one-wave cluster capacities for CL_N=8, 4, 2 (16 bits each). Needs thread-block clusters (major >= 9) AND code
// compiled for sm_90+ (a build with only older code JIT-compiles PTX whose copy of the kernel is a trap).
// Transient CUDA errors are never permanently cached; definitive results are published once via CAS.
ClusterCaps cluster_caps_for_device(int dev) {
    static std::atomic<uint64_t> packed[64];
    uint64_t v = packed[dev].load(std::memory_order_acquire);
    if ((v & 3ull) == 0ull) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return {};
        int c8 = 0, c4 = 0, c2 = 0;
        if (major >= 9) {
            const ClusterProbe p8 = query_active_clusters<8>(c8);
            const ClusterProbe p4 = query_active_clusters<4>(c4);
            const ClusterProbe p2 = query_active_clusters<2>(c2);
            if (p8 == ClusterProbe::kTransientError || p4 == ClusterProbe::kTransientError ||
                p2 == ClusterProbe::kTransientError)
                return {};
        }
        const uint64_t state = (c8 > 0 || c4 > 0 || c2 > 0) ? 1ull : 2ull;
        const uint64_t next = state | ((uint64_t) (uint16_t) c8 << 2) | ((uint64_t) (uint16_t) c4 << 18) |
                              ((uint64_t) (uint16_t) c2 << 34);
        uint64_t expected = 0ull;
        if (packed[dev].compare_exchange_strong(expected, next, std::memory_order_release, std::memory_order_acquire))
            v = next;
        else
            v = expected;
    }
    if ((v & 3ull) != 1ull) return {};
    return ClusterCaps{(int) ((v >> 2) & 0xffffu), (int) ((v >> 18) & 0xffffu), (int) ((v >> 34) & 0xffffu)};
}

// Pure reach- and occupancy-aware cluster size selection (0 = no eligible cluster).
int select_cluster_size(int64_t nq, int64_t max_blocks, ClusterCaps cc, int cluster_size, bool one_wave_only) {
    const bool ok8 = cc.cap8 > 0 && max_blocks <= cluster_max_blocks<8>();
    const bool ok4 = cc.cap4 > 0 && max_blocks <= cluster_max_blocks<4>();
    const bool ok2 = cc.cap2 > 0 && max_blocks <= cluster_max_blocks<2>();
    if (cluster_size != 0) {
        if (cluster_size == 8) return ok8 ? 8 : 0;
        if (cluster_size == 4) return ok4 ? 4 : 0;
        if (cluster_size == 2) return ok2 ? 2 : 0;
        return 0;
    }
    if (ok8 && nq <= cc.cap8) return 8;
    if (ok4 && nq <= cc.cap4) return 4;
    if (ok2 && nq <= cc.cap2) return 2;
    if (one_wave_only) return 0;
    return ok2 ? 2 : (ok4 ? 4 : (ok8 ? 8 : 0));
}

template <int CL_N>
bool launch_cluster_size(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         int32_t* ids, void* stream) {
    if (max_blocks > cluster_max_blocks<CL_N>()) return false;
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
    const cudaError_t e = cudaLaunchKernelEx(&cfg, block_topk_cluster_kernel<CL_N>, scores, steps, max_blocks, cap, ids);
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_topk cluster: %s", cudaGetErrorString(e)); core::end_engine(1); }
    return true;
}

bool topk_cluster_launch(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream, int cluster_size, bool one_wave_only) {
    if (nq <= 0) return true;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s) || nq > 65535 || max_blocks <= 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    const ClusterCaps cc = cluster_caps_for_device(dev);
    if (cc.max_cap() == 0) return false;
    const int pick = select_cluster_size(nq, max_blocks, cc, cluster_size, one_wave_only);
    if (pick == 8) return launch_cluster_size<8>(scores, steps, nq, max_blocks, cap, ids, stream);
    if (pick == 4) return launch_cluster_size<4>(scores, steps, nq, max_blocks, cap, ids, stream);
    if (pick == 2) return launch_cluster_size<2>(scores, steps, nq, max_blocks, cap, ids, stream);
    return false;
}
}  // namespace

bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream, int cluster_size) {
    return topk_cluster_launch(scores, steps, nq, max_blocks, cap, s, ids, stream, cluster_size, false);
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    // keys in registers when every query's blocks fit (contexts up to ~135K cells), else the same threads reading
    // them from memory; the same ids
    if (nq <= 0) return;
    // a thread-block cluster of 8, 4 or 2 CTAs per query while the call fits in one active wave on this card; the same ids
    if (topk_cluster_launch(scores, steps, nq, max_blocks, cap, s, ids, stream, 0, true)) return;
    const int64_t reach = max_blocks;
    const int64_t fit = (int64_t) TK_T * TK_PER;
    constexpr int64_t kWideMinBlocks = 4608;   // a prompt batch below ~18K cells is faster on the reference kernel
    if (reach > fit && active_blocks > 0 && active_blocks < kWideMinBlocks) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        basalt::log::error("basalt", "qsa_block_topk: unsupported geometry or cap");
        core::end_engine(1);
    }
    if (reach > fit)   // past the register kernel's reach
        block_topk_wide_kernel<<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    else
    if (reach <= (int64_t) TK_T * TK_PER)
        block_topk_reg_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    else
        block_topk_reg_kernel<TK_PER_MAX><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_topk: %s", cudaGetErrorString(e)); core::end_engine(1); }
}


}  // namespace basalt::kernels
