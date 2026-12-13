// src/models/ernie55/kernels/mla_dsa_topk.cuh - the multi-block radix top-k of mla_dsa.cu for the decode windows:
// init, histogram, bin pick, count, prefix and emit.
#pragma once

#include "mla_dsa_common.cuh"
#include "mla_dsa_indexer.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::ernie55 {
namespace {

// ---- Multi-block warp-aggregated radix Top-K for decode windows (saturates all SMs, CUDA-graph & PDL safe) ----

constexpr int kSelMultiBlocks = 64;
constexpr int kSelMultiThreads = 256;

struct DsaSelectState {
    uint32_t prefix;
    uint32_t mask;
    int32_t gt_count;
    int32_t done;   // 0: searching, 1: exact cut found, 2: fast path (older_n <= top_k) already emitted
    int32_t older_n;
    int32_t keep_k;
    int32_t swa_n;
    int32_t seq_len;
    uint32_t hist[2048];
    int32_t blk_gt[kSelMultiBlocks];
    int32_t blk_eq[kSelMultiBlocks];
    int32_t blk_gt_off[kSelMultiBlocks];
    int32_t blk_eq_off[kSelMultiBlocks];
};

constexpr size_t kDsaSelStateStride = (sizeof(DsaSelectState) + 255u) & ~size_t(255u);

__device__ __forceinline__ DsaSelectState* sel_state_at(void* ws, int t) {
    return reinterpret_cast<DsaSelectState*>(static_cast<uint8_t*>(ws) + (size_t) t * kDsaSelStateStride);
}

__device__ __forceinline__ void sel_block_range(int older_n, int b, int& lo, int& hi) {
    const int chunk = (((older_n + kSelMultiBlocks - 1) / kSelMultiBlocks) + 3) & ~3;
    lo = min(older_n, b * chunk);
    hi = min(older_n, lo + chunk);
}

__global__ void __launch_bounds__(kSelMultiThreads) dsa_sel_init_kernel(
    const int32_t* __restrict__ pos, int top_k, int win_size, int32_t* __restrict__ out_idx, void* __restrict__ ws) {
    bk::pdl_wait();
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    DsaSelectState* st = sel_state_at(ws, t);
    const int p = pos[t];
    const int seq_len = p + 1;
    const int older_n = seq_len > win_size ? (seq_len - win_size) : 0;
    const int swa_n = seq_len < win_size ? seq_len : win_size;
    const int keep_k = older_n < top_k ? older_n : top_k;
    if (tid == 0) {
        st->prefix = 0u;
        st->mask = 0u;
        st->gt_count = 0;
        st->done = (older_n <= top_k) ? 2 : 0;
        st->older_n = older_n;
        st->keep_k = keep_k;
        st->swa_n = swa_n;
        st->seq_len = seq_len;
    }
    if (older_n <= top_k) {
        const int width = top_k + win_size;
        int32_t* dst = out_idx + (size_t) t * width;
        for (int i = tid; i < width; i += kSelMultiThreads) dst[i] = i < seq_len ? i : -1;
        return;
    }
    for (int i = tid; i < 2048; i += kSelMultiThreads) st->hist[i] = 0u;
}

template <int kShift, int kBins>
__global__ void __launch_bounds__(kSelMultiThreads) dsa_sel_hist_pass_kernel(
    const float* __restrict__ scores_buf, int scores_stride, void* __restrict__ ws) {
    bk::pdl_wait();
    const int t = blockIdx.y;
    DsaSelectState* st = sel_state_at(ws, t);
    if (st->done != 0) return;

    const int older_n = st->older_n;
    int lo, hi;
    sel_block_range(older_n, (int) blockIdx.x, lo, hi);
    if (lo >= hi) return;

    __shared__ uint32_t s_hist[kBins];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    for (int i = tid; i < kBins; i += kSelMultiThreads) s_hist[i] = 0u;
    __syncthreads();

    const uint32_t cur_prefix = st->prefix;
    const uint32_t cur_mask = st->mask;
    const uint32_t bin_mask = (uint32_t) (kBins - 1);
    const float* sc_row = scores_buf + (size_t) t * scores_stride;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u) && ((lo & 3) == 0);
    const int n4 = aligned4 ? ((hi - lo) >> 2) : 0;
    const int tail0 = lo + (n4 << 2);

    auto hist_add = [&](int bin) {
        const unsigned same = __match_any_sync(0xffffffffu, bin);
        if (bin >= 0 && lane == (__ffs(same) - 1)) atomicAdd(&s_hist[bin], (uint32_t) __popc(same));
    };

    if (n4 > 0) {
        const float4* sc4 = reinterpret_cast<const float4*>(sc_row + lo);
        for (int base = 0; base < n4; base += kSelMultiThreads) {
            const int idx4 = base + tid;
            const bool ok = idx4 < n4;
            const float4 v = ok ? sc4[idx4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int bin = -1;
                if (ok) {
                    const uint32_t key = fp32_to_ordered(vals[q]);
                    if ((key & cur_mask) == cur_prefix) bin = (int) ((key >> kShift) & bin_mask);
                }
                hist_add(bin);
            }
        }
    }
    for (int base = tail0; base < hi; base += kSelMultiThreads) {
        const int j = base + tid;
        int bin = -1;
        if (j < hi) {
            const uint32_t key = fp32_to_ordered(sc_row[j]);
            if ((key & cur_mask) == cur_prefix) bin = (int) ((key >> kShift) & bin_mask);
        }
        hist_add(bin);
    }
    __syncthreads();

    for (int i = tid; i < kBins; i += kSelMultiThreads) {
        const uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&st->hist[i], c);
    }
}

template <int kShift, int kBins, bool kZeroNext>
__global__ void __launch_bounds__(kSelMultiThreads) dsa_sel_pick_bin_kernel(void* __restrict__ ws) {
    bk::pdl_wait();
    const int t = blockIdx.y;
    DsaSelectState* st = sel_state_at(ws, t);
    if (st->done != 0) return;

    const int tid = threadIdx.x;
    if (tid < 32) {
        const int lane = tid;
        const int per = kBins / 32;
        const int top = kBins - 1 - lane * per;
        int s = 0;
        for (int j = 0; j < per; ++j) s += (int) st->hist[top - j];
        int incl = s;
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, incl, o);
            if (lane >= o) incl += v;
        }
        const int need = st->keep_k - st->gt_count;
        const unsigned hit = __ballot_sync(0xffffffffu, incl >= need);
        const int first = hit ? (__ffs(hit) - 1) : 31;
        if (lane == first) {
            int c = incl - s;
            int b = top;
            while (b > top - per + 1 && c + (int) st->hist[b] < need) {
                c += (int) st->hist[b];
                --b;
            }
            const int bin_cnt = (int) st->hist[b];
            st->gt_count += c;
            st->prefix |= ((uint32_t) b << kShift);
            st->mask |= ((uint32_t) (kBins - 1) << kShift);
            if (st->gt_count + bin_cnt == st->keep_k) st->done = 1;
        }
    }
    if constexpr (kZeroNext) {
        __syncthreads();
        if (st->done == 0) {
            for (int i = tid; i < 2048; i += kSelMultiThreads) st->hist[i] = 0u;
        }
    }
}

__global__ void __launch_bounds__(kSelMultiThreads) dsa_sel_count_kernel(
    const float* __restrict__ scores_buf, int scores_stride, void* __restrict__ ws) {
    bk::pdl_wait();
    const int t = blockIdx.y;
    DsaSelectState* st = sel_state_at(ws, t);
    if (st->done == 2) return;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int older_n = st->older_n;
    int lo, hi;
    sel_block_range(older_n, b, lo, hi);
    if (lo >= hi) {
        if (tid == 0) {
            st->blk_gt[b] = 0;
            st->blk_eq[b] = 0;
        }
        return;
    }

    const uint32_t prefix = st->prefix;
    const uint32_t prefix_hi = prefix | ~st->mask;
    const float* sc_row = scores_buf + (size_t) t * scores_stride;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u) && ((lo & 3) == 0);
    const int n4 = aligned4 ? ((hi - lo) >> 2) : 0;
    const int tail0 = lo + (n4 << 2);

    int gt = 0, eq = 0;
    if (n4 > 0) {
        const float4* sc4 = reinterpret_cast<const float4*>(sc_row + lo);
        for (int idx4 = tid; idx4 < n4; idx4 += kSelMultiThreads) {
            const float4 v = sc4[idx4];
            const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t key = fp32_to_ordered(vals[q]);
                if (key > prefix_hi) ++gt;
                else if (key >= prefix) ++eq;
            }
        }
    }
    for (int j = tail0 + tid; j < hi; j += kSelMultiThreads) {
        const uint32_t key = fp32_to_ordered(sc_row[j]);
        if (key > prefix_hi) ++gt;
        else if (key >= prefix) ++eq;
    }

    // Reduce gt and eq across the 8 warps.
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    __shared__ int s_gt[8];
    __shared__ int s_eq[8];
    if ((tid & 31) == 0) {
        s_gt[tid >> 5] = gt;
        s_eq[tid >> 5] = eq;
    }
    __syncthreads();
    if (tid == 0) {
        int tg = 0, te = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tg += s_gt[w];
            te += s_eq[w];
        }
        st->blk_gt[b] = tg;
        st->blk_eq[b] = te;
    }
}

__global__ void __launch_bounds__(64) dsa_sel_prefix_kernel(void* __restrict__ ws) {
    bk::pdl_wait();
    const int t = blockIdx.y;
    DsaSelectState* st = sel_state_at(ws, t);
    if (st->done == 2) return;
    if (threadIdx.x == 0) {
        int gp = 0;
        for (int b = 0; b < kSelMultiBlocks; ++b) {
            st->blk_gt_off[b] = gp;
            gp += st->blk_gt[b];
        }
        int ep = gp;
        for (int b = 0; b < kSelMultiBlocks; ++b) {
            st->blk_eq_off[b] = ep;
            ep += st->blk_eq[b];
        }
    }
}

__global__ void __launch_bounds__(kSelMultiThreads) dsa_sel_emit_kernel(
    const float* __restrict__ scores_buf, int scores_stride, int top_k, int win_size, int32_t* __restrict__ out_idx,
    void* __restrict__ ws) {
    bk::pdl_wait();
    const int t = blockIdx.y;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    DsaSelectState* st = sel_state_at(ws, t);
    if (st->done == 2) return;

    const int width = top_k + win_size;
    int32_t* dst = out_idx + (size_t) t * width;
    const int keep_k = st->keep_k;

    if (b == 0) {
        const int swa_n = st->swa_n;
        const int seq_len = st->seq_len;
        for (int i = tid; i < width - keep_k; i += kSelMultiThreads) {
            dst[keep_k + i] = i < swa_n ? (seq_len - swa_n + i) : -1;
        }
    }

    const int my_gt = st->blk_gt[b];
    const int my_eq = st->blk_eq[b];
    const int eq_off0 = st->blk_eq_off[b];
    if (my_gt == 0 && (my_eq == 0 || eq_off0 >= keep_k)) return;

    int lo, hi;
    sel_block_range(st->older_n, b, lo, hi);
    if (lo >= hi) return;

    const uint32_t prefix = st->prefix;
    const uint32_t prefix_hi = prefix | ~st->mask;
    const float* sc_row = scores_buf + (size_t) t * scores_stride;

    __shared__ int s_warp_gt[8];
    __shared__ int s_warp_eq[8];
    __shared__ int s_gt_pos;
    __shared__ int s_eq_pos;
    if (tid == 0) {
        s_gt_pos = st->blk_gt_off[b];
        s_eq_pos = eq_off0;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_lt = (1u << lane) - 1u;
    for (int base = lo; base < hi; base += kSelMultiThreads) {
        const int j = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (j < hi) {
            const uint32_t key = fp32_to_ordered(sc_row[j]);
            is_gt = key > prefix_hi;
            is_eq = !is_gt && (key >= prefix);
        }
        const uint32_t gt_mask = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) {
            s_warp_gt[warp] = __popc(gt_mask);
            s_warp_eq[warp] = __popc(eq_mask);
        }
        __syncthreads();
        if (tid == 0) {
            int gp = s_gt_pos;
            int ep = s_eq_pos;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int gc = s_warp_gt[w];
                const int ec = s_warp_eq[w];
                s_warp_gt[w] = gp;
                s_warp_eq[w] = ep;
                gp += gc;
                ep += ec;
            }
            s_gt_pos = gp;
            s_eq_pos = ep;
        }
        __syncthreads();
        if (is_gt) {
            const int slot = s_warp_gt[warp] + __popc(gt_mask & lane_lt);
            if (slot < keep_k) dst[slot] = j;
        } else if (is_eq) {
            const int slot = s_warp_eq[warp] + __popc(eq_mask & lane_lt);
            if (slot < keep_k) dst[slot] = j;
        }
        __syncthreads();
    }
}

}  // namespace
}  // namespace basalt::models::ernie55
