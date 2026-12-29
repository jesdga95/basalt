// src/models/qwen4exp/kernels/qsa_select_seg.cuh - the block scores of qsa_select.cu over rows of different
// sequences: the seg kernel and the rg kernel.
#pragma once

#include "qsa_select_common.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace basalt::kernels {
namespace {
// The xor butterfly's sums (pairing O = 16, 8, 4, 2, 1) of the C values a lane holds, transposed: while C > 1 the lane
// with bit O set keeps the upper half and sends the lower one, so an exchange moves only what the partner keeps; at C = 1
// it is the plain butterfly. Every partial sum is the butterfly's bit for bit (an add commutes). Of C0 starting values,
// lane l ends with the total of value (l / (32 / C0)) % C0 in x[0].
template <int C, int O>
struct XorTree {
    static __device__ __forceinline__ void run(float* x, int lane) {
        if constexpr (C > 1) {
            const bool up = (lane & O) != 0;
#pragma unroll
            for (int j = 0; j < C / 2; ++j) {
                const float r = __shfl_xor_sync(0xffffffffu, up ? x[j] : x[j + C / 2], O);
                x[j] = (up ? x[j + C / 2] : x[j]) + r;
            }
        } else {
            x[0] += __shfl_xor_sync(0xffffffffu, x[0], O);
        }
        XorTree<(C > 1 ? C / 2 : 1), O / 2>::run(x, lane);
    }
};
template <int C>
struct XorTree<C, 0> {
    static __device__ __forceinline__ void run(float*, int) {}
};

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
#elif defined(__CUDA_ARCH__)
    __trap();
#endif

}
__device__ __forceinline__ void cp_async_commit() { 
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
 }
template <int N>
__device__ __forceinline__ void cp_async_wait() { 
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
 }

// Block scores over rows of different sequences: contiguous rows belonging to one slot (up to MQS queries per
// sub-segment) share one streaming pass over that slot's pooled keys and reduce through XorTree, bit for bit
// block_scores_kernel's scores per (block, query). A 1D grid apportions CTAs across sub-segments by block count.
constexpr int SEG_WARPS = 4;      // 128 threads/CTA: 2 CTAs/SM leaves up to 255 regs/thread for NQ = 8
constexpr int SEG_DEPTH = 4;      // cp.async key rows in flight per lane
constexpr int MQS = 8;            // max queries per slot sub-segment
constexpr int kSegPlanMax = 256;  // matches kQsaSegMaxRows
static_assert(kSegPlanMax >= kQsaSegMaxRows, "seg planner must hold a full batch window");

struct SegRowMeta {
    int32_t slot, nb, id, nkv;
};

template <int NQ>
__device__ __forceinline__ void score_seg_run(const QsaSegSlot& sl, const float* __restrict__ q_idx,
                                              const SegRowMeta* __restrict__ rows, int rq0, int rlen,
                                              int64_t max_blocks, float* __restrict__ out, int local_bx, int local_gx,
                                              float4* __restrict__ ring) {
    constexpr int V = NQ * IDX_HEADS;   // values a lane reduces a block
    constexpr int STEP = 32 / V;        // lanes between consecutive values after the reduction
    int64_t top = -1, low = INT64_MAX;
    for (int qi = 0; qi < rlen; ++qi) {
        const int64_t nb = rows[rq0 + qi].nb;
        if (nb > top) top = nb;
        if (nb >= 0 && nb < low) low = nb;
    }
    const int64_t lim = top < max_blocks - 1 ? top : max_blocks - 1;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t wstride = (int64_t) local_gx * SEG_WARPS;
    int64_t b = (int64_t) local_bx * SEG_WARPS + warp;
    if (b > lim) return;
    float4 qr[NQ][IDX_HEADS];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        const int qc = rq0 + (qi < rlen ? qi : rlen - 1);
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            qr[qi][h] = *reinterpret_cast<const float4*>(q_idx + ((size_t) qc * IDX_HEADS + h) * IDX_DIM + lane * 4);
    }
    const int mine = lane / (4 * STEP);
    const bool writer = lane % (4 * STEP) == 0 && mine < rlen;
    const int64_t my_nbid = writer ? rows[rq0 + mine].nb : -1;
    const bool my_tail = writer && rows[rq0 + mine].nkv % R != 0;
    const float* __restrict__ pooled = sl.pooled;
    const float* __restrict__ dead = sl.dead;
    const int64_t ps = sl.pooled_stride;
    float* __restrict__ out_r = out + (size_t) rq0 * max_blocks;
    const auto score_as = [&](const float4 key, auto tail) {
        float x[V];
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            float4 k4 = key;
            if constexpr (decltype(tail)::value) {
                if (qi < rlen && b == rows[rq0 + qi].nb)
                    k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
            }
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[qi][h];
                x[qi * IDX_HEADS + h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
        }
        XorTree<V, 16>::run(x, lane);
        const float r = x[0] > 0.0f ? x[0] : 0.0f;
        const float g1 = __shfl_down_sync(0xffffffffu, r, STEP), g2 = __shfl_down_sync(0xffffffffu, r, 2 * STEP),
                    g3 = __shfl_down_sync(0xffffffffu, r, 3 * STEP);
        float sc = ((r + g1) + g2) + g3;
        if (writer && b <= my_nbid) {
            if (b == my_nbid && my_tail) sc += 1e9f;
            out_r[(size_t) mine * max_blocks + b] = sc;
        }
    };
    const auto issue = [&](float4* dst, int64_t k) {
        if (k < top && k < max_blocks) cp_async16(dst, pooled + k * ps + lane * 4);
        cp_async_commit();
    };
    float4* my = ring + threadIdx.x;
#pragma unroll
    for (int i = 0; i < SEG_DEPTH; ++i) issue(my + i * SEG_WARPS * 32, b + i * wstride);
    for (int slot = 0; b <= lim; b += wstride, slot = slot + 1 == SEG_DEPTH ? 0 : slot + 1) {
        cp_async_wait<SEG_DEPTH - 1>();
        const float4 cur = b == top ? *reinterpret_cast<const float4*>(dead + lane * 4) : my[slot * SEG_WARPS * 32];
        issue(my + slot * SEG_WARPS * 32, b + SEG_DEPTH * wstride);
        if (b < low || b == top) score_as(cur, std::false_type{});
        else score_as(cur, std::true_type{});
    }
    cp_async_wait<0>();
}

__global__ void __launch_bounds__(SEG_WARPS * 32, 2) block_scores_seg_kernel(QsaSegTable tab,
                                                                             const float* __restrict__ q_idx,
                                                                             const int32_t* __restrict__ steps, int nq,
                                                                             int64_t max_blocks,
                                                                             float* __restrict__ out,
                                                                             int skip_identity) {
    pdl_launch_dependents();
    pdl_wait();
    if (nq <= 0 || max_blocks <= 0) return;
    __shared__ __align__(16) float4 s_ring[SEG_DEPTH * SEG_WARPS * 32];
    __shared__ SegRowMeta s_meta[kSegPlanMax];
    __shared__ int32_t s_slot[kSegPlanMax];
    __shared__ int32_t s_rq0[kSegPlanMax];
    __shared__ int32_t s_rlen[kSegPlanMax];
    __shared__ int64_t s_prefix[kSegPlanMax + 1];
    __shared__ int s_end[kSegPlanMax];
    __shared__ int s_count;
    int active = 0;
    for (int i = threadIdx.x; i < nq; i += blockDim.x) {
        const int slot = tab.rows[i].slot;
        const int32_t* st = steps + (size_t) i * kStepCount;
        const int32_t nb = slot < 0 ? -1 : st[kStepNBid];
        const int32_t nkv = slot < 0 ? 0 : st[kStepNKv];
        const int32_t id = skip_identity && (slot < 0 || nkv <= st[kStepWidth]);
        active |= slot >= 0 && nb >= 0 && !id;
        s_meta[i] = {slot, nb, id, nkv};
    }
    if (!__syncthreads_or(active)) return;
    if (threadIdx.x == 0) {
        s_prefix[0] = 0;
        int m = 0, start = 0;
        int64_t top = -1, total = 0;
        bool all_id = true;
        for (int i = 0; i < nq; ++i) {
            const SegRowMeta cur = s_meta[i];
            if (cur.nb > top) top = cur.nb;
            all_id = all_id && cur.id != 0;
            if (i + 1 < nq && i + 1 - start < MQS && s_meta[i + 1].slot == cur.slot) continue;
            const int64_t reach = top + 1 < max_blocks ? top + 1 : max_blocks;
            if (cur.slot >= 0 && !all_id && reach > 0) {
                s_slot[m] = cur.slot;
                s_rq0[m] = start;
                s_rlen[m] = i + 1 - start;
                total += reach;
                s_prefix[++m] = total;
            }
            start = i + 1;
            top = -1;
            all_id = true;
        }
        s_count = m;
    }
    __syncthreads();
    const int M = s_count;
    if (M == 0) return;
    int first = (int) blockIdx.x, local_bx = 0, local_gx = 1;
    if (M <= (int) gridDim.x) {
        const int rem = (int) gridDim.x - M;
        const int64_t tot = s_prefix[M];
        for (int k = threadIdx.x; k < M; k += blockDim.x)
            s_end[k] = (k == M - 1) ? (int) gridDim.x : (k + 1) + (int) (((int64_t) rem * s_prefix[k + 1]) / tot);
        __syncthreads();
        const int bx = (int) blockIdx.x;
        int lo = 0, hi = M - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_end[mid] <= bx) lo = mid + 1;
            else hi = mid;
        }
        const int start_cta = lo == 0 ? 0 : s_end[lo - 1];
        first = lo;
        local_bx = bx - start_cta;
        local_gx = s_end[lo] - start_cta;
    }
    for (int m = first; m < M; m += (int) gridDim.x) {
        const QsaSegSlot& sl = tab.slots[s_slot[m]];
        const int rq0 = s_rq0[m], rlen = s_rlen[m];
        if (rlen <= 4) score_seg_run<4>(sl, q_idx, s_meta, rq0, rlen, max_blocks, out, local_bx, local_gx, s_ring);
        else score_seg_run<8>(sl, q_idx, s_meta, rq0, rlen, max_blocks, out, local_bx, local_gx, s_ring);
    }
}

// Block scores with the queries in registers (a lane holds its four dims of every head and query), a warp per key
// block: the dot products of all NQ queries go through one transposed butterfly (XorTree) with no branch between the
// queries, so their shuffles overlap. D = 0 loads the next block's key row into registers; D > 0 keeps D rows in flight a
// lane through shared memory (cp.async), for a launch whose CTAs share the SMs' key reads with another CTA row. Per
// (block, query) the sums are block_scores_kernel's bit for bit. CTA row y takes the call's queries [y NQ, y NQ + NQ),
// so a launch of gridDim.y rows scores up to gridDim.y NQ queries.
template <int NQ, int D>
__global__ void __launch_bounds__(SCORE_WARPS * 32, 2) block_scores_rg_kernel(const float* __restrict__ pooled, int64_t ps,
                                                                              const float* __restrict__ dead,
                                                                              const float* __restrict__ q_idx,
                                                                              const int32_t* __restrict__ steps, int nq,
                                                                              int64_t max_blocks, float* __restrict__ out,
                                                                              int skip_identity) {
    constexpr int V = NQ * IDX_HEADS;   // values a lane reduces a block
    constexpr int STEP = 32 / V;        // lanes between consecutive values after the reduction
    __shared__ __align__(16) float4 ring[(D > 0 ? D : 1) * SCORE_WARPS * 32];
    pdl_launch_dependents();
    pdl_wait();
    if (skip_identity) {
        bool all = true;
        for (int q = 0; q < nq; ++q) all = all && steps[q * kStepCount + kStepNKv] <= steps[q * kStepCount + kStepWidth];
        if (all) return;
    }
    {   // this CTA row's queries
        const int q0 = (int) blockIdx.y * NQ;
        if (q0 >= nq) return;
        q_idx += (size_t) q0 * IDX_HEADS * IDX_DIM;
        steps += (size_t) q0 * kStepCount;
        out += (size_t) q0 * max_blocks;
        nq = nq - q0 < NQ ? nq - q0 : NQ;
    }
    int64_t top = 0, low = INT64_MAX;   // the largest and the smallest n_bid
    for (int q = 0; q < nq; ++q) {
        const int64_t nb = steps[q * kStepCount + kStepNBid];
        top = nb > top ? nb : top;
        low = nb < low ? nb : low;
    }
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    const int64_t lim = top < max_blocks - 1 ? top : max_blocks - 1;
    if (b > lim) return;
    float4 qr[NQ][IDX_HEADS];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        const int qc = qi < nq ? qi : nq - 1;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            qr[qi][h] = *reinterpret_cast<const float4*>(q_idx + (qc * IDX_HEADS + h) * IDX_DIM + lane * 4);
    }
    // after the reduction lane mine * 4 STEP holds query mine's head 0: it writes that query's score
    const int mine = lane / (4 * STEP);
    const bool writer = lane % (4 * STEP) == 0 && mine < nq;
    const int64_t my_nbid = writer ? steps[mine * kStepCount + kStepNBid] : -1;
    const bool my_tail = writer && steps[mine * kStepCount + kStepNKv] % R != 0;
    // block b's scores against key row `key`; with `tail` (block `low` on) a query whose n_bid is b reads the dead row
    const auto score_as = [&](const float4 key, auto tail) {
        float x[V];
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            float4 k4 = key;
            if constexpr (decltype(tail)::value) {
                if (qi < nq && b == steps[qi * kStepCount + kStepNBid]) k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
            }
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[qi][h];
                x[qi * IDX_HEADS + h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
        }
        XorTree<V, 16>::run(x, lane);
        const float r = x[0] > 0.0f ? x[0] : 0.0f;
        const float g1 = __shfl_down_sync(0xffffffffu, r, STEP), g2 = __shfl_down_sync(0xffffffffu, r, 2 * STEP),
                    g3 = __shfl_down_sync(0xffffffffu, r, 3 * STEP);
        float sc = ((r + g1) + g2) + g3;
        if (writer && b <= my_nbid) {
            if (b == my_nbid && my_tail) sc += 1e9f;
            out[(size_t) mine * max_blocks + b] = sc;
        }
    };
    const auto score = [&](const float4 key) {
        if (b < low) score_as(key, std::false_type{});
        else score_as(key, std::true_type{});
    };
    if constexpr (D > 0) {
        float4* my = ring + threadIdx.x;   // slot i at my[i * SCORE_WARPS * 32]
#pragma unroll
        for (int i = 0; i < D; ++i) {
            if (b + i * wstride <= lim) cp_async16(my + i * SCORE_WARPS * 32, pooled + (b + i * wstride) * ps + lane * 4);
            cp_async_commit();
        }
        for (int slot = 0; b <= lim; b += wstride, slot = slot + 1 == D ? 0 : slot + 1) {
            cp_async_wait<D - 1>();   // this block's row has landed
            score(my[slot * SCORE_WARPS * 32]);
            // the slot is refilled after the score's store, which waits for the row read from it
            if (b + D * wstride <= lim) cp_async16(my + slot * SCORE_WARPS * 32, pooled + (b + D * wstride) * ps + lane * 4);
            cp_async_commit();
        }
        cp_async_wait<0>();
    } else {
        float4 kp = *reinterpret_cast<const float4*>(pooled + b * ps + lane * 4);
        for (; b <= lim; b += wstride) {
            const float4 cur = kp;
            if (b + wstride <= lim) kp = *reinterpret_cast<const float4*>(pooled + (b + wstride) * ps + lane * 4);
            score(cur);
        }
    }
}

}  // namespace
}  // namespace basalt::kernels
