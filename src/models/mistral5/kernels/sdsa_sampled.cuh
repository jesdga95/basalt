// src/models/mistral5/kernels/sdsa_sampled.cuh - single-pass sampled-threshold exact FP32 top-k selector.
// Reads a tiny deterministic strided sample of coalesced cache lines to pick a
// conservative 32-bit order_key threshold, streams the row ONCE with unrolled vectorized float4 loads and
// float fast-rejection keeping only candidates > threshold into shared memory, and resolves the exact top-k
// (lower-index tie break, ascending index output) in shared memory with an MSB bucket sort. Zero host sync,
// zero recall loss, seamless exact in-kernel fallback on adversarial distributions (100% bit-exact TOPKHASH).
#pragma once

#include "sdsa_topk.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

constexpr int kSampThreads = 512;      // 16 warps/block -> 2 blocks/SM on SM120 (140 blocks/wave on 70 SMs)
constexpr int kSampMaxCand = 5120;     // 5120 * 8 B = 40 KiB -> ~48.1 KiB total SMEM/block (fits 2 blocks/SM in 100 KiB)
constexpr int kSampMaxTake = 4096;
constexpr int64_t kSampMinKeys = 16384;

struct SampShared {
    uint32_t hist[kTopHistBins];       // 8192 B (also reused for compaction/sorting)
    int32_t wsum[32];                  // 128 B
    uint32_t thr_bin;
    uint32_t need;
    uint32_t eq_total;
    uint32_t n_gt;
    uint32_t n_eq;
    uint32_t cand_key[kSampMaxCand];   // 20480 B (SoA eliminates 64-bit SMEM bank conflicts)
    uint32_t cand_idx[kSampMaxCand];   // 20480 B
};
constexpr size_t kSampSmemBytes = sizeof(SampShared);

__device__ __forceinline__ float samp_inv_order_key(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

__device__ __forceinline__ void samp_find_thr_2048(SampShared& sm, uint32_t want) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    uint32_t v[4], sum = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] = sm.hist[tid * 4 + i]; sum += v[i]; }
    uint32_t w_above = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, w_above, o);
        if (lane + o < 32) w_above += y;
    }
    if (lane == 0) sm.wsum[warp] = (int32_t) w_above;
    __syncthreads();
    if (warp == 0) {
        uint32_t wv = lane < 16 ? (uint32_t) sm.wsum[lane] : 0u;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const uint32_t y = __shfl_down_sync(0xffffffffu, wv, o);
            if (lane + o < 16) wv += y;
        }
        if (lane < 16) sm.wsum[lane] = (int32_t) wv;
    }
    __syncthreads();
    const uint32_t hi_warps = warp < 15 ? (uint32_t) sm.wsum[warp + 1] : 0u;
    uint32_t above = w_above + hi_warps;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t strict = above - v[i];
        if (above >= want && strict < want) {
            sm.thr_bin = (uint32_t) (tid * 4 + i);
            sm.need = want - strict;
            sm.eq_total = v[i];
        }
        above = strict;
    }
    __syncthreads();
}

__device__ __forceinline__ void samp_find_thr_1024(SampShared& sm, uint32_t want) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const uint32_t c0 = sm.hist[tid * 2], c1 = sm.hist[tid * 2 + 1];
    uint32_t pair_above = c0 + c1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, pair_above, o);
        if (lane + o < 32) pair_above += y;
    }
    if (lane == 0) sm.wsum[warp] = (int32_t) pair_above;
    __syncthreads();
    if (warp == 0) {
        uint32_t wv = lane < 16 ? (uint32_t) sm.wsum[lane] : 0u;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const uint32_t y = __shfl_down_sync(0xffffffffu, wv, o);
            if (lane + o < 16) wv += y;
        }
        if (lane < 16) sm.wsum[lane] = (int32_t) wv;
    }
    __syncthreads();
    const uint32_t hi_warps = warp < 15 ? (uint32_t) sm.wsum[warp + 1] : 0u;
    const uint32_t above_b0 = pair_above + hi_warps;
    const uint32_t above_b1 = above_b0 - c0;
    const uint32_t strict_b1 = above_b1 - c1;
    if (above_b1 >= want && strict_b1 < want) {
        sm.thr_bin = (uint32_t) (tid * 2 + 1);
        sm.need = want - strict_b1;
        sm.eq_total = c1;
    } else if (above_b0 >= want && above_b1 < want) {
        sm.thr_bin = (uint32_t) (tid * 2);
        sm.need = want - above_b1;
        sm.eq_total = c0;
    }
    __syncthreads();
}

__device__ __forceinline__ int samp_block_excl_scan(int32_t* scratch, int cnt, int& total) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    int inc = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += y;
    }
    if (lane == 31) scratch[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int wv = lane < 16 ? scratch[lane] : 0;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, wv, o);
            if (lane >= o) wv += y;
        }
        if (lane < 16) scratch[lane] = wv;
    }
    __syncthreads();
    total = scratch[15];
    const int before = warp > 0 ? scratch[warp - 1] : 0;
    __syncthreads();
    return before + (inc - cnt);
}

__device__ __forceinline__ void samp_clear_hist(SampShared& sm, int bins) {
    const int tid = (int) threadIdx.x;
    if (bins == 2048) *reinterpret_cast<uint4*>(&sm.hist[tid * 4]) = make_uint4(0u, 0u, 0u, 0u);
    else *reinterpret_cast<uint2*>(&sm.hist[tid * 2]) = make_uint2(0u, 0u);
    __syncthreads();
}

__device__ __forceinline__ void samp_bitonic_sort(uint32_t* data, int n_pad) {
    const int tid = (int) threadIdx.x;
    const int half = n_pad >> 1;
    for (int k = 2; k <= n_pad; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int t = tid; t < half; t += kSampThreads) {
                const int lo_mask = j - 1;
                const int i = ((t & ~lo_mask) << 1) | (t & lo_mask);
                const int ixj = i | j;
                const uint32_t a = data[i], b = data[ixj];
                const bool asc = (i & k) == 0;
                if ((a > b) == asc) { data[i] = b; data[ixj] = a; }
            }
            __syncthreads();
        }
    }
}

// Fast 1-pass 11-bit MSB bucket sort for unique indices in [0, max_n), with bitonic fallback on huge buckets.
__device__ __forceinline__ void samp_sort_indices(SampShared& sm, uint32_t* in, uint32_t* tmp, uint32_t take,
                                                  uint32_t max_n, int32_t* __restrict__ out) {
    const int tid = (int) threadIdx.x;
    int shift = 0;
    const uint32_t hi_idx = max_n > 0u ? max_n - 1u : 0u;
    while ((hi_idx >> shift) >= (uint32_t) kTopHistBins) ++shift;
    samp_clear_hist(sm, 2048);
    if (tid == 0) sm.n_gt = 0u;
    __syncthreads();
    for (uint32_t i = (uint32_t) tid; i < take; i += kSampThreads) atomicAdd(&sm.hist[in[i] >> shift], 1u);
    __syncthreads();
    uint32_t c[4], sum = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) { c[i] = sm.hist[tid * 4 + i]; sum += c[i]; }
    int big = (c[0] > 64u || c[1] > 64u || c[2] > 64u || c[3] > 64u) ? 1 : 0;
    if (__any_sync(0xffffffffu, big != 0) && (tid & 31) == 0) sm.n_gt = 1u;
    int total = 0;
    uint32_t base = (uint32_t) samp_block_excl_scan(sm.wsum, (int) sum, total);
#pragma unroll
    for (int i = 0; i < 4; ++i) { sm.hist[tid * 4 + i] = base; base += c[i]; }
    __syncthreads();
    if (sm.n_gt != 0u) {
        const int n_pad = take <= 2048u ? 2048 : 4096;
        for (int i = (int) take + tid; i < n_pad; i += kSampThreads) in[i] = 0xFFFFFFFFu;
        __syncthreads();
        samp_bitonic_sort(in, n_pad);
        for (uint32_t i = (uint32_t) tid; i < take; i += kSampThreads) out[i] = (int32_t) in[i];
        return;
    }
    for (uint32_t i = (uint32_t) tid; i < take; i += kSampThreads) {
        const uint32_t v = in[i];
        tmp[atomicAdd(&sm.hist[v >> shift], 1u)] = v;
    }
    __syncthreads();
    for (int b = tid; b < kTopHistBins; b += kSampThreads) {
        const uint32_t hi = sm.hist[b];
        const uint32_t lo = b == 0 ? 0u : sm.hist[b - 1];
        if (hi - lo > 1u) {
            for (uint32_t i = lo + 1u; i < hi; ++i) {
                const uint32_t x = tmp[i];
                uint32_t j = i;
                while (j > lo && tmp[j - 1u] > x) { tmp[j] = tmp[j - 1u]; --j; }
                tmp[j] = x;
            }
        }
    }
    __syncthreads();
    for (uint32_t i = (uint32_t) tid; i < take; i += kSampThreads) out[i] = (int32_t) tmp[i];
}

// Exact 512-thread radix fallback over global row s[0..n) when sampled threshold overflows or misses.
__device__ void samp_fallback_radix(SampShared& sm, const float* __restrict__ s, int64_t n, uint32_t take,
                                    int32_t* __restrict__ out) {
    const int tid = (int) threadIdx.x;
    const bool aligned16 = (((uintptr_t) s) & 15u) == 0u;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s);
    const int64_t n4 = n >> 2;
    auto scan_hist = [&](uint32_t mask, uint32_t pre, int shift, uint32_t bmask) {
        for (int64_t c0 = 0; c0 < n; c0 += 4 * kSampThreads) {
            const int64_t i4 = (c0 >> 2) + tid;
            const int64_t bidx = i4 << 2;
            uint32_t ks[4] = {};
            uint8_t vm = 0u;
            if (aligned16 && i4 < n4) {
                const float4 fv = s4[i4];
                ks[0] = order_key(fv.x); ks[1] = order_key(fv.y); ks[2] = order_key(fv.z); ks[3] = order_key(fv.w);
                vm = 0xFu;
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    if (bidx + q < n) { ks[q] = order_key(s[bidx + q]); vm |= (uint8_t) (1u << q); }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (((vm >> q) & 1u) && ((ks[q] & mask) == pre)) atomicAdd(&sm.hist[(ks[q] >> shift) & bmask], 1u);
        }
        __syncthreads();
    };
    samp_clear_hist(sm, 2048);
    scan_hist(0u, 0u, 21, 0x7FFu);
    samp_find_thr_2048(sm, take);
    uint32_t pre = sm.thr_bin << 21, mask = 0xFFE00000u, want = sm.need;
    if (want < sm.eq_total) {
        samp_clear_hist(sm, 2048);
        scan_hist(mask, pre, 10, 0x7FFu);
        samp_find_thr_2048(sm, want);
        pre |= sm.thr_bin << 10; mask |= 0x001FFC00u; want = sm.need;
    }
    if (want < sm.eq_total) {
        samp_clear_hist(sm, 1024);
        scan_hist(mask, pre, 0, 0x3FFu);
        samp_find_thr_1024(sm, want);
        pre |= sm.thr_bin; mask = 0xFFFFFFFFu; want = sm.need;
    }
    int ties_taken = 0, out_base = 0;
    for (int64_t c0 = 0; c0 < n; c0 += 4 * kSampThreads) {
        const int64_t i4 = (c0 >> 2) + tid;
        const int64_t bidx = i4 << 2;
        uint32_t ks[4] = {};
        uint8_t vm = 0u;
        if (aligned16 && i4 < n4) {
            const float4 fv = s4[i4];
            ks[0] = order_key(fv.x); ks[1] = order_key(fv.y); ks[2] = order_key(fv.z); ks[3] = order_key(fv.w);
            vm = 0xFu;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (bidx + q < n) { ks[q] = order_key(s[bidx + q]); vm |= (uint8_t) (1u << q); }
        }
        uint8_t am = 0u, tm = 0u;
        int nt = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if ((vm >> q) & 1u) {
                const uint32_t km = ks[q] & mask;
                if (km > pre) am |= (uint8_t) (1u << q);
                else if (km == pre) { tm |= (uint8_t) (1u << q); ++nt; }
            }
        }
        int all_t = 0;
        const int toff = samp_block_excl_scan(sm.wsum, nt, all_t);
        uint8_t km = am;
        int tc = ties_taken + toff;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if ((tm >> q) & 1u) { if (tc < (int) want) km |= (uint8_t) (1u << q); ++tc; }
        int total_k = 0;
        const int ooff = samp_block_excl_scan(sm.wsum, __popc((unsigned) km), total_k);
        int rc = out_base + ooff;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if ((km >> q) & 1u) out[rc++] = (int32_t) (bidx + q);
        ties_taken += all_t;
        out_base += total_k;
        __syncthreads();
    }
}

// Fast coalesced strided sample: M = 1024 (256 threads x float4 = 32 cache lines) or M = 2048 (512 x float4 = 64 lines).
template <int kSampleThreads>
__device__ __forceinline__ uint32_t samp_pick_threshold(SampShared& sm, const float4* __restrict__ s4, int64_t n4,
                                                        int64_t n, uint32_t take, uint32_t row_seed) {
    constexpr int M = kSampleThreads * 4;
    constexpr int kChunks = M / 32;
    const int64_t total_chunks = n4 >> 3;
    const int64_t stride = total_chunks / kChunks;
    const int64_t off = stride > 1 ? (int64_t) ((row_seed * 2654435761u + 17u) % (uint32_t) stride) : 0;
    const int tid = (int) threadIdx.x;
    uint32_t rk[4];
    if (tid < kSampleThreads) {
        const float4 fv = s4[(((int64_t) (tid >> 3) * stride + off) << 3) + (tid & 7)];
        rk[0] = order_key(fv.x); rk[1] = order_key(fv.y); rk[2] = order_key(fv.z); rk[3] = order_key(fv.w);
    }
    const float p_take = (float) take / (float) n;
    const float sig_r = sqrtf((float) M * p_take * (1.0f - p_take));
    const float min_r = p_take * (float) M;
    const float max_r = (float) kSampMaxCand * (float) M / (float) n;
    int r_t = (int) (min_r + fminf(0.45f * (max_r - min_r), fmaxf(12.0f, 5.0f * sig_r)));
    if (r_t < 1) r_t = 1;
    if (r_t > M) r_t = M;

    samp_clear_hist(sm, 2048);
    if (tid < kSampleThreads) {
#pragma unroll
        for (int i = 0; i < 4; ++i) atomicAdd(&sm.hist[rk[i] >> 21], 1u);
    }
    __syncthreads();
    samp_find_thr_2048(sm, (uint32_t) r_t);
    uint32_t pre = sm.thr_bin << 21, mask = 0xFFE00000u, want = sm.need;
    if (want < sm.eq_total) {
        samp_clear_hist(sm, 2048);
        if (tid < kSampleThreads) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if ((rk[i] & mask) == pre) atomicAdd(&sm.hist[(rk[i] >> 10) & 0x7FFu], 1u);
        }
        __syncthreads();
        samp_find_thr_2048(sm, want);
        pre |= sm.thr_bin << 10; mask |= 0x001FFC00u; want = sm.need;
    }
    if (want < sm.eq_total) {
        samp_clear_hist(sm, 1024);
        if (tid < kSampleThreads) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if ((rk[i] & mask) == pre) atomicAdd(&sm.hist[rk[i] & 0x3FFu], 1u);
        }
        __syncthreads();
        samp_find_thr_1024(sm, want);
        pre |= sm.thr_bin;
    }
    return pre;
}

// Single-pass exact top-k using a sampled 32-bit threshold.
__device__ void top_select_f32_sampled(SampShared& sm, const float* __restrict__ s, int64_t n, uint32_t take,
                                       int32_t* __restrict__ out, uint32_t row_seed) {
    if (take == 0u) return;
    if (take > (uint32_t) kSampMaxTake || (((uintptr_t) s) & 15u) != 0u || n < kSampMinKeys) {
        samp_fallback_radix(sm, s, n, take, out);
        return;
    }
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s);
    const int64_t n4 = n >> 2;

    // Pass 0: pick conservative 32-bit threshold from coalesced cache-line sample.
    const uint32_t thr_key = (n <= 65536 && take <= 2560u)
                                 ? samp_pick_threshold<256>(sm, s4, n4, n, take, row_seed)
                                 : samp_pick_threshold<512>(sm, s4, n4, n, take, row_seed);
    const float thr_f = samp_inv_order_key(thr_key);
    const bool thr_zero = (thr_f == 0.0f);
    const bool thr_neg_zero = (thr_key == 0x7FFFFFFFu);

    if (tid == 0) { sm.n_gt = 0u; sm.n_eq = 0u; }
    __syncthreads();

    // Pass 1: ONE streaming pass over s[0..n) with U=2 float4 loads and float fast-rejection.
    uint32_t eq_cap_hit = 0u;
    auto classify = [&](float x, uint32_t bit, uint32_t& gt_m, uint32_t& eq_m) {
        if (x >= thr_f) {
            if ((x > thr_f) || (thr_neg_zero && x == 0.f && !signbit(x))) gt_m |= bit;
            else if (x == thr_f && (!thr_zero || (signbit(x) != 0) == thr_neg_zero)) eq_m |= bit;
        }
    };
    auto flush_eq = [&](uint32_t eq_m) {
        if (!eq_cap_hit && __any_sync(0xffffffffu, eq_m != 0u)) {
            uint32_t ws = (uint32_t) __popc(eq_m);
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t y = __shfl_up_sync(0xffffffffu, ws, o);
                if (lane >= o) ws += y;
            }
            const uint32_t tot = __shfl_sync(0xffffffffu, ws, 31);
            if (lane == 31) {
                if (sm.n_eq <= (uint32_t) kSampMaxCand) atomicAdd(&sm.n_eq, tot);
                else eq_cap_hit = 1u;
            }
            eq_cap_hit = __shfl_sync(0xffffffffu, eq_cap_hit, 31);
        }
    };
    auto push_gt8 = [&](const float4& f0, const float4& f1, uint32_t b0, uint32_t b1, uint32_t gt_m) {
        const int ng = __popc(gt_m);
        if (__any_sync(0xffffffffu, ng > 0)) {
            uint32_t ws = (uint32_t) ng;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t y = __shfl_up_sync(0xffffffffu, ws, o);
                if (lane >= o) ws += y;
            }
            const uint32_t tot = __shfl_sync(0xffffffffu, ws, 31);
            uint32_t base = 0u;
            if (lane == 31) base = atomicAdd(&sm.n_gt, tot);
            base = __shfl_sync(0xffffffffu, base, 31) + ws - (uint32_t) ng;
            if (ng > 0 && base < (uint32_t) kSampMaxCand) {
                if ((gt_m & 1u) && base < (uint32_t) kSampMaxCand) { sm.cand_key[base] = order_key(f0.x); sm.cand_idx[base] = b0 + 0u; ++base; }
                if ((gt_m & 2u) && base < (uint32_t) kSampMaxCand) { sm.cand_key[base] = order_key(f0.y); sm.cand_idx[base] = b0 + 1u; ++base; }
                if ((gt_m & 4u) && base < (uint32_t) kSampMaxCand) { sm.cand_key[base] = order_key(f0.z); sm.cand_idx[base] = b0 + 2u; ++base; }
                if ((gt_m & 8u) && base < (uint32_t) kSampMaxCand) { sm.cand_key[base] = order_key(f0.w); sm.cand_idx[base] = b0 + 3u; ++base; }
                if ((gt_m & 16u) && base < (uint32_t) kSampMaxCand) { sm.cand_key[base] = order_key(f1.x); sm.cand_idx[base] = b1 + 0u; ++base; }
                if ((gt_m & 32u) && base < (uint32_t) kSampMaxCand) { sm.cand_key[base] = order_key(f1.y); sm.cand_idx[base] = b1 + 1u; ++base; }
                if ((gt_m & 64u) && base < (uint32_t) kSampMaxCand) { sm.cand_key[base] = order_key(f1.z); sm.cand_idx[base] = b1 + 2u; ++base; }
                if ((gt_m & 128u) && base < (uint32_t) kSampMaxCand) { sm.cand_key[base] = order_key(f1.w); sm.cand_idx[base] = b1 + 3u; ++base; }
            }
        }
    };

    constexpr int64_t kStep4 = kSampThreads * 2;
    const int64_t full4 = n4 & ~(kStep4 - 1);
    for (int64_t t4 = 0; t4 < full4; t4 += kStep4) {
        const float4 f0 = s4[t4 + tid];
        const float4 f1 = s4[t4 + kSampThreads + tid];
        uint32_t gt_m = 0u, eq_m = 0u;
        classify(f0.x, 1u, gt_m, eq_m); classify(f0.y, 2u, gt_m, eq_m);
        classify(f0.z, 4u, gt_m, eq_m); classify(f0.w, 8u, gt_m, eq_m);
        classify(f1.x, 16u, gt_m, eq_m); classify(f1.y, 32u, gt_m, eq_m);
        classify(f1.z, 64u, gt_m, eq_m); classify(f1.w, 128u, gt_m, eq_m);
        push_gt8(f0, f1, (uint32_t) ((t4 + tid) << 2), (uint32_t) ((t4 + kSampThreads + tid) << 2), gt_m);
        flush_eq(eq_m);
    }
    for (int64_t t4 = full4; t4 < n4; t4 += kSampThreads) {
        const int64_t i4 = t4 + tid;
        uint32_t gt_m = 0u, eq_m = 0u;
        float4 f0 = {}, f1 = {};
        if (i4 < n4) {
            f0 = s4[i4];
            classify(f0.x, 1u, gt_m, eq_m); classify(f0.y, 2u, gt_m, eq_m);
            classify(f0.z, 4u, gt_m, eq_m); classify(f0.w, 8u, gt_m, eq_m);
        }
        push_gt8(f0, f1, (uint32_t) (i4 << 2), 0u, gt_m);
        flush_eq(eq_m);
    }
    if ((n & 3) != 0 && tid == 0) {
        for (int64_t i = n4 << 2; i < n; ++i) {
            const uint32_t k = order_key(s[i]);
            if (k > thr_key) {
                const uint32_t p = atomicAdd(&sm.n_gt, 1u);
                if (p < (uint32_t) kSampMaxCand) { sm.cand_key[p] = k; sm.cand_idx[p] = (uint32_t) i; }
            } else if (k == thr_key && sm.n_eq <= (uint32_t) kSampMaxCand) {
                atomicAdd(&sm.n_eq, 1u);
            }
        }
    }
    __syncthreads();

    const uint32_t n_gt = sm.n_gt;
    const uint32_t n_eq = sm.n_eq;
    if (n_gt > (uint32_t) kSampMaxCand || (n_gt + n_eq) < take) {
        samp_fallback_radix(sm, s, n, take, out);
        return;
    }

    // Exact boundary hit (including all-zeros / massive ties where n_gt < take <= n_gt + n_eq).
    if (n_gt < take) {
        const uint32_t want_eq = take - n_gt;
        int eq_base = 0;
        for (int64_t c0 = 0; c0 < n && (uint32_t) eq_base < want_eq; c0 += 4 * kSampThreads) {
            const int64_t i4 = (c0 >> 2) + tid;
            const int64_t bidx = i4 << 2;
            uint32_t ks[4] = {};
            uint8_t vm = 0u;
            if (i4 < n4) {
                const float4 fv = s4[i4];
                ks[0] = order_key(fv.x); ks[1] = order_key(fv.y); ks[2] = order_key(fv.z); ks[3] = order_key(fv.w);
                vm = 0xFu;
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    if (bidx + q < n) { ks[q] = order_key(s[bidx + q]); vm |= (uint8_t) (1u << q); }
            }
            uint8_t em = 0u;
            int ne = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (((vm >> q) & 1u) && ks[q] == thr_key) { em |= (uint8_t) (1u << q); ++ne; }
            int total_e = 0;
            const int eoff = samp_block_excl_scan(sm.wsum, ne, total_e);
            int ec = eq_base + eoff;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if ((em >> q) & 1u) {
                    if ((uint32_t) ec < want_eq) sm.cand_idx[n_gt + (uint32_t) ec] = (uint32_t) (bidx + q);
                    ++ec;
                }
            }
            eq_base += total_e;
            __syncthreads();
        }
        if (n_gt == 0u) {
            for (uint32_t i = (uint32_t) tid; i < take; i += kSampThreads) out[i] = (int32_t) sm.cand_idx[i];
            return;
        }
        for (uint32_t i = (uint32_t) tid; i < take; i += kSampThreads) sm.cand_key[i] = sm.cand_idx[i];
        __syncthreads();
        samp_sort_indices(sm, sm.cand_key, sm.cand_idx, take, (uint32_t) n, out);
        return;
    }

    // Phase 2: exact top-take among cand[0..n_gt) completely in shared memory.
    uint32_t pre = 0u, mask = 0u, want = take;
    if (n_gt > take) {
        samp_clear_hist(sm, 2048);
        for (uint32_t i = (uint32_t) tid; i < n_gt; i += kSampThreads) atomicAdd(&sm.hist[sm.cand_key[i] >> 21], 1u);
        __syncthreads();
        samp_find_thr_2048(sm, take);
        pre = sm.thr_bin << 21; mask = 0xFFE00000u; want = sm.need;
        if (want < sm.eq_total) {
            samp_clear_hist(sm, 2048);
            for (uint32_t i = (uint32_t) tid; i < n_gt; i += kSampThreads) {
                const uint32_t k = sm.cand_key[i];
                if ((k & mask) == pre) atomicAdd(&sm.hist[(k >> 10) & 0x7FFu], 1u);
            }
            __syncthreads();
            samp_find_thr_2048(sm, want);
            pre |= sm.thr_bin << 10; mask |= 0x001FFC00u; want = sm.need;
        }
        if (want < sm.eq_total) {
            samp_clear_hist(sm, 1024);
            for (uint32_t i = (uint32_t) tid; i < n_gt; i += kSampThreads) {
                const uint32_t k = sm.cand_key[i];
                if ((k & mask) == pre) atomicAdd(&sm.hist[k & 0x3FFu], 1u);
            }
            __syncthreads();
            samp_find_thr_1024(sm, want);
            pre |= sm.thr_bin; mask = 0xFFFFFFFFu; want = sm.need;
        }
    }

    uint32_t idx_pre = 0u, idx_mask = 0u, idx_want = want;
    const bool need_idx_tie = (n_gt > take) && (want < sm.eq_total);
    if (need_idx_tie) {
        samp_clear_hist(sm, 2048);
        for (uint32_t i = (uint32_t) tid; i < n_gt; i += kSampThreads)
            if ((sm.cand_key[i] & mask) == pre) atomicAdd(&sm.hist[(~sm.cand_idx[i]) >> 21], 1u);
        __syncthreads();
        samp_find_thr_2048(sm, idx_want);
        idx_pre = sm.thr_bin << 21; idx_mask = 0xFFE00000u; idx_want = sm.need;
        if (idx_want < sm.eq_total) {
            samp_clear_hist(sm, 2048);
            for (uint32_t i = (uint32_t) tid; i < n_gt; i += kSampThreads) {
                if ((sm.cand_key[i] & mask) == pre) {
                    const uint32_t ik = ~sm.cand_idx[i];
                    if ((ik & idx_mask) == idx_pre) atomicAdd(&sm.hist[(ik >> 10) & 0x7FFu], 1u);
                }
            }
            __syncthreads();
            samp_find_thr_2048(sm, idx_want);
            idx_pre |= sm.thr_bin << 10; idx_mask |= 0x001FFC00u; idx_want = sm.need;
        }
        if (idx_want < sm.eq_total) {
            samp_clear_hist(sm, 1024);
            for (uint32_t i = (uint32_t) tid; i < n_gt; i += kSampThreads) {
                if ((sm.cand_key[i] & mask) == pre) {
                    const uint32_t ik = ~sm.cand_idx[i];
                    if ((ik & idx_mask) == idx_pre) atomicAdd(&sm.hist[ik & 0x3FFu], 1u);
                }
            }
            __syncthreads();
            samp_find_thr_1024(sm, idx_want);
            idx_pre |= sm.thr_bin; idx_mask = 0xFFFFFFFFu;
        }
    }

    // Compact exact `take` unique indices, then sort ascending via 11-bit MSB bucket sort (safe bitonic fallback).
    __syncthreads();   // with n_gt == take no barrier came since the count was read: a warp still reading it must not see the clear
    if (tid == 0) sm.n_gt = 0u;
    __syncthreads();
    const bool use_hist = (take <= 2048u);
    uint32_t* stage = use_hist ? sm.hist : reinterpret_cast<uint32_t*>(out);
    for (uint32_t i = (uint32_t) tid; i < n_gt; i += kSampThreads) {
        bool keep = (n_gt == take);
        if (!keep) {
            const uint32_t km = sm.cand_key[i] & mask;
            if (km > pre) keep = true;
            else if (km == pre) keep = !need_idx_tie || (((~sm.cand_idx[i]) & idx_mask) >= idx_pre);
        }
        if (keep) {
            const uint32_t p = atomicAdd(&sm.n_gt, 1u);
            if (p < take) stage[p] = sm.cand_idx[i];
        }
    }
    __syncthreads();
    for (uint32_t i = (uint32_t) tid; i < take; i += kSampThreads) sm.cand_key[i] = stage[i];
    __syncthreads();
    samp_sort_indices(sm, sm.cand_key, sm.cand_idx, take, (uint32_t) n, out);
}

template <class Kernel>
inline bool samp_select_fits(Kernel k) {
    static std::atomic<int> state[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int s = state[dev].load(std::memory_order_relaxed);
    if (s == 0) {
        int optin = 0;
        cudaFuncAttributes fa{};
        const bool ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                        cudaFuncGetAttributes(&fa, k) == cudaSuccess &&
                        fa.sharedSizeBytes + kSampSmemBytes <= (size_t) optin &&
                        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSampSmemBytes) == cudaSuccess;
        s = ok ? 1 : 2;
        state[dev].store(s, std::memory_order_relaxed);
    }
    return s == 1;
}

}  // namespace
}  // namespace basalt::models::mistral5
