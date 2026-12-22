// src/models/mistral5/kernels/sdsa_topk.cuh - fast 3-pass (11+11+10 bit) radix top-k stages with register caching for
// n <= 8192 and 4-elements/thread coalesced compaction (bit-exact with full 32-bit order_key radix select, lower-index
// tie break, ascending index output).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

constexpr int kTopThreads = 1024;
constexpr int kTopHistBins = 2048;       // 11 bits (passes 0 & 1); 1024 bins (10 bits) for pass 2
constexpr int kTopChunkKeys = 8192;      // 8192 floats = 8 floats/thread (single global read, register-cached)
constexpr int kTopChunkMinKeys = 32768;  // a row is split into chunks once max_keys >= 32768
constexpr int kTopMaxChunks = 64;

__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0u;   // canonicalize NaN below -inf so scalar and float paths agree
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct TopRadixShared {
    uint32_t hist[kTopHistBins];
    int32_t wsum[32];
    int32_t wt[32];
    uint32_t thr_bin;
    uint32_t need;
    uint32_t eq_total;
};

__device__ __forceinline__ void hist_add_warp(uint32_t* hist, bool valid, uint32_t bin, int lane) {
    const uint32_t k = valid ? bin : 0xffffffffu;
    const uint32_t m = __match_any_sync(0xffffffffu, k);
    if (valid && lane == (__ffs(m) - 1)) atomicAdd(&hist[bin], (uint32_t) __popc(m));
}

// Parallel reverse suffix scan over 2048 bins (2 bins/thread across 1024 threads).
__device__ __forceinline__ void find_thr_bin_2048(TopRadixShared& sm, uint32_t want) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int b0 = tid * 2, b1 = b0 + 1;
    const uint32_t c0 = sm.hist[b0], c1 = sm.hist[b1];
    uint32_t pair_above = c0 + c1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, pair_above, o);
        if (lane + o < 32) pair_above += y;
    }
    if (lane == 0) sm.wsum[warp] = (int32_t) pair_above;
    __syncthreads();
    uint32_t wv = (uint32_t) sm.wsum[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, wv, o);
        if (lane + o < 32) wv += y;
    }
    const uint32_t hi_val = __shfl_sync(0xffffffffu, wv, warp < 31 ? warp + 1 : 31);
    const uint32_t hi_warps = warp < 31 ? hi_val : 0u;
    const uint32_t above_b0 = pair_above + hi_warps;
    const uint32_t above_b1 = above_b0 - c0;
    const uint32_t strict_b1 = above_b1 - c1;
    if (above_b1 >= want && strict_b1 < want) {
        sm.thr_bin = (uint32_t) b1;
        sm.need = want - strict_b1;
        sm.eq_total = c1;
    } else if (above_b0 >= want && above_b1 < want) {
        sm.thr_bin = (uint32_t) b0;
        sm.need = want - above_b1;
        sm.eq_total = c0;
    }
    __syncthreads();
}

// Parallel reverse suffix scan over 1024 bins (1 bin/thread across 1024 threads).
__device__ __forceinline__ void find_thr_bin_1024(TopRadixShared& sm, uint32_t want) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const uint32_t c0 = sm.hist[tid];
    uint32_t above = c0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32) above += y;
    }
    if (lane == 0) sm.wsum[warp] = (int32_t) above;
    __syncthreads();
    uint32_t wv = (uint32_t) sm.wsum[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(0xffffffffu, wv, o);
        if (lane + o < 32) wv += y;
    }
    const uint32_t hi_val = __shfl_sync(0xffffffffu, wv, warp < 31 ? warp + 1 : 31);
    const uint32_t hi_warps = warp < 31 ? hi_val : 0u;
    const uint32_t at_or_above = above + hi_warps;
    const uint32_t strict_above = at_or_above - c0;
    if (at_or_above >= want && strict_above < want) {
        sm.thr_bin = (uint32_t) tid;
        sm.need = want - strict_above;
        sm.eq_total = c0;
    }
    __syncthreads();
}

__device__ __forceinline__ int block_excl_scan(int32_t* scratch, int cnt, int& total) {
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
    int wv = scratch[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, wv, o);
        if (lane >= o) wv += y;
    }
    total = __shfl_sync(0xffffffffu, wv, 31);
    const int prev = __shfl_sync(0xffffffffu, wv, warp > 0 ? warp - 1 : 0);
    const int before = warp > 0 ? prev : 0;
    return before + (inc - cnt);
}

// Compact 4 contiguous elements [base_idx .. base_idx + 3] per thread in ascending order.
template <class Out>
__device__ __forceinline__ void emit_4x_ordered(TopRadixShared& sm, const uint32_t (&ks)[4], uint8_t vmask,
                                                int64_t base_idx, uint32_t thr, uint32_t mask, uint32_t want_ties,
                                                int& ties_taken, int& out_base, Out out) {
    uint8_t above_m = 0, tie_m = 0;
    int n_tie = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((vmask >> q) & 1u) {
            const uint32_t km = ks[q] & mask;
            if (km > thr) {
                above_m |= (uint8_t) (1u << q);
            } else if (km == thr) {
                tie_m |= (uint8_t) (1u << q);
                ++n_tie;
            }
        }
    }
    int all_t = 0;
    const int tie_off = block_excl_scan(sm.wt, n_tie, all_t);
    uint8_t keep_m = above_m;
    int t_cur = ties_taken + tie_off;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((tie_m >> q) & 1u) {
            if (t_cur < (int) want_ties) keep_m |= (uint8_t) (1u << q);
            ++t_cur;
        }
    }
    const int n_keep = __popc((unsigned) keep_m);
    int total_keep = 0;
    const int out_off = block_excl_scan(sm.wsum, n_keep, total_keep);
    int r_cur = out_base + out_off;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((keep_m >> q) & 1u) out(r_cur++, base_idx + q, ks[q]);
    }
    ties_taken += all_t;
    out_base += total_keep;
    __syncthreads();
}

// The up to 8192 keys of s[0..n) in registers: thread t takes elements 4 t .. 4 t + 3 (rk0, vm0) and those 4096 further on (rk1,
// vm1), each mask with a bit for an element that exists.
__device__ __forceinline__ void load_reg8k(const float* __restrict__ s, int n, uint32_t (&rk0)[4], uint8_t& vm0, uint32_t (&rk1)[4],
                                           uint8_t& vm1) {
    const int tid = (int) threadIdx.x;
#pragma unroll
    for (int q = 0; q < 4; ++q) rk0[q] = rk1[q] = 0u;
    vm0 = vm1 = 0u;
    const bool aligned16 = (((uintptr_t) s) & 15u) == 0u;
    const int base0 = tid << 2;
    const int base1 = (tid + kTopThreads) << 2;
    if (aligned16) {
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s);
        const int n4 = n >> 2;
        if (tid < n4) {
            const float4 fv = s4[tid];
            rk0[0] = order_key(fv.x); rk0[1] = order_key(fv.y); rk0[2] = order_key(fv.z); rk0[3] = order_key(fv.w);
            vm0 = 0xFu;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (base0 + q < n) { rk0[q] = order_key(s[base0 + q]); vm0 |= (uint8_t) (1u << q); }
        }
        if (tid + kTopThreads < n4) {
            const float4 fv = s4[tid + kTopThreads];
            rk1[0] = order_key(fv.x); rk1[1] = order_key(fv.y); rk1[2] = order_key(fv.z); rk1[3] = order_key(fv.w);
            vm1 = 0xFu;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (base1 + q < n) { rk1[q] = order_key(s[base1 + q]); vm1 |= (uint8_t) (1u << q); }
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (base0 + q < n) { rk0[q] = order_key(s[base0 + q]); vm0 |= (uint8_t) (1u << q); }
            if (base1 + q < n) { rk1[q] = order_key(s[base1 + q]); vm1 |= (uint8_t) (1u << q); }
        }
    }
}

// The 11+11+10 bit top-k over keys in registers (load_reg8k's layout, `n` <= 8192 of them); out(rank, element, key) in element order.
template <class Out>
__device__ __forceinline__ void top_select_regs(TopRadixShared& sm, const uint32_t (&rk0)[4], uint8_t vm0, const uint32_t (&rk1)[4],
                                                uint8_t vm1, int n, uint32_t take, Out out) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int base0 = tid << 2, base1 = (tid + kTopThreads) << 2;

    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const bool ok0 = ((vm0 >> q) & 1u) != 0u;
        hist_add_warp(sm.hist, ok0, ok0 ? (rk0[q] >> 21) : 0u, lane);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const bool ok1 = ((vm1 >> q) & 1u) != 0u;
        hist_add_warp(sm.hist, ok1, ok1 ? (rk1[q] >> 21) : 0u, lane);
    }
    __syncthreads();
    find_thr_bin_2048(sm, take);
    uint32_t pre = sm.thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    uint32_t want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok0 = (((vm0 >> q) & 1u) != 0u) && ((rk0[q] & mask) == pre);
            hist_add_warp(sm.hist, ok0, ok0 ? ((rk0[q] >> 10) & 0x7FFu) : 0u, lane);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok1 = (((vm1 >> q) & 1u) != 0u) && ((rk1[q] & mask) == pre);
            hist_add_warp(sm.hist, ok1, ok1 ? ((rk1[q] >> 10) & 0x7FFu) : 0u, lane);
        }
        __syncthreads();
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001FFC00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok0 = (((vm0 >> q) & 1u) != 0u) && ((rk0[q] & mask) == pre);
            hist_add_warp(sm.hist, ok0, ok0 ? (rk0[q] & 0x3FFu) : 0u, lane);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok1 = (((vm1 >> q) & 1u) != 0u) && ((rk1[q] & mask) == pre);
            hist_add_warp(sm.hist, ok1, ok1 ? (rk1[q] & 0x3FFu) : 0u, lane);
        }
        __syncthreads();
        find_thr_bin_1024(sm, want);
        pre |= sm.thr_bin;
        mask = 0xFFFFFFFFu;
        want = sm.need;
    }

    int ties_taken = 0, out_base = 0;
    emit_4x_ordered(sm, rk0, vm0, base0, pre, mask, want, ties_taken, out_base, out);
    if (n > 4096) emit_4x_ordered(sm, rk1, vm1, base1, pre, mask, want, ties_taken, out_base, out);
}

// Single-read register-cached 11+11+10 bit top-k for n <= 8192 (8 floats/thread).
template <class Out>
__device__ void top_select_f32_reg8k_stage(TopRadixShared& sm, const float* __restrict__ s, int n, uint32_t take,
                                           Out out) {
    if (take == 0u) return;
    uint32_t rk0[4], rk1[4];
    uint8_t vm0, vm1;
    load_reg8k(s, n, rk0, vm0, rk1, vm1);
    top_select_regs(sm, rk0, vm0, rk1, vm1, n, take, out);
}

// General 3-pass (11+11+10 bit) coalesced float4 top-k over arbitrary n scores s[0..n).
template <class Out>
__device__ void top_select_f32_stage(TopRadixShared& sm, const float* __restrict__ s, int64_t n, uint32_t take,
                                     Out out, bool resume = false) {
    if (take == 0u) return;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const bool aligned16 = (((uintptr_t) s) & 15u) == 0u;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s);
    const int64_t n4 = n >> 2;

    auto scan_hist = [&](uint32_t cur_mask, uint32_t cur_pre, int shift, uint32_t bmask) {
        for (int64_t c0 = 0; c0 < n; c0 += 4 * kTopThreads) {
            const int64_t i4 = (c0 >> 2) + tid;
            const int64_t bidx = i4 << 2;
            uint32_t ks[4] = {0u, 0u, 0u, 0u};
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
            for (int q = 0; q < 4; ++q) {
                const bool ok = (((vm >> q) & 1u) != 0u) && ((ks[q] & cur_mask) == cur_pre);
                hist_add_warp(sm.hist, ok, ok ? ((ks[q] >> shift) & bmask) : 0u, lane);
            }
        }
        __syncthreads();
    };

    if (!resume) {   // else the two sweep select has made this sweep and found the threshold bin
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
        scan_hist(0u, 0u, 21, 0x7FFu);
        find_thr_bin_2048(sm, take);
    }
    uint32_t pre = sm.thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    uint32_t want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 10, 0x7FFu);
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001FFC00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 0, 0x3FFu);
        find_thr_bin_1024(sm, want);
        pre |= sm.thr_bin;
        mask = 0xFFFFFFFFu;
        want = sm.need;
    }

    int ties_taken = 0, out_base = 0;
    for (int64_t c0 = 0; c0 < n; c0 += 4 * kTopThreads) {
        const int64_t i4 = (c0 >> 2) + tid;
        const int64_t bidx = i4 << 2;
        uint32_t ks[4] = {0u, 0u, 0u, 0u};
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
        emit_4x_ordered(sm, ks, vm, bidx, pre, mask, want, ties_taken, out_base, out);
    }
}

// Two sweeps over the row instead of four. top_select_f32_stage reads the whole row for a histogram of the top 11 bits, again for
// two more histograms inside the threshold bin, and a fourth time to emit. Here the first sweep is the same histogram, and a second
// sweep copies the indices above the threshold bin and the members of the threshold bin (key and index) into shared memory, both in
// index order. The rest of the key is resolved among the members in shared memory, and the two lists, each in index order, are
// merged by rank. The selection is the same as the four sweep stage's: the `take` largest keys, the lowest index winning a tie,
// the indices written in ascending order. A `take` over kTwoTake, or a threshold bin of more than kTwoBin keys, does not fit in
// shared memory and is left to the four sweep stage. This returns false before it has written anything, with `resume` set when the
// first sweep is done: the stage then goes on from the threshold bin that sweep found, without reading the row for it again.
constexpr int kTwoBin = 6144, kTwoTake = 4096;
constexpr size_t kTwoSweepSmem = (size_t) kTwoBin * 8 + 2 * (size_t) kTwoTake * 4;   // bin members, indices above, indices picked

// Calls body(keys, valid, first_index) for each tile of 4 * kTopThreads elements of a row, a thread taking four consecutive elements
// (valid has a bit for each that exists). In a row aligned to 16 bytes the next whole tile is read while the body works on the
// one before it, so a tile's loads are not waited for after its barriers.
template <class Load4, class Body>
__device__ __forceinline__ void for_tiles(const float4* __restrict__ s4, int64_t n, bool aligned16, int tid, Load4 load4, Body body) {
    constexpr int64_t kTile = 4 * kTopThreads;
    int64_t c0 = 0;
    if (aligned16) {
        const int64_t full = n & ~(kTile - 1);
        float4 cur = full > 0 ? s4[tid] : float4{};
        for (; c0 < full; c0 += kTile) {
            const float4 next = c0 + kTile < full ? s4[(size_t) ((c0 + kTile) >> 2) + tid] : float4{};
            const uint32_t ks[4] = {order_key(cur.x), order_key(cur.y), order_key(cur.z), order_key(cur.w)};
            body(ks, (uint8_t) 0xFu, (int64_t) (((c0 >> 2) + tid) << 2));
            cur = next;
        }
    }
    for (; c0 < n; c0 += kTile) {
        uint32_t ks[4];
        uint8_t vm;
        int64_t bidx;
        load4(c0, ks, vm, bidx);
        body(ks, vm, bidx);
    }
}

// `out(rank, index, key)` is called with key 0: the keys of the indices above the bin are not kept.
template <class Out>
__device__ bool top_select_f32_two_sweep(TopRadixShared& sm, uint8_t* dyn, const float* __restrict__ s, int64_t n, uint32_t take,
                                         Out out, bool& resume) {
    if (take == 0u) return true;
    if (take > (uint32_t) kTwoTake) return false;
    uint64_t* members = reinterpret_cast<uint64_t*>(dyn);   // (key << 32) | index, in index order
    int32_t* above = reinterpret_cast<int32_t*>(dyn + (size_t) kTwoBin * 8);
    int32_t* picked = above + kTwoTake;
    const int tid = (int) threadIdx.x;
    const bool aligned16 = (((uintptr_t) s) & 15u) == 0u;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s);
    const int64_t n4 = n >> 2;

    // Four consecutive elements a thread, the keys and which of them exist.
    auto load4 = [&](int64_t c0, uint32_t (&ks)[4], uint8_t& vm, int64_t& bidx) {
        const int64_t i4 = (c0 >> 2) + tid;
        bidx = i4 << 2;
        ks[0] = ks[1] = ks[2] = ks[3] = 0u;
        vm = 0u;
        if (aligned16 && i4 < n4) {
            const float4 fv = s4[i4];
            ks[0] = order_key(fv.x); ks[1] = order_key(fv.y); ks[2] = order_key(fv.z); ks[3] = order_key(fv.w);
            vm = 0xFu;
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (bidx + q < n) { ks[q] = order_key(s[bidx + q]); vm |= (uint8_t) (1u << q); }
        }
    };

    // Sweep 1: the histogram of the top 11 bits, an atomic add in shared memory for each key. (The stages that read a row four times
    // add the keys of a warp that share a bin together first; here that costs more than the adds it saves.)
    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    __syncthreads();
    for_tiles(s4, n, aligned16, tid, load4, [&](const uint32_t (&ks)[4], uint8_t vm, int64_t) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if ((vm >> q) & 1u) atomicAdd(&sm.hist[ks[q] >> 21], 1u);
    });
    __syncthreads();
    find_thr_bin_2048(sm, take);
    if (sm.eq_total > (uint32_t) kTwoBin) { resume = true; return false; }
    const uint32_t thr_bin = sm.thr_bin;
    uint32_t want = sm.need;
    const int bin_count = (int) sm.eq_total;

    // Sweep 2: the indices above the bin and the bin's members, each list in index order. A thread's counts of the two kinds are
    // packed in one scan (16 bits each; a block's 4096 elements keep each count below 2^16).
    int above_base = 0, member_base = 0;
    for_tiles(s4, n, aligned16, tid, load4, [&](const uint32_t (&ks)[4], uint8_t vm, int64_t bidx) {
        uint8_t above_m = 0, member_m = 0;
        int n_above = 0, n_member = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if ((vm >> q) & 1u) {
                const uint32_t b = ks[q] >> 21;
                if (b > thr_bin) { above_m |= (uint8_t) (1u << q); ++n_above; }
                else if (b == thr_bin) { member_m |= (uint8_t) (1u << q); ++n_member; }
            }
        }
        int total = 0;
        const int off = block_excl_scan(sm.wsum, n_above | (n_member << 16), total);
        int pa = above_base + (off & 0xFFFF), pm = member_base + (off >> 16);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if ((above_m >> q) & 1u) above[pa++] = (int32_t) (bidx + q);
            else if ((member_m >> q) & 1u) members[pm++] = ((uint64_t) ks[q] << 32) | (uint32_t) (bidx + q);
        }
        above_base += total & 0xFFFF;
        member_base += total >> 16;
        __syncthreads();
    });

    // The rest of the key among the members, in shared memory: the same two histograms (11 bits, then 10) as the four sweep stage.
    uint32_t pre = thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    if (want < (uint32_t) bin_count) {
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
        for (int i = tid; i < bin_count; i += kTopThreads) atomicAdd(&sm.hist[((uint32_t) (members[i] >> 32) >> 10) & 0x7FFu], 1u);
        __syncthreads();
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001FFC00u;
        want = sm.need;
    }
    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < bin_count; i += kTopThreads) {
            const uint32_t key = (uint32_t) (members[i] >> 32);
            if ((key & mask) == pre) atomicAdd(&sm.hist[key & 0x3FFu], 1u);
        }
        __syncthreads();
        find_thr_bin_1024(sm, want);
        pre |= sm.thr_bin;
        mask = 0xFFFFFFFFu;
        want = sm.need;
    }

    // The members that are picked: above the threshold, or equal to it and among the first `want` of those by index.
    int ties_taken = 0, picked_base = 0;
    for (int base = 0; base < bin_count; base += kTopThreads) {
        const int i = base + tid;
        bool is_above = false, is_tie = false;
        if (i < bin_count) {
            const uint32_t km = (uint32_t) (members[i] >> 32) & mask;
            is_above = km > pre;
            is_tie = km == pre;
        }
        int all_ties = 0;
        const int tie_off = block_excl_scan(sm.wt, is_tie ? 1 : 0, all_ties);
        const bool keep = is_above || (is_tie && ties_taken + tie_off < (int) want);
        int total_keep = 0;
        const int keep_off = block_excl_scan(sm.wsum, keep ? 1 : 0, total_keep);
        if (keep) picked[picked_base + keep_off] = (int32_t) (uint32_t) members[i];
        ties_taken += all_ties;
        picked_base += total_keep;
        __syncthreads();
    }

    // Merge the two lists, each in index order: an entry's rank is its place in its own list plus the entries of the other list
    // before it.
    const int n_a = above_base, n_p = picked_base;
    for (int j = tid; j < n_a; j += kTopThreads) {
        const int32_t v = above[j];
        int lo = 0, hi = n_p;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (picked[mid] < v) lo = mid + 1; else hi = mid;
        }
        out(j + lo, (int64_t) v, 0u);
    }
    for (int j = tid; j < n_p; j += kTopThreads) {
        const int32_t v = picked[j];
        int lo = 0, hi = n_a;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (above[mid] < v) lo = mid + 1; else hi = mid;
        }
        out(j + lo, (int64_t) v, 0u);
    }
    return true;
}

// The same three passes over elements 0..total_valid that load4(element / 4, element, keys, valid) reads four at a time.
template <class Load4, class Out>
__device__ void top_select_loaded_stage(TopRadixShared& sm, int64_t total_valid, uint32_t take, Load4 load4, Out out) {
    if (take == 0u) return;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;

    auto scan_hist = [&](uint32_t cur_mask, uint32_t cur_pre, int shift, uint32_t bmask) {
        for (int64_t c0 = 0; c0 < total_valid; c0 += 4 * kTopThreads) {
            const int64_t i4 = (c0 >> 2) + tid;
            const int64_t bidx = i4 << 2;
            uint32_t ks[4];
            uint8_t vm = 0u;
            load4(i4, bidx, ks, vm);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool ok = (((vm >> q) & 1u) != 0u) && ((ks[q] & cur_mask) == cur_pre);
                hist_add_warp(sm.hist, ok, ok ? ((ks[q] >> shift) & bmask) : 0u, lane);
            }
        }
        __syncthreads();
    };

    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    __syncthreads();
    scan_hist(0u, 0u, 21, 0x7FFu);
    find_thr_bin_2048(sm, take);
    uint32_t pre = sm.thr_bin << 21;
    uint32_t mask = 0xFFE00000u;
    uint32_t want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 10, 0x7FFu);
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001FFC00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 0, 0x3FFu);
        find_thr_bin_1024(sm, want);
        pre |= sm.thr_bin;
        mask = 0xFFFFFFFFu;
        want = sm.need;
    }

    int ties_taken = 0, out_base = 0;
    for (int64_t c0 = 0; c0 < total_valid; c0 += 4 * kTopThreads) {
        const int64_t i4 = (c0 >> 2) + tid;
        const int64_t bidx = i4 << 2;
        uint32_t ks[4];
        uint8_t vm = 0u;
        load4(i4, bidx, ks, vm);
        emit_4x_ordered(sm, ks, vm, bidx, pre, mask, want, ties_taken, out_base, out);
    }
}

// Fast 3-pass (11+11+10 bit) top-k over contiguous packed uint64_t candidates ((order_key << 32) | orig_pos).
// When chunk >= top_k, all valid entries are strictly contiguous in [0, total_valid).
template <class Out>
__device__ void top_select_cand_stage(TopRadixShared& sm, const uint64_t* __restrict__ cr, int64_t total_valid,
                                      uint32_t take, Out out) {
    const ulonglong2* __restrict__ cr2 = reinterpret_cast<const ulonglong2*>(cr);
    const bool aligned16 = (((uintptr_t) cr) & 15u) == 0u;
    const int64_t n4 = total_valid >> 2;

    auto load4 = [&](int64_t i4, int64_t bidx, uint32_t (&ks)[4], uint8_t& vm) {
        if (aligned16 && i4 < n4) {
            const ulonglong2 a = cr2[2 * i4];
            const ulonglong2 b = cr2[2 * i4 + 1];
            ks[0] = (uint32_t) (a.x >> 32);
            ks[1] = (uint32_t) (a.y >> 32);
            ks[2] = (uint32_t) (b.x >> 32);
            ks[3] = (uint32_t) (b.y >> 32);
            vm = 0xFu;
        } else {
            vm = 0u;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (bidx + q < total_valid) {
                    ks[q] = (uint32_t) (cr[bidx + q] >> 32);
                    vm |= (uint8_t) (1u << q);
                } else {
                    ks[q] = 0u;
                }
            }
        }
    };

    top_select_loaded_stage(sm, total_valid, take, load4, out);
}

// ---- a long row split into chunks of kTopChunkKeys keys with one cutoff ------------------------------------------------
// Selecting each chunk's own top_k leaves top_k candidates a chunk, a quarter of all keys, for the merge. Here the chunks first
// count their keys in the kCutBins bins of cut_bin, a chunk then adds up the row's counts, finds the bin the row's top_k-th key is
// in and passes on only its keys from that bin up. A chunk with more than top_k of those passes on its own top_k. Either way
// every selected key is among the candidates, in position order, so the exact select over them is the select over the row.
constexpr int kCutBins = 1024, kCutMantissaBits = 5;
constexpr uint32_t kCutLow = (0x80000000u | ((127u - 20u) << 23)) >> (23 - kCutMantissaBits);   // the order key of 2^-20, shifted

// A monotone bin of an order key: 32 bins an octave from 2^-20 to 2^12, bin 0 all below, the last bin all above.
__device__ __forceinline__ uint32_t cut_bin(uint32_t key) {
    const uint32_t b = key >> (23 - kCutMantissaBits);
    return b <= kCutLow ? 0u : min(b - kCutLow, (uint32_t) kCutBins - 1u);
}

__device__ __forceinline__ void cut_count_stage(TopRadixShared& sm, const float* __restrict__ s, int n, uint16_t* __restrict__ hist) {
    const int tid = (int) threadIdx.x;
    static_assert(kCutBins == kTopThreads, "a thread a bin");
    uint32_t rk0[4], rk1[4];
    uint8_t vm0, vm1;
    load_reg8k(s, n, rk0, vm0, rk1, vm1);
    sm.hist[tid] = 0u;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((vm0 >> q) & 1u) atomicAdd(&sm.hist[cut_bin(rk0[q])], 1u);
        if ((vm1 >> q) & 1u) atomicAdd(&sm.hist[cut_bin(rk1[q])], 1u);
    }
    __syncthreads();
    hist[tid] = (uint16_t) sm.hist[tid];
}

// `hists`: the row's `used` chunk histograms. The chunk's candidates ((order key << 32) | position) into `cand`, their count returned.
__device__ __forceinline__ int cut_filter_stage(TopRadixShared& sm, const float* __restrict__ s, int n, uint32_t first_pos,
                                                const uint16_t* __restrict__ hists, int used, uint32_t top_k,
                                                uint64_t* __restrict__ cand) {
    const int tid = (int) threadIdx.x;
    uint32_t rk0[4], rk1[4];
    uint8_t vm0, vm1;
    load_reg8k(s, n, rk0, vm0, rk1, vm1);
    uint32_t sum = 0;
    for (int c = 0; c < used; ++c) sum += hists[(size_t) c * kCutBins + tid];
    sm.hist[tid] = sum;
    __syncthreads();
    find_thr_bin_1024(sm, top_k);
    const uint32_t cut = sm.thr_bin;
    uint32_t k0 = 0, k1 = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (((vm0 >> q) & 1u) && cut_bin(rk0[q]) >= cut) k0 |= 1u << q;
        if (((vm1 >> q) & 1u) && cut_bin(rk1[q]) >= cut) k1 |= 1u << q;
    }
    int total = 0;
    const int off = block_excl_scan(sm.wsum, __popc(k0) | (__popc(k1) << 16), total);
    const int n0 = total & 0xFFFF, all = n0 + (total >> 16);
    __syncthreads();
    if (all > (int) top_k) {
        top_select_regs(sm, rk0, vm0, rk1, vm1, n, top_k,
                        [&](int rank, int64_t i, uint32_t k) { cand[rank] = ((uint64_t) k << 32) | (first_pos + (uint32_t) i); });
        return (int) top_k;
    }
    int o0 = off & 0xFFFF, o1 = n0 + (off >> 16);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((k0 >> q) & 1u) cand[o0++] = ((uint64_t) rk0[q] << 32) | (first_pos + (uint32_t) (tid * 4 + q));
        if ((k1 >> q) & 1u) cand[o1++] = ((uint64_t) rk1[q] << 32) | (first_pos + (uint32_t) ((tid + kTopThreads) * 4 + q));
    }
    return all;
}

struct CutPickShared {
    TopRadixShared radix;
    int32_t count[kTopMaxChunks];
    int32_t start[kTopMaxChunks + 1];
};

// The row's top_k over its chunks' candidate lists (list c: count[c] entries at cand + c * top_k), positions ascending into `sel`.
__device__ __forceinline__ void cut_pick_stage(CutPickShared& sh, const uint64_t* __restrict__ cand, const int* __restrict__ count,
                                               int used, uint32_t top_k, int32_t* __restrict__ sel) {
    const int tid = (int) threadIdx.x;
    if (tid < used) sh.count[tid] = count[tid];
    __syncthreads();
    if (tid <= used) {
        int before = 0;
        for (int c = 0; c < tid; ++c) before += sh.count[c];
        sh.start[tid] = before;
    }
    __syncthreads();
    const int total = sh.start[used];
    const auto entry = [&](int i) {   // the i-th candidate of the row
        int lo = 0, hi = used - 1;    // the last list that starts at or before i
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (sh.start[mid] <= i) lo = mid; else hi = mid - 1;
        }
        return cand[(size_t) lo * top_k + (i - sh.start[lo])];
    };
    if (total <= kTopChunkKeys) {
        uint32_t rk[2][4] = {}, at[2][4] = {};
        uint8_t vm[2] = {0u, 0u};
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int i = (tid + h * kTopThreads) * 4 + q;
                if (i < total) {
                    const uint64_t e = entry(i);
                    rk[h][q] = (uint32_t) (e >> 32), at[h][q] = (uint32_t) e;
                    vm[h] |= (uint8_t) (1u << q);
                }
            }
        top_select_regs(sh.radix, rk[0], vm[0], rk[1], vm[1], total, top_k, [&](int rank, int64_t i, uint32_t) {
            sel[rank] = (int32_t) at[i >= 4 * kTopThreads][(int) i & 3];
        });
        return;
    }
    // ties or a very flat row: more candidates than the registers hold
    top_select_loaded_stage(sh.radix, total, top_k,
                            [&](int64_t, int64_t first, uint32_t (&ks)[4], uint8_t& valid) {
                                valid = 0u;
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    ks[q] = 0u;
                                    if (first + q < total) {
                                        ks[q] = (uint32_t) (entry((int) first + q) >> 32);
                                        valid |= (uint8_t) (1u << q);
                                    }
                                }
                            },
                            [&](int rank, int64_t i, uint32_t) { sel[rank] = (int32_t) (uint32_t) entry((int) i); });
}

}  // namespace
}  // namespace basalt::models::mistral5
