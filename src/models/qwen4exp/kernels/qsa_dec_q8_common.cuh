// src/models/qwen4exp/kernels/qsa_dec_q8_common.cuh - device primitives for exact two-pass INT8-g16 decode QSA selection.
// Included by qsa_dec_q8.cu (compiled WITHOUT --use_fast_math for rigorous IEEE-754 directed rounding).
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa_dec_q8.hpp"
#include "qsa_select_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr float kAccFactor = 64.0f * 0x1p-23f;   // conservative FP32 accumulation slack over 128-dim dot + 5-step xor
constexpr float kAbsSlack = 1e-6f;               // subnormal / rounding floor
constexpr float kSumDown = 1.0f - 0x1p-21f;      // 4-head sum downward slack
constexpr float kSumUp = 1.0f + 0x1p-21f;        // 4-head sum upward slack
constexpr int kScanDepth = 8;                    // 8-deep cp.async pipeline per warp (1280 B/warp in flight)
constexpr int kRowU4 = 10;                       // 160 B / 16 B = 10 uint4 transfers per quantized block row
constexpr int kCandBuf = 16;                     // per-(warp, query) shared buffer before coalesced global atomicAdd
constexpr int kRescoreThreads = 256;             // 8 warps/CTA for multi-CTA FP32 rescore
constexpr int kRefThreads = 1024;                // 32 warps/CTA for sample_select / prep / emit
constexpr int kRefWarps = kRefThreads >> 5;      // 32 warps
constexpr int kCandPerThread = (kQsaDecQ8CandCap + kRefThreads - 1) / kRefThreads;
constexpr int kSampPerThread = (kQsaDecQ8SampleM + kRefThreads - 1) / kRefThreads;
constexpr int kSortCap = 1024;                   // power-of-2 shared bitonic sort capacity (>= max chosen blocks 516)
constexpr int kMaxSampleCtas = 64;               // max per-query CTAs for sample_eval (matches cta_bad[64])
constexpr int kSegPlanMaxQ8 = 256;
static_assert(kQsaDecQ8RowBytes == kRowU4 * 16, "INT8-g16 row must be 160 bytes (10 uint4)");
static_assert(kSegPlanMaxQ8 >= kQsaSegMaxRows, "q8 seg planner must hold a full batch window");
static_assert(kQsaDecQ8CandCap <= 65535, "uint16_t uncertain index requires cand_cap <= 65535");
static_assert(kQsaDecQ8SampleM <= kQsaDecQ8CandCap, "sample buffer aliases cand_blk");
static_assert(kCandPerThread <= 32, "valid_mask is uint32_t");
static_assert(kSampPerThread <= 32, "valid_mask is uint32_t");

struct alignas(64) QueryMeta {
    float qn[4];
    float F;
    int32_t q8_safe;
    int32_t mode;            // -1: identity (n_kv <= width), 0: FP32 path, 1: INT8-g16 two-pass
    int32_t cnt_cells_ge_F;
    int32_t cand_cnt;
    int32_t bad;
    int32_t unc_n;
    int32_t need_fallback;
    int32_t sample_n;
    int32_t sample_ctas;
    int32_t pad[2];
    uint8_t cta_bad[kMaxSampleCtas];
};
static_assert(sizeof(QueryMeta) == 128, "QueryMeta must be 128 bytes");

__device__ __forceinline__ QueryMeta* query_meta(void* scratch, int64_t qi) {
    return reinterpret_cast<QueryMeta*>(reinterpret_cast<uint8_t*>(scratch) + (size_t) qi * kQsaDecQ8QueryBytes);
}
__device__ __forceinline__ uint32_t* query_samp(void* scratch, int64_t qi) {
    return reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(scratch) + (size_t) qi * kQsaDecQ8QueryBytes + 128u);
}
__device__ __forceinline__ int32_t* query_cand_blk(void* scratch, int64_t qi) {
    return reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(scratch) + (size_t) qi * kQsaDecQ8QueryBytes + 128u);
}
__device__ __forceinline__ float* query_cand_L(void* scratch, int64_t qi) {
    return reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + (size_t) qi * kQsaDecQ8QueryBytes +
                                    128u + (size_t) kQsaDecQ8CandCap * 4u);
}
__device__ __forceinline__ float* query_cand_U(void* scratch, int64_t qi) {
    return reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + (size_t) qi * kQsaDecQ8QueryBytes +
                                    128u + (size_t) kQsaDecQ8CandCap * 8u);
}
__device__ __forceinline__ uint16_t* query_unc_idx(void* scratch, int64_t qi) {
    return reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(scratch) + (size_t) qi * kQsaDecQ8QueryBytes +
                                       128u + (size_t) kQsaDecQ8CandCap * 12u);
}

__device__ __forceinline__ float key_to_float(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__device__ __forceinline__ void cp_async16_q8(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}
__device__ __forceinline__ void cp_async_commit_q8() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait_q8() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// Transposed butterfly xor reduction (bit-identical to qsa_select_seg.cuh::XorTree).
template <int C, int O>
struct XorTreeQ8 {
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
        XorTreeQ8<(C > 1 ? C / 2 : 1), O / 2>::run(x, lane);
    }
};
template <int C>
struct XorTreeQ8<C, 0> {
    static __device__ __forceinline__ void run(float*, int) {}
};

// Unpack one 160-byte INT8-g16 row (from SMEM or global): 128 B char4 codes, 16 B 8x fp16 scales, 4 B precomputed rn_eff.
__device__ __forceinline__ void load_q8_g16_row(const uint8_t* row, int lane, float4& k4, float& rn_eff) {
    const char4 c = reinterpret_cast<const char4*>(row)[lane];
    const uint16_t sbits = reinterpret_cast<const uint16_t*>(row + 128)[lane >> 2];
    rn_eff = *reinterpret_cast<const float*>(row + 144);
    const float sc = __half2float(__ushort_as_half(sbits));
    k4 = make_float4((float) c.x * sc, (float) c.y * sc, (float) c.z * sc, (float) c.w * sc);
}

// Exact bit-for-bit block_scores_kernel FP32 score for 1 query (4 heads in registers) and 1 block in a warp.
__device__ __forceinline__ float fp32_block_score_1q(const float* key, const float4 q0, const float4 q1,
                                                     const float4 q2, const float4 q3, int lane) {
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    float d0 = k4.x * q0.x + k4.y * q0.y + k4.z * q0.z + k4.w * q0.w;
    float d1 = k4.x * q1.x + k4.y * q1.y + k4.z * q1.z + k4.w * q1.w;
    float d2 = k4.x * q2.x + k4.y * q2.y + k4.z * q2.z + k4.w * q2.w;
    float d3 = k4.x * q3.x + k4.y * q3.y + k4.z * q3.z + k4.w * q3.w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, o);
        d1 += __shfl_xor_sync(0xffffffffu, d1, o);
        d2 += __shfl_xor_sync(0xffffffffu, d2, o);
        d3 += __shfl_xor_sync(0xffffffffu, d3, o);
    }
    float sc = 0.0f;
    sc += d0 > 0.0f ? d0 : 0.0f;
    sc += d1 > 0.0f ? d1 : 0.0f;
    sc += d2 > 0.0f ? d2 : 0.0f;
    sc += d3 > 0.0f ? d3 : 0.0f;
    return sc;
}

// Warp-parallel exclusive scan across 1024 threads (32 warps).
__device__ __forceinline__ int block_excl_scan_1024(int v, int* s_warp) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = s_warp[lane];
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    __syncthreads();
    return r;
}

// Warp 0 selects the largest digit d in 0..255 with above + sum_{j>=d} bins[j] >= target_w (0 if none).
__device__ __forceinline__ void choose_topk_digit_1024(const int* bins, int target_w, int above,
                                                       int& s_digit, int& s_above) {
    const int lane = threadIdx.x & 31;
    int h[8], loc = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { h[i] = bins[lane * 8 + i]; loc += h[i]; }
    int sfx = loc;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(0xffffffffu, sfx, o);
        if (lane + o < 32) sfx += y;
    }
    int cum = above + sfx - loc;
    int d = -1, ca = 0;
#pragma unroll
    for (int i = 7; i >= 0; --i) {
        if (d < 0 && cum + h[i] >= target_w) { d = lane * 8 + i; ca = cum; }
        cum += h[i];
    }
    const unsigned hit = __ballot_sync(0xffffffffu, d >= 0);
    if (hit) {
        const int src = 31 - __clz((int) hit);
        d = __shfl_sync(0xffffffffu, d, src);
        ca = __shfl_sync(0xffffffffu, ca, src);
    } else {
        d = 0;
        ca = above + sfx - h[0];
    }
    if (lane == 0) { s_digit = d; s_above = ca; }
}

// 4-pass 8-bit register-cached radix select across 1024 threads with private per-warp histograms (zero SMEM atomics,
// zero global memory reads). Each thread holds up to PER keys (valid_mask bit j indicates slot j is active; when
// !UNIT, slot j == tail_j carries weight w_tail and all other active slots carry weight R).
template <int PER, bool UNIT>
__device__ __forceinline__ uint32_t cta_radix_select_reg(const uint32_t (&keys)[PER], uint32_t valid_mask,
                                                         int active_iters, int tail_j, int w_tail, int target_w,
                                                         int (&hist)[kRefWarps][256], int& s_digit, int& s_above) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            if (j >= active_iters) break;
            const bool hit = (((valid_mask >> j) & 1u) != 0u) && ((keys[j] & hi_mask) == (prefix & hi_mask));
            const int d = (int) ((keys[j] >> shift) & 255u);
            const bool uniform_w = hit && (UNIT || j != tail_j);
            const int g = uniform_w ? d : 256;
            const unsigned grp = __match_any_sync(0xffffffffu, g);
            if (g < 256 && lane == __ffs(grp) - 1) hist[warp][d] += (UNIT ? 1 : R) * __popc(grp);
            if constexpr (!UNIT) {
                const bool is_tail = hit && (j == tail_j);
                if (__any_sync(0xffffffffu, is_tail)) {
                    __syncwarp();
                    if (is_tail) hist[warp][d] += w_tail;
                    __syncwarp();
                }
            }
        }
        __syncthreads();
        if (t < 256) {
            int sum = 0;
#pragma unroll
            for (int w2 = 0; w2 < kRefWarps; ++w2) sum += hist[w2][t];
            hist[0][t] = sum;
        }
        __syncthreads();
        if (warp == 0) choose_topk_digit_1024(hist[0], target_w, above, s_digit, s_above);
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    return prefix;
}

__device__ __forceinline__ int next_pow2_cap(int n) {
    if (n <= 1) return 1;
    int p = 2;
    while (p < n && p < kSortCap) p <<= 1;
    return p;
}

// Warp-register + ping-pong SMEM bitonic sort of `n_pow2` (power of 2, <= 1024) uint32_t values ascending using 1024
// threads (1 element per thread). Stages stride <= 16 use zero __syncthreads(); outer stages use 1 sync per stride
// (10 syncs for <= 512 items, 15 syncs for 1024 items). Returns thread t's sorted value in register.
__device__ __forceinline__ uint32_t cta_bitonic_sort_1024(uint32_t* buf0, uint32_t* buf1, int n_pow2) {
    const int t = threadIdx.x;
    const bool act = t < n_pow2;
    uint32_t v = act ? buf0[t] : 0xffffffffu;
    if (n_pow2 <= 1) return v;

    auto warp_bitonic = [&](int size, int start_stride) {
        const bool asc = ((t & size) == 0);
        for (int s = start_stride; s > 0; s >>= 1) {
            const uint32_t p = __shfl_xor_sync(0xffffffffu, v, s);
            const bool keep_min = (asc == ((t & s) == 0));
            v = keep_min ? (v < p ? v : p) : (v > p ? v : p);
        }
    };

    for (int size = 2; size <= 32 && size <= n_pow2; size <<= 1) warp_bitonic(size, size >> 1);

    int cur = 0;
    for (int size = 64; size <= n_pow2; size <<= 1) {
        const bool asc = ((t & size) == 0);
        for (int stride = size >> 1; stride >= 32; stride >>= 1) {
            uint32_t* cur_buf = (cur == 0) ? buf0 : buf1;
            if (act) cur_buf[t] = v;
            __syncthreads();
            if (act) {
                const uint32_t p = cur_buf[t ^ stride];
                const bool keep_min = (asc == ((t & stride) == 0));
                v = keep_min ? (v < p ? v : p) : (v > p ? v : p);
            }
            cur ^= 1;
        }
        warp_bitonic(size, 16);
    }
    return v;
}

// Exact 1024-thread block_topk over `scores[0..min(n_bid, max_blocks - 1)]` (short context & fallback).
// Uses per-warp histograms (zero SMEM atomics) and caches keys in registers when nb <= 16384 (<= 64K cells).
__device__ void cta_block_topk_from_scores_1024(const float* sc, int n_kv, int n_bid, int max_blocks, int width,
                                                int32_t* out, uint32_t (&keys)[kCandPerThread],
                                                int (&hist)[kRefWarps][256], int* s_warp,
                                                int& s_digit, int& s_above) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int nb = (n_bid < max_blocks) ? (n_bid + 1) : max_blocks;
    const int w_tail = n_kv - n_bid * R;
    auto weight = [&](int b) -> int { return b < n_bid ? R : w_tail; };

    uint32_t prefix = 0;
    int above = 0;
    if (nb <= kRefThreads * kCandPerThread) {
        const int per = (nb + kRefThreads - 1) / kRefThreads;
        const int b0 = t * per;
        const int b1 = (b0 + per < nb) ? (b0 + per) : nb;
        uint32_t vmask = 0u;
        int tail_j = -1;
#pragma unroll
        for (int j = 0; j < kCandPerThread; ++j) {
            const int b = b0 + j;
            if (b < b1) {
                const int w = weight(b);
                if (w > 0) {
                    keys[j] = order_key(sc[b]);
                    vmask |= (1u << j);
                    if (b == n_bid) tail_j = j;
                } else {
                    keys[j] = 0u;
                }
            } else {
                keys[j] = 0u;
            }
        }
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
            __syncwarp();
            const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
            for (int j = 0; j < kCandPerThread; ++j) {
                if (j >= per) break;
                const bool hit = (((vmask >> j) & 1u) != 0u) && ((keys[j] & hi_mask) == (prefix & hi_mask));
                const int d = (int) ((keys[j] >> shift) & 255u);
                const bool uniform_w = hit && (j != tail_j);
                const int g = uniform_w ? d : 256;
                const unsigned grp = __match_any_sync(0xffffffffu, g);
                if (g < 256 && lane == __ffs(grp) - 1) hist[warp][d] += R * __popc(grp);
                const bool is_tail = hit && (j == tail_j);
                if (__any_sync(0xffffffffu, is_tail)) {
                    __syncwarp();
                    if (is_tail) hist[warp][d] += w_tail;
                    __syncwarp();
                }
            }
            __syncthreads();
            if (t < 256) {
                int sum = 0;
#pragma unroll
                for (int w2 = 0; w2 < kRefWarps; ++w2) sum += hist[w2][t];
                hist[0][t] = sum;
            }
            __syncthreads();
            if (warp == 0) choose_topk_digit_1024(hist[0], width, above, s_digit, s_above);
            __syncthreads();
            prefix |= (uint32_t) s_digit << shift;
            above = s_above;
            __syncthreads();
        }
        const uint32_t thr = prefix;
        const int eq_budget = width - above;
        int gt = 0, eq = 0;
#pragma unroll
        for (int j = 0; j < kCandPerThread; ++j) {
            if (j >= per) break;
            if (((vmask >> j) & 1u) == 0u) continue;
            const int w = (j == tail_j) ? w_tail : R;
            if (keys[j] > thr) gt += w;
            else if (keys[j] == thr) eq += w;
        }
        const int eq_before = block_excl_scan_1024(eq, s_warp);
        int my_eq = eq_budget - eq_before;
        if (my_eq < 0) my_eq = 0;
        if (my_eq > eq) my_eq = eq;
        int wpos = block_excl_scan_1024(gt + my_eq, s_warp);
        int eq_left = my_eq;
#pragma unroll
        for (int j = 0; j < kCandPerThread; ++j) {
            if (j >= per) break;
            if (((vmask >> j) & 1u) == 0u) continue;
            const int b = b0 + j;
            const int w = (j == tail_j) ? w_tail : R;
            if (keys[j] > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = b * R + c;
            } else if (keys[j] == thr) {
                for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = b * R + c;
            }
        }
        return;
    }

    // Wide path (> 16,384 blocks, rare fallback): coalesced per-warp histograms matching block_topk_wide_kernel.
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int b0 = 0; b0 < nb; b0 += kRefThreads) {
            const int b = b0 + t;
            const int w = b < nb ? weight(b) : 0;
            const uint32_t k = w ? order_key(sc[b]) : 0u;
            const bool hit = (w > 0) && ((k & hi_mask) == (prefix & hi_mask));
            const int d = (int) ((k >> shift) & 255u);
            const bool uniform_w = hit && (w == R);
            const int g = uniform_w ? d : 256;
            const unsigned grp = __match_any_sync(0xffffffffu, g);
            if (g < 256 && lane == __ffs(grp) - 1) hist[warp][d] += R * __popc(grp);
            const bool is_tail = hit && !uniform_w;
            if (__any_sync(0xffffffffu, is_tail)) {
                __syncwarp();
                if (is_tail) hist[warp][d] += w;
                __syncwarp();
            }
        }
        __syncthreads();
        if (t < 256) {
            int sum = 0;
#pragma unroll
            for (int w2 = 0; w2 < kRefWarps; ++w2) sum += hist[w2][t];
            hist[0][t] = sum;
        }
        __syncthreads();
        if (warp == 0) choose_topk_digit_1024(hist[0], width, above, s_digit, s_above);
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    const int per_w = (nb + kRefThreads - 1) / kRefThreads;
    const int w0 = warp * 32 * per_w;
    int gt = 0, eq = 0;
    for (int b = w0 + lane; b < nb && b < w0 + 32 * per_w; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    int* s_gt = &hist[0][0];
    int* s_eq = &hist[0][32];
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (t == 0) {
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < kRefWarps; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int r0 = w0; r0 < nb && r0 < w0 + 32 * per_w; r0 += 32) {
        const int b = r0 + lane;
        const int w = b < nb ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
        int pe = my_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = b * R + c;
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}

}  // namespace
}  // namespace basalt::kernels
