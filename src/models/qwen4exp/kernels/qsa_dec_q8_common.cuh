// src/models/qwen4exp/kernels/qsa_dec_q8_common.cuh - device primitives for exact two-pass INT7-g32 decode QSA selection.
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
constexpr int kScanDepth = 4;                    // 4-deep cp.async pipeline per warp (512 B SMEM/warp)
constexpr int kCandBuf = 16;                     // per-(warp, query) shared buffer before coalesced global atomicAdd
constexpr int kSampleThreads = 128;              // 4 warps/CTA for multi-CTA sample_eval
constexpr int kRefThreads = 256;                 // 8 warps/CTA for select / prep / rescore / emit
constexpr int kSortCap = 1024;                   // power-of-2 shared bitonic sort capacity (>= max chosen blocks 516)
constexpr int kMaxSampleCtas = 64;               // max per-query CTAs for sample_eval (matches cta_bad[64])
constexpr int kSegPlanMaxQ8 = 256;
static_assert(kSegPlanMaxQ8 >= kQsaSegMaxRows, "q8 seg planner must hold a full batch window");
static_assert(kQsaDecQ8CandCap <= 65535, "uint16_t uncertain index requires cand_cap <= 65535");
static_assert(kQsaDecQ8SampleM <= kQsaDecQ8CandCap, "sample buffer aliases cand_blk");

struct alignas(64) QueryMeta {
    float qn[4];
    float F;
    int32_t q8_safe;
    int32_t mode;            // -1: identity (n_kv <= width), 0: FP32 path, 1: INT7-g32 two-pass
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

__device__ __forceinline__ int bfe_s7(uint32_t bits, uint32_t pos) {
    int out;
    asm("bfe.s32 %0, %1, %2, 7;" : "=r"(out) : "r"(bits), "r"(pos));
    return out;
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

// Unpack one 128-byte INT7-g32 block held as one uint32_t word per lane (`raw` = row_u32[lane]).
// Words 0..27 hold 4 groups x 7 uint32 words of tightly packed signed 7-bit codes (28 bits/lane).
// Words 28..31 hold (s0|s1<<16), (s2|s3<<16), float rnorm, float knorm.
__device__ __forceinline__ void unpack_q7_word(uint32_t raw, int lane, float4& k4, float& rnorm, float& knorm) {
    const int g = lane >> 3;
    const int gl = lane & 7;
    const int w_lo = (gl == 0) ? 0 : (gl - 1);
    const int w_hi = (gl < 7) ? gl : 6;
    const uint32_t lo = __shfl_sync(0xffffffffu, raw, g * 7 + w_lo);
    const uint32_t hi = __shfl_sync(0xffffffffu, raw, g * 7 + w_hi);
    const uint32_t p28 = (gl == 0) ? lo : __funnelshift_r(lo, hi, 32u - (uint32_t) (gl * 4));

    const uint32_t m0 = __shfl_sync(0xffffffffu, raw, 28);
    const uint32_t m1 = __shfl_sync(0xffffffffu, raw, 29);
    rnorm = __uint_as_float(__shfl_sync(0xffffffffu, raw, 30));
    knorm = __uint_as_float(__shfl_sync(0xffffffffu, raw, 31));

    const uint32_t spair = (lane & 16) ? m1 : m0;
    const uint16_t sbits = (uint16_t) ((lane & 8) ? (spair >> 16) : (spair & 0xffffu));
    const float sc = __half2float(__ushort_as_half(sbits));
    k4 = make_float4((float) bfe_s7(p28, 0) * sc, (float) bfe_s7(p28, 7) * sc,
                     (float) bfe_s7(p28, 14) * sc, (float) bfe_s7(p28, 21) * sc);
}

// Single-query exact lower/upper score enclosure from one coalesced 128-byte INT7-g32 row.
__device__ __forceinline__ void q7_block_bounds_1q(const uint8_t* q8_row, const float4 q0, const float4 q1,
                                                   const float4 q2, const float4 q3, const float* qn, int lane,
                                                   float& L_out, float& U_out, bool& ok) {
    const uint32_t raw = reinterpret_cast<const uint32_t*>(q8_row)[lane];
    float4 k4;
    float rnorm, knorm;
    unpack_q7_word(raw, lane, k4, rnorm, knorm);
    const bool norm_ok = (rnorm <= FLT_MAX) && (knorm <= FLT_MAX) && (rnorm >= 0.0f) && (knorm >= 0.0f);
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
    const float rn_eff = __fmaf_ru(kAccFactor, knorm, rnorm);
    auto head_lu = [&](float d, float qnh, float& l_h, float& u_h, bool& hok) {
        const float eps = __fmaf_ru(rn_eff, qnh, kAbsSlack);
        if (!(fabsf(d) <= FLT_MAX) || !(eps <= FLT_MAX)) { hok = false; l_h = 0.0f; u_h = 0.0f; return; }
        l_h = fmaxf(0.0f, __fsub_rd(d, eps));
        u_h = fmaxf(0.0f, __fadd_ru(d, eps));
    };
    ok = norm_ok;
    float l0, u0, l1, u1, l2, u2, l3, u3;
    head_lu(d0, qn[0], l0, u0, ok);
    head_lu(d1, qn[1], l1, u1, ok);
    head_lu(d2, qn[2], l2, u2, ok);
    head_lu(d3, qn[3], l3, u3, ok);
    L_out = __fmul_rd(__fadd_rd(__fadd_rd(__fadd_rd(l0, l1), l2), l3), kSumDown);
    U_out = __fmul_ru(__fadd_ru(__fadd_ru(__fadd_ru(u0, u1), u2), u3), kSumUp);
    if (!(L_out <= FLT_MAX) || !(U_out <= FLT_MAX)) ok = false;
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

// 4-pass 8-bit warp-aggregated radix select over n entries (256 threads/CTA).
__device__ uint32_t cta_radix_select(const uint32_t* ukeys, const float* fvals, const int32_t* blks, int n,
                                     int target_w, bool unit, int n_bid, int w_tail, int* hist, int* s_misc) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i0 = 0; i0 < n; i0 += kRefThreads) {
            const int i = i0 + t;
            bool valid = i < n;
            int w = 1;
            uint32_t k = 0u;
            if (valid) {
                if (unit) {
                    k = ukeys[i];
                } else {
                    const int b = blks[i];
                    if (b < 0) {
                        valid = false;
                    } else {
                        w = b < n_bid ? R : w_tail;
                        if (w == 0) valid = false;
                        else k = order_key(fvals[i]);
                    }
                }
            }
            const bool hit = valid && ((k & hi_mask) == (prefix & hi_mask));
            const int d = (int) ((k >> shift) & 255u);
            const bool uniform_w = hit && (unit || w == R);
            const int g = uniform_w ? d : 256;
            const unsigned grp = __match_any_sync(0xffffffffu, g);
            if (g < 256 && lane == __ffs(grp) - 1) atomicAdd(&hist[d], (unit ? 1 : R) * __popc(grp));
            if (hit && !uniform_w) atomicAdd(&hist[d], w);
        }
        __syncthreads();
        if (warp == 0) {
            int v[8], local = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = hist[lane * 8 + j]; local += v[j]; }
            int suf = local;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += y;
            }
            int cum = above + suf - local, best = -1, best_cum = 0;
#pragma unroll
            for (int j = 7; j >= 0; --j) {
                const int dd = lane * 8 + j;
                if (best < 0 && dd >= 1 && cum + v[j] >= target_w) { best = dd; best_cum = cum; }
                cum += v[j];
            }
            const unsigned m = __ballot_sync(0xffffffffu, best >= 0);
            const int top = m ? 31 - __clz((int) m) : 0;
            const int dsel = __shfl_sync(0xffffffffu, best, top);
            const int csel = __shfl_sync(0xffffffffu, best_cum, top);
            const int all = __shfl_sync(0xffffffffu, suf, 0);
            const int h0 = __shfl_sync(0xffffffffu, v[0], 0);
            if (lane == 0) {
                s_misc[0] = m ? dsel : 0;
                s_misc[1] = m ? csel : above + all - h0;
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_misc[0] << shift;
        above = s_misc[1];
        __syncthreads();
    }
    return prefix;
}

// Parallel bitonic sort of `n_pow2` (power of 2, <= kSortCap) uint32_t values ascending using 256 threads.
__device__ void cta_bitonic_sort(uint32_t* arr, int n_pow2) {
    if (n_pow2 <= 1) return;
    const int t = threadIdx.x;
    const int half = n_pow2 >> 1;
    for (int size = 2; size <= n_pow2; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int pair = t; pair < half; pair += kRefThreads) {
                const int block = pair / stride;
                const int off = pair % stride;
                const int i = block * (stride << 1) + off;
                const int j = i + stride;
                const bool asc = ((i & size) == 0);
                const uint32_t a = arr[i], b = arr[j];
                if ((a > b) == asc) {
                    arr[i] = b;
                    arr[j] = a;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ int next_pow2_cap(int n) {
    if (n <= 1) return 1;
    int p = 2;
    while (p < n && p < kSortCap) p <<= 1;
    return p;
}

// Warp-parallel exclusive scan of 256 int32 values in shared memory (256 threads/CTA).
__device__ __forceinline__ void cta_excl_scan256(int* arr, int* s_warp_tot) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int v = arr[t];
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp_tot[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < 8 ? s_warp_tot[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        if (lane < 8) s_warp_tot[lane] = z - w;
    }
    __syncthreads();
    arr[t] = s_warp_tot[warp] + x - v;
}

// Exact warp-aggregated block_topk over `scores[0..min(n_bid, max_blocks - 1)]` (short context & fallback, 256 threads).
__device__ void cta_block_topk_from_scores(const float* sc, int n_kv, int n_bid, int max_blocks, int width,
                                           int32_t* out, int* hist, int* s_a, int* s_b, int* s_misc, int* s_wt) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int nb = (n_bid < max_blocks) ? (n_bid + 1) : max_blocks;
    const int w_tail = n_kv - n_bid * R;
    const int per = (nb + kRefThreads - 1) / kRefThreads;
    const int b0 = t * per;
    const int b1 = (b0 + per < nb) ? (b0 + per) : nb;
    auto weight = [&](int b) -> int { return b < n_bid ? R : w_tail; };

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i0 = 0; i0 < nb; i0 += kRefThreads) {
            const int b = i0 + t;
            bool valid = b < nb;
            int w = 0;
            uint32_t k = 0u;
            if (valid) {
                w = weight(b);
                if (w == 0) valid = false;
                else k = order_key(sc[b]);
            }
            const bool hit = valid && ((k & hi_mask) == (prefix & hi_mask));
            const int d = (int) ((k >> shift) & 255u);
            const bool uniform_w = hit && (w == R);
            const int g = uniform_w ? d : 256;
            const unsigned grp = __match_any_sync(0xffffffffu, g);
            if (g < 256 && lane == __ffs(grp) - 1) atomicAdd(&hist[d], R * __popc(grp));
            if (hit && !uniform_w) atomicAdd(&hist[d], w);
        }
        __syncthreads();
        if (warp == 0) {
            int v[8], local = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = hist[lane * 8 + j]; local += v[j]; }
            int suf = local;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += y;
            }
            int cum = above + suf - local, best = -1, best_cum = 0;
#pragma unroll
            for (int j = 7; j >= 0; --j) {
                const int dd = lane * 8 + j;
                if (best < 0 && dd >= 1 && cum + v[j] >= width) { best = dd; best_cum = cum; }
                cum += v[j];
            }
            const unsigned m = __ballot_sync(0xffffffffu, best >= 0);
            const int top = m ? 31 - __clz((int) m) : 0;
            const int dsel = __shfl_sync(0xffffffffu, best, top);
            const int csel = __shfl_sync(0xffffffffu, best_cum, top);
            const int all = __shfl_sync(0xffffffffu, suf, 0);
            const int h0 = __shfl_sync(0xffffffffu, v[0], 0);
            if (lane == 0) {
                s_misc[0] = m ? dsel : 0;
                s_misc[1] = m ? csel : above + all - h0;
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_misc[0] << shift;
        above = s_misc[1];
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    cta_excl_scan256(s_b, s_wt);
    const int eq_before = s_b[t];
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    s_a[t] = gt + my_eq;
    __syncthreads();
    cta_excl_scan256(s_a, s_wt);
    int wpos = s_a[t];
    int eq_left = my_eq;
    for (int b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = b * R + c;
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = b * R + c;
        }
    }
}

}  // namespace
}  // namespace basalt::kernels
