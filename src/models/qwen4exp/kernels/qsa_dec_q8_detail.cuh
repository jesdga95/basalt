// src/models/qwen4exp/kernels/qsa_dec_q8_detail.cuh - device primitives and Stage 3 refinement/emit kernels for exact
// two-pass INT8-g16 decode QSA block selection. Included by qsa_dec_q8.cu (built WITHOUT --use_fast_math for rigorous
// IEEE-754 directed rounding).
#pragma once

#include "basalt/kernels/pdl.hpp"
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
constexpr int kPrepThreads = 256;                // 8 warps/CTA for sample_select & fused 2-pass bf16 prep
constexpr int kPrepWarps = kPrepThreads >> 5;
constexpr int kRescoreThreads = 256;             // 8 warps/CTA for multi-CTA FP32 rescore
constexpr int kEmitThreads = 512;                // 16 warps/CTA for final exact top-k emit + warp-shuffle bitonic sort
constexpr int kEmitWarps = kEmitThreads >> 5;
constexpr int kSampPerThread = (kQsaDecQ8SampleM + kPrepThreads - 1) / kPrepThreads;
constexpr int kPrepRegCap = 4096, kPrepPerThread = kPrepRegCap / kPrepThreads;
constexpr int kEmitRegCap = 4096, kEmitPerThread = kEmitRegCap / kEmitThreads;
constexpr int kSortCap = 1024;                   // power-of-2 shared bitonic sort capacity (width=2051 -> <=513 blocks)
constexpr int kMaxSampleCtas = 64;               // max per-query CTAs for sample_eval (matches cta_bad[64])
constexpr int kSegPlanMaxQ8 = 256;
static_assert(kQsaDecQ8RowBytes == kRowU4 * 16, "INT8-g16 row must be 160 bytes (10 uint4)");
static_assert(kQsaDecQ8ChunkBlocks == 64, "q8_row_ptr shifts by 6");
static_assert(kSegPlanMaxQ8 >= kQsaSegMaxRows, "q8 seg planner must hold a full batch window");
static_assert(kQsaDecQ8CandCap <= 65535, "uint16_t uncertain index requires cand_cap <= 65535");
static_assert(kQsaDecQ8SampleM <= kQsaDecQ8CandCap, "sample buffer aliases cand_blk");
static_assert(kPrepPerThread <= 32 && kEmitPerThread <= 32 && kSampPerThread <= 32, "valid_mask is uint32_t");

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

// Unified row addressing for both contiguous (stride == 160 -> b * 160) and 64-block chunked interleaved
// (stride == 160 * layers -> 10 KiB contiguous per-layer chunks of 80 cache lines).
template <typename T>
__device__ __forceinline__ T* q8_row_ptr(T* base, int64_t stride, int64_t b) {
    return base + (b >> 6) * (stride << 6) + (b & 63) * kQsaDecQ8RowBytes;
}
__device__ __forceinline__ uint8_t* query_base(void* scratch, int64_t qi) {
    return reinterpret_cast<uint8_t*>(scratch) + (size_t) qi * kQsaDecQ8QueryBytes;
}
__device__ __forceinline__ QueryMeta* query_meta(void* scratch, int64_t qi) {
    return reinterpret_cast<QueryMeta*>(query_base(scratch, qi));
}
__device__ __forceinline__ uint32_t* query_samp(void* scratch, int64_t qi) {
    return reinterpret_cast<uint32_t*>(query_base(scratch, qi) + 128u);
}
__device__ __forceinline__ int32_t* query_cand_blk(void* scratch, int64_t qi) {
    return reinterpret_cast<int32_t*>(query_base(scratch, qi) + 128u);
}
__device__ __forceinline__ float* query_cand_L(void* scratch, int64_t qi) {
    return reinterpret_cast<float*>(query_base(scratch, qi) + 128u + (size_t) kQsaDecQ8CandCap * 4u);
}
__device__ __forceinline__ float* query_cand_U(void* scratch, int64_t qi) {
    return reinterpret_cast<float*>(query_base(scratch, qi) + 128u + (size_t) kQsaDecQ8CandCap * 8u);
}
__device__ __forceinline__ uint16_t* query_unc_idx(void* scratch, int64_t qi) {
    return reinterpret_cast<uint16_t*>(query_base(scratch, qi) + 128u + (size_t) kQsaDecQ8CandCap * 12u);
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

// Transposed butterfly xor reduction for NQ*4 heads over one key vector in a warp.
template <int NQ>
__device__ __forceinline__ float q8_warp_dot(const float4 k4, const float4 (&qr)[NQ][IDX_HEADS], int lane) {
    constexpr int V = NQ * IDX_HEADS;
    float x[V];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi)
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            const float4 q4 = qr[qi][h];
            x[qi * IDX_HEADS + h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        }
    XorTreeQ8<V, 16>::run(x, lane);
    return x[0];
}

// 4-head lane sum with exact IEEE rounding mode (-1: RD, 0: RN, +1: RU).
template <int STEP, int ROUND>
__device__ __forceinline__ float shfl_sum4(float v) {
    const float v1 = __shfl_down_sync(0xffffffffu, v, STEP);
    const float v2 = __shfl_down_sync(0xffffffffu, v, 2 * STEP);
    const float v3 = __shfl_down_sync(0xffffffffu, v, 3 * STEP);
    if constexpr (ROUND < 0) return __fadd_rd(__fadd_rd(__fadd_rd(v, v1), v2), v3);
    else if constexpr (ROUND > 0) return __fadd_ru(__fadd_ru(__fadd_ru(v, v1), v2), v3);
    else return ((v + v1) + v2) + v3;
}

template <int NQ>
__device__ __forceinline__ void load_qr(const float* q_idx, int rq0, int rlen, int lane, float4 (&qr)[NQ][IDX_HEADS]) {
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        const int qc = rq0 + (qi < rlen ? qi : rlen - 1);
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            qr[qi][h] = *reinterpret_cast<const float4*>(q_idx + ((size_t) qc * IDX_HEADS + h) * IDX_DIM + lane * 4);
    }
}

// Unpack one 160-byte INT8-g16 row (from SMEM or global): 128 B char4 codes, 16 B 8x fp16 scales, 4 B precomputed rn_eff.
__device__ __forceinline__ void load_q8_g16_row(const uint8_t* row, int lane, float4& k4, float& rn_eff) {
    const char4 c = reinterpret_cast<const char4*>(row)[lane];
    const uint16_t sbits = reinterpret_cast<const uint16_t*>(row + 128)[lane >> 2];
    rn_eff = *reinterpret_cast<const float*>(row + 144);
    const float sc = __half2float(__ushort_as_half(sbits));
    k4 = make_float4((float) c.x * sc, (float) c.y * sc, (float) c.z * sc, (float) c.w * sc);
}

// Group contiguous rows sharing the same slot (up to 8 per group); optionally accumulate block-reach prefix weights.
template <bool WEIGHTED>
__device__ __forceinline__ int seg_build_groups(int nq, const int32_t* row_slot, const int32_t* row_nb,
                                                const int32_t* row_mode, int64_t max_blocks,
                                                int32_t* s_slot, int32_t* s_rq0, int32_t* s_rlen, int64_t* s_prefix) {
    if constexpr (WEIGHTED) s_prefix[0] = 0;
    int m = 0, start = 0;
    int64_t top = -1, total = 0;
    bool any_act = false;
    for (int i = 0; i < nq; ++i) {
        if constexpr (WEIGHTED) {
            if (row_nb[i] > top) top = row_nb[i];
            any_act = any_act || (row_mode[i] >= 0);
        }
        if (i + 1 < nq && i + 1 - start < 8 && row_slot[i + 1] == row_slot[i]) continue;
        if constexpr (WEIGHTED) {
            const int64_t reach = (top + 1) < max_blocks ? (top + 1) : max_blocks;
            if (row_slot[i] >= 0 && any_act && reach > 0) {
                s_slot[m] = row_slot[i]; s_rq0[m] = start; s_rlen[m] = i + 1 - start;
                total += reach; s_prefix[++m] = total;
            }
            top = -1; any_act = false;
        } else if (row_slot[i] >= 0) {
            s_slot[m] = row_slot[i]; s_rq0[m] = start; s_rlen[m] = i + 1 - start; ++m;
        }
        start = i + 1;
    }
    return m;
}

// Assign CTAs across M active segment groups uniformly (prefix == nullptr) or proportional to prefix[k+1]/prefix[M].
__device__ __forceinline__ void seg_assign_cta(int M, const int64_t* prefix, int* s_end, int& first, int& local_bx,
                                               int& local_gx) {
    first = (int) blockIdx.x;
    local_bx = 0;
    local_gx = 1;
    if (M <= (int) gridDim.x) {
        const int rem = (int) gridDim.x - M;
        const int64_t tot = prefix != nullptr ? prefix[M] : (int64_t) M;
        for (int k = threadIdx.x; k < M; k += blockDim.x) {
            const int64_t num = prefix != nullptr ? prefix[k + 1] : (int64_t) (k + 1);
            s_end[k] = (k == M - 1) ? (int) gridDim.x : (k + 1) + (int) (((int64_t) rem * num) / tot);
        }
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
    return (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) + (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
}

__device__ __forceinline__ void rescore_full_row_fp32(const float* pooled, int64_t ps, const float* dead,
                                                      const float4 q0, const float4 q1, const float4 q2,
                                                      const float4 q3, int n_bid, int w_tail, int64_t max_blocks,
                                                      int w0, int wstride, int lane, float* sc_row) {
    const int lim = n_bid < (int) (max_blocks - 1) ? n_bid : (int) (max_blocks - 1);
    for (int b = w0; b <= lim; b += wstride) {
        const float* key = (b == n_bid) ? dead : pooled + (int64_t) b * ps;
        float sc = fp32_block_score_1q(key, q0, q1, q2, q3, lane);
        if (lane == 0) {
            if (b == n_bid && w_tail != 0) sc += 1e9f;
            sc_row[b] = sc;
        }
    }
}

// Warp-parallel exclusive scan across WARPS * 32 threads (WARPS <= 32). Also returns CTA total in `total_out`.
template <int WARPS>
__device__ __forceinline__ int block_excl_scan_w(int v, int* s_warp, int& total_out) {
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
        int w = lane < WARPS ? s_warp[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < WARPS; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        if (lane < WARPS) s_warp[lane] = z - w;
        if (lane == WARPS - 1) s_warp[WARPS] = z;
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    total_out = s_warp[WARPS];
    __syncthreads();
    return r;
}

// One warp selects the largest digit d in 0..255 with above + sum_{j>=d} bins[j] >= target_w (0 if none).
__device__ __forceinline__ void choose_topk_digit_warp(const int* bins, int target_w, int above,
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

// Warp-private histogram update with zero SMEM atomics: uniform weight (1 or R) folded via __match_any_sync.
template <bool UNIT>
__device__ __forceinline__ void warp_hist_add(int* w_hist, uint32_t key, bool hit, bool is_tail, int w_tail, int shift,
                                              int lane) {
    const int d = (int) ((key >> shift) & 255u);
    const int g = (hit && (UNIT || !is_tail)) ? d : 256;
    const unsigned grp = __match_any_sync(0xffffffffu, g);
    if (g < 256 && lane == __ffs(grp) - 1) w_hist[d] += (UNIT ? 1 : R) * __popc(grp);
    if constexpr (!UNIT) {
        const bool tail_hit = hit && is_tail;
        if (__any_sync(0xffffffffu, tail_hit)) {
            __syncwarp();
            if (tail_hit) w_hist[d] += w_tail;
            __syncwarp();
        }
    }
}

// Generic PASSES-pass (2 for bf16 floor/ceil, 4 for exact 32-bit) radix select across WARPS * 32 threads.
template <int WARPS, int PASSES, typename FeedFn>
__device__ __forceinline__ uint32_t cta_radix_select_fn(FeedFn&& feed, int target_w, int (&hist)[WARPS][256],
                                                        int& s_digit, int& s_above) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    uint32_t prefix = 0;
    int above = 0;
    constexpr int kMinShift = 32 - PASSES * 8;
    for (int shift = 24; shift >= kMinShift; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        feed(shift, prefix, hi_mask);
        __syncthreads();
        if (t < 256) {
            int sum = 0;
#pragma unroll
            for (int w2 = 0; w2 < WARPS; ++w2) sum += hist[w2][t];
            hist[0][t] = sum;
        }
        __syncthreads();
        if (warp == 0) choose_topk_digit_warp(hist[0], target_w, above, s_digit, s_above);
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    return prefix;
}

template <int WARPS, int PER, bool UNIT, int PASSES>
__device__ __forceinline__ uint32_t cta_radix_select_reg(const uint32_t (&keys)[PER], uint32_t vmask, int active,
                                                         int tail_j, int w_tail, int target_w,
                                                         int (&hist)[WARPS][256], int& s_digit, int& s_above) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    return cta_radix_select_fn<WARPS, PASSES>(
        [&](int shift, uint32_t prefix, uint32_t hi_mask) {
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                if (j >= active) break;
                const bool hit = (((vmask >> j) & 1u) != 0u) && ((keys[j] & hi_mask) == (prefix & hi_mask));
                warp_hist_add<UNIT>(hist[warp], keys[j], hit, j == tail_j, w_tail, shift, lane);
            }
        },
        target_w, hist, s_digit, s_above);
}

__device__ __forceinline__ int next_pow2_cap(int n) {
    int p = 1;
    while (p < n && p < kSortCap) p <<= 1;
    return p;
}

// Warp-register + ping-pong SMEM bitonic sort of n_pow2 <= 512 ascending uint32_t on 512 threads (10 syncs total).
__device__ __forceinline__ uint32_t cta_bitonic_sort_512(uint32_t* buf0, uint32_t* buf1, int n_pow2) {
    const int t = threadIdx.x;
    const bool act = t < n_pow2;
    uint32_t v = act ? buf0[t] : 0xffffffffu;
    if (n_pow2 <= 1) return v;
    auto warp_bitonic = [&](int size, int start_s) {
        const bool asc = ((t & size) == 0);
        for (int s = start_s; s > 0; s >>= 1) {
            const uint32_t p = __shfl_xor_sync(0xffffffffu, v, s);
            v = (asc == ((t & s) == 0)) ? (v < p ? v : p) : (v > p ? v : p);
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
                v = (asc == ((t & stride) == 0)) ? (v < p ? v : p) : (v > p ? v : p);
            }
            cur ^= 1;
        }
        warp_bitonic(size, 16);
    }
    return v;
}

// Cold-path warp-accelerated bitonic sort for 512 < n_pow2 <= 1024 ascending uint32_t in SMEM on 512 threads.
__device__ void cta_bitonic_sort_1024(uint32_t* arr, int n_pow2) {
    if (n_pow2 <= 1) return;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int n_chunks = (n_pow2 + 31) >> 5;
    auto warp_step = [&](uint32_t& v, bool asc, int start_s) {
        for (int s = start_s; s > 0; s >>= 1) {
            const uint32_t p = __shfl_xor_sync(0xffffffffu, v, s);
            v = (asc == ((lane & s) == 0)) ? (v < p ? v : p) : (v > p ? v : p);
        }
    };
    for (int c = warp; c < n_chunks; c += 16) {
        const int idx = c * 32 + lane;
        uint32_t v = arr[idx];
        for (int size = 2; size <= 32 && size <= n_pow2; size <<= 1) warp_step(v, (idx & size) == 0, size >> 1);
        arr[idx] = v;
    }
    __syncthreads();
    for (int size = 64; size <= n_pow2; size <<= 1) {
        for (int stride = size >> 1; stride >= 32; stride >>= 1) {
            if (t < (n_pow2 >> 1)) {
                const int m = stride - 1;
                const int i = ((t & ~m) << 1) | (t & m), j = i | stride;
                const uint32_t a = arr[i], b = arr[j];
                if (((i & size) == 0) ? (a > b) : (a < b)) { arr[i] = b; arr[j] = a; }
            }
            __syncthreads();
        }
        for (int c = warp; c < n_chunks; c += 16) {
            const int idx = c * 32 + lane;
            uint32_t v = arr[idx];
            warp_step(v, (idx & size) == 0, 16);
            arr[idx] = v;
        }
        __syncthreads();
    }
}

// Exact 512-thread block_topk over `scores[0..min(n_bid, max_blocks - 1)]` (short context & fallback).
__device__ void cta_block_topk_from_scores_512(const float* sc, int n_kv, int n_bid, int max_blocks, int width,
                                               int32_t* out, uint32_t (&kreg)[kEmitPerThread],
                                               int (&hist)[kEmitWarps][256], int* s_warp,
                                               int& s_digit, int& s_above) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int nb = (n_bid < max_blocks) ? (n_bid + 1) : max_blocks;
    const int w_tail = n_kv - n_bid * R;
    auto weight = [&](int b) -> int { return b < n_bid ? R : w_tail; };

    if (nb <= kEmitRegCap) {
        const int per = (nb + kEmitThreads - 1) / kEmitThreads;
        const int b0 = t * per, b1 = (b0 + per < nb) ? (b0 + per) : nb;
        uint32_t vmask = 0u;
        int tail_j = -1;
#pragma unroll
        for (int j = 0; j < kEmitPerThread; ++j) {
            const int b = b0 + j;
            const int w = (b < b1) ? weight(b) : 0;
            kreg[j] = w > 0 ? order_key(sc[b]) : 0u;
            if (w > 0) { vmask |= (1u << j); if (b == n_bid) tail_j = j; }
        }
        const uint32_t thr = cta_radix_select_reg<kEmitWarps, kEmitPerThread, false, 4>(
            kreg, vmask, per, tail_j, w_tail, width, hist, s_digit, s_above);
        const int eq_budget = width - s_above;
        int gt = 0, eq = 0;
#pragma unroll
        for (int j = 0; j < kEmitPerThread; ++j) {
            if (j >= per) break;
            if (((vmask >> j) & 1u) == 0u) continue;
            const int w = (j == tail_j) ? w_tail : R;
            if (kreg[j] > thr) gt += w;
            else if (kreg[j] == thr) eq += w;
        }
        int tot;
        const int eq_before = block_excl_scan_w<kEmitWarps>(eq, s_warp, tot);
        int eq_left = max(0, min(eq, eq_budget - eq_before));
        int wpos = block_excl_scan_w<kEmitWarps>(gt + eq_left, s_warp, tot);
#pragma unroll
        for (int j = 0; j < kEmitPerThread; ++j) {
            if (j >= per) break;
            if (((vmask >> j) & 1u) == 0u) continue;
            const int b = b0 + j, w = (j == tail_j) ? w_tail : R;
            if (kreg[j] > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = b * R + c;
            } else if (kreg[j] == thr) {
                for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = b * R + c;
            }
        }
        return;
    }

    const uint32_t thr = cta_radix_select_fn<kEmitWarps, 4>(
        [&](int shift, uint32_t prefix, uint32_t hi_mask) {
            for (int b0 = 0; b0 < nb; b0 += kEmitThreads) {
                const int b = b0 + t;
                const int w = b < nb ? weight(b) : 0;
                const uint32_t k = w ? order_key(sc[b]) : 0u;
                warp_hist_add<false>(hist[warp], k, (w > 0) && ((k & hi_mask) == (prefix & hi_mask)), w != R, w, shift, lane);
            }
        },
        width, hist, s_digit, s_above);
    const int eq_budget = width - s_above;
    const int per_w = (nb + kEmitThreads - 1) / kEmitThreads;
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
        for (int w2 = 0; w2 < kEmitWarps; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = max(0, min(e2, eq_budget - eb));
            s_gt[w2] = sb; s_eq[w2] = eb;
            sb += g2 + take; eb += e2;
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
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, pe, o); if (lane >= o) pe += y; }
        const int my_sel = my_gt + max(0, min(my_eq, eq_budget - (run_eq + pe - my_eq)));
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, ps, o); if (lane >= o) ps += y; }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = b * R + c;
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}

// ============================= Stage 3A: Fused 2-Pass BF16 Prep Uncertain (256 threads) =============================

template <bool REG>
__device__ __forceinline__ void prep_uncertain_run(int cand_cnt, int n_bid, int width, int w_tail,
                                                   int32_t* cblk, const float* cL, const float* cU, uint16_t* unc,
                                                   int (&histL)[kPrepWarps][256], int (&histU)[kPrepWarps][256],
                                                   int& s_dL, int& s_aL, int& s_dU, int& s_aU, int& s_unc_cnt) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int active = (cand_cnt + kPrepThreads - 1) / kPrepThreads;
    uint32_t kL[REG ? kPrepPerThread : 1], kU[REG ? kPrepPerThread : 1];
    uint32_t vmask = 0u;
    int tail_j = -1;
    if constexpr (REG) {
#pragma unroll
        for (int j = 0; j < kPrepPerThread; ++j) {
            if (j >= active) break;
            const int i = j * kPrepThreads + t, b = (i < cand_cnt) ? cblk[i] : -1;
            const int w = (b < 0) ? 0 : (b < n_bid ? R : w_tail);
            kL[j] = w > 0 ? order_key(cL[i]) : 0u;
            kU[j] = w > 0 ? order_key(cU[i]) : 0u;
            if (w > 0) { vmask |= (1u << j); if (b == n_bid) tail_j = j; }
        }
    }
    uint32_t prefL = 0, prefU = 0;
    int aboveL = 0, aboveU = 0;
    for (int shift = 24; shift >= 16; shift -= 8) {
        for (int i = lane; i < 256; i += 32) { histL[warp][i] = 0; histU[warp][i] = 0; }
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : 0xff000000u;
        if constexpr (REG) {
#pragma unroll
            for (int j = 0; j < kPrepPerThread; ++j) {
                if (j >= active) break;
                const bool v = ((vmask >> j) & 1u) != 0u, is_tail = (j == tail_j);
                warp_hist_add<false>(histL[warp], kL[j], v && ((kL[j] & hi_mask) == (prefL & hi_mask)), is_tail, w_tail, shift, lane);
                warp_hist_add<false>(histU[warp], kU[j], v && ((kU[j] & hi_mask) == (prefU & hi_mask)), is_tail, w_tail, shift, lane);
            }
        } else {
            for (int i0 = 0; i0 < cand_cnt; i0 += kPrepThreads) {
                const int i = i0 + t, b = (i < cand_cnt) ? cblk[i] : -1;
                const bool v = (b >= 0) && (b < n_bid || w_tail > 0);
                const uint32_t kl = v ? order_key(cL[i]) : 0u, ku = v ? order_key(cU[i]) : 0u;
                warp_hist_add<false>(histL[warp], kl, v && ((kl & hi_mask) == (prefL & hi_mask)), b == n_bid, w_tail, shift, lane);
                warp_hist_add<false>(histU[warp], ku, v && ((ku & hi_mask) == (prefU & hi_mask)), b == n_bid, w_tail, shift, lane);
            }
        }
        __syncthreads();
        int sumL = 0, sumU = 0;
#pragma unroll
        for (int w2 = 0; w2 < kPrepWarps; ++w2) { sumL += histL[w2][t]; sumU += histU[w2][t]; }
        histL[0][t] = sumL; histU[0][t] = sumU;
        __syncthreads();
        if (warp == 0) choose_topk_digit_warp(histL[0], width, aboveL, s_dL, s_aL);
        else if (warp == 1) choose_topk_digit_warp(histU[0], width, aboveU, s_dU, s_aU);
        __syncthreads();
        prefL |= (uint32_t) s_dL << shift; aboveL = s_aL;
        prefU |= (uint32_t) s_dU << shift; aboveU = s_aU;
        __syncthreads();
    }
    if (t == 0) s_unc_cnt = 0;
    __syncthreads();
    const uint32_t lk_key = prefL, uk_key = prefU | 0x0000ffffu;
    auto emit_unc = [&](int i, bool v, uint32_t kl, uint32_t ku) {
        const bool elim = v && (ku < lk_key), is_unc = v && !elim && (kl <= uk_key);
        if (elim) cblk[i] = -1;
        const unsigned umask = __ballot_sync(0xffffffffu, is_unc);
        if (umask != 0u) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&s_unc_cnt, __popc(umask));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (is_unc) unc[base + __popc(umask & ((1u << lane) - 1u))] = (uint16_t) i;
        }
    };
    if constexpr (REG) {
#pragma unroll
        for (int j = 0; j < kPrepPerThread; ++j) {
            if (j >= active) break;
            emit_unc(j * kPrepThreads + t, ((vmask >> j) & 1u) != 0u, kL[j], kU[j]);
        }
    } else {
        for (int i0 = 0; i0 < cand_cnt; i0 += kPrepThreads) {
            const int i = i0 + t;
            const bool v = (i < cand_cnt) && (cblk[i] >= 0);
            emit_unc(i, v, v ? order_key(cL[i]) : 0u, v ? order_key(cU[i]) : 0u);
        }
    }
}

__global__ void __launch_bounds__(kPrepThreads, 2) q8_prep_uncertain_kernel(const int32_t* steps, int nq, void* scratch) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi >= nq) return;

    __shared__ int histL[kPrepWarps][256], histU[kPrepWarps][256];
    __shared__ int s_dL, s_aL, s_dU, s_aU, s_unc_cnt;

    const int t = threadIdx.x;
    QueryMeta* meta = query_meta(scratch, qi);
    if (meta->mode != 1) {
        if (t == 0) { meta->unc_n = 0; meta->need_fallback = 0; }
        return;
    }
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    const int w_tail = n_kv - n_bid * R;
    const int cand_cnt = meta->cand_cnt;
    if (meta->bad || meta->cnt_cells_ge_F < width || cand_cnt <= 0 || cand_cnt > kQsaDecQ8CandCap) {
        if (t == 0) { meta->unc_n = 0; meta->need_fallback = 1; }
        return;
    }

    int32_t* cblk = query_cand_blk(scratch, qi);
    const float* cL = query_cand_L(scratch, qi);
    const float* cU = query_cand_U(scratch, qi);
    uint16_t* unc = query_unc_idx(scratch, qi);

    if (cand_cnt <= kPrepRegCap)
        prep_uncertain_run<true>(cand_cnt, n_bid, width, w_tail, cblk, cL, cU, unc, histL, histU, s_dL, s_aL, s_dU, s_aU, s_unc_cnt);
    else
        prep_uncertain_run<false>(cand_cnt, n_bid, width, w_tail, cblk, cL, cU, unc, histL, histU, s_dL, s_aL, s_dU, s_aU, s_unc_cnt);
    __syncthreads();
    if (t == 0) { meta->unc_n = s_unc_cnt; meta->need_fallback = 0; }
}

// ============================= Stage 3B: Multi-CTA Exact FP32 Rescore (All SMs) =============================

__device__ void rescore_part(int qi, const float* pooled, int64_t ps, const float* dead, const float* q_idx,
                             const int32_t* steps, int64_t max_blocks, float* scores, void* scratch) {
    const QueryMeta* meta = query_meta(scratch, qi);
    if (meta->mode != 1) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wstride = (int) gridDim.x * (kRescoreThreads >> 5);
    const int w0 = (int) blockIdx.x * (kRescoreThreads >> 5) + warp;
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int n_bid = st[kStepNBid], w_tail = st[kStepNKv] - n_bid * R;
    const float* qb = q_idx + (size_t) qi * IDX_HEADS * IDX_DIM + lane * 4;
    const float4 q0 = *reinterpret_cast<const float4*>(qb);
    const float4 q1 = *reinterpret_cast<const float4*>(qb + IDX_DIM);
    const float4 q2 = *reinterpret_cast<const float4*>(qb + 2 * IDX_DIM);
    const float4 q3 = *reinterpret_cast<const float4*>(qb + 3 * IDX_DIM);
    if (meta->need_fallback) {
        rescore_full_row_fp32(pooled, ps, dead, q0, q1, q2, q3, n_bid, w_tail, max_blocks, w0, wstride, lane,
                              scores + (size_t) qi * max_blocks);
        return;
    }
    const int unc_n = meta->unc_n;
    const int32_t* cblk = query_cand_blk(scratch, qi);
    const uint16_t* unc = query_unc_idx(scratch, qi);
    float* cL = query_cand_L(scratch, qi);
    for (int u = w0; u < unc_n; u += wstride) {
        const int idx = (int) unc[u], b = cblk[idx];
        float sc = fp32_block_score_1q((b == n_bid) ? dead : pooled + (int64_t) b * ps, q0, q1, q2, q3, lane);
        if (lane == 0) { if (b == n_bid && w_tail != 0) sc += 1e9f; cL[idx] = sc; }
    }
}

__global__ void __launch_bounds__(kRescoreThreads, 2) q8_rescore_solo_kernel(
    const float* pooled, int64_t ps, const float* dead, const float* q_idx, const int32_t* steps,
    int nq, int64_t max_blocks, float* scores, void* scratch) {
    pdl_wait(); pdl_launch_dependents();
    const int qi = (int) blockIdx.y;
    if (qi < nq) rescore_part(qi, pooled, ps, dead, q_idx, steps, max_blocks, scores, scratch);
}

__global__ void __launch_bounds__(kRescoreThreads, 2) q8_rescore_seg_kernel(
    QsaSegTable tab, const float* q_idx, const int32_t* steps, int nq, int64_t max_blocks,
    float* scores, void* scratch) {
    pdl_wait(); pdl_launch_dependents();
    const int qi = (int) blockIdx.y;
    if (qi < nq && tab.rows[qi].slot >= 0) {
        const QsaSegSlot& sl = tab.slots[tab.rows[qi].slot];
        rescore_part(qi, sl.pooled, (int64_t) sl.pooled_stride, sl.dead, q_idx, steps, max_blocks, scores, scratch);
    }
}

// ============================= Stage 3C: Final Exact Top-K Emit (1 CTA/query, 512 threads) =============================

__device__ void emit_topk_query_cta(int qi, const float* pooled, int64_t ps, const float* dead, const float* q_idx,
                                    const int32_t* steps, int64_t max_blocks, int64_t cap, float* scores,
                                    void* scratch, int32_t* ids) {
    union EmitSmem {
        int hist[kEmitWarps][256];      // 16 KiB
        struct { uint32_t chosen[kSortCap], eq[kSortCap], tmp[512]; } s;  // 10 KiB <= 16 KiB (0 extra SMEM)
    };
    __shared__ EmitSmem sm;
    __shared__ int s_warp[kEmitWarps + 1];
    __shared__ int s_digit, s_above, s_gt_cnt, s_gt_cells, s_eq_cnt, s_tail_take, s_fallback;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + (size_t) qi * cap;
    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += kEmitThreads) out[j] = j;
        return;
    }

    const QueryMeta* meta = query_meta(scratch, qi);
    const int w_tail = n_kv - n_bid * R;
    uint32_t kL[kEmitPerThread];

    if (meta->mode == 1 && !meta->need_fallback) {
        const int cand_cnt = meta->cand_cnt;
        const int32_t* cblk = query_cand_blk(scratch, qi);
        const float* cL = query_cand_L(scratch, qi);
        const bool reg = (cand_cnt <= kEmitRegCap);
        const int active = (cand_cnt + kEmitThreads - 1) / kEmitThreads;
        uint32_t vmask = 0u, thr = 0u;
        int tail_j = -1;
        if (reg) {
#pragma unroll
            for (int j = 0; j < kEmitPerThread; ++j) {
                if (j >= active) break;
                const int i = j * kEmitThreads + t, b = (i < cand_cnt) ? cblk[i] : -1;
                const int w = (b < 0) ? 0 : (b < n_bid ? R : w_tail);
                kL[j] = w > 0 ? order_key(cL[i]) : 0u;
                if (w > 0) { vmask |= (1u << j); if (b == n_bid) tail_j = j; }
            }
            thr = cta_radix_select_reg<kEmitWarps, kEmitPerThread, false, 4>(
                kL, vmask, active, tail_j, w_tail, width, sm.hist, s_digit, s_above);
        } else {
            thr = cta_radix_select_fn<kEmitWarps, 4>(
                [&](int shift, uint32_t prefix, uint32_t hi_mask) {
                    for (int i0 = 0; i0 < cand_cnt; i0 += kEmitThreads) {
                        const int i = i0 + t, b = (i < cand_cnt) ? cblk[i] : -1;
                        const bool v = (b >= 0) && (b < n_bid || w_tail > 0);
                        const uint32_t k = v ? order_key(cL[i]) : 0u;
                        warp_hist_add<false>(sm.hist[warp], k, v && ((k & hi_mask) == (prefix & hi_mask)),
                                             b == n_bid, w_tail, shift, lane);
                    }
                },
                width, sm.hist, s_digit, s_above);
        }

        if (t == 0) { s_gt_cnt = 0; s_gt_cells = 0; s_eq_cnt = 0; s_tail_take = 0; s_fallback = 0; }
        sm.s.chosen[t] = 0xffffffffu; sm.s.chosen[t + 512] = 0xffffffffu;
        sm.s.eq[t] = 0xffffffffu; sm.s.eq[t + 512] = 0xffffffffu;
        __syncthreads();

        auto collect = [&](bool v, uint32_t k, int idx_i) {
            const bool is_gt = v && (k > thr), is_eq = v && (k == thr);
            const int b = (is_gt || is_eq) ? cblk[idx_i] : -1;
            const bool gt_nontail = is_gt && (b != n_bid);
            if (is_gt && b == n_bid) { s_tail_take = w_tail; atomicAdd(&s_gt_cells, w_tail); }
            const unsigned gmask = __ballot_sync(0xffffffffu, gt_nontail);
            if (gmask != 0u) {
                int base = 0;
                const int cnt = __popc(gmask);
                if (lane == 0) { base = atomicAdd(&s_gt_cnt, cnt); atomicAdd(&s_gt_cells, cnt * R); }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (gt_nontail) {
                    const int p = base + __popc(gmask & ((1u << lane) - 1u));
                    if (p < kSortCap) sm.s.chosen[p] = ((uint32_t) b << 3) | (uint32_t) R;
                    else atomicExch(&s_fallback, 1);
                }
            }
            const unsigned emask = __ballot_sync(0xffffffffu, is_eq);
            if (emask != 0u) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&s_eq_cnt, __popc(emask));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_eq) {
                    const int p = base + __popc(emask & ((1u << lane) - 1u));
                    if (p < kSortCap) sm.s.eq[p] = (uint32_t) b;
                    else atomicExch(&s_fallback, 1);
                }
            }
        };
        if (reg) {
#pragma unroll
            for (int j = 0; j < kEmitPerThread; ++j) {
                if (j >= active) break;
                collect(((vmask >> j) & 1u) != 0u, kL[j], j * kEmitThreads + t);
            }
        } else {
            for (int i0 = 0; i0 < cand_cnt; i0 += kEmitThreads) {
                const int i = i0 + t, b = (i < cand_cnt) ? cblk[i] : -1;
                const bool v = (b >= 0) && (b < n_bid || w_tail > 0);
                collect(v, v ? order_key(cL[i]) : 0u, i);
            }
        }
        __syncthreads();

        if (!s_fallback && width > s_gt_cells && s_eq_cnt > 0) {
            const int eq_n = s_eq_cnt;
            if (eq_n > 1) {
                const int eq_p2 = next_pow2_cap(eq_n);
                if (eq_p2 <= 512) {
                    const uint32_t sorted_eq = cta_bitonic_sort_512(sm.s.eq, sm.s.tmp, eq_p2);
                    __syncthreads();
                    if (t < eq_n) sm.s.eq[t] = sorted_eq;
                    __syncthreads();
                } else {
                    cta_bitonic_sort_1024(sm.s.eq, eq_p2);
                }
            }
            if (t == 0) {
                int rem = width - s_gt_cells, pos = s_gt_cnt;
                for (int j = 0; j < eq_n && rem > 0; ++j) {
                    const uint32_t b = sm.s.eq[j];
                    if ((int) b == n_bid) {
                        const int take = min(w_tail, rem);
                        s_tail_take = take; rem -= take;
                    } else {
                        const int take = min(R, rem);
                        if (pos < kSortCap) sm.s.chosen[pos++] = (b << 3) | (uint32_t) take;
                        else s_fallback = 1;
                        rem -= take;
                    }
                }
                s_gt_cnt = pos;
            }
            __syncthreads();
        }

        if (!s_fallback) {
            const int chosen_n = s_gt_cnt;
            const int chosen_p2 = next_pow2_cap(chosen_n);
            int total_non_tail = 0;
            if (chosen_p2 <= 512) {
                const uint32_t entry = cta_bitonic_sort_512(sm.s.chosen, sm.s.tmp, chosen_p2);
                const int take = (t < chosen_n) ? (int) (entry & 7u) : 0;
                int wpos = block_excl_scan_w<kEmitWarps>(take, s_warp, total_non_tail);
                if (t < chosen_n) {
                    const int b = (int) (entry >> 3);
                    for (int c = 0; c < take; ++c) out[wpos++] = b * R + c;
                }
            } else {
                cta_bitonic_sort_1024(sm.s.chosen, chosen_p2);
                const int j0 = t * 2;
                const int t0 = (j0 < chosen_n) ? (int) (sm.s.chosen[j0] & 7u) : 0;
                const int t1 = (j0 + 1 < chosen_n) ? (int) (sm.s.chosen[j0 + 1] & 7u) : 0;
                int wpos = block_excl_scan_w<kEmitWarps>(t0 + t1, s_warp, total_non_tail);
                if (j0 < chosen_n) {
                    const int b0 = (int) (sm.s.chosen[j0] >> 3);
                    for (int c = 0; c < t0; ++c) out[wpos++] = b0 * R + c;
                }
                if (j0 + 1 < chosen_n) {
                    const int b1 = (int) (sm.s.chosen[j0 + 1] >> 3);
                    for (int c = 0; c < t1; ++c) out[wpos++] = b1 * R + c;
                }
            }
            if (t < s_tail_take) out[total_non_tail + t] = n_bid * R + t;
            return;
        }

        const float* qb = q_idx + (size_t) qi * IDX_HEADS * IDX_DIM + lane * 4;
        rescore_full_row_fp32(pooled, ps, dead, *reinterpret_cast<const float4*>(qb),
                              *reinterpret_cast<const float4*>(qb + IDX_DIM),
                              *reinterpret_cast<const float4*>(qb + 2 * IDX_DIM),
                              *reinterpret_cast<const float4*>(qb + 3 * IDX_DIM),
                              n_bid, w_tail, max_blocks, warp, kEmitWarps, lane, scores + (size_t) qi * max_blocks);
        __syncthreads();
    }

    cta_block_topk_from_scores_512(scores + (size_t) qi * max_blocks, n_kv, n_bid, (int) max_blocks, width, out,
                                   kL, sm.hist, s_warp, s_digit, s_above);
}

__global__ void __launch_bounds__(kEmitThreads, 1) q8_emit_topk_solo_kernel(
    const float* pooled, int64_t ps, const float* dead, const float* q_idx, const int32_t* steps,
    int nq, int64_t max_blocks, int64_t cap, float* scores, void* scratch, int32_t* ids) {
    pdl_wait(); pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi < nq) emit_topk_query_cta(qi, pooled, ps, dead, q_idx, steps, max_blocks, cap, scores, scratch, ids);
}

__global__ void __launch_bounds__(kEmitThreads, 1) q8_emit_topk_seg_kernel(
    QsaSegTable tab, const float* q_idx, const int32_t* steps, int nq, int64_t max_blocks, int64_t cap,
    float* scores, void* scratch, int32_t* ids) {
    pdl_wait(); pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi < nq && tab.rows[qi].slot >= 0) {
        const QsaSegSlot& sl = tab.slots[tab.rows[qi].slot];
        emit_topk_query_cta(qi, sl.pooled, (int64_t) sl.pooled_stride, sl.dead, q_idx, steps, max_blocks, cap,
                            scores, scratch, ids);
    }
}

}  // namespace
}  // namespace basalt::kernels
