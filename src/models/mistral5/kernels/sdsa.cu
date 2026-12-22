// src/models/mistral5/kernels/sdsa.cu - the sparse MQA (basalt/models/mistral5/kernels.hpp): cache rows, the FP8
// indexer's scores and top-k, and the attention over the chosen keys. A row's work is split by its own key count only, so
// its bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "sdsa_attend.cuh"
#include "sdsa_attend_tc.cuh"
#include "sdsa_sampled.cuh"
#include "sdsa_topk.cuh"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float pow2_scale(float amax) {
    const float s = amax / 448.0f;
    if (s == 0.0f) return 0.0f;
    const uint32_t b = __float_as_uint(s);
    return __uint_as_float((b + 0x7FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ uint8_t to_e4m3(float x) {
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float from_e4m3(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float) v;
}

__device__ float fp8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = to_e4m3(x[i] * inv);
    return s;
}

__device__ float int8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = warp_max(a) / 127.0f;
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = (uint8_t) (int8_t) fmaxf(-127.0f, fminf(127.0f, rintf(x[i] * inv)));
    return s;
}

// A warp per (row, group of 128): groups 0, 1 the key's, 2, 3 the value's.
__device__ void kv_store_stage(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                               const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, int64_t cs, int fmt) {
    const int r = blockIdx.x, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* src = (g < 2 ? k : v) + (size_t) r * ld + (g & 1) * 128;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = src[lane + 32 * i];
    const KvFmt f = (KvFmt) fmt;
    uint8_t* row = cache + (size_t) pos[r] * cs;
    if (f == KvFmt::Bf16) {
        uint16_t* b = reinterpret_cast<uint16_t*>(row) + g * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = __float_as_uint(x[i]);
            b[lane + 32 * i] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        return;
    }
    const float s = f == KvFmt::Fp8 ? fp8_group(x, row + g * 128, lane) : int8_group(x, row + g * 128, lane);
    if (lane == 0) reinterpret_cast<float*>(row + 2 * kSdsaHeadDim)[g] = s;
}

__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                                const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, int64_t cs, int fmt) {
    bk::pdl_wait();
    kv_store_stage(k, v, ld, pos, cache, cs, fmt);
}

// Block per row: warp 0 the key's layernorm and codes, warps 1.. a head's q codes and weight each.
__device__ void idx_prepare_stage(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                  const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                  const int32_t* __restrict__ pos, int heads, float head_scale,
                                  uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ qf, float* __restrict__ qw) {
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (w == 0) {
        const float* x = kw + (size_t) r * ld_kw;
        float v[4], s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            s += v[i];
        }
        const float mean = warp_sum(s) / (float) kIdxDim;
        float var = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) var += (v[i] - mean) * (v[i] - mean);
        const float inv = 1.0f / sqrtf(warp_sum(var) / (float) kIdxDim + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = (v[i] - mean) * inv * kn[lane + 32 * i] + kb[lane + 32 * i];
        uint8_t* row = idx + (size_t) pos[r] * cs;
        const float sc = fp8_group(v, row, lane);
        if (lane == 0) *reinterpret_cast<float*>(row + kIdxDim) = sc;
        return;
    }
    const int h = w - 1;
    if (h >= heads) return;
    const float* x = q + ((size_t) r * heads + h) * kIdxDim;
    float v[4], a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = x[lane + 32 * i];
        a = fmaxf(a, fabsf(v[i]));
    }
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    float* o = qf + ((size_t) r * heads + h) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[lane + 32 * i] = from_e4m3(to_e4m3(v[i] * inv));
    if (lane == 0) qw[(size_t) r * heads + h] = kw[(size_t) r * ld_kw + kIdxDim + h] * s * head_scale;
}

__global__ void idx_prepare_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                   const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                   const int32_t* __restrict__ pos, int heads, float head_scale,
                                   uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ qf, float* __restrict__ qw) {
    bk::pdl_wait();
    idx_prepare_stage(q, kw, ld_kw, kn, kb, eps, pos, heads, head_scale, idx, cs, qf, qw);
}

__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    constexpr unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z),
                   "h"(z));
}

// ---- indexer scores ---------------------------------------------------------------------------------------------------
constexpr int kIdxHeads = 4;
constexpr int kScoreKeys = 128, kScoreWarps = 8, kScoreRows = kScoreWarps * 16 / kIdxHeads;
constexpr int kScoreLd = kIdxDim + 16;
constexpr int kScoreTilesPerBlock = 8;   // key tiles a wide block runs, at most, when there are many

// A tile's keys are read as 4-byte words (a key's codes, then its scale). Every word of a tile is loaded into registers
// before any is stored to shared memory, so all of a thread's loads are in flight together.
constexpr int kKeyWords = kIdxDim / 4 + 1;
template <int kKeys, int kThreads>
constexpr int kKeyTileLoads = (kKeys * kKeyWords + kThreads - 1) / kThreads;

template <int kKeys, int kThreads>
__device__ __forceinline__ void key_tile_load(uint32_t (&kw)[(kKeys * kKeyWords + kThreads - 1) / kThreads],
                                              const uint8_t* __restrict__ idx, int64_t cs, int64_t key0, int64_t n) {
#pragma unroll
    for (int it = 0; it < kKeyTileLoads<kKeys, kThreads>; ++it) {
        // The address is clamped into the cache and the word selected afterwards, so no load sits behind a branch.
        const int i = min(threadIdx.x + it * kThreads, kKeys * kKeyWords - 1), kk = i / kKeyWords, c = i % kKeyWords;
        const int64_t key = key0 + kk;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(idx + (size_t) min(key, n - 1) * cs + 4 * c);
        kw[it] = key < n ? w : 0u;
    }
}

template <int kKeys, int kThreads>
__device__ __forceinline__ void key_tile_store(const uint32_t (&kw)[(kKeys * kKeyWords + kThreads - 1) / kThreads],
                                               uint8_t (*sb)[kScoreLd], float* sks) {
#pragma unroll
    for (int it = 0; it < kKeyTileLoads<kKeys, kThreads>; ++it) {
        const int i = threadIdx.x + it * kThreads, kk = i / kKeyWords, c = i % kKeyWords;
        if (i < kKeys * kKeyWords) {
            if (c < kIdxDim / 4) *reinterpret_cast<uint32_t*>(&sb[kk][4 * c]) = kw[it];
            else sks[kk] = __uint_as_float(kw[it]);
        }
    }
}

__device__ __forceinline__ void cp_async4(void* dst, const void* src, int bytes) {   // a word, or zeros when `bytes` is 0
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

// Branch-free, div-free tile issue: 16 B cp.async.cg for 16 B-aligned caches (pooled), uniform 4 B cp.async otherwise.
__device__ __forceinline__ void score_tile_issue(uint8_t (*sb)[kScoreLd], float* sks, const uint8_t* __restrict__ idx, int64_t cs,
                                                 int64_t key0, int64_t n) {
    constexpr int kThreads = kScoreWarps * 32;
    if (((cs | (uintptr_t) idx) & 15u) == 0u) {
#pragma unroll
        for (int i = threadIdx.x; i < kScoreKeys * (kIdxDim / 16); i += kThreads) {
            const int kk = i >> 3, c = i & 7;
            const int64_t key = key0 + kk;
            cp_async16(&sb[kk][c * 16], idx + (size_t) min(key, n - 1) * cs + c * 16, key < n ? 16 : 0);
        }
    } else {
#pragma unroll
        for (int i = threadIdx.x; i < kScoreKeys * (kIdxDim / 4); i += kThreads) {
            const int kk = i >> 5, c = i & 31;
            const int64_t key = key0 + kk;
            cp_async4(&sb[kk][c * 4], idx + (size_t) min(key, n - 1) * cs + c * 4, key < n ? 4 : 0);
        }
    }
    if (threadIdx.x < kScoreKeys) {
        const int64_t key = key0 + threadIdx.x;
        cp_async4(&sks[threadIdx.x], idx + (size_t) min(key, n - 1) * cs + kIdxDim, key < n ? 4 : 0);
    }
}

// A block scores kScoreRows query rows against a run of 128 key tiles, one after the other (the grid strides over the tiles).
// Warp w takes the 8 rows from 8 * (w & 3) and the 64 keys of a tile from 64 * (w >> 2): two MMA tiles of 16 A rows, the first
// holding heads 0 and 1 of the 8 queries, the second heads 2 and 3. A thread then holds the four heads of one (query, key) in
// its own accumulators and sums them in the order the shuffles did, (head 0 + head 1) + (head 2 + head 3), with no shuffle.
// Every product and sum is a separate rounding (no fused multiply add), as before. The queries' A fragments stay in registers
// for all the tiles, and the keys of the next tile are copied in while the MMAs of this one run. kStream: the scores are more
// than L2 holds, so they go out with evict-first stores (st.global.cs) and leave the indexer keys in L2.
template <bool kStream>
__device__ __forceinline__ void st_score(float* p, float v) {
    if constexpr (kStream) __stcs(p, v);
    else *p = v;
}

template <bool kStream>
__device__ void idx_scores_wide_stage(const float* __restrict__ qf, const float* __restrict__ qw,
                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                      const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld) {
    const int r0 = blockIdx.y * kScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3, khalf = warp >> 2;
    const int rq = r0 + (warp & 3) * 8 + g;   // this thread's query row
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;
        for (int i = 0; i < kScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n;
    }
    __shared__ __align__(16) uint8_t sb[2][kScoreKeys][kScoreLd];
    __shared__ float sks[2][kScoreKeys];
    __syncthreads();
    const int n_all = (int) s_n, step = gridDim.x;   // a position is an int
    if ((int) blockIdx.x * kScoreKeys >= n_all) return;
    score_tile_issue(sb[0], sks[0], idx, cs, (int) blockIdx.x * kScoreKeys, n_all);
    cp_async_commit();
    const bool live = rq < rows && (int64_t) pos[rq] + 1 > top_k;
    const int n_row = live ? pos[rq] + 1 : 0;
    float* row_dst = scores + (size_t) rq * ld;
    float w[kIdxHeads];
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) w[h] = live ? qw[(size_t) rq * kIdxHeads + h] : 0.f;
    uint32_t a[2][kIdxDim / 32][4];
#pragma unroll
    for (int tau = 0; tau < 2; ++tau)
#pragma unroll
        for (int ks = 0; ks < kIdxDim / 32; ++ks)
#pragma unroll
            for (int q = 0; q < 4; ++q) {   // row g or g + 8 (heads 2 * tau and 2 * tau + 1), columns 4t.. or 16 + 4t..
                uint32_t word = 0;
                if (rq < rows) {
                    const float4 v = *reinterpret_cast<const float4*>(
                        qf + ((size_t) rq * kIdxHeads + 2 * tau + (q & 1)) * kIdxDim + ks * 32 + (q >> 1) * 16 + 4 * t);
                    word = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                           (uint32_t) to_e4m3(v.w) << 24;
                }
                a[tau][ks][q] = word;
            }
    const bool pair_ok = ((reinterpret_cast<uintptr_t>(scores) | (uintptr_t) (ld * 4)) & 7u) == 0;   // 8 byte stores
    int buf = 0;
    for (int tile = blockIdx.x; tile * kScoreKeys < n_all; tile += step, buf ^= 1) {
        const int key0 = tile * kScoreKeys;
        cp_async_wait_all();
        __syncthreads();   // this tile's keys have landed, and every warp is done with the buffer the next tile goes to
        if ((tile + step) * kScoreKeys < n_all) {
            score_tile_issue(sb[buf ^ 1], sks[buf ^ 1], idx, cs, key0 + step * kScoreKeys, n_all);
            cp_async_commit();
        }
#pragma unroll 1
        for (int part = 0; part < 4; ++part) {   // 2 of the warp's 8 key groups at a time: fewer registers, the same order per score
            float acc[2][2][4] = {};
#pragma unroll
            for (int ks = 0; ks < kIdxDim / 32; ++ks) {
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const uint8_t* brow = &sb[buf][khalf * 64 + (part * 2 + jj) * 8 + g][ks * 32 + 4 * t];
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(brow), b1 = *reinterpret_cast<const uint32_t*>(brow + 16);
                    mma_e4m3(acc[0][jj], a[0][ks], b0, b1);
                    mma_e4m3(acc[1][jj], a[1][ks], b0, b1);
                }
            }
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int kk = khalf * 64 + (part * 2 + jj) * 8 + 2 * t;
                float s[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float h0 = __fmul_rn(w[0], fmaxf(acc[0][jj][e], 0.0f)), h1 = __fmul_rn(w[1], fmaxf(acc[0][jj][2 + e], 0.0f));
                    const float h2 = __fmul_rn(w[2], fmaxf(acc[1][jj][e], 0.0f)), h3 = __fmul_rn(w[3], fmaxf(acc[1][jj][2 + e], 0.0f));
                    s[e] = __fmul_rn(__fadd_rn(__fadd_rn(h0, h1), __fadd_rn(h2, h3)), sks[buf][kk + e]);
                }
                const int key = key0 + kk;
                float* dst = row_dst + key;
                if (pair_ok && key + 1 < n_row) {
                    if constexpr (kStream) __stcs(reinterpret_cast<float2*>(dst), make_float2(s[0], s[1]));
                    else *reinterpret_cast<float2*>(dst) = make_float2(s[0], s[1]);
                } else {
                    if (key < n_row) st_score<kStream>(dst, s[0]);
                    if (key + 1 < n_row) st_score<kStream>(dst + 1, s[1]);
                }
            }
        }
    }
}

template <bool kStream>
__global__ void __launch_bounds__(kScoreWarps * 32, 2) idx_scores_kernel(const float* __restrict__ qf,
                                                                      const float* __restrict__ qw,
                                                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                                                      const uint8_t* __restrict__ idx, int64_t cs,
                                                                      float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    idx_scores_wide_stage<kStream>(qf, qw, pos, rows, top_k, idx, cs, scores, ld);
}

// Narrow (decode) stage: 4 rows x 64 keys per block, 4 warps (16 keys/warp), 4 blocks/SM occupancy.
constexpr int kDecScoreWarps = 4, kDecScoreRows = 4, kDecScoreKeys = 64, kDecWarpKeys = kDecScoreKeys / kDecScoreWarps;
__device__ void idx_scores_decode_stage(const float* __restrict__ qf, const float* __restrict__ qw,
                                        const int32_t* __restrict__ pos, int rows, int top_k,
                                        const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores,
                                        int64_t ld) {
    const int r0 = blockIdx.y * kDecScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t key0 = (int64_t) blockIdx.x * kDecScoreKeys;
    const int last = lane < kDecScoreRows && r0 + lane < rows ? pos[r0 + lane] : -1;
    const int64_t s_n = (int64_t) __reduce_max_sync(0xffffffffu, last) + 1;
    if (s_n <= top_k || key0 >= s_n) return;
    __shared__ __align__(16) uint8_t sa[kDecScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kDecScoreKeys][kScoreLd];
    __shared__ float sks[kDecScoreKeys];
    for (int i = threadIdx.x; i < kDecScoreRows * kIdxHeads * (kIdxDim / 4); i += kDecScoreWarps * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        uint32_t w = 0;
        if (r0 + ar / kIdxHeads < rows) {
            const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
            w = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                (uint32_t) to_e4m3(v.w) << 24;
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * c]) = w;
    }
    if ((((uintptr_t) idx | (uintptr_t) cs) & 15u) == 0u) {
#pragma unroll
        for (int j = 0; j < kDecScoreKeys / (kDecScoreWarps * 4); ++j) {
            const int kk = j * kDecScoreWarps * 4 + (threadIdx.x >> 3), c = (lane & 7) * 16;
            const int64_t key = key0 + kk;
            const uint4 u = key < s_n ? *reinterpret_cast<const uint4*>(idx + (size_t) key * cs + c) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sb[kk][c]) = u;
        }
        if (threadIdx.x < kDecScoreKeys) {
            const int64_t key = key0 + threadIdx.x;
            sks[threadIdx.x] = key < s_n ? *reinterpret_cast<const float*>(idx + (size_t) key * cs + kIdxDim) : 0.f;
        }
    } else {
        uint32_t kw[kKeyTileLoads<kDecScoreKeys, kDecScoreWarps * 32>];
        key_tile_load<kDecScoreKeys, kDecScoreWarps * 32>(kw, idx, cs, key0, s_n);
        key_tile_store<kDecScoreKeys, kDecScoreWarps * 32>(kw, sb, sks);
    }
    __syncthreads();
    const int g = lane >> 2, t = lane & 3;
    const int wbase = warp * kDecWarpKeys;
    float acc[kDecWarpKeys / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kIdxDim / 32; ++ks) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(&sa[g][ks * 32 + 4 * t]);
        a[1] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][ks * 32 + 4 * t]);
        a[2] = *reinterpret_cast<const uint32_t*>(&sa[g][ks * 32 + 16 + 4 * t]);
        a[3] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
        for (int j = 0; j < kDecWarpKeys / 8; ++j) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[wbase + j * 8 + g][ks * 32 + 4 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[wbase + j * 8 + g][ks * 32 + 16 + 4 * t]);
            mma_e4m3(acc[j], a, b0, b1);
        }
    }
    const int h = g & 3;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + (g >> 2) + 2 * half;
        const bool live = r < rows && (int64_t) pos[r < rows ? r : 0] + 1 > top_k;
        const float w = live ? qw[(size_t) r * kIdxHeads + h] : 0.f;
        const int64_t n = live ? (int64_t) pos[r] + 1 : 0;
#pragma unroll
        for (int j = 0; j < kDecWarpKeys / 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int kk = wbase + j * 8 + 2 * t + e;
                if (h == 0 && key0 + kk < n) scores[(size_t) r * ld + key0 + kk] = v * sks[kk];
            }
    }
}

__global__ void __launch_bounds__(kDecScoreWarps * 32, 4) idx_scores_decode_kernel(
    const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos, int rows, int top_k,
    const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    idx_scores_decode_stage(qf, qw, pos, rows, top_k, idx, cs, scores, ld);
}

#include "sdsa_panels.cuh"

// ---- thin top-k and attention kernel wrappers -------------------------------------------------------------------------

__global__ void __launch_bounds__(kTopThreads) idx_topk_reg8k_kernel(const float* __restrict__ scores, int64_t ld,
                                                                     const int32_t* __restrict__ pos, int top_k,
                                                                     int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int n = (int) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopRadixShared sm;
    top_select_f32_reg8k_stage(sm, s, n, (uint32_t) top_k,
                               [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) i; });
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_kernel(const float* __restrict__ scores, int64_t ld,
                                                               const int32_t* __restrict__ pos, int top_k,
                                                               int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopRadixShared sm;
    top_select_f32_stage(sm, s, n, (uint32_t) top_k,
                         [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) i; });
}

__global__ void __launch_bounds__(kSampThreads, 2) idx_topk_sampled_kernel(const float* __restrict__ scores, int64_t ld,
                                                                           const int32_t* __restrict__ pos, int top_k,
                                                                           int32_t* __restrict__ sel) {
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    top_select_f32_sampled(*reinterpret_cast<SampShared*>(dyn_smem), scores + (size_t) r * ld, n, (uint32_t) top_k,
                           sel + (size_t) r * top_k, (uint32_t) r + 1u);
}

// The same select with two sweeps over the row (see top_select_f32_two_sweep); a row whose threshold bin is too big for shared
// memory finishes in the four sweep stage, which goes on from the bin the first sweep found.
__global__ void __launch_bounds__(kTopThreads) idx_topk_two_sweep_kernel(const float* __restrict__ scores, int64_t ld,
                                                                         const int32_t* __restrict__ pos, int top_k,
                                                                         int32_t* __restrict__ sel) {
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopRadixShared sm;
    auto emit = [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) i; };
    bool resume = false;
    if (!top_select_f32_two_sweep(sm, dyn_smem, s, n, (uint32_t) top_k, emit, resume))
        top_select_f32_stage(sm, s, n, (uint32_t) top_k, emit, resume);
}

// A long row's three launches with one cutoff for its chunks (sdsa_topk.cuh): count, filter, pick.
__global__ void __launch_bounds__(kTopThreads) idx_topk_count_kernel(const float* __restrict__ scores, int64_t ld,
                                                                        const int32_t* __restrict__ pos, int top_k, int chunks,
                                                                        uint16_t* __restrict__ hist) {
    bk::pdl_wait();
    const int c = blockIdx.x, r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1, c0 = (int64_t) c * kTopChunkKeys;
    if (n <= top_k || c0 >= n) return;
    __shared__ TopRadixShared sm;
    cut_count_stage(sm, scores + (size_t) r * ld + c0, (int) min((int64_t) kTopChunkKeys, n - c0),
                    hist + ((size_t) r * chunks + c) * kCutBins);
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_filter_kernel(const float* __restrict__ scores, int64_t ld,
                                                                         const int32_t* __restrict__ pos, int top_k, int chunks,
                                                                         const uint16_t* __restrict__ hist,
                                                                         uint64_t* __restrict__ cand, int* __restrict__ count) {
    bk::pdl_wait();
    const int c = blockIdx.x, r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1, c0 = (int64_t) c * kTopChunkKeys;
    if (n <= top_k || c0 >= n) return;
    __shared__ TopRadixShared sm;
    const size_t list = (size_t) r * chunks + c;
    const int kept = cut_filter_stage(sm, scores + (size_t) r * ld + c0, (int) min((int64_t) kTopChunkKeys, n - c0), (uint32_t) c0,
                                      hist + (size_t) r * chunks * kCutBins, (int) ((n + kTopChunkKeys - 1) / kTopChunkKeys),
                                      (uint32_t) top_k, cand + list * top_k);
    if (threadIdx.x == 0) count[list] = kept;
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_pick_kernel(const int32_t* __restrict__ pos, int top_k, int chunks,
                                                                       const uint64_t* __restrict__ cand, const int* __restrict__ count,
                                                                       int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    __shared__ CutPickShared sh;
    cut_pick_stage(sh, cand + (size_t) r * chunks * top_k, count + (size_t) r * chunks, (int) ((n + kTopChunkKeys - 1) / kTopChunkKeys),
                   (uint32_t) top_k, sel + (size_t) r * top_k);
}

// TWO: the chunk is selected with two sweeps over it instead of four (top_select_f32_two_sweep, in dynamic shared memory), a chunk
// whose threshold bin is too big for it going on in the four sweep stage. The candidates are the same either way.
template <bool REG8K, bool TWO = false>
__global__ void __launch_bounds__(kTopThreads) idx_topk_chunk_kernel(const float* __restrict__ scores, int64_t ld,
                                                                     const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                     int chunks, uint64_t* __restrict__ cand,
                                                                     int* __restrict__ count) {
    bk::pdl_wait();
    const int c = blockIdx.x, r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1, c0 = (int64_t) c * chunk;
    if (n <= top_k || c0 >= n) return;
    const int64_t m = min((int64_t) chunk, n - c0);
    const uint32_t take = (uint32_t) min((int64_t) top_k, m);
    const float* s = scores + (size_t) r * ld + c0;
    if (threadIdx.x == 0) count[(size_t) r * chunks + c] = (int) take;
    if (m <= (int64_t) take) {
        uint64_t* o = cand + ((size_t) r * chunks + c) * top_k;
        const uint32_t c0_u = (uint32_t) c0;
        for (int64_t i = threadIdx.x; i < m; i += kTopThreads)
            o[i] = ((uint64_t) order_key(s[i]) << 32) | (c0_u + (uint32_t) i);
        return;
    }
    __shared__ TopRadixShared sm;
    auto emit = [&](int rank, int64_t i, uint32_t k) {
        const size_t base = ((size_t) blockIdx.y * chunks + blockIdx.x) * top_k;
        const uint32_t off = (uint32_t) ((int64_t) blockIdx.x * chunk);
        cand[base + rank] = ((uint64_t) k << 32) | (off + (uint32_t) i);
    };
    if constexpr (REG8K) {
        top_select_f32_reg8k_stage(sm, s, (int) m, take, emit);
    } else if constexpr (TWO) {
        extern __shared__ __align__(16) uint8_t dyn_smem[];
        bool resume = false;
        // the two sweep select does not keep the keys of the indices it puts out; the candidates carry them, so read them again
        auto emit_read = [&](int rank, int64_t i, uint32_t) { emit(rank, i, order_key(s[i])); };
        if (!top_select_f32_two_sweep(sm, dyn_smem, s, m, take, emit_read, resume))
            top_select_f32_stage(sm, s, m, take, emit, resume);
    } else {
        top_select_f32_stage(sm, s, m, take, emit);
    }
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_merge_kernel(const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                     int chunks, const uint64_t* __restrict__ cand,
                                                                     const int* __restrict__ count,
                                                                     int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const uint64_t* cr = cand + (size_t) r * chunks * top_k;
    const int* nr = count + (size_t) r * chunks;
    const int64_t total_valid = (int64_t) (used - 1) * top_k + (int64_t) nr[used - 1];
    __shared__ TopRadixShared sm;
    top_select_cand_stage(sm, cr, total_valid, (uint32_t) top_k,
                          [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) (cr[i] & 0xffffffffu); });
}

// The merge in two levels once there are more chunks than one block merges well: first each block takes the top_k of up
// to kTopMergeFan consecutive chunks' candidates, then one block per row takes the top_k of those lists. A candidate list
// is in ascending position order and a tie goes to the lower candidate, so both levels keep the lower position: the
// selection is the one a single merge makes.
constexpr int kTopMergeFan = 8;

__global__ void __launch_bounds__(kTopThreads) idx_topk_group_kernel(const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                    int chunks, int groups,
                                                                    const uint64_t* __restrict__ cand,
                                                                    const int* __restrict__ count,
                                                                    uint64_t* __restrict__ gcand, int* __restrict__ gcount) {
    bk::pdl_wait();
    const int g = blockIdx.x, r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const int c0 = g * kTopMergeFan;
    if (c0 >= used) return;
    const int c1 = min(used, c0 + kTopMergeFan);
    const uint64_t* cr = cand + ((size_t) r * chunks + c0) * top_k;
    const int64_t total_valid = (int64_t) (c1 - c0 - 1) * top_k + count[(size_t) r * chunks + c1 - 1];
    const uint32_t take = (uint32_t) min((int64_t) top_k, total_valid);
    uint64_t* o = gcand + ((size_t) r * groups + g) * top_k;
    if (threadIdx.x == 0) gcount[(size_t) r * groups + g] = (int) take;
    if (total_valid <= (int64_t) take) {
        for (int64_t i = threadIdx.x; i < total_valid; i += kTopThreads) o[i] = cr[i];
        return;
    }
    __shared__ TopRadixShared sm;
    top_select_cand_stage(sm, cr, total_valid, take, [&](int rank, int64_t i, uint32_t) { o[rank] = cr[i]; });
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_merge_groups_kernel(
    const int32_t* __restrict__ pos, int top_k, int chunk, int groups, const uint64_t* __restrict__ gcand,
    const int* __restrict__ gcount, int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const int used_groups = (used + kTopMergeFan - 1) / kTopMergeFan;
    const uint64_t* cr = gcand + (size_t) r * groups * top_k;
    const int64_t total_valid = (int64_t) (used_groups - 1) * top_k + gcount[(size_t) r * groups + used_groups - 1];
    __shared__ TopRadixShared sm;
    top_select_cand_stage(sm, cr, total_valid, (uint32_t) top_k,
                          [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) (cr[i] & 0xffffffffu); });
}

template <KvFmt F, int MAX_H = kSdsaMaxHeads>
__global__ void __launch_bounds__(kAttnThreads, 2) attend_kernel(
    const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
    int heads, int top_k, float scale, const uint8_t* __restrict__ cache0,
    const uint8_t* const* __restrict__ row_cache, int64_t cs, int chunks, Part* __restrict__ parts,
    float* __restrict__ outs, int r0) {
    bk::pdl_wait();
    const uint8_t* __restrict__ cache = row_cache ? row_cache[r0 + blockIdx.y] : cache0;
    attend_tiles_stage<F, false, MAX_H>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, chunks, parts, outs,
                                        nullptr, r0);
}

constexpr int kRowBlocksPerSm = 2;

template <KvFmt F, int MAX_H = kSdsaMaxHeads>
__global__ void __launch_bounds__(kAttnThreads, kRowBlocksPerSm) attend_rows_kernel(
    const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
    int heads, int top_k, float scale, const uint8_t* __restrict__ cache, int64_t cs, float* __restrict__ out, int r0) {
    attend_tiles_stage<F, true, MAX_H>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, 1, nullptr, nullptr,
                                       out, r0);
}

template <KvFmt F, int MAX_H = kSdsaMaxHeads>
__global__ void __launch_bounds__(kAttnThreads, 2) attend_rows_small_kernel(
    const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
    int heads, int top_k, float scale, const uint8_t* __restrict__ cache, int64_t cs, float* __restrict__ out, int r0) {
    const int r = r0 + (int) blockIdx.x;
    const int32_t n = pos[r] + 1;
    const int32_t nk = n > top_k ? top_k : n;
    constexpr bool kCanTc = (F == KvFmt::Int8)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                            || (F == KvFmt::Fp8)
#endif
        ;
    if constexpr (kCanTc) {
        if (nk > kAttnChunk) return;
    }
    attend_tiles_stage<F, true, MAX_H>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, 1, nullptr, nullptr,
                                       out, r0);
}

template <KvFmt F, int MAX_H>
void launch_attend_rows_tc(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads,
                           int top_k, float scale, const uint8_t* kv, int64_t cs, float* out, cudaStream_t st) {
    static_assert(kAttnChunk == 64, "sdsa_attend_tc threshold must match kAttnChunk");
    launch_attend_rows_tc_only<F, MAX_H>(q, ld_q, pos, sel, rows, heads, top_k, scale, kv, cs, out, st);
    attend_rows_small_kernel<F, MAX_H><<<(unsigned) rows, kAttnThreads, 0, st>>>(
        q, ld_q, pos, sel, heads, top_k, scale, kv, cs, out, 0);
}

template <bool Q8>
__global__ void __launch_bounds__(kAttnThreads) merge_kernel(const int32_t* __restrict__ pos, int heads, int top_k,
                                                             int chunks, const Part* __restrict__ parts,
                                                             const float* __restrict__ outs, float* __restrict__ out,
                                                             bk::Q81Fm* __restrict__ out_q8, int r0) {
    bk::pdl_wait();
    merge_stage<Q8>(pos, heads, top_k, chunks, parts, outs, out, out_q8, r0);
}

int attn_chunks(int top_k, int64_t max_keys) {
    const int64_t nk = std::min<int64_t>(top_k, max_keys);
    return (int) ((nk + kAttnChunk - 1) / kAttnChunk);
}

int multiprocessors(cudaStream_t stream) {
    static std::atomic<int> known[64];
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = -1;
            }
        } else if (ce != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 1;
    }
    if (dev < 0 || dev >= 64) return 1;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            v = sms;
        } else {
            (void) cudaGetLastError();
            v = 1;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v;
}

int top_chunks(int rows, int top_k, int64_t max_keys, cudaStream_t stream) {
    if (max_keys < kTopChunkMinKeys) return 1;
    const int sms = multiprocessors(stream);
    const int64_t min_chunk = std::max<int64_t>(kTopChunkKeys, top_k);
    const int64_t by_keys = (max_keys + min_chunk - 1) / min_chunk;
    return (int) std::max<int64_t>(1, std::min<int64_t>({by_keys, sms / std::max(rows, 1), kTopMaxChunks}));
}

template <bool Q8>
void launch_sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads,
                        int top_k, float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out,
                        bk::Q81Fm* out_q8, void* stream, const uint8_t* const* row_kv) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend: too many heads");
    const int chunks = attn_chunks(top_k, max_keys);
    const int slice = std::min(rows, kAttnSlice);
    Part* parts = static_cast<Part*>(scratch);
    float* outs = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) +
                                           (((size_t) slice * chunks * kSdsaMaxHeads * sizeof(Part) + 255) & ~(size_t) 255));
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = kv_stride(c);
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int n = std::min(slice, rows - r0);
        const dim3 agrid((unsigned) chunks, (unsigned) n);
        const bool h8 = heads <= 8;
        switch (c.fmt) {
            case KvFmt::Fp8:
                if (h8)
                    bk::launch_pdl(attend_kernel<KvFmt::Fp8, 8>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel,
                                   heads, top_k, scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                else
                    bk::launch_pdl(attend_kernel<KvFmt::Fp8, kSdsaMaxHeads>, agrid, dim3(kAttnThreads), 0, st, q, ld_q,
                                   pos, sel, heads, top_k, scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                break;
            case KvFmt::Int8:
                if (h8)
                    bk::launch_pdl(attend_kernel<KvFmt::Int8, 8>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel,
                                   heads, top_k, scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                else
                    bk::launch_pdl(attend_kernel<KvFmt::Int8, kSdsaMaxHeads>, agrid, dim3(kAttnThreads), 0, st, q, ld_q,
                                   pos, sel, heads, top_k, scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                break;
            case KvFmt::Bf16:
                if (h8)
                    bk::launch_pdl(attend_kernel<KvFmt::Bf16, 8>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel,
                                   heads, top_k, scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                else
                    bk::launch_pdl(attend_kernel<KvFmt::Bf16, kSdsaMaxHeads>, agrid, dim3(kAttnThreads), 0, st, q, ld_q,
                                   pos, sel, heads, top_k, scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                break;
        }
        const dim3 mgrid((unsigned) heads, (unsigned) n);
        bk::launch_pdl(merge_kernel<Q8>, mgrid, dim3(kAttnThreads), 0, st, pos, heads, top_k, chunks, parts, outs, out,
                       out_q8, r0);
    }
    check(Q8 ? "sdsa_attend_q8_1" : "sdsa_attend");
}

}  // namespace

void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(kv_store_kernel, dim3(rows), dim3(128), 0, (cudaStream_t) stream, k, v, ld, pos, c.kv, kv_stride(c),
                   (int) c.fmt);
    check("kv_store");
}

void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream) {
    if (rows <= 0) return;
    if (heads > kIdxMaxHeads) throw std::runtime_error("mistral5 idx_prepare: too many indexer heads");
    bk::launch_pdl(idx_prepare_kernel, dim3(rows), dim3(32 * (heads + 1)), 0, (cudaStream_t) stream, q, kw, ld_kw, k_norm,
                   k_bias, eps, pos, heads, head_scale, c.idx, idx_stride(c), qf, qw);
    check("idx_prepare");
}

// The multiprocessors of the current device, which size a wide score launch.
static int score_sm_count() {
    static std::atomic<int> cached[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 64;
    int n = cached[dev].load(std::memory_order_relaxed);
    if (n <= 0) {
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) return 64;
        cached[dev].store(n, std::memory_order_relaxed);
    }
    return n;
}

void idx_panels(const SdsaCache& c, int count, const float* qf, int rows, uint32_t* keys, float* queries, void* stream) {
    if (count <= 0 || rows < 32) return;
    if (rows % 32 != 0) throw std::runtime_error("mistral5 idx_panels: rows must be a multiple of 32");
    if (((uintptr_t) keys & 15u) != 0 || ((uintptr_t) queries & 15u) != 0 || ((uintptr_t) qf & 15u) != 0)
        throw std::runtime_error("mistral5 idx_panels: buffers must be 16-byte aligned");
    const cudaStream_t st = (cudaStream_t) stream;
    bk::launch_pdl(idx_key_panels_kernel, dim3((unsigned) ((count + kKeyPanel - 1) / kKeyPanel)), dim3(256), 0, st,
                   c.idx, idx_stride(c), keys, count);
    bk::launch_pdl(idx_query_panels_kernel, dim3((unsigned) (rows / 32)), dim3(256), 0, st,
                   reinterpret_cast<const float4*>(qf), reinterpret_cast<uint4*>(queries));
    check("idx_panels");
}

void idx_panel_scores(const float* queries, const float* qw, const int32_t* pos, int rows, int top_k,
                      const uint32_t* keys, int live, float* scores, int64_t ld, void* stream) {
    if (rows <= 0 || live <= top_k) return;
    if (rows % 32 != 0) throw std::runtime_error("mistral5 idx_panel_scores: rows must be a multiple of 32");
    const dim3 grid((unsigned) ((live + kKeyPanel - 1) / kKeyPanel), (unsigned) (rows / 32));
    const bool cs = (uint64_t) rows * (uint64_t) ld * sizeof(float) > (32ull << 20);
    bk::launch_pdl(cs ? idx_panel_scores_kernel<true> : idx_panel_scores_kernel<false>, grid, dim3(256), 0,
                   (cudaStream_t) stream, reinterpret_cast<const uint4*>(queries), qw, pos, top_k, keys, scores, ld);
    check("idx_panel_scores");
}

void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (heads != kIdxHeads) throw std::runtime_error("mistral5 idx_scores: the indexer has 4 heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = idx_stride(c);
    if (rows <= 8) {
        const dim3 grid((unsigned) ((max_keys + kDecScoreKeys - 1) / kDecScoreKeys),
                        (unsigned) ((rows + kDecScoreRows - 1) / kDecScoreRows));
        bk::launch_pdl(idx_scores_decode_kernel, grid, dim3(kDecScoreWarps * 32), 0, st, qf, qw, pos, rows, top_k, c.idx, cs,
                       scores, ld);
    } else {
        // A block runs several tiles of one group of rows (its queries are converted once, and the next tile's keys come in under
        // the MMAs of this one), but a launch with few tiles still gets a block each, up to two a multiprocessor.
        const int64_t tiles = (max_keys + kScoreKeys - 1) / kScoreKeys, groups = (rows + kScoreRows - 1) / kScoreRows;
        const int64_t workers = std::max<int64_t>((tiles + kScoreTilesPerBlock - 1) / kScoreTilesPerBlock,
                                                  (2 * score_sm_count() + groups - 1) / groups);
        const dim3 grid((unsigned) std::min(tiles, workers), (unsigned) groups);
        const bool stream = (uint64_t) rows * (uint64_t) ld * sizeof(float) > (32ull << 20);   // more scores than L2 keeps
        bk::launch_pdl(stream ? idx_scores_kernel<true> : idx_scores_kernel<false>, grid, dim3(kScoreWarps * 32), 0, st, qf,
                       qw, pos, rows, top_k, c.idx, cs, scores, ld);
    }
    check("idx_scores");
}

// The chunks a row is split into for one shared cutoff, 0 where the rows and chunks are more than two blocks a
// multiprocessor, or the row is short or longer than the chunks.
static int cut_chunks(int rows, int top_k, int64_t max_keys, int sms) {
    if (max_keys < kTopChunkMinKeys || max_keys > (int64_t) kTopMaxChunks * kTopChunkKeys || top_k > kTopChunkKeys) return 0;
    const int chunks = (int) ((max_keys + kTopChunkKeys - 1) / kTopChunkKeys);
    return (int64_t) rows * chunks <= 2 * (int64_t) sms ? chunks : 0;
}
// Its scratch: a candidate list, a count and a histogram a chunk of each row.
static size_t cut_scratch_bytes(int rows, int top_k, int chunks) {
    return (size_t) rows * chunks * (top_k * sizeof(uint64_t) + kCutBins * sizeof(uint16_t) + sizeof(int)) + 256;
}

size_t idx_topk_scratch_bytes(int rows, int top_k, int64_t max_keys) {
    if (max_keys < kTopChunkMinKeys) return 0;
    const int sms = multiprocessors(nullptr);
    // fewer rows, or a shorter row, may be split under this sizing: the most blocks a shared cutoff runs
    const int64_t cut_blocks = std::min<int64_t>(2 * (int64_t) sms, (int64_t) rows * std::min<int64_t>((max_keys + kTopChunkKeys - 1) / kTopChunkKeys, kTopMaxChunks));
    const size_t cut = top_k <= kTopChunkKeys ? cut_scratch_bytes(1, top_k, (int) cut_blocks) : 0;
    const int64_t min_chunk = std::max<int64_t>(kTopChunkKeys, top_k);
    const int64_t by_keys = std::min<int64_t>((max_keys + min_chunk - 1) / min_chunk, kTopMaxChunks);
    if (by_keys < 2) return cut;   // any row count: a batch's segments, fewer rows each, split under its sizing
    const int64_t blocks = std::min<int64_t>(sms, (int64_t) rows * by_keys);
    // the candidates, then (when the merge takes two levels) the lists of at most a quarter as many groups of chunks
    const int64_t group_lists = (blocks + 3) / 4;
    return std::max(cut, (size_t) (blocks + group_lists) * (top_k * sizeof(uint64_t) + sizeof(int)) + 512);
}

// Whether the current device lets the two sweep select have its shared memory, in its kernel and in the chunk kernel that uses
// it (set once a device).
static bool two_sweep_select_fits() {
    static std::atomic<int> state[64];   // 0 not asked yet, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int s = state[dev].load(std::memory_order_relaxed);
    if (s == 0) {
        int optin = 0;
        cudaFuncAttributes fa{};
        const bool ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                        cudaFuncGetAttributes(&fa, idx_topk_two_sweep_kernel) == cudaSuccess &&
                        fa.sharedSizeBytes + kTwoSweepSmem <= (size_t) optin &&
                        cudaFuncSetAttribute(idx_topk_two_sweep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int) kTwoSweepSmem) == cudaSuccess &&
                        cudaFuncGetAttributes(&fa, idx_topk_chunk_kernel<false, true>) == cudaSuccess &&
                        fa.sharedSizeBytes + kTwoSweepSmem <= (size_t) optin &&
                        cudaFuncSetAttribute(idx_topk_chunk_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int) kTwoSweepSmem) == cudaSuccess;
        s = ok ? 1 : 2;
        state[dev].store(s, std::memory_order_relaxed);
    }
    return s == 1;
}

void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* scratch, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    const cudaStream_t st = (cudaStream_t) stream;
    if (const int cut = scratch ? cut_chunks(rows, top_k, max_keys, multiprocessors(st)) : 0; cut > 0) {
        const size_t lists = (size_t) rows * cut;
        auto* cand = static_cast<uint64_t*>(scratch);
        auto* count = reinterpret_cast<int*>(cand + lists * top_k);
        auto* hist = reinterpret_cast<uint16_t*>(count + lists);
        const dim3 grid((unsigned) cut, (unsigned) rows);
        bk::launch_pdl(idx_topk_count_kernel, grid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, cut, hist);
        bk::launch_pdl(idx_topk_filter_kernel, grid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, cut,
                       (const uint16_t*) hist, cand, count);
        bk::launch_pdl(idx_topk_pick_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, cut, (const uint64_t*) cand,
                       (const int*) count, sel);
        check("idx_topk");
        return;
    }
    const int chunks = top_chunks(rows, top_k, max_keys, st);
    const int chunk = chunks >= 2 ? (int) ((((max_keys + chunks - 1) / chunks) + 1023) / 1024 * 1024) : 0;
    if (chunks < 2 || !scratch || chunk < top_k) {
        if (max_keys <= 8192) {
            bk::launch_pdl(idx_topk_reg8k_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
        } else if (rows >= 16 && max_keys >= kSampMinKeys && top_k <= kSampMaxTake && samp_select_fits(idx_topk_sampled_kernel)) {
            bk::launch_pdl(idx_topk_sampled_kernel, dim3(rows), dim3(kSampThreads), kSampSmemBytes, st, scores, ld, pos, top_k, sel);
        } else if (two_sweep_select_fits()) {
            bk::launch_pdl(idx_topk_two_sweep_kernel, dim3(rows), dim3(kTopThreads), kTwoSweepSmem, st, scores, ld, pos, top_k, sel);
        } else {
            bk::launch_pdl(idx_topk_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
        }
    } else {
        auto* cand = static_cast<uint64_t*>(scratch);
        auto* count = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + (size_t) rows * chunks * top_k * sizeof(uint64_t));
        const dim3 cgrid((unsigned) chunks, (unsigned) rows);
        if (chunk <= 8192) {
            bk::launch_pdl(idx_topk_chunk_kernel<true>, cgrid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, chunk,
                           chunks, cand, count);
        } else if (two_sweep_select_fits()) {
            bk::launch_pdl(idx_topk_chunk_kernel<false, true>, cgrid, dim3(kTopThreads), kTwoSweepSmem, st, scores, ld, pos, top_k,
                           chunk, chunks, cand, count);
        } else {
            bk::launch_pdl(idx_topk_chunk_kernel<false>, cgrid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, chunk,
                           chunks, cand, count);
        }
        if (chunks > kTopMergeFan) {
            const int groups = (chunks + kTopMergeFan - 1) / kTopMergeFan;
            const size_t listed = ((size_t) rows * chunks * (top_k * sizeof(uint64_t) + sizeof(int)) + 255) & ~(size_t) 255;
            auto* gcand = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch) + listed);
            auto* gcount = reinterpret_cast<int*>(gcand + (size_t) rows * groups * top_k);
            bk::launch_pdl(idx_topk_group_kernel, dim3((unsigned) groups, (unsigned) rows), dim3(kTopThreads), 0, st, pos,
                           top_k, chunk, chunks, groups, (const uint64_t*) cand, (const int*) count, gcand, gcount);
            bk::launch_pdl(idx_topk_merge_groups_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, groups,
                           (const uint64_t*) gcand, (const int*) gcount, sel);
        } else {
            bk::launch_pdl(idx_topk_merge_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, chunks,
                           (const uint64_t*) cand, (const int*) count, sel);
        }
    }
    check("idx_topk");
}

size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys) {
    (void) heads;
    const size_t slice = (size_t) std::min(rows, kAttnSlice);
    const size_t chunks = (size_t) attn_chunks(top_k, max_keys);
    return slice * chunks * kSdsaMaxHeads * (sizeof(Part) + kSdsaHeadDim * sizeof(float)) + 256;
}

int sdsa_pass_rows(int limit, void* stream, int heads, KvFmt fmt, bool decouple_scores) {
    // One block per row. A few blocks in a last wave can cost nearly a full wave.
    // Move them into the next pass when they share the last indexer tile (or always when the attend loop is decoupled).
    const int bsm = fmt == KvFmt::Bf16 ? kRowBlocksPerSm : (heads <= 8 ? 4 : 3);
    const int wave = bsm * multiprocessors((cudaStream_t) stream);
    const int full = limit / wave * wave;
    if (!full) return limit;
    if (decouple_scores) return full;
    return (full - 1) / kScoreRows == (limit - 1) / kScoreRows ? full : limit;
}

void sdsa_attend_rows(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, float* out, void* stream) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend_rows: too many heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = kv_stride(c);
    const bool h8 = heads <= 8;
    switch (c.fmt) {
        case KvFmt::Fp8:
            if (h8) launch_attend_rows_tc<KvFmt::Fp8, 8>(q, ld_q, pos, sel, rows, heads, top_k, scale, c.kv, cs, out, st);
            else launch_attend_rows_tc<KvFmt::Fp8, kSdsaMaxHeads>(q, ld_q, pos, sel, rows, heads, top_k, scale, c.kv, cs, out, st);
            break;
        case KvFmt::Int8:
            if (h8) launch_attend_rows_tc<KvFmt::Int8, 8>(q, ld_q, pos, sel, rows, heads, top_k, scale, c.kv, cs, out, st);
            else launch_attend_rows_tc<KvFmt::Int8, kSdsaMaxHeads>(q, ld_q, pos, sel, rows, heads, top_k, scale, c.kv, cs, out, st);
            break;
        case KvFmt::Bf16:
            if (h8)
                attend_rows_kernel<KvFmt::Bf16, 8><<<(unsigned) rows, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads,
                                                                                             top_k, scale, c.kv, cs, out, 0);
            else
                attend_rows_kernel<KvFmt::Bf16, kSdsaMaxHeads><<<(unsigned) rows, kAttnThreads, 0, st>>>(
                    q, ld_q, pos, sel, heads, top_k, scale, c.kv, cs, out, 0);
            break;
    }
    check("sdsa_attend_rows");
}

void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream,
                 const uint8_t* const* row_kv) {
    launch_sdsa_attend<false>(q, ld_q, pos, sel, rows, heads, top_k, scale, c, max_keys, scratch, out, nullptr, stream,
                              row_kv);
}

void sdsa_attend_q8_1(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, int64_t max_keys, void* scratch, void* out_q8, void* stream,
                      const uint8_t* const* row_kv) {
    launch_sdsa_attend<true>(q, ld_q, pos, sel, rows, heads, top_k, scale, c, max_keys, scratch, nullptr,
                             static_cast<bk::Q81Fm*>(out_q8), stream, row_kv);
}

}  // namespace basalt::models::mistral5
