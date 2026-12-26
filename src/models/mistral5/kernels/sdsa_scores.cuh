// src/models/mistral5/kernels/sdsa_scores.cuh - FP8 indexer key tiles and score stages.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace basalt::models::mistral5 {
namespace {

__device__ __forceinline__ uint8_t to_e4m3(float x) {
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float from_e4m3(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float) v;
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

// A tile's keys are read as 4-byte words (a key's codes, then its scale). Every word of a tile is loaded into registers
// before any is stored to shared memory, so all of a thread's loads are in flight together.
constexpr int kKeyWords = kIdxDim / 4 + 1;
template <int kKeys, int kThreads>
constexpr int kKeyTileLoads = (kKeys * kKeyWords + kThreads - 1) / kThreads;

// The array-reference bounds below are written out: a template-id with two arguments in such a bound is misparsed
// by both the clang host front end and nvcc's device front end.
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

// Narrow (decode) stage: 4 rows x 64 keys per block, 4 warps (16 keys/warp), 4 blocks/SM occupancy.
constexpr int kDecScoreWarps = 4, kDecScoreRows = 4, kDecScoreKeys = 64, kDecWarpKeys = kDecScoreKeys / kDecScoreWarps;
template <bool Fragments>
__device__ void idx_scores_decode_stage(const float* __restrict__ qf, const float* __restrict__ qw,
                                        const int32_t* __restrict__ pos, int rows, int top_k,
                                        const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores,
                                        int64_t ld) {
    const int r0 = blockIdx.y * kDecScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t key0 = (int64_t) blockIdx.x * kDecScoreKeys;
    // Each warp has the same bound, including rows not scored and the last partial block.
    const int last = lane < kDecScoreRows && r0 + lane < rows ? pos[r0 + lane] : -1;
    const int64_t s_n = (int64_t) __reduce_max_sync(0xffffffffu, last) + 1;
    if (s_n <= top_k || key0 >= s_n) return;
    __shared__ __align__(16) uint8_t sa[kDecScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kDecScoreKeys][kScoreLd];
    __shared__ float sks[kDecScoreKeys];
    uint4 packed[4];
    if constexpr (Fragments) {
        const bool active = (lane >> 3) < rows;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            packed[step] = active ? reinterpret_cast<const uint4*>(qf)[step * 32 + lane] : make_uint4(0, 0, 0, 0);
        }
    } else {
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
    }
    // Eight lanes load one aligned cache key in 16-byte pieces. Packed keys can start on a word boundary.
    if (Fragments || ((uintptr_t) idx | (uintptr_t) cs) % 16 == 0) {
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
        // Packed 132-byte keys are word aligned. Stage the tile including scales together.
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
        if constexpr (Fragments) {
            a[0] = packed[ks].x;
            a[1] = packed[ks].y;
            a[2] = packed[ks].z;
            a[3] = packed[ks].w;
        } else {
            a[0] = *reinterpret_cast<const uint32_t*>(&sa[g][ks * 32 + 4 * t]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][ks * 32 + 4 * t]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sa[g][ks * 32 + 16 + 4 * t]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][ks * 32 + 16 + 4 * t]);
        }
#pragma unroll
        for (int j = 0; j < kDecWarpKeys / 8; ++j) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[wbase + j * 8 + g][ks * 32 + 4 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[wbase + j * 8 + g][ks * 32 + 16 + 4 * t]);
            mma_e4m3(acc[j], a, b0, b1);
        }
    }
    if constexpr (Fragments) {
        const int r = g >> 1, h = (g & 1) * 2;
        const int n = r < rows ? pos[r] + 1 : 0;
        const float w0 = r < rows ? qw[r * 4 + h] : 0.f, w1 = r < rows ? qw[r * 4 + h + 1] : 0.f;
        const int kk = wbase + (g & 1) * 8 + 2 * t;
        float v[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float first = __fmul_rn(w0, fmaxf(acc[0][e], 0.f)) + __fmul_rn(w1, fmaxf(acc[0][2 + e], 0.f));
            const float next = __fmul_rn(w0, fmaxf(acc[1][e], 0.f)) + __fmul_rn(w1, fmaxf(acc[1][2 + e], 0.f));
            const float other = __shfl_xor_sync(0xffffffffu, h ? first : next, 4);
            v[e] = ((h ? next : first) + other) * sks[kk + e];
        }
        if (n > top_k && key0 + kk < n) {
            float* dst = scores + r * ld + key0 + kk;
            if (key0 + kk + 1 < n && !((uintptr_t) dst & 7))
                *reinterpret_cast<float2*>(dst) = make_float2(v[0], v[1]);
            else {
                dst[0] = v[0];
                if (key0 + kk + 1 < n) dst[1] = v[1];
            }
        }
    } else {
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
}

constexpr int kScoreTilesPerBlock = 8;   // key tiles a wide block runs, at most, when there are many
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

template <bool kStream, bool Packed>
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
                    const size_t col = ((size_t) rq * kIdxHeads + 2 * tau + (q & 1)) * kIdxDim + ks * 32 + (q >> 1) * 16 + 4 * t;
                    if constexpr (Packed) {
                        word = reinterpret_cast<const uint32_t*>(qf)[col / 4];
                    } else {
                        const float4 v = *reinterpret_cast<const float4*>(qf + col);
                        word = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                               (uint32_t) to_e4m3(v.w) << 24;
                    }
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

}  // namespace
}  // namespace basalt::models::mistral5
