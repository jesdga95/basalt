// src/models/mistral5/kernels/sdsa.cu - the sparse MQA (basalt/models/mistral5/kernels.hpp): cache rows, the FP8
// indexer's scores and top-k, and the attention over the chosen keys. A row's work is split by its own key count only, so
// its bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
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

// The smallest power of two at least amax / 448 (0 for 0): the release's FP8 row scale.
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

// A warp's 128 values (4 a lane, lane + 32 i) as E4M3 under a power-of-two scale; returns the scale.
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
__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                                const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, int64_t cs, int fmt) {
    bk::pdl_wait();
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
        for (int i = 0; i < 4; ++i) {   // round to nearest even
            const uint32_t u = __float_as_uint(x[i]);
            b[lane + 32 * i] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        return;
    }
    const float s = f == KvFmt::Fp8 ? fp8_group(x, row + g * 128, lane) : int8_group(x, row + g * 128, lane);
    if (lane == 0) reinterpret_cast<float*>(row + 2 * kSdsaHeadDim)[g] = s;
}

// Block per row: warp 0 the key's layernorm and codes, warps 1.. a head's q codes and weight each.
__global__ void idx_prepare_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                   const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                   const int32_t* __restrict__ pos, int heads, float head_scale, uint8_t* __restrict__ idx,
                                   int64_t cs, float* __restrict__ qf, float* __restrict__ qw) {
    bk::pdl_wait();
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

// m16n8k32 e4m3 x e4m3 -> f32 on the block-scaled MMA with both scales 2^0: the products exact, the sums the tensor core's.
__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    constexpr unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z),
                   "h"(z));
}

// grid (key tiles, row groups): kScoreRows rows (kIdxHeads A rows each, row-major (row, head)) against kScoreKeys keys,
// a warp kScoreRows / kScoreWarps rows. Every (row, head, key) dot is one row of A against one column of B over the same
// four k steps, so a row's scores do not depend on the rows beside it.
constexpr int kIdxHeads = 4;
constexpr int kScoreKeys = 128, kScoreWarps = 8, kScoreRows = kScoreWarps * 16 / kIdxHeads;
constexpr int kScoreLd = kIdxDim + 16;   // smem bytes a row: 36 words, so a fragment's 32 loads hit 32 banks
__global__ void __launch_bounds__(kScoreWarps * 32) idx_scores_kernel(const float* __restrict__ qf, const float* __restrict__ qw,
                                                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                                                      const uint8_t* __restrict__ idx, int64_t cs,
                                                                      float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    const int r0 = blockIdx.y * kScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t key0 = (int64_t) blockIdx.x * kScoreKeys;
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;   // the most keys a scored row of the group has
        for (int i = 0; i < kScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n;
    }
    __shared__ __align__(16) uint8_t sa[kScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kScoreKeys][kScoreLd];
    __shared__ float sks[kScoreKeys];
    __syncthreads();
    if (key0 >= s_n) return;
    for (int i = threadIdx.x; i < kScoreRows * kIdxHeads * kIdxDim / 4; i += kScoreWarps * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        uint32_t w = 0;
        if (r0 + ar / kIdxHeads < rows) {
            const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
            w = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                (uint32_t) to_e4m3(v.w) << 24;
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * c]) = w;
    }
    for (int i = threadIdx.x; i < kScoreKeys * (kIdxDim / 4 + 1); i += kScoreWarps * 32) {
        const int kk = i / (kIdxDim / 4 + 1), c = i % (kIdxDim / 4 + 1);
        const int64_t key = key0 + kk;
        const uint32_t w = key < s_n ? *reinterpret_cast<const uint32_t*>(idx + (size_t) key * cs + 4 * c) : 0u;
        if (c < kIdxDim / 4) *reinterpret_cast<uint32_t*>(&sb[kk][4 * c]) = w;
        else sks[kk] = __uint_as_float(w);
    }
    __syncthreads();
    const int g = lane >> 2, t = lane & 3;
    float acc[kScoreKeys / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kIdxDim / 32; ++ks) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 4 * t]);
        a[1] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 4 * t]);
        a[2] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 16 + 4 * t]);
        a[3] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
        for (int j = 0; j < kScoreKeys / 8; ++j) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 4 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 16 + 4 * t]);
            mma_e4m3(acc[j], a, b0, b1);
        }
    }
    // A row g of the warp's tile is (row warp * 4 + g / 4, head g % 4), row g + 8 the row two further on: the heads of a
    // row are the lanes 4 apart, summed by two shuffles.
    const int h = g & 3;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + warp * (16 / kIdxHeads) + (g >> 2) + 2 * half;
        const bool live = r < rows && (int64_t) pos[r < rows ? r : 0] + 1 > top_k;
        const float w = live ? qw[(size_t) r * kIdxHeads + h] : 0.f;
        const int64_t n = live ? (int64_t) pos[r] + 1 : 0;
#pragma unroll
        for (int j = 0; j < kScoreKeys / 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int kk = j * 8 + 2 * t + e;
                if (h == 0 && key0 + kk < n) scores[(size_t) r * ld + key0 + kk] = v * sks[kk];
            }
    }
}

// An orderable key of a score: a larger score, a larger key.
__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The top_k keys of a row: the threshold by a radix select (8 bits a pass), then the keys above it and the first ties in
// position order. A short row is one block's work. A long row among few is split in two stages so that more blocks work
// on it: each block takes the top_k of its chunk of the row, and one block takes the top_k of those candidates. A key
// among the row's top_k is among the top_k of its own chunk, and the candidates stay in position order, so both ways give
// the same keys in the same order.
constexpr int kTopThreads = 1024;
constexpr int kTopChunkKeys = 32768;   // the keys of a chunk, at least
constexpr int kTopMaxChunks = 64;

struct TopShared {
    uint32_t hist[256];
    uint32_t prefix, want;
    int warp_cnt[kTopThreads / 32];
    int wt[kTopThreads / 32];
    int base;
};

// The `take` elements of the n that rank first (a larger key first, the lower index on a tie): out(rank, i) for each, ranks
// in index order. elem(i, key) gives an element's key, or false for a hole.
template <class Elem, class Out>
__device__ __forceinline__ void top_select(TopShared& sm, int64_t n, uint32_t take, Elem elem, Out out) {
    uint32_t pre = 0, mask = 0;
    uint32_t want = take;   // keys still to take at or below the prefix
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += kTopThreads) sm.hist[i] = 0;
        __syncthreads();
        for (int64_t i = threadIdx.x; i < n; i += kTopThreads) {
            uint32_t k;
            if (elem(i, k) && (k & mask) == pre) atomicAdd(&sm.hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t acc = 0;
            int d = 255;
            for (; d > 0; --d) {
                if (acc + sm.hist[d] >= want) break;
                acc += sm.hist[d];
            }
            sm.prefix = pre | ((uint32_t) d << shift);
            sm.want = want - acc;
        }
        __syncthreads();
        pre = sm.prefix;
        want = sm.want;
        mask |= 255u << shift;
        __syncthreads();
    }
    // pre: the threshold key; want: the ties to take (the lowest indices first)
    const uint32_t thr = pre;
    if (threadIdx.x == 0) sm.base = 0;
    __syncthreads();
    int ties_taken = 0;   // block-uniform
    for (int64_t c0 = 0; c0 < n; c0 += kTopThreads) {
        const int64_t i = c0 + threadIdx.x;
        uint32_t k = 0;
        const bool valid = i < n && elem(i, k);
        const bool above = valid && k > thr, tie = valid && k == thr;
        // the ties before this one in the chunk
        const unsigned tb = __ballot_sync(0xffffffffu, tie);
        const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
        if (lane == 0) sm.wt[w] = __popc(tb);
        __syncthreads();
        int before_t = 0, all_t = 0;
        for (int j = 0; j < kTopThreads / 32; ++j) {
            if (j < w) before_t += sm.wt[j];
            all_t += sm.wt[j];
        }
        const unsigned lt = (1u << lane) - 1u;
        const int my_t = ties_taken + before_t + __popc(tb & lt);
        const bool keep = above || (tie && my_t < (int) want);
        const unsigned kb = __ballot_sync(0xffffffffu, keep);
        __syncthreads();
        if (lane == 0) sm.warp_cnt[w] = __popc(kb);
        __syncthreads();
        int before = 0, total = 0;
        for (int j = 0; j < kTopThreads / 32; ++j) {
            if (j < w) before += sm.warp_cnt[j];
            total += sm.warp_cnt[j];
        }
        if (keep) out(sm.base + before + __popc(kb & lt), i);
        ties_taken += all_t;
        __syncthreads();
        if (threadIdx.x == 0) sm.base += total;
        __syncthreads();
    }
}

// Block per scored row, the row whole.
__global__ void __launch_bounds__(kTopThreads) idx_topk_kernel(const float* __restrict__ scores, int64_t ld,
                                                               const int32_t* __restrict__ pos, int top_k,
                                                               int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopShared sm;
    top_select(
        sm, n, (uint32_t) top_k, [&](int64_t i, uint32_t& k) { k = order_key(s[i]); return true; },
        [&](int rank, int64_t i) { sel[(size_t) r * top_k + rank] = (int32_t) i; });
}

// Grid (chunk, row): the top of the chunk's keys, as (key, position) in position order, and how many there are.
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
    uint64_t* o = cand + ((size_t) r * chunks + c) * top_k;
    if (threadIdx.x == 0) count[(size_t) r * chunks + c] = (int) take;
    __shared__ TopShared sm;
    top_select(
        sm, m, take, [&](int64_t i, uint32_t& k) { k = order_key(s[i]); return true; },
        [&](int rank, int64_t i) { o[rank] = ((uint64_t) order_key(s[i]) << 32) | (uint32_t) (c0 + i); });
}

// Block per scored row: the top_k of the chunks' candidates.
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
    __shared__ TopShared sm;
    top_select(
        sm, (int64_t) used * top_k, (uint32_t) top_k,
        [&](int64_t i, uint32_t& k) {
            const int c = (int) (i / top_k), j = (int) (i - (int64_t) c * top_k);
            if (j >= nr[c]) return false;
            k = (uint32_t) (cr[i] >> 32);
            return true;
        },
        [&](int rank, int64_t i) { sel[(size_t) r * top_k + rank] = (int32_t) (cr[i] & 0xffffffffu); });
}

// grid (chunk, row): the chunk's kAttnChunk keys of the row in tiles of kAttnKeys on the BF16 tensor cores, online
// softmax per head; the chunk's max, sum and unnormalised output per head into the scratch. A row's chunks depend on
// its own query and keys alone, so a row computes the same bits in any window.
constexpr int kAttnThreads = 256;
constexpr int kAttnKeys = 32;
constexpr int kAttnChunk = 64;
constexpr int kAttnSlice = 128;           // rows a scratch holds
constexpr int kKvLd = kSdsaHeadDim + 8;   // bf16 a staged row: 528 B, so ldmatrix's 8 rows hit 32 banks
constexpr int kPLd = kAttnKeys + 8;

struct Part {
    float m, l;
};

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
// m16n8k16 bf16 x bf16 -> f32
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Four elements of a cache row from element i (a multiple of 4) as BF16, exact: codes widen, BF16 rows copy.
__device__ __forceinline__ uint2 kv_bf16x4(const uint8_t* row, int part, int i, KvFmt f) {
    if (f == KvFmt::Bf16) return *reinterpret_cast<const uint2*>(row + 2 * ((size_t) part * kSdsaHeadDim + i));
    const uint32_t c4 = *reinterpret_cast<const uint32_t*>(row + part * kSdsaHeadDim + i);
    float x[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint8_t c = (uint8_t) (c4 >> (8 * b));
        x[b] = f == KvFmt::Fp8 ? from_e4m3(c) : (float) (int8_t) c;
    }
    return make_uint2(pack_bf16(x[0], x[1]), pack_bf16(x[2], x[3]));
}

struct AttnSmem {
    __nv_bfloat16 k[kAttnKeys][kKvLd];   // the tile's key codes, BF16
    __nv_bfloat16 v[kAttnKeys][kKvLd];   // its value codes
    __nv_bfloat16 p[2][kSdsaMaxHeads][kPLd];   // per value group: probability x value scale
    float s[2][kSdsaMaxHeads][kAttnKeys];      // per key group: the scaled partial dots
    float ks[2][kAttnKeys], vs[2][kAttnKeys];   // per group: key, value scales
    float m[kSdsaMaxHeads], l[kSdsaMaxHeads], alpha[kSdsaMaxHeads];
};

// Warps 0-3 take dims 0-127 (scale group 0), 4-7 dims 128-255: in the dots a warp the keys 8 (w % 4) .. +8 over its
// group's dims; in the output a warp its group's dims 32 (w % 4) .. +32.
__global__ void __launch_bounds__(kAttnThreads) attend_kernel(const float* __restrict__ q, int64_t ld_q,
                                                              const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
                                                              int heads, int top_k, float scale,
                                                              const uint8_t* __restrict__ cache0,
                                                              const uint8_t* const* __restrict__ row_cache, int64_t cs, int fmt,
                                                              int chunks, Part* __restrict__ parts, float* __restrict__ outs, int r0) {
    bk::pdl_wait();
    const int r = r0 + blockIdx.y, c = blockIdx.x, rs = blockIdx.y;
    const uint8_t* __restrict__ cache = row_cache ? row_cache[r] : cache0;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const int64_t k0 = (int64_t) c * kAttnChunk;
    if (k0 >= nk) return;
    const int64_t k1 = min(nk, k0 + kAttnChunk);
    const KvFmt f = (KvFmt) fmt;
    const size_t rb = (size_t) cs;
    __shared__ __align__(16) AttnSmem sm;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int grp = warp >> 2, wq = warp & 3;
    // the warp's query fragments over its group's dims, BF16, in registers for the chunk
    uint32_t qa[8][4];
    {
        const float* qr = q + (size_t) r * ld_q;
        auto at = [&](int h, int d) { return h < heads ? qr[(size_t) h * kSdsaHeadDim + d] : 0.f; };
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d = grp * 128 + ks * 16 + 2 * t;
            qa[ks][0] = pack_bf16(at(g, d), at(g, d + 1));
            qa[ks][1] = pack_bf16(at(g + 8, d), at(g + 8, d + 1));
            qa[ks][2] = pack_bf16(at(g, d + 8), at(g, d + 9));
            qa[ks][3] = pack_bf16(at(g + 8, d + 8), at(g + 8, d + 9));
        }
    }
    if (threadIdx.x < kSdsaMaxHeads) {
        sm.m[threadIdx.x] = -INFINITY;
        sm.l[threadIdx.x] = 0.f;
    }
    float o[4][4] = {};
    for (int64_t t0 = k0; t0 < k1; t0 += kAttnKeys) {
        const int nt = (int) min((int64_t) kAttnKeys, k1 - t0);
        // stage: a thread 4 elements of a key or value row at a time, the lanes along a row
        for (int i = threadIdx.x; i < kAttnKeys * 2 * (kSdsaHeadDim / 4); i += kAttnThreads) {
            const int kk = i / (2 * (kSdsaHeadDim / 4)), part = (i / (kSdsaHeadDim / 4)) & 1, e = 4 * (i % (kSdsaHeadDim / 4));
            uint2 w = make_uint2(0u, 0u);
            if (kk < nt) {
                const int64_t key = n > top_k ? (int64_t) sel[(size_t) r * top_k + t0 + kk] : t0 + kk;
                w = kv_bf16x4(cache + (size_t) key * rb, part, e, f);
            }
            *reinterpret_cast<uint2*>(part ? &sm.v[kk][e] : &sm.k[kk][e]) = w;
        }
        if (threadIdx.x < kAttnKeys * 4) {
            const int kk = threadIdx.x >> 2, j = threadIdx.x & 3;   // j: key group 0, 1, value group 0, 1
            float sc = 0.f;
            if (kk < nt) {
                const int64_t key = n > top_k ? (int64_t) sel[(size_t) r * top_k + t0 + kk] : t0 + kk;
                sc = f == KvFmt::Bf16 ? 1.f : reinterpret_cast<const float*>(cache + (size_t) key * rb + 2 * kSdsaHeadDim)[j];
            }
            (j < 2 ? sm.ks[j] : sm.vs[j - 2])[kk] = sc;
        }
        __syncthreads();
        // the dots: (16 heads) x (8 keys) over the group's 128 dims, scaled by the keys' group scales
        {
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, &sm.k[wq * 8 + (lane & 7)][grp * 128 + ks * 16 + ((lane >> 3) & 1) * 8]);
                mma_bf16(acc, qa[ks], b0, b1);
            }
            const int kk = wq * 8 + 2 * t;
            sm.s[grp][g][kk] = acc[0] * sm.ks[grp][kk];
            sm.s[grp][g][kk + 1] = acc[1] * sm.ks[grp][kk + 1];
            sm.s[grp][g + 8][kk] = acc[2] * sm.ks[grp][kk];
            sm.s[grp][g + 8][kk + 1] = acc[3] * sm.ks[grp][kk + 1];
        }
        __syncthreads();
        // softmax: a head per 16 lanes, 2 keys a lane
        {
            const int h = threadIdx.x >> 4, kp = (threadIdx.x & 15) * 2;
            float sv[2], mx = -INFINITY;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sv[e] = h < heads && kp + e < nt ? (sm.s[0][h][kp + e] + sm.s[1][h][kp + e]) * scale : -INFINITY;
                mx = fmaxf(mx, sv[e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
            const float mo = sm.m[h], mn = fmaxf(mo, mx);
            float ps = 0.f;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float pv = sv[e] == -INFINITY ? 0.f : expf(sv[e] - mn);
                ps += pv;
                sm.p[0][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[0][kp + e]);
                sm.p[1][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[1][kp + e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
            __syncwarp();
            if ((threadIdx.x & 15) == 0) {
                const float a = mo == -INFINITY ? 0.f : expf(mo - mn);
                sm.alpha[h] = a;
                sm.l[h] = sm.l[h] * a + ps;
                sm.m[h] = mn;
            }
        }
        __syncthreads();
        // the outputs: (16 heads) x (the warp's 32 dims) += P' x V over the tile's keys
        {
            const float a0 = sm.alpha[g], a1 = sm.alpha[g + 8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j][0] *= a0, o[j][1] *= a0, o[j][2] *= a1, o[j][3] *= a1;
            }
#pragma unroll
            for (int ks = 0; ks < kAttnKeys / 16; ++ks) {
                uint32_t pa[4];
                ldsm_x4(pa, &sm.p[grp][lane & 15][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    ldsm_x2_t(b0, b1, &sm.v[ks * 16 + (lane & 15)][grp * 128 + wq * 32 + j * 8]);
                    mma_bf16(o[j], pa, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
        if (g < heads) *reinterpret_cast<float2*>(outs + (pi + g) * kSdsaHeadDim + d) = make_float2(o[j][0], o[j][1]);
        if (g + 8 < heads) *reinterpret_cast<float2*>(outs + (pi + g + 8) * kSdsaHeadDim + d) = make_float2(o[j][2], o[j][3]);
    }
    if (threadIdx.x < heads) parts[pi + threadIdx.x] = {sm.m[threadIdx.x], sm.l[threadIdx.x]};
}

// A cache row's four elements from element i as they lie (codes, or BF16 pairs), and as BF16 (exact): the prompt
// kernel's loads ahead of their conversion.
__device__ __forceinline__ uint2 kv_raw4(const uint8_t* row, int part, int i, KvFmt f) {
    if (f == KvFmt::Bf16) return *reinterpret_cast<const uint2*>(row + 2 * ((size_t) part * kSdsaHeadDim + i));
    return make_uint2(*reinterpret_cast<const uint32_t*>(row + part * kSdsaHeadDim + i), 0u);
}
__device__ __forceinline__ uint2 raw_bf16x4(uint2 w, KvFmt f) {
    if (f == KvFmt::Bf16) return w;
    float x[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint8_t c = (uint8_t) (w.x >> (8 * b));
        x[b] = f == KvFmt::Fp8 ? from_e4m3(c) : (float) (int8_t) c;
    }
    return make_uint2(pack_bf16(x[0], x[1]), pack_bf16(x[2], x[3]));
}

// A prompt chunk's attention: a block per row over all its keys (tiles of kAttnKeys, the math of attend_kernel's tiles in
// one online softmax), the next tile's cache rows loaded into registers while the tile before computes, the output
// normalised in place (no chunk scratch, no merge).
constexpr int kRowItems = kAttnKeys * 2 * (kSdsaHeadDim / 4) / kAttnThreads;   // staged 4-element pieces a thread a tile
__global__ void __launch_bounds__(kAttnThreads) attend_rows_kernel(const float* __restrict__ q, int64_t ld_q,
                                                                   const int32_t* __restrict__ pos,
                                                                   const int32_t* __restrict__ sel, int heads, int top_k,
                                                                   float scale, const uint8_t* __restrict__ cache, int64_t cs,
                                                                   int fmt, float* __restrict__ out, int r0) {
    const int r = r0 + blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const KvFmt f = (KvFmt) fmt;
    const size_t rb = (size_t) cs;
    const int32_t* rsel = n > top_k ? sel + (size_t) r * top_k : nullptr;
    __shared__ __align__(16) AttnSmem sm;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int grp = warp >> 2, wq = warp & 3;
    // this thread's staged pieces: keys kk0 + 2 j, part `part`, elements e..e+3; and one scale (threads below 128)
    const int kk0 = threadIdx.x / (2 * (kSdsaHeadDim / 4)), part = (threadIdx.x / (kSdsaHeadDim / 4)) & 1,
              e = 4 * (threadIdx.x % (kSdsaHeadDim / 4));
    const int skk = threadIdx.x >> 2, sj = threadIdx.x & 3;
    uint32_t qa[8][4];
    {
        const float* qr = q + (size_t) r * ld_q;
        auto at = [&](int h, int d) { return h < heads ? qr[(size_t) h * kSdsaHeadDim + d] : 0.f; };
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d = grp * 128 + ks * 16 + 2 * t;
            qa[ks][0] = pack_bf16(at(g, d), at(g, d + 1));
            qa[ks][1] = pack_bf16(at(g + 8, d), at(g + 8, d + 1));
            qa[ks][2] = pack_bf16(at(g, d + 8), at(g, d + 9));
            qa[ks][3] = pack_bf16(at(g + 8, d + 8), at(g + 8, d + 9));
        }
    }
    if (threadIdx.x < kSdsaMaxHeads) {
        sm.m[threadIdx.x] = -INFINITY;
        sm.l[threadIdx.x] = 0.f;
    }
    uint2 raw[kRowItems];
    float sraw = 0.f;
    auto fetch = [&](int64_t t0) {
        const int nt = (int) min((int64_t) kAttnKeys, nk - t0);
#pragma unroll
        for (int j = 0; j < kRowItems; ++j) {
            const int kk = kk0 + 2 * j;
            raw[j] = make_uint2(0u, 0u);
            if (kk < nt) {
                const int64_t key = rsel ? (int64_t) rsel[t0 + kk] : t0 + kk;
                raw[j] = kv_raw4(cache + (size_t) key * rb, part, e, f);
            }
        }
        if (threadIdx.x < kAttnKeys * 4) {
            sraw = 0.f;
            if (skk < nt) {
                const int64_t key = rsel ? (int64_t) rsel[t0 + skk] : t0 + skk;
                sraw = f == KvFmt::Bf16 ? 1.f : reinterpret_cast<const float*>(cache + (size_t) key * rb + 2 * kSdsaHeadDim)[sj];
            }
        }
    };
    float o[4][4] = {};
    if (nk > 0) fetch(0);
    for (int64_t t0 = 0; t0 < nk; t0 += kAttnKeys) {
        const int nt = (int) min((int64_t) kAttnKeys, nk - t0);
        __syncthreads();   // the tile before is done with the staging
#pragma unroll
        for (int j = 0; j < kRowItems; ++j) {
            const int kk = kk0 + 2 * j;
            *reinterpret_cast<uint2*>(part ? &sm.v[kk][e] : &sm.k[kk][e]) = raw_bf16x4(raw[j], f);
        }
        if (threadIdx.x < kAttnKeys * 4) (sj < 2 ? sm.ks[sj] : sm.vs[sj - 2])[skk] = sraw;
        __syncthreads();
        if (t0 + kAttnKeys < nk) fetch(t0 + kAttnKeys);   // in flight while this tile computes
        {
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, &sm.k[wq * 8 + (lane & 7)][grp * 128 + ks * 16 + ((lane >> 3) & 1) * 8]);
                mma_bf16(acc, qa[ks], b0, b1);
            }
            const int kk = wq * 8 + 2 * t;
            sm.s[grp][g][kk] = acc[0] * sm.ks[grp][kk];
            sm.s[grp][g][kk + 1] = acc[1] * sm.ks[grp][kk + 1];
            sm.s[grp][g + 8][kk] = acc[2] * sm.ks[grp][kk];
            sm.s[grp][g + 8][kk + 1] = acc[3] * sm.ks[grp][kk + 1];
        }
        __syncthreads();
        {
            const int h = threadIdx.x >> 4, kp = (threadIdx.x & 15) * 2;
            float sv[2], mx = -INFINITY;
#pragma unroll
            for (int e2 = 0; e2 < 2; ++e2) {
                sv[e2] = h < heads && kp + e2 < nt ? (sm.s[0][h][kp + e2] + sm.s[1][h][kp + e2]) * scale : -INFINITY;
                mx = fmaxf(mx, sv[e2]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
            const float mo = sm.m[h], mn = fmaxf(mo, mx);
            float ps = 0.f;
#pragma unroll
            for (int e2 = 0; e2 < 2; ++e2) {
                const float pv = sv[e2] == -INFINITY ? 0.f : expf(sv[e2] - mn);
                ps += pv;
                sm.p[0][h][kp + e2] = __float2bfloat16_rn(pv * sm.vs[0][kp + e2]);
                sm.p[1][h][kp + e2] = __float2bfloat16_rn(pv * sm.vs[1][kp + e2]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
            __syncwarp();
            if ((threadIdx.x & 15) == 0) {
                const float a = mo == -INFINITY ? 0.f : expf(mo - mn);
                sm.alpha[h] = a;
                sm.l[h] = sm.l[h] * a + ps;
                sm.m[h] = mn;
            }
        }
        __syncthreads();
        {
            const float a0 = sm.alpha[g], a1 = sm.alpha[g + 8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j][0] *= a0, o[j][1] *= a0, o[j][2] *= a1, o[j][3] *= a1;
            }
#pragma unroll
            for (int ks = 0; ks < kAttnKeys / 16; ++ks) {
                uint32_t pa[4];
                ldsm_x4(pa, &sm.p[grp][lane & 15][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    ldsm_x2_t(b0, b1, &sm.v[ks * 16 + (lane & 15)][grp * 128 + wq * 32 + j * 8]);
                    mma_bf16(o[j], pa, b0, b1);
                }
            }
        }
    }
    __syncthreads();
    const float l0 = sm.l[g], l1 = g + 8 < kSdsaMaxHeads ? sm.l[g + 8] : 1.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
        if (g < heads)
            *reinterpret_cast<float2*>(out + ((size_t) r * heads + g) * kSdsaHeadDim + d) = make_float2(o[j][0] / l0, o[j][1] / l0);
        if (g + 8 < heads)
            *reinterpret_cast<float2*>(out + ((size_t) r * heads + g + 8) * kSdsaHeadDim + d) =
                make_float2(o[j][2] / l1, o[j][3] / l1);
    }
}

// Grid (head, row), a thread a dim: the head's chunks merged in order.
__global__ void __launch_bounds__(kSdsaHeadDim) merge_kernel(const int32_t* __restrict__ pos, int top_k, int chunks,
                                                             const Part* __restrict__ parts, const float* __restrict__ outs,
                                                             float* __restrict__ out, int r0) {
    bk::pdl_wait();
    const int h = blockIdx.x, heads = gridDim.x, rs = blockIdx.y, r = r0 + rs, d = threadIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const int nc = (int) ((nk + kAttnChunk - 1) / kAttnChunk);
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, parts[((size_t) rs * chunks + c) * kSdsaMaxHeads + h].m);
    float L = 0.f, O = 0.f;
    for (int c = 0; c < nc; ++c) {
        const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
        const float a = expf(parts[pi].m - M);
        L += parts[pi].l * a;
        O += outs[pi * kSdsaHeadDim + d] * a;
    }
    out[((size_t) r * heads + h) * kSdsaHeadDim + d] = O / L;
}

int attn_chunks(int top_k, int64_t max_keys) {
    const int64_t nk = std::min<int64_t>(top_k, max_keys);
    return (int) ((nk + kAttnChunk - 1) / kAttnChunk);
}

}  // namespace

void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(kv_store_kernel, dim3(rows), dim3(128), 0, (cudaStream_t) stream, k, v, ld, pos, c.kv, kv_stride(c), (int) c.fmt);
    check("kv_store");
}

void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream) {
    if (rows <= 0) return;
    if (heads > kIdxMaxHeads) throw std::runtime_error("mistral5 idx_prepare: too many indexer heads");
    bk::launch_pdl(idx_prepare_kernel, dim3(rows), dim3(32 * (heads + 1)), 0, (cudaStream_t) stream, q, kw, ld_kw,
        k_norm, k_bias, eps, pos, heads, head_scale, c.idx, idx_stride(c), qf, qw);
    check("idx_prepare");
}

void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (heads != kIdxHeads) throw std::runtime_error("mistral5 idx_scores: the indexer has 4 heads");
    const dim3 grid((unsigned) ((max_keys + kScoreKeys - 1) / kScoreKeys), (unsigned) ((rows + kScoreRows - 1) / kScoreRows));
    bk::launch_pdl(idx_scores_kernel, dim3(grid), dim3(kScoreWarps * 32), 0, (cudaStream_t) stream, qf, qw, pos, rows,
        top_k, c.idx, idx_stride(c), scores, ld);
    check("idx_scores");
}

static int multiprocessors() {
    static const int sms = [] {
        int dev = 0, n = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        return std::max(n, 1);
    }();
    return sms;
}

// The chunks a call's rows are split into: one when the rows already fill the card. Splitting is only chosen when the
// call's blocks, rows times chunks, fit the card's multiprocessors, so the scratch below bounds every call.
static int top_chunks(int rows, int64_t max_keys) {
    const int64_t by_keys = (max_keys + kTopChunkKeys - 1) / kTopChunkKeys;
    return (int) std::max<int64_t>(1, std::min<int64_t>({by_keys, multiprocessors() / std::max(rows, 1), kTopMaxChunks}));
}

size_t idx_topk_scratch_bytes(int rows, int top_k, int64_t max_keys) {
    const int64_t by_keys = std::min<int64_t>((max_keys + kTopChunkKeys - 1) / kTopChunkKeys, kTopMaxChunks);
    if (by_keys < 2) return 0;   // any row count: a batch's segments, fewer rows each, split under its sizing
    const int64_t blocks = std::min<int64_t>(multiprocessors(), (int64_t) rows * by_keys);
    return (size_t) blocks * (top_k * sizeof(uint64_t) + sizeof(int)) + 256;
}

void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* scratch, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    const cudaStream_t st = (cudaStream_t) stream;
    const int chunks = top_chunks(rows, max_keys);
    if (chunks < 2) {
        bk::launch_pdl(idx_topk_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
    } else {
        const int chunk = (int) ((((max_keys + chunks - 1) / chunks) + 1023) / 1024 * 1024);
        auto* cand = static_cast<uint64_t*>(scratch);
        auto* count = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + (size_t) rows * chunks * top_k * sizeof(uint64_t));
        bk::launch_pdl(idx_topk_chunk_kernel, dim3((unsigned) chunks, (unsigned) rows), dim3(kTopThreads), 0, st, scores, ld,
                       pos, top_k, chunk, chunks, cand, count);
        bk::launch_pdl(idx_topk_merge_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, chunks,
                       (const uint64_t*) cand, (const int*) count, sel);
    }
    check("idx_topk");
}

size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys) {
    (void) heads;
    const size_t slice = (size_t) std::min(rows, kAttnSlice);
    const size_t chunks = (size_t) attn_chunks(top_k, max_keys);
    return slice * chunks * kSdsaMaxHeads * (sizeof(Part) + kSdsaHeadDim * sizeof(float)) + 256;
}

void sdsa_attend_rows(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, float* out, void* stream) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend_rows: too many heads");
    attend_rows_kernel<<<(unsigned) rows, kAttnThreads, 0, (cudaStream_t) stream>>>(q, ld_q, pos, sel, heads, top_k, scale, c.kv,
                                                                                    kv_stride(c), (int) c.fmt, out, 0);
    check("sdsa_attend_rows");
}

void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream,
                 const uint8_t* const* row_kv) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend: too many heads");
    const int chunks = attn_chunks(top_k, max_keys);
    const int slice = std::min(rows, kAttnSlice);
    Part* parts = static_cast<Part*>(scratch);
    float* outs = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) +
                                           (((size_t) slice * chunks * kSdsaMaxHeads * sizeof(Part) + 255) & ~(size_t) 255));
    const cudaStream_t st = (cudaStream_t) stream;
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int n = std::min(slice, rows - r0);
        bk::launch_pdl(attend_kernel, dim3((unsigned) chunks, (unsigned) n), dim3(kAttnThreads), 0, st, q, ld_q, pos,
            sel, heads, top_k, scale, c.kv, row_kv, kv_stride(c), (int) c.fmt, chunks, parts, outs, r0);
        bk::launch_pdl(merge_kernel, dim3((unsigned) heads, (unsigned) n), dim3(kSdsaHeadDim), 0, st, pos, top_k, chunks,
            parts, outs, out, r0);
    }
    check("sdsa_attend");
}

}  // namespace basalt::models::mistral5
