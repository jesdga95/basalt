// src/models/mistral5/kernels/sdsa.cu - the sparse MQA (basalt/models/mistral5/kernels.hpp): cache rows, the FP8
// indexer's scores and top-k, and the attention over the chosen keys. A row's work is split by its own key count only, so
// its bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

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
                                const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, int fmt) {
    const int r = blockIdx.x, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* src = (g < 2 ? k : v) + (size_t) r * ld + (g & 1) * 128;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = src[lane + 32 * i];
    const KvFmt f = (KvFmt) fmt;
    uint8_t* row = cache + (size_t) pos[r] * kv_row_bytes(f);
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

// The value of element i (0..255) of the key (part 0) or value (part 1) of a cache row.
__device__ __forceinline__ float kv_at(const uint8_t* row, int part, int i, KvFmt f) {
    if (f == KvFmt::Bf16) return __uint_as_float((uint32_t) reinterpret_cast<const uint16_t*>(row)[part * 256 + i] << 16);
    const float s = reinterpret_cast<const float*>(row + 2 * kSdsaHeadDim)[part * 2 + (i >> 7)];
    const uint8_t c = row[part * 256 + i];
    return (f == KvFmt::Fp8 ? from_e4m3(c) : (float) (int8_t) c) * s;
}

// Block per row: warp 0 the key's layernorm and codes, warps 1.. a head's q codes and weight each.
__global__ void idx_prepare_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                   const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                   const int32_t* __restrict__ pos, int heads, float head_scale, uint8_t* __restrict__ idx,
                                   float* __restrict__ qf, float* __restrict__ qw) {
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
        uint8_t* row = idx + (size_t) pos[r] * kIdxRowBytes;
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

// grid (key blocks, rows): a thread a key.
constexpr int kScoreKeys = 128;
__global__ void __launch_bounds__(kScoreKeys) idx_scores_kernel(const float* __restrict__ qf, const float* __restrict__ qw,
                                                                const int32_t* __restrict__ pos, int heads, int top_k,
                                                                const uint8_t* __restrict__ idx, float* __restrict__ scores,
                                                                int64_t ld) {
    const int r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int64_t key = (int64_t) blockIdx.x * kScoreKeys + threadIdx.x;
    __shared__ float sq[kIdxMaxHeads][kIdxDim];
    __shared__ float sw[kIdxMaxHeads];
    for (int i = threadIdx.x; i < heads * kIdxDim; i += kScoreKeys) sq[i / kIdxDim][i % kIdxDim] = qf[(size_t) r * heads * kIdxDim + i];
    if (threadIdx.x < heads) sw[threadIdx.x] = qw[(size_t) r * heads + threadIdx.x];
    __syncthreads();
    if (key >= n) return;
    const uint8_t* row = idx + (size_t) key * kIdxRowBytes;
    float dot[kIdxMaxHeads] = {};
    for (int i = 0; i < kIdxDim; i += 4) {
        const uint32_t c4 = *reinterpret_cast<const uint32_t*>(row + i);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float kv = from_e4m3((uint8_t) (c4 >> (8 * b)));
            for (int h = 0; h < heads; ++h) dot[h] += sq[h][i + b] * kv;
        }
    }
    const float ks = *reinterpret_cast<const float*>(row + kIdxDim);
    float s = 0.f;
    for (int h = 0; h < heads; ++h) s += sw[h] * fmaxf(dot[h], 0.0f) * ks;
    scores[(size_t) r * ld + key] = s;
}

// An orderable key of a score: a larger score, a larger key.
__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Block per scored row: the top_k threshold by a radix select (8 bits a pass), then the keys above it and the first ties
// in position order.
constexpr int kTopThreads = 1024;
__global__ void __launch_bounds__(kTopThreads) idx_topk_kernel(const float* __restrict__ scores, int64_t ld,
                                                               const int32_t* __restrict__ pos, int top_k,
                                                               int32_t* __restrict__ sel) {
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix, want_s;
    __shared__ int warp_cnt[kTopThreads / 32];
    __shared__ int base;
    uint32_t pre = 0, mask = 0;
    uint32_t want = (uint32_t) top_k;   // keys still to take at or below the prefix
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += kTopThreads) hist[i] = 0;
        __syncthreads();
        for (int64_t i = threadIdx.x; i < n; i += kTopThreads) {
            const uint32_t k = order_key(s[i]);
            if ((k & mask) == pre) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t acc = 0;
            int d = 255;
            for (; d > 0; --d) {
                if (acc + hist[d] >= want) break;
                acc += hist[d];
            }
            prefix = pre | ((uint32_t) d << shift);
            want_s = want - acc;
        }
        __syncthreads();
        pre = prefix;
        want = want_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    // pre: the threshold key; want: the ties to take (the lowest positions first)
    const uint32_t thr = pre;
    if (threadIdx.x == 0) base = 0;
    __syncthreads();
    int ties_taken = 0;   // block-uniform
    for (int64_t c0 = 0; c0 < n; c0 += kTopThreads) {
        const int64_t i = c0 + threadIdx.x;
        const uint32_t k = i < n ? order_key(s[i]) : 0u;
        const bool above = i < n && k > thr, tie = i < n && k == thr;
        // the ties before this one in the chunk
        const unsigned tb = __ballot_sync(0xffffffffu, tie);
        const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
        __shared__ int wt[kTopThreads / 32];
        if (lane == 0) wt[w] = __popc(tb);
        __syncthreads();
        int before_t = 0, all_t = 0;
        for (int j = 0; j < kTopThreads / 32; ++j) {
            if (j < w) before_t += wt[j];
            all_t += wt[j];
        }
        const unsigned lt = (1u << lane) - 1u;
        const int my_t = ties_taken + before_t + __popc(tb & lt);
        const bool take = above || (tie && my_t < (int) want);
        const unsigned kb = __ballot_sync(0xffffffffu, take);
        __syncthreads();
        if (lane == 0) warp_cnt[w] = __popc(kb);
        __syncthreads();
        int before = 0, total = 0;
        for (int j = 0; j < kTopThreads / 32; ++j) {
            if (j < w) before += warp_cnt[j];
            total += warp_cnt[j];
        }
        if (take) sel[(size_t) r * top_k + base + before + __popc(kb & lt)] = (int32_t) i;
        ties_taken += all_t;
        __syncthreads();
        if (threadIdx.x == 0) base += total;
        __syncthreads();
    }
}

// grid (chunk, row): the chunk's kAttnChunk keys of the row in tiles of kAttnTile, online softmax per head; the chunk's
// max, sum and unnormalised output per head into the scratch.
constexpr int kAttnThreads = 256;
constexpr int kAttnTile = 8;
constexpr int kAttnChunk = 128;
constexpr int kAttnSlice = 256;   // rows a scratch holds

struct Part {
    float m, l;
};

__global__ void __launch_bounds__(kAttnThreads) attend_kernel(const float* __restrict__ q, int64_t ld_q,
                                                              const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
                                                              int heads, int top_k, float scale,
                                                              const uint8_t* __restrict__ cache, int fmt, int chunks,
                                                              Part* __restrict__ parts, float* __restrict__ outs, int r0) {
    const int r = r0 + blockIdx.y, c = blockIdx.x, rs = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const int64_t k0 = (int64_t) c * kAttnChunk;
    if (k0 >= nk) return;
    const int64_t k1 = min(nk, k0 + kAttnChunk);
    const KvFmt f = (KvFmt) fmt;
    const size_t rb = kv_row_bytes(f);
    __shared__ float sq[kSdsaMaxHeads][kSdsaHeadDim];
    __shared__ float sk[kAttnTile][kSdsaHeadDim];
    __shared__ float sv[kAttnTile][kSdsaHeadDim];
    __shared__ float sp[kSdsaMaxHeads][kAttnTile];
    __shared__ float sm[kSdsaMaxHeads], sl[kSdsaMaxHeads], salpha[kSdsaMaxHeads];
    for (int i = threadIdx.x; i < heads * kSdsaHeadDim; i += kAttnThreads)
        sq[i / kSdsaHeadDim][i % kSdsaHeadDim] = q[(size_t) r * ld_q + i];
    if (threadIdx.x < kSdsaMaxHeads) {
        sm[threadIdx.x] = -INFINITY;
        sl[threadIdx.x] = 0.f;
    }
    // each thread's outputs: head h_o, dims d_o + 16 j (j < 16)
    const int h_o = threadIdx.x >> 4, d_o = threadIdx.x & 15;
    float acc[16] = {};
    __syncthreads();
    for (int64_t t0 = k0; t0 < k1; t0 += kAttnTile) {
        const int nt = (int) min((int64_t) kAttnTile, k1 - t0);
        for (int i = threadIdx.x; i < kAttnTile * kSdsaHeadDim; i += kAttnThreads) {
            const int kk = i / kSdsaHeadDim, d = i % kSdsaHeadDim;
            float kv = 0.f, vv = 0.f;
            if (kk < nt) {
                const int64_t key = n > top_k ? (int64_t) sel[(size_t) r * top_k + t0 + kk] : t0 + kk;
                const uint8_t* row = cache + (size_t) key * rb;
                kv = kv_at(row, 0, d, f);
                vv = kv_at(row, 1, d, f);
            }
            sk[kk][d] = kv;
            sv[kk][d] = vv;
        }
        __syncthreads();
        // scores: thread (head, key, half) = (t / 16, t / 2 % 8, t % 2), each half of the dot from its own column
        // (rotated by the key, so the 8 keys read 8 banks), the halves added
        {
            const int h = threadIdx.x >> 4, kk = (threadIdx.x >> 1) & 7, half = threadIdx.x & 1;
            float d = 0.f;
            if (h < heads && kk < nt)
                for (int j = 0; j < kSdsaHeadDim / 2; ++j) {
                    const int i = half * (kSdsaHeadDim / 2) + ((j + 4 * kk) & (kSdsaHeadDim / 2 - 1));
                    d += sq[h][i] * sk[kk][i];
                }
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            const float s = h < heads && kk < nt ? d * scale : -INFINITY;
            // the tile's max per head over its keys (the 16 lanes of the head)
            float m = s;
#pragma unroll
            for (int o = 8; o > 1; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float mo = h < heads ? sm[h] : 0.f;
            const float mn = fmaxf(mo, m);
            const float p = kk < nt && h < heads ? expf(s - mn) : 0.f;
            float ps = half == 0 ? p : 0.f;
#pragma unroll
            for (int o = 8; o; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
            if (h < heads && half == 0) sp[h][kk] = p;
            __syncthreads();
            if (kk == 0 && half == 0 && h < heads) {
                const float a = mo == -INFINITY ? 0.f : expf(mo - mn);
                salpha[h] = a;
                sl[h] = sl[h] * a + ps;
                sm[h] = mn;
            }
            __syncthreads();
        }
        if (h_o < heads) {
            const float a = salpha[h_o];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                float o = acc[j] * a;
                for (int kk = 0; kk < nt; ++kk) o += sp[h_o][kk] * sv[kk][d_o + 16 * j];
                acc[j] = o;
            }
        }
        __syncthreads();
    }
    const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads;
    if (h_o < heads) {
        float* o = outs + (pi + h_o) * kSdsaHeadDim;
#pragma unroll
        for (int j = 0; j < 16; ++j) o[d_o + 16 * j] = acc[j];
        if (d_o == 0) parts[pi + h_o] = {sm[h_o], sl[h_o]};
    }
}

// Block per row: each head's chunks merged in order.
__global__ void __launch_bounds__(kAttnThreads) merge_kernel(const int32_t* __restrict__ pos, int heads, int top_k, int chunks,
                                                             const Part* __restrict__ parts, const float* __restrict__ outs,
                                                             float* __restrict__ out, int r0) {
    const int r = r0 + blockIdx.x, rs = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const int nc = (int) ((nk + kAttnChunk - 1) / kAttnChunk);
    for (int i = threadIdx.x; i < heads * kSdsaHeadDim; i += kAttnThreads) {
        const int h = i / kSdsaHeadDim, d = i % kSdsaHeadDim;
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
}

int attn_chunks(int top_k, int64_t max_keys) {
    const int64_t nk = std::min<int64_t>(top_k, max_keys);
    return (int) ((nk + kAttnChunk - 1) / kAttnChunk);
}

}  // namespace

void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream) {
    if (rows <= 0) return;
    kv_store_kernel<<<rows, 128, 0, (cudaStream_t) stream>>>(k, v, ld, pos, c.kv, (int) c.fmt);
    check("kv_store");
}

void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream) {
    if (rows <= 0) return;
    if (heads > kIdxMaxHeads) throw std::runtime_error("mistral5 idx_prepare: too many indexer heads");
    idx_prepare_kernel<<<rows, 32 * (heads + 1), 0, (cudaStream_t) stream>>>(q, kw, ld_kw, k_norm, k_bias, eps, pos, heads,
                                                                             head_scale, c.idx, qf, qw);
    check("idx_prepare");
}

void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    const dim3 grid((unsigned) ((max_keys + kScoreKeys - 1) / kScoreKeys), (unsigned) rows);
    idx_scores_kernel<<<grid, kScoreKeys, 0, (cudaStream_t) stream>>>(qf, qw, pos, heads, top_k, c.idx, scores, ld);
    check("idx_scores");
}

void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    idx_topk_kernel<<<rows, kTopThreads, 0, (cudaStream_t) stream>>>(scores, ld, pos, top_k, sel);
    check("idx_topk");
}

size_t attn_scratch_bytes(int rows, int heads, int64_t max_keys) {
    (void) heads;
    const size_t slice = (size_t) std::min(rows, kAttnSlice);
    const size_t chunks = (size_t) attn_chunks(1 << 30, max_keys);
    return slice * chunks * kSdsaMaxHeads * (sizeof(Part) + kSdsaHeadDim * sizeof(float)) + 256;
}

void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream) {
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
        attend_kernel<<<dim3((unsigned) chunks, (unsigned) n), kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale,
                                                                                      c.kv, (int) c.fmt, chunks, parts, outs,
                                                                                      r0);
        merge_kernel<<<(unsigned) n, kAttnThreads, 0, st>>>(pos, heads, top_k, chunks, parts, outs, out, r0);
    }
    check("sdsa_attend");
}

}  // namespace basalt::models::mistral5
