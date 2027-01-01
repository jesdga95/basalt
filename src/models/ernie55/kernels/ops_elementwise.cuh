// src/models/ernie55/kernels/ops_elementwise.cuh - the elementwise kernels of ops.cu: multimax, SiTU-GLU, the window
// words, the split-feature router, VHA PostMix, the output gate, LayerNorm, Hadamard-128, the weighted sums and the
// HCA group copies.
#pragma once

#include "ops_common.cuh"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace basalt::models::ernie55 {
namespace {

// ---- Elementwise kernels --------------------------------------------------------------------------------------

__device__ __forceinline__ float relu_nan(float x) { return x <= 0.0f ? 0.0f : x; }

__global__ void multimax_kernel(float* __restrict__ logits, const float* __restrict__ r,
                                const float* __restrict__ ts, int n_vocab) {
    bk::pdl_wait();
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_vocab) return;
    float* p = logits + (size_t) t * n_vocab + i;
    const float x = *p;
    const float a = relu_nan(r[0] - x);
    const float b = relu_nan(x - r[1]);
    const float c = relu_nan(r[2] - x);
    const float d = relu_nan(x - r[3]);
    float y = __fadd_rn(x, __fmul_rn(ts[0], a));
    y = __fadd_rn(y, __fmul_rn(ts[1], b));
    y = __fadd_rn(y, __fmul_rn(ts[2], __fmul_rn(c, c)));
    y = __fadd_rn(y, __fmul_rn(ts[3], __fmul_rn(d, d)));
    *p = y;
}

__global__ void situ_glu_kernel(const float* gate, const float* up, int64_t n,
                                float beta, float linear_beta, float* out) {
    bk::pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i], u = up[i];
    const float sg = __fmul_rn(beta * tanhf(g / beta), sigmoidf_ieee(g));
    const float su = linear_beta > 0.0f ? (linear_beta * tanhf(u / linear_beta)) : u;
    out[i] = __fmul_rn(sg, su);
}

// The words of a host window's plan, travelling in the kernel's parameters to a fixed device buffer (stream order,
// no copy-engine job).
struct PutWords {
    int w[kPutWords];
};

__global__ void put_words_kernel(const PutWords s, int* dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = s.w[i];
}

__global__ void wait_word_mark_kernel(const volatile uint32_t* word, uint32_t value, volatile uint32_t* mark) {
    while (*word != value) __nanosleep(100);
    __threadfence_system();
    *mark = value;
}

constexpr int kReadAheadBlocks = 32;              // blocks that request the ranges
constexpr uint64_t kReadAheadStep = 128 << 10;    // bytes a block requests before it looks at the mark again

// Block b requests steps b, b + blocks, ... of the ranges laid end to end, a step's pieces as bulk L2 prefetches; it then
// reads the step's last 16 bytes (they land once the step is in L2), so each block keeps one step in flight.
__device__ void l2_read_ahead_block(const L2Ranges& r, uint32_t* mark, uint32_t value, int b, int blocks) {
    uint64_t total = 0;
    for (int i = 0; i < kL2Ranges; ++i) total += r.n[i];
    uint32_t acc = 0;
    for (uint64_t o0 = (uint64_t) b * kReadAheadStep; o0 < total && *(volatile uint32_t*) mark != value;
         o0 += (uint64_t) blocks * kReadAheadStep) {
        const uint64_t o1 = min(o0 + kReadAheadStep, total);
        const char* last = nullptr;
        for (uint64_t o = o0; o < o1;) {
            int i = 0;
            uint64_t ro = o;
            while (i < kL2Ranges - 1 && ro >= r.n[i]) {
                ro -= r.n[i];
                ++i;
            }
            const uint64_t take = min(min(o1 - o, r.n[i] - ro), (uint64_t) 32768);
            const char* src = (const char*) r.p[i] + ro;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"((unsigned) take) : "memory");
#endif
            last = src + take - 16;
            o += take;
        }
        const uint4 w = __ldcg((const uint4*) last);
        acc ^= w.x ^ w.y ^ w.z ^ w.w;
    }
    if (acc == 0x9e3779b9u && value == 0x9e3779b9u) mark[1] = acc;   // keeps the reads (never in practice)
}

__global__ void __launch_bounds__(32) l2_read_ahead_kernel(const L2Ranges r, uint32_t* mark, uint32_t value) {
    if (threadIdx.x == 0) l2_read_ahead_block(r, mark, value, (int) blockIdx.x, (int) gridDim.x);
}

__global__ void bf16_widen_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    for (int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n; i += (int64_t) gridDim.x * blockDim.x * 4)
        for (int k = 0; k < 4 && i + k < n; ++k) out[i + k] = __uint_as_float((uint32_t) in[i + k] << 16);
}

__global__ void split_sigmoid_route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                           const float* __restrict__ scale, int n_expert, int top_k, bool renorm,
                                           int32_t* __restrict__ ids, float* __restrict__ weights,
                                           kernels::ResidentTabs held, float route_prior) {
    bk::pdl_wait();
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    extern __shared__ float smem[];
    float* scores = smem;               // [n_expert]
    float* sel = smem + n_expert;       // [n_expert]
    const float* row = logits + (size_t) t * (2 * n_expert);
    for (int e = tid; e < n_expert; e += blockDim.x) {
        const float s = sigmoidf_ieee(row[e]) + sigmoidf_ieee(row[n_expert + e]);
        scores[e] = s;
        float sv = s + bias[e];
        if (route_prior > 0.0f && held.held(e)) sv += route_prior;
        sel[e] = sv;
    }
    __syncthreads();

    // top-K: the largest value, the lowest id among equals (a serial scan's picks, in order). Each warp picks the top-K
    // of its own span by warp argmax (shuffles only), then warp 0 picks the top-K of those: the same ids.
    constexpr int kSpanLanes = 4, kMaxCand = 128;
    __shared__ float cand_v[kMaxCand];
    __shared__ int cand_i[kMaxCand];
    __shared__ int picked[64];
    const int lane = tid & 31, wid = tid >> 5, nw = (blockDim.x + 31) >> 5;
    const auto better = [](float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); };
    const auto warp_best = [&](float& v, int& i) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, i, o);
            if (better(ov, oi, v, i)) {
                v = ov;
                i = oi;
            }
        }
    };
    const int span = (n_expert + nw - 1) / nw;
    if (span <= 32 * kSpanLanes && top_k * nw <= kMaxCand) {
        float v[kSpanLanes];
        int id[kSpanLanes];
#pragma unroll
        for (int j = 0; j < kSpanLanes; ++j) {
            const int c = lane + 32 * j, e = wid * span + c;
            const bool in = c < span && e < n_expert;
            v[j] = in ? sel[e] : -FLT_MAX;
            id[j] = in ? e : 0x7fffffff;
        }
        for (int k = 0; k < top_k; ++k) {
            float bv = -FLT_MAX;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < kSpanLanes; ++j)
                if (v[j] > bv) {   // a lane's own values in ascending id: the first of equals stays
                    bv = v[j];
                    bi = id[j];
                }
            warp_best(bv, bi);
#pragma unroll
            for (int j = 0; j < kSpanLanes; ++j)
                if (id[j] == bi) {
                    v[j] = -FLT_MAX;
                    id[j] = 0x7fffffff;
                }
            if (lane == 0) {
                cand_v[wid * top_k + k] = bv;
                cand_i[wid * top_k + k] = bi;
            }
        }
        __syncthreads();
        if (wid == 0) {
            const int nc = nw * top_k;
            for (int k = 0; k < top_k; ++k) {
                float bv = -FLT_MAX;
                int bi = 0x7fffffff, slot = -1;
                for (int c = lane; c < nc; c += 32)
                    if (better(cand_v[c], cand_i[c], bv, bi)) {
                        bv = cand_v[c];
                        bi = cand_i[c];
                        slot = c;
                    }
                float wv = bv;
                int wi = bi;
                warp_best(wv, wi);
                if (slot >= 0 && bi == wi && bv == wv) {
                    cand_v[slot] = -FLT_MAX;
                    cand_i[slot] = 0x7fffffff;
                }
                if (lane == 0) picked[k] = wi == 0x7fffffff ? 0 : wi;
                __syncwarp();
            }
        }
        __syncthreads();
    } else {
        __shared__ float red_v[32];
        __shared__ int red_i[32];
        for (int k = 0; k < top_k; ++k) {
            float bv = -FLT_MAX;
            int bi = 0x7fffffff;
            for (int e = tid; e < n_expert; e += blockDim.x)
                if (sel[e] > bv) {
                    bv = sel[e];
                    bi = e;
                }
            warp_best(bv, bi);
            if (lane == 0) {
                red_v[wid] = bv;
                red_i[wid] = bi;
            }
            __syncthreads();
            if (tid == 0) {
                float v = -FLT_MAX;
                int id = 0x7fffffff;
                for (int w = 0; w < nw; ++w)
                    if (better(red_v[w], red_i[w], v, id)) {
                        v = red_v[w];
                        id = red_i[w];
                    }
                if (id == 0x7fffffff) id = 0;
                picked[k] = id;
                sel[id] = -FLT_MAX;
            }
            __syncthreads();
        }
    }

    // the weights: the picks' scores over their sum (in pick order), times their scale; one thread a pick, each written once
    __shared__ float denom;
    if (tid == 0) {
        float total = 0.0f;
        for (int k = 0; k < top_k; ++k) total += scores[picked[k]];
        denom = fmaxf(total, 1e-20f);
    }
    __syncthreads();
    for (int k = tid; k < top_k; k += blockDim.x) {
        const int id = picked[k];
        float w = scores[id];
        if (renorm) w /= denom;
        w *= scale[id];
        ids[(size_t) t * top_k + k] = id;
        weights[(size_t) t * top_k + k] = w;
    }
}

// split_sigmoid_route_kernel's picks by one bitonic sort of the n_expert <= 512 keys (value, then the lower id first)
// in shared memory: the same ids in the same order, the same weights.
__global__ void __launch_bounds__(256) split_sigmoid_route_sort_kernel(const float* logits, const float* __restrict__ bias,
                                                                       const float* __restrict__ scale, int n_expert,
                                                                       int top_k, bool renorm, int32_t* ids,
                                                                       float* weights, kernels::ResidentTabs held,
                                                                       float route_prior) {
    bk::pdl_wait();
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ float scores[512];
    __shared__ unsigned long long key[512];
    const float* row = logits + (size_t) t * (2 * n_expert);
    for (int e = tid; e < 512; e += 256) {
        unsigned long long k = 0ull;   // past n_expert: below every expert
        if (e < n_expert) {
            const float sc = sigmoidf_ieee(row[e]) + sigmoidf_ieee(row[n_expert + e]);
            scores[e] = sc;
            float sv = sc + bias[e];
            if (route_prior > 0.0f && held.held(e)) sv += route_prior;
            uint32_t u = __float_as_uint(sv);
            u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);   // ordered as the floats
            k = ((unsigned long long) u << 32) | (unsigned long long) (0xffffffffu - (uint32_t) e);
        }
        key[e] = k;
    }
    __syncthreads();
    for (int size = 2; size <= 512; size <<= 1)   // descending bitonic sort, a compare-exchange a thread a step
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int i = 2 * tid - (tid & (stride - 1)), j = i + stride;
            const bool desc = (i & size) == 0;
            const unsigned long long a = key[i], b = key[j];
            if ((a < b) == desc) {
                key[i] = b;
                key[j] = a;
            }
            __syncthreads();
        }
    __shared__ float denom;
    if (tid == 0) {
        float total = 0.0f;
        for (int k = 0; k < top_k; ++k) total += scores[0xffffffffu - (uint32_t) key[k]];
        denom = fmaxf(total, 1e-20f);
    }
    __syncthreads();
    for (int k = tid; k < top_k; k += blockDim.x) {
        const int id = (int) (0xffffffffu - (uint32_t) key[k]);
        float w = scores[id];
        if (renorm) w /= denom;
        w *= scale[id];
        ids[(size_t) t * top_k + k] = id;
        weights[(size_t) t * top_k + k] = w;
    }
}

__global__ void vha_postmix_kernel(const float* __restrict__ in, const float* __restrict__ mix,
                                   int n_tokens, int n_heads, int head_dim, bool head_major, float* __restrict__ out) {
    bk::pdl_wait();
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    if (d >= head_dim) return;
    const float* mrow = mix + (size_t) h * n_heads;
    float acc = 0.0f;
    if (!head_major) {
        const float* base = in + (size_t) t * n_heads * head_dim + d;
        for (int g = 0; g < n_heads; ++g) acc = fmaf(mrow[g], base[(size_t) g * head_dim], acc);
    } else {
        const float* base = in + (size_t) t * head_dim + d;
        const size_t stride = (size_t) n_tokens * head_dim;
        for (int g = 0; g < n_heads; ++g) acc = fmaf(mrow[g], base[(size_t) g * stride], acc);
    }
    out[((size_t) t * n_heads + h) * head_dim + d] = acc;
}

__global__ void sigmoid_gate_mul_kernel(float* __restrict__ z, const float* __restrict__ gate, int64_t n) {
    bk::pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) z[i] *= sigmoidf_ieee(gate[i]);
}

__global__ void layernorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                 const float* __restrict__ b, int dim, float eps, float* __restrict__ out) {
    bk::pdl_wait();
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float red[8];
    const float* xr = x + (size_t) t * dim;
    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) sum += xr[i];
    sum = warp_sum(sum);
    if ((tid & 31) == 0) red[tid >> 5] = sum;
    __syncthreads();
    float mean = 0.0f;
    for (int w_i = 0; w_i < blockDim.x / 32; ++w_i) mean += red[w_i];
    mean /= (float) dim;
    __syncthreads();

    float var = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float d = xr[i] - mean;
        var += d * d;
    }
    var = warp_sum(var);
    if ((tid & 31) == 0) red[tid >> 5] = var;
    __syncthreads();
    float vsum = 0.0f;
    for (int w_i = 0; w_i < blockDim.x / 32; ++w_i) vsum += red[w_i];
    const float inv = rsqrtf(vsum / (float) dim + eps);
    float* yr = out + (size_t) t * dim;
    for (int i = tid; i < dim; i += blockDim.x) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

// Orthonormal 128-point Walsh-Hadamard transform: one block of 128 threads per row (7 butterfly stages).
__global__ void hadamard_128_kernel(float* __restrict__ x) {
    __shared__ float s[128];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    bk::pdl_wait();   // the row it transforms stands where an earlier kernel wrote
    s[tid] = x[(size_t) row * 128 + tid];
    __syncthreads();
#pragma unroll
    for (int step = 1; step < 128; step <<= 1) {
        const int partner = tid ^ step;
        const float a = s[tid], b = s[partner];
        __syncthreads();
        s[tid] = (tid < partner) ? (a + b) : (b - a);
        __syncthreads();
    }
    // 1 / sqrt(128) = 0.08838834764831845
    x[(size_t) row * 128 + tid] = s[tid] * 0.08838834764831845f;
}

__global__ void weighted_sum_kernel(const float* __restrict__ exp_out, const float* __restrict__ weights,
                                    int top_k, int dim, float* __restrict__ out) {
    bk::pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= dim) return;
    const float* wt = weights + (size_t) t * top_k;
    const float* eb = exp_out + (size_t) t * top_k * dim + i;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const float w = wt[k];
        if (w != 0.0f) acc = fmaf(w, eb[(size_t) k * dim], acc);
    }
    out[(size_t) t * dim + i] = acc;
}

__global__ void add_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    bk::pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void weighted_sum_mapped_kernel(const float* __restrict__ pair_rows, const int32_t* __restrict__ pair_map,
                                           const float* __restrict__ weights, int top_k, int dim,
                                           float* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= dim) return;
    const float* w = weights + (size_t) t * top_k;
    const int32_t* pm = pair_map + (size_t) t * top_k;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int32_t row = pm[k];
        if (row >= 0) acc = fmaf(w[k], pair_rows[(size_t) row * dim + c], acc);
    }
    out[(size_t) t * dim + c] = acc;
}

__global__ void hca_group_split_kernel(const float* __restrict__ src, int n_groups, int grp, int gin,
                                       float* __restrict__ dst) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c < gin) dst[(size_t) t * gin + c] = src[((size_t) t * n_groups + grp) * gin + c];
}

__global__ void hca_group_merge_kernel(const float* __restrict__ src, int n_groups, int grp, int gout,
                                       float* __restrict__ dst) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c < gout) dst[((size_t) t * n_groups + grp) * gout + c] = src[(size_t) t * gout + c];
}

__global__ void gather_f32_to_f16_kernel(const float* __restrict__ x, const int32_t* __restrict__ tok,
                                         uint16_t* __restrict__ dst, int64_t total, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t r = i / n;
    const int c = (int) (i - r * n);
    dst[i] = __half_as_ushort(__float2half_rn(x[(size_t) tok[r] * (size_t) n + (size_t) c]));
}

__global__ void cast_f32_to_f16_vec4_kernel(const float4* __restrict__ x, uint2* __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = x[i];
    const __half2 h01 = __float22half2_rn(make_float2(v.x, v.y));
    const __half2 h23 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h01);
    out.y = *reinterpret_cast<const uint32_t*>(&h23);
    dst[i] = out;
}

__global__ void cast_f32_to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ dst, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    dst[i] = __half_as_ushort(__float2half_rn(x[i]));
}

__global__ void cast_f16_to_f32_vec4_kernel(const uint2* __restrict__ x, float4* __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 v = x[i];
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    dst[i] = make_float4(a.x, a.y, b.x, b.y);
}

__global__ void cast_f16_to_f32_kernel(const uint16_t* __restrict__ x, float* __restrict__ dst, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    dst[i] = __half2float(__ushort_as_half(x[i]));
}

__global__ void gather_f16_vec8_kernel(const uint4* __restrict__ x, const int32_t* __restrict__ tok,
                                       uint4* __restrict__ dst, int64_t rows, int n8) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n8) return;
    const int64_t r = blockIdx.y;
    if (r >= rows) return;
    dst[(size_t) r * (size_t) n8 + (size_t) c] = x[(size_t) tok[r] * (size_t) n8 + (size_t) c];
}

__global__ void gather_f16_scalar_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ tok,
                                         uint16_t* __restrict__ dst, int64_t total, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t r = i / n;
    const int c = (int) (i - r * n);
    dst[i] = x[(size_t) tok[r] * (size_t) n + (size_t) c];
}

__global__ void situ_glu_interleaved_f16_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h, int64_t n,
                                                float beta, float linear_beta) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gu[2 * i], u = gu[2 * i + 1];
    const float sg = __fmul_rn(beta * tanhf(g / beta), 1.0f / (1.0f + expf(-g)));
    const float su = linear_beta * tanhf(u / linear_beta);
    h[i] = __half_as_ushort(__float2half_rn(__fmul_rn(sg, su)));
}

}  // namespace
}  // namespace basalt::models::ernie55
