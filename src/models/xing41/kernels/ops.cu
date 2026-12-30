// src/models/xing41/kernels/ops.cu - elementwise, LayerNorm, Hadamard-128, kv_b_proj unpack, and expert sum kernels.
#include "models/xing41/kernels/mla_dsa.hpp"

#include "basalt/ggml/ggml.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <cstdint>

namespace basalt::models::xing41 {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__global__ void layernorm_f32_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                     const float* __restrict__ b, int dim, float eps, float* __restrict__ out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) row * dim;
    float* yr = out + (size_t) row * dim;

    __shared__ float s_sum[8];
    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) sum += xr[i];
    sum = warp_sum(sum);
    if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    __syncthreads();
    float mean = 0.0f;
    for (int k = 0; k < blockDim.x / 32; ++k) mean += s_sum[k];
    mean /= (float) dim;
    __syncthreads();

    float vsum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float d = xr[i] - mean;
        vsum += d * d;
    }
    vsum = warp_sum(vsum);
    if ((tid & 31) == 0) s_sum[tid >> 5] = vsum;
    __syncthreads();
    float var = 0.0f;
    for (int k = 0; k < blockDim.x / 32; ++k) var += s_sum[k];
    const float inv = rsqrtf(var / (float) dim + eps);
    __syncthreads();

    for (int i = tid; i < dim; i += blockDim.x) {
        const float n = (xr[i] - mean) * inv;
        yr[i] = fmaf(n, w[i], b ? b[i] : 0.0f);
    }
}

__global__ void hadamard_128_kernel(float* __restrict__ x) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;   // 0..127
    __shared__ float s[128];
    float* r = x + (size_t) row * 128;
    s[tid] = r[tid];
    __syncthreads();
#pragma unroll
    for (int stride = 1; stride < 128; stride <<= 1) {
        const int partner = tid ^ stride;
        const float a = s[tid];
        const float b = s[partner];
        __syncthreads();
        s[tid] = (tid < partner) ? (a + b) : (b - a);
        __syncthreads();
    }
    constexpr float kScale = 0.08838834764831845f;   // 1 / sqrt(128)
    r[tid] = s[tid] * kScale;
}

__global__ void swiglu_f32_kernel(const float* __restrict__ gate, const float* __restrict__ up, int64_t n,
                                  float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void expert_weighted_sum_add_kernel(const float* __restrict__ rows, const float* __restrict__ weights,
                                               int top_k, int n_embd, float* __restrict__ out) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        acc = fmaf(weights[(size_t) t * top_k + k], rows[((size_t) t * top_k + k) * n_embd + d], acc);
    }
    out[(size_t) t * n_embd + d] += acc;
}

__device__ __forceinline__ float read_row_elem(const void* src, int ggml_type, size_t row, int col, int cols) {
    if (ggml_type == 0) {   // F32
        return reinterpret_cast<const float*>(src)[row * (size_t) cols + col];
    }
    if (ggml_type == 30) {  // BF16
        const uint16_t bits = reinterpret_cast<const uint16_t*>(src)[row * (size_t) cols + col];
        return __bfloat162float(__ushort_as_bfloat16(bits));
    }
    // GGML_TYPE_Q8_0: 34 bytes per 32 elements (fp16 scale + 32 int8)
    const size_t nblk = (size_t) (cols >> 5);
    const size_t blk_idx = row * nblk + (size_t) (col >> 5);
    const uint8_t* blk = reinterpret_cast<const uint8_t*>(src) + blk_idx * 34u;
    const float d = __half2float(*reinterpret_cast<const __half*>(blk));
    const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[col & 31];
    return d * (float) q;
}

__global__ void mla_unpack_kv_b_f32_kernel(const void* __restrict__ kv_b, int ggml_type, int n_heads, int qk_nope,
                                           int v_dim, int kv_lora, float* __restrict__ w_uk,
                                           float* __restrict__ w_uv) {
    const int h = blockIdx.y;
    const int r = blockIdx.x;   // 0 .. qk_nope + v_dim - 1
    const int tid = threadIdx.x;
    const int per_h = qk_nope + v_dim;
    const size_t src_row = (size_t) h * per_h + r;
    float* dst = (r < qk_nope) ? (w_uk + ((size_t) h * qk_nope + r) * kv_lora)
                               : (w_uv + ((size_t) h * v_dim + (r - qk_nope)) * kv_lora);
    for (int c = tid; c < kv_lora; c += blockDim.x) {
        dst[c] = read_row_elem(kv_b, ggml_type, src_row, c, kv_lora);
    }
}

__global__ void mla_unpack_kv_b_f16_kernel(const void* __restrict__ kv_b, int ggml_type, int qk_nope, int v_dim,
                                           int kv_lora, uint16_t* __restrict__ w_uk, uint16_t* __restrict__ w_uv) {
    const int h = blockIdx.y;
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int per_h = qk_nope + v_dim;
    const size_t src_row = (size_t) h * per_h + r;
    uint16_t* dst = (r < qk_nope) ? (w_uk + ((size_t) h * qk_nope + r) * kv_lora)
                                  : (w_uv + ((size_t) h * v_dim + (r - qk_nope)) * kv_lora);
    for (int c = tid; c < kv_lora; c += blockDim.x) {
        dst[c] = __half_as_ushort(__float2half_rn(read_row_elem(kv_b, ggml_type, src_row, c, kv_lora)));
    }
}

__global__ void mla_pack_q_nope_f16_kernel(const float* __restrict__ q, int n_tokens, int n_heads, int qk_nope,
                                           int qk_rope, uint16_t* __restrict__ q_nope_ht) {
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= qk_nope) return;
    const int qd = qk_nope + qk_rope;
    q_nope_ht[((size_t) h * n_tokens + t) * qk_nope + d] =
        __half_as_ushort(__float2half_rn(q[((size_t) t * n_heads + h) * qd + d]));
}

__global__ void f32_to_f16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __half_as_ushort(__float2half_rn(src[i]));
}

// Coalesced warp-level reader for kv_b row `src_row`, block `blk_c = c >> 5`, lane `lane = c & 31`.
__device__ __forceinline__ float read_kv_b_warp(const void* kv_b, int ggml_type, size_t src_row, int blk_c, int lane,
                                                int kv_lora) {
    const int c = (blk_c << 5) + lane;
    if (ggml_type == 8) {   // Q8_0: 34 B per 32 elems (coalesced 32-byte warp read)
        const size_t nblk = (size_t) (kv_lora >> 5);
        const uint8_t* blk = reinterpret_cast<const uint8_t*>(kv_b) + (src_row * nblk + (size_t) blk_c) * 34u;
        const float sc = __half2float(*reinterpret_cast<const __half*>(blk));
        return sc * (float) reinterpret_cast<const int8_t*>(blk + 2)[lane];
    }
    if (ggml_type == 30) {  // BF16
        const uint16_t bits = reinterpret_cast<const uint16_t*>(kv_b)[src_row * (size_t) kv_lora + c];
        return __bfloat162float(__ushort_as_bfloat16(bits));
    }
    return reinterpret_cast<const float*>(kv_b)[src_row * (size_t) kv_lora + c];
}

// Direct decode Q-absorb (T == 1): q_lat[h, 0, c] = sum_d q[0, h, d] * kv_b[h*(qk_nope+v_dim) + d, c].
// Block: 128 threads (4 warps = 4 Q8_0 blocks = 128 c-columns); grid: (kv_lora/128, n_heads).
__global__ void mla_q_absorb_direct_t1_kernel(const void* __restrict__ kv_b, int ggml_type, const float* __restrict__ q,
                                              int n_heads, int qk_nope, int qk_rope, int v_dim, int kv_lora,
                                              float* __restrict__ q_lat) {
    extern __shared__ float s_q[];   // [qk_nope]
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk_c = blockIdx.x * 4 + wid;
    const int c = (blk_c << 5) + lane;
    const int qd = qk_nope + qk_rope;

    const float* qh = q + (size_t) h * qd;
    for (int d = tid; d < qk_nope; d += blockDim.x) s_q[d] = qh[d];
    __syncthreads();

    if (c >= kv_lora) return;
    const size_t base_row = (size_t) h * (size_t) (qk_nope + v_dim);
    float acc = 0.0f;
    for (int d = 0; d < qk_nope; ++d) {
        const float w = read_kv_b_warp(kv_b, ggml_type, base_row + (size_t) d, blk_c, lane, kv_lora);
        acc = fmaf(s_q[d], w, acc);
    }
    q_lat[(size_t) h * kv_lora + c] = acc;
}

// Direct decode Q-absorb (1 <= T <= 8, unrolled over compile-time kMaxT for zero register spills).
__global__ void mla_q_absorb_direct_multi_kernel(const void* __restrict__ kv_b, int ggml_type,
                                                 const float* __restrict__ q, int n_tokens, int n_heads, int qk_nope,
                                                 int qk_rope, int v_dim, int kv_lora, float* __restrict__ q_lat) {
    constexpr int kMaxT = 8;
    extern __shared__ float s_q[];   // [n_tokens * qk_nope]
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk_c = blockIdx.x * 4 + wid;
    const int c = (blk_c << 5) + lane;
    const int qd = qk_nope + qk_rope;

    for (int t = 0; t < n_tokens; ++t) {
        const float* qh = q + ((size_t) t * n_heads + h) * qd;
        for (int d = tid; d < qk_nope; d += blockDim.x) s_q[t * qk_nope + d] = qh[d];
    }
    __syncthreads();

    if (c >= kv_lora) return;
    const size_t base_row = (size_t) h * (size_t) (qk_nope + v_dim);
    float acc[kMaxT];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) acc[t] = 0.0f;

    for (int d = 0; d < qk_nope; ++d) {
        const float w = read_kv_b_warp(kv_b, ggml_type, base_row + (size_t) d, blk_c, lane, kv_lora);
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < n_tokens) acc[t] = fmaf(s_q[t * qk_nope + d], w, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
        if (t < n_tokens) q_lat[((size_t) h * n_tokens + t) * kv_lora + c] = acc[t];
    }
}

// Direct decode V-unabsorb (T == 1): o_th[0, h, v] = sum_c o_lat[h, 0, c] * kv_b[h*(qk_nope+v_dim) + qk_nope + v, c].
// Block: 256 threads (8 warps = 8 v-rows); grid: ((v_dim+7)/8, n_heads).
__global__ void mla_v_unabsorb_direct_t1_kernel(const void* __restrict__ kv_b, int ggml_type,
                                                const float* __restrict__ o_lat, int qk_nope, int v_dim, int kv_lora,
                                                float* __restrict__ o_th) {
    extern __shared__ float s_o[];   // [kv_lora]
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int v = blockIdx.x * 8 + wid;

    const float* oh = o_lat + (size_t) h * kv_lora;
    for (int c = tid; c < kv_lora; c += blockDim.x) s_o[c] = oh[c];
    __syncthreads();

    if (v >= v_dim) return;
    const size_t src_row = (size_t) h * (size_t) (qk_nope + v_dim) + (size_t) (qk_nope + v);
    const int nblk = kv_lora >> 5;
    float acc = 0.0f;
    for (int blk = 0; blk < nblk; ++blk) {
        const float w = read_kv_b_warp(kv_b, ggml_type, src_row, blk, lane, kv_lora);
        acc = fmaf(s_o[(blk << 5) + lane], w, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) o_th[(size_t) h * v_dim + v] = acc;
}

// Direct decode V-unabsorb (1 <= T <= 8, unrolled over compile-time kMaxT for zero register spills).
__global__ void mla_v_unabsorb_direct_multi_kernel(const void* __restrict__ kv_b, int ggml_type,
                                                   const float* __restrict__ o_lat, int n_tokens, int n_heads,
                                                   int qk_nope, int v_dim, int kv_lora, float* __restrict__ o_th) {
    constexpr int kMaxT = 8;
    extern __shared__ float s_o[];   // [n_tokens * kv_lora]
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int v = blockIdx.x * 8 + wid;

    for (int t = 0; t < n_tokens; ++t) {
        const float* oh = o_lat + ((size_t) h * n_tokens + t) * kv_lora;
        for (int c = tid; c < kv_lora; c += blockDim.x) s_o[t * kv_lora + c] = oh[c];
    }
    __syncthreads();

    if (v >= v_dim) return;
    const size_t src_row = (size_t) h * (size_t) (qk_nope + v_dim) + (size_t) (qk_nope + v);
    const int nblk = kv_lora >> 5;
    float acc[kMaxT];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) acc[t] = 0.0f;

    for (int blk = 0; blk < nblk; ++blk) {
        const float w = read_kv_b_warp(kv_b, ggml_type, src_row, blk, lane, kv_lora);
        const int c = (blk << 5) + lane;
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < n_tokens) acc[t] = fmaf(s_o[t * kv_lora + c], w, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
        if (t < n_tokens) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) o_th[((size_t) t * n_heads + h) * v_dim + v] = s;
        }
    }
}

__global__ void mla_pack_q_nope_f32_kernel(const float* __restrict__ q, int n_tokens, int n_heads, int qk_nope,
                                           int qk_rope, float* __restrict__ q_nope_ht) {
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= qk_nope) return;
    const int qd = qk_nope + qk_rope;
    q_nope_ht[((size_t) h * n_tokens + t) * qk_nope + d] = q[((size_t) t * n_heads + h) * qd + d];
}

__global__ void mla_transpose_o_f32_kernel(const float* __restrict__ o_ht, int n_tokens, int n_heads, int v_dim,
                                           float* __restrict__ o_th) {
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= v_dim) return;
    o_th[((size_t) t * n_heads + h) * v_dim + d] = o_ht[((size_t) h * n_tokens + t) * v_dim + d];
}

}  // namespace

void layernorm_f32(const float* x, const float* w, const float* b, int n_rows, int dim, float eps, float* out,
                   void* stream) {
    if (n_rows <= 0 || dim <= 0) return;
    const int threads = dim <= 128 ? 128 : 256;
    layernorm_f32_kernel<<<(unsigned) n_rows, threads, 0, (cudaStream_t) stream>>>(x, w, b, dim, eps, out);
}

void hadamard_128_f32(float* x, int n_rows, void* stream) {
    if (n_rows <= 0) return;
    hadamard_128_kernel<<<(unsigned) n_rows, 128, 0, (cudaStream_t) stream>>>(x);
}

void swiglu_f32(const float* gate, const float* up, int64_t n, float* out, void* stream) {
    if (n <= 0) return;
    const unsigned grid = (unsigned) ((n + 255) / 256);
    swiglu_f32_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(gate, up, n, out);
}

void expert_weighted_sum_add(const float* rows, const float* weights, int n_tokens, int top_k, int n_embd,
                             float* out, void* stream) {
    if (n_tokens <= 0 || top_k <= 0 || n_embd <= 0) return;
    const dim3 grid((unsigned) ((n_embd + 255) / 256), (unsigned) n_tokens);
    expert_weighted_sum_add_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(rows, weights, top_k, n_embd, out);
}

void mla_unpack_kv_b_f32(const void* kv_b, int ggml_type, int n_heads, int qk_nope, int v_dim, int kv_lora,
                         float* w_uk, float* w_uv, void* stream) {
    if (n_heads <= 0) return;
    const dim3 grid((unsigned) (qk_nope + v_dim), (unsigned) n_heads);
    mla_unpack_kv_b_f32_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(kv_b, ggml_type, n_heads, qk_nope, v_dim,
                                                                        kv_lora, w_uk, w_uv);
}

void mla_unpack_kv_b_f16(const void* kv_b, int ggml_type, int n_heads, int qk_nope, int v_dim, int kv_lora,
                         uint16_t* w_uk_f16, uint16_t* w_uv_f16, void* stream) {
    if (n_heads <= 0) return;
    const dim3 grid((unsigned) (qk_nope + v_dim), (unsigned) n_heads);
    mla_unpack_kv_b_f16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(kv_b, ggml_type, qk_nope, v_dim, kv_lora,
                                                                        w_uk_f16, w_uv_f16);
}

void mla_pack_q_nope_f16(const float* q, int n_tokens, int n_heads, int qk_nope, int qk_rope, uint16_t* q_nope_ht_f16,
                         void* stream) {
    if (n_tokens <= 0 || n_heads <= 0) return;
    const dim3 grid((unsigned) ((qk_nope + 127) / 128), (unsigned) n_heads, (unsigned) n_tokens);
    mla_pack_q_nope_f16_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(q, n_tokens, n_heads, qk_nope, qk_rope,
                                                                        q_nope_ht_f16);
}

void f32_to_f16(const float* src, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const unsigned grid = (unsigned) ((n + 255) / 256);
    f32_to_f16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(src, dst, n);
}

void mla_q_absorb_direct(const void* kv_b, int ggml_type, const float* q, int n_tokens, int n_heads, int qk_nope,
                         int qk_rope, int v_dim, int kv_lora, float* q_lat, void* stream) {
    if (n_tokens <= 0 || n_heads <= 0 || kv_lora <= 0) return;
    const dim3 grid((unsigned) ((kv_lora + 127) / 128), (unsigned) n_heads);
    const size_t smem = (size_t) n_tokens * (size_t) qk_nope * sizeof(float);
    if (n_tokens == 1) {
        mla_q_absorb_direct_t1_kernel<<<grid, 128, smem, (cudaStream_t) stream>>>(
            kv_b, ggml_type, q, n_heads, qk_nope, qk_rope, v_dim, kv_lora, q_lat);
    } else {
        mla_q_absorb_direct_multi_kernel<<<grid, 128, smem, (cudaStream_t) stream>>>(
            kv_b, ggml_type, q, n_tokens, n_heads, qk_nope, qk_rope, v_dim, kv_lora, q_lat);
    }
}

void mla_v_unabsorb_direct(const void* kv_b, int ggml_type, const float* o_lat, int n_tokens, int n_heads, int qk_nope,
                           int v_dim, int kv_lora, float* o_th, void* stream) {
    if (n_tokens <= 0 || n_heads <= 0 || v_dim <= 0) return;
    const dim3 grid((unsigned) ((v_dim + 7) / 8), (unsigned) n_heads);
    const size_t smem = (size_t) n_tokens * (size_t) kv_lora * sizeof(float);
    if (n_tokens == 1) {
        mla_v_unabsorb_direct_t1_kernel<<<grid, 256, smem, (cudaStream_t) stream>>>(
            kv_b, ggml_type, o_lat, qk_nope, v_dim, kv_lora, o_th);
    } else {
        mla_v_unabsorb_direct_multi_kernel<<<grid, 256, smem, (cudaStream_t) stream>>>(
            kv_b, ggml_type, o_lat, n_tokens, n_heads, qk_nope, v_dim, kv_lora, o_th);
    }
}

void mla_pack_q_nope_f32(const float* q, int n_tokens, int n_heads, int qk_nope, int qk_rope, float* q_nope_ht,
                         void* stream) {
    if (n_tokens <= 0 || n_heads <= 0) return;
    const dim3 grid((unsigned) ((qk_nope + 127) / 128), (unsigned) n_heads, (unsigned) n_tokens);
    mla_pack_q_nope_f32_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(q, n_tokens, n_heads, qk_nope, qk_rope,
                                                                        q_nope_ht);
}

void mla_transpose_o_f32(const float* o_ht, int n_tokens, int n_heads, int v_dim, float* o_th, void* stream) {
    if (n_tokens <= 0 || n_heads <= 0) return;
    const dim3 grid((unsigned) ((v_dim + 127) / 128), (unsigned) n_heads, (unsigned) n_tokens);
    mla_transpose_o_f32_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(o_ht, n_tokens, n_heads, v_dim, o_th);
}

namespace {

__global__ void k_weighted_sum_block(RowPtrs r, const float* __restrict__ w, int K, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = blockIdx.y;
    float v[kMaxExpertsPerToken];
#pragma unroll
    for (int k = 0; k < kMaxExpertsPerToken; ++k) v[k] = k < K ? r.p[t * K + k][i] : 0.0f;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxExpertsPerToken; ++k) {
        if (k < K) s = fmaf(w[(size_t) t * K + k], v[k], s);
    }
    out[(size_t) t * n + i] = s;
}

__global__ void k_weighted_sum_map(const float* __restrict__ rows, const int32_t* __restrict__ map,
                                   const float* __restrict__ w, int K, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = blockIdx.y;
    float s = 0.0f;
    const int base = t * K;
    for (int k = 0; k < K; ++k) {
        const int32_t r = map[base + k];
        if (r >= 0) s = fmaf(w[base + k], rows[(size_t) r * (size_t) n + (size_t) i], s);
    }
    out[(size_t) t * (size_t) n + (size_t) i] = s;
}

struct PutWords {
    int w[kPlanWords];
};

__global__ void k_put_words(const PutWords s, int* __restrict__ dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = s.w[i];
}

}  // namespace

void weighted_sum_block(const RowPtrs& rows, const float* w, int n_tokens, int K, int n, float* out, void* stream) {
    if (n_tokens <= 0 || K <= 0 || n <= 0) return;
    const dim3 grid((unsigned) ((n + 255) / 256), (unsigned) n_tokens);
    k_weighted_sum_block<<<grid, 256, 0, (cudaStream_t) stream>>>(rows, w, K, n, out);
}

void weighted_sum_map(const float* rows, const int32_t* map, const float* w, int n_tokens, int K, int n, float* out,
                      void* stream) {
    if (n_tokens <= 0 || K <= 0 || n <= 0) return;
    const dim3 grid((unsigned) ((n + 255) / 256), (unsigned) n_tokens);
    k_weighted_sum_map<<<grid, 256, 0, (cudaStream_t) stream>>>(rows, map, w, K, n, out);
}

void put_words(const void* src, void* dst, int n_words, void* stream) {
    if (n_words <= 0) return;
    PutWords s{};
    std::memcpy(s.w, src, (size_t) n_words * sizeof(int));
    k_put_words<<<1, 256, 0, (cudaStream_t) stream>>>(s, reinterpret_cast<int*>(dst), n_words);
}

namespace {

__global__ void k_argmax_softmax_top1(const float* __restrict__ logits, int n_vocab,
                                      int32_t* __restrict__ out_id, float* __restrict__ out_conf) {
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float best_v = -INFINITY;
    int32_t best_i = 0;
    float sum = 0.0f;

    auto update = [&](float v, int32_t idx) {
        if (v > best_v || (v == best_v && idx < best_i)) {
            sum = isfinite(best_v) ? (sum * expf(best_v - v) + 1.0f) : 1.0f;
            best_v = v;
            best_i = idx;
        } else {
            sum += expf(v - best_v);
        }
    };

    const int vec4_n = n_vocab / 4;
    const float4* __restrict__ v4 = reinterpret_cast<const float4*>(logits);
    for (int j = tid; j < vec4_n; j += kThreads) {
        const float4 q = v4[j];
        const int32_t b = j * 4;
        update(q.x, b);
        update(q.y, b + 1);
        update(q.z, b + 2);
        update(q.w, b + 3);
    }
    for (int i = vec4_n * 4 + tid; i < n_vocab; i += kThreads) {
        update(logits[i], i);
    }

    auto merge_pair = [](float& av, int32_t& ai, float& as, float bv, int32_t bi, float bs) {
        if (bs == 0.0f) return;
        if (as == 0.0f) {
            av = bv;
            ai = bi;
            as = bs;
            return;
        }
        if (bv > av || (bv == av && bi < ai)) {
            as = as * expf(av - bv) + bs;
            av = bv;
            ai = bi;
        } else {
            as = as + bs * expf(bv - av);
        }
    };

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        const float os = __shfl_down_sync(0xffffffffu, sum, off);
        merge_pair(best_v, best_i, sum, ov, oi, os);
    }

    __shared__ float s_v[kWarps];
    __shared__ int32_t s_i[kWarps];
    __shared__ float s_s[kWarps];
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
        s_s[warp] = sum;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = lane < kWarps ? s_v[lane] : -INFINITY;
        int32_t wi = lane < kWarps ? s_i[lane] : 0;
        float ws = lane < kWarps ? s_s[lane] : 0.0f;
#pragma unroll
        for (int off = kWarps / 2; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
            const float os = __shfl_down_sync(0xffffffffu, ws, off);
            merge_pair(wv, wi, ws, ov, oi, os);
        }
        if (lane == 0) {
            *out_id = wi;
            *out_conf = ws > 0.0f ? (1.0f / ws) : 0.0f;
        }
    }
}

}  // namespace

void argmax_softmax_top1(const float* logits, int n_vocab, int32_t* out_id, float* out_conf, void* stream) {
    if (n_vocab <= 0 || !logits || !out_id || !out_conf) return;
    k_argmax_softmax_top1<<<1, 256, 0, (cudaStream_t) stream>>>(logits, n_vocab, out_id, out_conf);
}

namespace {

__global__ void k_gather_f16(const uint16_t* __restrict__ src, const int32_t* __restrict__ tok,
                             uint16_t* __restrict__ dst, int dim) {
    const int r = blockIdx.y;
    const int t = tok[r];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        dst[(size_t) r * (size_t) dim + (size_t) i] = src[(size_t) t * (size_t) dim + (size_t) i];
    }
}

__global__ void k_swiglu_interleaved_f16(const float* __restrict__ gu, uint16_t* __restrict__ out, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float g = gu[2 * i];
    const float u = gu[2 * i + 1];
    const float y = (g / (1.0f + expf(-g))) * u;
    const __half h = __float2half_rn(y);
    out[i] = *reinterpret_cast<const uint16_t*>(&h);
}

__global__ void k_dsa_gather_kv_rows(const uint8_t* __restrict__ src_kv, const int32_t* __restrict__ sel_idx,
                                     int top_k, int row_bytes, uint8_t* __restrict__ dst_kv,
                                     int32_t* __restrict__ dst_sel) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int slot = t * top_k + s;
    const int32_t cell = sel_idx[slot];
    if (threadIdx.x == 0) dst_sel[slot] = (cell >= 0) ? slot : -1;
    if (cell < 0) return;
    const int n_vec = row_bytes >> 4;
    const uint4* src = reinterpret_cast<const uint4*>(src_kv + (size_t) cell * (size_t) row_bytes);
    uint4* dst = reinterpret_cast<uint4*>(dst_kv + (size_t) slot * (size_t) row_bytes);
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) dst[i] = src[i];
}

__global__ void k_dsa_stage_idx_k(const uint8_t* __restrict__ src_idx, const int32_t* __restrict__ pos, int n_tokens,
                                  int row_bytes, int max_rows, uint8_t* __restrict__ dst_idx) {
    int max_p = pos[0];
    for (int i = 1; i < n_tokens; ++i) max_p = max(max_p, pos[i]);
    const int n_rows = min(max_p + 1, max_rows);
    if (n_rows <= 0) return;
    const size_t n_u32 = (size_t) n_rows * (size_t) (row_bytes >> 2);
    const uint32_t* src = reinterpret_cast<const uint32_t*>(src_idx);
    uint32_t* dst = reinterpret_cast<uint32_t*>(dst_idx);
    const size_t stride = (size_t) gridDim.x * (size_t) blockDim.x;
    for (size_t i = (size_t) blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n_u32; i += stride) {
        dst[i] = src[i];
    }
}

}  // namespace

void gather_f16(const uint16_t* src, const int32_t* tok, uint16_t* dst, int rows, int dim, void* stream) {
    if (rows <= 0 || dim <= 0) return;
    const dim3 grid((unsigned) ((dim + 255) / 256), (unsigned) rows);
    k_gather_f16<<<grid, 256, 0, (cudaStream_t) stream>>>(src, tok, dst, dim);
}

void swiglu_interleaved_f16(const float* gu_interleaved, uint16_t* out, int rows, int ff, void* stream) {
    const int64_t total = (int64_t) rows * (int64_t) ff;
    if (total <= 0) return;
    const int blocks = (int) ((total + 255) / 256);
    k_swiglu_interleaved_f16<<<blocks, 256, 0, (cudaStream_t) stream>>>(gu_interleaved, out, total);
}

void dsa_gather_kv_rows(const uint8_t* src_kv, const int32_t* sel_idx, int n_tokens, int top_k, int row_bytes,
                        uint8_t* dst_kv, int32_t* dst_sel, void* stream) {
    if (n_tokens <= 0 || top_k <= 0 || row_bytes <= 0 || !src_kv || !dst_kv || !dst_sel) return;
    const dim3 grid((unsigned) top_k, (unsigned) n_tokens);
    k_dsa_gather_kv_rows<<<grid, 64, 0, (cudaStream_t) stream>>>(src_kv, sel_idx, top_k, row_bytes, dst_kv, dst_sel);
}

void dsa_stage_idx_k(const uint8_t* src_idx, const int32_t* pos, int n_tokens, int row_bytes, int max_rows,
                     uint8_t* dst_idx, void* stream) {
    if (n_tokens <= 0 || row_bytes <= 0 || max_rows <= 0 || !src_idx || !dst_idx) return;
    k_dsa_stage_idx_k<<<64, 256, 0, (cudaStream_t) stream>>>(src_idx, pos, n_tokens, row_bytes, max_rows, dst_idx);
}

}  // namespace basalt::models::xing41
