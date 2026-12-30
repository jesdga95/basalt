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

void put_words(const void* src, void* dst, int n_words, void* stream) {
    if (n_words <= 0) return;
    PutWords s{};
    std::memcpy(s.w, src, (size_t) n_words * sizeof(int));
    k_put_words<<<1, 256, 0, (cudaStream_t) stream>>>(s, reinterpret_cast<int*>(dst), n_words);
}

}  // namespace basalt::models::xing41
