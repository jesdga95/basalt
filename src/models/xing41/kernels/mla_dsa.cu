// src/models/xing41/kernels/mla_dsa.cu - Xing4.1-Flash MLA + DSA Lightning Indexer CUDA kernels.
//
// Differences vs ERNIE-5.5 MLA-DSA:
//   - No attention sinks (online softmax starts from m = -INFINITY, l = 0.0f).
//   - Explicit YaRN attention scale (includes mscale^2).
//   - Pure causal top-K selection (win_size == 0; IndexShare layers reuse the previous full layer's out_idx).
#include "models/xing41/kernels/mla_dsa.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::xing41 {
namespace {

__device__ __constant__ float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__device__ __forceinline__ void rotate_pair(float& x0, float& x1, float pos, float step) {
    float s, c;
    sincosf(pos * step, &s, &c);
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

__device__ __forceinline__ uint8_t quant_e2m1(float v) {
    const uint8_t sign = v < 0.0f ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t mag = 0u;
    if (a > 0.25f) mag = 1u;
    if (a >= 0.75f) mag = 2u;
    if (a > 1.25f) mag = 3u;
    if (a >= 1.75f) mag = 4u;
    if (a > 2.5f) mag = 5u;
    if (a >= 3.5f) mag = 6u;
    if (a > 5.0f) mag = 7u;
    return sign | mag;
}

__device__ __forceinline__ uint32_t fp32_to_ordered(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// ---- 1. Q/K interleaved YaRN RoPE + compressed latent KV store ----

__global__ void dsa_q_rope_kernel(float* __restrict__ q, const int32_t* __restrict__ pos, int n_heads,
                                  int qk_nope, int qk_rope, const float* __restrict__ rope_step) {
    const int pr = threadIdx.x;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (pr >= qk_rope / 2) return;
    const int qd = qk_nope + qk_rope;
    float* base = q + ((size_t) t * n_heads + h) * qd + qk_nope + 2 * pr;
    float x0 = base[0], x1 = base[1];
    rotate_pair(x0, x1, (float) pos[t], rope_step[pr]);
    base[0] = x0;
    base[1] = x1;
}

__global__ void dsa_kv_store_kernel(const float* __restrict__ kv_a, const float* __restrict__ kv_norm_w,
                                    const int32_t* __restrict__ pos, int kv_lora, int qk_rope, float lora_rms_eps,
                                    const float* __restrict__ rope_step, uint8_t* __restrict__ kv_cache, bool fp8) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    extern __shared__ float sh[];   // [kv_lora + qk_rope + 16]
    float* rp = sh + kv_lora;
    float* red = rp + qk_rope;
    const int kv_dim = kv_lora + qk_rope;
    const float* src = kv_a + (size_t) t * kv_dim;

    float ss = 0.0f;
    for (int c = tid; c < kv_lora; c += blockDim.x) {
        const float v = src[c];
        sh[c] = v;
        ss += v * v;
    }
    for (int c = tid; c < qk_rope; c += blockDim.x) rp[c] = src[kv_lora + c];
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < blockDim.x / 32; ++w) tot += red[w];
    const float inv = rsqrtf(tot / (float) kv_lora + lora_rms_eps);
    __syncthreads();

    for (int c = tid; c < kv_lora; c += blockDim.x) sh[c] = sh[c] * inv * kv_norm_w[c];
    if (tid < qk_rope / 2) {
        float x0 = rp[2 * tid], x1 = rp[2 * tid + 1];
        rotate_pair(x0, x1, (float) pos[t], rope_step[tid]);
        rp[2 * tid] = x0;
        rp[2 * tid + 1] = x1;
    }
    __syncthreads();

    const size_t cell = (size_t) pos[t];
    if (!fp8) {
        __half* dst = reinterpret_cast<__half*>(kv_cache) + cell * (size_t) kv_dim;
        for (int c = tid; c < kv_lora; c += blockDim.x) dst[c] = __float2half_rn(sh[c]);
        for (int c = tid; c < qk_rope; c += blockDim.x) dst[kv_lora + c] = __float2half_rn(rp[c]);
    } else {
        // fp8_ds_mla: 512 E4M3 codes (4 groups of 128), 4 fp32 scales, 64 BF16 rope
        uint8_t* row = kv_cache + cell * (size_t) kDsaFp8RowBytes;
        float* scales = reinterpret_cast<float*>(row + kv_lora);
        uint16_t* rope_out = reinterpret_cast<uint16_t*>(row + kv_lora + (kv_lora / 128) * 4);
        const int ngrp = kv_lora / 128;
        for (int g = tid / 32; g < ngrp; g += blockDim.x / 32) {
            const int lane = tid & 31;
            float vals[4];
            float am = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                vals[k] = __bfloat162float(__float2bfloat16_rn(sh[g * 128 + k * 32 + lane]));
                am = fmaxf(am, fabsf(vals[k]));
            }
            am = warp_max(am);
            const float sc = exp2f(ceilf(log2f(fmaxf(am / 448.0f, 1e-4f))));
            if (lane == 0) scales[g] = sc;
            const float inv_s = 1.0f / sc;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                row[g * 128 + k * 32 + lane] = __nv_cvt_float_to_fp8(vals[k] * inv_s, __NV_SATFINITE, __NV_E4M3);
            }
        }
        for (int c = tid; c < qk_rope; c += blockDim.x) {
            rope_out[c] = __bfloat16_as_ushort(__float2bfloat16_rn(rp[c]));
        }
    }
}

// ---- 2. Indexer NeoX partial RoPE & K cache store ----

__global__ void neox_partial_rope_kernel(float* __restrict__ x, const int32_t* __restrict__ pos,
                                         int rows_per_tok, int idx_dim, int rope_dim,
                                         const float* __restrict__ rope_step) {
    const int half = rope_dim / 2;
    const int i = threadIdx.x;
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    if (i >= half) return;
    float* row = x + ((size_t) t * rows_per_tok + r) * idx_dim;
    float x0 = row[i], x1 = row[i + half];
    rotate_pair(x0, x1, (float) pos[t], rope_step[i]);
    row[i] = x0;
    row[i + half] = x1;
}

__global__ void store_idx_k_kernel(const float* __restrict__ ik, const int32_t* __restrict__ pos, int idx_dim,
                                   uint8_t* __restrict__ idx_k_cache, bool fp8) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* src = ik + (size_t) t * idx_dim;
    const size_t cell = (size_t) pos[t];
    if (!fp8) {
        __half* dst = reinterpret_cast<__half*>(idx_k_cache) + cell * (size_t) idx_dim;
        if (tid < idx_dim) dst[tid] = __float2half_rn(src[tid]);
        return;
    }
    // MXFP4 (32-element blocks, 4 blocks for idx_dim=128): 64 packed bytes + 4 UE8M0 scales
    __shared__ float vals[128];
    __shared__ uint8_t nibs[128];
    vals[tid] = src[tid];
    const int blk = tid >> 5;
    const int lane = tid & 31;
    const float am = warp_max(fabsf(vals[tid]));
    int exp_i = 0;
    if (am > 0.0f) {
        exp_i = (int) ceilf(log2f(am / 6.0f)) + 127;
        exp_i = max(0, min(254, exp_i));
    }
    const float sc = ldexpf(1.0f, exp_i - 127);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    nibs[tid] = quant_e2m1(vals[tid] * inv);
    __syncthreads();

    uint8_t* row = idx_k_cache + cell * (size_t) kIdxFp4RowBytes;
    if (tid < 64) row[tid] = nibs[2 * tid] | (uint8_t) (nibs[2 * tid + 1] << 4);
    if (lane == 0 && blk < 4) row[64 + blk] = (uint8_t) exp_i;
}

// ---- 3. Causal Indexer Scoring & Radix Top-K (win_size == 0) ----

__device__ __forceinline__ float load_idx_k_elem(const uint8_t* cache, size_t cell, int d, int idx_dim, bool fp8) {
    if (!fp8) {
        const __half* src = reinterpret_cast<const __half*>(cache) + cell * (size_t) idx_dim;
        return __half2float(src[d]);
    }
    const uint8_t* row = cache + cell * (size_t) kIdxFp4RowBytes;
    const uint8_t byte = row[d >> 1];
    const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0x0F);
    const float sc = ldexpf(1.0f, (int) row[64 + (d >> 5)] - 127);
    return kE2M1[nib] * sc;
}

// Fast shared-Q, warp-per-key scorer for idx_dim == 128, idx_heads <= 64.
__global__ void dsa_indexer_score_128_kernel(const float* __restrict__ iq, const float* __restrict__ iweights,
                                             const uint8_t* __restrict__ idx_k_cache, const int32_t* __restrict__ pos,
                                             int idx_heads, int top_k, bool fp8, float* __restrict__ scores_buf,
                                             int scores_stride) {
    constexpr int kDim = 128;
    const int t = blockIdx.y;
    const int seq_len = pos[t] + 1;
    if (seq_len <= top_k) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sq[64][kDim];
    __shared__ float sw[64];
    const float wscale = rsqrtf((float) (kDim * idx_heads));
    if (tid < idx_heads) sw[tid] = iweights[(size_t) t * idx_heads + tid] * wscale;
    const float* iq_t = iq + (size_t) t * idx_heads * kDim;
    for (int i = tid; i < idx_heads * kDim; i += blockDim.x) {
        sq[i >> 7][i & 127] = iq_t[i];
    }
    __syncthreads();

    float* out = scores_buf + (size_t) t * scores_stride;
    const int n_warps = blockDim.x >> 5;
    const int stride_k = gridDim.x * n_warps;
    for (int k = blockIdx.x * n_warps + wid; k < seq_len; k += stride_k) {
        const float kv0 = load_idx_k_elem(idx_k_cache, (size_t) k, lane, kDim, fp8);
        const float kv1 = load_idx_k_elem(idx_k_cache, (size_t) k, lane + 32, kDim, fp8);
        const float kv2 = load_idx_k_elem(idx_k_cache, (size_t) k, lane + 64, kDim, fp8);
        const float kv3 = load_idx_k_elem(idx_k_cache, (size_t) k, lane + 96, kDim, fp8);
        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = sq[h];
            float dot = fmaf(qh[lane], kv0, fmaf(qh[lane + 32], kv1, fmaf(qh[lane + 64], kv2, qh[lane + 96] * kv3)));
            dot = warp_sum(dot);
            if (dot > 0.0f) total = fmaf(dot, sw[h], total);
        }
        if (lane == 0) out[k] = total;
    }
}

// Single-block radix Top-K per token (exact tie-breaking: lower index wins; -1 padded when seq_len < top_k).
__global__ void dsa_indexer_select_causal_kernel(const float* __restrict__ scores_buf, int scores_stride,
                                                 const int32_t* __restrict__ pos, int top_k,
                                                 int32_t* __restrict__ out_idx) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int seq_len = pos[t] + 1;
    int32_t* dst = out_idx + (size_t) t * top_k;

    if (seq_len <= top_k) {
        for (int i = tid; i < top_k; i += blockDim.x) dst[i] = i < seq_len ? i : -1;
        return;
    }

    const float* sc = scores_buf + (size_t) t * scores_stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int32_t s_gt;
    __shared__ int32_t s_gt_cnt;

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_gt = 0;
    }
    __syncthreads();

    // 3-pass radix (11 + 11 + 10 = 32 bits) descending on ordered IEEE-754 float bits
    const int shifts[3] = {21, 10, 0};
    const int nbins[3] = {2048, 2048, 1024};
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = shifts[pass];
        const int bins = nbins[pass];
        const uint32_t bmask = (uint32_t) (bins - 1);
        for (int i = tid; i < bins; i += blockDim.x) s_hist[i] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        const uint32_t msk = s_mask;
        for (int k = tid; k < seq_len; k += blockDim.x) {
            const uint32_t o = fp32_to_ordered(sc[k]);
            if ((o & msk) == pref) {
                const uint32_t b = (o >> shift) & bmask;
                atomicAdd(&s_hist[b], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t acc = s_gt;
            int chosen = 0;
            for (int b = bins - 1; b >= 0; --b) {
                const int32_t c = (int32_t) s_hist[b];
                if (acc + c >= top_k) {
                    chosen = b;
                    break;
                }
                acc += c;
            }
            s_gt = acc;
            s_prefix |= ((uint32_t) chosen) << shift;
            s_mask |= bmask << shift;
        }
        __syncthreads();
    }

    if (tid == 0) s_gt_cnt = 0;
    __syncthreads();

    // Emit strictly greater elements first, then equal-threshold elements in ascending index order (deterministic tie-break)
    const uint32_t thresh = s_prefix;
    for (int k = tid; k < seq_len; k += blockDim.x) {
        const uint32_t o = fp32_to_ordered(sc[k]);
        if (o > thresh) {
            const int slot = atomicAdd(&s_gt_cnt, 1);
            if (slot < top_k) dst[slot] = k;
        }
    }
    __syncthreads();

    // Deterministic tie-breaking: thread 0 picks the first `s_eq_allowed` indices with o == thresh
    if (tid == 0) {
        int slot = s_gt_cnt;
        for (int k = 0; k < seq_len && slot < top_k; ++k) {
            if (fp32_to_ordered(sc[k]) == thresh) dst[slot++] = k;
        }
        while (slot < top_k) dst[slot++] = -1;
    }
}

// ---- 4. Pre-absorbed Sparse MLA Attention (kv_lora=512, qk_rope=64, NO attention sink) ----

__global__ void dsa_mla_attention_preabsorbed_gqa512_kernel(
    const float* __restrict__ q_lat_in, const float* __restrict__ q_full, const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ sel_idx, int n_tokens, int n_heads, int qk_nope, int top_k, float attn_scale,
    bool fp8, float* __restrict__ o_lat_out) {
    constexpr int kRope = 64;
    constexpr int kLora = 512;
    constexpr int kTile = 8;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x * 8 + wid;
    const int t = blockIdx.y;
    const bool active = h < n_heads;

    __shared__ float s_ckv[kTile][kLora];
    __shared__ float s_kpe[kTile][kRope];

    float q_pe0 = 0.0f, q_pe1 = 0.0f;
    float q_lat[16];
    float o_lat[16];
    if (active) {
        const float* ql = q_lat_in + ((size_t) h * n_tokens + t) * kLora;
        const float* qp = q_full + ((size_t) t * n_heads + h) * (qk_nope + kRope) + qk_nope;
        q_pe0 = qp[lane];
        q_pe1 = qp[lane + 32];
#pragma unroll
        for (int blk = 0; blk < 16; ++blk) {
            q_lat[blk] = ql[lane + 32 * blk];
            o_lat[blk] = 0.0f;
        }
    } else {
#pragma unroll
        for (int blk = 0; blk < 16; ++blk) {
            q_lat[blk] = 0.0f;
            o_lat[blk] = 0.0f;
        }
    }

    float m = -INFINITY;
    float l = 0.0f;
    const int32_t* sel = sel_idx + (size_t) t * top_k;

    for (int s0 = 0; s0 < top_k; s0 += kTile) {
        int cnt = 0;
        int32_t cells[kTile];
#pragma unroll
        for (int r = 0; r < kTile; ++r) {
            if (s0 + r < top_k) {
                const int32_t c = sel[s0 + r];
                if (c >= 0) {
                    cells[cnt++] = c;
                    continue;
                }
            }
            break;
        }
        if (cnt == 0) break;

        for (int r = 0; r < cnt; ++r) {
            const size_t cell = (size_t) cells[r];
            if (!fp8) {
                const __half* row = reinterpret_cast<const __half*>(kv_cache) + cell * (size_t) (kLora + kRope);
                s_ckv[r][tid] = __half2float(row[tid]);
                s_ckv[r][tid + 256] = __half2float(row[tid + 256]);
                if (tid < kRope) s_kpe[r][tid] = __half2float(row[kLora + tid]);
            } else {
                const uint8_t* row = kv_cache + cell * (size_t) kDsaFp8RowBytes;
                const float* scales = reinterpret_cast<const float*>(row + kLora);
                const uint16_t* rope_in = reinterpret_cast<const uint16_t*>(row + kLora + (kLora / 128) * 4);
                const __nv_fp8_e4m3 q0 = *reinterpret_cast<const __nv_fp8_e4m3*>(row + tid);
                const __nv_fp8_e4m3 q1 = *reinterpret_cast<const __nv_fp8_e4m3*>(row + tid + 256);
                s_ckv[r][tid] = (float) q0 * scales[tid >> 7];
                s_ckv[r][tid + 256] = (float) q1 * scales[(tid + 256) >> 7];
                if (tid < kRope) s_kpe[r][tid] = __bfloat162float(__ushort_as_bfloat16(rope_in[tid]));
            }
        }
        __syncthreads();

        if (active) {
            for (int r = 0; r < cnt; ++r) {
                const float* ck = s_ckv[r];
                const float* kp = s_kpe[r];
                float dot = fmaf(q_pe0, kp[lane], q_pe1 * kp[lane + 32]);
#pragma unroll
                for (int blk = 0; blk < 16; ++blk) dot = fmaf(q_lat[blk], ck[lane + 32 * blk], dot);
                const float sc = warp_sum(dot) * attn_scale;
                const float m_new = fmaxf(m, sc);
                const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                const float beta = expf(sc - m_new);
                l = l * alpha + beta;
                m = m_new;
#pragma unroll
                for (int blk = 0; blk < 16; ++blk) o_lat[blk] = fmaf(o_lat[blk], alpha, beta * ck[lane + 32 * blk]);
            }
        }
        __syncthreads();
        if (cnt < kTile) break;
    }

    if (active) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* dst = o_lat_out + ((size_t) h * n_tokens + t) * kLora;
#pragma unroll
        for (int blk = 0; blk < 16; ++blk) dst[lane + 32 * blk] = o_lat[blk] * inv_l;
    }
}

}  // namespace

void dsa_qkv_rope_and_store(float* q, const float* kv_a, const float* kv_norm_w, const int32_t* pos, int n_tokens,
                            int n_heads, int qk_nope, int qk_rope, int kv_lora, float lora_rms_eps,
                            const float* d_rope_step, uint8_t* kv_cache, bool fp8, void* stream) {
    if (n_tokens <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    dsa_q_rope_kernel<<<dim3((unsigned) n_heads, (unsigned) n_tokens), 32, 0, st>>>(q, pos, n_heads, qk_nope, qk_rope,
                                                                                     d_rope_step);
    const size_t smem = (size_t) (kv_lora + qk_rope + 16) * sizeof(float);
    dsa_kv_store_kernel<<<(unsigned) n_tokens, 256, smem, st>>>(kv_a, kv_norm_w, pos, kv_lora, qk_rope, lora_rms_eps,
                                                                d_rope_step, kv_cache, fp8);
}

void dsa_indexer_prepare(float* iq, float* ik, const float* k_norm_w, const float* k_norm_b, const int32_t* pos,
                         int n_tokens, int idx_heads, int idx_dim, int rope_dim, float ln_eps,
                         const float* d_rope_step, uint8_t* idx_k_cache, bool fp8, void* stream) {
    if (n_tokens <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    layernorm_f32(ik, k_norm_w, k_norm_b, n_tokens, idx_dim, ln_eps, ik, stream);
    neox_partial_rope_kernel<<<dim3((unsigned) idx_heads, (unsigned) n_tokens), 32, 0, st>>>(iq, pos, idx_heads,
                                                                                             idx_dim, rope_dim,
                                                                                             d_rope_step);
    neox_partial_rope_kernel<<<dim3(1u, (unsigned) n_tokens), 32, 0, st>>>(ik, pos, 1, idx_dim, rope_dim, d_rope_step);
    if (fp8 && idx_dim == 128) {
        hadamard_128_f32(iq, n_tokens * idx_heads, stream);
        hadamard_128_f32(ik, n_tokens, stream);
    }
    store_idx_k_kernel<<<(unsigned) n_tokens, 128, 0, st>>>(ik, pos, idx_dim, idx_k_cache, fp8);
}

void dsa_indexer_topk(const float* iq, const float* iweights, const uint8_t* idx_k_cache, const int32_t* pos,
                      int n_tokens, int idx_heads, int idx_dim, int top_k, bool fp8, float* scores_buf,
                      int scores_stride, int32_t* out_idx, void* stream) {
    if (n_tokens <= 0 || !scores_buf || scores_stride <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    const int xblocks = n_tokens <= 2 ? 128 : 64;
    (void) idx_dim;
    dsa_indexer_score_128_kernel<<<dim3((unsigned) xblocks, (unsigned) n_tokens), 256, 0, st>>>(
        iq, iweights, idx_k_cache, pos, idx_heads, top_k, fp8, scores_buf, scores_stride);
    dsa_indexer_select_causal_kernel<<<(unsigned) n_tokens, 256, 0, st>>>(scores_buf, scores_stride, pos, top_k,
                                                                          out_idx);
}

void dsa_mla_attention_preabsorbed(const float* q_lat, const float* q_full, const uint8_t* kv_cache,
                                   const int32_t* sel_idx, int n_tokens, int n_heads, int qk_nope, int top_k,
                                   float attn_scale, bool fp8, float* o_lat, void* stream) {
    if (n_tokens <= 0) return;
    const dim3 grid((unsigned) ((n_heads + 7) / 8), (unsigned) n_tokens);
    dsa_mla_attention_preabsorbed_gqa512_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        q_lat, q_full, kv_cache, sel_idx, n_tokens, n_heads, qk_nope, top_k, attn_scale, fp8, o_lat);
}

}  // namespace basalt::models::xing41
