// src/models/xing41/kernels/mla_dsa.cu - Xing4.1-Flash MLA + DSA Lightning Indexer CUDA kernels.
//
// Differences vs ERNIE-5.5 MLA-DSA:
//   - No attention sinks (online softmax starts from m = -INFINITY, l = 0.0f).
//   - Explicit YaRN attention scale (includes mscale^2).
//   - Pure causal top-K selection (win_size == 0; IndexShare layers reuse the previous full layer's out_idx).
#include "models/xing41/kernels/mla_dsa.hpp"
#include "models/xing41/kernels/mla_dsa_mma512.cuh"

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

// Fast shared-Q, warp-per-key vectorized scorer for idx_dim == 128, idx_heads <= 64.
// Each lane owns 4 contiguous dimensions [4*lane .. 4*lane+3]: 1 MXFP4 scale per lane, coalesced 64B/256B loads, LDS.128.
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

    __shared__ alignas(16) float sq[64][kDim];
    __shared__ float sw[64];
    const float wscale = rsqrtf((float) (kDim * idx_heads));
    if (tid < idx_heads) sw[tid] = iweights[(size_t) t * idx_heads + tid] * wscale;
    const float4* iq4 = reinterpret_cast<const float4*>(iq + (size_t) t * idx_heads * kDim);
    float4* sq4 = reinterpret_cast<float4*>(&sq[0][0]);
    const int n4 = idx_heads * (kDim / 4);
    for (int i = tid; i < n4; i += blockDim.x) sq4[i] = iq4[i];
    __syncthreads();

    float* out = scores_buf + (size_t) t * scores_stride;
    const int n_warps = blockDim.x >> 5;
    const int stride_k = gridDim.x * n_warps;
    for (int k = blockIdx.x * n_warps + wid; k < seq_len; k += stride_k) {
        float kv0, kv1, kv2, kv3;
        if (fp8) {
            const uint8_t* row = idx_k_cache + (size_t) k * (size_t) kIdxFp4RowBytes;
            const uint8_t b0 = row[2 * lane];
            const uint8_t b1 = row[2 * lane + 1];
            const uint8_t exp_u = row[64 + (lane >> 3)];
            const float sc = exp_u ? __uint_as_float((uint32_t) exp_u << 23) : 5.87747175e-39f;
            kv0 = kE2M1[b0 & 0x0Fu] * sc;
            kv1 = kE2M1[b0 >> 4] * sc;
            kv2 = kE2M1[b1 & 0x0Fu] * sc;
            kv3 = kE2M1[b1 >> 4] * sc;
        } else {
            const __half2* row2 = reinterpret_cast<const __half2*>(idx_k_cache) + (size_t) k * 64 + 2 * lane;
            const float2 f01 = __half22float2(row2[0]);
            const float2 f23 = __half22float2(row2[1]);
            kv0 = f01.x;
            kv1 = f01.y;
            kv2 = f23.x;
            kv3 = f23.y;
        }
        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = reinterpret_cast<const float4*>(sq[h])[lane];
            float dot = fmaf(q4.x, kv0, fmaf(q4.y, kv1, fmaf(q4.z, kv2, q4.w * kv3)));
            dot = warp_sum(dot);
            if (dot > 0.0f) total = fmaf(dot, sw[h], total);
        }
        if (lane == 0) out[k] = total;
    }
}

// Dequantizes `n_keys` rows of `idx_k_cache[k0 .. k0+n_keys)` into BF16 `[n_keys, idx_dim]` for Tensor-Core GEMM.
// Every MXFP4 E2M1 value (3-bit mantissa, 8-bit UE8M0 exponent) is bit-exact in BF16.
__global__ void dsa_dequant_idx_k_bf16_kernel(const uint8_t* __restrict__ idx_k_cache, int k0, int idx_dim, bool fp8,
                                              uint16_t* __restrict__ k_bf16) {
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= idx_dim) return;
    const size_t cell = (size_t) (k0 + r);
    float v;
    if (!fp8) {
        const __half* row = reinterpret_cast<const __half*>(idx_k_cache) + cell * (size_t) idx_dim;
        v = __half2float(row[d]);
    } else {
        const uint8_t* row = idx_k_cache + cell * (size_t) kIdxFp4RowBytes;
        const uint8_t byte = row[d >> 1];
        const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0x0Fu);
        const uint8_t exp_u = row[64 + (d >> 5)];
        const float sc = exp_u ? __uint_as_float((uint32_t) exp_u << 23) : 5.87747175e-39f;
        v = kE2M1[nib] * sc;
    }
    k_bf16[(size_t) r * (size_t) idx_dim + d] = __bfloat16_as_ushort(__float2bfloat16(v));
}

// Reduces cuBLAS dot products `dots[(t * idx_heads + h) * tile_k + j]` across heads into `scores_buf[t * stride + k0 + j]`.
__global__ void dsa_indexer_reduce_tile_kernel(const float* __restrict__ dots, const float* __restrict__ iweights,
                                               const int32_t* __restrict__ pos, int idx_heads, int idx_dim, int top_k,
                                               int k0, int tile_k, float* __restrict__ scores_buf, int scores_stride) {
    const int t = blockIdx.y;
    const int seq_len = pos[t] + 1;
    if (seq_len <= top_k) return;

    __shared__ float sw[64];
    const float wscale = rsqrtf((float) (idx_dim * idx_heads));
    if (threadIdx.x < idx_heads) sw[threadIdx.x] = iweights[(size_t) t * (size_t) idx_heads + threadIdx.x] * wscale;
    __syncthreads();

    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= tile_k || k0 + j >= seq_len) return;

    const float* base = dots + (size_t) t * (size_t) idx_heads * (size_t) tile_k + j;
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float d = base[(size_t) h * (size_t) tile_k];
        if (d > 0.0f) total = fmaf(d, sw[h], total);
    }
    scores_buf[(size_t) t * (size_t) scores_stride + (size_t) (k0 + j)] = total;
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
    const int32_t* __restrict__ sel_idx, int n_tokens, int lat_stride, int n_heads, int qk_nope, int top_k,
    float attn_scale, bool fp8, float* __restrict__ o_lat_out) {
    (void) n_tokens;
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
        const float* ql = q_lat_in + ((size_t) h * lat_stride + t) * kLora;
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
        float* dst = o_lat_out + ((size_t) h * lat_stride + t) * kLora;
#pragma unroll
        for (int blk = 0; blk < 16; ++blk) dst[lane + 32 * blk] = o_lat[blk] * inv_l;
    }
}

// Split-K FlashDecoding pass: each z-block processes a disjoint slice of sel_idx and writes normalized part_o + (m, l).
__global__ void dsa_mla_attention_split_gqa512_kernel(
    const float* __restrict__ q_lat_in, const float* __restrict__ q_full, const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ sel_idx, int n_tokens, int lat_stride, int n_heads, int qk_nope, int top_k, int chunk,
    float attn_scale, bool fp8, float* __restrict__ part_o, float* __restrict__ part_ml) {
    constexpr int kRope = 64;
    constexpr int kLora = 512;
    constexpr int kTile = 8;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x * 8 + wid;
    const int t = blockIdx.y;
    const int s = blockIdx.z;
    const bool active = h < n_heads;

    const int s_begin = s * chunk;
    const int s_end = min(top_k, s_begin + chunk);
    const int32_t* sel = sel_idx + (size_t) t * top_k;

    const size_t slot = ((size_t) s * (size_t) n_heads + (size_t) h) * (size_t) n_tokens + (size_t) t;
    if (s_begin >= s_end || sel[s_begin] < 0) {
        if (active && lane == 0) {
            part_ml[slot * 2u] = -INFINITY;
            part_ml[slot * 2u + 1u] = 0.0f;
        }
        return;
    }

    __shared__ float s_ckv[kTile][kLora];
    __shared__ float s_kpe[kTile][kRope];

    float q_pe0 = 0.0f, q_pe1 = 0.0f;
    float q_lat[16];
    float o_lat[16];
    if (active) {
        const float* ql = q_lat_in + ((size_t) h * lat_stride + t) * kLora;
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

    for (int s0 = s_begin; s0 < s_end; s0 += kTile) {
        int cnt = 0;
        int32_t cells[kTile];
#pragma unroll
        for (int r = 0; r < kTile; ++r) {
            if (s0 + r < s_end) {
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
        float* dst = part_o + slot * (size_t) kLora;
#pragma unroll
        for (int blk = 0; blk < 16; ++blk) dst[lane + 32 * blk] = o_lat[blk] * inv_l;
        if (lane == 0) {
            part_ml[slot * 2u] = m;
            part_ml[slot * 2u + 1u] = l;
        }
    }
}

__global__ void dsa_mla_combine_gqa512_kernel(const float* __restrict__ part_o, const float* __restrict__ part_ml,
                                              int n_splits, int n_heads, int n_tokens, int lat_stride,
                                              float* __restrict__ o_lat_out) {
    constexpr int kLora = 512;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;   // 0..255 -> handles elements tid and tid + 256

    float m_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        const size_t slot = ((size_t) s * (size_t) n_heads + (size_t) h) * (size_t) n_tokens + (size_t) t;
        const float l_s = part_ml[slot * 2u + 1u];
        if (l_s > 0.0f) m_max = fmaxf(m_max, part_ml[slot * 2u]);
    }

    float l_tot = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t slot = ((size_t) s * (size_t) n_heads + (size_t) h) * (size_t) n_tokens + (size_t) t;
        const float l_s = part_ml[slot * 2u + 1u];
        if (l_s > 0.0f) {
            const float w = l_s * expf(part_ml[slot * 2u] - m_max);
            l_tot += w;
            const float* po = part_o + slot * (size_t) kLora;
            acc0 = fmaf(w, po[tid], acc0);
            acc1 = fmaf(w, po[tid + 256], acc1);
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float* dst = o_lat_out + ((size_t) h * lat_stride + t) * (size_t) kLora;
    dst[tid] = acc0 * inv_l;
    dst[tid + 256] = acc1 * inv_l;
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

void dsa_dequant_idx_k_bf16(const uint8_t* idx_k_cache, int k0, int n_keys, int idx_dim, bool fp8, uint16_t* k_bf16,
                            void* stream) {
    if (n_keys <= 0 || idx_dim <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    dsa_dequant_idx_k_bf16_kernel<<<(unsigned) n_keys, (unsigned) idx_dim, 0, st>>>(idx_k_cache, k0, idx_dim, fp8,
                                                                                    k_bf16);
}

void dsa_indexer_reduce_tile(const float* dots, const float* iweights, const int32_t* pos, int n_tokens, int idx_heads,
                             int idx_dim, int top_k, int k0, int tile_k, float* scores_buf, int scores_stride,
                             void* stream) {
    if (n_tokens <= 0 || tile_k <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    constexpr int kThreads = 256;
    const unsigned gx = (unsigned) ((tile_k + kThreads - 1) / kThreads);
    dsa_indexer_reduce_tile_kernel<<<dim3(gx, (unsigned) n_tokens), kThreads, 0, st>>>(
        dots, iweights, pos, idx_heads, idx_dim, top_k, k0, tile_k, scores_buf, scores_stride);
}

void dsa_indexer_select_cached(const float* scores_buf, int scores_stride, const int32_t* pos, int n_tokens, int top_k,
                               int32_t* out_idx, void* stream) {
    if (n_tokens <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    dsa_indexer_select_causal_kernel<<<(unsigned) n_tokens, 256, 0, st>>>(scores_buf, scores_stride, pos, top_k,
                                                                          out_idx);
}

void dsa_mla_attention_preabsorbed(const float* q_lat, const float* q_full, const uint8_t* kv_cache,
                                   const int32_t* sel_idx, int n_tokens, int n_heads, int qk_nope, int top_k,
                                   float attn_scale, bool fp8, float* o_lat, void* stream, float* split_ws,
                                   int max_splits, int lat_stride) {
    if (n_tokens <= 0) return;
    const int ls = lat_stride > 0 ? lat_stride : n_tokens;
    cudaStream_t st = (cudaStream_t) stream;
    const int head_blocks = (n_heads + 7) / 8;
    int n_splits = 1;
    if (split_ws && max_splits > 1 && n_tokens <= 4 && top_k >= 64) {
        const int base_blocks = head_blocks * n_tokens;
        n_splits = 64 / (base_blocks > 0 ? base_blocks : 1);
        if (n_splits > max_splits) n_splits = max_splits;
        if (n_splits > kMlaMaxSplits) n_splits = kMlaMaxSplits;
        const int max_by_k = top_k / 32;
        if (n_splits > max_by_k) n_splits = max_by_k;
        if (n_splits < 2) n_splits = 1;
    }
    if (n_splits <= 1) {
        const dim3 grid((unsigned) head_blocks, (unsigned) n_tokens);
        dsa_mla_attention_preabsorbed_gqa512_kernel<<<grid, 256, 0, st>>>(
            q_lat, q_full, kv_cache, sel_idx, n_tokens, ls, n_heads, qk_nope, top_k, attn_scale, fp8, o_lat);
        return;
    }
    const int chunk = (((top_k + n_splits - 1) / n_splits) + 7) & ~7;
    n_splits = (top_k + chunk - 1) / chunk;
    const size_t n_slots = (size_t) n_splits * (size_t) n_heads * (size_t) n_tokens;
    float* part_o = split_ws;
    float* part_ml = split_ws + n_slots * 512u;
    const dim3 sgrid((unsigned) head_blocks, (unsigned) n_tokens, (unsigned) n_splits);
    dsa_mla_attention_split_gqa512_kernel<<<sgrid, 256, 0, st>>>(
        q_lat, q_full, kv_cache, sel_idx, n_tokens, ls, n_heads, qk_nope, top_k, chunk, attn_scale, fp8, part_o,
        part_ml);
    const dim3 cgrid((unsigned) n_heads, (unsigned) n_tokens);
    dsa_mla_combine_gqa512_kernel<<<cgrid, 256, 0, st>>>(part_o, part_ml, n_splits, n_heads, n_tokens, ls, o_lat);
}

bool dsa_mla_attention_preabsorbed_f16(const float* q_lat, const float* q_full, const uint8_t* kv_cache,
                                       const int32_t* sel_idx, int n_tokens, int n_heads, int qk_nope, int top_k,
                                       float attn_scale, bool fp8, uint16_t* o_lat_f16, void* stream) {
    if (n_tokens <= 0) return true;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    static basalt::kernels::mma_f16::MmaSmemCache cache_fp8;
    static basalt::kernels::mma_f16::MmaSmemCache cache_fp16;
    constexpr size_t smem = dsa_mma512_smem();
    const bool ready = fp8 ? basalt::kernels::mma_f16::mma_smem_ready(
                                 cache_fp8, dsa_mla_attention_preabsorbed_mma512_kernel<true>, smem)
                           : basalt::kernels::mma_f16::mma_smem_ready(
                                 cache_fp16, dsa_mla_attention_preabsorbed_mma512_kernel<false>, smem);
    if (!ready) return false;
    cudaStream_t st = (cudaStream_t) stream;
    constexpr int M = 16 * kDsaMmaG;
    const dim3 grid((unsigned) ((n_heads + M - 1) / M), (unsigned) n_tokens);
    if (fp8) {
        dsa_mla_attention_preabsorbed_mma512_kernel<true><<<grid, 256, smem, st>>>(
            q_lat, q_full, kv_cache, sel_idx, n_tokens, n_heads, qk_nope, top_k, attn_scale, o_lat_f16);
    } else {
        dsa_mla_attention_preabsorbed_mma512_kernel<false><<<grid, 256, smem, st>>>(
            q_lat, q_full, kv_cache, sel_idx, n_tokens, n_heads, qk_nope, top_k, attn_scale, o_lat_f16);
    }
    return true;
#else
    (void) q_lat; (void) q_full; (void) kv_cache; (void) sel_idx; (void) n_heads;
    (void) qk_nope; (void) top_k; (void) attn_scale; (void) fp8; (void) o_lat_f16; (void) stream;
    return false;
#endif
}

}  // namespace basalt::models::xing41
