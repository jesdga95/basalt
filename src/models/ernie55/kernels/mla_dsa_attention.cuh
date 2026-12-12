// src/models/ernie55/kernels/mla_dsa_attention.cuh - the sparse MLA attention kernels of mla_dsa.cu: the Q8_0 row
// dot, the absorbed attention (generic and GQA 512), the Q8_0 dequant and Q pack, and the pre-absorbed GQA 512
// kernel.
#pragma once

#include "mla_dsa_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::ernie55 {
namespace {

// Dequantize one Q8_0 row (block_size = 32, 34 bytes/block: fp16 scale + 32 int8) dot with float vector `x`.
__device__ __forceinline__ float q8_0_row_dot(const uint8_t* row, const float* x, int cols) {
    const int nb = cols >> 5;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) s = fmaf((float) qs[k], x[b * 32 + k], s);
        acc = fmaf(d, s, acc);
    }
    return acc;
}

__device__ __forceinline__ void load_dsa_kv_row(const uint8_t* kv_cache, size_t cell, int kv_lora, int qk_rope,
                                                bool fp8, float* c_kv, float* k_pe) {
    const int tid = threadIdx.x;
    if (!fp8) {
        const __half* row = reinterpret_cast<const __half*>(kv_cache) + cell * (size_t) (kv_lora + qk_rope);
        for (int c = tid; c < kv_lora; c += blockDim.x) c_kv[c] = __half2float(row[c]);
        for (int c = tid; c < qk_rope; c += blockDim.x) k_pe[c] = __half2float(row[kv_lora + c]);
    } else {
        const uint8_t* row = kv_cache + cell * (size_t) kDsaFp8RowBytes;
        const float* scales = reinterpret_cast<const float*>(row + kv_lora);
        const uint16_t* rope_in = reinterpret_cast<const uint16_t*>(row + kv_lora + (kv_lora / 128) * 4);
        for (int c = tid; c < kv_lora; c += blockDim.x) {
            const __nv_fp8_e4m3 q = *reinterpret_cast<const __nv_fp8_e4m3*>(row + c);
            c_kv[c] = (float) q * scales[c >> 7];
        }
        for (int c = tid; c < qk_rope; c += blockDim.x)
            k_pe[c] = __bfloat162float(__ushort_as_bfloat16(rope_in[c]));
    }
}

// Absorbed sparse MLA attention: one block (256 threads) per (head, token).
//   1. Absorb W_UK[h]^T into q_nope[h] -> q_lat[512]
//   2. Online softmax over selected positions sel_idx[t, 0..sel_width) with attn_sink[h] -> o_lat[512]
//   3. Project o[h] = W_UV[h] @ o_lat[512] -> out[t, h, v_dim]
__global__ void dsa_mla_attention_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kv_cache,
                                         const uint8_t* __restrict__ kv_b_q8, const float* __restrict__ attn_sink,
                                         const int32_t* __restrict__ sel_idx, int n_heads, int qk_nope, int qk_rope,
                                         int kv_lora, int v_dim, int sel_width, bool fp8, float* __restrict__ out) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int qd = qk_nope + qk_rope;
    const size_t q8_row_bytes = (size_t) (kv_lora / 32) * 34;
    const uint8_t* head_kv_b = kv_b_q8 + (size_t) h * (size_t) (qk_nope + v_dim) * q8_row_bytes;
    const uint8_t* w_uk = head_kv_b;
    const uint8_t* w_uv = head_kv_b + (size_t) qk_nope * q8_row_bytes;

    extern __shared__ float smem[];
    float* q_nope = smem;                       // [qk_nope]
    float* q_pe = q_nope + qk_nope;             // [qk_rope]
    float* q_lat = q_pe + qk_rope;              // [kv_lora]
    float* o_lat = q_lat + kv_lora;             // [kv_lora]
    float* c_kv = o_lat + kv_lora;              // [kv_lora]
    float* k_pe = c_kv + kv_lora;               // [qk_rope]
    float* red = k_pe + qk_rope;                // [16]

    const float* qrow = q + ((size_t) t * n_heads + h) * qd;
    for (int i = tid; i < qk_nope; i += blockDim.x) q_nope[i] = qrow[i];
    for (int i = tid; i < qk_rope; i += blockDim.x) q_pe[i] = qrow[qk_nope + i];
    for (int c = tid; c < kv_lora; c += blockDim.x) { q_lat[c] = 0.0f; o_lat[c] = 0.0f; }
    __syncthreads();

    // 1. Absorb W_UK^T: q_lat[c] = sum_{r=0}^{qk_nope-1} q_nope[r] * W_UK[r, c]
    for (int c = tid; c < kv_lora; c += blockDim.x) {
        const int blk = c >> 5;
        const int off = c & 31;
        float acc = 0.0f;
        for (int r = 0; r < qk_nope; ++r) {
            const uint8_t* b = w_uk + (size_t) r * q8_row_bytes + (size_t) blk * 34;
            const float d = __half2float(*reinterpret_cast<const __half*>(b));
            const int8_t qv = reinterpret_cast<const int8_t*>(b + 2)[off];
            acc = fmaf(q_nope[r], d * (float) qv, acc);
        }
        q_lat[c] = acc;
    }
    __syncthreads();

    // 2. Online softmax over selected positions with softmax_offset sink
    const float scale = rsqrtf((float) qd);
    float m = attn_sink[h];
    float l = 1.0f;
    const int32_t* sel = sel_idx + (size_t) t * sel_width;

    for (int s_i = 0; s_i < sel_width; ++s_i) {
        const int32_t cell = sel[s_i];
        if (cell < 0) break;
        load_dsa_kv_row(kv_cache, (size_t) cell, kv_lora, qk_rope, fp8, c_kv, k_pe);
        __syncthreads();

        float dot = 0.0f;
        for (int c = tid; c < kv_lora; c += blockDim.x) dot = fmaf(q_lat[c], c_kv[c], dot);
        for (int c = tid; c < qk_rope; c += blockDim.x) dot = fmaf(q_pe[c], k_pe[c], dot);
        dot = warp_sum(dot);
        if ((tid & 31) == 0) red[tid >> 5] = dot;
        __syncthreads();
        float sc = 0.0f;
        for (int w = 0; w < blockDim.x / 32; ++w) sc += red[w];
        sc *= scale;

        const float m_new = fmaxf(m, sc);
        const float alpha = expf(m - m_new);
        const float beta = expf(sc - m_new);
        l = l * alpha + beta;
        m = m_new;
        for (int c = tid; c < kv_lora; c += blockDim.x) o_lat[c] = o_lat[c] * alpha + beta * c_kv[c];
        __syncthreads();
    }

    const float inv_l = 1.0f / l;
    for (int c = tid; c < kv_lora; c += blockDim.x) o_lat[c] *= inv_l;
    __syncthreads();

    // 3. Project o[h, r] = W_UV[r, :] . o_lat[:]
    float* orow = out + ((size_t) t * n_heads + h) * v_dim;
    for (int r = tid; r < v_dim; r += blockDim.x) {
        orow[r] = q8_0_row_dot(w_uv + (size_t) r * q8_row_bytes, o_lat, kv_lora);
    }
}

// Fast GQA-tiled absorbed sparse MLA attention for ERNIE-5.5 shapes (kv_lora=512, qk_rope=64, qk_nope=192/128, v_dim=256/128):
// 8 warps (256 threads) = 8 query heads per block sharing 1 latent KV cache row across 4-row tiles in shared memory.
// Cuts scattered global KV cache reads by 8x and synchronization barriers by 4x.
template <int kNope, int kVdim>
__global__ void dsa_mla_attention_gqa512_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kv_cache,
                                                const uint8_t* __restrict__ kv_b_q8, const float* __restrict__ attn_sink,
                                                const int32_t* __restrict__ sel_idx, int n_heads, int sel_width,
                                                bool fp8, float* __restrict__ out) {
    constexpr int kRope = 64;
    constexpr int kLora = 512;
    constexpr int kQd = kNope + kRope;
    constexpr int kTile = 4;
    constexpr size_t kQ8RowBytes = (kLora / 32) * 34;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x * 8 + wid;
    const int t = blockIdx.y;
    const bool active = h < n_heads;

    __shared__ union {
        float q_nope[8][kNope];
        struct {
            float c_kv[kTile][kLora];
            float k_pe[kTile][kRope];
        } tile;
        float o_lat[8][kLora];
    } sm;

    const uint8_t* head_kv_b = active ? (kv_b_q8 + (size_t) h * (size_t) (kNope + kVdim) * kQ8RowBytes) : nullptr;
    const uint8_t* w_uk = head_kv_b;
    const uint8_t* w_uv = head_kv_b ? (head_kv_b + (size_t) kNope * kQ8RowBytes) : nullptr;

    float q_pe0 = 0.0f, q_pe1 = 0.0f;
    float q_lat[16];
    float o_lat[16];
    if (active) {
        const float* qrow = q + ((size_t) t * n_heads + h) * kQd;
        for (int i = lane; i < kNope; i += 32) sm.q_nope[wid][i] = qrow[i];
        q_pe0 = qrow[kNope + lane];
        q_pe1 = qrow[kNope + lane + 32];
    }
    __syncwarp();

    // 1. Absorb W_UK^T: lane owns c = lane + 32 * blk (blk = 0..15, off = lane) -> uniform block scale per warp!
    if (active) {
#pragma unroll
        for (int blk = 0; blk < 16; ++blk) {
            float acc = 0.0f;
            const uint8_t* col_base = w_uk + (size_t) blk * 34;
            for (int r = 0; r < kNope; ++r) {
                const uint8_t* b = col_base + (size_t) r * kQ8RowBytes;
                const float d = __half2float(*reinterpret_cast<const __half*>(b));
                const int8_t qv = reinterpret_cast<const int8_t*>(b + 2)[lane];
                acc = fmaf(sm.q_nope[wid][r], d * (float) qv, acc);
            }
            q_lat[blk] = acc;
            o_lat[blk] = 0.0f;
        }
    } else {
#pragma unroll
        for (int blk = 0; blk < 16; ++blk) {
            q_lat[blk] = 0.0f;
            o_lat[blk] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Online softmax over selected positions in 4-row shared-memory tiles
    const float scale = rsqrtf((float) kQd);
    float m = active ? attn_sink[h] : 0.0f;
    float l = 1.0f;
    const int32_t* sel = sel_idx + (size_t) t * sel_width;

    for (int s0 = 0; s0 < sel_width; s0 += kTile) {
        int cnt = 0;
        int32_t cells[kTile];
#pragma unroll
        for (int r = 0; r < kTile; ++r) {
            if (s0 + r < sel_width) {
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
                sm.tile.c_kv[r][tid] = __half2float(row[tid]);
                sm.tile.c_kv[r][tid + 256] = __half2float(row[tid + 256]);
                if (tid < kRope) sm.tile.k_pe[r][tid] = __half2float(row[kLora + tid]);
            } else {
                const uint8_t* row = kv_cache + cell * (size_t) kDsaFp8RowBytes;
                const float* scales = reinterpret_cast<const float*>(row + kLora);
                const uint16_t* rope_in = reinterpret_cast<const uint16_t*>(row + kLora + (kLora / 128) * 4);
                const __nv_fp8_e4m3 q0 = *reinterpret_cast<const __nv_fp8_e4m3*>(row + tid);
                const __nv_fp8_e4m3 q1 = *reinterpret_cast<const __nv_fp8_e4m3*>(row + tid + 256);
                sm.tile.c_kv[r][tid] = (float) q0 * scales[tid >> 7];
                sm.tile.c_kv[r][tid + 256] = (float) q1 * scales[(tid + 256) >> 7];
                if (tid < kRope) sm.tile.k_pe[r][tid] = __bfloat162float(__ushort_as_bfloat16(rope_in[tid]));
            }
        }
        __syncthreads();

        if (active) {
            for (int r = 0; r < cnt; ++r) {
                const float* ck = sm.tile.c_kv[r];
                const float* kp = sm.tile.k_pe[r];
                float dot = fmaf(q_pe0, kp[lane], q_pe1 * kp[lane + 32]);
#pragma unroll
                for (int blk = 0; blk < 16; ++blk) dot = fmaf(q_lat[blk], ck[lane + 32 * blk], dot);
                const float sc = warp_sum(dot) * scale;
                const float m_new = fmaxf(m, sc);
                const float alpha = expf(m - m_new);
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

    // 3. Normalize o_lat into shared memory and project o[h, r] = W_UV[h, r, :] . o_lat[:]
    if (active) {
        const float inv_l = 1.0f / l;
#pragma unroll
        for (int blk = 0; blk < 16; ++blk) sm.o_lat[wid][lane + 32 * blk] = o_lat[blk] * inv_l;
    }
    __syncwarp();
    if (active) {
        float* orow = out + ((size_t) t * n_heads + h) * kVdim;
        for (int r = lane; r < kVdim; r += 32) {
            orow[r] = q8_0_row_dot(w_uv + (size_t) r * kQ8RowBytes, sm.o_lat[wid], kLora);
        }
    }
}

// Coalesced Q8_0 -> FP16 dequantizer: 8 warps/block, 1 warp = 1 Q8_0 block (32 elements).
__global__ void dequant_q8_0_to_f16_kernel(const uint8_t* __restrict__ src, uint16_t* __restrict__ dst,
                                           int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const uint8_t* blk = src + (size_t) b * 34;
    const float d = __half2float(*reinterpret_cast<const __half*>(blk));
    const int8_t qv = reinterpret_cast<const int8_t*>(blk + 2)[lane];
    dst[b * 32 + lane] = __half_as_ushort(__float2half_rn(d * (float) qv));
}

// Pack q_nope [n_tokens, n_heads, qk_nope + qk_rope] FP32 -> head-major [n_heads, n_tokens, qk_nope] FP16.
__global__ void dsa_pack_q_nope_f16_kernel(const float* __restrict__ q, uint16_t* __restrict__ dst, int n_tokens,
                                           int n_heads, int qk_nope, int qk_rope) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    if (r >= qk_nope) return;
    const int qd = qk_nope + qk_rope;
    dst[((size_t) h * n_tokens + t) * qk_nope + r] =
        __half_as_ushort(__float2half_rn(q[((size_t) t * n_heads + h) * qd + r]));
}

// Pure pre-absorbed sparse MLA attention (kv_lora == 512, qk_rope == 64): W_UK^T and W_UV run outside via
// cuBLAS Tensor-Core batched GEMM, so this kernel does ZERO kv_b_q8 reads and uses 8-row shared-memory KV tiles.
__global__ void dsa_mla_attention_preabsorbed_gqa512_kernel(
    const float* __restrict__ q_lat_in, const float* __restrict__ q_full, const uint8_t* __restrict__ kv_cache,
    const float* __restrict__ attn_sink, const int32_t* __restrict__ sel_idx, int n_tokens, int n_heads,
    int qk_nope, int sel_width, bool fp8, uint16_t* __restrict__ o_lat_f16) {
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

    const float scale = rsqrtf((float) (qk_nope + kRope));
    float m = active ? attn_sink[h] : 0.0f;
    float l = 1.0f;
    const int32_t* sel = sel_idx + (size_t) t * sel_width;

    for (int s0 = 0; s0 < sel_width; s0 += kTile) {
        int cnt = 0;
        int32_t cells[kTile];
#pragma unroll
        for (int r = 0; r < kTile; ++r) {
            if (s0 + r < sel_width) {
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
                const float sc = warp_sum(dot) * scale;
                const float m_new = fmaxf(m, sc);
                const float alpha = expf(m - m_new);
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
        const float inv_l = 1.0f / l;
        uint16_t* dst = o_lat_f16 + ((size_t) h * n_tokens + t) * kLora;
#pragma unroll
        for (int blk = 0; blk < 16; ++blk) {
            dst[lane + 32 * blk] = __half_as_ushort(__float2half_rn(o_lat[blk] * inv_l));
        }
    }
}

}  // namespace
}  // namespace basalt::models::ernie55
