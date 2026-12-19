// src/models/ernie55/kernels/mla_dsa_split.cuh - the decode windows of mla_dsa.cu with the selected positions split
// across blocks: absorb, the split attention (FP16 and FP8), the combine, the multi-row reduce and the UV product,
// and the entry point.
#pragma once

#include "mla_dsa_common.cuh"
#include "mla_dsa_attention.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/models/ernie55/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace basalt::models::ernie55 {

// ---- decode windows: the selected positions split across blocks (see hca_attention_split) ---------------------

namespace {

// Block (h, t): q_lat = W_UK^T q_nope of head h, two columns a thread, the rows in order (the sums of
// dsa_mla_attention_gqa512_kernel's step 1).
template <int kNope, int kVdim>
__global__ void __launch_bounds__(256) dsa_absorb_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kv_b_q8,
                                                         int n_heads, float* __restrict__ q_lat) {
    constexpr int kRope = 64, kLora = 512, kQd = kNope + kRope;
    constexpr size_t kQ8RowBytes = (kLora / 32) * 34;
    const int h = blockIdx.x, t = blockIdx.y;
    __shared__ float q_nope[kNope];
    const float* qrow = q + ((size_t) t * n_heads + h) * kQd;
    for (int i = threadIdx.x; i < kNope; i += blockDim.x) q_nope[i] = qrow[i];
    __syncthreads();
    const uint8_t* w_uk = kv_b_q8 + (size_t) h * (size_t) (kNope + kVdim) * kQ8RowBytes;
    float* dst = q_lat + ((size_t) t * n_heads + h) * kLora;
    for (int c = threadIdx.x; c < kLora; c += blockDim.x) {
        const uint8_t* col = w_uk + (size_t) (c >> 5) * 34;
        const int lane = c & 31;
        float acc = 0.0f;
        for (int r = 0; r < kNope; ++r) {
            const uint8_t* b = col + (size_t) r * kQ8RowBytes;
            const float d = __half2float(*reinterpret_cast<const __half*>(b));
            const int8_t qv = reinterpret_cast<const int8_t*>(b + 2)[lane];
            acc = fmaf(q_nope[r], d * (float) qv, acc);
        }
        dst[c] = acc;
    }
}

template <int kNope>
__global__ void dsa_attention_split_kernel(const float* __restrict__ q, const float* __restrict__ q_lat,
                                           const uint8_t* __restrict__ kv_cache, const float* __restrict__ attn_sink,
                                           const int32_t* __restrict__ sel_idx, int n_heads, int sel_width, bool fp8,
                                           int n_split, float* __restrict__ part) {
    constexpr int kRope = 64, kLora = 512, kQd = kNope + kRope, kTile = 4;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int h = blockIdx.x * 8 + wid;
    const int s = blockIdx.y, t = blockIdx.z;
    const bool active = h < n_heads;
    __shared__ float c_kv[kTile][kLora];
    __shared__ float k_pe[kTile][kRope];
    float ql[16], o[16];
    const float* qlr = q_lat + ((size_t) t * n_heads + (active ? h : 0)) * kLora;
#pragma unroll
    for (int blk = 0; blk < 16; ++blk) {
        ql[blk] = active ? qlr[lane + 32 * blk] : 0.0f;
        o[blk] = 0.0f;
    }
    const float* qrow = q + ((size_t) t * n_heads + (active ? h : 0)) * kQd;
    const float q_pe0 = active ? qrow[kNope + lane] : 0.0f, q_pe1 = active ? qrow[kNope + lane + 32] : 0.0f;
    const float scale = rsqrtf((float) kQd);
    float m = s == 0 && active ? attn_sink[h] : -INFINITY;
    float l = s == 0 ? 1.0f : 0.0f;
    const int32_t* sel = sel_idx + (size_t) t * sel_width;
    const int chunk = (sel_width + n_split - 1) / n_split;
    const int i0 = s * chunk, i1 = min(sel_width, i0 + chunk);
    for (int s0 = i0; s0 < i1; s0 += kTile) {
        int cnt = 0;
        int32_t cells[kTile];
#pragma unroll
        for (int r = 0; r < kTile; ++r) {
            if (s0 + r < i1) {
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
                c_kv[r][tid] = __half2float(row[tid]);
                c_kv[r][tid + 256] = __half2float(row[tid + 256]);
                if (tid < kRope) k_pe[r][tid] = __half2float(row[kLora + tid]);
            } else {
                const uint8_t* row = kv_cache + cell * (size_t) kDsaFp8RowBytes;
                const float* scales = reinterpret_cast<const float*>(row + kLora);
                const uint16_t* rope_in = reinterpret_cast<const uint16_t*>(row + kLora + (kLora / 128) * 4);
                const __nv_fp8_e4m3 q0 = *reinterpret_cast<const __nv_fp8_e4m3*>(row + tid);
                const __nv_fp8_e4m3 q1 = *reinterpret_cast<const __nv_fp8_e4m3*>(row + tid + 256);
                c_kv[r][tid] = (float) q0 * scales[tid >> 7];
                c_kv[r][tid + 256] = (float) q1 * scales[(tid + 256) >> 7];
                if (tid < kRope) k_pe[r][tid] = __bfloat162float(__ushort_as_bfloat16(rope_in[tid]));
            }
        }
        __syncthreads();
        if (active) {
            for (int r = 0; r < cnt; ++r) {
                const float* ck = c_kv[r];
                const float* kp = k_pe[r];
                float dot = fmaf(q_pe0, kp[lane], q_pe1 * kp[lane + 32]);
#pragma unroll
                for (int blk = 0; blk < 16; ++blk) dot = fmaf(ql[blk], ck[lane + 32 * blk], dot);
                const float sc = warp_sum(dot) * scale;
                const float m_new = fmaxf(m, sc);
                const float alpha = expf(m - m_new);
                const float beta = expf(sc - m_new);
                l = l * alpha + beta;
                m = m_new;
#pragma unroll
                for (int blk = 0; blk < 16; ++blk) o[blk] = fmaf(o[blk], alpha, beta * ck[lane + 32 * blk]);
            }
        }
        __syncthreads();
        if (cnt < kTile) break;
    }
    if (active) {
        float* dst = part + (((size_t) t * n_heads + h) * n_split + s) * kAttnPartFloats;
#pragma unroll
        for (int blk = 0; blk < 16; ++blk) dst[2 + lane + 32 * blk] = o[blk];
        if (lane == 0) {
            dst[0] = m;
            dst[1] = l;
        }
    }
}

// The FP8 cache's split kernel: kTile selected positions a step, their rows loaded by the whole block in 16-byte
// pieces (a row a warp) into shared memory, their 8 heads' scores side by side (one max and one rescale a step), a
// lane's latent columns 4 lane + 128 j (j < 4) read four at a time; the valid positions (the first
// min(pos + 1, sel_width): the selection is packed) spread evenly over the splits.
template <int kNope, int kTile>
__global__ void __launch_bounds__(256) dsa_attention_split_fp8_kernel(const float* __restrict__ q,
                                                                      const float* __restrict__ q_lat,
                                                                      const uint8_t* __restrict__ kv_cache,
                                                                      const float* __restrict__ attn_sink,
                                                                      const int32_t* __restrict__ sel_idx,
                                                                      const int32_t* __restrict__ pos, int n_heads,
                                                                      int sel_width, int n_split,
                                                                      float* __restrict__ part) {
    constexpr int kRope = 64, kLora = 512, kQd = kNope + kRope;
    bk::pdl_wait();
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int h = blockIdx.x * 8 + wid;
    const int s = blockIdx.y, t = blockIdx.z;
    const bool active = h < n_heads;
    __shared__ __align__(16) float c_kv[kTile][kLora];
    __shared__ __align__(16) float k_pe[kTile][kRope];
    __shared__ int ok[kTile];
    float4 qv[4], o[4];
    const float4* qlr = reinterpret_cast<const float4*>(q_lat + ((size_t) t * n_heads + (active ? h : 0)) * kLora);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        qv[j] = active ? qlr[lane + 32 * j] : make_float4(0.f, 0.f, 0.f, 0.f);
        o[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const float* qrow = q + ((size_t) t * n_heads + (active ? h : 0)) * kQd;
    const float q_pe0 = active ? qrow[kNope + 2 * lane] : 0.0f, q_pe1 = active ? qrow[kNope + 2 * lane + 1] : 0.0f;
    const float scale = rsqrtf((float) kQd);
    float m = s == 0 && active ? attn_sink[h] : -INFINITY;
    float l = s == 0 ? 1.0f : 0.0f;
    const int32_t* sel = sel_idx + (size_t) t * sel_width;
    const int n_valid = min(pos[t] + 1, sel_width);
    const int chunk = (n_valid + n_split - 1) / n_split;
    const int i0 = s * chunk, i1 = min(n_valid, i0 + chunk);
    for (int s0 = i0; s0 < i1; s0 += kTile) {
        const int cnt = min(kTile, i1 - s0);
        for (int r = wid; r < kTile; r += 8) {   // warp wid loads row r
            const int32_t c = r < cnt ? sel[s0 + r] : -1;
            if (lane == 0) ok[r] = c >= 0;
            if (c < 0) continue;
            const uint8_t* row = kv_cache + (size_t) c * kDsaFp8RowBytes;
            const uint4 v = *reinterpret_cast<const uint4*>(row + 16 * lane);
            const float sc = reinterpret_cast<const float*>(row + kLora)[lane >> 3];
            const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
            float4* dst = reinterpret_cast<float4*>(c_kv[r]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const __nv_fp8x4_e4m3 f = *reinterpret_cast<const __nv_fp8x4_e4m3*>(&w4[k]);
                const float4 x = static_cast<float4>(f);
                dst[4 * lane + k] = make_float4(x.x * sc, x.y * sc, x.z * sc, x.w * sc);
            }
            const uint32_t pr = reinterpret_cast<const uint32_t*>(row + kLora + (kLora / 128) * 4)[lane];
            reinterpret_cast<float2*>(k_pe[r])[lane] = make_float2(__bfloat162float(__ushort_as_bfloat16((uint16_t) (pr & 0xffffu))),
                                                                   __bfloat162float(__ushort_as_bfloat16((uint16_t) (pr >> 16))));
        }
        __syncthreads();
        if (active) {
            float sc[kTile];
#pragma unroll
            for (int r = 0; r < kTile; ++r) {
                const float2 kp = reinterpret_cast<const float2*>(k_pe[r])[lane];
                float dot = fmaf(q_pe0, kp.x, q_pe1 * kp.y);
                const float4* kr = reinterpret_cast<const float4*>(c_kv[r]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 k = kr[lane + 32 * j];
                    dot = fmaf(qv[j].x, k.x, dot);
                    dot = fmaf(qv[j].y, k.y, dot);
                    dot = fmaf(qv[j].z, k.z, dot);
                    dot = fmaf(qv[j].w, k.w, dot);
                }
                sc[r] = dot;
            }
#pragma unroll
            for (int r = 0; r < kTile; ++r) sc[r] = ok[r] ? warp_sum(sc[r]) * scale : -INFINITY;
            float mx = m;
#pragma unroll
            for (int r = 0; r < kTile; ++r) mx = fmaxf(mx, sc[r]);
            if (mx > -INFINITY) {
                const float alpha = expf(m - mx);
                float pr[kTile], ps = 0.0f;
#pragma unroll
                for (int r = 0; r < kTile; ++r) {
                    pr[r] = ok[r] ? expf(sc[r] - mx) : 0.0f;
                    ps += pr[r];
                }
                l = l * alpha + ps;
                m = mx;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float4 a = make_float4(o[j].x * alpha, o[j].y * alpha, o[j].z * alpha, o[j].w * alpha);
#pragma unroll
                    for (int r = 0; r < kTile; ++r)
                        if (ok[r]) {
                            const float4 k = reinterpret_cast<const float4*>(c_kv[r])[lane + 32 * j];
                            a.x = fmaf(pr[r], k.x, a.x);
                            a.y = fmaf(pr[r], k.y, a.y);
                            a.z = fmaf(pr[r], k.z, a.z);
                            a.w = fmaf(pr[r], k.w, a.w);
                        }
                    o[j] = a;
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        float* dst = part + (((size_t) t * n_heads + h) * n_split + s) * kAttnPartFloats;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float* d = dst + 2 + 4 * lane + 128 * j;
            d[0] = o[j].x;
            d[1] = o[j].y;
            d[2] = o[j].z;
            d[3] = o[j].w;
        }
        if (lane == 0) {
            dst[0] = m;
            dst[1] = l;
        }
    }
}

// Block (h, t), 128 threads: q_lat = W_UK^T q_nope of head h, four adjacent columns a thread (one Q8_0 block's bytes),
// each column's sum over the rows in order (dsa_absorb_kernel's bits).
template <int kNope, int kVdim>
__global__ void __launch_bounds__(128) dsa_absorb4_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kv_b_q8,
                                                          int n_heads, float* __restrict__ q_lat) {
    constexpr int kRope = 64, kLora = 512, kQd = kNope + kRope;
    constexpr size_t kQ8RowBytes = (kLora / 32) * 34;
    const int h = blockIdx.x, t = blockIdx.y;
    __shared__ float q_nope[kNope];
    const float* qrow = q + ((size_t) t * n_heads + h) * kQd;
    for (int i = threadIdx.x; i < kNope; i += blockDim.x) q_nope[i] = qrow[i];
    __syncthreads();
    const int c0 = 4 * threadIdx.x;
    const uint8_t* col = kv_b_q8 + (size_t) h * (size_t) (kNope + kVdim) * kQ8RowBytes + (size_t) (c0 >> 5) * 34;
    const int off = c0 & 31;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 8
    for (int r = 0; r < kNope; ++r) {
        const uint8_t* b = col + (size_t) r * kQ8RowBytes;
        const float d = __half2float(*reinterpret_cast<const __half*>(b));
        const uint16_t* w = reinterpret_cast<const uint16_t*>(b + 2 + off);
        const uint16_t lo = w[0], hi = w[1];
        const float qn = q_nope[r];
        a0 = fmaf(qn, d * (float) (int8_t) (lo & 0xff), a0);
        a1 = fmaf(qn, d * (float) (int8_t) (lo >> 8), a1);
        a2 = fmaf(qn, d * (float) (int8_t) (hi & 0xff), a2);
        a3 = fmaf(qn, d * (float) (int8_t) (hi >> 8), a3);
    }
    float* dst = q_lat + ((size_t) t * n_heads + h) * kLora + c0;
    dst[0] = a0;
    dst[1] = a1;
    dst[2] = a2;
    dst[3] = a3;
}

// Block (h, s): o_lat of head h from its splits, then o = W_UV o_lat (a row per thread).
template <int kNope, int kVdim>
__global__ void dsa_split_combine_kernel(const float* __restrict__ part, const uint8_t* __restrict__ kv_b_q8,
                                         int n_heads, int n_split, float* __restrict__ out) {
    constexpr int kLora = 512;
    constexpr size_t kQ8RowBytes = (kLora / 32) * 34;
    const int h = blockIdx.x, t = blockIdx.y;
    __shared__ float o_lat[kLora];
    const float* src = part + ((size_t) t * n_heads + h) * n_split * kAttnPartFloats;
    float M = -INFINITY;
    for (int s = 0; s < n_split; ++s) M = fmaxf(M, src[(size_t) s * kAttnPartFloats]);
    float L = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        const float* ps = src + (size_t) s * kAttnPartFloats;
        if (ps[1] > 0.0f) L += ps[1] * expf(ps[0] - M);
    }
    const float inv = 1.0f / L;
    for (int c = threadIdx.x; c < kLora; c += blockDim.x) {
        float o = 0.0f;
        for (int s = 0; s < n_split; ++s) {
            const float* ps = src + (size_t) s * kAttnPartFloats;
            if (ps[1] > 0.0f) o = fmaf(ps[2 + c], expf(ps[0] - M), o);
        }
        o_lat[c] = o * inv;
    }
    __syncthreads();
    const uint8_t* w_uv = kv_b_q8 + (size_t) h * (size_t) (kNope + kVdim) * kQ8RowBytes + (size_t) kNope * kQ8RowBytes;
    float* orow = out + ((size_t) t * n_heads + h) * kVdim;
    for (int r = threadIdx.x; r < kVdim; r += blockDim.x) orow[r] = q8_0_row_dot(w_uv + (size_t) r * kQ8RowBytes, o_lat, kLora);
}

// ---- the FP8 decode window (n_tokens <= 8): W_UK and W_UV read once for the whole window ----------------------
//
// dsa_absorb4_kernel and dsa_split_combine_kernel launch one block per (head, token), so a T-token window re-read
// kv_b_q8 (15.6 MB a layer) T times with per-column strided byte loads. These two kernels read it ONCE with 16-byte
// __ldcs loads staged into shared memory and carry one accumulator per token in registers. Every column's and every
// row's sum keeps dsa_absorb4_kernel's / q8_0_row_dot's exact FP32 layout (the row-ordered fmaf(q_nope, d * q8, acc)
// and the k-ordered per-Q8_0-block sums accumulated in order), so the results are the same bits, not merely within
// the parity tolerance; nothing is quantized.

// Block (h, s): q_lat of head h, columns 256s..256s+255, for ALL tokens. One column a thread, the eight Q8_0 blocks
// of a row the block covers (272 bytes) staged eight rows at a time.
template <int kNope, int kVdim>
__global__ void __launch_bounds__(256) dsa_absorb_multi_kernel(const float* __restrict__ q,
                                                               const uint8_t* __restrict__ kv_b_q8, int n_heads,
                                                               int n_tokens, float* __restrict__ q_lat) {
    constexpr int kRope = 64, kLora = 512, kQd = kNope + kRope;
    constexpr size_t kQ8RowBytes = (kLora / 32) * 34;   // 544 a row
    constexpr int kSlice = 8 * 34;                      // 272: the block's Q8_0 bytes of a row (17 uint4)
    constexpr int kTile = 8;                            // rows a pass: 2176 B = 136 uint4
    const int h = blockIdx.x, s = blockIdx.y;
    const int tid = threadIdx.x;
    bk::pdl_wait();
    __shared__ float q_nope[8][kNope];
    __shared__ __align__(16) uint8_t tile[kTile][kSlice];
    for (int t = 0; t < n_tokens; ++t) {
        const float* qrow = q + ((size_t) t * n_heads + h) * kQd;
        for (int i = tid; i < kNope; i += blockDim.x) q_nope[t][i] = qrow[i];
    }
    const uint8_t* w_uk = kv_b_q8 + (size_t) h * (size_t) (kNope + kVdim) * kQ8RowBytes + (size_t) s * kSlice;
    const int lb = tid >> 5, lc = tid & 31;   // the thread's Q8_0 block in the slice and its column in it
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int r0 = 0; r0 < kNope; r0 += kTile) {
        uint4* dst = reinterpret_cast<uint4*>(&tile[0][0]);
        for (int i = tid; i < kTile * (kSlice / 16); i += blockDim.x) {
            const int rr = i / (kSlice / 16);
            dst[i] = __ldcs(reinterpret_cast<const uint4*>(w_uk + (size_t) (r0 + rr) * kQ8RowBytes) + (i - rr * (kSlice / 16)));
        }
        __syncthreads();
        for (int rr = 0; rr < kTile; ++rr) {
            const uint8_t* b = &tile[rr][lb * 34];
            const float d = __half2float(*reinterpret_cast<const __half*>(b));
            const float w = d * (float) reinterpret_cast<const int8_t*>(b + 2)[lc];
            const int r = r0 + rr;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t >= n_tokens) break;
                acc[t] = fmaf(q_nope[t][r], w, acc[t]);
            }
        }
        __syncthreads();
    }
    for (int t = 0; t < n_tokens; ++t)
        q_lat[((size_t) t * n_heads + h) * kLora + 256 * s + tid] = acc[t];
}

// Block (h, t): o_lat of head h from its splits (dsa_split_combine_kernel's first half, the same bits), written to
// the window's o_lat buffer (callers pass the dead q_lat: it holds n_tokens <= 8 x n_heads x 512 floats).
__global__ void dsa_split_reduce_kernel(const float* __restrict__ part, int n_heads, int n_split,
                                        float* __restrict__ o_lat) {
    constexpr int kLora = 512;
    const int h = blockIdx.x, t = blockIdx.y;
    bk::pdl_wait();
    const float* src = part + ((size_t) t * n_heads + h) * n_split * kAttnPartFloats;
    float M = -INFINITY;
    for (int s = 0; s < n_split; ++s) M = fmaxf(M, src[(size_t) s * kAttnPartFloats]);
    float L = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        const float* ps = src + (size_t) s * kAttnPartFloats;
        if (ps[1] > 0.0f) L += ps[1] * expf(ps[0] - M);
    }
    const float inv = 1.0f / L;
    float* dst = o_lat + ((size_t) t * n_heads + h) * kLora;
    for (int c = threadIdx.x; c < kLora; c += blockDim.x) {
        float o = 0.0f;
        for (int s = 0; s < n_split; ++s) {
            const float* ps = src + (size_t) s * kAttnPartFloats;
            if (ps[1] > 0.0f) o = fmaf(ps[2 + c], expf(ps[0] - M), o);
        }
        dst[c] = o * inv;
    }
}

// Block (h, tile): o = W_UV o_lat for rows tile*16..tile*16+15 of head h and ALL tokens, the W_UV rows (16 x 544 B,
// contiguous) and the tokens' o_lat rows staged in shared memory. A warp takes two rows (a half-warp each): its 16
// lanes one Q8_0 block each, its lane 0 the row's 16 block sums in order (q8_0_row_dot's bits).
template <int kNope, int kVdim>
__global__ void __launch_bounds__(256) dsa_uv_multi_kernel(const float* __restrict__ o_lat,
                                                           const uint8_t* __restrict__ kv_b_q8, int n_heads,
                                                           int n_tokens, float* __restrict__ out) {
    constexpr int kLora = 512;
    constexpr size_t kQ8RowBytes = (kLora / 32) * 34;
    constexpr int kRows = 16;   // 16 * 544 = 8704 B
    const int h = blockIdx.x, r0 = blockIdx.y * kRows;
    const int tid = threadIdx.x;
    bk::pdl_wait();
    __shared__ __align__(16) uint8_t wt[kRows][kQ8RowBytes];
    __shared__ float xt[8][kLora / 32][33];   // o_lat[t][32b + k] (padded: the lanes' b-stride stays bank-free)
    const uint8_t* w_uv = kv_b_q8 + ((size_t) h * (size_t) (kNope + kVdim) + kNope + (size_t) r0) * kQ8RowBytes;
    uint4* dst = reinterpret_cast<uint4*>(&wt[0][0]);
    for (int i = tid; i < kRows * (int) (kQ8RowBytes / 16); i += blockDim.x)
        dst[i] = __ldcs(reinterpret_cast<const uint4*>(w_uv) + i);
    for (int t = 0; t < n_tokens; ++t) {
        const float* src = o_lat + ((size_t) t * n_heads + h) * kLora;
        for (int c = tid; c < kLora; c += blockDim.x) xt[t][c >> 5][c & 31] = src[c];
    }
    __syncthreads();
    const int wid = tid >> 5, lane = tid & 31;
    const int row = 2 * wid + (lane >> 4);   // warp wid: rows 2wid (lanes 0..15) and 2wid+1 (lanes 16..31)
    const int b = lane & 15;
    const uint8_t* blk = &wt[row][b * 34];
    const float d = __half2float(*reinterpret_cast<const __half*>(blk));
    const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
    float s[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        s[t] = 0.0f;
        if (t >= n_tokens) break;
#pragma unroll
        for (int k = 0; k < 32; ++k) s[t] = fmaf((float) q[k], xt[t][b][k], s[t]);
    }
    const int base = lane & 16;   // the half-warp's lane 0, which writes the row
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= n_tokens) break;
        float acc = 0.0f;
#pragma unroll
        for (int bb = 0; bb < 16; ++bb)
            acc = fmaf(__shfl_sync(0xffffffffu, d, base | bb), __shfl_sync(0xffffffffu, s[t], base | bb), acc);
        if (lane == base) out[((size_t) t * n_heads + h) * kVdim + r0 + row] = acc;
    }
}

}  // namespace

bool dsa_mla_attention_split(const float* q, const uint8_t* kv_cache, const void* kv_b_q8, const float* attn_sink,
                             const int32_t* sel_idx, const int32_t* pos, int n_tokens, int n_heads, int qk_nope,
                             int qk_rope, int kv_lora, int v_dim, int sel_width, bool fp8, float* out, float* part,
                             float* q_lat, void* stream) {
    if (n_tokens <= 0) return true;
    if (kv_lora != 512 || qk_rope != 64 || qk_nope != 192 || v_dim != 256) return false;
    cudaStream_t st = (cudaStream_t) stream;
    const uint8_t* w = (const uint8_t*) kv_b_q8;
    if (!fp8 || !pos) {
        const int ns = attn_splits(n_tokens);
        dsa_absorb_kernel<192, 256><<<dim3(n_heads, n_tokens), 256, 0, st>>>(q, w, n_heads, q_lat);
        dsa_attention_split_kernel<192><<<dim3((n_heads + 7) / 8, ns, n_tokens), 256, 0, st>>>(
            q, q_lat, kv_cache, attn_sink, sel_idx, n_heads, sel_width, fp8, ns, part);
        dsa_split_combine_kernel<192, 256><<<dim3(n_heads, n_tokens), 256, 0, st>>>(part, w, n_heads, ns, out);
        return true;
    }
    const int ns = kAttnSplitSlots / n_tokens;   // the part buffer holds kAttnSplitSlots rows x splits
    if (n_tokens <= 8) {   // the window reads kv_b_q8 once: absorb and W_UV run over all T tokens, and o_lat reuses
                           // the q_lat buffer, dead once the attention kernel is done (8 x n_heads x 512 floats)
        bk::launch_pdl(dsa_absorb_multi_kernel<192, 256>, dim3(n_heads, 2), dim3(256), 0, st, q, w, n_heads, n_tokens,
                       q_lat);
        bk::launch_pdl(dsa_attention_split_fp8_kernel<192, 4>, dim3((n_heads + 7) / 8, ns, n_tokens), dim3(256), 0, st,
                       q, q_lat, kv_cache, attn_sink, sel_idx, pos, n_heads, sel_width, ns, part);
        bk::launch_pdl(dsa_split_reduce_kernel, dim3(n_heads, n_tokens), dim3(256), 0, st, part, n_heads, ns, q_lat);
        bk::launch_pdl(dsa_uv_multi_kernel<192, 256>, dim3(n_heads, 256 / 16), dim3(256), 0, st, q_lat, w, n_heads,
                       n_tokens, out);
        return true;
    }
    dsa_absorb4_kernel<192, 256><<<dim3(n_heads, n_tokens), 128, 0, st>>>(q, w, n_heads, q_lat);
    dsa_attention_split_fp8_kernel<192, 4><<<dim3((n_heads + 7) / 8, ns, n_tokens), 256, 0, st>>>(
        q, q_lat, kv_cache, attn_sink, sel_idx, pos, n_heads, sel_width, ns, part);
    dsa_split_combine_kernel<192, 256><<<dim3(n_heads, n_tokens), 256, 0, st>>>(part, w, n_heads, ns, out);
    return true;
}

}  // namespace basalt::models::ernie55
