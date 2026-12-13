// src/models/ernie55/kernels/hca_split.cuh - the decode windows of hca.cu with the positions split across blocks: the
// split attention kernels (FP16, FP8 and MMA), the combine, the fused QKV RoPE commit, the post-RoPE q8 pass, and
// their entry points.
#pragma once

#include "hca_common.cuh"
#include "hca_mma512.cuh"

#include "basalt/kernels/mma_f16.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/ernie55/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace basalt::models::ernie55 {

// ---- decode windows: the positions split across blocks ---------------------------------------------------------
//
// A window of a few rows has 8 blocks a row (8 heads each) for every position: the card idles. Split s of
// kAttnSplits(rows) takes a contiguous run of the row's positions and writes each head's running max, sum and
// unnormalized output; the combine kernel merges the splits. The sink counts once (in split 0).

namespace {

__device__ __forceinline__ void attn_partial_store(float* part, int t, int h, int s, int n_heads, int n_split,
                                                   int lane, float m, float l, const float* acc) {
    float* dst = part + (((size_t) t * n_heads + h) * n_split + s) * kAttnPartFloats;
#pragma unroll
    for (int i = 0; i < 16; ++i) dst[2 + lane + 32 * i] = acc[i];
    if (lane == 0) {
        dst[0] = m;
        dst[1] = l;
    }
}

__global__ void hca_attention_split_kernel(const float* __restrict__ q, const uint8_t* __restrict__ comp_cache,
                                           const uint8_t* __restrict__ win_cache, const float* __restrict__ kv_rot,
                                           const float* __restrict__ attn_sink, const int32_t* __restrict__ pos,
                                           int n_heads, int win_size, int win_cap, int ratio, bool fp8, int n_split,
                                           float* __restrict__ part) {
    bk::pdl_wait();
    constexpr int kHeadDim = 512;
    constexpr int kTile = 4;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int h = blockIdx.x * 8 + wid;
    const int s = blockIdx.y, t = blockIdx.z;
    const bool active = h < n_heads;
    const int p = pos[t], pos0 = pos[0];
    const int win_start = p - (win_size - 1) > 0 ? p - (win_size - 1) : 0;
    const int win_n = p - win_start + 1;
    const int n_comp = (p + 1) / ratio;
    const int n_pos = n_comp + win_n;
    const int chunk = (n_pos + n_split - 1) / n_split;
    const int i0 = s * chunk, i1 = min(n_pos, i0 + chunk);
    constexpr float scale = 0.04419417382415922f;   // 1 / sqrt(512)

    __shared__ float skv[kTile][kHeadDim];
    float q_reg[16], acc[16];
    const float* qrow = q + ((size_t) t * n_heads + (active ? h : 0)) * kHeadDim;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        q_reg[i] = active ? qrow[lane + 32 * i] : 0.0f;
        acc[i] = 0.0f;
    }
    float m = s == 0 && active ? attn_sink[h] : -INFINITY;
    float l = s == 0 ? 1.0f : 0.0f;
    for (int b0 = i0; b0 < i1; b0 += kTile) {
        const int cnt = min(kTile, i1 - b0);
        for (int r = 0; r < cnt; ++r) {
            const int i = b0 + r;
            if (i < n_comp) {
                skv[r][tid] = load_hca_elem(comp_cache, (size_t) i, tid, kHeadDim, fp8);
                skv[r][tid + 256] = load_hca_elem(comp_cache, (size_t) i, tid + 256, kHeadDim, fp8);
            } else {
                const int jp = win_start + (i - n_comp);
                if (kv_rot && jp >= pos0) {
                    const float* row = kv_rot + (size_t) (jp - pos0) * kHeadDim;
                    skv[r][tid] = row[tid];
                    skv[r][tid + 256] = row[tid + 256];
                } else {
                    const size_t slot = (size_t) (jp % win_cap);
                    skv[r][tid] = load_hca_elem(win_cache, slot, tid, kHeadDim, fp8);
                    skv[r][tid + 256] = load_hca_elem(win_cache, slot, tid + 256, kHeadDim, fp8);
                }
            }
        }
        __syncthreads();
        if (active) {
            for (int r = 0; r < cnt; ++r) {
                const float* kv = skv[r];
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) dot = fmaf(q_reg[i], kv[lane + 32 * i], dot);
                const float sc = warp_sum(dot) * scale;
                const float m_new = fmaxf(m, sc);
                const float alpha = expf(m - m_new);
                const float beta = expf(sc - m_new);
                l = l * alpha + beta;
                m = m_new;
#pragma unroll
                for (int i = 0; i < 16; ++i) acc[i] = fmaf(acc[i], alpha, beta * kv[lane + 32 * i]);
            }
        }
        __syncthreads();
    }
    if (active) attn_partial_store(part, t, h, s, n_heads, n_split, lane, m, l, acc);
}

// The FP8 cache's split kernel: kTile positions a step, their rows loaded by the whole block in 16-byte pieces (a row a
// warp) into shared memory, their 8 heads' scores side by side (one max and one rescale a step), a lane's columns
// 4 lane + 128 j (j < 4) read four at a time; the positions spread evenly over the splits.
template <int kTile>
__global__ void __launch_bounds__(256) hca_attention_split_fp8_kernel(const float* __restrict__ q,
                                                                      const uint8_t* __restrict__ comp_cache,
                                                                      const uint8_t* __restrict__ win_cache,
                                                                      const float* __restrict__ kv_rot,
                                                                      const float* __restrict__ attn_sink,
                                                                      const int32_t* __restrict__ pos, int n_heads,
                                                                      int win_size, int win_cap, int ratio, int n_split,
                                                                      float* __restrict__ part) {
    bk::pdl_wait();
    constexpr int kHeadDim = 512, kNope = kHeadDim - kRopeDim;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int h = blockIdx.x * 8 + wid;
    const int s = blockIdx.y, t = blockIdx.z;
    const bool active = h < n_heads;
    const int p = pos[t], pos0 = pos[0];
    const int win_start = p - (win_size - 1) > 0 ? p - (win_size - 1) : 0;
    const int win_n = p - win_start + 1;
    const int n_comp = (p + 1) / ratio;
    const int n_pos = n_comp + win_n;
    const int chunk = (n_pos + n_split - 1) / n_split;
    const int i0 = s * chunk, i1 = min(n_pos, i0 + chunk);
    constexpr float scale = 0.04419417382415922f;   // 1 / sqrt(512)

    __shared__ __align__(16) float skv[kTile][kHeadDim];
    float4 qv[4], acc[4];
    const float4* qrow = reinterpret_cast<const float4*>(q + ((size_t) t * n_heads + (active ? h : 0)) * kHeadDim);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        qv[j] = active ? qrow[lane + 32 * j] : make_float4(0.f, 0.f, 0.f, 0.f);
        acc[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float m = s == 0 && active ? attn_sink[h] : -INFINITY;
    float l = s == 0 ? 1.0f : 0.0f;
    for (int b0 = i0; b0 < i1; b0 += kTile) {
        const int cnt = min(kTile, i1 - b0);
        for (int r = wid; r < cnt; r += 8) {   // warp wid loads row r
            const int i = b0 + r;
            const uint8_t* row = nullptr;
            const float* frow = nullptr;
            if (i < n_comp) {
                row = comp_cache + (size_t) i * kHcaFp8Stride;
            } else {
                const int jp = win_start + (i - n_comp);
                if (kv_rot && jp >= pos0) frow = kv_rot + (size_t) (jp - pos0) * kHeadDim;
                else row = win_cache + (size_t) (jp % win_cap) * kHcaFp8Stride;
            }
            float4* dst = reinterpret_cast<float4*>(skv[r]);
            if (frow) {
#pragma unroll
                for (int k = 0; k < 4; ++k) dst[lane + 32 * k] = reinterpret_cast<const float4*>(frow)[lane + 32 * k];
            } else {
                if (lane < kNope / 16) {
                    const uint4 v = *reinterpret_cast<const uint4*>(row + 16 * lane);
                    const float sc = reinterpret_cast<const float*>(row + kNope)[lane >> 2];
                    const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const __nv_fp8x4_e4m3 f = *reinterpret_cast<const __nv_fp8x4_e4m3*>(&w4[k]);
                        const float4 x = static_cast<float4>(f);
                        dst[4 * lane + k] = make_float4(x.x * sc, x.y * sc, x.z * sc, x.w * sc);
                    }
                }
                const uint32_t pr = reinterpret_cast<const uint32_t*>(row + kNope + (kNope / 64) * 4)[lane];
                reinterpret_cast<float2*>(skv[r] + kNope)[lane] =
                    make_float2(__bfloat162float(__ushort_as_bfloat16((uint16_t) (pr & 0xffffu))),
                                __bfloat162float(__ushort_as_bfloat16((uint16_t) (pr >> 16))));
            }
        }
        __syncthreads();
        if (active) {
            float sc[kTile];
#pragma unroll
            for (int r = 0; r < kTile; ++r) {
                float dot = 0.0f;
                if (r < cnt) {
                    const float4* kr = reinterpret_cast<const float4*>(skv[r]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float4 k = kr[lane + 32 * j];
                        dot = fmaf(qv[j].x, k.x, dot);
                        dot = fmaf(qv[j].y, k.y, dot);
                        dot = fmaf(qv[j].z, k.z, dot);
                        dot = fmaf(qv[j].w, k.w, dot);
                    }
                }
                sc[r] = dot;
            }
#pragma unroll
            for (int r = 0; r < kTile; ++r) sc[r] = r < cnt ? warp_sum(sc[r]) * scale : -INFINITY;
            float mx = m;
#pragma unroll
            for (int r = 0; r < kTile; ++r) mx = fmaxf(mx, sc[r]);
            const float alpha = expf(m - mx);
            float pr[kTile], ps = 0.0f;
#pragma unroll
            for (int r = 0; r < kTile; ++r) {
                pr[r] = r < cnt ? expf(sc[r] - mx) : 0.0f;
                ps += pr[r];
            }
            l = l * alpha + ps;
            m = mx;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float4 o = make_float4(acc[j].x * alpha, acc[j].y * alpha, acc[j].z * alpha, acc[j].w * alpha);
#pragma unroll
                for (int r = 0; r < kTile; ++r)
                    if (r < cnt) {
                        const float4 k = reinterpret_cast<const float4*>(skv[r])[lane + 32 * j];
                        o.x = fmaf(pr[r], k.x, o.x);
                        o.y = fmaf(pr[r], k.y, o.y);
                        o.z = fmaf(pr[r], k.z, o.z);
                        o.w = fmaf(pr[r], k.w, o.w);
                    }
                acc[j] = o;
            }
        }
        __syncthreads();
    }
    if (active) {
        float* dst = part + (((size_t) t * n_heads + h) * n_split + s) * kAttnPartFloats;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float* d = dst + 2 + 4 * lane + 128 * j;
            d[0] = acc[j].x;
            d[1] = acc[j].y;
            d[2] = acc[j].z;
            d[3] = acc[j].w;
        }
        if (lane == 0) {
            dst[0] = m;
            dst[1] = l;
        }
    }
}

// Block (h, t): head h of row t from its splits.
__global__ void attn_split_combine_kernel(const float* __restrict__ part, int n_heads, int n_split,
                                          float* __restrict__ out) {
    bk::pdl_wait();
    const int h = blockIdx.x, t = blockIdx.y;
    const float* src = part + ((size_t) t * n_heads + h) * n_split * kAttnPartFloats;
    float M = -INFINITY;
    for (int s = 0; s < n_split; ++s) M = fmaxf(M, src[(size_t) s * kAttnPartFloats]);
    float L = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        const float* ps = src + (size_t) s * kAttnPartFloats;
        if (ps[1] > 0.0f) L += ps[1] * expf(ps[0] - M);
    }
    const float inv = 1.0f / L;
    float* orow = out + ((size_t) t * n_heads + h) * 512;
    for (int c = threadIdx.x; c < 512; c += blockDim.x) {
        float o = 0.0f;
        for (int s = 0; s < n_split; ++s) {
            const float* ps = src + (size_t) s * kAttnPartFloats;
            if (ps[1] > 0.0f) o = fmaf(ps[2 + c], expf(ps[0] - M), o);
        }
        orow[c] = o * inv;
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

// Tensor-Core FP16 MMA split-KV HCA decode attention: one 256-thread block per (32-head tile, split s, token t).
// Shares each 32-key KV tile across 32 query heads (4x fewer KV loads than the 8-head scalar split kernel) and
// writes unnormalized (m, l, acc[512]) partials for attn_split_combine_kernel. CUDA-graph & PDL safe.
constexpr size_t split_mma512_smem() {
    constexpr int M = 16 * kMmaG;
    return (size_t) (M * kMmaLd + kMmaCells * kMmaLd + M * kMmaPLd) * sizeof(uint16_t)
         + (size_t) (2 * M * kMmaCells + 3 * M) * sizeof(float);
}

template <bool FP8>
__global__ void __launch_bounds__(256) hca_attention_split_mma512_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ comp_cache, const uint8_t* __restrict__ win_cache,
    const float* __restrict__ kv_rot, const float* __restrict__ attn_sink, const int32_t* __restrict__ pos,
    int n_heads, int win_size, int win_cap, int ratio, int n_split, float* __restrict__ part) {
    bk::pdl_wait();
    extern __shared__ __align__(16) unsigned char smraw[];
    constexpr int W = 512, M = 16 * kMmaG;
    uint16_t* qh = (uint16_t*) smraw;
    uint16_t* ks = qh + M * kMmaLd;
    uint16_t* ph = ks + kMmaCells * kMmaLd;
    float* sp = (float*) (ph + M * kMmaPLd);   // [2][M][32]
    float* alpha_s = sp + 2 * M * 32;
    float* l_s = alpha_s + M;
    float* m_s = l_s + M;

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int h0 = blockIdx.x * M;
    const int s = blockIdx.y;
    const int t = blockIdx.z;
    const int p = pos[t], pos0 = pos[0];
    const int n_comp = (p + 1) / ratio;
    const int win_start = p - (win_size - 1) > 0 ? p - (win_size - 1) : 0;
    const int n_pos = n_comp + (p - win_start + 1);
    const int chunk = (n_pos + n_split - 1) / n_split;
    const int i0 = s * chunk;
    const int i1 = min(n_pos, i0 + chunk);

    if (i0 >= i1) {
        if (tid < M) {
            const int gh = h0 + tid;
            if (gh < n_heads) {
                float* dst = part + (((size_t) t * n_heads + gh) * n_split + s) * kAttnPartFloats;
                dst[0] = (s == 0) ? attn_sink[gh] : -INFINITY;
                dst[1] = (s == 0) ? 1.0f : 0.0f;
            }
        }
        return;
    }

    for (int i = tid; i < M * W; i += 256) {
        const int h = i / W, e = i - h * W;
        const int gh = h0 + h;
        const float v = gh < n_heads ? q[((size_t) t * n_heads + gh) * W + e] : 0.0f;
        qh[h * kMmaLd + e] = __half_as_ushort(f32_to_h_clamped(v * kHcaScale512));
    }

    float m[2 * kMmaG], l[2 * kMmaG];
#pragma unroll
    for (int hh = 0; hh < 2 * kMmaG; ++hh) {
        const int h = w * 2 * kMmaG + hh;
        const int gh = h0 + h;
        m[hh] = (s == 0 && gh < n_heads) ? attn_sink[gh] : -INFINITY;
        l[hh] = (s == 0) ? 1.0f : 0.0f;
    }
    if (tid < M) {
        const int gh = h0 + tid;
        m_s[tid] = (s == 0 && gh < n_heads) ? attn_sink[gh] : -INFINITY;
        l_s[tid] = (s == 0) ? 1.0f : 0.0f;
    }

    float acc[8 * kMmaG][4];
#pragma unroll
    for (int j = 0; j < 8 * kMmaG; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    const int id = lane >> 3, r8 = lane & 7, rg = w % kMmaG, dq = w / kMmaG;
    const int kh = (w / kMmaG) & 1, cp = w / (2 * kMmaG);
    constexpr int kPer = kMmaCells * (W / 8) / 256;
    uint4 pre[kPer];
    auto fetch = [&](int j0) {
        const int tn = min(kMmaCells, i1 - j0);
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i = tid + k * 256, c = i / (W / 8), ch = i - c * (W / 8);
            pre[k] = make_uint4(0, 0, 0, 0);
            if (c < tn) {
                const int j = j0 + c;
                if (j < n_comp) {
                    pre[k] = fetch_row8<FP8>(comp_cache, (size_t) j, ch);
                } else {
                    const int jp = win_start + (j - n_comp);
                    if (kv_rot && jp >= pos0) pre[k] = fetch_f32_8(kv_rot + (size_t) (jp - pos0) * W, ch);
                    else pre[k] = fetch_row8<FP8>(win_cache, (size_t) (jp % win_cap), ch);
                }
            }
        }
    };

    fetch(i0);
    for (int j0 = i0; j0 < i1; j0 += kMmaCells) {
        const int tn = min(kMmaCells, i1 - j0);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i = tid + k * 256, c = i / (W / 8), ch = i - c * (W / 8);
            *reinterpret_cast<uint4*>(ks + c * kMmaLd + ch * 8) = pre[k];
        }
        __syncthreads();
        if (j0 + kMmaCells < i1) fetch(j0 + kMmaCells);

        {
            float c[kMmaG][4];
#pragma unroll
            for (int nt = 0; nt < kMmaG; ++nt) c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int kb = (kh * 16 + kk * 2) * 16;
                uint32_t b[kMmaG][4];
#pragma unroll
                for (int nt = 0; nt < kMmaG; ++nt)
                    ldsm4(b[nt], ks + ((cp * kMmaG + nt) * 8 + r8) * kMmaLd + kb + id * 8);
#pragma unroll
                for (int s2 = 0; s2 < 2; ++s2) {
                    const int kd = kb + s2 * 16;
                    uint32_t ah[4];
                    ldsm4(ah, qh + (rg * 16 + (id & 1) * 8 + r8) * kMmaLd + kd + (id >> 1) * 8);
#pragma unroll
                    for (int nt = 0; nt < kMmaG; ++nt) mma16816h(c[nt], ah, b[nt][2 * s2], b[nt][2 * s2 + 1]);
                }
            }
            const int row = rg * 16 + (lane >> 2);
#pragma unroll
            for (int nt = 0; nt < kMmaG; ++nt) {
                const int col = (cp * kMmaG + nt) * 8 + (lane & 3) * 2;
                sp[(kh * M + row) * 32 + col] = c[nt][0];
                sp[(kh * M + row) * 32 + col + 1] = c[nt][1];
                sp[(kh * M + row + 8) * 32 + col] = c[nt][2];
                sp[(kh * M + row + 8) * 32 + col + 1] = c[nt][3];
            }
        }
        __syncthreads();

#pragma unroll
        for (int hh = 0; hh < 2 * kMmaG; ++hh) {
            const int h = w * 2 * kMmaG + hh;
            const bool valid = lane < tn;
            const float sc = valid ? sp[h * 32 + lane] + sp[(M + h) * 32 + lane] : -INFINITY;
            const float mx = warp_max(sc);
            const float nm = fmaxf(m[hh], mx);
            const float alpha = (nm > -INFINITY && m[hh] > -INFINITY) ? expf(m[hh] - nm) : 0.0f;
            const float pr = (valid && nm > -INFINITY) ? expf(sc - nm) : 0.0f;
            const float sum = warp_sum(pr);
            l[hh] = l[hh] * alpha + sum;
            m[hh] = nm;
            ph[h * kMmaPLd + lane] = __half_as_ushort(__float2half_rn(pr));
            if (lane == 0) {
                alpha_s[h] = alpha;
                l_s[h] = l[hh];
                m_s[h] = m[hh];
            }
        }
        __syncthreads();

        {
            const float a0 = alpha_s[rg * 16 + (lane >> 2)], a1 = alpha_s[rg * 16 + (lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8 * kMmaG; ++j) {
                acc[j][0] *= a0; acc[j][1] *= a0;
                acc[j][2] *= a1; acc[j][3] *= a1;
            }
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                uint32_t ah[4];
                ldsm4(ah, ph + (rg * 16 + (id & 1) * 8 + r8) * kMmaPLd + s2 * 16 + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4 * kMmaG; ++jj) {
                    uint32_t b[4];
                    ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kMmaLd + dq * (W / (2 * kMmaG)) + jj * 16 + (id >> 1) * 8);
                    mma16816h(acc[2 * jj], ah, b[0], b[1]);
                    mma16816h(acc[2 * jj + 1], ah, b[2], b[3]);
                }
            }
        }
    }

    __syncthreads();
    const int row = rg * 16 + (lane >> 2);
    const int g0 = h0 + row, g1 = h0 + row + 8;
#pragma unroll
    for (int j = 0; j < 8 * kMmaG; ++j) {
        const int d = dq * (W / (2 * kMmaG)) + j * 8 + (lane & 3) * 2;
        if (g0 < n_heads) {
            float* dst = part + (((size_t) t * n_heads + g0) * n_split + s) * kAttnPartFloats;
            dst[2 + d] = acc[j][0];
            dst[2 + d + 1] = acc[j][1];
        }
        if (g1 < n_heads) {
            float* dst = part + (((size_t) t * n_heads + g1) * n_split + s) * kAttnPartFloats;
            dst[2 + d] = acc[j][2];
            dst[2 + d + 1] = acc[j][3];
        }
    }
    if (tid < M) {
        const int gh = h0 + tid;
        if (gh < n_heads) {
            float* dst = part + (((size_t) t * n_heads + gh) * n_split + s) * kAttnPartFloats;
            dst[0] = m_s[tid];
            dst[1] = l_s[tid];
        }
    }
}

static bk::mma_f16::MmaSmemCache g_split_mma_smem[2];

#endif  // __CUDA_ARCH__ >= 800

}  // namespace

void hca_attention_split_prepare(bool fp8) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    if (fp8)
        bk::mma_f16::mma_smem_ready(g_split_mma_smem[1], hca_attention_split_mma512_kernel<true>, split_mma512_smem());
    else
        bk::mma_f16::mma_smem_ready(g_split_mma_smem[0], hca_attention_split_mma512_kernel<false>, split_mma512_smem());
#else
    (void) fp8;
#endif
}

void hca_attention_split(const float* q, const uint8_t* comp_cache, const uint8_t* win_cache, const float* kv_rot,
                         const float* attn_sink, const int32_t* pos, int n_tokens, int n_heads, int win_size,
                         int ratio, bool fp8, float* out, float* part, void* stream, int win_cap) {
    if (n_tokens <= 0) return;
    const int cap = win_cap > 0 ? win_cap : win_size;
    const int ns = attn_splits(n_tokens);
    cudaStream_t st = (cudaStream_t) stream;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    bool mma_usable = false;
    {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < bk::mma_f16::MmaSmemCache::kMaxDevs) {
            auto& sc = g_split_mma_smem[fp8 ? 1 : 0];
            const int8_t cached = sc.state[dev].load(std::memory_order_acquire);
            if (cached != 0) {
                mma_usable = cached > 0;
            } else {
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
                    mma_usable = fp8 ? bk::mma_f16::mma_smem_ready(sc, hca_attention_split_mma512_kernel<true>,
                                                                   split_mma512_smem())
                                     : bk::mma_f16::mma_smem_ready(sc, hca_attention_split_mma512_kernel<false>,
                                                                   split_mma512_smem());
                }
            }
        }
    }
    if (mma_usable) {
        const dim3 grid((n_heads + 16 * kMmaG - 1) / (16 * kMmaG), ns, n_tokens);
        if (fp8)
            bk::launch_pdl(hca_attention_split_mma512_kernel<true>, grid, dim3(256), split_mma512_smem(), st, q,
                           comp_cache, win_cache, kv_rot, attn_sink, pos, n_heads, win_size, cap, ratio, ns, part);
        else
            bk::launch_pdl(hca_attention_split_mma512_kernel<false>, grid, dim3(256), split_mma512_smem(), st, q,
                           comp_cache, win_cache, kv_rot, attn_sink, pos, n_heads, win_size, cap, ratio, ns, part);
        bk::launch_pdl(attn_split_combine_kernel, dim3(n_heads, n_tokens), dim3(128), 0, st, (const float*) part,
                       n_heads, ns, out);
        return;
    }
#endif
    if (fp8)
        bk::launch_pdl(hca_attention_split_fp8_kernel<8>, dim3((n_heads + 7) / 8, ns, n_tokens), dim3(256), 0, st, q,
                       comp_cache, win_cache, kv_rot, attn_sink, pos, n_heads, win_size, cap, ratio, ns, part);
    else
        bk::launch_pdl(hca_attention_split_kernel, dim3((n_heads + 7) / 8, ns, n_tokens), dim3(256), 0, st, q,
                       comp_cache, win_cache, kv_rot, attn_sink, pos, n_heads, win_size, cap, ratio, fp8, ns, part);
    bk::launch_pdl(attn_split_combine_kernel, dim3(n_heads, n_tokens), dim3(128), 0, st, (const float*) part,
                   n_heads, ns, out);
}

namespace {

// hca_q_norm_rope_kernel on the q rows, a warp a head and 8 heads a block (blocks x < n_qb), and block (n_qb, t)
// hca_kv_norm_rope_kernel's row t, then hca_win_commit_kernel's store of it.
__global__ void __launch_bounds__(256) hca_qkv_rope_commit_kernel(float* q, const float* kv_in,
                                                                  const float* __restrict__ norm_w, const int32_t* pos,
                                                                  int n_heads, int head_dim, float rms_eps, RopeTable rt,
                                                                  float* kv_rot, int win_cap, uint8_t* win_cache,
                                                                  bool fp8, int n_qb) {
    bk::pdl_wait();
    const int t = blockIdx.y, tid = threadIdx.x;
    if ((int) blockIdx.x < n_qb) {
        const int h = blockIdx.x * 8 + (tid >> 5), pr = tid & 31;
        if (h >= n_heads) return;
        float* head_ptr = q + ((size_t) t * n_heads + h) * head_dim;
        hca_q_norm_rope_warp(head_ptr, head_dim, (float) pos[t], rms_eps, rt, pr);
        return;
    }
    extern __shared__ float sh[];   // [head_dim + 16]
    float* red = sh + head_dim;
    const float* src = kv_in + (size_t) t * head_dim;
    float ss = 0.0f;
    for (int c = tid; c < head_dim; c += blockDim.x) {
        const float v = src[c];
        sh[c] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < blockDim.x / 32; ++w) tot += red[w];
    const float inv = rsqrtf(tot / (float) head_dim + rms_eps);
    __syncthreads();
    for (int c = tid; c < head_dim; c += blockDim.x) sh[c] = sh[c] * inv * norm_w[c];
    __syncthreads();
    if (tid < kRopePairs) {
        const int idx = head_dim - kRopeDim + 2 * tid;
        float x0 = sh[idx], x1 = sh[idx + 1];
        rotate_pair(x0, x1, (float) pos[t], rt.step[tid], rt.mscale, false);
        sh[idx] = x0;
        sh[idx + 1] = x1;
    }
    __syncthreads();
    float* dst = kv_rot + (size_t) t * head_dim;
    for (int c = tid; c < head_dim; c += blockDim.x) dst[c] = sh[c];
    store_hca_row(win_cache, (size_t) (pos[t] % win_cap), sh, head_dim, fp8, red);
}

// native_mmvq.cu is built with --use_fast_math: its divisions are div.approx.ftz (gdn_window.cu's emulation)
__device__ __forceinline__ float div_approx_ftz(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ int8_t q8_quant_fm(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(div_approx_ftz(xi, d));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

struct Q81 {   // native_mmvq's q8_1 block
    half2 ds;
    int8_t qs[32];
};

// vha_postmix_kernel's block (128 columns of head h, row t), the inverse rotation of hca_rope_kernel on the last 64
// columns (a pair's two lanes each compute it), then native_quantize_q8_1 of the value at its place in the groups'
// layout ([G][T][heads_per_group * head_dim]).
__global__ void __launch_bounds__(128) hca_post_rope_q8_kernel(const float* in, const float* __restrict__ mix,
                                                               const int32_t* pos, int n_heads, int head_dim, int hpg,
                                                               int n_tokens, RopeTable rt, Q81* y) {
    bk::pdl_wait();
    const int d = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y, t = blockIdx.z, lane = threadIdx.x & 31;
    const float* base = in + (size_t) t * n_heads * head_dim + d;
    const float* mrow = mix + (size_t) h * n_heads;
    float acc = 0.0f;
    for (int g = 0; g < n_heads; ++g) acc = fmaf(mrow[g], base[(size_t) g * head_dim], acc);
    const int r0 = head_dim - kRopeDim;
    if ((int) (blockIdx.x * blockDim.x + blockDim.x) > r0) {   // the block holds rotated columns (whole warps)
        const float other = __shfl_xor_sync(0xffffffffu, acc, 1);
        if (d >= r0) {
            float x0 = (lane & 1) ? other : acc, x1 = (lane & 1) ? acc : other;
            rotate_pair(x0, x1, (float) pos[t], rt.step[(d - r0) >> 1], rt.mscale, true);
            acc = (lane & 1) ? x1 : x0;
        }
    }
    const int g = h / hpg, gin = hpg * head_dim;
    const size_t e = ((size_t) g * n_tokens + t) * gin + (size_t) (h % hpg) * head_dim + d;
    const float amax = warp_max(fabsf(acc));
    const float sum = warp_sum(acc);
    const float dq = bk::q8_1_finite(div_approx_ftz(amax, 127.0f));
    y[e / 32].qs[e % 32] = q8_quant_fm(acc, dq, amax);
    if ((e & 31) == 0) y[e / 32].ds = bk::q8_1_ds(dq, sum);
}

}  // namespace

void hca_qkv_rope_commit(float* q, const float* kv_in, const float* kv_norm_w, const int32_t* pos, int n_tokens,
                         int n_heads, int head_dim, float rms_eps, const RopeTable& rt, float* kv_rot, int win_cap,
                         uint8_t* win_cache, bool fp8, void* stream) {
    if (n_tokens <= 0) return;
    if (n_tokens > win_cap) throw std::invalid_argument("ernie55 hca_qkv_rope_commit: rows");
    const int n_qb = (n_heads + 7) / 8;
    const size_t smem = (size_t) (head_dim + 16) * sizeof(float);
    bk::launch_pdl(hca_qkv_rope_commit_kernel, dim3(n_qb + 1, n_tokens), dim3(256), smem, (cudaStream_t) stream, q, kv_in,
                   kv_norm_w, pos, n_heads, head_dim, rms_eps, rt, kv_rot, win_cap, win_cache, fp8, n_qb);
}

void hca_post_rope_q8(const float* in, const float* mix, const int32_t* pos, int n_tokens, int n_heads, int head_dim,
                      int heads_per_group, const RopeTable& rt, void* xq, void* stream) {
    if (n_tokens <= 0) return;
    if (head_dim % 128 || n_heads % heads_per_group) throw std::invalid_argument("ernie55 hca_post_rope_q8: geometry");
    bk::launch_pdl(hca_post_rope_q8_kernel, dim3(head_dim / 128, n_heads, n_tokens), dim3(128), 0, (cudaStream_t) stream, in,
                   mix, pos, n_heads, head_dim, heads_per_group, n_tokens, rt, (Q81*) xq);
}

}  // namespace basalt::models::ernie55
