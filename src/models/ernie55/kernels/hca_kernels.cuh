// src/models/ernie55/kernels/hca_kernels.cuh - the HCA kernels of hca.cu: Q and KV norm + RoPE, the window ring
// commit and store, the 128:1 compressor, and the per-token attention kernels.
#pragma once

#include "hca_common.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace basalt::models::ernie55 {
namespace {

__global__ void hca_q_norm_rope_kernel(float* __restrict__ q, const int32_t* __restrict__ pos, int n_heads,
                                       int head_dim, float rms_eps, RopeTable rt) {
    const int lane = threadIdx.x;   // 0..31
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (lane >= kRopePairs) return;
    float* head_ptr = q + ((size_t) t * n_heads + h) * head_dim;
    hca_q_norm_rope_warp(head_ptr, head_dim, (float) pos[t], rms_eps, rt, lane);
}

__global__ void hca_inv_rope_kernel(float* __restrict__ x, const int32_t* __restrict__ pos, int n_heads, int head_dim,
                                    RopeTable rt) {
    const int pr = threadIdx.x;   // 0..31
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (pr >= kRopePairs) return;
    float* base = x + ((size_t) t * n_heads + h) * head_dim + (head_dim - kRopeDim) + 2 * pr;
    float x0 = base[0], x1 = base[1];
    rotate_pair(x0, x1, (float) pos[t], rt.step[pr], rt.mscale, true);
    base[0] = x0;
    base[1] = x1;
}

__global__ void hca_kv_norm_rope_kernel(const float* __restrict__ kv_in, const float* __restrict__ norm_w,
                                        const int32_t* __restrict__ pos, int head_dim, float rms_eps, RopeTable rt,
                                        float* __restrict__ kv_rot) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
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
}

__global__ void hca_win_commit_kernel(const float* __restrict__ kv_rot, const int32_t* __restrict__ pos, int start_t,
                                      int head_dim, int win_cap, uint8_t* __restrict__ win_cache, bool fp8) {
    const int t = start_t + blockIdx.x;
    const int tid = threadIdx.x;
    extern __shared__ float sh[];   // [head_dim + 16]
    float* red = sh + head_dim;
    const float* src = kv_rot + (size_t) t * head_dim;
    for (int c = tid; c < head_dim; c += blockDim.x) sh[c] = src[c];
    __syncthreads();
    const int slot = pos[t] % win_cap;
    store_hca_row(win_cache, (size_t) slot, sh, head_dim, fp8, red);
}

__global__ void hca_kv_store_kernel(const float* __restrict__ kv_in, const float* __restrict__ norm_w,
                                    const int32_t* __restrict__ pos, int start_t, int head_dim, int win_size,
                                    float rms_eps, RopeTable rt, uint8_t* __restrict__ win_cache, bool fp8) {
    const int t = start_t + blockIdx.x;
    const int tid = threadIdx.x;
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

    const int slot = pos[t] % win_size;
    store_hca_row(win_cache, (size_t) slot, sh, head_dim, fp8, red);
}

// Parallel multi-block compressor for full ratio-aligned blocks: one block (head_dim threads) per closed block.
__global__ void hca_compress_blocks_kernel(const float* __restrict__ ckv, const float* __restrict__ cscore,
                                           const float* __restrict__ ape, const float* __restrict__ norm_w,
                                           int pos0, int ratio, int head_dim, float rms_eps, RopeTable comp_rt,
                                           uint8_t* __restrict__ comp_cache, bool fp8) {
    extern __shared__ float sh[];   // [head_dim + 16]
    float* red = sh + head_dim;
    const int b = blockIdx.x;
    const int c = threadIdx.x;
    if (c >= head_dim) return;

    const int t0 = b * ratio;
    const int p_start = pos0 + t0;
    float m = -FLT_MAX;
    for (int j = 0; j < ratio; ++j) {
        const float sc = cscore[(size_t) (t0 + j) * head_dim + c] + ape[(size_t) j * head_dim + c];
        m = fmaxf(m, sc);
    }
    float den = 0.0f, num = 0.0f;
    for (int j = 0; j < ratio; ++j) {
        const float sc = cscore[(size_t) (t0 + j) * head_dim + c] + ape[(size_t) j * head_dim + c];
        const float e = expf(sc - m);
        den += e;
        num += ckv[(size_t) (t0 + j) * head_dim + c] * e;
    }
    const float comp = num / den;
    float ss = warp_sum(comp * comp);
    if ((c & 31) == 0) red[c >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < head_dim / 32; ++w) tot += red[w];
    const float y = comp * rsqrtf(tot / (float) head_dim + rms_eps) * norm_w[c];
    sh[c] = y;
    __syncthreads();

    if (c < kRopePairs) {
        const int idx = head_dim - kRopeDim + 2 * c;
        float x0 = sh[idx], x1 = sh[idx + 1];
        rotate_pair(x0, x1, (float) p_start, comp_rt.step[c], comp_rt.mscale, false);
        sh[idx] = x0;
        sh[idx + 1] = x1;
    }
    __syncthreads();

    store_hca_row(comp_cache, (size_t) (p_start / ratio), sh, head_dim, fp8, red);
}

// Single-block sequential streaming compressor over n_tokens: guarantees exact ordering when a chunk crosses
// multiple 128-token block boundaries. One thread per channel (blockDim.x = head_dim, e.g. 512).
__global__ void hca_compress_kernel(const float* __restrict__ ckv, const float* __restrict__ cscore,
                                    const float* __restrict__ ape, const float* __restrict__ norm_w,
                                    const int32_t* __restrict__ pos, int n_tokens, int ratio, int head_dim,
                                    float rms_eps, RopeTable comp_rt, float* __restrict__ state_kv,
                                    float* __restrict__ state_score, uint8_t* __restrict__ comp_cache, bool fp8) {
    bk::pdl_wait();
    extern __shared__ float sh[];   // [head_dim + 16]
    float* red = sh + head_dim;
    const int c = threadIdx.x;
    if (c >= head_dim) return;

    for (int t = 0; t < n_tokens; ++t) {
        const int p = pos[t];
        const int slot = p % ratio;
        state_kv[(size_t) slot * head_dim + c] = ckv[(size_t) t * head_dim + c];
        state_score[(size_t) slot * head_dim + c] =
            cscore[(size_t) t * head_dim + c] + ape[(size_t) slot * head_dim + c];
        __syncthreads();

        if ((p + 1) % ratio != 0) continue;

        // Softmax-weighted sum over the closed group [0 .. ratio)
        float m = -FLT_MAX;
        for (int j = 0; j < ratio; ++j) m = fmaxf(m, state_score[(size_t) j * head_dim + c]);
        float den = 0.0f, num = 0.0f;
        for (int j = 0; j < ratio; ++j) {
            const float e = expf(state_score[(size_t) j * head_dim + c] - m);
            den += e;
            num += state_kv[(size_t) j * head_dim + c] * e;
        }
        const float comp = num / den;
        float ss = warp_sum(comp * comp);
        if ((c & 31) == 0) red[c >> 5] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < head_dim / 32; ++w) tot += red[w];
        const float y = comp * rsqrtf(tot / (float) head_dim + rms_eps) * norm_w[c];
        sh[c] = y;
        __syncthreads();

        if (c < kRopePairs) {
            const int idx = head_dim - kRopeDim + 2 * c;
            float x0 = sh[idx], x1 = sh[idx + 1];
            rotate_pair(x0, x1, (float) (p + 1 - ratio), comp_rt.step[c], comp_rt.mscale, false);
            sh[idx] = x0;
            sh[idx + 1] = x1;
        }
        __syncthreads();

        const size_t blk_id = (size_t) (p / ratio);
        store_hca_row(comp_cache, blk_id, sh, head_dim, fp8, red);
        __syncthreads();
    }
}

// One block (256 threads) per (head, token): online softmax attention over compressed blocks [0..n_comp)
// + sliding window [win_start..pos] + per-head attn_sink.
__global__ void hca_attention_kernel(const float* __restrict__ q, const uint8_t* __restrict__ comp_cache,
                                     const uint8_t* __restrict__ win_cache, const float* __restrict__ kv_rot,
                                     const float* __restrict__ attn_sink, const int32_t* __restrict__ pos,
                                     int n_heads, int head_dim, int win_size, int win_cap, int ratio, bool fp8,
                                     float* __restrict__ out) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int p = pos[t];
    const int pos0 = pos[0];
    const int win_start = p - (win_size - 1) > 0 ? p - (win_size - 1) : 0;
    const int win_n = p - win_start + 1;
    const int n_comp = (p + 1) / ratio;
    const float scale = rsqrtf((float) head_dim);

    extern __shared__ float smem[];   // [head_dim (q) + head_dim (acc) + 16 (red)]
    float* sq = smem;
    float* acc = smem + head_dim;
    float* red = acc + head_dim;
    const float* qrow = q + ((size_t) t * n_heads + h) * head_dim;
    for (int c = tid; c < head_dim; c += blockDim.x) {
        sq[c] = qrow[c];
        acc[c] = 0.0f;
    }
    __syncthreads();

    // Initialize online softmax with attention sink (no V contribution, only logit mass exp(sink))
    float m = attn_sink[h];
    float l = 1.0f;   // exp(sink - sink) = 1

    auto step_cache_row = [&](const uint8_t* cache, size_t slot) {
        float dot = 0.0f;
        for (int c = tid; c < head_dim; c += blockDim.x) dot += sq[c] * load_hca_elem(cache, slot, c, head_dim, fp8);
        dot = warp_sum(dot);
        if ((tid & 31) == 0) red[tid >> 5] = dot;
        __syncthreads();
        float s = 0.0f;
        for (int w = 0; w < blockDim.x / 32; ++w) s += red[w];
        s *= scale;
        const float m_new = fmaxf(m, s);
        const float alpha = expf(m - m_new);
        const float beta = expf(s - m_new);
        l = l * alpha + beta;
        m = m_new;
        for (int c = tid; c < head_dim; c += blockDim.x) {
            const float v = load_hca_elem(cache, slot, c, head_dim, fp8);
            acc[c] = acc[c] * alpha + beta * v;
        }
        __syncthreads();
    };

    auto step_f32_row = [&](const float* row) {
        float dot = 0.0f;
        for (int c = tid; c < head_dim; c += blockDim.x) dot += sq[c] * row[c];
        dot = warp_sum(dot);
        if ((tid & 31) == 0) red[tid >> 5] = dot;
        __syncthreads();
        float s = 0.0f;
        for (int w = 0; w < blockDim.x / 32; ++w) s += red[w];
        s *= scale;
        const float m_new = fmaxf(m, s);
        const float alpha = expf(m - m_new);
        const float beta = expf(s - m_new);
        l = l * alpha + beta;
        m = m_new;
        for (int c = tid; c < head_dim; c += blockDim.x) acc[c] = acc[c] * alpha + beta * row[c];
        __syncthreads();
    };

    for (int b = 0; b < n_comp; ++b) step_cache_row(comp_cache, (size_t) b);
    for (int j = 0; j < win_n; ++j) {
        const int jp = win_start + j;
        if (kv_rot && jp >= pos0) step_f32_row(kv_rot + (size_t) (jp - pos0) * head_dim);
        else step_cache_row(win_cache, (size_t) (jp % win_cap));
    }

    const float inv_l = 1.0f / l;
    float* orow = out + ((size_t) t * n_heads + h) * head_dim;
    for (int c = tid; c < head_dim; c += blockDim.x) orow[c] = acc[c] * inv_l;
}

// Fast GQA-tiled HCA attention for head_dim == 512: 8 warps (256 threads) = 8 query heads per block sharing
// 1 KV head in 4-row tiles of shared memory (skv[4][512] = 8 KB). Cuts global KV loads by 16x and barriers by 4x.
__global__ void hca_attention_gqa512_kernel(const float* __restrict__ q, const uint8_t* __restrict__ comp_cache,
                                            const uint8_t* __restrict__ win_cache, const float* __restrict__ kv_rot,
                                            const float* __restrict__ attn_sink, const int32_t* __restrict__ pos,
                                            int n_heads, int win_size, int win_cap, int ratio, bool fp8,
                                            float* __restrict__ out) {
    constexpr int kHeadDim = 512;
    constexpr int kTile = 4;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x * 8 + wid;
    const int t = blockIdx.y;
    const bool active = h < n_heads;

    const int p = pos[t];
    const int pos0 = pos[0];
    const int win_start = p - (win_size - 1) > 0 ? p - (win_size - 1) : 0;
    const int win_n = p - win_start + 1;
    const int n_comp = (p + 1) / ratio;
    constexpr float scale = 0.04419417382415922f;   // 1 / sqrt(512)

    __shared__ float skv[kTile][kHeadDim];

    float q_reg[16];
    float acc_reg[16];
    if (active) {
        const float* qrow = q + ((size_t) t * n_heads + h) * kHeadDim;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            q_reg[i] = qrow[lane + 32 * i];
            acc_reg[i] = 0.0f;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            q_reg[i] = 0.0f;
            acc_reg[i] = 0.0f;
        }
    }

    float m = active ? attn_sink[h] : 0.0f;
    float l = 1.0f;

    auto process_tile = [&](int cnt) {
        if (!active) return;
        for (int r = 0; r < cnt; ++r) {
            const float* kv = skv[r];
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) dot = fmaf(q_reg[i], kv[lane + 32 * i], dot);
            const float s = warp_sum(dot) * scale;
            const float m_new = fmaxf(m, s);
            const float alpha = expf(m - m_new);
            const float beta = expf(s - m_new);
            l = l * alpha + beta;
            m = m_new;
#pragma unroll
            for (int i = 0; i < 16; ++i) acc_reg[i] = fmaf(acc_reg[i], alpha, beta * kv[lane + 32 * i]);
        }
    };

    // 1. Compressed blocks [0 .. n_comp) in tiles of 4
    for (int b0 = 0; b0 < n_comp; b0 += kTile) {
        const int cnt = (n_comp - b0 < kTile) ? (n_comp - b0) : kTile;
        for (int r = 0; r < cnt; ++r) {
            const size_t slot = (size_t) (b0 + r);
            skv[r][tid] = load_hca_elem(comp_cache, slot, tid, kHeadDim, fp8);
            skv[r][tid + 256] = load_hca_elem(comp_cache, slot, tid + 256, kHeadDim, fp8);
        }
        __syncthreads();
        process_tile(cnt);
        __syncthreads();
    }

    // 2. Sliding window [win_start .. p] in tiles of 4
    for (int j0 = 0; j0 < win_n; j0 += kTile) {
        const int cnt = (win_n - j0 < kTile) ? (win_n - j0) : kTile;
        for (int r = 0; r < cnt; ++r) {
            const int jp = win_start + j0 + r;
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
        __syncthreads();
        process_tile(cnt);
        __syncthreads();
    }

    if (active) {
        const float inv_l = 1.0f / l;
        float* orow = out + ((size_t) t * n_heads + h) * kHeadDim;
#pragma unroll
        for (int i = 0; i < 16; ++i) orow[lane + 32 * i] = acc_reg[i] * inv_l;
    }
}

}  // namespace
}  // namespace basalt::models::ernie55
