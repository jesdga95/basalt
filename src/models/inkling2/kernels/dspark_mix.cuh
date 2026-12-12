// src/models/inkling2/kernels/dspark_mix.cuh - the DSpark drafter's mix, block-input and Markov-step kernels of
// dspark.cu.
#pragma once

#include "dspark_common.cuh"

#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/inkling2/dspark_kernels.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::inkling2 {
namespace {

// ---- the mixes of the target's features -------------------------------------------------------------------------------

// Row r's mix j.
__device__ __forceinline__ void mix_stage(int r, int j, const float* __restrict__ tap, int64_t tap_stride, const DsMixArgs& a,
                                          float* __restrict__ out, int64_t out_stride, const int32_t* __restrict__ pos,
                                          float* __restrict__ fr, int fr_cap, int32_t* __restrict__ pos3, float* red) {
    float al[kDsTargets];
#pragma unroll
    for (int k = 0; k < kDsTargets; ++k) al[k] = a.alpha[j * kDsTargets + k];
    float v[kPer];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * kThreads;
        float m = 0.f;
#pragma unroll
        for (int k = 0; k < kDsTargets; ++k) m += al[k] * tap[(int64_t) k * tap_stride + (int64_t) r * kWidth + c];
        v[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) kWidth + a.eps);
    const int32_t p = pos[r];
    float* dst = j < kDsMixes - 1 ? out + j * out_stride + (int64_t) r * kWidth : fr + (int64_t) (p % fr_cap) * kWidth;
    const float* w = a.norm[j];
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * kThreads;
        dst[c] = v[i] * inv * w[c];
    }
    if (pos3 && j == 0 && threadIdx.x < 3) pos3[r * 3 + threadIdx.x] = p;
}

__global__ void __launch_bounds__(kThreads) mix_kernel(const float* __restrict__ tap, int64_t tap_stride, DsMixArgs a,
                                                       float* __restrict__ out, int64_t out_stride,
                                                       const int32_t* __restrict__ pos, float* __restrict__ fr, int fr_cap,
                                                       int32_t* __restrict__ pos3) {
    if ((int) blockIdx.y == kDsMixes - 1 && (int) blockIdx.x + fr_cap < (int) gridDim.x) return;
    __shared__ float red[kThreads / 32];
    mix_stage((int) blockIdx.x, (int) blockIdx.y, tap, tap_stride, a, out, out_stride, pos, fr, fr_cap, pos3, red);
}

// ---- the block's inputs -------------------------------------------------------------------------------------------------

// Block row t: the anchor's normed embedding (row 0) or the mask row. Row 2's block also copies the Markov head's context
// of position pos0 - 1 out of its ring.
__device__ __forceinline__ void block_inputs_stage(int t, const uint16_t* __restrict__ emb, const int32_t* __restrict__ meta,
                                                   const float* __restrict__ norm, float eps, const float* __restrict__ mask,
                                                   float* __restrict__ x, int32_t* __restrict__ pos3, int32_t* __restrict__ prev,
                                                   float* __restrict__ state, const float* __restrict__ fr, int fr_cap,
                                                   float* __restrict__ fr_out, const uint16_t* __restrict__ w1,
                                                   uint16_t* __restrict__ w1_row, float* red) {
    const int32_t anchor = meta[0], pos0 = meta[1];
    float* row = x + (int64_t) t * kWidth;
    if (pos3 && threadIdx.x < 3) pos3[t * 3 + threadIdx.x] = pos0 + t;
    if (t == 1) {   // the Markov head's start and context (a block has at least one mask)
        if (threadIdx.x == 0) *prev = anchor;
        for (int i = threadIdx.x; i < kDsRank; i += kThreads) state[i] = 0.f;
        if (threadIdx.x < kDsRank / 8)
            reinterpret_cast<uint4*>(w1_row)[threadIdx.x] = reinterpret_cast<const uint4*>(w1 + (int64_t) anchor * kDsRank)[threadIdx.x];
        const float* src = fr + (int64_t) ((pos0 - 1) % fr_cap) * kWidth;
#pragma unroll
        for (int i = 0; i < kPer; ++i) fr_out[threadIdx.x + i * kThreads] = src[threadIdx.x + i * kThreads];
    }
    if (t > 0) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) row[threadIdx.x + i * kThreads] = mask[threadIdx.x + i * kThreads];
        return;
    }
    const uint16_t* e = emb + (int64_t) anchor * kWidth;
    float v[kPer];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        v[i] = bf16f(e[threadIdx.x + i * kThreads]);
        ss += v[i] * v[i];
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) kWidth + eps);
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * kThreads;
        row[c] = v[i] * inv * norm[c];
    }
}

__global__ void __launch_bounds__(kThreads) block_inputs_kernel(const uint16_t* __restrict__ emb, const int32_t* __restrict__ meta,
                                                                const float* __restrict__ norm, float eps,
                                                                const float* __restrict__ mask, float* __restrict__ x,
                                                                int32_t* __restrict__ pos3, int32_t* __restrict__ prev,
                                                                float* __restrict__ state, const float* __restrict__ fr, int fr_cap,
                                                                float* __restrict__ fr_out, const uint16_t* __restrict__ w1,
                                                                uint16_t* __restrict__ w1_row) {
    __shared__ float red[kThreads / 32];
    block_inputs_stage((int) blockIdx.x, emb, meta, norm, eps, mask, x, pos3, prev, state, fr, fr_cap, fr_out, w1, w1_row, red);
}

// ---- the Markov head's recurrence ---------------------------------------------------------------------------------------

constexpr int kStepWarps = 32;                     // a warp per recurrence index
constexpr int kStepBlocks = kDsRank / kStepWarps;  // 8

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "ggml's block_q8_1");

// Block b: recurrence indices 32 b .. 32 b + 31, each with its gate, candidate and latent rows.
// When lat_q8 != nullptr, also quantizes this block's 32 latent values directly into Q81 block b (matching native_quantize_q8_1).
__device__ __forceinline__ void markov_step_stage(int b, const float* __restrict__ ctx_h, const float* __restrict__ ctx_f,
                                                  const float* __restrict__ bias, const uint16_t* __restrict__ w_sp,
                                                  const uint16_t* __restrict__ w1_row, const float* __restrict__ state_in,
                                                  float* __restrict__ state_out, float* __restrict__ latent, float* xs,
                                                  Q81* __restrict__ lat_q8, float* s_lat) {
    for (int i = threadIdx.x; i < 2 * kDsRank; i += kStepWarps * 32)
        xs[i] = i < kDsRank ? state_in[i] : bf16f(w1_row[i - kDsRank]);
    __syncthreads();
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = b * kStepWarps + w;
    float raw[3];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int o = g * kDsRank + j;
        const uint32_t* row = reinterpret_cast<const uint32_t*>(w_sp + (int64_t) o * 2 * kDsRank);   // pairs of BF16
        float acc = 0.f;
#pragma unroll
        for (int k = lane; k < kDsRank; k += 32) {
            const uint32_t u = row[k];
            acc += __uint_as_float(u << 16) * xs[2 * k] + __uint_as_float(u & 0xffff0000u) * xs[2 * k + 1];
        }
        raw[g] = warp_sum(acc) + ctx_h[o] + ctx_f[o] + bias[o];
    }
    if (lane == 0) {
        const float gate = 1.f / (1.f + expf(-raw[0]));
        state_out[j] = gate * xs[j] + (1.f - gate) * tanhf(raw[1]);
        const float lv = tanhf(raw[2]);
        if (latent) latent[j] = lv;
        if (lat_q8) s_lat[w] = lv;
    }
    if (lat_q8) {
        __syncthreads();
        if (w == 0) {
            const float xi = s_lat[lane];
            const float amax = warp_max(fabsf(xi));
            const float sum = warp_sum(xi);
            const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
            lat_q8[b].qs[lane] = basalt::kernels::q8_1_quant(xi, d, amax);
            if (lane == 0) lat_q8[b].ds = basalt::kernels::q8_1_ds(d, sum);
        }
    }
}

__global__ void __launch_bounds__(kStepWarps * 32) markov_step_kernel(const float* __restrict__ ctx_h, const float* __restrict__ ctx_f,
                                                                      const float* __restrict__ bias, const uint16_t* __restrict__ w_sp,
                                                                      const uint16_t* __restrict__ w1_row,
                                                                      const float* __restrict__ state_in, float* __restrict__ state_out,
                                                                      float* __restrict__ latent, Q81* __restrict__ lat_q8) {
    __shared__ float xs[2 * kDsRank];
    __shared__ float s_lat[32];
    markov_step_stage((int) blockIdx.x, ctx_h, ctx_f, bias, w_sp, w1_row, state_in, state_out, latent, xs, lat_q8, s_lat);
}

}  // namespace
}  // namespace basalt::models::inkling2
