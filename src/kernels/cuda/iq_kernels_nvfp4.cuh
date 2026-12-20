// src/kernels/cuda/iq_kernels_nvfp4.cuh - the Muse Glimmer raw-GGUF prompt path's fused conversion of GGUF blocks
// (Q4_K 12, Q5_K 13, IQ3_XXS 18, IQ3_S 21) to NVFP4_PLANES (include/basalt/kernels/nvfp4_planes.hpp), and the tensor
// scale it rounds against.  A thread owns one 16-value group; sixteen consecutive threads own a 256-value GGUF block,
// so a block is read once and its codes and per-16 scales are written straight to the plane layout the FP4 tensor cores
// read.  The arithmetic is nvfp4p::from_q8's: tensor scale gs = amax / (6 * 448) (or 1 for an all-zero matrix), the
// group's UE4M3 scale is round(m / (6 * gs)) and each value rounds (v / (scale * gs)) to E2M1, nearest-even, saturating.
//
// Included by iq_kernels.cu (device code only); its host entry points (iq_amax_scale, iq_dequant_nvfp4_planes) are in
// iq_kernels.cu's host section.  The device tables iq3xxs_grid / iq3s_grid / ksigns_iq2xs are staged to shared memory
// per block: every thread of a half-warp looks up different table entries.
#pragma once

#include "basalt/ggml/ggml_common.h"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

// E2M1 to nearest, ties to even, saturating (this translation unit builds for sm_120, which has no e2m1x2 convert
// instruction; nvfp4_planes.cu rounds the same way).  Branchless: below 1.0 only the three subnormal-boundary cases
// exist (<= 0.25 -> 0, < 0.75 -> 0.5, else 1.0); at or above 1.0 round the float's mantissa to the single bit E2M1 has
// (ties to even), then read the format back from the biased exponent and that bit.  Values past 6.0 saturate to 6.0.
__device__ __forceinline__ uint32_t nvfp4_e2m1_code(float x) {
    const uint32_t sign_word = __float_as_uint(x);
    const uint32_t u = sign_word & 0x7FFFFFFFu;
    const float a = __uint_as_float(u);
    const uint32_t small = (uint32_t) (a > 0.25f) + (uint32_t) (a >= 0.75f);
    const uint32_t r = u + 0x001FFFFFu + ((u >> 22) & 1u);
    uint32_t big = (r >> 22) - 252u;   // E2M1 magnitude code of the rounded value (a >= 1.0)
    big = big > 7u ? 7u : big;
    const uint32_t mag = a < 1.0f ? small : big;
    return mag | (mag != 0u ? ((sign_word >> 28) & 8u) : 0u);
}

// One 16-value group: its UE4M3 scale byte, then its 8 code bytes (value 2b low nibble of byte b, 2b + 1 high).
__device__ __forceinline__ void nvfp4_round_group(const float v[16], float gs, uint8_t* __restrict__ codes,
                                                  uint8_t* __restrict__ scale) {
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(v[j]));
    const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m / (6.0f * gs), __NV_SATFINITE, __NV_E4M3);
    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
    const float inv = sd > 0.0f ? 1.0f / (sd * gs) : 0.0f;
    uint32_t w[2] = {0, 0};
#pragma unroll
    for (int j = 0; j < 16; ++j) w[j >> 3] |= nvfp4_e2m1_code(v[j] * inv) << (4 * (j & 7));
    *reinterpret_cast<uint2*>(codes) = make_uint2(w[0], w[1]);
    *scale = (uint8_t) sb;
}

// Four grid magnitudes (one little-endian uint32 word, byte j = value j) with their sign bits from `signs` bits
// shift .. shift + 3.
__device__ __forceinline__ void nvfp4_grid4(float* v, uint32_t grid, uint8_t signs, int shift, float d) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = d * (float) ((grid >> (8 * j)) & 0xFFu);
        v[j] = ((signs >> (shift + j)) & 1u) ? -x : x;
    }
}

// A 256-value GGUF block's group `lg` (values 16 lg .. 16 lg + 15): the formulas of iq_kernels_quant.cuh's dq_*
// functions, regrouped to sixteen consecutive values a thread.  kBlockBytes is the block's size in the file.
template<int TY>
struct GgufGroup;

// group lg: sub-block j = lg / 2 (32 values), first (lg even) or second (lg odd) 16 of it.
template<>
struct GgufGroup<12> {
    static constexpr int kBlockBytes = 144;
    __device__ __forceinline__ static void decode(const uint8_t* __restrict__ bp, int lg, const uint32_t*,
                                                  const uint8_t*, float v[16]) {
        const block_q4_K* b = reinterpret_cast<const block_q4_K*>(bp);
        const int j = lg >> 1, half = lg & 1;
        const uint4 q4 = *reinterpret_cast<const uint4*>(b->qs + 32 * (j >> 1) + 16 * half);
        const uint32_t qw[4] = {q4.x, q4.y, q4.z, q4.w};
        const int sh = (j & 1) << 2;
        uint8_t sc, mn;
        get_scale_min_k4(j, b->scales, sc, mn);
        const float2 dm = __half22float2(b->dm);
        const float d = dm.x * (float) sc, m = dm.y * (float) mn;
#pragma unroll
        for (int i = 0; i < 16; ++i)
            v[i] = d * (float) ((qw[i >> 2] >> (8 * (i & 3) + sh)) & 0xF) - m;
    }
};

template<>
struct GgufGroup<13> {
    static constexpr int kBlockBytes = 176;
    __device__ __forceinline__ static void decode(const uint8_t* __restrict__ bp, int lg, const uint32_t*,
                                                  const uint8_t*, float v[16]) {
        const block_q5_K* b = reinterpret_cast<const block_q5_K*>(bp);
        const int j = lg >> 1, half = lg & 1;
        const uint4 ql4 = *reinterpret_cast<const uint4*>(b->qs + 32 * (j >> 1) + 16 * half);
        const uint4 qh4 = *reinterpret_cast<const uint4*>(b->qh + 16 * half);
        const uint32_t ql[4] = {ql4.x, ql4.y, ql4.z, ql4.w};
        const uint32_t qh[4] = {qh4.x, qh4.y, qh4.z, qh4.w};
        const int sh = (j & 1) << 2;
        uint8_t sc, mn;
        get_scale_min_k4(j, b->scales, sc, mn);
        const float2 dm = __half22float2(b->dm);
        const float d = dm.x * (float) sc, m = dm.y * (float) mn;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t lo = (ql[i >> 2] >> (8 * (i & 3) + sh)) & 0xF;
            const uint32_t hi = (qh[i >> 2] >> (8 * (i & 3) + j)) & 1;
            v[i] = d * (float) (lo | (hi << 4)) - m;
        }
    }
};

template<>
struct GgufGroup<18> {
    static constexpr int kBlockBytes = 98;
    __device__ __forceinline__ static void decode(const uint8_t* __restrict__ bp, int lg, const uint32_t* sg,
                                                  const uint8_t* ssigns, float v[16]) {
        const block_iq3_xxs* b = reinterpret_cast<const block_iq3_xxs*>(bp);
        const int ib = lg >> 1, h = lg & 1;
        const int il0 = 2 * h;
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(b->qs + 8 * ib + 4 * h);
        const uint32_t idx = (uint32_t) q16[0] | ((uint32_t) q16[1] << 16);
        const uint16_t* gas = reinterpret_cast<const uint16_t*>(b->qs + 64 + 4 * ib);
        const uint32_t aux = (uint32_t) gas[0] | ((uint32_t) gas[1] << 16);
        const float d = __half2float(b->d) * (0.5f + (float) (aux >> 28)) * 0.5f;
        const uint8_t s0 = ssigns[(aux >> (7 * il0)) & 127];
        const uint8_t s1 = ssigns[(aux >> (7 * il0 + 7)) & 127];
        nvfp4_grid4(v + 0, sg[idx & 0xFF], s0, 0, d);
        nvfp4_grid4(v + 4, sg[(idx >> 8) & 0xFF], s0, 4, d);
        nvfp4_grid4(v + 8, sg[(idx >> 16) & 0xFF], s1, 0, d);
        nvfp4_grid4(v + 12, sg[idx >> 24], s1, 4, d);
    }
};

template<>
struct GgufGroup<21> {
    static constexpr int kBlockBytes = 110;
    __device__ __forceinline__ static void decode(const uint8_t* __restrict__ bp, int lg, const uint32_t* sg,
                                                  const uint8_t*, float v[16]) {
        const block_iq3_s* b = reinterpret_cast<const block_iq3_s*>(bp);
        const int ib = lg >> 1, h = lg & 1;
        const uint8_t* q = b->qs + 8 * ib + 4 * h;
        const uint32_t qhb = b->qh[ib];
        const uint32_t bit = 4 * h;
        const uint32_t x0 = sg[q[0] | (((qhb >> (bit + 0)) & 1u) << 8)];
        const uint32_t x1 = sg[q[1] | (((qhb >> (bit + 1)) & 1u) << 8)];
        const uint32_t x2 = sg[q[2] | (((qhb >> (bit + 2)) & 1u) << 8)];
        const uint32_t x3 = sg[q[3] | (((qhb >> (bit + 3)) & 1u) << 8)];
        const float d = __half2float(b->d) * (float) (1 + 2 * ((b->scales[ib >> 1] >> (4 * (ib & 1))) & 0xF));
        const uint8_t s0 = b->signs[4 * ib + 2 * h], s1 = b->signs[4 * ib + 2 * h + 1];
        nvfp4_grid4(v + 0, x0, s0, 0, d);
        nvfp4_grid4(v + 4, x1, s0, 4, d);
        nvfp4_grid4(v + 8, x2, s1, 0, d);
        nvfp4_grid4(v + 12, x3, s1, 4, d);
    }
};

// Stage the format's tables (a grid of 4-byte words, and IQ3_XXS's sign table).  Caller syncs.
template<int TY>
__device__ __forceinline__ void iq_stage_tables(uint32_t* s_grid, uint8_t* s_signs) {
    const int tid = threadIdx.x;
    if constexpr (TY == 18) {
        s_grid[tid] = iq3xxs_grid[tid];
        if (tid < 128) s_signs[tid] = ksigns_iq2xs[tid];
        __syncthreads();
    } else if constexpr (TY == 21) {
        s_grid[tid] = iq3s_grid[tid];
        s_grid[tid + 256] = iq3s_grid[tid + 256];
        __syncthreads();
    }
}

// One CTA covers 16 GGUF blocks (256 groups) of one row; grid = (ceil((K / 256) / 16), rows).
template<int TY>
__global__ void __launch_bounds__(256) iq_to_nvfp4_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t K,
                                                          const float* __restrict__ scale_dev,
                                                          uint8_t* __restrict__ dst) {
    __shared__ uint32_t s_grid[512];
    __shared__ uint8_t s_signs[128];
    iq_stage_tables<TY>(s_grid, s_signs);
    const int64_t nb = K >> 8;
    const int64_t blk = (int64_t) blockIdx.x * 16 + (threadIdx.x >> 4);
    if (blk >= nb) return;
    const int lg = threadIdx.x & 15;
    const int64_t g = (blk << 4) + lg;
    const float gs = *scale_dev;
    uint8_t* scales = dst + nvfp4p::scale_offset(rows, K);
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        float v[16];
        const uint8_t* bp = src + (row * nb + blk) * (int64_t) GgufGroup<TY>::kBlockBytes;
        GgufGroup<TY>::decode(bp, lg, s_grid, s_signs, v);
        nvfp4_round_group(v, gs, dst + row * (K >> 1) + g * 8, scales + nvfp4p::scale_index(row, g, K));
    }
}

// The largest |value| of a matrix, reduced per warp into 4096 device slots (no cross-CTA serialisation), then
// iq_amax_finish_kernel condenses them into the tensor scale.
__device__ unsigned g_iq_amax_slot[4096];

template<int TY>
__global__ void __launch_bounds__(256) iq_amax_kernel(const uint8_t* __restrict__ src, int64_t rows, int64_t K) {
    __shared__ uint32_t s_grid[512];
    __shared__ uint8_t s_signs[128];
    iq_stage_tables<TY>(s_grid, s_signs);
    const int64_t nb = K >> 8;
    const int64_t blk = (int64_t) blockIdx.x * 16 + (threadIdx.x >> 4);
    float m = 0.0f;
    if (blk < nb) {
        const int lg = threadIdx.x & 15;
        for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
            const uint8_t* bp = src + (row * nb + blk) * (int64_t) GgufGroup<TY>::kBlockBytes;
            float v[16];
            GgufGroup<TY>::decode(bp, lg, s_grid, s_signs, v);
#pragma unroll
            for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(v[i]));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0 && m > 0.0f) {
        const unsigned slot = ((unsigned) blockIdx.y * 8u + (threadIdx.x >> 5)) & 4095u;
        atomicMax(&g_iq_amax_slot[slot], __float_as_uint(m));
    }
}

__global__ void iq_amax_finish_kernel(float* __restrict__ scale_dev) {
    __shared__ unsigned smax;
    if (threadIdx.x == 0) smax = 0;
    __syncthreads();
    float m = 0.0f;
    for (int i = threadIdx.x; i < 4096; i += (int) blockDim.x) m = fmaxf(m, __uint_as_float(g_iq_amax_slot[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0 && m > 0.0f) atomicMax(&smax, __float_as_uint(m));
    __syncthreads();
    if (threadIdx.x == 0) {
        const float a = __uint_as_float(smax);
        *scale_dev = a > 0.0f ? a / (6.0f * 448.0f) : 1.0f;
    }
}

}  // namespace
}  // namespace basalt::kernels
