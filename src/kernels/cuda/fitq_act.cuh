// src/kernels/cuda/fitq_act.cuh - header-only __device__ activation stages for FITQ 2.0 CUDA kernels.
// Implements normative block-128 dynamic A8 (FP32 ties-to-even, 1e-8 floor) with Hadamard-128 and sign vectors.
#pragma once

#include "fitq_common.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels::fitq_dev {

// Quantizes one 128-value block held in register `val` to int8 + scale + sum_a (2 barriers, no sm[] round-trip).
__device__ __forceinline__ void quant_a8_block128_reg(float val, int tx, int8_t* dst_a, float* dst_scale,
                                                      int32_t* dst_sum, float* red4) {
    float v = warp_max(fabsf(val));
    if ((tx & 31) == 0) red4[tx >> 5] = v;
    __syncthreads();
    float amax = fmaxf(fmaxf(red4[0], red4[1]), fmaxf(red4[2], red4[3]));
    __syncthreads();
    if (amax < 1e-8f) amax = 1e-8f;
    const float s_inv = 127.0f / amax;
    const float sc = amax / 127.0f;
    float r = rintf(val * s_inv);
    r = fminf(127.0f, fmaxf(-127.0f, r));
    const int32_t qi = (int32_t) r;
    dst_a[tx] = (int8_t) qi;
    const int32_t ws = warp_sum_i(qi);
    if ((tx & 31) == 0) red4[tx >> 5] = __int_as_float(ws);
    __syncthreads();
    if (tx == 0) {
        *dst_scale = sc;
        *dst_sum = __float_as_int(red4[0]) + __float_as_int(red4[1]) + __float_as_int(red4[2]) + __float_as_int(red4[3]);
    }
}

// Quantizes one 128-value block in `sm[128]` (already rotated if sign_in != nullptr) to int8 + scale + sum_a.
__device__ __forceinline__ void quant_a8_block128(float* sm, int tx, int8_t* dst_a, float* dst_scale, int32_t* dst_sum,
                                                  float* red4) {
    quant_a8_block128_reg(sm[tx], tx, dst_a, dst_scale, dst_sum, red4);
}

__device__ __forceinline__ void fitq_in_block_stage(const float* src, const uint32_t* sign_in, bool do_rot, int blk,
                                                    int tx, float* sm, float* red4, int8_t* out_a, float* out_scale,
                                                    int32_t* out_sum) {
    const int off = blk * kHad;
    float v = src[off + tx];
    if (do_rot && sign_in) v *= sign_mul_dev(sign_in, off + tx);
    if (do_rot) v = hadamard128_reg(v, sm, tx);
    quant_a8_block128_reg(v, tx, out_a + off, out_scale + blk, out_sum + blk, red4);
}

__device__ __forceinline__ float fitq_swiglu_dev(float g, float u, float limit, float g_cap, float u_cap) {
    if (g_cap > 0.0f) {
        const float uc = u_cap > 0.0f ? u_cap * tanhf(u / u_cap) : u;
        return (g_cap * tanhf(g / g_cap)) * (1.0f / (1.0f + expf(-g))) * uc;
    }
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fmaxf(fminf(u, limit), -limit);
    }
    return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ void fitq_bias_reduce_stage(const float* scales, const int32_t* sums, int n_blocks,
                                                       float* out_bias) {
    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) acc = fmaf(scales[b], (float) sums[b], acc);
    *out_bias = acc;
}

}  // namespace basalt::kernels::fitq_dev
