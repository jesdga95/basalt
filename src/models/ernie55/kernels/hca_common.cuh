// src/models/ernie55/kernels/hca_common.cuh - what every part of hca.cu shares: the RoPE geometry, the FP8 row
// layout, the cache-row readers and the Q norm + RoPE warp.
#pragma once

#include "basalt/models/ernie55/kernels.hpp"

#include "basalt/models/ernie55/cache_layout.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::models::ernie55 {
namespace {

namespace bk = basalt::kernels;

constexpr int kRopeDim = layout::kHcaRopeDim;
constexpr int kRopePairs = kRopeDim / 2;
constexpr int kHcaFp8Stride = layout::kHcaFp8RowBytes;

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

__device__ __forceinline__ void rotate_pair(float& x0, float& x1, float pos, float step, float mscale, bool inverse) {
    float s, c;
    sincosf(pos * step, &s, &c);
    c *= mscale;
    s *= mscale;
    if (inverse) s = -s;
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

__device__ __forceinline__ void store_hca_row(uint8_t* cache, size_t slot, const float* val, int head_dim, bool fp8,
                                              float* sh_red) {
    if (!fp8) {
        __half* dst = reinterpret_cast<__half*>(cache) + slot * (size_t) head_dim;
        for (int c = threadIdx.x; c < head_dim; c += blockDim.x) dst[c] = __float2half_rn(val[c]);
        return;
    }
    // FP8: nope [0..head_dim-64) quantized per 64 values with power-of-two UE8M0-compatible FP32 scale, rope [head_dim-64..head_dim) BF16
    const int nope = head_dim - kRopeDim;
    const int ngrp = nope / 64;
    uint8_t* row = cache + slot * (size_t) kHcaFp8Stride;
    float* scales = reinterpret_cast<float*>(row + nope);
    uint16_t* rope_out = reinterpret_cast<uint16_t*>(row + nope + ngrp * 4);

    // One warp per 64-value group (requires blockDim.x >= 256; handles arbitrary head_dim via loop)
    for (int g = threadIdx.x / 32; g < ngrp; g += blockDim.x / 32) {
        const int lane = threadIdx.x & 31;
        const int c0 = g * 64 + lane;
        const int c1 = c0 + 32;
        const float v0 = __bfloat162float(__float2bfloat16_rn(val[c0]));
        const float v1 = __bfloat162float(__float2bfloat16_rn(val[c1]));
        const float am = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
        const float sc = exp2f(ceilf(log2f(fmaxf(am / 448.0f, 1e-4f))));
        if (lane == 0) scales[g] = sc;
        const float inv = 1.0f / sc;
        row[c0] = __nv_cvt_float_to_fp8(v0 * inv, __NV_SATFINITE, __NV_E4M3);
        row[c1] = __nv_cvt_float_to_fp8(v1 * inv, __NV_SATFINITE, __NV_E4M3);
    }
    for (int i = threadIdx.x; i < kRopeDim; i += blockDim.x) {
        rope_out[i] = __bfloat16_as_ushort(__float2bfloat16_rn(val[nope + i]));
    }
    (void) sh_red;
}

__device__ __forceinline__ float load_hca_elem(const uint8_t* cache, size_t slot, int c, int head_dim, bool fp8) {
    if (!fp8) {
        const __half* src = reinterpret_cast<const __half*>(cache) + slot * (size_t) head_dim;
        return __half2float(src[c]);
    }
    const int nope = head_dim - kRopeDim;
    const uint8_t* row = cache + slot * (size_t) kHcaFp8Stride;
    if (c < nope) {
        const float* scales = reinterpret_cast<const float*>(row + nope);
        const float sc = scales[c >> 6];
        const __nv_fp8_e4m3 q = *reinterpret_cast<const __nv_fp8_e4m3*>(row + c);
        return (float) q * sc;
    }
    const int ngrp = nope / 64;
    const uint16_t* rope_in = reinterpret_cast<const uint16_t*>(row + nope + ngrp * 4);
    return __bfloat162float(__ushort_as_bfloat16(rope_in[c - nope]));
}

// Weightless per-head RMSNorm (DeepSeek-V4 / ERNIE-5.5 qk_norm_type="per_head") + forward interleaved RoPE on last 64 dims.
// One warp (32 lanes) per (token, head) so hca_q_rope and hca_qkv_rope_commit produce bit-identical Q tensors.
__device__ __forceinline__ void hca_q_norm_rope_warp(float* head_ptr, int head_dim, float pos_t, float rms_eps,
                                                     const RopeTable& rt, int lane) {
    float ss = 0.0f;
    for (int c = lane; c < head_dim; c += 32) {
        const float v = head_ptr[c];
        ss += v * v;
    }
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss / (float) head_dim + rms_eps);
    for (int c = lane; c < head_dim; c += 32) head_ptr[c] *= inv;
    __syncwarp();
    float* base = head_ptr + (head_dim - kRopeDim) + 2 * lane;
    float x0 = base[0], x1 = base[1];
    rotate_pair(x0, x1, pos_t, rt.step[lane], rt.mscale, false);
    base[0] = x0;
    base[1] = x1;
}

}  // namespace
}  // namespace basalt::models::ernie55
