// The two activation planes of moe_mxfp8.hpp and the power-of-two scale of each 32-value block.
#pragma once

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::mxfp8 {

__host__ __device__ inline size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

__device__ __forceinline__ uint8_t block_scale(float amax, float& inv) {
    uint8_t sb = 0u;
    inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
    return sb;
}

// A warp writes one aligned block of 32 consecutive values to the activation planes.
__device__ __forceinline__ void put_block(float v, void* planes, size_t col, int rows, int width) {
    float amax = fabsf(v);
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    float scale;
    const uint8_t code = block_scale(amax, scale);
    auto* dst = static_cast<uint8_t*>(planes);
    dst[col] = (uint8_t) __nv_cvt_float_to_fp8(v * scale, __NV_SATFINITE, __NV_E4M3);
    if ((col & 31) == 0) dst[scale_off(rows, width) + col / 32] = code;
}

}  // namespace basalt::prefill::mxfp8
