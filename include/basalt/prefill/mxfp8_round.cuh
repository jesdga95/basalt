// include/basalt/prefill/mxfp8_round.cuh - the MXFP8 rounding of a 32-value block of activations (prefill/moe_mxfp8.hpp's
// planes): the UE8M0 scale is the smallest power of two that brings the block's largest |value| within 448 (E4M3's
// largest), each code the value times the scale's inverse rounded to E4M3 (to nearest even, saturating). block_scale is
// shared by moe_mxfp8's quantizers, its squared-ReLU epilogue and the producers that write those planes themselves;
// code is one value's rounding for a producer that rounds a value at a time (moe_mxfp8 rounds pairs inline, the same
// conversion).
#pragma once

#include <cuda_fp8.h>

#include <cstdint>

namespace basalt::prefill::mxfp8 {

/// The block's UE8M0 scale byte from its largest |value| (0 for an all-zero block), and in `inv` the factor its values
/// are multiplied by before the E4M3 rounding. An infinite amax (an FP16 +-inf reaches it) gives byte 254 and inv 0
/// (the block's values to 0 or NaN); inputs clamped to FP16's range never reach it.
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
/// One value's E4M3 code (`inv` from block_scale).
__device__ __forceinline__ uint8_t code(float v, float inv) {
    return (uint8_t) __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
}

}  // namespace basalt::prefill::mxfp8
