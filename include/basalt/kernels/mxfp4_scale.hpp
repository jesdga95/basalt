// include/basalt/kernels/mxfp4_scale.hpp - the MXFP4 E8M0 scale byte as the float the CUDA dots and dequantizers use.
//
// Portable: the CPU's precise MXFP4 kernels (native_precise.hpp's users) decode the same byte to the same bits, so
// the function is host and device; the host half is the memcpy of the exponent field, the device half the
// intrinsic.  Same bit manipulation as the CPU tier's kE8m0Lut / GGML_E8M0_TO_FP32_HALF.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define MXSCALE_HD __host__ __device__
#include <cuda_runtime.h>
#else
#define MXSCALE_HD
#endif

/// MXFP4's E8M0 scale as ggml decodes it (half the value, kvalues_mxfp4 being doubled; the byte is the fp32
/// exponent): the same float as the CPU tier's GGML_E8M0_TO_FP32_HALF, built from its bits.  2^(e-128) for every
/// byte, the two smallest exponents encoded as fp32 subnormals.
MXSCALE_HD inline float mxfp4_scale(uint8_t e) {
    const uint32_t bits = e < 2 ? (uint32_t) 0x00200000 << e : (uint32_t) (e - 1) << 23;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}
