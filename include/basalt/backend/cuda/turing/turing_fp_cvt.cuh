// include/basalt/backend/cuda/turing/turing_fp_cvt.cuh
// Bit-exact software conversions for E2M1 (FP4) and E4M3FN (FP8) -> IEEE 754 FP16 (binary16).
// Safe on Turing (sm_75) and host CPUs without requiring sm_89+/sm_100a/sm_120a PTX instructions.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define BASALT_T4_HD __host__ __device__ __forceinline__
#else
#define BASALT_T4_HD inline
#endif

namespace basalt::backend::cuda::turing {

/// Converts one 4-bit E2M1 (NVFP4) code in the low nibble to raw IEEE 754 FP16 bits.
/// Every E2M1 value (0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6) is represented EXACTLY in FP16.
BASALT_T4_HD uint16_t e2m1_to_f16_bits(uint8_t nibble) {
    static constexpr uint16_t kMagLut[8] = {
        0x0000u,  // 0.0
        0x3800u,  // 0.5
        0x3C00u,  // 1.0
        0x3E00u,  // 1.5
        0x4000u,  // 2.0
        0x4200u,  // 3.0
        0x4400u,  // 4.0
        0x4600u,  // 6.0
    };
    const uint16_t sign = static_cast<uint16_t>((nibble & 0x08u) << 12);
    return static_cast<uint16_t>(sign | kMagLut[nibble & 0x07u]);
}

/// Converts a packed byte (low nibble = first E2M1, high nibble = second E2M1) to packed FP16x2 bits.
BASALT_T4_HD uint32_t e2m1x2_to_f16x2_bits(uint8_t packed) {
    const uint32_t lo = e2m1_to_f16_bits(static_cast<uint8_t>(packed & 0x0Fu));
    const uint32_t hi = e2m1_to_f16_bits(static_cast<uint8_t>((packed >> 4) & 0x0Fu));
    return lo | (hi << 16);
}

/// Converts 8 packed E2M1 codes in a 32-bit word into 4 packed FP16x2 words.
/// Byte j maps to d[j] (low nibble in low 16 bits, high nibble in high 16 bits).
BASALT_T4_HD void e2m1x8_to_f16x2_bits(uint32_t w, uint32_t (&d)[4]) {
    d[0] = e2m1x2_to_f16x2_bits(static_cast<uint8_t>(w & 0xFFu));
    d[1] = e2m1x2_to_f16x2_bits(static_cast<uint8_t>((w >> 8) & 0xFFu));
    d[2] = e2m1x2_to_f16x2_bits(static_cast<uint8_t>((w >> 16) & 0xFFu));
    d[3] = e2m1x2_to_f16x2_bits(static_cast<uint8_t>((w >> 24) & 0xFFu));
}

/// Converts one 8-bit E4M3FN (FP8) code to raw IEEE 754 FP16 bits.
/// Every finite E4M3FN value (including subnormals) is represented EXACTLY in FP16.
/// NaN (0x7F / 0xFF) maps to canonical quiet FP16 NaN (0x7E00).
BASALT_T4_HD uint16_t e4m3_to_f16_bits(uint8_t code) {
    const uint16_t sign = static_cast<uint16_t>((code & 0x80u) << 8);
    const uint16_t exp = static_cast<uint16_t>((code >> 3) & 0x0Fu);
    const uint16_t mant = static_cast<uint16_t>(code & 0x07u);

    if (exp == 0u) {
        if (mant == 0u) return sign;  // +/- 0.0
        // Subnormal E4M3FN: (-1)^s * mant * 2^-9 -> exact normal FP16
        static constexpr uint16_t kSubLut[8] = {
            0x0000u,  // 0 (unused)
            0x1800u,  // 1 * 2^-9
            0x1C00u,  // 2 * 2^-9 = 1.0 * 2^-8
            0x1E00u,  // 3 * 2^-9 = 1.5 * 2^-8
            0x2000u,  // 4 * 2^-9 = 1.0 * 2^-7
            0x2100u,  // 5 * 2^-9 = 1.25 * 2^-7
            0x2200u,  // 6 * 2^-9 = 1.5 * 2^-7
            0x2300u,  // 7 * 2^-9 = 1.75 * 2^-7
        };
        return static_cast<uint16_t>(sign | kSubLut[mant]);
    }
    if (exp == 15u && mant == 7u) {
        return 0x7E00u;  // canonical quiet NaN
    }
    // Normal E4M3FN: bias 7 -> FP16 bias 15 (delta +8), mantissa shifted left by 7
    return static_cast<uint16_t>(sign | ((exp + 8u) << 10) | (mant << 7));
}

/// Converts 2 packed E4M3FN bytes (low byte -> low half, high byte -> high half) to packed FP16x2 bits.
BASALT_T4_HD uint32_t e4m3x2_to_f16x2_bits(uint16_t pair) {
    const uint32_t lo = e4m3_to_f16_bits(static_cast<uint8_t>(pair & 0xFFu));
    const uint32_t hi = e4m3_to_f16_bits(static_cast<uint8_t>((pair >> 8) & 0xFFu));
    return lo | (hi << 16);
}

/// Converts 4 packed E4M3FN bytes in a 32-bit word into two packed FP16x2 words.
BASALT_T4_HD void e4m3x4_to_f16x2_bits(uint32_t w, uint32_t& lo, uint32_t& hi) {
    lo = e4m3x2_to_f16x2_bits(static_cast<uint16_t>(w & 0xFFFFu));
    hi = e4m3x2_to_f16x2_bits(static_cast<uint16_t>((w >> 16) & 0xFFFFu));
}

}  // namespace basalt::backend::cuda::turing

#undef BASALT_T4_HD
