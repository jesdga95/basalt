// tests/models/qwen4exp/kernels/nvfp4_oracle.hpp - the plain CPU reference for an NVFP4 KV block (`--kv nvfp4`).
//
// One 18-byte block_q4_0 slot holds two groups of 16 values: an E4M3 scale byte each (d = d0 | d1 << 8) and one
// E2M1 nibble per value (qs[j] = code j | code (j + 16) << 4). The encoder mirrors kv4_group_scale / kv4_group_code
// (kv_fp4.cuh) in float arithmetic, and the decoder mirrors what the gather and the attention kernels read back.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"

#include <cuda_fp16.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace nvfp4 {

// An E4M3 code's value: 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits. Every one is exact in fp32.
inline float e4m3_value(uint32_t code) {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (uint32_t c = 0; c < 256; ++c) {
            const int sign = (int) (c >> 7) & 1, e = (int) ((c >> 3) & 15), m = (int) (c & 7);
            const double mag = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
            t[c] = (float) (sign ? -mag : mag);
        }
        return t;
    }();
    return table[code & 0xffu];
}

// The nearest E4M3 code to |v|, ties to even, saturating at 448: the codebook's parity is its mantissa's, so a tie
// rounds to the even code, which is __nv_cvt_float_to_fp8's rule.
inline uint32_t e4m3_magnitude_code(float v) {
    const float a = std::fabs(v);
    if (!(a < 448.0f)) return 0x7e;   // 448 itself, everything above it, and NaN
    if (a == 0.0f) return 0;
    uint32_t bits;
    std::memcpy(&bits, &a, sizeof bits);
    int e = (int) ((bits >> 23) & 0xffu) - 127;   // floor(log2 a)
    if (e < -6) {                                 // subnormal: steps of 2^-9, code 8 the smallest normal
        const int m = (int) std::nearbyint((double) a * 512.0);
        return (uint32_t) (m > 8 ? 8 : m);
    }
    int m = (int) std::nearbyint(((double) a / std::ldexp(1.0, e) - 1.0) * 8.0);
    if (m == 8) { m = 0; ++e; }
    if (e + 7 >= 16) return 0x7e;
    return (uint32_t) (((e + 7) << 3) | m);
}

// The same answer by search over the codebook, for the test to check the arithmetic above against.
inline uint32_t e4m3_magnitude_code_by_search(float v) {
    const double a = std::fabs((double) v);
    if (!(a < 448.0)) return 0x7e;
    uint32_t best = 0;
    double best_d = 1e300;
    for (uint32_t c = 0; c <= 0x7e; ++c) {
        const double d = std::fabs((double) e4m3_value(c) - a);
        if (d < best_d || (d == best_d && (c & 1u) == 0)) { best_d = d; best = c; }
    }
    return best;
}

// An E2M1 code's value times 2^-14, built exactly as kv4_e2m1_value14 builds it.
inline float e2m1_value14(uint32_t c) {
    return __half2float(__ushort_as_half((unsigned short) (((c & 8u) << 12) | ((c & 7u) << 9))));
}

// kv4_e2m1_code: the nearest E2M1 code (0 .5 1 1.5 2 3 4 6), ties to even, bit 3 the sign.
inline uint32_t e2m1_code(float v) {
    const float a = std::fabs(v);
    uint32_t m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return m | ((std::signbit(v) ? 1u : 0u) << 3);
}

// The block an append kernel writes for these 32 values: two E4M3 group scales and 32 E2M1 nibbles.
inline void block_from_values(const float* x, basalt::kernels::block_q4_0& blk) {
    uint32_t sc[2] = {0, 0}, code[32] = {0};
    for (int g = 0; g < 2; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) amax = std::fmax(amax, std::fabs(x[g * 16 + i]));
        sc[g] = e4m3_magnitude_code(std::fmax(amax, 6.0f * 0.001953125f) / 6.0f);
        const float s = e4m3_value(sc[g]);
        for (int i = 0; i < 16; ++i)
            code[g * 16 + i] = e2m1_code(std::fmin(std::fmax(x[g * 16 + i] / s, -6.0f), 6.0f));
    }
    blk.d = (uint16_t) (sc[0] | (sc[1] << 8));
    for (int j = 0; j < 16; ++j) blk.qs[j] = (uint8_t) (code[j] | (code[j + 16] << 4));
}

// The value a reader decodes for element d of the block: its group's scale times its E2M1 code.
inline double value_of(const basalt::kernels::block_q4_0& blk, int d) {
    const int j = d & 15;
    const double s = (double) e4m3_value(d < 16 ? (blk.d & 0xffu) : (blk.d >> 8)) * 16384.0;
    const uint32_t nibble = d < 16 ? (blk.qs[j] & 0x0Fu) : (uint32_t) (blk.qs[j] >> 4);
    return s * (double) e2m1_value14(nibble);
}

}  // namespace nvfp4
