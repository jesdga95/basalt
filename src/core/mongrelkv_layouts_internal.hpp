// src/core/mongrelkv_layouts_internal.hpp - Shared scalar FP16/byte helpers for MongrelKV layout converters.
#pragma once

#include <cstdint>
#include <cstring>

namespace basalt::core::detail {

inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline int8_t u8_to_i8(uint8_t u) {
    int8_t s = 0;
    std::memcpy(&s, &u, 1u);
    return s;
}

inline bool f16_to_f32_finite_inline(uint16_t h, float& out) {
    if ((h & 0x7C00u) == 0x7C00u) return false;
    const uint32_t sign = static_cast<uint32_t>(h >> 15u) << 31u;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t frac = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t e = 0u;
            uint32_t fl = frac;
            while ((fl & 0x0400u) == 0u) {
                fl <<= 1u;
                ++e;
            }
            fl &= 0x03FFu;
            bits = sign | ((127u - 15u + 1u - e) << 23u) | (fl << 13u);
        }
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (frac << 13u);
    }
    std::memcpy(&out, &bits, sizeof(out));
    return true;
}

// Bit-exact IEEE-754 binary32 -> binary16 round-to-nearest-even matching mk_f32_to_f16_finite().
inline bool f32_to_f16_finite_scalar(float val, uint16_t& out) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &val, sizeof(bits));
    const uint32_t exp = (bits >> 23u) & 0xFFu;
    if (exp == 0xFFu) return false;  // NaN or Inf
    const uint16_t sign = static_cast<uint16_t>(((bits >> 31u) & 1u) << 15u);
    const uint32_t frac = bits & 0x007FFFFFu;
    const int32_t unb = static_cast<int32_t>(exp) - 127 + 15;
    if (unb >= 0x1F) return false;  // overflow
    if (unb <= 0) {
        if (unb < -10) {
            out = sign;
            return true;
        }
        const uint32_t mant = frac | 0x00800000u;
        const unsigned shift = static_cast<unsigned>(14 - unb);
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t out_mant = mant >> shift;
        const uint32_t rem = mant & rem_mask;
        if (rem > half_lsb || (rem == half_lsb && (out_mant & 1u) == 1u)) {
            out_mant += 1u;
        }
        out = static_cast<uint16_t>(sign | static_cast<uint16_t>(out_mant));
        return true;
    }
    uint16_t h_exp = static_cast<uint16_t>(unb);
    uint16_t h_frac = static_cast<uint16_t>(frac >> 13u);
    const uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_frac & 1u) == 1u)) {
        h_frac = static_cast<uint16_t>(h_frac + 1u);
        if (h_frac == 0x0400u) {
            h_frac = 0u;
            h_exp = static_cast<uint16_t>(h_exp + 1u);
            if (h_exp >= 0x1Fu) return false;
        }
    }
    out = static_cast<uint16_t>(sign | static_cast<uint16_t>(h_exp << 10u) | h_frac);
    return true;
}

bool f32_to_f16_finite_row(const float* src, int n, uint16_t* dst);

}  // namespace basalt::core::detail
