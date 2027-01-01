// src/core/loader_convert.hpp - format conversion and BF16 quantization helpers for loader.cpp.
// Included inside namespace basalt::core in loader.cpp.
#pragma once

namespace {

constexpr uint64_t kAlign = 4096;

uint64_t round_up(uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

/// `out` bytes of destination for the file bytes [0, x) of an item of `bytes` whose bar count is `count`; exact at both ends.
uint64_t scaled(uint64_t count, uint64_t x, uint64_t bytes) {
    if (x >= bytes) return count;
    return (uint64_t) ((long double) count * (long double) x / (long double) bytes);
}

void convert(Conv conv, const uint8_t* src, uint64_t n, uint8_t* out) {
    switch (conv) {
        case Conv::Copy: std::memcpy(out, src, (size_t) n); break;
        case Conv::Bf16High:   // the high half of the f32 image is the bf16 encoding
            for (uint64_t i = 0; i < n / 4; ++i) std::memcpy(out + i * 2, src + i * 4 + 2, 2);
            break;
        case Conv::ToF16:
            for (uint64_t i = 0; i < n / 4; ++i) {
                float v;
                std::memcpy(&v, src + i * 4, 4);
                const uint16_t h = basalt::kernels::f16_from_f32(v);
                std::memcpy(out + i * 2, &h, 2);
            }
            break;
        case Conv::WidenF16:
            for (uint64_t i = 0; i < n / 2; ++i) {
                uint16_t h;
                std::memcpy(&h, src + i * 2, 2);
                const float v = basalt::kernels::f32_from_f16(h);
                std::memcpy(out + i * 4, &v, 4);
            }
            break;
        case Conv::Bf16ToF32:
            for (uint64_t i = 0; i < n / 2; ++i) {
                uint16_t h;
                std::memcpy(&h, src + i * 2, 2);
                const uint32_t v = (uint32_t) h << 16;
                std::memcpy(out + i * 4, &v, 4);
            }
            break;
        case Conv::Bf16ToQ8_0: {
            uint16_t h[32];
            for (uint64_t b = 0; b < n / 64; ++b) {
                std::memcpy(h, src + b * 64, 64);
                quantize_bf16_q8_0(h, 32, out + b * 34);
            }
            break;
        }
        case Conv::Bf16ToQ4_0: {
            uint16_t h[32];
            for (uint64_t b = 0; b < n / 64; ++b) {
                std::memcpy(h, src + b * 64, 64);
                quantize_bf16_q4_0(h, 32, out + b * 18);
            }
            break;
        }
    }
}

uint64_t conv_unit(Conv c) {   // the bytes of one source element (of a block, for a block format)
    switch (c) {
        case Conv::Bf16High:
        case Conv::ToF16: return 4;
        case Conv::WidenF16:
        case Conv::Bf16ToF32: return 2;
        case Conv::Bf16ToQ8_0:
        case Conv::Bf16ToQ4_0: return 64;
        default: return 1;
    }
}

}  // namespace

uint64_t conv_out_bytes(Conv conv, uint64_t in) {
    switch (conv) {
        case Conv::Bf16High:
        case Conv::ToF16: return in / 2;
        case Conv::WidenF16:
        case Conv::Bf16ToF32: return in * 2;
        case Conv::Bf16ToQ8_0: return in / 64 * 34;
        case Conv::Bf16ToQ4_0: return in / 64 * 18;
        default: return in;
    }
}

void quantize_bf16_q8_0(const uint16_t* bf16, uint64_t n, uint8_t* blocks) {
    for (uint64_t b = 0; b < n / 32; ++b) {
        float x[32], amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const uint32_t u = (uint32_t) bf16[b * 32 + (uint64_t) i] << 16;
            std::memcpy(&x[i], &u, 4);
            amax = std::max(amax, std::fabs(x[i]));
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = blocks + b * 34;
        const uint16_t dh = basalt::kernels::f16_from_f32(d);
        std::memcpy(o, &dh, 2);
        for (int i = 0; i < 32; ++i) o[2 + i] = (uint8_t) (int8_t) std::round(x[i] * id);
    }
}

void quantize_bf16_q4_0(const uint16_t* bf16, uint64_t n, uint8_t* blocks) {
    for (uint64_t b = 0; b < n / 32; ++b) {
        float x[32], amax = 0.0f, m = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const uint32_t u = (uint32_t) bf16[b * 32 + (uint64_t) i] << 16;
            std::memcpy(&x[i], &u, 4);
            if (amax < std::fabs(x[i])) {
                amax = std::fabs(x[i]);
                m = x[i];
            }
        }
        const float d = m / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = blocks + b * 18;
        const uint16_t dh = basalt::kernels::f16_from_f32(d);
        std::memcpy(o, &dh, 2);
        for (int i = 0; i < 16; ++i) {
            const int lo = std::min(15, (int) (int8_t) (x[i] * id + 8.5f));
            const int hi = std::min(15, (int) (int8_t) (x[16 + i] * id + 8.5f));
            o[2 + i] = (uint8_t) (lo | (hi << 4));
        }
    }
}

