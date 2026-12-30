// SPDX-License-Identifier: MIT
// Scalar equivalents of ggml/src/ggml-cpu/{vec.cpp,vec.h,simd-mappings.h} at llama.cpp 761b4fd69.
// The exponential polynomial derives from the Arm optimized routine in vec.h.
// Copyright (c) 2023-2026 The ggml authors. See THIRD_PARTY_LICENSES for the MIT license.
#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace row_math {

inline float exp(float x) {
    const float z = std::fma(x, 0x1.715476p+0f, 0x1.8p23f);
    const float n = z - 0x1.8p23f;
    if (std::isnan(x)) return x;
    if (std::abs(n) > 192.f) return x < 0 ? 0.f : std::numeric_limits<float>::infinity();

    const float b = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    const float u = b * b;
    const float p = std::fma(0x1.0e4020p-7f, b, 0x1.573e2ep-5f);
    const float q = std::fma(0x1.555e66p-3f, b, 0x1.fffdb6p-2f);
    const float j = std::fma(std::fma(p, u, q), u, 0x1.ffffecp-1f * b);

    // Split the scale near underflow or overflow.
    auto power = [](int e) { return std::bit_cast<float>(std::uint32_t(e + 127) << 23); };
    if (std::abs(n) > 126.f) {
        const int first = n < 0 ? -125 : 127;
        const float second = power(int(n) - first);
        return std::fma(j, second, second) * power(first);
    }
    const float k = power(int(n));
    return std::fma(j, k, k);
}

inline float sum8(const float* x) {
    return ((x[0] + x[4]) + (x[2] + x[6])) + ((x[1] + x[5]) + (x[3] + x[7]));
}

// Matrix and single-row products use different horizontal reductions.
template<int width, bool even>
__attribute__((target_clones("fma", "default"))) float dot(const float* x, const float* y, int n = 2048) {
    static_assert(width >= 8 && (width & (width - 1)) == 0);
    float acc[width]{};
    // Expose independent lanes to the vectorizer without changing any FMA chain.
    const int full = n / width * width;
    for (int base = 0; base < full; base += width)
        for (int lane = 0; lane < width; ++lane)
            acc[lane] = std::fma(x[base + lane], y[base + lane], acc[lane]);
    for (int i = full; i < n; ++i)
        acc[i - full] = std::fma(x[i], y[i], acc[i - full]);
    for (int span = width / 2; span >= 8; span /= 2)
        for (int i = 0; i < span; ++i) acc[i] += acc[i + span];
    if constexpr (even) return sum8(acc);
    return ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
}

inline float dot1(const float* x, const float* y, int n) {
    int i = n / 32 * 32;
    float sum = dot<32, false>(x, y, i);
    // Complete groups of four products round before accumulation. The final scalar terms fuse.
    for (; i < n / 4 * 4; ++i) {
        const volatile float product = x[i] * y[i];
        sum += product;
    }
    for (; i < n; ++i) sum = std::fma(x[i], y[i], sum);
    return sum;
}

// Store unnormalized probabilities and return the sum for the caller to rescale.
inline double softmax(int n, float* y, const float* x, float peak) {
    double sum = 0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int j = i; j < i + 8; ++j) y[j] = row_math::exp(x[j] - peak);
        sum += sum8(y + i);
    }
    for (; i < n; ++i) {
        y[i] = std::exp(x[i] - peak);
        sum += y[i];
    }
    return sum;
}

inline void silu(int n, float* y, const float* x) {
    const int vector_end = n / 8 * 8;
    for (int i = 0; i < n; ++i) {
        const float e = i < vector_end ? row_math::exp(0.f - x[i]) : std::exp(-x[i]);
        const float s = x[i] / (1.f + e);
        y[i] = s;
    }
}

}  // namespace row_math

namespace basalt::models::qwen4exp::matched {

using row_math::dot1;
using row_math::silu;

inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

inline float scale1(const float* x, int n, float epsilon = 1e-6f) {
    double ss = 0;
    for (int j = 0; j < n; ++j) ss += x[j] * x[j];
    return 1.f / std::sqrt(float(ss / n) + epsilon);
}

}  // namespace basalt::models::qwen4exp::matched
