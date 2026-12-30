#pragma once

#include "basalt/artifact/dequant.hpp"

namespace qwen4_reference {
using Real = std::vector<double>;

inline Real project(const uint8_t* weights, const Real& x, size_t outputs) {
    Real y(outputs);
    for (double& sum : y) {
        for (size_t k = 0; k < x.size(); k += 32) {
            float w[32];
            basalt::dequantize_q8_0(weights, w);
            weights += 34;
            for (int j = 0; j < 32; ++j) sum += w[j] * x[k + j];
        }
    }
    return y;
}

inline void mix(const std::vector<float>& x, const float* gamma, const uint8_t* down, const uint8_t* up,
                Real& mixed, Real& inject) {
    constexpr size_t streams = 4, width = 2048, wide = streams * width;
    const size_t rows = x.size() / wide;
    mixed.assign(rows * width, 0);
    inject.resize(rows * streams);

    for (size_t r = 0; r < rows; ++r) {
        Real norm(wide);
        for (size_t h = 0; h < streams; ++h) {
            double ss = 0;
            for (size_t j = 0; j < width; ++j) {
                const double v = x[r * wide + h * width + j];
                ss += v * v;
            }
            for (size_t j = h * width; j < (h + 1) * width; ++j)
                norm[j] = double(x[r * wide + j]) * gamma[j] / std::sqrt(ss / width + 1e-6);
        }
        auto logits = project(down, norm, 260);
        Real low(logits.begin(), logits.begin() + 256);
        for (auto& v : low) v = v / 4 / (1 + std::exp(-v / 4));
        const auto gate = project(up, low, wide);
        for (size_t i = 0; i < wide; ++i) {
            const auto c = r * width + i % width;
            mixed[c] += norm[i] / (1 + std::exp(-gate[i])) / 4;
        }
        for (size_t h = 0; h < streams; ++h)
            inject[r * streams + h] = 2 / (1 + std::exp(-logits[256 + h] / 4));
    }
}

inline Real combine(const std::vector<float>& x, const Real& inject, const Real& block) {
    Real combined(x.begin(), x.end());
    for (size_t i = 0; i < x.size(); ++i)
        combined[i] += block[i / 8192 * 2048 + i % 2048] * inject[i / 2048];
    return combined;
}
}  // namespace qwen4_reference
