#pragma once

#include "basalt/ggml/ggml.h"
#ifdef ANDESITE_MATCHED_QWEN4
#include "matched_moe.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

// Exercise zero blocks, half-integer ties and alternating 34-byte block alignment.
template<class Project>
void check_matched_q8(uint32_t cols, uint32_t blocks, Project project) {
    constexpr uint32_t rows = 3;
    const uint32_t inner = blocks * 32;
    struct Block {
        ggml_fp16_t d;
        int8_t codes[32];
    };
    static_assert(sizeof(Block) == 34);
    std::mt19937 rng(143);
    std::vector<Block> weights(cols * blocks);
    for (auto& w : weights) {
        w.d = ggml_fp32_to_fp16(float(1 + rng() % 1000) / 100000);
        for (auto& code : w.codes) code = int(rng() % 255) - 127;
    }
    std::vector<double> reference(rows * cols);
    std::vector<float> x(rows * inner), expected(rows * cols), actual(rows * cols);
    for (size_t b = blocks; b < rows * blocks; ++b) {
        const float scale = b == blocks ? 0.125f : float(1 + rng() % 1000) / 3000;
        x[b * 32] = -8 * scale;
        for (size_t i = 1; i < 32; ++i) x[b * 32 + i] = (int(rng() % 16) - 8) * scale;
    }
    for (size_t r = 1; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            float sums[8]{};
            for (size_t b = 0; b < blocks; ++b) {
                const auto& w = weights[c * blocks + b];
                const float* input = x.data() + r * inner + b * 32;
                const float peak = -input[0], inv = 127.f / peak;
                const float d = ggml_fp16_to_fp32(ggml_fp32_to_fp16(peak / 127.f)) * ggml_fp16_to_fp32(w.d);
                for (size_t i = 0; i < 8; ++i) {
                    int dot = 0;
                    for (size_t j = 4 * i; j < 4 * i + 4; ++j)
                        dot += w.codes[j] * int(std::nearbyint(input[j] * inv));
                    reference[r * cols + c] += double(dot) * d;
                    sums[i] = std::fma(float(dot), d, sums[i]);
                }
            }
            for (size_t step = 4; step; step /= 2)
                for (size_t i = 0; i < step; ++i) sums[i] += sums[i + step];
            expected[r * cols + c] = sums[0];
        }
    }
    // Compare each row in isolation with the same row in the full window.
    auto run = [&](auto input, auto output) {
        return project(std::as_bytes(std::span(weights)), inner, cols, input, output);
    };
    run(std::span(x), std::span(actual));
    double peak = 0, relative = 0, us = 0;
    for (size_t r = 0; r < rows; ++r) {
        std::vector<float> single(cols);
        us += run(std::span(x).subspan(r * inner, inner), std::span(single));
#ifdef ANDESITE_MATCHED_QWEN4
        if ((inner == 8192 || (inner == 256 && cols == 8192)) && __builtin_cpu_supports("avx2") &&
            __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) {
            std::vector<float> host(cols);
            const auto* data = reinterpret_cast<const uint8_t*>(weights.data());
            const auto* row = x.data() + r * inner;
            if (inner == 8192)
                basalt::models::qwen4exp::matched::mixer_down(data, std::span<const float, 8192>(row, 8192), host);
            else
                basalt::models::qwen4exp::matched::mixer_gate(data, std::span<const float, 256>(row, 256),
                                                          std::span<float, 8192>(host));
            for (size_t i = 0; i < cols; ++i) {
                const float want = inner == 256 ? 1.f / (1.f + std::exp(-single[i])) : single[i];
                if (host[i] != want) throw std::runtime_error("host mixer differs from device");
            }
        }
#endif
        if (std::memcmp(single.data(), actual.data() + r * cols, cols * sizeof(float)))
            throw std::runtime_error("Q8_0 changed with window size");
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) throw std::runtime_error("Q8_0 FP32 reduction mismatch");
        const double error = std::abs(actual[i] - reference[i]);
        peak = std::max(peak, error);
        if (reference[i]) relative = std::max(relative, error / std::abs(reference[i]));
    }
    std::printf("Q8_0 %u x %u exact FP32, FP64 peak %.9g max relative %.9g, %.2f us %.2f GB/s\n",
                cols, inner, peak, relative, us / rows, weights.size() * sizeof(Block) * rows / (1000 * us));
}

template<class Project>
void check_matched_projections(Project project) {
    check_matched_q8(7, 64, project);
    check_matched_q8(8, 9, project);
    check_matched_q8(9, 10, project);
    check_matched_q8(256, 256, project);
    check_matched_q8(260, 256, project);
    check_matched_q8(8192, 8, project);
}

template<class Project>
void check_tiled_projections(Project project) {
    check_matched_q8(8, 64, project);
    check_matched_q8(520, 128, project);
    check_matched_q8(2048, 128, project);
    check_matched_q8(12352, 64, project);
}
