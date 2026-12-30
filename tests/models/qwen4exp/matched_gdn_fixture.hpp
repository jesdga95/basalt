#pragma once

#include "matched_math.hpp"
#include "matched_attention.hpp"
#include <chrono>
#include <cstring>
#include "models/qwen4exp/gguf_session.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <cstdio>
#include <random>
#include <span>
#include <vector>

// Compare both reduction orders with the original lane-by-lane implementation.
template<int width, bool even>
void check_matched_dot() {
    std::mt19937 rng(8472);
    std::array<float, 2048> x, y;
    std::uniform_real_distribution<float> sample(-1, 1);
    for (auto& a : x) a = sample(rng);
    for (auto& a : y) a = sample(rng);
    double peak = 0, relative = 0;
    for (int n : {1, 7, 8, 31, 32, 33, 128, 255, 1024, 2047, 2048}) {
        float acc[width]{};
        double ref = 0;
        for (int i = 0; i < n; ++i) {
            acc[i % width] = std::fma(x[i], y[i], acc[i % width]);
            ref += double(x[i]) * y[i];
        }
        for (int span = width / 2; span >= 8; span /= 2)
            for (int i = 0; i < span; ++i) acc[i] += acc[i + span];
        const float prior = even ? row_math::sum8(acc) :
            ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
        const float value = row_math::dot<width, even>(x.data(), y.data(), n);
        if (std::bit_cast<uint32_t>(prior) != std::bit_cast<uint32_t>(value))
            throw std::runtime_error("matched dot changed reduction");
        const double error = std::abs(value - ref);
        peak = std::max(peak, error);
        relative = std::max(relative, error / std::max(1e-12, std::abs(ref)));
    }
    std::printf("dot width %d exact vs prior, double max abs %.9g rel %.9g\n", width, peak, relative);
}

// Exercise persistence across dispatches with nonzero initial state and changing inputs.
template<class Arena, class Dispatch>
void check_matched_gdn(Arena& arena, uint64_t alignment, Dispatch dispatch) {
    using namespace basalt::models::qwen4exp;
    check_matched_dot<8, true>();
    check_matched_dot<32, false>();
    constexpr size_t size = GgufSessionConfig::state_size;
    std::vector<float> expected(size + 4096), actual(expected.size());
    std::vector<double> reference(expected.size());
    std::array<float, 8192 + 64> x;
    auto gates = std::span(x).subspan(8192);
    std::mt19937 rng(12345);
    auto sample = [&] { return (int(rng() % 2049) - 1024) * 0.0001f; };
    for (size_t i = 0; i < size; ++i) reference[i] = expected[i] = sample();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        std::array<float, 8192> input, scalar;
        std::uniform_real_distribution<float> dist(-15, 15);
        std::mt19937 gen(672);
        for (auto& v : input) v = dist(gen);
        input[0] = -100; input[1] = 100; input[2] = -0.f; input[3] = 0.f;
        row_math::silu(8192, scalar.data(), input.data());
        auto simd = input;
        matched::silu_channels(simd.data());
        if (std::memcmp(scalar.data(), simd.data(), sizeof(simd)))
            throw std::runtime_error("GDN SiLU differs from scalar");
        double peak_abs = 0, peak_rel = 0;
        for (size_t i = 0; i < input.size(); ++i) {
            const double ref = input[i] / (1. + std::exp(-double(input[i])));
            const double err = std::abs(simd[i] - ref);
            peak_abs = std::max(peak_abs, err);
            if (ref) peak_rel = std::max(peak_rel, err / std::abs(ref));
        }
        const auto start = std::chrono::steady_clock::now();
        for (int repeat = 0; repeat < 128; ++repeat) {
            simd = input;
            matched::silu_channels(simd.data());
        }
        const double elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        std::printf("SiLU exact scalar, FP64 peak %.9g max relative %.9g, %.3f us including copy\n",
                    peak_abs, peak_rel, elapsed / 128);
    }
    const auto state = arena.allocate(expected.size() * sizeof(float), alignment);
    arena.upload(state, expected.data(), state.size());
    double peak = 0, error = 0, norm = 0, us = 0;
    for (int t = 0; t < 4; ++t) {
        for (auto& v : std::span(x).first(8192)) v = sample();
        for (auto& v : gates) v = .875f + sample();
        us += dispatch(std::span(x), state, std::span(actual).subspan(size));
        arena.download(state, actual.data(), size * sizeof(float));
        for (size_t col = 0; col < 4096; ++col) {
            const size_t h = col / 128;
            const float* q = x.data() + (h % 16) * 128;
            const float* k = q + 2048;
            float p[128];
            double pred = 0, value = 0;
            for (int j = 0; j < 128; ++j) {
                const size_t i = j * 4096 + col;
                p[j] = expected[i] * gates[32 + h];
                reference[i] *= gates[32 + h];
                pred += reference[i] * k[j];
            }
            const float delta = (x[4096 + col] - matched::dot1(p, k, 128)) * gates[h];
            const double precise = (x[4096 + col] - pred) * gates[h];
            for (int j = 0; j < 128; ++j) {
                const size_t i = j * 4096 + col;
                expected[i] = p[j] = std::fma(k[j], delta, p[j]);
                reference[i] += k[j] * precise;
                value += reference[i] * q[j];
            }
            expected[size + col] = matched::dot1(p, q, 128) * (1.f / std::sqrt(128.f));
            reference[size + col] = value / std::sqrt(128.);
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            if (actual[i] != expected[i])
                throw std::runtime_error("matched GDN differs at step " + std::to_string(t) + " index " + std::to_string(i));
            const double diff = actual[i] - reference[i];
            peak = std::max(peak, std::abs(diff));
            error += diff * diff;
            norm += reference[i] * reference[i];
        }
    }
    std::printf("matched GDN exact FP32, FP64 peak %.9g relative L2 %.9g, %.2f us per step\n",
                peak, std::sqrt(error / norm), us / 4);
    if (peak > 1e-6 || !(error < 1e-12 * norm)) throw std::runtime_error("GDN FP64 mismatch");
}

// Compare every output row and the final state across different dispatch cuts.
template<class Arena, class Single, class Chunk>
void check_gdn_chunk(Arena& arena, uint64_t alignment, Single single, Chunk chunk) {
    using namespace basalt::models::qwen4exp;
    constexpr size_t state_size = GgufSessionConfig::state_size;
    constexpr size_t row_size = 8256, width = 4096, rows = 12;
    std::mt19937 rng(68432);
    std::uniform_real_distribution<float> sample(-0.125f, 0.125f);
    std::vector<float> initial(state_size), serial(rows * width), batched(serial.size());
    std::vector<float> expected(state_size), actual(state_size), inputs(rows * row_size);
    for (auto& value : initial) value = sample(rng);
    for (size_t t = 0; t < rows; ++t) {
        for (size_t i = 0; i < row_size; ++i)
            inputs[t * row_size + i] = (i < 8192 ? 0.f : 0.875f) + sample(rng);
    }
    const auto state = arena.allocate((state_size + width) * sizeof(float), alignment);
    arena.upload(state, initial.data(), initial.size() * sizeof(float));
    const auto start = std::chrono::steady_clock::now();
    for (size_t t = 0; t < rows; ++t)
        single(std::span(inputs).subspan(t * row_size, row_size), state, std::span(serial).subspan(t * width, width));
    const auto elapsed = [&](auto begin) {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
    };
    const double single_us = elapsed(start);
    arena.download(state, expected.data(), expected.size() * sizeof(float));
    for (uint32_t count : {1, 2, 3, 4, 6, 12}) {
        arena.upload(state, initial.data(), initial.size() * sizeof(float));
        const auto begin = std::chrono::steady_clock::now();
        for (size_t t = 0; t < rows; t += count)
            chunk(std::span(inputs).subspan(t * row_size, count * row_size), state,
                  std::span(batched).subspan(t * width, count * width), count);
        const double us = elapsed(begin);
        arena.download(state, actual.data(), actual.size() * sizeof(float));
        if (std::memcmp(batched.data(), serial.data(), serial.size() * sizeof(float)) ||
            std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(float)))
            throw std::runtime_error("GDN chunk changed output or state at width " + std::to_string(count));
        const double state_gbs = 2. * state_size * sizeof(float) * count / (us / (rows / count)) / 1000.;
        std::printf("GDN chunk %u exact vs single, %.2f us/dispatch, %.2f us/row, %.2f GB/s of state traffic (logical); single %.2f us/row\n",
                    count, us / (rows / count), us / rows, state_gbs, single_us / rows);
    }
}

template<class Arena, class Single, class Verify>
void check_gdn_verification(Arena& arena, uint64_t alignment, Single single, Verify verify_pair) {
    using namespace basalt::models::qwen4exp;
    constexpr size_t state_size = GgufSessionConfig::state_size, width = 4096, row = 8256;
    constexpr size_t stride = (state_size + width) * sizeof(float);
    const auto serial = arena.allocate(stride, alignment);
    const auto states = arena.allocate(2 * stride, alignment);
    std::mt19937 rng(7234);
    std::uniform_real_distribution<float> sample(-0.125f, 0.125f);
    std::vector<float> initial(state_size), expected(state_size), actual(state_size);
    std::array<float, 2 * row> inputs;
    std::array<float, 2 * width> expected_output, output;
    for (auto& v : initial) v = sample(rng);
    for (size_t i = 0; i < inputs.size(); ++i) inputs[i] = (i % row < 8192 ? 0.f : 0.875f) + sample(rng);
    for (uint32_t bank : {0, 1}) {
        const auto active = arena.slice(states, bank * stride, stride);
        const auto checkpoint = arena.slice(states, (bank ^ 1) * stride, stride);
        arena.upload(serial, initial.data(), initial.size() * sizeof(float));
        arena.upload(active, initial.data(), initial.size() * sizeof(float));
        const auto start = std::chrono::steady_clock::now();
        verify_pair(std::span(inputs), states, std::span(output), bank);
        const double us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - start).count();
        single(std::span(inputs).first(row), serial, std::span(expected_output).first(width));
        arena.download(serial, expected.data(), expected.size() * sizeof(float));
        arena.download(checkpoint, actual.data(), actual.size() * sizeof(float));
        if (std::memcmp(expected.data(), actual.data(), state_size * sizeof(float)))
            throw std::runtime_error("GDN verification checkpoint differs from first row");
        single(std::span(inputs).last(row), serial, std::span(expected_output).last(width));
        arena.download(serial, expected.data(), expected.size() * sizeof(float));
        arena.download(active, actual.data(), actual.size() * sizeof(float));
        if (std::memcmp(expected.data(), actual.data(), state_size * sizeof(float)) ||
            std::memcmp(expected_output.data(), output.data(), sizeof(output)))
            throw std::runtime_error("GDN verification outputs or final state differ from serial");
        std::printf("GDN verification bank %u exact vs serial, %.2f us, %.2f GB/s of logical state traffic\n",
                    bank, us, 5. * state_size * sizeof(float) / us / 1000.);
    }
}
