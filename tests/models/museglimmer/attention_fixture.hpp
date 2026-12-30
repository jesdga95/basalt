#pragma once

#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace muse_fixture {
namespace k = basalt::kernels;
namespace muse = basalt::models::museglimmer;
using Values = std::vector<float>;
constexpr uint32_t D = muse::kHeadDim, Q = muse::kMaxHeads * D, K = 2 * D, R = 2 * (Q + K);
constexpr float eps = 1e-5f, scale = 3.87f;
static_assert(Q == 4096 && K == 256);

inline void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

template<class F> void refused(F f) {
    try {
        f();
    } catch (const std::out_of_range&) {
        return;
    }
    throw std::runtime_error("invalid attention range accepted");
}

inline Values random_values(size_t n, float amplitude = 1.f) {
    std::mt19937 rng(1234 + n);
    std::uniform_real_distribution<float> dist(-amplitude, amplitude);
    Values values(n);
    for (auto& x : values) x = dist(rng);
    return values;
}

// Keep chronological values independent of the circular storage under test.
template<class Attention>
Values encode(const Values& kv, uint32_t capacity, std::vector<uint8_t>& expected, typename Attention::Format format) {
    using Format = typename Attention::Format;
    const auto cell = Attention::cell_bytes(format);
    Values decoded(kv.size());
    for (size_t i = 0; i < kv.size(); i += (format == Format::Q4_0 ? 32 : 64)) {
        const auto token = i / (2 * K), plane = i / K % 2, channel = i % K;
        auto* bytes = expected.data() + (plane * capacity + token % capacity) * cell;
        if (format == Format::Q4_0) {
            auto* block = bytes + channel / 32 * 18;
            float peak = 0;
            for (int j = 0; j < 32; ++j) {
                const float x = kv[i + j];
                if (std::abs(x) > std::abs(peak) || (std::abs(x) == std::abs(peak) && x > peak)) peak = x;
            }
            const float d = peak / -8.f;
            const auto bits = k::f16_from_f32(d);
            std::memcpy(block, &bits, 2);
            const float inv = d == 0 ? 0 : 1.f / d;
            auto code = [&](int j) { return std::clamp(int(std::fma(kv[i + j], inv, 8.5f)), 0, 15); };
            for (int j = 0; j < 16; ++j) block[j + 2] = uint8_t(code(j) | (code(j + 16) << 4));
            basalt::dequantize_q4_0(block, decoded.data() + i);
            continue;
        }
        float peak = 0;
        for (int j = 0; j < 64; ++j) peak = std::max(peak, std::abs(kv[i + j]));
        const uint16_t bits = k::f16_from_f32(peak / 127.f);
        std::memcpy(bytes + K + channel / 64 * 2, &bits, sizeof(bits));
        const float step = k::f32_from_f16(bits), inv = step > 0 ? 1.f / step : 0;
        for (int j = 0; j < 64; ++j) {
            const int q = std::clamp(int(std::nearbyint(kv[i + j] * inv)), -127, 127);
            bytes[channel + j] = uint8_t(q);
            decoded[i + j] = float(q) * step;
        }
    }
    return decoded;
}

struct Errors {
    double max_abs = 0, max_rel = 0, worst_ref = 0, sum = 0, norm = 0;
    void add(double ref, double got) {
        const double diff = std::abs(ref - got);
        require(std::isfinite(diff), "nonfinite attention result");
        max_abs = std::max(max_abs, diff);
        if (ref && diff / std::abs(ref) > max_rel) {
            max_rel = diff / std::abs(ref);
            worst_ref = ref;
        }
        sum += diff * diff;
        norm += ref * ref;
    }
    void check(const char* name, double abs_limit, double rms_limit) const {
        const double rel = std::sqrt(sum / std::max(norm, 1e-300));
        std::printf("%s max_abs=%.6g max_rel=%.6g at %.8g relative_L2=%.6g\n", name, max_abs, max_rel, worst_ref, rel);
        require(max_abs < abs_limit && rel < rms_limit, "attention parity failed");
    }
};

inline void reference(const Values& qg, const Values& kv, const Values& result, uint32_t start, uint32_t window,
               Errors& errors) {
    for (size_t row = 0; row < result.size() / Q; ++row) {
        const size_t end = start + row + 1, first = window && end > window ? end - window : 0;
        std::vector<double> scores(end - first);
        for (size_t h = 0; h < Q / D; ++h) {
            const auto* q = qg.data() + 2 * row * Q + h * D;
            const auto* key = kv.data() + h / 16 * D + first * 2 * K;
            for (size_t j = 0; j < scores.size(); ++j) {
                double dot = 0;
                for (size_t d = 0; d < D; ++d) dot += double(q[d]) * key[2 * j * K + d];
                scores[j] = dot;
            }
            const double peak = *std::max_element(scores.begin(), scores.end());
            double denom = 0, weighted[D]{};
            for (size_t j = 0; j < scores.size(); ++j) {
                const double weight = std::exp(scores[j] - peak);
                denom += weight;
                const auto* value = key + 2 * j * K + K;
                for (size_t d = 0; d < D; ++d) weighted[d] += weight * value[d];
            }
            for (size_t d = 0; d < D; ++d)
                errors.add(weighted[d] / denom / (1 + std::exp(-double(q[Q + d]))), result[row * Q + h * D + d]);
        }
    }
}

template<class Backend>
void cache_case(const Backend& backend, uint32_t capacity, uint32_t window, uint32_t start,
                uint32_t rows, typename Backend::Attention::Format format) {
    using Attention = typename Backend::Attention;
    const auto cell = Attention::cell_bytes(format);
    const auto total = start + rows;
    auto kv = random_values(total * 2 * K, 2);
    std::fill_n(kv.begin(), 64, 0.f);
    std::fill_n(kv.begin() + 64, 64, 0x1p-20f);
    kv[96] = -8.f;
    kv[112] = 8.f;
    kv[128] = 127.f;
    kv[129] = 2.5f;
    kv[130] = -3.5f;
    auto qg = random_values(rows * 2 * Q, 0.25f);
    std::vector<uint8_t> expected(2 * capacity * cell, 0xa5), actual(expected);
    auto decoded = encode<Attention>(kv, capacity, expected, format);
    Values result(rows * Q);
    auto arena = backend.arena(actual.size() + 4 * (kv.size() + qg.size() + result.size()) + backend.alignment * 4);
    const auto cache = arena.allocate(actual.size(), backend.alignment);
    const auto input = arena.allocate(kv.size() * 4, backend.alignment);
    const auto query = arena.allocate(qg.size() * 4, backend.alignment);
    const auto output = arena.allocate(result.size() * 4, backend.alignment);
    arena.upload(cache, actual.data(), actual.size());
    arena.upload(input, kv.data(), input.size());
    arena.upload(query, qg.data(), query.size());
    auto layer = backend.layer(arena, cache, capacity, window, format);
    refused([&] { layer.attend(query, output, 1); });
    refused([&] { layer.append(input, 0); });
    refused([&] { layer.append(input, window ? capacity - window + 2 : capacity + 1); });
    for (uint32_t i = 0; i < start;) {
        const auto n = std::min(2048u, start - i);
        layer.append(arena.slice(input, i * 2 * K * 4, n * 2 * K * 4), n);
        i += n;
    }
    const double write = layer.append(arena.slice(input, start * 2 * K * 4, rows * 2 * K * 4), rows);
    if (!window && total == capacity) refused([&] { layer.append(input, 1); });
    require(layer.position() == total, "cache position mismatch");
    arena.download(cache, actual.data(), actual.size());
    if (actual != expected) {
        const auto at = std::mismatch(actual.begin(), actual.end(), expected.begin()).first - actual.begin();
        std::printf("cache byte %td expected %u got %u\n", at, expected[at], actual[at]);
        throw std::runtime_error("KV cell mismatch");
    }
    const double attention = layer.attend(query, output, rows);
    arena.download(output, result.data(), output.size());
    std::printf("window=%u start=%u rows=%u write=%.2f us attention=%.2f us\n", window, start, rows, write, attention);
    Errors direct, rounded;
    reference(qg, decoded, result, start, window, direct);
    direct.check("FP32 dequant", 2e-5, 1e-5);
    for (auto& v : decoded) v = k::f32_from_f16(k::f16_from_f32(v));
    reference(qg, decoded, result, start, window, rounded);
    rounded.check("FP16 dequant", 2e-2, 2e-3);
    const auto last = arena.slice(query, (rows - 1) * 2 * Q * 4, 2 * Q * 4);
    layer.attend(last, output, 1);
    Values single(Q);
    arena.download(output, single.data(), Q * 4);
    require(!std::memcmp(single.data(), result.data() + (rows - 1) * Q, Q * 4), "single decode changed output");
    layer.reset();
    refused([&] { layer.attend(query, output, 1); });
}

// Start with the projected Q/gate/K/V layout and compare the whole call with
// the same prefix split into differently sized prompt and decode calls.
template<class Backend>
void prompt_case(const Backend& backend, uint32_t window, typename Backend::Attention::Format format) {
    using Attention = typename Backend::Attention;
    const auto cell = Attention::cell_bytes(format);
    constexpr uint32_t rows = 131;
    const auto capacity = window ? 4128u : rows;
    auto input = random_values(rows * R);
    std::fill_n(input.data() + R, R, 0.f);
    Values angles(rows * D);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t i = 0; i < D / 2; ++i) {
            const double a = r * std::pow(500000.0, -2.0 * i / D);
            angles[r * D + 2 * i] = float(std::cos(a));
            angles[r * D + 2 * i + 1] = float(std::sin(a));
        }
    }
    const uint64_t cache_bytes = 2 * capacity * cell;
    auto arena = backend.arena(cache_bytes + 4 * rows * (2 * R + D + Q) + backend.alignment * 5);
    const auto cache = arena.allocate(cache_bytes, backend.alignment);
    const auto raw = arena.allocate(rows * R * 4, backend.alignment);
    const auto rope = arena.allocate(rows * D * 4, backend.alignment);
    const auto scratch = arena.allocate(rows * R * 4, backend.alignment);
    const auto output = arena.allocate(rows * Q * 4, backend.alignment);
    auto layer = backend.layer(arena, cache, capacity, window, format);
    auto forward = [&](uint32_t count, float* dst) {
        const auto start = layer.position();
        arena.upload(raw, input.data() + start * R, count * R * 4);
        arena.upload(rope, angles.data() + start * D, count * D * 4);
        layer.forward(raw, rope, scratch, output, count, eps, scale);
        arena.download(output, dst, count * Q * 4);
    };
    Values result(rows * Q), prepared(rows * R);
    forward(rows, result.data());
    arena.download(scratch, prepared.data(), scratch.size());
    Errors prep;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t h = 0; h < 34; ++h) {
            const bool query = h < 32;
            const auto* x = input.data() + r * R + (query ? h * D : 2 * Q + (h - 32) * D);
            const auto* v = prepared.data() + (query ? r * 2 * Q + h * D :
                                               rows * 2 * Q + r * 2 * K + (h - 32) * D);
            const auto stride = query ? Q : K;
            require(!std::memcmp(x + stride, v + stride, D * 4), "gate or value changed");
            double sum = 0;
            for (uint32_t d = 0; d < D; ++d) sum += double(x[d]) * x[d];
            const double factor = (query ? scale / std::sqrt(double(D)) : 1.0) / std::sqrt(sum / D + eps);
            for (uint32_t d = 0; d < D; ++d) {
                const auto i = r * D + 2 * (d % (D / 2));
                const double partner = d < D / 2 ? -x[d + D / 2] : x[d - D / 2];
                const double z = window ? double(x[d]) * angles[i] + partner * angles[i + 1] : x[d];
                prep.add(factor * z, v[d]);
            }
        }
    }
    prep.check("prepared Q/K", 2e-6, 1e-6);
    const auto split = prepared.begin() + rows * 2 * Q;
    std::vector<uint8_t> bytes(cache_bytes);
    const auto decoded = encode<Attention>(Values(split, prepared.end()), capacity, bytes, format);
    std::vector<uint8_t> actual(cache_bytes);
    arena.download(cache, actual.data(), cache_bytes);
    for (size_t i = 0; i < bytes.size(); ++i) {
        if ((i / cell) % capacity < rows && bytes[i] != actual[i]) {
            std::printf("mismatch %zu expected %u got %u\n", i, bytes[i], actual[i]);
            throw std::runtime_error("prepared KV mismatch");
        }
    }
    Errors full;
    reference(Values(prepared.begin(), split), decoded, result, 0, window, full);
    full.check("prepared attention", 2e-5, 1e-5);

    layer.reset();
    Values chunked(rows * Q);
    for (uint32_t count : {1u, 63u, 64u, 2u, 1u}) forward(count, chunked.data() + layer.position() * Q);
    require(layer.position() == rows && !std::memcmp(chunked.data(), result.data(), output.size()),
            "prompt chunking changed attention bits");
    layer.reset();
    std::fill_n(input.begin(), R, 0.f);
    forward(1, chunked.data());
    require(std::all_of(chunked.begin(), chunked.begin() + Q, [](float v) { return v == 0; }),
            "reset retained stale cache entries");
}

template<class Backend>
void run(const Backend& backend) {
    using Attention = typename Backend::Attention;
    using Format = typename Attention::Format;
    static_assert(Attention::cell_bytes(Format::Q4_0) == 144);
    static_assert(Attention::cell_bytes(Format::Int8) == 272);
    for (auto format : {Format::Int8, Format::Q4_0}) {
        std::puts(format == Format::Q4_0 ? "Q4_0" : "INT8");
        prompt_case(backend, 0, format);
        prompt_case(backend, 2048, format);
        cache_case(backend, 128, 0, 0, 5, format);
        cache_case(backend, 2048, 0, 2032, 16, format);
        cache_case(backend, 4160, 0, 4089, 16, format);
        cache_case(backend, 4128, 2048, 4120, 16, format);
        if (format == Format::Q4_0) cache_case(backend, 200000, 0, 199999, 1, format);
    }
}

}  // namespace muse_fixture
