#include "hc_reference.hpp"
#include "vulkan_dispatch.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/models/qwen4exp/vulkan_hc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace {
using Values = std::vector<float>;
using Real = std::vector<double>;
using Hc = basalt::models::qwen4exp::VulkanHc;

void check(const char* name, const Values& actual, const Real& expected, double us) {
    double absolute = 0, relative = 0, worst = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        double d = std::abs(actual[i] - expected[i]);
        if (!std::isfinite(d) || d > 1e-5 + 1e-5 * std::abs(expected[i])) {
            std::printf("%s[%zu] got %.9g expected %.9g\n", name, i, actual[i], expected[i]);
            throw std::runtime_error("hyperconnection FP64 mismatch");
        }
        absolute = std::max(absolute, d);
        if (expected[i] && d / std::abs(expected[i]) > relative) {
            relative = d / std::abs(expected[i]);
            worst = expected[i];
        }
    }
    std::printf("%s rows=%zu max_abs=%.6g max_rel=%.6g at %.6g %.2f us\n", name,
                actual.size() / (std::string(name) == "combine" ? 8192 : 2048), absolute, relative, worst, us);
}
}  // namespace

void hc_parity(const ComputeDevice& gpu, const std::string& directory, const basalt::GgufModel* model) {
    constexpr size_t streams = 4, width = 2048, wide = width * streams;
    std::mt19937 rng{381};
    std::uniform_real_distribution<float> random(-1, 1);
    auto tensor = [&](const char* name, uint32_t type, std::vector<uint64_t> shape) {
        const auto* t = model->meta().find(name);
        if (!t || t->shape != shape || t->type != type || !model->in_bounds(*t, 0))
            throw std::runtime_error(std::string("invalid tensor ") + name);
        return model->meta().tensor_data(*t);
    };
    auto weights = [&](const char* name, size_t inner, size_t cols) {
        std::vector<uint8_t> data(inner / 32 * 34 * cols);
        if (model) {
            std::memcpy(data.data(), tensor(name, 8, {inner, cols}), data.size());
        } else {
            for (size_t i = 0; i < data.size(); i += 34) {
                data[i] = uint8_t(rng());
                data[i + 1] = inner == 256 ? 0x12 : 0x09;
                for (size_t j = 2; j < 34; ++j) data[i + j] = uint8_t(rng());
            }
        }
        return data;
    };
    const auto down = weights("blk.0.hc_attn_down_inject.weight", wide, 260);
    const auto up = weights("blk.0.hc_attn_up.weight", 256, wide);
    Values gamma(wide), x(3 * wide), block(3 * width);
    for (float& v : x) v = random(rng);
    for (float& v : block) v = random(rng);
    if (model) {
        std::memcpy(gamma.data(), tensor("blk.0.hc_attn_norm.weight", 0, {wide}), wide * sizeof(float));
        const auto* emb = tensor("token_embd.weight", 8, {width, 248320});
        for (size_t h = 0; h < streams; ++h)
            for (size_t b = 0; b < width / 32; ++b)
                basalt::dequantize_q8_0(emb + (760 * width / 32 + b) * 34, x.data() + h * width + b * 32);
    } else {
        for (float& v : gamma) v = 1 + random(rng);
    }
    std::copy_n(x.begin(), wide, x.end() - wide);
    std::copy_n(block.begin(), width, block.end() - width);
    Real mixed, inject;
    qwen4_reference::mix(x, gamma.data(), down.data(), up.data(), mixed, inject);
    auto combined = qwen4_reference::combine(x, inject, Real(block.begin(), block.end()));

    VulkanArena arena(8 << 20, gpu.physical, gpu.device, gpu.queue);
    Hc hc(gpu, arena, directory, 3);
    auto upload = [&](const auto& values) {
        auto slice = arena.allocate(values.size() * sizeof(values[0]), gpu.alignment);
        arena.upload(slice, values.data(), slice.size());
        return slice;
    };
    Hc::Weights w{upload(gamma), upload(down), upload(up)};
    const auto residual = upload(x), result = upload(block);
    const auto out = arena.allocate(3 * width * sizeof(float), gpu.alignment);
    auto run = [&](uint32_t rows) {
        arena.upload(residual, x.data(), residual.size());
        const double mix_us = hc.mix(w, residual, out, rows);
        const double combine_us = hc.combine(result);
        Values y(rows * width), z(rows * wide);
        arena.download(out, y.data(), y.size() * sizeof(float));
        arena.download(residual, z.data(), z.size() * sizeof(float));
        mixed.resize(y.size());
        combined.resize(z.size());
        check("mix", y, mixed, mix_us);
        check("combine", z, combined, combine_us);
        y.insert(y.end(), z.begin(), z.end());
        return y;
    };
    const auto batch = run(3), single = run(1);
    for (size_t r : {0, 2}) {
        if (std::memcmp(single.data(), batch.data() + r * width, width * sizeof(float)) ||
            std::memcmp(single.data() + width, batch.data() + 3 * width + r * wide, wide * sizeof(float)))
            throw std::runtime_error("hyperconnection batch invariance");
    }
}
