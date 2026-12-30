#include "vulkan_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

void qsa_parity(const ComputeDevice& gpu, const std::string& dir) {
    using Values = std::vector<float>;
    std::mt19937 rng{48};
    std::uniform_real_distribution<float> random(-1.5f, 1.5f);
    Values kv(2048 * 1024), qg(3 * 8192);
    for (auto& x : kv) x = random(rng);
    for (auto& x : qg) x = random(rng);
    VulkanArena arena(10 << 20, gpu.physical, gpu.device, gpu.queue);
    auto cache = arena.allocate(kv.size() * sizeof(float), gpu.alignment);
    auto query = arena.allocate(qg.size() * sizeof(float), gpu.alignment);
    auto result = arena.allocate(3 * 4096 * sizeof(float), gpu.alignment);
    arena.upload(cache, kv.data(), cache.size());
    double absolute = 0, relative = 0, worst = 0;
    auto run = [&](uint32_t start, uint32_t rows, uint32_t offset) {
        arena.upload(query, qg.data() + offset * 8192, rows * 8192 * sizeof(float));
        const auto us = dispatch(gpu, arena, query, cache, result, (dir + "/qsa_short.spv").c_str(), 16, rows, &start);
        Values y(rows * 4096);
        arena.download(result, y.data(), y.size() * sizeof(float));
        for (uint32_t t = 0; t < rows; ++t) {
            for (unsigned h = 0; h < 16; ++h) {
                const float* q = qg.data() + (offset + t) * 8192 + h * 512;
                std::vector<double> scores(start + t + 1);
                const float* base = kv.data() + (h / 8) * 256;
                for (size_t i = 0; i < scores.size(); ++i) {
                    for (int j = 0; j < 256; ++j) scores[i] += double(q[j]) * base[i * 1024 + j];
                    scores[i] /= 16;
                }
                double peak = *std::max_element(scores.begin(), scores.end()), sum = 0;
                for (double& score : scores) sum += (score = std::exp(score - peak));
                for (int j = 0; j < 256; ++j) {
                    double ref = 0;
                    for (size_t i = 0; i < scores.size(); ++i) ref += scores[i] * base[i * 1024 + 512 + j];
                    ref /= sum * (1 + std::exp(-double(q[256 + j])));
                    const double d = std::abs(y[t * 4096 + h * 256 + j] - ref);
                    if (!std::isfinite(d) || d > 1e-5 + 1e-5 * std::abs(ref))
                        throw std::runtime_error("short QSA FP64 mismatch");
                    absolute = std::max(d, absolute);
                    if (ref && d / std::abs(ref) > relative) {
                        relative = d / std::abs(ref);
                        worst = ref;
                    }
                }
            }
        }
        if (start == 2047) std::printf("QSA 2048 keys %.2f us\n", us);
        return y;
    };
    for (uint32_t start : {0u, 254u, 2045u}) {
        const auto batch = run(start, 3, 0);
        for (uint32_t i = 0; i < 3; ++i) {
            const auto single = run(start + i, 1, i);
            if (std::memcmp(single.data(), batch.data() + i * 4096, 4096 * sizeof(float)))
                throw std::runtime_error("QSA changed with batch layout");
        }
    }
    std::printf("QSA max_abs=%.6g max_rel=%.6g at %.6g\n", absolute, relative, worst);
}
