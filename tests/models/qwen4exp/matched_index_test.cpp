#include "matched_attention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>

using namespace basalt::models::qwen4exp::matched;

namespace {
bool projection(int rows) {
    constexpr int width = 2048;
    std::mt19937 engine(127);
    auto sample = [&] { return std::ldexp(float(int(engine() % 255) - 127), int(engine() % 10) - 8); };
    std::vector<float> input(width), weights(rows * width), batched(rows), single(rows);
    std::generate(input.begin(), input.end(), sample);
    std::generate(weights.begin(), weights.end(), sample);
    project_index(input.data(), weights.data(), batched.data(), rows, true);
    project_index(input.data(), weights.data(), single.data(), rows, false);
    for (int r = 0; r < rows; ++r) {
        const auto* weight = weights.data() + r * width;
        for (int lanes : {8, 32}) {
            std::array<float, 32> sum{};
            for (int i = 0; i < width; ++i) {
                // The generated operands and their products are exact BF16
                // and FP32 respectively.
                const float product = input[i] * weight[i];
                sum[i % lanes] += product;
            }
            if (lanes == 32)
                for (int i = 0; i < 8; ++i)
                    sum[i] = (sum[i] + sum[i + 16]) + (sum[i + 8] + sum[i + 24]);
            const float expected = ((sum[0] + sum[4]) + (sum[2] + sum[6])) +
                                   ((sum[1] + sum[5]) + (sum[3] + sum[7]));
            if ((lanes == 8 ? batched[r] : single[r]) != expected) return false;
        }
    }
    return batched != single;
}

// Independent scalar ranking with repeated scores to exercise the tie rule.
bool selection(int cells, bool ties) {
    std::mt19937 engine(983);
    auto sample = [&] { return float(int(engine() % 7) - 3); };
    std::vector<float> keys(cells / 4 * 128), query(512);
    std::generate(keys.begin(), keys.end(), sample);
    if (!ties) std::generate(query.begin(), query.end(), sample);
    const auto actual = select_blocks(keys.data(), query.data(), cells);
    if (cells < 2052) return actual.empty();
    std::vector<std::pair<float, int>> rank;
    const float scale = 1.f / std::sqrt(128.f);
    for (int i = 0; i < cells / 4; ++i) {
        float score = 0;
        for (int h = 0; h < 4; ++h) {
            double dot = 0;
            for (int j = 0; j < 128; ++j) dot += double(keys[128 * i + j]) * query[128 * h + j];
            score = std::fma(float(std::max(0., dot)), scale, score);
        }
        rank.emplace_back(-score, i);
    }
    std::sort(rank.begin(), rank.end());
    BlockMask expected(rank.size() + 1);
    expected.back() = 1;
    for (int i = 0; i < 512; ++i) expected[rank[i].second] = 1;
    return actual == expected;
}

// At 2055 cells, exclude one full block, keep three tail cells and mask
// everything later in the cache. A zero query gives uniform probabilities.
bool masked_attention(bool prefill) {
    constexpr int cells = 2055, stride = 4096;
    BlockMask mask(cells / 4 + 1, 1);
    mask[37] = 0;
    std::vector<float> cache(stride * 1024), query(8192), output(4096), gamma(256, 1.f);
    for (int c = 0; c < 512; ++c) {
        float* values = cache.data() + (512 + c) * stride;
        for (int t = 0; t < stride; ++t)
            values[t] = t >= cells || t / 4 == 37 ? 1000.f : t >= 2052 ? 1.f : 0.f;
    }
    attend(query.data(), cache.data(), output.data(), cells - 1, gamma.data(), prefill, nullptr, stride, mask);
    const double expected = 0.5 * 3 / 2051;
    return std::all_of(output.begin(), output.end(), [&](float y) { return std::abs(y - expected) < 1e-9; });
}
}  // namespace

int main() {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c"))
        return 77;
    if (!projection(128) || !projection(512)) {
        std::puts("QSA index projection reduction mismatch");
        return 1;
    }
    // Exercise the pooled selector at 200K independently of the worker's
    // shorter KV and attention limits.
    for (int cells : {1, 2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055,
                      4096, 8191, 8192, 199999, 200000}) {
        if (!selection(cells, false) || !selection(cells, true)) {
            std::printf("selection mismatch at %d cells\n", cells);
            return 1;
        }
    }
    if (!masked_attention(false) || !masked_attention(true)) return 2;
    std::puts("QSA block selection and masked attention passed");
}
