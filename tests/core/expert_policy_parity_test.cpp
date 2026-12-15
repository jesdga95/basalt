#include "basalt/core/expert_policy_package.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

template <typename T>
bool read_value(std::ifstream& f, T& value) { return !!f.read(reinterpret_cast<char*>(&value), sizeof value); }

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: expert_policy_parity_test PACKAGE PARITY.bin\n");
        return 2;
    }
    std::ifstream file(argv[2], std::ios::binary);
    char magic[8];
    uint32_t version, layers, experts, tokens, width;
    if (!file.read(magic, 8) || std::string(magic, 8) != "BSRPAR01" || !read_value(file, version) ||
        !read_value(file, layers) || !read_value(file, experts) || !read_value(file, tokens) || !read_value(file, width) ||
        version != 5) {
        std::fprintf(stderr, "FAIL: expected a version-5 context-residual parity fixture\n");
        return 1;
    }
    int main_homes = 0, gpu_per_layer = 0;
    std::vector<int32_t> rank((size_t) layers * experts);
    if (!read_value(file, main_homes) || !read_value(file, gpu_per_layer) ||
        !file.read(reinterpret_cast<char*>(rank.data()), rank.size() * sizeof(int32_t))) {
        std::fprintf(stderr, "FAIL: parity placement\n");
        return 1;
    }
    basalt::core::ExpertPolicyPackage policy;
    std::string err;
    if (!policy.open(argv[1], (int) layers, (int) experts, rank, main_homes, gpu_per_layer, err)) {
        std::fprintf(stderr, "FAIL: %s\n", err.c_str());
        return 1;
    }
    std::vector<int32_t> ids((size_t) layers * width);
    std::vector<double> expected((size_t) layers * experts);
    std::vector<float> context((size_t) layers * 16), prompt(56);
    double largest = 0;
    uint64_t elapsed = 0, above = 0;
    for (uint32_t token = 0; token < tokens; ++token) {
        uint8_t reset = 0;
        if (!file.read(reinterpret_cast<char*>(ids.data()), ids.size() * sizeof(int32_t)) || !read_value(file, reset) ||
            !file.read(reinterpret_cast<char*>(context.data()), context.size() * sizeof(float)) ||
            !file.read(reinterpret_cast<char*>(prompt.data()), prompt.size() * sizeof(float)) ||
            !file.read(reinterpret_cast<char*>(expected.data()), expected.size() * sizeof(double))) {
            std::fprintf(stderr, "FAIL: truncated parity data\n");
            return 1;
        }
        if (reset) policy.reset();
        const auto started = std::chrono::steady_clock::now();
        policy.begin_token(token + 1);
        for (uint32_t layer = 0; layer < layers; ++layer) {
            const int32_t* current = ids.data() + (size_t) layer * width;
            policy.start_layer((int) layer, current, (int) width, nullptr, nullptr,
                               context.data() + (size_t) layer * 16, prompt.data());
            for (uint32_t expert = 0; expert < experts; ++expert) {
                const double actual = policy.score((int) layer, (int) expert, BASALT_EXPERT_POLICY_HOME_RAM);
                const double difference = std::abs(actual - expected[(size_t) layer * experts + expert]);
                largest = std::max(largest, difference);
                if (!std::isfinite(actual) || difference > 1e-5) {
                    if (!above++) std::fprintf(stderr, "FAIL: token %u layer %u expert %u: got %.12g want %.12g\n",
                                               token + 1, layer, expert, actual, expected[(size_t) layer * experts + expert]);
                }
            }
            for (uint32_t i = 0; i < width; ++i)
                if (current[i] >= 0 && (uint32_t) current[i] < experts) policy.note((int) layer, current[i]);
            policy.finish_layer((int) layer);
        }
        elapsed += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count();
    }
    std::printf("policy package parity: %u tokens, max score difference %.9g, threshold 1e-5, failures %llu\n",
                tokens, largest, (unsigned long long) above);
    std::printf("policy full-expert time: %.3f us/token, %.3f us/layer\n", elapsed / 1000.0 / tokens,
                elapsed / 1000.0 / tokens / layers);
    return above != 0;
}
