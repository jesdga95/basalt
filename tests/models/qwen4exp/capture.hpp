#pragma once

#include <array>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace {
constexpr std::array<int32_t, 13> ids{760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9338, 369, 524};
using Values = std::vector<float>;

Values read(const char* dir, const char* name, size_t width, size_t count = ids.size()) {
    std::ifstream file(std::filesystem::path(dir) / name, std::ios::binary);
    Values data(width * count);
    if (!file.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float)) || file.peek() != EOF)
        throw std::runtime_error(std::string("missing or malformed Qwen4 capture ") + name);
    for (float v : data)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite Qwen4 capture");
    return data;
}

void compare(const char* name, const Values& actual, const Values& ref, double limit) {
    if (actual.size() != ref.size()) throw std::runtime_error("Qwen4 capture size mismatch");
    double ss = 0, rr = 0, peak = 0;
    size_t index = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::abs(double(actual[i]) - ref[i]);
        if (d > peak) {
            peak = d;
            index = i;
        }
        ss += d * d;
        rr += double(ref[i]) * ref[i];
    }
    const double rel = std::sqrt(ss / rr);
    std::printf("%s max_abs=%.9g at %zu relative_L2=%.9g\n", name, peak, index, rel);
    if (!std::isfinite(rel) || rel > limit) throw std::runtime_error(std::string("Qwen4 mismatch ") + name);
}
}  // namespace
