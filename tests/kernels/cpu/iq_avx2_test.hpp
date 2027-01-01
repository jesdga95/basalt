// tests/kernels/cpu/iq_avx2_test.hpp - what the split iq_avx2_test translation units share.
#pragma once

#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/iq_avx2.hpp"
#include "basalt/kernels/cpu/iq_avx512.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>


namespace iq_avx2_test {
namespace cpu = basalt::kernels::cpu;

constexpr int H = cpu::H, FF = cpu::FF, MAXT = cpu::MAXT;


// Random bytes with a valid small fp16 scale at the start of each block; mode 1 pins every code to its extreme.
inline void fill(std::vector<uint8_t>& v, int type, uint64_t seed, int mode) {
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i + 8 <= v.size(); i += 8) {
        const uint64_t x = mode == 1 ? ~0ull : rng();
        std::memcpy(v.data() + i, &x, 8);
    }
    const size_t bs = ggml_type_size((ggml_type) type);
    for (size_t b = 0; b + bs <= v.size(); b += bs) {
        const uint16_t d = (uint16_t) (0x2800 + (v[b] & 0xff));
        std::memcpy(&v[b], &d, 2);
    }
}

struct Stats {
    double max_abs = 0, max_rel = 0;
    void add(double got, double want) {
        const double a = std::fabs(got - want);
        max_abs = std::max(max_abs, a);
        max_rel = std::max(max_rel, a / std::max(1e-3, std::fabs(want)));
    }
};

// block_q8_K: float d, int8 qs[256], int16 bsums[16]
inline void dequant_q8_K(const uint8_t* p, float* y, int n) {
    for (int b = 0; b < n / 256; ++b, p += 292) {
        float d;
        std::memcpy(&d, p, 4);
        for (int i = 0; i < 256; ++i) *y++ = d * (float) (int8_t) p[4 + i];
    }
}

using GuFn = void (*)(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int);
using DotFn = void (*)(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int);

int check_q8_1_finite(bool avx512);
int check_q8_k_edge(bool avx512);
int check_multitoken_bounds(bool vnni, bool avx512);
int iq_rows_cases(bool vnni, bool bmi2, bool avx512, int& bad, int& compared, std::mt19937& rng,
                  std::normal_distribution<float>& nd);
}  // namespace iq_avx2_test
