// tests/kernels/cpu/jq4_k_cpu_test.cpp - JQ4_K (type 47) CPU rows: the reference quantizer's determinism and
// round-trip, and the AVX2 / AVX-512 / NEON row dots against a double-precision reference (dequantize the weight
// row and the Q8_K activation, accumulate in double).  `--bench [n]` times one expert-shaped row.
#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

std::vector<uint8_t> quantize_jq4_k(const float* x, int64_t n) {
    const auto* qt = ggml_get_type_traits(GGML_TYPE_JQ4_K);
    std::vector<uint8_t> buf(ggml_row_size(GGML_TYPE_JQ4_K, n));
    qt->from_float_ref(x, buf.data(), n);
    return buf;
}

std::vector<float> dequantize_jq4_k(const uint8_t* q, int64_t n) {
    const auto* qt = ggml_get_type_traits(GGML_TYPE_JQ4_K);
    std::vector<float> y((size_t) n);
    qt->to_float(q, y.data(), n);
    return y;
}

// The Q8_K activation row as exact floats: d * qs (int8), no rounding of its own.
std::vector<uint8_t> quantize_q8_k(const float* x, int64_t n) {
    const auto* at = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    std::vector<uint8_t> buf(ggml_row_size(GGML_TYPE_Q8_K, n));
    at->from_float(x, buf.data(), n);
    return buf;
}

std::vector<float> q8_k_floats(const uint8_t* a, int64_t n) {
    std::vector<float> y((size_t) n);
    const int64_t nb = n / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const block_q8_K* b = (const block_q8_K*) (a + (size_t) i * sizeof(block_q8_K));
        for (int j = 0; j < QK_K; ++j) y[(size_t) i * QK_K + j] = b->d * b->qs[j];
    }
    return y;
}

double dot_double(const float* w, const float* a, int64_t n) {
    double s = 0;
    for (int64_t i = 0; i < n; ++i) s += (double) w[i] * (double) a[i];
    return s;
}

int check_row(int64_t n, const std::vector<float>& x, const char* label) {
    const std::vector<uint8_t> q = quantize_jq4_k(x.data(), n);
    const std::vector<uint8_t> q2 = quantize_jq4_k(x.data(), n);
    if (q != q2) { std::printf("  jq4_k %lld: the reference quantizer is not deterministic\n", (long long) n); return 1; }

    const std::vector<float> w = dequantize_jq4_k(q.data(), n);
    double ss = 0, sr = 0;
    for (int64_t i = 0; i < n; ++i) { ss += (double) x[i] * x[i]; sr += (double) (x[i] - w[i]) * (x[i] - w[i]); }
    const double rms = ss > 0 ? std::sqrt(sr / ss) : 0.0;

    const std::vector<uint8_t> a = quantize_q8_k(x.data(), n);   // the activation of the same values
    const std::vector<float> af = q8_k_floats(a.data(), n);
    const double ref = dot_double(w.data(), af.data(), n);
    const size_t wrb = ggml_row_size(GGML_TYPE_JQ4_K, n), arb = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::printf("  jq4_k n=%lld %s: round-trip rel RMS %.3f%%\n", (long long) n, label, 100.0 * rms);

#if defined(__aarch64__) || defined(_M_ARM64)
    std::vector<std::pair<const char*, const ggml_type_traits_cpu* (*)(ggml_type)>> isas = {
        {"neon", ggml_get_type_traits_cpu_neon},
    };
#else
    std::vector<std::pair<const char*, const ggml_type_traits_cpu* (*)(ggml_type)>> isas = {
        {"avx2", ggml_get_type_traits_cpu_avx2},
    };
    if (cpu::cpu_avx512_ok()) isas.push_back({"avx512", ggml_get_type_traits_cpu_avx512});
#endif

    int bad = 0;
    for (const auto& [isa_name, isa_traits] : isas) {
        const auto* t = isa_traits(GGML_TYPE_JQ4_K);
        if (t == nullptr || t->vec_dot == nullptr) {
            std::printf("  jq4_k %lld %s: no dot product\n", (long long) n, isa_name);
            bad = 1;
            continue;
        }
        float s = 0;
        t->vec_dot((int) n, &s, 0, q.data(), wrb, a.data(), arb, 1);
        const double err = std::fabs(s - ref);
        const double rel = ref != 0 ? err / std::fabs(ref) : err;
        if (!(rel < 2e-3)) {
            std::printf("  jq4_k %lld %s: rel err %.3g vs the double reference (abs %.3g)\n", (long long) n,
                        isa_name, rel, err);
            bad = 1;
        }
        std::printf("  jq4_k %lld %s: dot rel err %.3g\n", (long long) n, isa_name, rel);
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 0.5f);

    int bad = 0;
    for (int64_t n : {(int64_t) 2048, (int64_t) 512}) {
        std::vector<float> x((size_t) n);
        for (float& v : x) v = nd(rng);
        bad |= check_row(n, x, "normal");

        std::vector<float> big((size_t) n);
        for (float& v : big) v = 1000.f * nd(rng);
        bad |= check_row(n, big, "large");

        std::vector<float> zero((size_t) n, 0.f);
        bad |= check_row(n, zero, "zero");
    }

    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        const int64_t n = argc > 2 ? std::atoll(argv[2]) : 2048;
        std::vector<float> x((size_t) n);
        for (float& v : x) v = nd(rng);
        const std::vector<uint8_t> q = quantize_jq4_k(x.data(), n);
        const std::vector<uint8_t> a = quantize_q8_k(x.data(), n);
        const size_t wrb = ggml_row_size(GGML_TYPE_JQ4_K, n), arb = ggml_row_size(GGML_TYPE_Q8_K, n);
#if defined(__aarch64__) || defined(_M_ARM64)
        const auto* t = cpu::cpu_neon_ok() ? ggml_get_type_traits_cpu_neon(GGML_TYPE_JQ4_K)
                                           : ggml_get_type_traits_cpu(GGML_TYPE_JQ4_K);
#else
        const auto* t = cpu::cpu_avx512_ok() ? ggml_get_type_traits_cpu_avx512(GGML_TYPE_JQ4_K)
                                             : ggml_get_type_traits_cpu_avx2(GGML_TYPE_JQ4_K);
#endif
        if (t == nullptr || t->vec_dot == nullptr) { std::printf("  jq4_k bench: no dot product\n"); return 1; }
        float s = 0;
        const int iters = 20000;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) { s = 0; t->vec_dot((int) n, &s, 0, q.data(), wrb, a.data(), arb, 1); }
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        const double gbs = (double) (wrb + arb) / (us * 1e3);
        std::printf("  jq4_k bench n=%lld: %.2f us/call, %.1f GB/s\n", (long long) n, us, gbs);
    }

    return bad;
}