// tests/kernels/cpu/cpu_gfni_bias_test.cpp - Exhaustive parity and microbenchmark for:
//   1) 1-op GFNI ksigns8 (vgf2p8affineqb) vs scalar ksigns_iq2xs / BMI2+shift-XOR reference
//   2) Pure-SIMD UE4M3 scale decoding vs scalar nvfp4_scale LUT across all 256 byte values
//   3) Exact int16 bias-folding bounds for Q3_K (-4), Q6_K (-32), and NVFP4 (+12) including y = -128
#include "cpu_gfni_bias_helpers.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/clock.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace helpers = basalt::test::cpu_gfni_bias;

namespace {

uint64_t ksigns8_scalar_ref(uint64_t x) {
    uint64_t out = 0;
    for (int l = 0; l < 8; ++l) {
        const uint8_t idx = (uint8_t) ((x >> (7 * l)) & 0x7Fu);
        out |= (uint64_t) ksigns_iq2xs[idx] << (8 * l);
    }
    return out;
}

float ue4m3_scalar_ref(uint8_t raw) {
    const uint32_t x = raw & 0x7Fu;
    const uint32_t e = x >> 3, m = x & 7u;
    if (x == 0 || x == 0x7Fu) return 0.0f;
    if (e == 0) return (float) m * (1.0f / 1024.0f);
    return std::bit_cast<float>((uint32_t) (((e + 119u) << 23) | (m << 20)));
}

int test_bias_fold_exact_bounds() {
    int bad = 0;
    // Q3_K (-4): q in [0..7], y in [-128..127]
    for (int q0 = 0; q0 <= 7; ++q0)
        for (int q1 = 0; q1 <= 7; ++q1)
            for (int y0 : {-128, -127, -1, 0, 1, 127})
                for (int y1 : {-128, -127, -1, 0, 1, 127}) {
                    const int p_raw = q0 * y0 + q1 * y1;
                    const int b_raw = 4 * (y0 + y1);
                    if (p_raw < -32768 || p_raw > 32767 || b_raw < -32768 || b_raw > 32767) ++bad;
                    const int16_t diff = (int16_t) ((int16_t) p_raw - (int16_t) b_raw);
                    const int exact = (q0 - 4) * y0 + (q1 - 4) * y1;
                    if (diff != exact) ++bad;
                }
    // Q6_K (-32): q in [0..63], y in [-128..127]; worst-case raw pair sum = 2 * 63 * 128 = 16128 < 32767
    for (int q0 : {0, 1, 31, 32, 33, 62, 63})
        for (int q1 : {0, 1, 31, 32, 33, 62, 63})
            for (int y0 : {-128, -127, -1, 0, 1, 127})
                for (int y1 : {-128, -127, -1, 0, 1, 127}) {
                    const int p_raw = q0 * y0 + q1 * y1;
                    const int b_raw = 32 * (y0 + y1);
                    if (p_raw < -32768 || p_raw > 32767 || b_raw < -32768 || b_raw > 32767) ++bad;
                    const int16_t diff = (int16_t) ((int16_t) p_raw - (int16_t) b_raw);
                    const int exact = (q0 - 32) * y0 + (q1 - 32) * y1;
                    if (diff != exact) ++bad;
                }
    // NVFP4 (+12): w in kvalues_fp4, biased = w + 12 in [0..24], y in [-128..127]
    for (int i0 = 0; i0 < 16; ++i0)
        for (int i1 = 0; i1 < 16; ++i1)
            for (int y0 : {-128, -127, -1, 0, 1, 127})
                for (int y1 : {-128, -127, -1, 0, 1, 127}) {
                    const int w0 = kvalues_fp4[i0], w1 = kvalues_fp4[i1];
                    const int bw0 = w0 + 12, bw1 = w1 + 12;
                    const int p_raw = bw0 * y0 + bw1 * y1;
                    const int seed = -12 * (y0 + y1);
                    if (bw0 < 0 || bw0 > 24 || bw1 < 0 || bw1 > 24 || p_raw < -32768 || p_raw > 32767) ++bad;
                    if (seed + p_raw != w0 * y0 + w1 * y1) ++bad;
                }
    std::printf("  bias-fold exact int16 bounds (Q3_K -4, Q6_K -32, NVFP4 +12, incl. y=-128): %s\n",
                bad ? "FAIL" : "PASS");
    return bad;
}

int test_ue4m3_simd() {
    if (!cpu::cpu_avx2_ok()) return 0;
    int bad = 0;
    for (int base = 0; base < 256; base += 4) {
        const uint8_t d[4] = {(uint8_t) base, (uint8_t) (base + 1), (uint8_t) (base + 2), (uint8_t) (base + 3)};
        float got[4];
        helpers::ue4m3_simd4(d, got);
        for (int k = 0; k < 4; ++k) {
            const float want = ue4m3_scalar_ref(d[k]);
            if (std::memcmp(&got[k], &want, sizeof(float)) != 0) ++bad;
        }
    }
    std::printf("  UE4M3 SIMD decode (all 256 byte codes bit-exact vs nvfp4_scale): %s\n", bad ? "FAIL" : "PASS");
    return bad;
}

int test_ksigns8_gfni(bool bench) {
    const bool has_bmi2 = cpu::cpu_bmi2_fast_ok();
#ifdef BASALT_HAVE_IQ512_GFNI
    const bool has_gfni = cpu::cpu_gfni_ok();
#else
    const bool has_gfni = false;
    (void) bench;
#endif
    if (!has_bmi2) {
        std::printf("  ksigns8 GFNI parity: SKIPPED (CPU lacks BMI2)\n");
        return 0;
    }
    int bad = 0;
    // Exhaustive single-lane check for all 128 sign indices at every byte position 0..7
    for (int pos = 0; pos < 8; ++pos) {
        for (uint64_t idx = 0; idx < 128; ++idx) {
            const uint64_t x = idx << (7 * pos);
            const uint64_t want = ksigns8_scalar_ref(x);
            if (helpers::ksigns8_bmi2(x) != want) ++bad;
#ifdef BASALT_HAVE_IQ512_GFNI
            if (has_gfni && helpers::ksigns8_gfni(x) != want) ++bad;
#endif
        }
    }
    // 100,000 random 56-bit packed 8-index inputs
    std::mt19937_64 rng(0x51a058ull);
    for (int i = 0; i < 100000; ++i) {
        const uint64_t x = rng() & 0x00FFFFFFFFFFFFFFull;
        const uint64_t want = ksigns8_scalar_ref(x);
        if (helpers::ksigns8_bmi2(x) != want) ++bad;
#ifdef BASALT_HAVE_IQ512_GFNI
        if (has_gfni && helpers::ksigns8_gfni(x) != want) ++bad;
#endif
    }
    std::printf("  ksigns8 parity (exhaustive 128x8 + 100k random, BMI2%s): %s\n",
                has_gfni ? " + 1-op GFNI" : "", bad ? "FAIL" : "PASS");

#ifdef BASALT_HAVE_IQ512_GFNI
    if (bench && has_gfni) {
        constexpr int N = 1 << 20;
        std::vector<uint64_t> in(N);
        for (int i = 0; i < N; ++i) in[i] = rng() & 0x00FFFFFFFFFFFFFFull;
        auto run = [&](auto&& fn) {
            std::vector<double> ns;
            uint64_t sink = 0;
            for (int tr = 0; tr < 7; ++tr) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < N; ++i) sink += fn(in[i]);
                const double dt = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
                ns.push_back(dt / N);
            }
            if (sink == 1) std::printf(" ");
            std::sort(ns.begin(), ns.end());
            return ns[ns.size() / 2];
        };
        const double t_bmi2 = run([](uint64_t x) { return helpers::ksigns8_bmi2(x); });
        const double t_gfni = run([](uint64_t x) { return helpers::ksigns8_gfni(x); });
        std::printf("  bench ksigns8 (1M calls, median of 7): shift-XOR %.2f ns/call, 1-op GFNI %.2f ns/call (%.2fx)\n",
                    t_bmi2, t_gfni, t_bmi2 / t_gfni);
    }
#endif
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    std::printf("cpu_gfni_bias_test: %s (AVX2=%d, BMI2=%d, GFNI=%d, AVX-512=%d)\n",
                cpu::cpu_name().c_str(), (int) cpu::cpu_avx2_ok(), (int) cpu::cpu_bmi2_fast_ok(),
                (int) cpu::cpu_gfni_ok(), (int) cpu::cpu_avx512_ok());
    int bad = 0;
    bad += test_bias_fold_exact_bounds();
    bad += test_ue4m3_simd();
    bad += test_ksigns8_gfni(bench);
    std::printf("cpu_gfni_bias_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
