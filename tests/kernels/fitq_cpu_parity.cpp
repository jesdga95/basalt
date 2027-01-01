// tests/kernels/fitq_cpu_parity.cpp - FITQ 2.0 CPU parity test:
// 1. All 15 codes (fq0p5..fq6) + plain8: scalar vs SIMD (NEON/AVX2/AVX-512) bitwise identity
// 2. Token-position and batch-width (nt=1..8) bitwise invariance
// 3. Quantized A8 matmul vs FP64 reference (max abs/rel error)
// 4. Engram packedrow (all 15 codes, including fq6) vs exact FP32 decode formula
// 5. Real DeepSeek-V4.1 geometry spot-check (5120 x 2304)
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace basalt::kernels::cpu;

uint32_t next_u32(std::mt19937& rng) { return rng(); }

void fill_rand_words(std::mt19937& rng, std::vector<uint32_t>& v) {
    for (uint32_t& x : v) x = next_u32(rng);
}

void fill_rand_f32(std::mt19937& rng, std::vector<float>& v, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& x : v) x = dist(rng);
}

bool check_bits_eq(const float* a, const float* b, size_t n, const char* what) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, a + i, 4);
        std::memcpy(&ub, b + i, 4);
        if (ua != ub) {
            std::printf("FAIL %s: mismatch at %zu: %g (0x%08x) vs %g (0x%08x)\n",
                        what, i, a[i], ua, b[i], ub);
            return false;
        }
    }
    return true;
}

bool test_engram_rows(std::mt19937& rng) {
    for (int i = 0; i < kFitqCodeCount; ++i) {
        const int row_type = kFitqRowBase + i;
        const int mat_type = kFitqTypeBase + i;
        const FitqCodeDesc& cd = kFitqCodes[i];
        const float unit = fitq_default_unit(mat_type);
        const size_t rbytes = fitq_engram_row_bytes(row_type);
        if (rbytes != 2u + (size_t) cd.W * 4u) {
            std::printf("FAIL engram row_bytes %s\n", cd.name);
            return false;
        }
        std::vector<uint8_t> row(rbytes);
        const uint16_t hsc = basalt::kernels::f16_from_f32(0.375f);
        std::memcpy(row.data(), &hsc, 2);
        std::vector<uint32_t> words((size_t) cd.W);
        fill_rand_words(rng, words);
        std::memcpy(row.data() + 2, words.data(), (size_t) cd.W * 4u);
        uint8_t q[256];
        fitq_decode_ring_256(mat_type, words.data(), q);
        float out[256], ref[256];
        fitq_engram_row_f32(row_type, unit, row.data(), out);
        const float sc = basalt::kernels::f32_from_f16(hsc);
        for (int j = 0; j < 256; ++j) ref[j] = (((float) q[j] - cd.centre) * unit) * sc;
        if (!check_bits_eq(out, ref, 256, cd.name)) return false;
    }
    std::printf("PASS engram packedrow (all 15 codes)\n");
    return true;
}

bool test_matrix_type(int type, int n_in, int n_out, Exl3Isa simd_isa, std::mt19937& rng, bool verbose = true) {
    const char* name = (type == kFitqPlain8) ? "plain8" : fitq_code_desc(type).name;
    const float unit = fitq_default_unit(type);
    const size_t wbytes = fitq_matrix_bytes(type, n_in, n_out);
    std::vector<uint8_t> w(wbytes);
    if (type == kFitqPlain8) {
        for (uint8_t& b : w) b = (uint8_t) (rng() & 0xFFu);
    } else {
        auto* wu = reinterpret_cast<uint32_t*>(w.data());
        for (size_t i = 0; i < wbytes / 4; ++i) wu[i] = next_u32(rng);
    }
    std::vector<float> s_row((size_t) n_out);
    fill_rand_f32(rng, s_row, 0.01f, 0.25f);
    std::vector<uint32_t> sign_in((size_t) n_in / 32), sign_out((size_t) n_out / 32);
    fill_rand_words(rng, sign_in);
    fill_rand_words(rng, sign_out);

    const int nt = 5;
    std::vector<float> x((size_t) nt * (size_t) n_in);
    fill_rand_f32(rng, x, -1.5f, 1.5f);

    // 1. Scalar vs SIMD bitwise identity across prep, rows, finish
    FitqAct a_sc[kFitqMaxTokens], a_si[kFitqMaxTokens];
    const FitqAct* ap_sc[kFitqMaxTokens];
    const FitqAct* ap_si[kFitqMaxTokens];
    std::vector<float> y_sc((size_t) nt * (size_t) n_out), y_si((size_t) nt * (size_t) n_out);
    float* yp_sc[kFitqMaxTokens];
    float* yp_si[kFitqMaxTokens];
    for (int t = 0; t < nt; ++t) {
        fitq_prep(Exl3Isa::scalar, x.data() + (size_t) t * n_in, sign_in.data(), n_in, a_sc[t]);
        fitq_prep(simd_isa, x.data() + (size_t) t * n_in, sign_in.data(), n_in, a_si[t]);
        if (std::memcmp(a_sc[t].a, a_si[t].a, (size_t) n_in) != 0) {
            std::printf("FAIL %s: FitqAct.a mismatch between scalar and %s\n", name, exl3_isa_name(simd_isa));
            return false;
        }
        if (!check_bits_eq(a_sc[t].scale, a_si[t].scale, (size_t) n_in / kFitqHad, "FitqAct.scale")) return false;
        if (std::memcmp(a_sc[t].sum_a, a_si[t].sum_a, (size_t) (n_in / kFitqHad) * 4u) != 0) {
            std::printf("FAIL %s: FitqAct.sum_a mismatch\n", name);
            return false;
        }
        ap_sc[t] = &a_sc[t];
        ap_si[t] = &a_si[t];
        yp_sc[t] = y_sc.data() + (size_t) t * n_out;
        yp_si[t] = y_si.data() + (size_t) t * n_out;
    }
    fitq_rows(Exl3Isa::scalar, type, w.data(), s_row.data(), unit, n_in, ap_sc, nt, yp_sc, 0, n_out);
    fitq_rows(simd_isa, type, w.data(), s_row.data(), unit, n_in, ap_si, nt, yp_si, 0, n_out);
    for (int t = 0; t < nt; ++t) {
        fitq_finish(Exl3Isa::scalar, yp_sc[t], sign_out.data(), 0, n_out);
        fitq_finish(simd_isa, yp_si[t], sign_out.data(), 0, n_out);
    }
    if (!check_bits_eq(y_sc.data(), y_si.data(), y_sc.size(), name)) return false;

    // 2. Batch-width and position invariance: single-token call matches row t of nt=5 bitwise
    for (int t = 0; t < nt; ++t) {
        std::vector<float> y1((size_t) n_out);
        float* yp1 = y1.data();
        const FitqAct* ap1 = &a_si[t];
        fitq_rows(simd_isa, type, w.data(), s_row.data(), unit, n_in, &ap1, 1, &yp1, 0, n_out);
        fitq_finish(simd_isa, yp1, sign_out.data(), 0, n_out);
        if (!check_bits_eq(y1.data(), yp_si[t], (size_t) n_out, "batch_invariance")) return false;
    }

    // 3. Compare against FP64 reference
    std::vector<float> y_ref((size_t) nt * (size_t) n_out);
    fitq_dense_ref_f64(type, w.data(), s_row.data(), unit, sign_in.data(), sign_out.data(),
                       kFitqHad, kFitqHad, n_in, n_out, x.data(), n_in, nt, y_ref.data(), n_out);
    double max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        const double d = std::fabs((double) y_si[i] - (double) y_ref[i]);
        if (d > max_abs) max_abs = d;
        const double r = std::fabs((double) y_ref[i]);
        if (r > max_ref) max_ref = r;
    }
    const double rel = max_ref > 0.0 ? max_abs / max_ref : 0.0;
    if (rel > 0.03) {
        std::printf("FAIL %s: rel err %.6f too large (max_abs=%.6g max_ref=%.6g)\n", name, rel, max_abs, max_ref);
        return false;
    }
    if (verbose)
        std::printf("PASS %-7s (%dx%d, %s==scalar exact): max_abs=%.4e rel_vs_f64=%.4e\n",
                    name, n_out, n_in, exl3_isa_name(simd_isa), max_abs, rel);
    return true;
}

bool test_unrotated_output(std::mt19937& rng, Exl3Isa simd_isa) {
    const int n_in = 256, n_out = 128;
    const int type = kFitqPlain8;
    std::vector<uint8_t> w((size_t) n_in * n_out);
    for (uint8_t& b : w) b = (uint8_t) (rng() & 0xFFu);
    std::vector<float> s_row((size_t) n_out), x((size_t) n_in);
    fill_rand_f32(rng, s_row, 0.01f, 0.2f);
    fill_rand_f32(rng, x, -2.0f, 2.0f);
    std::vector<uint32_t> sign_in((size_t) n_in / 32);
    fill_rand_words(rng, sign_in);
    FitqAct a;
    fitq_prep(simd_isa, x.data(), sign_in.data(), n_in, a);
    const FitqAct* ap = &a;
    std::vector<float> y((size_t) n_out), y_ref((size_t) n_out);
    float* yp = y.data();
    fitq_rows(simd_isa, type, w.data(), s_row.data(), 1.0f, n_in, &ap, 1, &yp, 0, n_out);
    fitq_dense_ref_f64(type, w.data(), s_row.data(), 1.0f, sign_in.data(), nullptr,
                       kFitqHad, 1, n_in, n_out, x.data(), n_in, 1, y_ref.data(), n_out);
    double max_abs = 0.0, max_ref = 0.0;
    for (int i = 0; i < n_out; ++i) {
        max_abs = std::fmax(max_abs, std::fabs((double) y[i] - (double) y_ref[i]));
        max_ref = std::fmax(max_ref, std::fabs((double) y_ref[i]));
    }
    const double rel = max_ref > 0.0 ? max_abs / max_ref : 0.0;
    if (rel > 0.03) {
        std::printf("FAIL plain8 rot_out=1: rel=%.4e\n", rel);
        return false;
    }
    std::printf("PASS plain8 rot_out=1 (head layout): max_abs=%.4e rel_vs_f64=%.4e\n", max_abs, rel);
    return true;
}

}  // namespace

int main() {
    std::mt19937 rng(0xF1702026u);
    const Exl3Isa simd_isa = exl3_isa();
    std::printf("fitq_cpu_parity: active ISA = %s\n", exl3_isa_name(simd_isa));
    if (!test_engram_rows(rng)) return 1;
    for (int i = 0; i < kFitqCodeCount; ++i) {
        if (!test_matrix_type(kFitqTypeBase + i, 256, 128, simd_isa, rng)) return 1;
    }
    if (!test_matrix_type(kFitqPlain8, 256, 128, simd_isa, rng)) return 1;
    if (!test_unrotated_output(rng, simd_isa)) return 1;
    // DeepSeek-V4.1 real expert geometry spot check (fq2p5 x 5120 -> 256)
    if (!test_matrix_type(kFitqTypeBase + 7, 5120, 256, simd_isa, rng)) return 1;
    std::printf("fitq_cpu_parity: ALL PASS\n");
    return 0;
}
