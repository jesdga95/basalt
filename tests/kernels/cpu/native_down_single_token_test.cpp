// Parity and dispatch checks for single-token native down rows.
#include "iq_avx2_test.hpp"

#include "basalt/kernels/cpu/iq1_avx2.hpp"
#include "basalt/kernels/cpu/iq_avx2.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace basalt::kernels::cpu;
using namespace iq_avx2_test;

constexpr int kRows = 5120;
constexpr int kCols = 2304;
constexpr int kReps = 20;
constexpr int kMaxTokens = 8;

struct Case {
    int gu;
    int down;
    const char* name;
    double min_ratio;
};

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool dequantize(const uint8_t* src, int type, int n, std::vector<float>& out) {
    if (type == GGML_TYPE_Q8_K) {
        const size_t bs = ggml_type_size(GGML_TYPE_Q8_K);
        out.resize(n);
        for (int b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + (size_t) b * bs;
            float d;
            std::memcpy(&d, p, 4);
            const int8_t* qs = (const int8_t*) (p + 4);
            for (int j = 0; j < 256; ++j) out[(size_t) b * 256 + j] = d * (float) qs[j];
        }
        return true;
    }
    if (type == GGML_TYPE_Q8_1) {
        const size_t bs = ggml_type_size(GGML_TYPE_Q8_1);
        const size_t bs0 = ggml_type_size(GGML_TYPE_Q8_0);
        std::vector<uint8_t> tmp((size_t) (n / 32) * bs0);
        for (int b = 0; b < n / 32; ++b) {
            const uint8_t* p = src + (size_t) b * bs;
            uint8_t* q = tmp.data() + (size_t) b * bs0;
            std::memcpy(q, p, 2);
            std::memcpy(q + 2, p + 4, 32);
        }
        return dequantize(tmp.data(), GGML_TYPE_Q8_0, n, out);
    }
    const auto* traits = ggml_get_type_traits((ggml_type) type);
    if (!traits || !traits->to_float) return false;
    out.resize(n);
    traits->to_float(src, out.data(), n);
    return true;
}

int run_case(const Case& c, bool check_ratio) {
    NativeFmt f;
    std::string err;
    if (!native_fmt(c.gu, c.down, kRows, kCols, f, err, 7.f)) {
        std::printf("FAIL %s native_fmt: %s\n", c.name, err.c_str());
        return 2;
    }

    std::vector<uint8_t> blob(f.bytes, 0);
    std::vector<uint8_t> down((size_t) kRows * f.d_row);
    fill(down, c.down, 1200 + (uint64_t) c.down, 0);
    if (c.down == GGML_TYPE_IQ1_M) {
        const size_t bs = ggml_type_size(GGML_TYPE_IQ1_M);
        for (size_t b = 0; b + bs <= down.size(); b += bs)
            down[b + 55] = (uint8_t) ((down[b + 55] & 0x0f) | 0x20);
    }
    std::memcpy(blob.data() + f.down_off, down.data(), down.size());

    std::mt19937 rng(77 + (unsigned) c.down);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<float>> h(kMaxTokens, std::vector<float>(kCols));
    std::vector<std::vector<uint8_t>> acts(kMaxTokens, std::vector<uint8_t>(f.h_bytes));
    for (int t = 0; t < kMaxTokens; ++t) {
        for (float& v : h[t]) v = nd(rng);
        native_quant_h(f, h[t].data(), acts[t].data());
    }

    const auto* traits = ggml_get_type_traits_cpu((ggml_type) c.down);
    std::vector<std::vector<float>> ref(kMaxTokens, std::vector<float>(kRows));
    std::vector<std::vector<double>> dref(kMaxTokens, std::vector<double>(kRows));
    for (int t = 0; t < kMaxTokens; ++t) {
        std::vector<float> hd;
        if (!dequantize(acts[t].data(), f.d_act, kCols, hd)) {
            std::printf("FAIL %s activation dequantization type=%d\n", c.name, f.d_act);
            return 2;
        }
        for (int r = 0; r < kRows; ++r) {
            traits->vec_dot(kCols, &ref[t][r], 0,
                            down.data() + (size_t) r * f.d_row, 0, acts[t].data(), 0, 1);
            std::vector<float> wd;
            if (!dequantize(down.data() + (size_t) r * f.d_row, c.down, kCols, wd)) {
                std::printf("FAIL %s weight dequantization type=%d\n", c.name, c.down);
                return 2;
            }
            double sum = 0;
            for (int i = 0; i < kCols; ++i) sum += (double) wd[i] * (double) hd[i];
            dref[t][r] = sum;
        }
    }

    Stats stats;
    std::vector<float> out(kRows);
    float* op[1] = {out.data()};
    const void* hq[1] = {acts[0].data()};
    native_down_rows(f, blob.data(), hq, 1, op, 0, kRows);
    for (int r = 0; r < kRows; ++r) {
        if (std::memcmp(&ref[0][r], &out[r], sizeof(float)) != 0) {
            std::printf("FAIL %s scalar-reference parity\n", c.name);
            return 1;
        }
        stats.add(out[r], dref[0][r]);
    }

    for (int nt : {0, 1, 2, 4, 8}) {
        const int rows = std::max(nt, 1);
        std::vector<float> out_nt((size_t) rows * kRows, -7654.25f);
        const void* hq_nt[kMaxTokens] = {};
        float* op_nt[kMaxTokens] = {};
        for (int t = 0; t < nt; ++t) {
            hq_nt[t] = acts[t].data();
            op_nt[t] = out_nt.data() + (size_t) t * kRows;
        }
        native_down_rows(f, blob.data(), hq_nt, nt, op_nt, 0, kRows);
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < kRows; ++r) {
                const float got = out_nt[(size_t) t * kRows + r];
                if (std::memcmp(&ref[t][r], &got, sizeof(float)) != 0) {
                    std::printf("FAIL %s parity nt=%d token=%d row=%d\n", c.name, nt, t, r);
                    return 1;
                }
                stats.add(got, dref[t][r]);
            }
        }
        if (nt == 0) {
            for (float v : out_nt) {
                if (std::memcmp(&v, &out_nt[0], sizeof(float)) != 0) {
                    std::printf("FAIL %s nt=0 overwrote output\n", c.name);
                    return 1;
                }
            }
        }
    }
    std::printf("%s double_reference max_abs=%.3g max_rel=%.3g\n", c.name, stats.max_abs, stats.max_rel);

    if (!check_ratio) return 0;

    std::vector<double> scalar_us, native_us;
    for (int trial = 0; trial < 5; ++trial) {
        native_down_rows(f, blob.data(), hq, 1, op, 0, kRows);
        for (int r = 0; r < kRows; ++r)
            traits->vec_dot(kCols, &out[r], 0, down.data() + (size_t) r * f.d_row, 0, acts[0].data(), 0, 1);

        const double s0 = now_us();
        for (int it = 0; it < kReps; ++it)
            for (int r = 0; r < kRows; ++r)
                traits->vec_dot(kCols, &out[r], 0, down.data() + (size_t) r * f.d_row, 0, acts[0].data(), 0, 1);
        const double s1 = now_us();
        for (int it = 0; it < kReps; ++it) native_down_rows(f, blob.data(), hq, 1, op, 0, kRows);
        const double n1 = now_us();
        scalar_us.push_back((s1 - s0) / kReps);
        native_us.push_back((n1 - s1) / kReps);
    }
    std::sort(scalar_us.begin(), scalar_us.end());
    std::sort(native_us.begin(), native_us.end());
    const double ratio = scalar_us[2] / native_us[2];
    const double bytes = (double) kRows * f.d_row + f.h_bytes;
    const double scalar_gbs = bytes / (scalar_us[2] * 1e-6) / 1e9;
    const double native_gbs = bytes / (native_us[2] * 1e-6) / 1e9;
    std::printf("%s scalar=%.1f us (%.1f GB/s) native=%.1f us (%.1f GB/s) ratio=%.3fx required>=%.3fx\n",
                c.name, scalar_us[2], scalar_gbs, native_us[2], native_gbs, ratio, c.min_ratio);
    if (ratio < c.min_ratio) {
        std::printf("FAIL %s single-token dispatch did not reach the required ratio\n", c.name);
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const bool parity_only = argc > 1 && std::string(argv[1]) == "--parity-only";
    if (!cpu_avx2_ok() || cpu_avx512_ok() || cpu_avxvnni_ok()) {
        std::printf("SKIP: this test is for AVX2 without AVX-512/VNNI\n");
        return 77;
    }
    const Case cases[] = {
        {19, 19, "IQ1_S", 1.05},
        {19, 16, "IQ2_XXS", 1.02},
        {16, 17, "IQ2_XS", 1.02},
        {16, 18, "IQ3_XXS_scalar_guard", 0.90},
        {16, 21, "IQ3_S_scalar_guard", 0.90},
        {16, 22, "IQ2_S_scalar_guard", 0.90},
        {16, 23, "IQ4_XS_scalar_guard", 0.90},
        {16, 29, "IQ1_M_scalar_guard", 0.90},
    };
    int failures = 0;
    for (const Case& c : cases) failures += run_case(c, !parity_only);
    std::printf("native_down_single_token_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
