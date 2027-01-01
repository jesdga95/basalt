// Parity and dispatch checks for single-token native gate/up rows.
#include "iq_avx2_test.hpp"

#include "basalt/kernels/cpu/iq1_avx2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// The dispatch under test is native_expert.cpp itself, compiled into this file with two of its calls counted: ggml's
// scalar dot and the IQ1 row kernel.  The counts say which path a layer takes, on any machine under any load.
namespace {

int64_t g_dots = 0;       // scalar dot calls
int64_t g_iq1_rows = 0;   // rows through iq1_256_rows, one per token
ggml_vec_dot_t g_dot = nullptr;

void counted_dot(int n, float* s, size_t bs, const void* x, size_t bx, const void* y, size_t by, int nrc) {
    ++g_dots;
    g_dot(n, s, bs, x, bx, y, by, nrc);
}

// One copy is enough: gate and up have the same type in every case here.
const ggml_type_traits_cpu* counted_traits(ggml_type type) {
    static ggml_type_traits_cpu counted;
    counted = *ggml_get_type_traits_cpu(type);
    g_dot = counted.vec_dot;
    counted.vec_dot = counted_dot;
    return &counted;
}

void counted_iq1_256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                          float* const* out, int r0, int r1) {
    g_iq1_rows += (int64_t) nt * (r1 - r0);
    basalt::kernels::cpu::iq1_256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace

#define ggml_get_type_traits_cpu counted_traits
#define iq1_256_rows counted_iq1_256_rows
#include "kernels/cpu/native_expert.cpp"
#undef ggml_get_type_traits_cpu
#undef iq1_256_rows

namespace {

using namespace basalt::kernels::cpu;
using namespace iq_avx2_test;

constexpr int kRows = 5120;
constexpr int kCols = 2304;
constexpr int kPairs = 40;
constexpr int kMaxTokens = 8;

struct GuCase {
    int type;
    const char* name;
    bool fast;   // one token takes the IQ1 row kernel; false: ggml's scalar dot, nothing else
};

// The fast path's least speed-up over the scalar dots.  The kernel is well above it, so only a real slowdown gets here.
constexpr double kMinRatio = 1.05;

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The IQ cases have no scale tail.  This is the test-local form of native_expert.cpp's gu_rows_ggml: the same ggml
// vec_dot calls and the same swiglu expression, including the positive SwiGLU limit.
void gu_rows_ggml_reference(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                            int r0, int r1) {
    const SwiGlu glu = {f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    const ggml_vec_dot_t dot = ggml_get_type_traits_cpu((ggml_type) f.gu_type)->vec_dot;
    const ggml_vec_dot_t dot_u = ggml_get_type_traits_cpu((ggml_type) f.up_type)->vec_dot;
    const int n = (int) f.n_embd;
    float sg = 1.f, su = 1.f;
    if (f.gu_type == GGML_TYPE_NVFP4) {
        std::memcpy(&sg, blob + f.bytes - f.tail, 4);
        std::memcpy(&su, blob + f.bytes - f.tail + 4, 4);
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * f.gu_row;
        const uint8_t* ur = blob + f.up_off + (size_t) r * f.up_row;
        for (int t = 0; t < nt; ++t) {
            float g = 0.f, u = 0.f;
            dot(n, &g, 0, gr, 0, act[t], 0, 1);
            dot_u(n, &u, 0, ur, 0, act[t], 0, 1);
            if (f.tail) {
                g *= sg;
                u *= su;
            }
            ff[t][r] = swiglu(glu, g, u);
        }
    }
}

void fill_gu_weights(std::vector<uint8_t>& blob, const NativeFmt& f, int type, uint64_t seed) {
    std::vector<uint8_t> gu_up(f.down_off);
    fill(gu_up, type, seed, 0);
    if (type == GGML_TYPE_IQ1_M) {
        // IQ1_M keeps its FP16 scale in the high nibbles of four scale words, not in a leading half.
        const size_t bs = ggml_type_size(GGML_TYPE_IQ1_M);
        const uint16_t nib[4] = {0x0, 0x0, 0x8, 0x2};
        for (size_t b = 0; b + bs <= gu_up.size(); b += bs) {
            uint16_t sc[4];
            std::memcpy(sc, gu_up.data() + b + 48, sizeof sc);
            for (int i = 0; i < 4; ++i) sc[i] = (uint16_t) ((sc[i] & 0x0fff) | (nib[i] << 12));
            std::memcpy(gu_up.data() + b + 48, sc, sizeof sc);
        }
    }
    std::memcpy(blob.data(), gu_up.data(), gu_up.size());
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

int run_gu_case(const GuCase& c, bool check_speed) {
    NativeFmt f;
    std::string err;
    if (!native_fmt(c.type, GGML_TYPE_IQ2_XXS, kRows, kCols, f, err, 10.f)) {
        std::printf("FAIL %s native_fmt: %s\n", c.name, err.c_str());
        return 2;
    }
    if (f.up_type != f.gu_type || f.tail != 0) {
        std::printf("FAIL %s gu fixture is not a uniform, unscaled IQ layer\n", c.name);
        return 2;
    }

    std::vector<uint8_t> blob(f.bytes, 0);
    fill_gu_weights(blob, f, c.type, 1200 + (uint64_t) c.type);
    std::mt19937 rng(91 + (unsigned) c.type);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<float>> x(kMaxTokens, std::vector<float>(kRows));
    std::vector<std::vector<uint8_t>> acts(kMaxTokens, std::vector<uint8_t>(f.act_bytes));
    for (int t = 0; t < kMaxTokens; ++t) {
        for (float& v : x[t]) v = nd(rng);
        native_quant_act(f, x[t].data(), acts[t].data());
    }

    std::vector<std::vector<float>> ref(kMaxTokens, std::vector<float>(kCols));
    const void* ap[kMaxTokens] = {};
    float* refp[kMaxTokens] = {};
    for (int t = 0; t < kMaxTokens; ++t) {
        ap[t] = acts[t].data();
        refp[t] = ref[t].data();
    }
    gu_rows_ggml_reference(f, blob.data(), ap, kMaxTokens, refp, 0, kCols);

    for (int nt : {0, 1, 2, 4, 8}) {
        const int rows = std::max(nt, 1);
        std::vector<float> out((size_t) rows * kCols, -7654.25f);
        const void* ap_nt[kMaxTokens] = {};
        float* op_nt[kMaxTokens] = {};
        for (int t = 0; t < nt; ++t) {
            ap_nt[t] = acts[t].data();
            op_nt[t] = out.data() + (size_t) t * kCols;
        }
        native_gu_rows(f, blob.data(), ap_nt, nt, op_nt, 0, kCols);
        size_t diffs = 0;
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < kCols; ++r) {
                const float got = out[(size_t) t * kCols + r];
                if (std::memcmp(&got, &ref[t][r], sizeof(float)) != 0) {
                    if (diffs == 0)
                        std::printf("FAIL %s gu parity nt=%d token=%d row=%d\n", c.name, nt, t, r);
                    ++diffs;
                }
            }
        }
        if (diffs != 0) {
            std::printf("FAIL %s gu parity nt=%d: %zu bit diffs\n", c.name, nt, diffs);
            return 1;
        }
        if (nt == 0) {
            for (float v : out) {
                if (std::memcmp(&v, &out[0], sizeof(float)) != 0) {
                    std::printf("FAIL %s gu nt=0 overwrote output\n", c.name);
                    return 1;
                }
            }
        }
    }
    std::printf("%s gu bit-exact vs ggml at nt=0,1,2,4,8: 0 bit diffs\n", c.name);

    // A small plain-C reference checks the fixture itself as well as the bit-exact ggml comparison above.
    Stats stats;
    std::vector<float> ad;
    if (!dequantize(acts[0].data(), f.gu_act, kRows, ad)) {
        std::printf("FAIL %s gu activation dequantization type=%d\n", c.name, f.gu_act);
        return 2;
    }
    for (int r : {0, 1, 97, kCols - 1}) {
        std::vector<float> wg, wu;
        if (!dequantize(blob.data() + (size_t) r * f.gu_row, c.type, kRows, wg) ||
            !dequantize(blob.data() + f.up_off + (size_t) r * f.up_row, c.type, kRows, wu)) {
            std::printf("FAIL %s gu weight dequantization type=%d\n", c.name, c.type);
            return 2;
        }
        double g = 0.0, u = 0.0;
        for (int i = 0; i < kRows; ++i) {
            g += (double) wg[i] * (double) ad[i];
            u += (double) wu[i] * (double) ad[i];
        }
        if (g > 10.0) g = 10.0;
        u = std::max(std::min(u, 10.0), -10.0);
        const double want = (g / (1.0 + std::exp(-g))) * u;
        stats.add(ref[0][r], want);
    }
    std::printf("%s gu double_reference max_abs=%.3g max_rel=%.3g\n", c.name, stats.max_abs, stats.max_rel);

    const void* one_act[1] = {acts[0].data()};
    std::vector<float> scalar(kCols), native(kCols);
    float* scalar_op[1] = {scalar.data()};
    float* native_op[1] = {native.data()};

    // Every gate and up row goes through exactly one path.
    g_dots = g_iq1_rows = 0;
    native_gu_rows(f, blob.data(), one_act, 1, native_op, 0, kCols);
    const int64_t want_dots = c.fast ? 0 : 2 * kCols, want_iq1 = c.fast ? 2 * kCols : 0;
    std::printf("%s gu one token: %lld scalar dots (want %lld), %lld IQ1 kernel rows (want %lld)\n", c.name,
                (long long) g_dots, (long long) want_dots, (long long) g_iq1_rows, (long long) want_iq1);
    if (g_dots != want_dots || g_iq1_rows != want_iq1) {
        std::printf("FAIL %s single-token gu dispatch took the wrong path\n", c.name);
        return 1;
    }

    // The scalar layers run the reference's own dots, so a clock would only compare that code with itself.
    if (!c.fast || !check_speed) return 0;

    // The best of many short, alternating calls: a busy machine slows some of them, not all.
    double scalar_us = 1e30, native_us = 1e30;
    for (int i = 0; i < kPairs; ++i) {
        const double t0 = now_us();
        gu_rows_ggml_reference(f, blob.data(), one_act, 1, scalar_op, 0, kCols);
        const double t1 = now_us();
        native_gu_rows(f, blob.data(), one_act, 1, native_op, 0, kCols);
        const double t2 = now_us();
        scalar_us = std::min(scalar_us, t1 - t0);
        native_us = std::min(native_us, t2 - t1);
    }
    const double ratio = scalar_us / native_us;
    std::printf("%s gu scalar=%.1f us/call native=%.1f us/call ratio=%.3fx required>=%.3fx\n", c.name, scalar_us,
                native_us, ratio, kMinRatio);
    if (ratio < kMinRatio) {
        std::printf("FAIL %s single-token gu fast path is not faster than the scalar dots\n", c.name);
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const bool parity_only = argc > 1 && std::string(argv[1]) == "--parity-only";
    if (!cpu_avx2_ok() || cpu_avx512_ok() || cpu_avxvnni_ok() || !cpu_bmi2_fast_ok()) {
        std::printf("SKIP: this test is for AVX2 without AVX-512/VNNI and with fast BMI2\n");
        return 77;
    }
    const GuCase gu_cases[] = {
        {19, "IQ1_S_gu", true},
        {16, "IQ2_XXS_gu_scalar_guard", false},
        {17, "IQ2_XS_gu_scalar_guard", false},
        {22, "IQ2_S_gu_scalar_guard", false},
        {18, "IQ3_XXS_gu_scalar_guard", false},
        {21, "IQ3_S_gu_scalar_guard", false},
        {23, "IQ4_XS_gu_scalar_guard", false},
        {29, "IQ1_M_gu_scalar_guard", false},
    };
    int failures = 0;
    for (const GuCase& c : gu_cases) failures += run_gu_case(c, !parity_only);
    std::printf("iq_single_token_gu_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
