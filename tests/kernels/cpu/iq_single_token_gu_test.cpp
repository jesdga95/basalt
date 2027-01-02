// Parity and dispatch checks for single-token native gate/up rows.
#include "iq_avx2_test.hpp"

#include "basalt/kernels/cpu/iq1_avx2.hpp"
#include "basalt/kernels/cpu/iq_avx2.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

// The dispatch under test is native_expert.cpp itself, compiled into this file with two of its calls counted: ggml's
// scalar dot and the IQ1 row kernel.  The counts say which path a layer takes, on any machine under any load.
namespace {

constexpr int kTraits = 64;
int64_t g_dots = 0;        // scalar dot calls
int64_t g_iq1_rows = 0;    // rows through iq1_256_rows, one per token
int64_t g_iq256_rows = 0;  // rows through iq_exact_256_rows, one per token
ggml_vec_dot_t g_dot[kTraits] = {};

// One counted callback per ggml type: gu_rows_ggml looks both traits up before it calls either dot, so a callback
// shared by two types would send a mixed layer's gate rows through the up type's dot.
template <int I>
void counted_dot(int n, float* s, size_t bs, const void* x, size_t bx, const void* y, size_t by, int nrc) {
    ++g_dots;
    g_dot[I](n, s, bs, x, bx, y, by, nrc);
}

template <int... I>
constexpr std::array<ggml_vec_dot_t, kTraits> counted_dots(std::integer_sequence<int, I...>) {
    return {&counted_dot<I>...};
}

const std::array<ggml_vec_dot_t, kTraits> g_counted_dot = counted_dots(std::make_integer_sequence<int, kTraits>{});

const ggml_type_traits_cpu* counted_traits(ggml_type type) {
    static ggml_type_traits_cpu counted[kTraits];
    const int idx = (int) type >= 0 && (int) type < kTraits ? (int) type : 0;
    counted[idx] = *ggml_get_type_traits_cpu(type);
    g_dot[idx] = counted[idx].vec_dot;
    counted[idx].vec_dot = g_counted_dot[idx];
    return &counted[idx];
}

void counted_iq1_256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                          float* const* out, int r0, int r1) {
    g_iq1_rows += (int64_t) nt * (r1 - r0);
    basalt::kernels::cpu::iq1_256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
}

void counted_iq_exact_256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                               float* const* out, int r0, int r1) {
    g_iq256_rows += (int64_t) nt * (r1 - r0);
    basalt::kernels::cpu::iq_exact_256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace

static int gather_override = -1;
#define iq256_gathers_vnni() (gather_override < 0 ? iq256_gathers_vnni() : gather_override != 0)
#define ggml_get_type_traits_cpu counted_traits
#define iq1_256_rows counted_iq1_256_rows
#define iq_exact_256_rows counted_iq_exact_256_rows
#include "kernels/cpu/native_expert.cpp"
#undef iq256_gathers_vnni
#undef ggml_get_type_traits_cpu
#undef iq1_256_rows
#undef iq_exact_256_rows

namespace {

using namespace basalt::kernels::cpu;
using namespace iq_avx2_test;

constexpr int kRows = 5120;
constexpr int kCols = 2304;
constexpr int kPairs = 40;
constexpr int kMaxTokens = 8;

struct GuCase {
    int gu_type;
    int up_type;
    const char* name;
    int want_iq1;    // expected iq1_256_rows halves at nt=1 (0, 1, or 2)
    int want_iq256;  // expected iq_exact_256_rows halves at nt=1 (0, 1, or 2)
    double min_ratio;
};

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

void fill_half(std::vector<uint8_t>& buf, int type, uint64_t seed) {
    fill(buf, type, seed, 0);
    if (type == GGML_TYPE_IQ1_M) {
        // IQ1_M keeps its FP16 scale in the high nibbles of four scale words, not in a leading half.
        const size_t bs = ggml_type_size(GGML_TYPE_IQ1_M);
        const uint16_t nib[4] = {0x0, 0x0, 0x8, 0x2};
        for (size_t b = 0; b + bs <= buf.size(); b += bs) {
            uint16_t sc[4];
            std::memcpy(sc, buf.data() + b + 48, sizeof sc);
            for (int i = 0; i < 4; ++i) sc[i] = (uint16_t) ((sc[i] & 0x0fff) | (nib[i] << 12));
            std::memcpy(buf.data() + b + 48, sc, sizeof sc);
        }
    }
}

void fill_gu_weights(std::vector<uint8_t>& blob, const NativeFmt& f, uint64_t seed) {
    std::vector<uint8_t> g(f.up_off), u(f.down_off - f.up_off);
    fill_half(g, f.gu_type, seed);
    fill_half(u, f.up_type, seed + 17);
    std::memcpy(blob.data(), g.data(), g.size());
    std::memcpy(blob.data() + f.up_off, u.data(), u.size());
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
    if (!native_fmt(c.gu_type, GGML_TYPE_IQ2_XXS, kRows, kCols, f, err, 10.f, c.up_type)) {
        std::printf("FAIL %s native_fmt: %s\n", c.name, err.c_str());
        return 2;
    }
    if (f.tail != 0) {
        std::printf("FAIL %s gu fixture is not an unscaled IQ layer\n", c.name);
        return 2;
    }

    std::vector<uint8_t> blob(f.bytes, 0);
    fill_gu_weights(blob, f, 1200 + (uint64_t) c.gu_type * 37 + (uint64_t) c.up_type);
    std::mt19937 rng(91 + (unsigned) c.gu_type * 13 + (unsigned) c.up_type);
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
        if (!dequantize(blob.data() + (size_t) r * f.gu_row, c.gu_type, kRows, wg) ||
            !dequantize(blob.data() + f.up_off + (size_t) r * f.up_row, c.up_type, kRows, wu)) {
            std::printf("FAIL %s gu weight dequantization types=%d,%d\n", c.name, c.gu_type, c.up_type);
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

    // Every gate and up row goes through exactly one path, and the forced path's output is bit-exact too.
    g_dots = g_iq1_rows = g_iq256_rows = 0;
    gather_override = c.want_iq256 != 0;
    native_gu_rows(f, blob.data(), one_act, 1, native_op, 0, kCols);
    gather_override = -1;
    for (int r = 0; r < kCols; ++r) {
        if (std::memcmp(&native[r], &ref[0][r], sizeof(float)) != 0) {
            std::printf("FAIL %s gu forced-path parity row=%d\n", c.name, r);
            return 1;
        }
    }
    const bool fast = c.want_iq1 + c.want_iq256 > 0;
    const int64_t want_dots = (int64_t) (2 - c.want_iq1 - c.want_iq256) * kCols;
    const int64_t want_iq1 = (int64_t) c.want_iq1 * kCols;
    const int64_t want_iq256 = (int64_t) c.want_iq256 * kCols;
    std::printf("%s gu one token: %lld scalar dots (want %lld), %lld IQ1 rows (want %lld), %lld IQ256 rows (want %lld)\n",
                c.name, (long long) g_dots, (long long) want_dots, (long long) g_iq1_rows, (long long) want_iq1,
                (long long) g_iq256_rows, (long long) want_iq256);
    if (g_dots != want_dots || g_iq1_rows != want_iq1 || g_iq256_rows != want_iq256) {
        std::printf("FAIL %s single-token gu dispatch took the wrong path\n", c.name);
        return 1;
    }

    // The scalar layers run the reference's own dots, so a clock would only compare that code with itself.
    if (!fast || !check_speed || c.min_ratio <= 0.0) return 0;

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
    const double bytes = (double) f.down_off + f.act_bytes;
    std::printf("%s gu scalar=%.1f us (%.1f GB/s) native=%.1f us (%.1f GB/s) ratio=%.3fx required>=%.3fx\n",
                c.name, scalar_us, bytes / (scalar_us * 1e-6) / 1e9, native_us, bytes / (native_us * 1e-6) / 1e9,
                ratio, c.min_ratio);
    if (ratio < c.min_ratio) {
        std::printf("FAIL %s single-token gu fast path is not faster than the scalar dots\n", c.name);
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const bool parity_only = argc > 1 && std::string(argv[1]) == "--parity-only";
    if (!cpu_avx2_ok() || cpu_avx512_ok()) {
        std::printf("SKIP: this test is for AVX2 without AVX-512\n");
        return 77;
    }
    const bool vnni = cpu_avxvnni_ok();
    if (!vnni && !cpu_bmi2_fast_ok()) {
        std::printf("SKIP: this test needs AVX-VNNI or fast BMI2 on AVX2\n");
        return 77;
    }
    std::vector<GuCase> gu_cases;
    if (vnni) {
        // Exercise both gather decisions even when a worker stays on one kind of core.
        // Gate >=1.05x on formats with a wide margin across gather and non-gather AVX-VNNI modes; check >=0.95x
        // on formats whose non-gather mode sits near parity with ggml's AVX2 dot.
        gu_cases = {
            {19, 19, "IQ1_S_gu_vnni", 2, 0, 1.05},
            {29, 29, "IQ1_M_gu_vnni", 2, 0, 1.05},
            {16, 16, "IQ2_XXS_gu_vnni", 0, 2, 0.95},
            {17, 17, "IQ2_XS_gu_vnni", 0, 2, 0.95},
            {22, 22, "IQ2_S_gu_vnni", 0, 2, 0.95},
            {18, 18, "IQ3_XXS_gu_vnni", 0, 2, 0.95},
            {16, 16, "IQ2_XXS_gu_no_gather", 0, 0, 0.0},
            {22, 22, "IQ2_S_gu_no_gather", 0, 0, 0.0},
            {22, 18, "IQ2_S_IQ3_XXS_mixed_no_gather", 0, 0, 0.0},
            {18, 18, "IQ3_XXS_gu_no_gather", 0, 0, 0.0},
            {21, 21, "IQ3_S_gu_vnni", 0, 2, 1.05},
            {23, 23, "IQ4_XS_gu_vnni", 0, 2, 0.95},
            {22, 18, "IQ2_S_IQ3_XXS_mixed_vnni", 0, 2, 0.0},
            {19, 18, "IQ1_S_IQ3_XXS_mixed_vnni", 1, 1, 0.0},
        };
    } else {
        gu_cases = {
            {19, 19, "IQ1_S_gu", 2, 0, 1.05},
            {16, 16, "IQ2_XXS_gu_scalar_guard", 0, 0, 0.0},
            {17, 17, "IQ2_XS_gu_scalar_guard", 0, 0, 0.0},
            {22, 22, "IQ2_S_gu_scalar_guard", 0, 0, 0.0},
            {18, 18, "IQ3_XXS_gu_scalar_guard", 0, 0, 0.0},
            {21, 21, "IQ3_S_gu_scalar_guard", 0, 0, 0.0},
            {23, 23, "IQ4_XS_gu_scalar_guard", 0, 0, 0.0},
            {29, 29, "IQ1_M_gu_scalar_guard", 0, 0, 0.0},
        };
    }
    int failures = 0;
    for (const GuCase& c : gu_cases) failures += run_gu_case(c, !parity_only);
    std::printf("iq_single_token_gu_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
