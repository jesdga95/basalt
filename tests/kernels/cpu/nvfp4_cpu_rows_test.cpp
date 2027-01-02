#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/kernels/cpu/nvfp4_avx512.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {
enum class Mode { Avx2Base, Avx2Dpbusd, Avx2Vnni, Avx2Disp, Avx512 };

const char* mode_name(Mode m) {
    switch (m) {
        case Mode::Avx2Base: return "AVX2-base";
        case Mode::Avx2Dpbusd: return "AVX2-vnni";
        case Mode::Avx2Vnni: return "AVX2-vnni8";
        case Mode::Avx2Disp: return "AVX2";
        case Mode::Avx512: return "AVX512";
    }
    return "";
}

void run_mode(Mode m, bool gate, const uint8_t* w, size_t stride, size_t up, int n, const void* const* act, int nt,
              float* const* out, int r0, int r1, const cpu::SwiGlu& glu = {}) {
    if (gate) {
        switch (m) {
            case Mode::Avx2Base: cpu::nvfp4_256_gu_rows_base(w, stride, up, n, .1f, .1f, glu, act, nt, out, r0, r1); break;
            case Mode::Avx2Dpbusd: cpu::nvfp4_256_gu_rows_dpbusd(w, stride, up, n, .1f, .1f, glu, act, nt, out, r0, r1); break;
            case Mode::Avx2Vnni: cpu::nvfp4_256_gu_rows_vnni(w, stride, up, n, .1f, .1f, glu, act, nt, out, r0, r1); break;
            case Mode::Avx2Disp: cpu::nvfp4_256_gu_rows(w, stride, up, n, .1f, .1f, glu, act, nt, out, r0, r1); break;
            case Mode::Avx512: cpu::nvfp4_512_gu_rows(w, stride, up, n, .1f, .1f, glu, act, nt, out, r0, r1); break;
        }
    } else {
        switch (m) {
            case Mode::Avx2Base: cpu::nvfp4_256_down_rows_base(w, stride, n, .1f, act, nt, out, r0, r1); break;
            case Mode::Avx2Dpbusd: cpu::nvfp4_256_down_rows_dpbusd(w, stride, n, .1f, act, nt, out, r0, r1); break;
            case Mode::Avx2Vnni: cpu::nvfp4_256_down_rows_vnni(w, stride, n, .1f, act, nt, out, r0, r1); break;
            case Mode::Avx2Disp: cpu::nvfp4_256_down_rows(w, stride, n, .1f, act, nt, out, r0, r1); break;
            case Mode::Avx512: cpu::nvfp4_512_down_rows(w, stride, n, .1f, act, nt, out, r0, r1); break;
        }
    }
}

// The card's softcapped SwiGLU (swiglu_softcap_q8_1_entries_kernel), spelled out here as the reference: the caps on gate
// and up, the sigmoid on the raw gate.
constexpr float kCapG = 1.5f, kCapU = 1.f;
float card_softcap(float g, float u) { return (kCapG * std::tanh(g / kCapG)) * (1.0f / (1.0f + std::exp(-g))) * (kCapU * std::tanh(u / kCapU)); }
double card_softcap(double g, double u) { return kCapG * std::tanh(g / kCapG) / (1 + std::exp(-g)) * (kCapU * std::tanh(u / kCapU)); }

// `limited`: the SwiGLU limit at the median |gate/up| of the reference, so about half the values are capped or clamped;
// `softcap`: the softcapped SwiGLU, its caps near the values' spread so that tanh bends them
int check(int n, int rows, bool gate, bool edge_scales, Mode mode, bool limited = false, bool softcap = false) {
    constexpr int T = 8;
    const bool wide = mode == Mode::Avx512;
    const size_t stride = ggml_row_size(GGML_TYPE_NVFP4, n), up = stride * rows;
    std::vector<uint8_t> weights(up * (gate ? 2 : 1));
    std::mt19937 rng(42 + n + rows);
    for (size_t i = 0; i < weights.size(); i += 36) {
        for (int k = 0; k < 4; ++k) weights[i + k] = edge_scales ? (uint8_t) ((i / 36 * 4 + k) & 0xff)
                                             : (uint8_t) (0x20 + rng() % 24);
        for (int k = 4; k < 36; ++k) weights[i + k] = (uint8_t) rng();
    }
    const auto traits = wide ? ggml_get_type_traits_cpu_avx512 : ggml_get_type_traits_cpu_avx2;
    const auto* q = traits(GGML_TYPE_Q8_0);
    const auto* dot = traits(GGML_TYPE_NVFP4);
    const auto* dw = ggml_get_type_traits(GGML_TYPE_NVFP4);
    const auto* dx = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<std::vector<uint8_t>> packed(T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_0, n)));
    std::vector<std::vector<float>> x(T, std::vector<float>(n));
    std::vector<std::vector<float>> ref(T, std::vector<float>(rows)), got(T, std::vector<float>(rows));
    std::vector<std::vector<double>> expected(T, std::vector<double>(rows));
    const void* act[T];
    float* out[T];
    std::normal_distribution<float> nd(0, .25f);
    for (int t = 0; t < T; ++t) {
        for (float& v : x[t]) v = nd(rng);
        q->from_float(x[t].data(), packed[t].data(), n);
        dx->to_float(packed[t].data(), x[t].data(), n);
        act[t] = packed[t].data();
        out[t] = got[t].data();
    }
    int bad = 0;
    double max_abs = 0, max_rel = 0;
    std::vector<float> w(n), u(n);
    float lim = 0.f;
    int capped = 0;
    if (limited) {
        std::vector<float> mags;
        for (int r = 0; r < rows; ++r)
            for (int t = 0; t < T; ++t) {
                float a = 0;
                dot->vec_dot(n, &a, 0, weights.data() + stride * r, 0, act[t], 0, 1);
                mags.push_back(std::abs(a * .1f));
            }
        std::nth_element(mags.begin(), mags.begin() + mags.size() / 2, mags.end());
        lim = mags[mags.size() / 2];
    }
    for (int r = 0; r < rows; ++r) {
        dw->to_float(weights.data() + stride * r, w.data(), n);
        if (gate) dw->to_float(weights.data() + up + stride * r, u.data(), n);
        for (int t = 0; t < T; ++t) {
            float a = 0, b = 0;
            dot->vec_dot(n, &a, 0, weights.data() + stride * r, 0, act[t], 0, 1);
            if (gate) dot->vec_dot(n, &b, 0, weights.data() + up + stride * r, 0, act[t], 0, 1);
            a *= .1f;
            b *= .1f;
            if (lim > 0.f) {
                capped += a > lim || std::abs(b) > lim;
                a = std::fmin(a, lim);
                b = std::fmax(std::fmin(b, lim), -lim);
            }
            capped += softcap && (std::abs(a) > kCapG || std::abs(b) > kCapU);
            ref[t][r] = !gate ? a : softcap ? card_softcap(a, b) : (a / (1.f + std::exp(-a))) * b;
            double da = 0, db = 0;
            for (int i = 0; i < n; ++i) {
                da += (double) w[i] * x[t][i];
                if (gate) db += (double) u[i] * x[t][i];
            }
            da *= (double) .1f;
            db *= (double) .1f;
            if (lim > 0.f) {
                da = std::min(da, (double) lim);
                db = std::max(std::min(db, (double) lim), -(double) lim);
            }
            expected[t][r] = !gate ? da : softcap ? card_softcap(da, db) : da / (1 + std::exp(-da)) * db;
        }
    }
    for (int nt = 1; nt <= T; ++nt) for (int offset = 0; offset + nt <= T; ++offset) {
        auto run = [&](int r0, int r1) {
            run_mode(mode, gate, weights.data(), stride, up, n, act + offset, nt, out, r0, r1,
                     softcap ? cpu::SwiGlu{0.f, kCapG, kCapU} : cpu::SwiGlu{lim});
        };
        run(0, rows);
        for (int t = 0; t < nt; ++t) {
            if (std::memcmp(out[t], ref[t + offset].data(), rows * sizeof(float))) ++bad;
            for (int r = 0; r < rows; ++r) {
                const double want = expected[t + offset][r];
                const double err = std::abs(out[t][r] - want);
                max_abs = std::max(max_abs, err);
                max_rel = std::max(max_rel, err / std::max(1e-8, std::abs(want)));
                // a value within rounding of the limit may land on either side of it: the double one is not capped
                const double tol = lim > 0.f ? 1e-4 + 5e-4 * std::abs(want) : 1e-5 + 5e-5 * std::abs(want);
                if (!std::isfinite(out[t][r]) || err > tol) ++bad;
            }
        }
        for (int t = 0; t < T; ++t) std::fill(got[t].begin(), got[t].end(), -12345.f);
        int r0 = 0;
        for (int width : {1, 2, 7, 13, rows}) {
            const int r1 = std::min(rows, r0 + width);
            run(r0, r1);
            for (int t = 0; t < nt; ++t) {
                if (std::memcmp(out[t], ref[t + offset].data(), r1 * sizeof(float))) ++bad;
                for (int r = r1; r < rows; ++r) if (out[t][r] != -12345.f) ++bad;
            }
            for (int t = nt; t < T; ++t)
                for (float v : got[t]) if (v != -12345.f) ++bad;
            r0 = r1;
        }
    }
    if ((limited || softcap) && capped == 0) ++bad;
    std::printf("NVFP4 %s %s n=%d rows=%d%s: double reference max_abs=%.3g max_rel=%.3g; "
                "ggml identity, widths, positions and tails: %s\n", mode_name(mode),
                gate ? "gate/up" : "down", n, rows, limited ? " limited" : softcap ? " softcapped" : "",
                max_abs, max_rel, bad ? "FAIL" : "PASS");
    return bad;
}

// Each Q8_0 row selects one value of the same NVFP4 block, without using either quantizer.
int check_one_hot(Mode mode) {
    constexpr int T = 8;
    // Scales 1, 2, 4 and 8. In each group the high nibble is eight columns after the low one.
    uint8_t weights[36] = {0x38, 0x40, 0x48, 0x50};
    weights[4] = 0xf2;
    weights[4 + 8 + 7] = 0x5b;
    weights[4 + 16] = 0xa7;
    weights[4 + 24 + 7] = 0x1e;
    const int column[T] = {0, 8, 23, 31, 32, 40, 55, 63};
    const float want[T] = {1, -6, -3, 6, 24, -4, -32, 4};
    alignas(32) uint8_t packed[T][68] = {};
    const void* act[T];
    float got[T] = {};
    float* out[T];
    for (int t = 0; t < T; ++t) {
        packed[t][1] = packed[t][35] = 0x3c;   // both fp16 scales are 1
        packed[t][2 + 34 * (column[t] / 32) + column[t] % 32] = 1;
        act[t] = packed[t];
        out[t] = &got[t];
    }
    run_mode(mode, false, weights, sizeof(weights), 0, 64, act, T, out, 0, 1);
    int bad = 0;
    for (int t = 0; t < T; ++t)
        if (got[t] != 0.1f * want[t]) {
            std::printf("NVFP4 %s column %d: got %g, expected %g\n", mode_name(mode), column[t], got[t], 0.1f * want[t]);
            ++bad;
        }
    return bad;
}

// All scale bytes, including bit 7, and all signed activation bytes. The encoder emits [-127,127];
// a raw -128 cannot be negated in int8, so check the AVX2 result against the decoded weight.
int check_avx2_scale_bytes() {
    constexpr int n = 64, rows = 256, T = 8;
    alignas(32) uint8_t weights[rows][36] = {};
    float w[rows][n];
    const auto* traits = ggml_get_type_traits(GGML_TYPE_NVFP4);
    for (int r = 0; r < rows; ++r) {
        std::fill_n(weights[r], 4, (uint8_t)r);
        std::fill_n(weights[r] + 4, 32, (uint8_t)0xf7);
        traits->to_float(weights[r], w[r], n);
    }
    alignas(32) uint8_t packed[T][68] = {};
    const void* act[T];
    float got[T][rows] = {};
    float* out[T];
    for (int t = 0; t < T; ++t) {
        packed[t][1] = packed[t][35] = 0x3c;  // fp16 scales of 1
        act[t] = packed[t];
        out[t] = got[t];
    }
    int bad = 0;
    for (int a = -128; a < 128; ++a) {
        for (int t = 0; t < T; ++t)
            packed[t][2 + (t / 4) * 34 + (t % 4) * 8] = (uint8_t)a;
        run_mode(Mode::Avx2Base, false, weights[0], 36, 0, n, act, T, out, 0, rows);
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < rows; ++r)
                if (got[t][r] != .1f * (a * w[r][t * 8])) ++bad;
    }
    std::printf("NVFP4 AVX2 scale and activation bytes: %d mismatches\n", bad);
    return bad;
}

// Zero inputs and quantizer-produced activation extremes (-127..+127) against extreme NVFP4 nibbles (0x7 = +6, 0xF = -6).
int check_extremes(Mode mode) {
    constexpr int n = 128, rows = 9, T = 8;
    const bool wide = mode == Mode::Avx512;
    const auto traits = wide ? ggml_get_type_traits_cpu_avx512 : ggml_get_type_traits_cpu_avx2;
    const auto* q = traits(GGML_TYPE_Q8_0);
    const auto* dot = traits(GGML_TYPE_NVFP4);
    const size_t stride = ggml_row_size(GGML_TYPE_NVFP4, n), up = stride * rows;
    std::vector<uint8_t> weights(up * 2);
    std::mt19937 rng(999);
    for (size_t i = 0; i < weights.size(); i += 36) {
        for (int k = 0; k < 4; ++k) weights[i + k] = (uint8_t) (0x28 + (k & 7));
        const int pat = (int) ((i / 36) % 4);
        for (int k = 4; k < 36; ++k)
            weights[i + k] = pat == 0 ? 0x77 : pat == 1 ? 0xFF : pat == 2 ? 0x7F : (uint8_t) rng();
    }
    const size_t act_row = ggml_row_size(GGML_TYPE_Q8_0, n);
    std::vector<std::vector<uint8_t>> packed(T, std::vector<uint8_t>(act_row, 0));
    std::vector<float> x(n);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < n; ++i) {
            if (t == 0) x[i] = 0.f;
            else if (t == 1) x[i] = 1.f;
            else if (t == 2) x[i] = -1.f;
            else if (t == 3) x[i] = (i & 1) ? -1.f : 1.f;
            else if (t == 4) x[i] = (i % 32 == 0) ? -4.f : 0.f;
            else if (t == 5) x[i] = (i % 32 == 0) ? 4.f : -4.f;
            else if (t == 6) x[i] = (rng() & 1) ? 2.5f : -2.5f;
            else x[i] = ((float) (int) (rng() % 255) - 127.f) / 127.f;
        }
        q->from_float(x.data(), packed[t].data(), n);
    }
    int bad = 0;
    for (bool gate : {true, false}) {
        std::vector<std::vector<float>> ref(T, std::vector<float>(rows)), got(T, std::vector<float>(rows));
        const void* act[T];
        float* out[T];
        for (int t = 0; t < T; ++t) {
            act[t] = packed[t].data();
            out[t] = got[t].data();
            for (int r = 0; r < rows; ++r) {
                float a = 0, b = 0;
                dot->vec_dot(n, &a, 0, weights.data() + stride * r, 0, act[t], 0, 1);
                if (gate) dot->vec_dot(n, &b, 0, weights.data() + up + stride * r, 0, act[t], 0, 1);
                a *= .1f;
                b *= .1f;
                ref[t][r] = gate ? (a / (1.f + std::exp(-a))) * b : a;
            }
        }
        for (int nt = 1; nt <= T; ++nt) {
            run_mode(mode, gate, weights.data(), stride, up, n, act, nt, out, 0, rows);
            for (int t = 0; t < nt; ++t)
                if (std::memcmp(out[t], ref[t].data(), rows * sizeof(float))) ++bad;
        }
    }
    return bad;
}
// The softcapped SwiGLU through native_gu_rows on a type without multi-token rows (the ggml dot) and on NVFP4 (the row
// kernels, whichever this CPU dispatches): every value the card's formula over the ggml dots.
int check_native_softcap(int type) {
    constexpr int n = 256, rows = 64, T = 8;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(type, type, n, rows, f, err)) {
        std::printf("native softcap type %d: %s\n", type, err.c_str());
        return 1;
    }
    f.gate_softcap = kCapG;
    f.up_softcap = kCapU;
    std::vector<uint8_t> blob(f.bytes);
    std::mt19937 rng(7 + type);
    std::normal_distribution<float> nd(0, 1.f);
    std::vector<float> raw((size_t) n * rows);
    const auto* wt = ggml_get_type_traits((ggml_type) type);
    for (size_t off : {size_t(0), f.up_off}) {
        for (float& v : raw) v = nd(rng) * .05f;
        wt->from_float_ref(raw.data(), blob.data() + off, (int64_t) raw.size());
    }
    const float sc[4] = {1.25f, .75f, 1.f, 0.f};
    if (f.tail) std::memcpy(blob.data() + f.bytes - f.tail, sc, sizeof(sc));
    std::vector<std::vector<uint8_t>> packed(T, std::vector<uint8_t>(f.act_bytes));
    std::vector<std::vector<float>> got(T, std::vector<float>(rows));
    const void* act[T];
    float* out[T];
    std::vector<float> x(n);
    for (int t = 0; t < T; ++t) {
        for (float& v : x) v = nd(rng);
        cpu::native_quant_act(f, x.data(), packed[t].data());
        act[t] = packed[t].data();
        out[t] = got[t].data();
    }
    cpu::native_gu_rows(f, blob.data(), act, T, out, 0, rows);
    const auto dot = ggml_get_type_traits_cpu((ggml_type) type)->vec_dot;
    int bad = 0, bent = 0;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < rows; ++r) {
            float g = 0, u = 0;
            dot(n, &g, 0, blob.data() + (size_t) r * f.gu_row, 0, act[t], 0, 1);
            dot(n, &u, 0, blob.data() + f.up_off + (size_t) r * f.up_row, 0, act[t], 0, 1);
            if (f.tail) {
                g *= sc[0];
                u *= sc[1];
            }
            bent += std::abs(g) > kCapG || std::abs(u) > kCapU;
            const float want = card_softcap(g, u);
            if (std::memcmp(&want, &got[t][r], sizeof(float))) ++bad;
        }
    if (bent == 0) ++bad;
    std::printf("native %s softcapped gate/up: the card's formula bit for bit: %s\n", ggml_type_name((ggml_type) type),
                bad ? "FAIL" : "PASS");
    return bad;
}
void run_bench(const std::vector<Mode>& modes) {
    constexpr int kRows = 640, kCols = 2560;
    const size_t stride = ggml_row_size(GGML_TYPE_NVFP4, kCols);
    const size_t up = stride * kRows;
    std::vector<uint8_t> weights(2 * up);
    std::mt19937 rng(2027);
    for (size_t i = 0; i < weights.size(); i += 36) {
        for (int k = 0; k < 4; ++k) weights[i + k] = (uint8_t) (0x20 + (rng() % 32));
        for (int k = 4; k < 36; ++k) weights[i + k] = (uint8_t) rng();
    }
    const auto* q = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    std::vector<std::vector<uint8_t>> packed(8, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_0, kCols)));
    std::vector<float> x(kCols);
    std::normal_distribution<float> nd(0.f, 0.25f);
    const void* act[8];
    for (int t = 0; t < 8; ++t) {
        for (float& v : x) v = nd(rng);
        q->from_float(x.data(), packed[t].data(), kCols);
        act[t] = packed[t].data();
    }
    std::vector<std::vector<float>> outv(8, std::vector<float>(kRows));
    float* out[8];
    for (int t = 0; t < 8; ++t) out[t] = outv[t].data();

    std::printf("\n=== NVFP4 CPU Rows Microbench (rows=%d, cols=%d, 1 thread, median of 7) ===\n", kRows, kCols);
    std::printf("%-10s %-8s %4s %10s %10s\n", "Mode", "Op", "nt", "us/call", "GB/s");
    for (Mode m : modes) {
        if (m == Mode::Avx2Disp) continue;
        for (bool gate : {true, false}) {
            const double bytes = (double) (gate ? 2 * up : up);
            for (int nt : {1, 2, 4, 8}) {
                const int reps = nt <= 2 ? 12 : 6;
                run_mode(m, gate, weights.data(), stride, up, kCols, act, nt, out, 0, kRows);
                std::vector<double> us;
                for (int tr = 0; tr < 7; ++tr) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < reps; ++r)
                        run_mode(m, gate, weights.data(), stride, up, kCols, act, nt, out, 0, kRows);
                    const double dt = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                    us.push_back(dt / reps);
                }
                std::sort(us.begin(), us.end());
                const double med = us[us.size() / 2];
                std::printf("%-10s %-8s %4d %10.1f %10.2f\n", mode_name(m), gate ? "gate/up" : "down", nt, med,
                            bytes / (med * 1e3));
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (!cpu::cpu_avx2_ok()) return 77;
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    std::vector<Mode> modes = {Mode::Avx2Base, Mode::Avx2Disp};
    if (cpu::cpu_avxvnni_ok()) modes.push_back(Mode::Avx2Dpbusd);
    if (cpu::cpu_avxvnni_int8_ok()) modes.push_back(Mode::Avx2Vnni);
    if (cpu::cpu_avx512_ok()) modes.push_back(Mode::Avx512);
    int bad = 0;
    for (Mode m : modes) {
        bad += check(64, 7, true, false, m);
        bad += check(64, 7, false, false, m);
        bad += check(64, 65, true, true, m);
        bad += check(64, 65, false, true, m);
        bad += check(2560, 640, true, false, m);
        bad += check(640, 2560, false, false, m);
        bad += check(5120, 24, true, false, m, true);   // the DeepSeek geometry with its SwiGLU limit
        bad += check(2560, 72, true, false, m, false, true);   // the Inkling geometry with its softcapped SwiGLU
        bad += check(2304, 40, false, false, m);
        if (m == Mode::Avx512) {
            bad += check(1536, 1536, true, false, m, true);
            bad += check(1536, 1536, false, false, m);
        }
        // Qwen4-35B-A3B's gate/up is 512 rows of 2048 values; its down rows take 512 values.
        bad += check(2048, 512, true, false, m);
        bad += check(512, 130, false, false, m);
        bad += check_one_hot(m);
        bad += check_extremes(m);
    }
    bad += check_avx2_scale_bytes();
    bad += check_native_softcap(GGML_TYPE_Q8_0);
    bad += check_native_softcap(GGML_TYPE_NVFP4);
    if (bad == 0 && bench) run_bench(modes);
    return bad ? 1 : 0;
}
