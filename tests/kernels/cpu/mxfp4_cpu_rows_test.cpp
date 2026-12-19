// tests/kernels/cpu/mxfp4_cpu_rows_test.cpp - MXFP4 multi-token CPU expert rows on AVX2, AVX-VNNI, AVX-512 and NEON
// against ggml's single-token MXFP4 dot (bitwise equal) and a double-precision reference.
//
//     build/mxfp4_cpu_rows_test [--bench]
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/mxfp4_neon.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

enum class Mode { Avx2Base, Avx2Vnni, Avx2Disp, Avx512, Neon };

const char* mode_name(Mode m) {
    switch (m) {
        case Mode::Avx2Base: return "AVX2-base";
        case Mode::Avx2Vnni: return "AVX2-vnni";
        case Mode::Avx2Disp: return "AVX2";
        case Mode::Avx512: return "AVX512";
        case Mode::Neon: return "NEON";
    }
    return "";
}

void run_mode(Mode m, bool gate, const uint8_t* w, size_t stride, size_t up, int n, const void* const* act, int nt,
              float* const* out, int r0, int r1, const cpu::SwiGlu& glu = {}) {
    if (gate) {
        switch (m) {
            case Mode::Avx2Base: cpu::mxfp4_256_gu_rows_base(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Avx2Vnni: cpu::mxfp4_256_gu_rows_vnni(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Avx2Disp: cpu::mxfp4_256_gu_rows(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Avx512: cpu::mxfp4_512_gu_rows(w, stride, up, n, glu, act, nt, out, r0, r1); break;
            case Mode::Neon: cpu::mxfp4_neon_gu_rows(w, stride, up, n, glu, act, nt, out, r0, r1); break;
        }
    } else {
        switch (m) {
            case Mode::Avx2Base: cpu::mxfp4_256_down_rows_base(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Avx2Vnni: cpu::mxfp4_256_down_rows_vnni(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Avx2Disp: cpu::mxfp4_256_down_rows(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Avx512: cpu::mxfp4_512_down_rows(w, stride, n, act, nt, out, r0, r1); break;
            case Mode::Neon: cpu::mxfp4_neon_down_rows(w, stride, n, act, nt, out, r0, r1); break;
        }
    }
}

double swiglu_d(const cpu::SwiGlu& glu, double g, double u) {
    if (glu.gelu) return 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
    if (glu.gate_softcap > 0.f) {
        const double cg = (double) glu.gate_softcap, cu = (double) glu.up_softcap;
        const double sg = 1.0 / (1.0 + std::exp(-g));
        return (cg * std::tanh(g / cg)) * sg * (cu * std::tanh(u / cu));
    }
    if (glu.limit > 0.f) {
        g = std::min(g, (double) glu.limit);
        u = std::max(std::min(u, (double) glu.limit), -(double) glu.limit);
    }
    return (g / (1.0 + std::exp(-g))) * u;
}

int check(int n, int rows, bool gate, bool edge_scales, Mode mode, const cpu::SwiGlu& glu = {}) {
    constexpr int T = 8;
    const bool wide = mode == Mode::Avx512;
    const size_t stride = ggml_row_size(GGML_TYPE_MXFP4, n), up = stride * (size_t) rows;
    std::vector<uint8_t> weights(up * (gate ? 2 : 1));
    std::mt19937 rng(91 + n + rows);
    for (size_t i = 0; i < weights.size(); i += 17) {
        // E8M0 scale byte: edge_scales sweeps 0..254 (avoiding 255 / huge exponent overflow in float sums).
        weights[i] = edge_scales ? (uint8_t) ((i / 17) % 140) : (uint8_t) (118 + rng() % 14);
        for (int k = 1; k < 17; ++k) weights[i + k] = (uint8_t) rng();
    }
    const auto traits = [&](ggml_type t) -> const ggml_type_traits_cpu* {
        if constexpr (basalt::platform::kArm64) {
            (void) wide;
            return ggml_get_type_traits_cpu(t);
        } else {
            return wide ? ggml_get_type_traits_cpu_avx512(t) : ggml_get_type_traits_cpu_avx2(t);
        }
    };
    const auto* q = traits(GGML_TYPE_Q8_0);
    const auto* dot = traits(GGML_TYPE_MXFP4);
    const auto* dw = ggml_get_type_traits(GGML_TYPE_MXFP4);
    const auto* dx = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<std::vector<uint8_t>> packed(T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_0, n)));
    std::vector<std::vector<float>> x(T, std::vector<float>(n));
    std::vector<std::vector<float>> ref(T, std::vector<float>(rows)), got(T, std::vector<float>(rows));
    std::vector<std::vector<double>> expected(T, std::vector<double>(rows));
    std::vector<std::vector<double>> exp_scale(T, std::vector<double>(rows));
    const void* act[T];
    float* out[T];
    std::normal_distribution<float> nd(0.f, 0.25f);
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
    for (int r = 0; r < rows; ++r) {
        dw->to_float(weights.data() + stride * (size_t) r, w.data(), n);
        if (gate) dw->to_float(weights.data() + up + stride * (size_t) r, u.data(), n);
        for (int t = 0; t < T; ++t) {
            float a = 0, b = 0;
            dot->vec_dot(n, &a, 0, weights.data() + stride * (size_t) r, 0, act[t], 0, 1);
            if (gate) dot->vec_dot(n, &b, 0, weights.data() + up + stride * (size_t) r, 0, act[t], 0, 1);
            ref[t][r] = gate ? cpu::swiglu(glu, a, b) : a;
            double da = 0, db = 0;
            for (int i = 0; i < n; ++i) {
                da += (double) w[i] * (double) x[t][i];
                if (gate) db += (double) u[i] * (double) x[t][i];
            }
            expected[t][r] = gate ? swiglu_d(glu, da, db) : da;
            exp_scale[t][r] = gate ? std::max(std::abs(expected[t][r]), std::abs(da * db)) : std::abs(da);
        }
    }
    if (gate && glu.gelu) {
        // gelu's g + 0.044715*g^3 contracts to FMA inside AVX2/AVX-512 TUs; compare bitwise against this mode's
        // single-token run (token-count, offset and row-slice invariance) while checking against double precision below.
        for (int t = 0; t < T; ++t) {
            const void* a1[1] = {act[t]};
            float* o1[1] = {ref[t].data()};
            run_mode(mode, true, weights.data(), stride, up, n, a1, 1, o1, 0, rows, glu);
        }
    }
    for (int nt = 1; nt <= T; ++nt) {
        for (int offset = 0; offset + nt <= T; ++offset) {
            auto run = [&](int r0, int r1) {
                run_mode(mode, gate, weights.data(), stride, up, n, act + offset, nt, out, r0, r1, glu);
            };
            run(0, rows);
            for (int t = 0; t < nt; ++t) {
                if (std::memcmp(out[t], ref[t + offset].data(), (size_t) rows * sizeof(float)) != 0) ++bad;
                for (int r = 0; r < rows; ++r) {
                    const double want = expected[t + offset][r];
                    const double sc = exp_scale[t + offset][r];
                    const double err = std::abs((double) out[t][r] - want);
                    max_abs = std::max(max_abs, err);
                    max_rel = std::max(max_rel, err / std::max(1e-8, sc));
                    const double tol = 1e-4 + 2e-4 * sc;
                    if (!std::isfinite(out[t][r]) || err > tol) ++bad;
                }
            }
            for (int t = 0; t < T; ++t) std::fill(got[t].begin(), got[t].end(), -12345.f);
            int r0 = 0;
            for (int width : {1, 2, 7, 13, rows}) {
                const int r1 = std::min(rows, r0 + width);
                run(r0, r1);
                for (int t = 0; t < nt; ++t) {
                    if (std::memcmp(out[t], ref[t + offset].data(), (size_t) r1 * sizeof(float)) != 0) ++bad;
                    for (int r = r1; r < rows; ++r)
                        if (out[t][r] != -12345.f) ++bad;
                }
                r0 = r1;
                if (r0 == rows) break;
            }
        }
    }
    std::printf("  %-9s %-4s n=%4d rows=%3d%s%s: max_abs=%.3e max_rel=%.3e %s\n", mode_name(mode),
                gate ? "gu" : "down", n, rows, edge_scales ? " edge" : "",
                glu.gelu ? " gelu" : glu.gate_softcap > 0.f ? " softcap" : glu.limit > 0.f ? " limited" : "", max_abs,
                max_rel, bad ? "FAIL" : "ok");
    return bad;
}

int check_extremes(Mode mode) {
    // Sweeps all 16 MXFP4 nibble codes (including -6 and +6) against extreme Q8_0 activations (-127/+127)
    // to guard the biased +12 vpdpbusd non-saturation boundary against ggml's single-token dot, bit for bit.
    constexpr int n = 256, rows = 9, T = 8;
    const bool wide = mode == Mode::Avx512;
    const size_t stride = ggml_row_size(GGML_TYPE_MXFP4, n), up = stride * (size_t) rows;
    std::vector<uint8_t> weights(up * 2);
    for (int r = 0; r < rows * 2; ++r) {
        uint8_t* rp = weights.data() + (size_t) r * stride;
        for (int b = 0; b < n / 32; ++b) {
            uint8_t* blk = rp + (size_t) b * 17;
            blk[0] = (uint8_t) (125 + ((r + b) & 3));
            for (int k = 0; k < 16; ++k) {
                const uint8_t lo = (uint8_t) ((r + b + k) & 0xF);
                const uint8_t hi = (uint8_t) ((15 - ((r + b + k) & 0xF)) & 0xF);
                blk[1 + k] = (uint8_t) (lo | (hi << 4));
            }
        }
    }
    const size_t q8_row = ggml_row_size(GGML_TYPE_Q8_0, n);
    const uint16_t one_h = 0x3c00u;   // fp16 1.0
    const int8_t pats[4] = {-127, 127, -126, 126};
    std::vector<std::vector<uint8_t>> acts(T, std::vector<uint8_t>(q8_row));
    const void* ap[T];
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < n / 32; ++b) {
            uint8_t* blk = acts[t].data() + (size_t) b * 34;
            std::memcpy(blk, &one_h, 2);
            for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t) pats[(t + b + j) & 3];
        }
        ap[t] = acts[t].data();
    }
    const ggml_type_traits_cpu* dot = nullptr;
    if constexpr (basalt::platform::kArm64) {
        (void) wide;
        dot = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    } else {
        const auto traits = wide ? ggml_get_type_traits_cpu_avx512 : ggml_get_type_traits_cpu_avx2;
        dot = traits(GGML_TYPE_MXFP4);
    }
    const cpu::SwiGlu glu{};
    std::vector<std::vector<float>> ref_gu(T, std::vector<float>(rows)), ref_dn(T, std::vector<float>(rows));
    for (int r = 0; r < rows; ++r) {
        for (int t = 0; t < T; ++t) {
            float g = 0.f, u = 0.f;
            dot->vec_dot(n, &g, 0, weights.data() + (size_t) r * stride, 0, ap[t], 0, 1);
            dot->vec_dot(n, &u, 0, weights.data() + up + (size_t) r * stride, 0, ap[t], 0, 1);
            ref_gu[t][r] = cpu::swiglu(glu, g, u);
            ref_dn[t][r] = g;
        }
    }
    int bad = 0;
    std::vector<std::vector<float>> got(T, std::vector<float>(rows));
    float* op[T];
    for (int t = 0; t < T; ++t) op[t] = got[t].data();
    for (int nt = 1; nt <= T; ++nt) {
        run_mode(mode, true, weights.data(), stride, up, n, ap, nt, op, 0, rows, glu);
        for (int t = 0; t < nt; ++t)
            if (std::memcmp(op[t], ref_gu[t].data(), (size_t) rows * sizeof(float)) != 0) ++bad;
        run_mode(mode, false, weights.data(), stride, up, n, ap, nt, op, 0, rows);
        for (int t = 0; t < nt; ++t)
            if (std::memcmp(op[t], ref_dn[t].data(), (size_t) rows * sizeof(float)) != 0) ++bad;
    }
    std::printf("  %-9s extremes n=%d rows=%d: %s\n", mode_name(mode), n, rows, bad ? "FAIL" : "ok");
    return bad;
}

int check_dispatch() {
    // Check native_gu_rows and native_down_rows dispatch at both ERNIE-5.5 (2048x2048, SiTU-GLU softcap) and
    // DeepSeek-V4.1-Flash (5120x2304, plain SwiGLU) geometries against ggml's single-token dot, bit for bit.
    int bad = 0;
    const auto* tc = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.f, 0.25f);
    for (auto cfg : {std::pair<int, int>{2048, 2048}, {5120, 2304}}) {
        const int H = cfg.first, FF = cfg.second;
        cpu::NativeFmt f{};
        std::string err;
        if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, H, FF, f, err)) {
            std::printf("native_fmt fail: %s\n", err.c_str());
            return 1;
        }
        if (H == 2048) { f.gate_softcap = 4.f; f.up_softcap = 25.f; }
        std::vector<uint8_t> blob(f.bytes);
        for (size_t i = 0; i < blob.size(); i += 17) {
            blob[i] = (uint8_t) (118 + rng() % 12);
            for (int k = 1; k < 17 && i + k < blob.size(); ++k) blob[i + k] = (uint8_t) rng();
        }
        constexpr int T = 6;
        std::vector<std::vector<uint8_t>> act(T, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<uint8_t>> hq(T, std::vector<uint8_t>(cpu::kNativeHBytes));
        const void *ap[T], *hp[T];
        std::vector<float> xv(H), hv(FF);
        for (int t = 0; t < T; ++t) {
            for (float& v : xv) v = nd(rng);
            for (float& v : hv) v = nd(rng);
            cpu::native_quant_act(f, xv.data(), act[t].data());
            cpu::native_quant_h(f, hv.data(), hq[t].data());
            ap[t] = act[t].data();
            hp[t] = hq[t].data();
        }
        constexpr int kCheckRows = 64;
        std::vector<std::vector<float>> ff(T, std::vector<float>(FF)), out(T, std::vector<float>(H));
        float *ffp[T], *outp[T];
        for (int t = 0; t < T; ++t) { ffp[t] = ff[t].data(); outp[t] = out[t].data(); }
        cpu::native_gu_rows(f, blob.data(), ap, T, ffp, 0, kCheckRows);
        cpu::native_down_rows(f, blob.data(), hp, T, outp, 0, kCheckRows);
        const cpu::SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
        size_t diff_gu = 0, diff_dn = 0;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < kCheckRows; ++r) {
                float g = 0, u = 0, d = 0;
                tc->vec_dot(H, &g, 0, blob.data() + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                tc->vec_dot(H, &u, 0, blob.data() + f.up_off + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                const float want_gu = cpu::swiglu(glu, g, u);
                diff_gu += std::memcmp(&ff[t][r], &want_gu, 4) != 0;
                tc->vec_dot(FF, &d, 0, blob.data() + f.down_off + (size_t) r * f.d_row, 0, hp[t], 0, 1);
                diff_dn += std::memcmp(&out[t][r], &d, 4) != 0;
            }
        }
        std::printf("  dispatch (%dx%d, nt=%d): gu_diff=%zu dn_diff=%zu\n", H, FF, T, diff_gu, diff_dn);
        if (diff_gu || diff_dn) ++bad;
    }
    return bad;
}

int check_relu2_and_sparse() {
    if constexpr (basalt::platform::kArm64) {
        return 0;
    } else {
    if (!cpu::cpu_avx512_ok()) return 0;
    constexpr int H = 1024, FF = 2048, T = 8;
    constexpr float cap = 7.0f;
    const size_t up_row = ggml_row_size(GGML_TYPE_MXFP4, H);
    const size_t dn_row = ggml_row_size(GGML_TYPE_MXFP4, FF);
    std::vector<uint8_t> w_up(up_row * FF), w_dn(dn_row * H);
    std::mt19937 rng(2026);
    for (size_t i = 0; i < w_up.size(); i += 17) {
        w_up[i] = (uint8_t) (118 + rng() % 14);
        for (int k = 1; k < 17; ++k) w_up[i + k] = (uint8_t) rng();
    }
    for (size_t i = 0; i < w_dn.size(); i += 17) {
        w_dn[i] = (uint8_t) (118 + rng() % 14);
        for (int k = 1; k < 17; ++k) w_dn[i + k] = (uint8_t) rng();
    }
    const auto* q = ggml_get_type_traits_cpu_avx512(GGML_TYPE_Q8_0);
    const auto* dot = ggml_get_type_traits_cpu_avx512(GGML_TYPE_MXFP4);
    const auto* dw = ggml_get_type_traits(GGML_TYPE_MXFP4);
    const auto* dx = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<std::vector<uint8_t>> packed(T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_0, H)));
    std::vector<std::vector<float>> x(T, std::vector<float>(H));
    std::vector<std::vector<float>> up_ref(T, std::vector<float>(FF)), up_got(T, std::vector<float>(FF));
    std::vector<std::vector<double>> up_exp(T, std::vector<double>(FF));
    const void* act[T];
    float* up_out[T];
    std::normal_distribution<float> nd(0.f, 0.25f);
    for (int t = 0; t < T; ++t) {
        for (float& v : x[t]) v = nd(rng);
        q->from_float(x[t].data(), packed[t].data(), H);
        dx->to_float(packed[t].data(), x[t].data(), H);
        act[t] = packed[t].data();
        up_out[t] = up_got[t].data();
    }
    std::vector<float> wrow(std::max(H, FF));
    for (int r = 0; r < FF; ++r) {
        dw->to_float(w_up.data() + up_row * (size_t) r, wrow.data(), H);
        for (int t = 0; t < T; ++t) {
            float a = 0.f;
            dot->vec_dot(H, &a, 0, w_up.data() + up_row * (size_t) r, 0, act[t], 0, 1);
            const float v = a > 0.f ? cap * std::tanh(a / cap) : 0.f;
            up_ref[t][r] = v * v;
            double da = 0.0;
            for (int i = 0; i < H; ++i) da += (double) wrow[i] * (double) x[t][i];
            const double vd = da > 0.0 ? (double) cap * std::tanh(da / (double) cap) : 0.0;
            up_exp[t][r] = vd * vd;
        }
    }
    int bad = 0;
    double up_abs_ref = 0.0, up_rel_ref = 0.0, up_abs_k = 0.0, up_rel_k = 0.0;
    for (int nt : {1, 2, 3, 4, 6, 8}) {
        for (int off = 0; off + nt <= T; off += std::max(1, T - nt)) {
            cpu::mxfp4_512_up_relu2_rows(w_up.data(), up_row, H, cap, act + off, nt, up_out, 0, FF);
            for (int t = 0; t < nt; ++t) {
                for (int r = 0; r < FF; ++r) {
                    const double e_k = std::abs((double) up_out[t][r] - (double) up_ref[t + off][r]);
                    const double e_d = std::abs((double) up_out[t][r] - up_exp[t + off][r]);
                    up_abs_k = std::max(up_abs_k, e_k);
                    up_rel_k = std::max(up_rel_k, e_k / std::max(1e-8, std::abs((double) up_ref[t + off][r])));
                    up_abs_ref = std::max(up_abs_ref, e_d);
                    up_rel_ref = std::max(up_rel_ref, e_d / std::max(1e-8, std::abs(up_exp[t + off][r])));
                    if (e_k > 1e-5 + 1e-5 * std::abs((double) up_ref[t + off][r])) ++bad;
                }
            }
            if (nt == 4 && off == 0) {
                std::vector<std::vector<float>> sl(4, std::vector<float>(FF, -99.f));
                float* sp[4] = {sl[0].data(), sl[1].data(), sl[2].data(), sl[3].data()};
                cpu::mxfp4_512_up_relu2_rows(w_up.data(), up_row, H, cap, act, 4, sp, 0, 513);
                cpu::mxfp4_512_up_relu2_rows(w_up.data(), up_row, H, cap, act, 4, sp, 513, FF);
                for (int t = 0; t < 4; ++t)
                    if (std::memcmp(sp[t], up_out[t], (size_t) FF * sizeof(float)) != 0) ++bad;
            }
        }
    }
    std::printf("  AVX512    up_relu2 (%dx%d): vs_kern abs=%.3e rel=%.3e | vs_f64 abs=%.3e rel=%.3e %s\n", H, FF,
                up_abs_k, up_rel_k, up_abs_ref, up_rel_ref, bad ? "FAIL" : "ok");

    // Sparse column-major W_down on ~82%-sparse FP32 activations (ReLU2 distribution) vs double-precision and dense Q8_0.
    std::vector<uint8_t> w_perm = w_dn;
    cpu::mxfp4_permute_down_colmajor(w_perm.data(), H, FF);
    std::vector<std::vector<float>> ff(T, std::vector<float>(FF, 0.f));
    std::vector<std::vector<uint8_t>> ff_q8(T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_0, FF)));
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    const float* ffp[T];
    const void* q8p[T];
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < FF; ++c)
            if (ud(rng) < 0.18f) ff[t][c] = std::abs(nd(rng));
        q->from_float(ff[t].data(), ff_q8[t].data(), FF);
        ffp[t] = ff[t].data();
        q8p[t] = ff_q8[t].data();
    }
    std::vector<std::vector<float>> dn_dense(T, std::vector<float>(H)), dn_got(T, std::vector<float>(H)),
        dn_single(T, std::vector<float>(H));
    std::vector<std::vector<double>> dn_exp(T, std::vector<double>(H));
    float* dn_out[T];
    float* dn_dp[T];
    for (int t = 0; t < T; ++t) { dn_out[t] = dn_got[t].data(); dn_dp[t] = dn_dense[t].data(); }
    cpu::mxfp4_512_down_rows(w_dn.data(), dn_row, FF, q8p, T, dn_dp, 0, H);
    for (int r = 0; r < H; ++r) {
        dw->to_float(w_dn.data() + dn_row * (size_t) r, wrow.data(), FF);
        for (int t = 0; t < T; ++t) {
            double s = 0.0;
            for (int c = 0; c < FF; ++c) s += (double) wrow[c] * (double) ff[t][c];
            dn_exp[t][r] = s;
        }
    }
    for (int t = 0; t < T; ++t) {
        const float* f1[1] = {ffp[t]};
        float* o1[1] = {dn_single[t].data()};
        cpu::mxfp4_512_sparse_down_rows(w_perm.data(), H, FF, f1, 1, o1, 0, H);
    }
    int bad_sp = 0;
    double sp_abs_f64 = 0.0, sp_rel_f64 = 0.0, sp_abs_q8 = 0.0, sp_rel_q8 = 0.0, sp_batch_diff = 0.0;
    for (int nt : {1, 2, 3, 4, 6}) {
        for (int off = 0; off + nt <= T; off += std::max(1, T - nt)) {
            cpu::mxfp4_512_sparse_down_rows(w_perm.data(), H, FF, ffp + off, nt, dn_out, 0, H);
            for (int t = 0; t < nt; ++t) {
                for (int r = 0; r < H; ++r) {
                    const double bdiff = std::abs((double) dn_out[t][r] - (double) dn_single[t + off][r]);
                    sp_batch_diff = std::max(sp_batch_diff, bdiff);
                    if (bdiff > 0.0) ++bad_sp;
                    const double ef = std::abs((double) dn_out[t][r] - dn_exp[t + off][r]);
                    const double eq = std::abs((double) dn_out[t][r] - (double) dn_dense[t + off][r]);
                    sp_abs_f64 = std::max(sp_abs_f64, ef);
                    sp_rel_f64 = std::max(sp_rel_f64, ef / std::max(1e-8, std::abs(dn_exp[t + off][r])));
                    sp_abs_q8 = std::max(sp_abs_q8, eq);
                    sp_rel_q8 = std::max(sp_rel_q8, eq / std::max(1e-8, std::abs((double) dn_dense[t + off][r])));
                    if (!std::isfinite(dn_out[t][r]) || ef > 1e-4 + 1e-4 * std::abs(dn_exp[t + off][r])) ++bad_sp;
                }
            }
            if (nt == 3 && off == 0) {
                std::vector<std::vector<float>> sl(3, std::vector<float>(H, -99.f));
                float* sp[3] = {sl[0].data(), sl[1].data(), sl[2].data()};
                cpu::mxfp4_512_sparse_down_rows(w_perm.data(), H, FF, ffp, 3, sp, 0, 128);
                cpu::mxfp4_512_sparse_down_rows(w_perm.data(), H, FF, ffp, 3, sp, 128, 320);
                cpu::mxfp4_512_sparse_down_rows(w_perm.data(), H, FF, ffp, 3, sp, 320, H);
                for (int t = 0; t < 3; ++t)
                    if (std::memcmp(sp[t], dn_out[t], (size_t) H * sizeof(float)) != 0) ++bad_sp;
            }
        }
    }
    std::printf("  AVX512    sparse_down (%dx%d, 82%% zero): vs_f64 abs=%.3e rel=%.3e | vs_q8 abs=%.3e rel=%.3e | batch_diff=%.1e %s\n",
                H, FF, sp_abs_f64, sp_rel_f64, sp_abs_q8, sp_rel_q8, sp_batch_diff, bad_sp ? "FAIL" : "ok");
    return bad + bad_sp;
    }
}

void run_bench() {
    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
    const int threads = std::min(24, hw);
    std::printf("\nbench (%s, threads=%d):\n", cpu::cpu_name().c_str(), threads);
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.f, 0.25f);
    for (auto cfg : {std::pair<int, int>{2048, 2048}, {5120, 2304}}) {
        const int H = cfg.first, FF = cfg.second;
        cpu::NativeFmt f{};
        std::string err;
        cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, H, FF, f, err);
        const int n_exp = 64;   // ~250-400 MB working set, larger than L3
        std::vector<uint8_t> arena((size_t) n_exp * f.bytes);
        for (size_t i = 0; i < arena.size(); i += 17) arena[i] = 122;
        constexpr int T = 8;
        std::vector<std::vector<uint8_t>> act(T, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<uint8_t>> hq(T, std::vector<uint8_t>(cpu::kNativeHBytes));
        const void *ap[T], *hp[T];
        std::vector<float> xv(H), hv(FF);
        for (int t = 0; t < T; ++t) {
            for (float& v : xv) v = nd(rng);
            for (float& v : hv) v = nd(rng);
            cpu::native_quant_act(f, xv.data(), act[t].data());
            cpu::native_quant_h(f, hv.data(), hq[t].data());
            ap[t] = act[t].data();
            hp[t] = hq[t].data();
        }
        const cpu::SwiGlu glu{0.f, 4.f, 25.f, false};
        auto bench_one = [&](const char* label, bool gate, Mode m, int nt, int nthr) {
            const int rows = gate ? FF : H;
            const size_t bytes = gate ? 2 * f.up_off : f.d_row * (size_t) H;
            const int reps = nthr == 1 ? 6 : 4;
            const int cnt = nthr == 1 ? 1 : n_exp;
            std::vector<std::vector<float>> out((size_t) nthr * (size_t) nt, std::vector<float>(rows));
            std::atomic<int> ready{0}, go{0};
            const int per = (rows + nthr - 1) / nthr;
            std::vector<std::thread> th;
            std::vector<double> secs(nthr);
            for (int tid = 0; tid < nthr; ++tid) th.emplace_back([&, tid] {
                const int r0 = tid * per, r1 = std::min(rows, r0 + per);
                float* op[T];
                for (int t = 0; t < nt; ++t) op[t] = out[(size_t) tid * nt + t].data();
                ready.fetch_add(1);
                while (!go.load()) {}
                const auto t0 = std::chrono::steady_clock::now();
                for (int rep = 0; rep < reps; ++rep)
                    for (int e = 0; e < cnt; ++e) {
                        const uint8_t* b = arena.data() + (size_t) e * f.bytes;
                        run_mode(m, gate, gate ? b : b + f.down_off, gate ? f.gu_row : f.d_row, f.up_off,
                                 gate ? H : FF, gate ? ap : hp, nt, op, r0, r1, glu);
                    }
                secs[tid] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            });
            while (ready.load() < nthr) {}
            go.store(1);
            for (auto& x : th) x.join();
            double mx = 0;
            for (double s : secs) mx = std::max(mx, s);
            const double us_per = mx * 1e6 / ((double) cnt * reps);
            const double gbps = (double) bytes * cnt * reps / mx / 1e9;
            std::printf("  %dx%d %-4s nt=%d %2dT %-9s: %7.1f us/expert  %6.2f GB/s\n", H, FF, gate ? "gu" : "down", nt,
                        nthr, label, us_per, gbps);
        };
        for (bool gate : {true, false}) {
            for (int nt : {1, 4, 6}) {
                if constexpr (basalt::platform::kArm64) {
                    bench_one("NEON", gate, Mode::Neon, nt, 1);
                    if (threads > 1) bench_one("NEON", gate, Mode::Neon, nt, threads);
                } else {
                    const bool vnni = cpu::cpu_avxvnni_ok(), avx512 = cpu::cpu_avx512_ok();
                    bench_one("AVX2-base", gate, Mode::Avx2Base, nt, 1);
                    if (vnni) bench_one("AVX2-vnni", gate, Mode::Avx2Vnni, nt, 1);
                    if (avx512) bench_one("AVX512", gate, Mode::Avx512, nt, 1);
                    if (threads > 1) {
                        bench_one("AVX2-base", gate, Mode::Avx2Base, nt, threads);
                        if (vnni) bench_one("AVX2-vnni", gate, Mode::Avx2Vnni, nt, threads);
                        if (avx512) bench_one("AVX512", gate, Mode::Avx512, nt, threads);
                    }
                }
            }
        }
    }
    if constexpr (!basalt::platform::kArm64) {
    if (cpu::cpu_avx512_ok()) {
        constexpr int H = 1024, FF = 2048, n_exp = 128;
        const size_t up_row = ggml_row_size(GGML_TYPE_MXFP4, H);
        const size_t dn_row = ggml_row_size(GGML_TYPE_MXFP4, FF);
        const size_t up_bytes = up_row * FF, dn_bytes = dn_row * H;
        std::vector<uint8_t> up_arena((size_t) n_exp * up_bytes, 0x33);
        std::vector<uint8_t> dn_arena((size_t) n_exp * dn_bytes, 0x33);
        for (size_t i = 0; i < up_arena.size(); i += 17) up_arena[i] = 122;
        for (size_t i = 0; i < dn_arena.size(); i += 17) dn_arena[i] = 122;
        constexpr int T = 4;
        std::vector<std::vector<uint8_t>> a_q8(T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_0, H)));
        std::vector<std::vector<uint8_t>> h_q8(T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_0, FF)));
        std::vector<std::vector<float>> h_f(T, std::vector<float>(FF, 0.f));
        const auto* q = ggml_get_type_traits_cpu_avx512(GGML_TYPE_Q8_0);
        std::uniform_real_distribution<float> ud(0.f, 1.f);
        std::vector<float> xv(H);
        const void *ap[T], *hp[T];
        const float* fp[T];
        for (int t = 0; t < T; ++t) {
            for (float& v : xv) v = nd(rng);
            for (int c = 0; c < FF; ++c)
                if (ud(rng) < 0.18f) h_f[t][c] = std::abs(nd(rng));
            q->from_float(xv.data(), a_q8[t].data(), H);
            q->from_float(h_f[t].data(), h_q8[t].data(), FF);
            ap[t] = a_q8[t].data();
            hp[t] = h_q8[t].data();
            fp[t] = h_f[t].data();
        }
        auto bench_m5 = [&](const char* label, int mode, int nt, int nthr) {
            const int rows = mode < 2 ? FF : H;
            const size_t bytes = mode < 2 ? up_bytes : dn_bytes;
            const int reps = 4, cnt = n_exp;
            std::vector<std::vector<float>> out((size_t) nthr * (size_t) nt, std::vector<float>(rows));
            std::atomic<int> ready{0}, go{0};
            const int per = ((rows / 64 + nthr - 1) / nthr) * 64;
            std::vector<std::thread> th;
            std::vector<double> secs(nthr);
            for (int tid = 0; tid < nthr; ++tid) th.emplace_back([&, tid] {
                const int r0 = std::min(rows, tid * per), r1 = std::min(rows, r0 + per);
                float* op[T];
                for (int t = 0; t < nt; ++t) op[t] = out[(size_t) tid * nt + t].data();
                ready.fetch_add(1);
                while (!go.load()) {}
                const auto t0 = std::chrono::steady_clock::now();
                for (int rep = 0; rep < reps; ++rep)
                    for (int e = 0; e < cnt; ++e) {
                        if (mode == 0) {
                            cpu::mxfp4_512_down_rows(up_arena.data() + (size_t) e * up_bytes, up_row, H, ap, nt, op, r0, r1);
                            for (int t = 0; t < nt; ++t)
                                for (int r = r0; r < r1; ++r) {
                                    const float v = std::max(7.f * std::tanh(op[t][r] / 7.f), 0.f);
                                    op[t][r] = v * v;
                                }
                        } else if (mode == 1) {
                            cpu::mxfp4_512_up_relu2_rows(up_arena.data() + (size_t) e * up_bytes, up_row, H, 7.f, ap, nt, op, r0, r1);
                        } else if (mode == 2) {
                            cpu::mxfp4_512_down_rows(dn_arena.data() + (size_t) e * dn_bytes, dn_row, FF, hp, nt, op, r0, r1);
                        } else {
                            cpu::mxfp4_512_sparse_down_rows(dn_arena.data() + (size_t) e * dn_bytes, H, FF, fp, nt, op, r0, r1);
                        }
                    }
                secs[tid] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            });
            while (ready.load() < nthr) {}
            go.store(1);
            for (auto& x : th) x.join();
            double mx = 0.0;
            for (double s : secs) mx = std::max(mx, s);
            const double us_per = mx * 1e6 / ((double) cnt * reps);
            const double gbps = (double) bytes * cnt * reps / mx / 1e9;
            std::printf("  %dx%d %-14s nt=%d %2dT: %7.1f us/expert  %6.2f GB/s (eff)\n", H, FF, label, nt, nthr, us_per, gbps);
        };
        const int nthr = std::min(10, threads);
        for (int nt : {1, 2, 4}) {
            bench_m5("up_dense+relu2", 0, nt, nthr);
            bench_m5("up_relu2_fused", 1, nt, nthr);
            bench_m5("down_dense_q8", 2, nt, nthr);
            bench_m5("down_sparse_f32", 3, nt, nthr);
        }
    }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench") bench = true;
    std::vector<Mode> modes;
    if constexpr (basalt::platform::kArm64) {
        if (!cpu::cpu_neon_ok()) {
            std::printf("mxfp4_cpu_rows_test SKIPPED: this CPU lacks Arm64 NEON dotprod\n");
            return 77;
        }
        modes.push_back(Mode::Neon);
    } else {
        if (!cpu::cpu_avx2_ok()) {
            std::printf("mxfp4_cpu_rows_test SKIPPED: this CPU lacks AVX2\n");
            return 77;
        }
        modes = {Mode::Avx2Base, Mode::Avx2Disp};
        if (cpu::cpu_avxvnni_ok()) modes.push_back(Mode::Avx2Vnni);
        if (cpu::cpu_avx512_ok()) modes.push_back(Mode::Avx512);
    }

    int bad = 0;
    for (Mode m : modes) {
        bad += check(256, 33, true, false, m);
        bad += check(256, 33, false, false, m);
        bad += check(256, 33, true, true, m);
        bad += check(256, 33, false, true, m);
        bad += check(256, 33, true, false, m, cpu::SwiGlu{7.f, 0.f, 0.f, false});
        bad += check(256, 33, true, false, m, cpu::SwiGlu{0.f, 4.f, 25.f, false});
        bad += check(256, 33, true, false, m, cpu::SwiGlu{0.f, 0.f, 0.f, true});
        bad += check(2048, 37, true, false, m, cpu::SwiGlu{0.f, 4.f, 25.f, false});
        bad += check(2304, 37, false, false, m);
        if (m == Mode::Neon) {   // odd block counts (nb = 1, 3, 5) exercise the 1..3 block tail loop
            bad += check(32, 17, false, false, m);
            bad += check(96, 17, true, false, m);
            bad += check(160, 17, false, true, m);
        }
        bad += check_extremes(m);
    }
    if constexpr (!basalt::platform::kArm64) {
        if (cpu::mxfp4_256_fits(0, 64) || cpu::mxfp4_256_fits(64, 0) || cpu::mxfp4_256_fits(-64, 64) ||
            !cpu::mxfp4_256_fits(64, 64))
            ++bad;
    }
    for (Mode m : modes) {
        if (m == Mode::Avx512) continue;
        run_mode(m, true, nullptr, 0, 0, 256, nullptr, 0, nullptr, 0, 1);
        run_mode(m, false, nullptr, 0, 0, 256, nullptr, 0, nullptr, 0, 1);
        run_mode(m, true, nullptr, 0, 0, 256, nullptr, 4, nullptr, 3, 3);
        run_mode(m, false, nullptr, 0, 0, 256, nullptr, 4, nullptr, 5, 2);
    }
    if constexpr (basalt::platform::kArm64) {
        cpu::mxfp4_neon_gu_rows(nullptr, 0, 0, 256, cpu::SwiGlu{}, nullptr, 0, nullptr, 0, 1);
        cpu::mxfp4_neon_down_rows(nullptr, 0, 256, nullptr, 0, nullptr, 0, 1);
    } else if (cpu::cpu_avx512_ok()) {
        cpu::mxfp4_512_gu_rows(nullptr, 0, 0, 256, cpu::SwiGlu{}, nullptr, 0, nullptr, 0, 1);
        cpu::mxfp4_512_down_rows(nullptr, 0, 256, nullptr, 0, nullptr, 0, 1);
    }
    bad += check_dispatch();
    bad += check_relu2_and_sparse();
    std::printf("mxfp4_cpu_rows_test: %s\n", bad ? "FAIL" : "PASS");
    if (bench) run_bench();
    return bad ? 1 : 0;
}
