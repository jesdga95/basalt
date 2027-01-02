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
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"
#include "../../../src/kernels/cpu/sectors/async.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;

// CPU-only test stub for the CUDA-only device counterpart called by Placement::apply.
namespace basalt::kernels {
bool resident_mxfp4(uint8_t* const*, int n, bool, bool& valid) {
    valid = true;
    return n == 0;
}
}  // namespace basalt::kernels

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

// Round trip through the workers, including the gateless up rows and the split batch handoff.
int check_sector_pool(const std::vector<uint8_t>& weights) {
    using namespace cpu::sectors;
    constexpr int H = 768, FF = 4096, T = 3;
    cpu::NativeFmt f{};
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, H, FF, f, err)) return 1;
    cpu::native_fmt_gateless(f, 16.f);
    if (f.down_off != kPlane || f.bytes != 2 * kPlane) return 1;
    struct alignas(64) Blob { uint8_t data[2 * kPlane]; };
    auto blob = std::make_unique<Blob>();
    std::memcpy(blob->data, weights.data(), kPlane);
    std::memcpy(blob->data + kPlane, weights.data(), kPlane);
    cpu::ExpertPool pool(2);
    cpu::ExpertJobMulti job;
    job.blob = blob->data;
    job.nt = T;
    std::mt19937 rng(215);
    float x[H], ref[T][H], got[T][H];
    alignas(64) uint8_t act[T][cpu::kNativeActBytes];
    for (int t = 0; t < T; ++t) {
        for (float& v : x) v = (int(rng() % 1024) - 512) / 256.f;
        cpu::native_quant_act(f, x, act[t]);
        job.nact[t] = act[t];
        job.out[t] = ref[t];
    }
    pool.run_split_multi_native(f, &job, 1);
    Placement work;
    work.host.push_back(blob->data + kPlane);
    if (!work.apply(pool, false) || work.rejected.load()) return 1;
    f.down_sectors = true;
    const auto cores = cpu::detect_cpu_topology(false).worker_cores;
    for (int grouped = 0; grouped < 2; ++grouped) {
        if (grouped && (cores.size() < 2 || !pool.split_by_groups({{cores[0]}, {cores[1]}}))) break;
        for (int nt = 1; nt <= T; ++nt) {
            for (int first = 0; first + nt <= T; ++first) {
                job.nt = nt;
                for (int t = 0; t < nt; ++t) {
                    job.nact[t] = act[first + t];
                    job.out[t] = got[t];
                    std::fill_n(got[t], H, -12345.f);
                }
                if (!pool.start_split_multi_native(f, &job, 1)) return 1;
                pool.finish_split_multi_native();
                if (std::memcmp(got, ref + first, nt * sizeof(ref[0]))) return 1;
            }
        }
    }
    if (!work.apply(pool, true) || std::memcmp(blob->data + kPlane, weights.data(), kPlane) != 0) return 1;
    cpu::ExpertPool solo(1);
    if (!work.apply(solo, false) || work.rejected.load() ||
        std::memcmp(blob->data + kPlane, weights.data(), kPlane) == 0) return 1;
    if (!work.apply(solo, true) || std::memcmp(blob->data + kPlane, weights.data(), kPlane) != 0) return 1;
    struct alignas(64) Plane { uint8_t data[kPlane]; };
    auto extra = std::make_unique<Plane[]>(3);
    Placement many;
    for (int i = 0; i < 3; ++i) {
        std::memcpy(extra[i].data, weights.data(), kPlane);
        many.host.push_back(extra[i].data);
    }
    if (!many.apply(pool, false) || many.rejected.load()) return 1;
    for (int i = 0; i < 3; ++i)
        if (std::memcmp(extra[i].data, weights.data(), kPlane) == 0) return 1;
    if (!many.apply(pool, true)) return 1;
    for (int i = 0; i < 3; ++i)
        if (std::memcmp(extra[i].data, weights.data(), kPlane) != 0) return 1;
    return 0;
}

int check_sectors(bool bench) {
    if constexpr (basalt::platform::kX86) {
        if (!cpu::cpu_avx512_ok()) return 0;
        using namespace cpu::sectors;
        constexpr int n = 4096, rows = 768;
        struct alignas(64) Plane { uint8_t data[kPlane]; };
        auto packed = std::make_unique<Plane>();
        std::vector<uint8_t> weights(kPlane);
        std::mt19937 rng(123);
        for (size_t i = 0; i < kPlane; ++i) weights[i] = i % 17 ? (uint8_t) rng() : (uint8_t) (118 + rng() % 8);
        if (check_sector_pool(weights)) return 1;
        std::memcpy(packed->data, weights.data(), kPlane);
        if (!arrange(packed->data)) return 1;
        std::vector<float> w(n), x(n), out(rows);
        std::vector<uint8_t> input(ggml_row_size(GGML_TYPE_Q8_0, n));
        Plan plan;
        double max_abs = 0, max_rel = 0;
        const auto* dot = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
        for (int sparsity : {0, 50, 82, 95, 100}) {
            for (float& v : x) v = (int) (rng() % 100) < sparsity ? 0.f : (rng() % 1024) / 1024.f;
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x.data(), input.data(), n);
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(input.data(), x.data(), n);
            prepare(input.data(), plan);
            if (!plan.valid) return 1;
            // An uneven split crosses an output tile. Neither part may write the other's rows.
            std::fill(out.begin(), out.end(), -12345.f);
            apply(packed->data, plan, out.data(), 0, 73);
            if (out[73] != -12345.f) return 1;
            apply(packed->data, plan, out.data(), 73, rows);
            for (int r = 0; r < rows; ++r) {
                const auto* row = weights.data() + r * kStride;
                float expected = 0;
                dot->vec_dot(n, &expected, 0, row, 0, input.data(), 0, 1);
                if (std::memcmp(&out[r], &expected, sizeof(float))) return 1;
                ggml_get_type_traits(GGML_TYPE_MXFP4)->to_float(row, w.data(), n);
                double ref = 0;
                for (int i = 0; i < n; ++i) ref += (double) w[i] * x[i];
                const double err = std::abs(out[r] - ref);
                max_abs = std::max(max_abs, err);
                max_rel = std::max(max_rel, err / std::max(1e-8, std::abs(ref)));
                if (err > 1e-4 + 2e-4 * std::abs(ref)) return 1;
            }
            if (bench && (sparsity == 0 || sparsity == 82)) {
                const void* a = input.data();
                float* y = out.data();
                constexpr int reps = 256;
                for (bool packed_down : {false, true, true, false}) {
                    const auto start = std::chrono::steady_clock::now();
                    for (int i = 0; i < reps; ++i) {
                        if (packed_down) {
                            prepare(input.data(), plan);
                            apply(packed->data, plan, y, 0, rows);
                        } else {
                            cpu::mxfp4_512_down_rows(weights.data(), kStride, n, &a, 1, &y, 0, rows);
                        }
                    }
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / reps;
                    std::printf("  warm %s down %dx%d zero=%d%% %.3f us/expert %.2f logical GB/s\n",
                                packed_down ? "sector" : "dense", rows, n, sparsity, us, kPlane / us / 1000.);
                }
            }
        }
        // A negative activation uses the canonical dot. Unsupported exponents undo the whole rearrangement.
        input[1] = 0x3c;
        input[2] = 0xff;
        prepare(input.data(), plan);
        if (plan.valid) return 1;
        cpu::NativeFmt f{};
        f.down_sectors = true;
        f.n_embd = rows;
        f.n_ff = n;
        f.d_row = kStride;
        f.d_type = GGML_TYPE_MXFP4;
        const void* hq = input.data();
        float* dst = out.data();
        cpu::native_down_rows(f, packed->data, &hq, 1, &dst, 0, rows);
        for (int r = 0; r < rows; ++r) {
            float expected = 0;
            dot->vec_dot(n, &expected, 0, weights.data() + r * kStride, 0, hq, 0, 1);
            if (std::memcmp(&out[r], &expected, sizeof(float))) return 1;
        }
        revert(packed->data);
        if (std::memcmp(weights.data(), packed->data, kPlane)) return 1;
        for (int e : {47, 48, 170, 171}) {
            packed->data[0] = weights[0] = (uint8_t) e;
            if (arrange(packed->data) != (e >= 48 && e <= 170)) return 1;
            revert(packed->data);
            if (std::memcmp(weights.data(), packed->data, kPlane)) return 1;
        }
        std::printf("  sectors   down n=%d rows=%d: max_abs=%.3e max_rel=%.3e ok\n", n, rows, max_abs, max_rel);
    }
    return 0;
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

// The scalar inverse of mxfp4_permute_down_colmajor (the layout its header describes), for the round trip.
std::vector<uint8_t> unpermute_ref(const std::vector<uint8_t>& cm, int H, int FF) {
    const int G = FF / 32;
    const size_t row_bytes = (size_t) G * 17, group_bytes = (size_t) H * 17, col_stride = (size_t) H / 2;
    std::vector<uint8_t> rm(cm.size());
    for (int cg = 0; cg < G; ++cg) {
        const uint8_t* g = cm.data() + (size_t) cg * group_bytes;
        for (int r = 0; r < H; ++r) {
            uint8_t* blk = rm.data() + (size_t) r * row_bytes + (size_t) cg * 17;
            blk[0] = g[r];
            const size_t byte = (size_t) (r / 64) * 32 + (size_t) (r % 32);
            const int shift = (r % 64) >= 32 ? 4 : 0;
            for (int m = 0; m < 16; ++m) {
                const int lo = (g[H + (size_t) m * col_stride + byte] >> shift) & 15;
                const int hi = (g[H + (size_t) (m + 16) * col_stride + byte] >> shift) & 15;
                blk[1 + m] = (uint8_t) (lo | hi << 4);
            }
        }
    }
    return rm;
}

void random_mxfp4(std::vector<uint8_t>& w, std::mt19937& rng) {
    for (size_t i = 0; i < w.size(); i += 17) {
        w[i] = (uint8_t) (118 + rng() % 14);
        for (int k = 1; k < 17; ++k) w[i + k] = (uint8_t) rng();
    }
}

// The gateless ReLU2 expert's column-major W_down: a byte-exact round trip (every build), then the x86 sparse FP32
// down rows on ~82%-zero h against double precision, the dense Q8_0 rows (reported), and themselves alone and in any
// batch or 64-row split (bitwise). A NaN h reaches its outputs.
int check_sparse_down(int H, int FF) {
    constexpr int T = 8;
    const size_t dn_row = ggml_row_size(GGML_TYPE_MXFP4, FF);
    std::vector<uint8_t> w_dn(dn_row * H);
    std::mt19937 rng(2026 + H);
    random_mxfp4(w_dn, rng);
    // the column-major layout: a byte-exact round trip
    std::vector<uint8_t> w_perm = w_dn;
    cpu::mxfp4_permute_down_colmajor(w_perm.data(), H, FF);
    const bool moved = w_perm != w_dn, round = unpermute_ref(w_perm, H, FF) == w_dn;
    int bad_sp = (!moved || !round) ? 1 : 0;
    std::printf("  permute_down_colmajor (%dx%d): %zu bytes, round trip %s\n", H, FF, w_perm.size(),
                moved && round ? "byte-exact" : "FAIL");
    if (!cpu::cpu_avx2_ok() || FF % 64 != 0) return bad_sp;
    for (bool wide : {false, true}) {
        if (wide && !cpu::cpu_avx512_novbmi_ok()) continue;
        rng.seed(4051 + H);   // the same h on both ISAs
        const auto sparse = wide ? cpu::mxfp4_512_sparse_down_rows : cpu::mxfp4_256_sparse_down_rows;
        const auto dense = wide ? cpu::mxfp4_512_down_rows : cpu::mxfp4_256_down_rows;
        const auto* q = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        const auto* dw = ggml_get_type_traits(GGML_TYPE_MXFP4);
        std::normal_distribution<float> nd(0.f, 0.25f);
        std::vector<float> wrow(FF);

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
        float *dn_out[T], *dn_dp[T];
        for (int t = 0; t < T; ++t) {
            dn_out[t] = dn_got[t].data();
            dn_dp[t] = dn_dense[t].data();
        }
        dense(w_dn.data(), dn_row, FF, q8p, T, dn_dp, 0, H);
        for (int r = 0; r < H; ++r) {
            dw->to_float(w_dn.data() + dn_row * (size_t) r, wrow.data(), FF);
            for (int t = 0; t < T; ++t) {
                double sum = 0.0;
                for (int c = 0; c < FF; ++c) sum += (double) wrow[c] * (double) ff[t][c];
                dn_exp[t][r] = sum;
            }
        }
        for (int t = 0; t < T; ++t) {
            const float* f1[1] = {ffp[t]};
            float* o1[1] = {dn_single[t].data()};
            sparse(w_perm.data(), H, FF, f1, 1, o1, 0, H);
        }
        double diff_abs = 0.0, diff_rel = 0.0;
        double sp_abs = 0.0, sp_rel = 0.0, q8_abs = 0.0, q8_rel = 0.0;
        size_t batch_bits = 0;
        for (int nt = 1; nt <= T; ++nt) {
            for (int off = 0; off + nt <= T; off += std::max(1, T - nt)) {
                sparse(w_perm.data(), H, FF, ffp + off, nt, dn_out, 0, H);
                for (int t = 0; t < nt; ++t)
                    for (int r = 0; r < H; ++r) {
                        const double v = dn_out[t][r], ref = dn_exp[t + off][r];
                        batch_bits += std::memcmp(&dn_out[t][r], &dn_single[t + off][r], 4) != 0;
                        const double ef = std::abs(v - ref), eq = std::abs((double) dn_dense[t + off][r] - ref);
                        const double delta = std::abs(v - dn_dense[t + off][r]);
                        diff_abs = std::max(diff_abs, delta);
                        diff_rel = std::max(diff_rel, delta / std::max(1e-3, std::abs((double) dn_dense[t + off][r])));
                        sp_abs = std::max(sp_abs, ef);
                        sp_rel = std::max(sp_rel, ef / std::max(1e-3, std::abs(ref)));
                        q8_abs = std::max(q8_abs, eq);
                        q8_rel = std::max(q8_rel, eq / std::max(1e-3, std::abs(ref)));
                        if (!std::isfinite(v) || ef > 1e-4 + 1e-4 * std::abs(ref)) ++bad_sp;
                    }
                if (wide) {
                    std::vector<std::vector<float>> narrow(nt, std::vector<float>(H));
                    float* out[T];
                    for (int t = 0; t < nt; ++t) out[t] = narrow[t].data();
                    cpu::mxfp4_256_sparse_down_rows(w_perm.data(), H, FF, ffp + off, nt, out, 0, H);
                    for (int t = 0; t < nt; ++t)
                        if (std::memcmp(out[t], dn_out[t], (size_t) H * sizeof(float))) ++bad_sp;
                }
                if (nt == 3 && off == 0) {   // 64-row parts: the same bits as the whole rows
                    std::vector<std::vector<float>> sl(3, std::vector<float>(H, -99.f));
                    float* sp[3] = {sl[0].data(), sl[1].data(), sl[2].data()};
                    const int cut1 = std::min(H, 64), cut2 = std::min(H, 320);
                    if (cut1 > 0) sparse(w_perm.data(), H, FF, ffp, 3, sp, 0, cut1);
                    if (cut2 > cut1) sparse(w_perm.data(), H, FF, ffp, 3, sp, cut1, cut2);
                    if (H > cut2) sparse(w_perm.data(), H, FF, ffp, 3, sp, cut2, H);
                    for (int t = 0; t < 3; ++t)
                        if (std::memcmp(sp[t], dn_out[t], (size_t) H * sizeof(float)) != 0) ++bad_sp;
                }
            }
        }
        bad_sp += batch_bits != 0;
        {   // Correlated and identical column support across tokens exercises the shared multi-token paths (NT=2..4)
            // at real geometries (independent 18% masks above trigger the single-token split heuristic instead).
            size_t shared_bits = 0;
            for (float ov : {0.5f, 1.0f}) {
                std::vector<uint8_t> support((size_t) FF, 0);
                for (int c = 0; c < FF; ++c) support[(size_t) c] = ud(rng) < 0.25f ? 1 : 0;
                std::vector<std::vector<float>> cf(T, std::vector<float>(FF, 0.f));
                const float* cfp[T];
                for (int t = 0; t < T; ++t) {
                    for (int c = 0; c < FF; ++c) {
                        const bool on = ud(rng) < ov ? (support[(size_t) c] != 0) : (ud(rng) < 0.25f);
                        if (on) {
                            float v = nd(rng);   // signed values, plus occasional subnormal
                            if (ud(rng) < 0.02f) v = std::ldexp(1.f, -140);
                            cf[t][c] = v;
                        } else if (ud(rng) < 0.1f) {
                            cf[t][c] = -0.f;
                        }
                    }
                    cfp[t] = cf[t].data();
                }
                std::vector<std::vector<float>> cref(T, std::vector<float>(H)), cgot(T, std::vector<float>(H));
                float* cop[T];
                for (int t = 0; t < T; ++t) {
                    const float* f1[1] = {cfp[t]};
                    float* o1[1] = {cref[t].data()};
                    sparse(w_perm.data(), H, FF, f1, 1, o1, 0, H);
                    cop[t] = cgot[t].data();
                }
                for (int nt = 2; nt <= 6; ++nt) {
                    sparse(w_perm.data(), H, FF, cfp, nt, cop, 0, H);
                    for (int t = 0; t < nt; ++t)
                        for (int r = 0; r < H; ++r) shared_bits += std::memcmp(&cgot[t][r], &cref[t][r], 4) != 0;
                    if (H > 64) {
                        for (int t = 0; t < nt; ++t) std::fill(cgot[t].begin(), cgot[t].end(), -99.f);
                        sparse(w_perm.data(), H, FF, cfp, nt, cop, 0, 64);
                        sparse(w_perm.data(), H, FF, cfp, nt, cop, 64, H);
                        for (int t = 0; t < nt; ++t)
                            for (int r = 0; r < H; ++r) shared_bits += std::memcmp(&cgot[t][r], &cref[t][r], 4) != 0;
                    }
                }
            }
            bad_sp += shared_bits != 0;
        }
        {   // a NaN h propagates as it would through the dense rows
            std::vector<float> fn(ff[0]), on(H);
            fn[FF / 2 + 1] = std::nanf("");
            const float* f1[1] = {fn.data()};
            float* o1[1] = {on.data()};
            sparse(w_perm.data(), H, FF, f1, 1, o1, 0, H);
            size_t nans = 0;
            for (float v : on) nans += std::isnan(v);
            if (nans != (size_t) H) ++bad_sp;
        }
        {   // E8M0 0 and 1 have subnormal half-scales. Code 2 is +1, so a large h gives an exact normal result.
            uint8_t w[64 * 17] = {};
            for (int r = 0; r < 64; ++r) {
                w[17 * r] = (uint8_t) (r % 2);
                w[17 * r + 1] = 2;
            }
            cpu::mxfp4_permute_down_colmajor(w, 64, 32);
            float h[32] = {}, y[64];
            const float* in[] = {h};
            float* out[] = {y};
            h[0] = std::ldexp(1.f, 125);
            sparse(w, 64, 32, in, 1, out, 0, 64);
            for (int r = 0; r < 64; ++r)
                if (y[r] != (r % 2 ? 0.5f : 0.25f)) ++bad_sp;
            h[0] = -0.f;
            sparse(w, 64, 32, in, 1, out, 0, 64);
            for (float v : y)
                if (v != 0.f) ++bad_sp;
        }
        std::printf("  %-9s sparse_down (%dx%d, 82%% zero): vs f64 abs=%.3e rel=%.3e | dense q8 vs f64 abs=%.3e "
                    "rel=%.3e | vs dense abs=%.3e rel=%.3e | batch bit_diff=%zu %s\n",
                    wide ? "AVX512" : "AVX2", H, FF, sp_abs, sp_rel, q8_abs, q8_rel, diff_abs, diff_rel, batch_bits,
                    bad_sp ? "FAIL" : "ok");
    }
    return bad_sp;
}

// The gateless ReLU2 expert's down rows at a layer's real size, over an arena past the caches: dense on Q8_0 h and
// sparse (column-major) on FP32 h.
void bench_sparse_down(int H, int FF, int threads) {
    if (!cpu::cpu_avx2_ok()) return;
    const bool wide = cpu::cpu_avx512_novbmi_ok();
    constexpr int n_exp = 128, T = 6;
    const size_t dn_row = ggml_row_size(GGML_TYPE_MXFP4, FF);
    const size_t dn_bytes = dn_row * H;
    std::mt19937 rng(7);
    std::vector<uint8_t> dn_arena((size_t) n_exp * dn_bytes);
    random_mxfp4(dn_arena, rng);
    std::vector<uint8_t> dn_perm = dn_arena;
    for (int e = 0; e < n_exp; ++e) cpu::mxfp4_permute_down_colmajor(dn_perm.data() + (size_t) e * dn_bytes, H, FF);
    std::vector<std::vector<uint8_t>> h_q8(T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_0, FF)));
    std::vector<std::vector<float>> h_f(T, std::vector<float>(FF, 0.f));
    const auto sparse = wide ? cpu::mxfp4_512_sparse_down_rows : cpu::mxfp4_256_sparse_down_rows;
    const auto dense = wide ? cpu::mxfp4_512_down_rows : cpu::mxfp4_256_down_rows;
    const auto* q = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    std::normal_distribution<float> nd(0.f, 0.25f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    const void* hp[T];
    const float* fp[T];
    auto one = [&](const char* label, int mode, int nt, int nthr) {
        const int rows = H;
        // Count each requested scale and packed column once, independent of cache-line overlap and pass count.
        size_t bytes = mode == 0 ? dn_bytes : 0;
        if (mode != 0) {
            for (int g = 0; g < FF; g += 32) {
                int active = 0;
                for (int c = g; c < g + 32; ++c) {
                    bool used = false;
                    for (int t = 0; t < nt; ++t) used |= fp[t][c] != 0.f;
                    active += used;
                }
                if (active) bytes += (size_t) H * (2 + active) / 2;
            }
        }
        constexpr int reps = 4;
        std::vector<std::vector<float>> out((size_t) nthr * nt, std::vector<float>(rows));
        std::atomic<int> ready{0}, go{0};
        const int per = ((rows / 64 + nthr - 1) / nthr) * 64;
        std::vector<std::thread> th;
        std::vector<double> secs(nthr);
        for (int tid = 0; tid < nthr; ++tid)
            th.emplace_back([&, tid] {
                const int r0 = std::min(rows, tid * per), r1 = std::min(rows, r0 + per);
                float* op[T];
                for (int t = 0; t < nt; ++t) op[t] = out[(size_t) tid * nt + t].data();
                ready.fetch_add(1);
                while (!go.load()) {}
                const auto t0 = std::chrono::steady_clock::now();
                for (int rep = 0; rep < reps && r0 < r1; ++rep)
                    for (int e = 0; e < n_exp; ++e) {
                        if (mode == 0) {
                            dense(dn_arena.data() + (size_t) e * dn_bytes, dn_row, FF, hp, nt, op, r0, r1);
                        } else {
                            sparse(dn_perm.data() + (size_t) e * dn_bytes, H, FF, fp, nt, op, r0, r1);
                        }
                    }
                secs[tid] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            });
        while (ready.load() < nthr) {}
        go.store(1);
        for (auto& x : th) x.join();
        double mx = 0.0;
        for (double v : secs) mx = std::max(mx, v);
        std::printf("  %dx%d %-16s nt=%d %2dT: %7.1f us/expert  %6.2f GB/s (unique weights)\n", H, FF, label, nt, nthr,
                    mx * 1e6 / ((double) n_exp * reps), (double) bytes * n_exp * reps / mx / 1e9);
    };
    const int nthr = std::min(H / 128, threads);   // one 128-row task per worker at the model geometry
    for (bool shared : {false, true}) {
        // Independent masks stress the union. Correlated masks have about 18% active per token and 19% in total.
        std::vector<float> support(FF);
        for (float& u : support) u = ud(rng);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < FF; ++c) {
                const bool active = shared ? support[c] < 0.19f && ud(rng) < 18.f / 19.f : ud(rng) < 0.18f;
                h_f[t][c] = active ? std::abs(nd(rng)) : 0.f;
            }
            q->from_float(h_f[t].data(), h_q8[t].data(), FF);
            hp[t] = h_q8[t].data();
            fp[t] = h_f[t].data();
        }
        std::printf("  %s masks (%s)\n", shared ? "correlated" : "independent", wide ? "AVX512" : "AVX2");
        for (int nt : {1, 2, 3, 4, 5, 6}) {
            one("down dense q8", 0, nt, nthr);
            one("down sparse f32", 1, nt, nthr);
        }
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
                    const bool vnni = cpu::cpu_avxvnni_ok(), avx512 = cpu::cpu_avx512_novbmi_ok();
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
    bench_sparse_down(1024, 2048, threads);
    bench_sparse_down(768, 4096, threads);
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
        if (cpu::cpu_avx512_novbmi_ok()) modes.push_back(Mode::Avx512);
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
        if (m == Mode::Avx512) {   // odd npairs (n % 128 == 64) + R=4/R=2/R=1 row tails
            bad += check(192, 11, true, false, m);
            bad += check(192, 11, false, false, m);
        }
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
    } else if (cpu::cpu_avx512_novbmi_ok()) {
        cpu::mxfp4_512_gu_rows(nullptr, 0, 0, 256, cpu::SwiGlu{}, nullptr, 0, nullptr, 0, 1);
        cpu::mxfp4_512_gu_rows(nullptr, 0, 0, 256, cpu::SwiGlu{}, nullptr, 4, nullptr, 3, 3);
        cpu::mxfp4_512_down_rows(nullptr, 0, 256, nullptr, 0, nullptr, 0, 1);
        cpu::mxfp4_512_down_rows(nullptr, 0, 256, nullptr, 4, nullptr, 5, 2);
    }
    bad += check_sectors(bench);
    bad += check_dispatch();
    bad += check_sparse_down(64, 32);      // single chunk, single group
    bad += check_sparse_down(192, 96);     // odd chunk count (3) and odd group count (3)
    bad += check_sparse_down(1024, 2048);
    bad += check_sparse_down(768, 4096);   // a gateless MXFP4 expert of 768 x 4096
    std::printf("mxfp4_cpu_rows_test: %s\n", bad ? "FAIL" : "PASS");
    if (bench) run_bench();
    return bad ? 1 : 0;
}
