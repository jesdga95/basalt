// tests/kernels/mx8_dense_test.cpp - prefill::mxfp8::dense (TMA 192-token 12-warp MXFP8 dense GEMM)
// against moe_mxfp8::run n = 1 on representative dense shapes (including multi-output, fused relu2, and paired):
//   - dense_fits contract including K=768 refusal for (3072, 768) and all fitting shapes accepted;
//   - bitwise equality (FP32 and host-RNE BF16, wide 16B & pairwise N+2 pitches) at M = 1857, 2048, 14856, 16384
//     and ragged M = 1, 13;
//   - row invariance (M=1857 and shifted slice starting at token 100 vs M=16384);
//   - NaN/inf activation isolation (bitwise equal vs moe_mxfp8 n=1, clean rows untouched);
//   - sampled rows vs FP64 CPU reference on the quantized MXFP8 planes;
//   - fused dense_relu2_mxfp8 and 3D+2D TMA dense_paired parity against moe_mxfp8::run (and unpaired dense when K%512==0);
//   - fused dense_swiglu_mxfp8 against moe_mxfp8::run (swiglu, dst_f16) + quantize_f16: its contract, byte equality of
//     the codes and scales at ragged M, the FP64 reference, and a token's rows unchanged by the token count and place;
//   - compact microbench timing comparison printed directly (full sweep with --bench).
// Exit 77 without a GPU.
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mx = basalt::prefill::mxfp8;

namespace {
inline size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "mx8_dense_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Shape {
    const char* name;
    int64_t K;
    std::vector<int64_t> N;
};

// Fitting dense shapes ((3072, 768) is explicitly tested in fits_cases() as refused)
// plus a 5-output (kDenseMaxOut) multi-output fusion case.
const std::vector<Shape> kShapes = {
    {"gdp in", 3072, {9216}},
    {"qkv", 3072, {2560}},
    {"out", 2048, {3072}},
    {"ffn up", 3072, {6144}},
    {"down", 6144, {3072}},
    {"idx q", 3072, {512}},
    {"K512", 512, {3072}},
    {"5 outputs", 2048, {2048, 512, 512, 1024, 256}},
};

void fill_blocks(std::vector<uint8_t>& b, std::mt19937& rng) {
    for (size_t i = 0; i < b.size() / 132; ++i) {
        uint8_t* blk = b.data() + i * 132;
        for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) (115 + rng() % 6);
        if (rng() % 50000 == 0) blk[rng() % 4] = 0xFF;  // NaN scale byte -> 2^-127
        for (int k = 4; k < 132; ++k) {
            uint8_t c = (uint8_t) rng();
            if ((c & 0x7F) == 0x7F) c = 0x38;
            blk[k] = c;
        }
    }
}

void fill_x(std::vector<uint16_t>& x, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < x.size(); i += 32) {
        const int r = (int) (rng() % 64);
        const float m = r == 0 ? 0.0f : std::ldexp(1.0f, (int) (rng() % 15) - 8);
        for (int k = 0; k < 32; ++k) {
            const __half h = __float2half(nd(rng) * m);
            x[i + k] = *reinterpret_cast<const uint16_t*>(&h);
        }
    }
}

struct Bufs {
    std::vector<uint8_t*> w;
    uint16_t* x = nullptr;
    void* act = nullptr;
    int32_t* bounds = nullptr;
    std::vector<void*> y_n1, y_tma;
};

void per_output(const Shape& s, const Bufs& b, int64_t T, int64_t pad, const std::vector<void*>& y) {
    const int32_t hb[2] = {0, (int32_t) T};
    ck(cudaMemcpy(b.bounds, hb, 8, cudaMemcpyHostToDevice), "bounds");
    mx::plan_blocks(b.bounds, 1, b.bounds + 2, nullptr);
    for (size_t i = 0; i < s.N.size(); ++i) {
        mx::Product p;
        p.base = b.w[i];
        p.w_rows = s.N[i];
        p.w_cols = s.K;
        p.n = 1;
        p.act = b.act;
        p.act_rows = T;
        p.bounds = b.bounds;
        p.blk_off = b.bounds + 2;
        p.blocks = mx::max_blocks(T, 1);
        p.ld_dst = s.N[i] + pad;
        p.dst = static_cast<float*>(y[i]);
        mx::run(p, nullptr);
    }
}

void tma_path(const Shape& s, const Bufs& b, int64_t T, bool bf16, int64_t pad, const std::vector<void*>& y) {
    mx::DenseOut o[mx::kDenseMaxOut];
    for (size_t i = 0; i < s.N.size(); ++i) o[i] = {b.w[i], s.N[i], y[i], s.N[i] + pad};
    mx::dense(o, (int) s.N.size(), s.K, b.act, T, bf16, nullptr);
}

struct Cmp {
    int64_t bad = 0, total = 0;
    double maxd = 0.0;
};

uint16_t bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x40u);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
float as_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint32_t bits(const std::vector<uint8_t>& v, size_t i, size_t esz, bool bf16) {
    if (esz == 2) return (uint32_t) (v[2 * i] | (v[2 * i + 1] << 8));
    uint32_t u;
    std::memcpy(&u, v.data() + 4 * i, 4);
    return bf16 ? bf16_rne(as_f32(u)) : u;
}
float value(uint32_t b, bool bf16) { return bf16 ? as_f32(b << 16) : as_f32(b); }

void compare(const Shape& s, const std::vector<void*>& ya, bool a_f32, const std::vector<void*>& yb, int64_t rows,
             bool bf16, int64_t pad, Cmp& c) {
    const size_t ea = a_f32 || !bf16 ? 4 : 2, eb = bf16 ? 2 : 4;
    for (size_t i = 0; i < s.N.size(); ++i) {
        const int64_t ld = s.N[i] + pad;
        std::vector<uint8_t> a((size_t) rows * ld * ea), b((size_t) rows * ld * eb);
        ck(cudaMemcpy(a.data(), ya[i], a.size(), cudaMemcpyDeviceToHost), "d2h a");
        ck(cudaMemcpy(b.data(), yb[i], b.size(), cudaMemcpyDeviceToHost), "d2h b");
        for (int64_t t = 0; t < rows; ++t)
            for (int64_t r = 0; r < s.N[i]; ++r) {
                const size_t k = (size_t) (t * ld + r);
                ++c.total;
                const uint32_t va = bits(a, k, ea, bf16), vb = bits(b, k, eb, bf16);
                if (va != vb) {
                    ++c.bad;
                    c.maxd = std::max(c.maxd, (double) std::fabs(value(va, bf16) - value(vb, bf16)));
                }
            }
    }
}

double e4m3(uint8_t c) {
    return (double) __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3)));
}
double ue8m0(uint8_t e) { return e == 0xFF ? 0.0 : std::ldexp(1.0, (int) e - 127); }

bool reference_fp64(const Shape& s, const std::vector<std::vector<uint8_t>>& hw, const Bufs& b, int64_t T) {
    const int64_t K = s.K;
    std::vector<int64_t> toks;
    for (int64_t i = 0; i < 32; ++i) toks.push_back(i * (T - 1) / 31);
    std::vector<uint8_t> act(mx::act_bytes(T, K));
    ck(cudaMemcpy(act.data(), b.act, act.size(), cudaMemcpyDeviceToHost), "act");
    const size_t soff = scale_off(T, K);
    std::vector<double> xq((size_t) toks.size() * K);
    for (size_t i = 0; i < toks.size(); ++i)
        for (int64_t k = 0; k < K; ++k) {
            const int64_t t = toks[i];
            xq[i * K + k] = e4m3(act[(size_t) t * K + k]) * ue8m0(act[soff + (size_t) t * (K / 32) + k / 32]);
        }
    double max_abs = 0.0, max_ref = 0.0;
    std::vector<double> w(K);
    for (size_t o = 0; o < s.N.size(); ++o) {
        const int64_t N = s.N[o];
        std::vector<float> ynew((size_t) T * N);
        ck(cudaMemcpy(ynew.data(), b.y_tma[o], ynew.size() * 4, cudaMemcpyDeviceToHost), "ynew");
        for (int64_t r = 0; r < N; r += std::max<int64_t>(1, N / 64)) {
            const uint8_t* row = hw[o].data() + (size_t) r * (K / 128) * 132;
            for (int64_t k = 0; k < K; ++k) {
                const uint8_t* blk = row + (k / 128) * 132;
                w[k] = e4m3(blk[4 + k % 128]) * ue8m0(blk[(k % 128) / 32]);
            }
            for (size_t i = 0; i < toks.size(); ++i) {
                double rq = 0.0;
                for (int64_t k = 0; k < K; ++k) rq += w[k] * xq[i * K + k];
                const double got = ynew[(size_t) toks[i] * N + r];
                max_abs = std::max(max_abs, std::fabs(got - rq));
                max_ref = std::max(max_ref, std::fabs(rq));
            }
        }
    }
    const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
    const bool ok = rel <= 1e-5;
    std::printf("  fp64 ref %-10s K=%5lld T=%5lld: max_abs=%.3e rel=%.3e %s\n", s.name, (long long) K, (long long) T,
                max_abs, rel, ok ? "OK" : "FAIL");
    return ok;
}

int fits_cases() {
    alignas(16) static uint8_t w[16], y[64];
    const auto one = [&](int64_t K, int64_t N, const void* wp, void* yp, int64_t ld) {
        const mx::DenseOut o = {wp, N, yp, ld};
        return mx::dense_fits(K, &o, 1);
    };
    struct Case {
        const char* what;
        bool got, want;
    } cs[] = {
        {"(9216,3072)", one(3072, 9216, w, y, 9216), true},
        {"(3072,768) K%512!=0", one(768, 3072, w, y, 3072), false},
        {"(2560,3072)", one(3072, 2560, w, y, 2560), true},
        {"(3072,2048)", one(2048, 3072, w, y, 3072), true},
        {"(6144,3072)", one(3072, 6144, w, y, 6144), true},
        {"(3072,6144)", one(6144, 3072, w, y, 3072), true},
        {"(512,3072)", one(3072, 512, w, y, 512), true},
        {"(3072,512)", one(512, 3072, w, y, 3072), true},
        {"K 640 (not mult 512)", one(640, 2048, w, y, 2048), false},
        {"N 200 (not mult 128)", one(2048, 200, w, y, 200), false},
        {"w 8 bytes off 16", one(2048, 2048, w + 8, y, 2048), false},
        {"y 4 bytes off 8", one(2048, 2048, w, y + 4, 2048), false},
        {"odd output pitch", one(2048, 2048, w, y, 2049), false},
        {"pitch below rows", one(2048, 2048, w, y, 1024), false},
    };
    int fails = 0;
    for (const Case& c : cs) {
        fails += c.got != c.want;
        std::printf("dense_fits %-26s %s (%s)\n", c.what, c.got ? "accept" : "refuse", c.got == c.want ? "OK" : "FAIL");
    }
    mx::DenseOut many[mx::kDenseMaxOut + 1];
    for (auto& o : many) o = {w, 128, y, 128};
    const bool f5 = mx::dense_fits(2048, many, mx::kDenseMaxOut);
    const bool f6 = mx::dense_fits(2048, many, mx::kDenseMaxOut + 1);
    fails += !f5 + f6;
    std::printf("dense_fits %d=%s %d=%s (%s)\n", mx::kDenseMaxOut, f5 ? "accept" : "refuse", mx::kDenseMaxOut + 1,
                f6 ? "accept" : "refuse", f5 && !f6 ? "OK" : "FAIL");
    return fails;
}

template <class Clear>
int special_values(const Shape& s, const Bufs& b, std::vector<uint16_t> hx, const Clear& clear) {
    const int64_t T = 1857;
    const uint16_t nan = 0x7E00, pinf = 0x7C00, ninf = 0xFC00;
    const int64_t toks[] = {0, 17, 900, 1856};
    hx[(size_t) toks[0] * s.K + 5] = nan;
    hx[(size_t) toks[1] * s.K + 700] = pinf;
    hx[(size_t) toks[2] * s.K + s.K - 1] = ninf;
    for (int k = 0; k < 32; ++k) hx[(size_t) toks[3] * s.K + 1024 + k] = nan;
    uint16_t* xs = nullptr;
    ck(cudaMalloc(&xs, (size_t) T * s.K * 2), "xs");
    ck(cudaMemcpy(xs, hx.data(), (size_t) T * s.K * 2, cudaMemcpyHostToDevice), "xs");
    int fails = 0;
    for (int bf = 0; bf < 2; ++bf) {
        mx::quantize_f16(b.x, T, s.K, s.K, b.act, nullptr);
        clear(b.y_n1);
        tma_path(s, b, T, bf, 0, b.y_n1);
        ck(cudaDeviceSynchronize(), "sync clean");
        const size_t es = bf ? 2 : 4;
        std::vector<std::vector<uint8_t>> clean(s.N.size());
        for (size_t i = 0; i < s.N.size(); ++i) {
            clean[i].resize((size_t) T * s.N[i] * es);
            ck(cudaMemcpy(clean[i].data(), b.y_n1[i], clean[i].size(), cudaMemcpyDeviceToHost), "d2h clean");
        }
        mx::quantize_f16(xs, T, s.K, s.K, b.act, nullptr);
        clear(b.y_n1);
        clear(b.y_tma);
        per_output(s, b, T, 0, b.y_n1);
        tma_path(s, b, T, bf, 0, b.y_tma);
        ck(cudaDeviceSynchronize(), "sync special");
        Cmp c;
        compare(s, b.y_n1, true, b.y_tma, T, bf, 0, c);
        int64_t moved = 0, finite_marked = 0;
        for (size_t i = 0; i < s.N.size(); ++i) {
            std::vector<uint8_t> got((size_t) T * s.N[i] * es);
            ck(cudaMemcpy(got.data(), b.y_tma[i], got.size(), cudaMemcpyDeviceToHost), "d2h got");
            for (int64_t t = 0; t < T; ++t) {
                const bool marked = std::find(std::begin(toks), std::end(toks), t) != std::end(toks);
                const size_t off = (size_t) t * s.N[i] * es, len = (size_t) s.N[i] * es;
                if (!marked) {
                    moved += std::memcmp(got.data() + off, clean[i].data() + off, len) != 0;
                    continue;
                }
                bool any = false;
                for (int64_t r = 0; r < s.N[i] && !any; ++r)
                    any = !std::isfinite(value(bits(got, (size_t) (t * s.N[i] + r), es, bf), bf));
                finite_marked += !any;
            }
        }
        const bool ok = c.bad == 0 && moved == 0 && finite_marked == 0;
        fails += !ok;
        std::printf("%-11s T=%5lld %s NaN/inf: bad=%lld moved=%lld fin_mark=%lld %s\n", s.name, (long long) T,
                    bf ? "BF16" : "FP32", (long long) c.bad, (long long) moved, (long long) finite_marked,
                    ok ? "OK" : "FAIL");
    }
    cudaFree(xs);
    return fails;
}

int run(bool bench_full) {
    std::mt19937 rng(20261218);
    int fails = bench_full ? 0 : fits_cases();
    constexpr int64_t Tmax = 16384, pad_max = 2;
    const std::vector<int64_t> parity_m = {1857, 2048, 14856, 16384, 1, 13};
    const std::vector<int64_t> bench_m = bench_full ? std::vector<int64_t>{1857, 2048, 14856, 16384}
                                                    : std::vector<int64_t>{2048, 14856};

    std::printf("\n| shape | K | N_sum | M | out | moe n=1 us | TFLOP/s | TMA us | TFLOP/s | speedup |\n"
                "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |\n");
    double g_old = 0.0, g_new = 0.0;
    for (const Shape& s : kShapes) {
        Bufs b;
        std::vector<std::vector<uint8_t>> hw;
        std::vector<uint16_t> hx((size_t) Tmax * s.K);
        int64_t nsum = 0;
        for (int64_t n : s.N) {
            nsum += n;
            std::vector<uint8_t> h((size_t) n * (s.K / 128) * 132);
            fill_blocks(h, rng);
            hw.push_back(std::move(h));
            uint8_t* d = nullptr;
            ck(cudaMalloc(&d, hw.back().size()), "w");
            ck(cudaMemcpy(d, hw.back().data(), hw.back().size(), cudaMemcpyHostToDevice), "w h2d");
            b.w.push_back(d);
            void *yo = nullptr, *yn = nullptr;
            ck(cudaMalloc(&yo, (size_t) Tmax * (n + pad_max) * 4), "yo");
            ck(cudaMalloc(&yn, (size_t) Tmax * (n + pad_max) * 4), "yn");
            b.y_n1.push_back(yo);
            b.y_tma.push_back(yn);
        }
        fill_x(hx, rng);
        ck(cudaMalloc(&b.x, hx.size() * 2), "x");
        ck(cudaMemcpy(b.x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "x h2d");
        ck(cudaMalloc(&b.act, mx::act_bytes(Tmax, s.K)), "act");
        ck(cudaMalloc(&b.bounds, 16 * 4), "bounds");
        const auto clear = [&](const std::vector<void*>& y) {
            for (size_t i = 0; i < y.size(); ++i)
                ck(cudaMemset(y[i], 0xA5, (size_t) Tmax * (s.N[i] + pad_max) * 4), "clr");
        };

        if (!bench_full) {
            for (int64_t T : parity_m) {
                for (int bf = 0; bf < 2; ++bf) {
                    const std::vector<int64_t> pads = (T == 1857 || T == 2048 || T == 13) ? std::vector<int64_t>{0, 2}
                                                                                           : std::vector<int64_t>{0};
                    for (int64_t pad : pads) {
                        mx::quantize_f16(b.x, T, s.K, s.K, b.act, nullptr);
                        clear(b.y_n1);
                        clear(b.y_tma);
                        per_output(s, b, T, pad, b.y_n1);
                        tma_path(s, b, T, bf, pad, b.y_tma);
                        ck(cudaDeviceSynchronize(), "sync");
                        Cmp c, inv;
                        compare(s, b.y_n1, true, b.y_tma, T, bf, pad, c);
                        if (T == 16384 && pad == 0 && &s == &kShapes[0]) {
                            mx::quantize_f16(b.x, 1857, s.K, s.K, b.act, nullptr);
                            clear(b.y_tma);
                            tma_path(s, b, 1857, bf, pad, b.y_tma);
                            ck(cudaDeviceSynchronize(), "sync inv0");
                            compare(s, b.y_n1, true, b.y_tma, 1857, bf, pad, inv);
                            mx::quantize_f16(b.x + 100 * s.K, 1857, s.K, s.K, b.act, nullptr);
                            clear(b.y_tma);
                            tma_path(s, b, 1857, bf, pad, b.y_tma);
                            ck(cudaDeviceSynchronize(), "sync inv1");
                            std::vector<void*> shifted;
                            for (size_t i = 0; i < b.y_n1.size(); ++i)
                                shifted.push_back(static_cast<uint8_t*>(b.y_n1[i]) + 100 * (s.N[i] + pad) * 4);
                            compare(s, shifted, true, b.y_tma, 1857, bf, pad, inv);
                        }
                        const bool ok = c.bad == 0 && inv.bad == 0;
                        fails += !ok;
                        if (!ok || (T == 1857 && pad == 0) || (T == 14856 && pad == 0) || (T == 16384 && pad == 0))
                            std::printf("%-11s K=%5lld T=%5lld %s pad=%lld: %lld/%lld diff (max|d|=%.3g) %s\n", s.name,
                                        (long long) s.K, (long long) T, bf ? "BF16" : "FP32", (long long) pad,
                                        (long long) c.bad + inv.bad, (long long) c.total, c.maxd, ok ? "OK" : "FAIL");
                        if (T == 2048 && !bf && pad == 0 && (&s == &kShapes[0] || &s == &kShapes[1] || &s == &kShapes[7]))
                            fails += !reference_fp64(s, hw, b, T);
                    }
                }
            }
            if (&s == &kShapes[0]) fails += special_values(s, b, hx, clear);
        }

        // Compact microbench timing (included in both default run and --bench)
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        ck(cudaEventCreate(&e0), "ev0");
        ck(cudaEventCreate(&e1), "ev1");
        const int reps = bench_full ? 15 : 6;
        for (int64_t T : bench_m) {
            for (int bf = (bench_full ? 0 : 1); bf < 2; ++bf) {
                mx::quantize_f16(b.x, T, s.K, s.K, b.act, nullptr);
                const auto time_us = [&](auto&& f) {
                    for (int i = 0; i < 2; ++i) f();
                    ck(cudaEventRecord(e0), "rec0");
                    for (int i = 0; i < reps; ++i) f();
                    ck(cudaEventRecord(e1), "rec1");
                    ck(cudaEventSynchronize(e1), "sync ev");
                    float ms = 0.0f;
                    ck(cudaEventElapsedTime(&ms, e0, e1), "el");
                    return 1000.0 * ms / reps;
                };
                const double us_old = time_us([&] { per_output(s, b, T, 0, b.y_n1); });
                const double us_new = time_us([&] { tma_path(s, b, T, bf, 0, b.y_tma); });
                const double fl = 2.0 * (double) T * (double) nsum * (double) s.K;
                if (bf && s.N.size() == 1) {
                    g_old += us_old;
                    g_new += us_new;
                }
                std::printf("| %-10s | %4lld | %5lld | %5lld | %s | %8.1f | %6.1f | %8.1f | %6.1f | %5.2fx |\n",
                            s.name, (long long) s.K, (long long) nsum, (long long) T, bf ? "BF16" : "FP32", us_old,
                            fl / us_old * 1e-6, us_new, fl / us_new * 1e-6, us_old / us_new);
            }
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        for (size_t i = 0; i < b.w.size(); ++i) {
            cudaFree(b.w[i]);
            cudaFree(b.y_n1[i]);
            cudaFree(b.y_tma[i]);
        }
        cudaFree(b.x);
        cudaFree(b.act);
        cudaFree(b.bounds);
    }
    if (g_new > 0.0)
        std::printf("\nTotal single-output BF16 dense time: moe n=1 %.1f us -> TMA %.1f us (%.2fx speedup)\n", g_old,
                    g_new, g_old / g_new);
    return fails;
}

int run_relu2_tests(bool bench_full) {
    int fails = 0;
    alignas(16) static uint8_t w16[16], o16[16];
    struct FitCase {
        const char* what;
        bool got, want;
    } fcs[] = {
        {"sh_up (2048,3072)", mx::dense_relu2_fits(3072, w16, 2048, o16), true},
        {"mlp.up (6144,3072)", mx::dense_relu2_fits(3072, w16, 6144, o16), true},
        {"K 768 (not mult 512)", mx::dense_relu2_fits(768, w16, 2048, o16), false},
        {"N 200 (not mult 128)", mx::dense_relu2_fits(3072, w16, 200, o16), false},
        {"w 8B off 16", mx::dense_relu2_fits(3072, w16 + 8, 2048, o16), false},
        {"out 8B off 16", mx::dense_relu2_fits(3072, w16, 2048, o16 + 8), false},
    };
    if (!bench_full) {
        for (const FitCase& c : fcs) {
            fails += c.got != c.want;
            std::printf("dense_relu2_fits %-22s %s (%s)\n", c.what, c.got ? "accept" : "refuse",
                        c.got == c.want ? "OK" : "FAIL");
        }
    }
    struct R2Shape {
        const char* name;
        int64_t N, K;
    };
    const R2Shape shapes[] = {{"sh_up", 2048, 3072}, {"mlp.up", 6144, 3072}};
    const std::vector<int64_t> parity_m = {1, 17, 192, 2048, 4096};
    const std::vector<int64_t> bench_m = {2048, 16384};
    constexpr int64_t Tmax = 16384;
    constexpr float kCap = 2.0f;
    std::mt19937 rng(0x52454c55u);

    std::printf("\n| relu2 shape | N | K | M | moe_relu2 us | TMA_relu2 us | speedup |\n"
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for (const R2Shape& s : shapes) {
        std::vector<uint8_t> hw((size_t) s.N * (s.K / 128) * 132);
        fill_blocks(hw, rng);
        std::vector<uint16_t> hx((size_t) Tmax * s.K);
        fill_x(hx, rng);
        uint8_t *dw = nullptr, *d_ref = nullptr, *d_got = nullptr;
        uint16_t* dx = nullptr;
        void* d_act = nullptr;
        int32_t* d_bounds = nullptr;
        ck(cudaMalloc(&dw, hw.size()), "r2 w");
        ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "r2 w h2d");
        ck(cudaMalloc(&dx, hx.size() * 2), "r2 x");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "r2 x h2d");
        ck(cudaMalloc(&d_act, mx::act_bytes(Tmax, s.K)), "r2 act");
        ck(cudaMalloc(&d_ref, mx::act_bytes(Tmax, s.N)), "r2 ref");
        ck(cudaMalloc(&d_got, mx::act_bytes(Tmax, s.N)), "r2 got");
        ck(cudaMalloc(&d_bounds, 16 * 4), "r2 bounds");

        auto run_moe_r2 = [&](int64_t T) {
            mx::Product p;
            p.base = dw;
            p.w_rows = s.N;
            p.w_cols = s.K;
            p.n = 1;
            p.act = d_act;
            p.act_rows = T;
            p.bounds = d_bounds;
            p.blk_off = d_bounds + 2;
            p.blocks = mx::max_blocks(T, 1);
            p.relu2_act = d_ref;
            p.relu2_rows = T;
            p.relu2_cap = kCap;
            mx::run(p, nullptr);
        };
        auto check_eq = [&](const char* tag, int64_t T) {
            const size_t nbytes = mx::act_bytes(T, s.N);
            const size_t soff = scale_off(T, s.N);
            const size_t sbytes = (size_t) T * (s.N / 32);
            std::vector<uint8_t> hr(nbytes), hg(nbytes);
            ck(cudaMemcpy(hr.data(), d_ref, nbytes, cudaMemcpyDeviceToHost), "r2 d2h ref");
            ck(cudaMemcpy(hg.data(), d_got, nbytes, cudaMemcpyDeviceToHost), "r2 d2h got");
            size_t cdiff = 0, sdiff = 0;
            for (size_t i = 0; i < (size_t) T * s.N; ++i) cdiff += (hr[i] != hg[i]);
            for (size_t i = 0; i < sbytes; ++i) sdiff += (hr[soff + i] != hg[soff + i]);
            const bool ok = cdiff == 0 && sdiff == 0;
            fails += !ok;
            std::printf("relu2 %-7s %-10s T=%5lld: code_diff=%zu scale_diff=%zu %s\n", s.name, tag, (long long) T,
                        cdiff, sdiff, ok ? "OK" : "FAIL");
        };

        if (!bench_full) {
            for (int64_t T : parity_m) {
                const int32_t hb[2] = {0, (int32_t) T};
                ck(cudaMemcpy(d_bounds, hb, 8, cudaMemcpyHostToDevice), "r2 bounds");
                mx::plan_blocks(d_bounds, 1, d_bounds + 2, nullptr);
                mx::quantize_f16(dx, T, s.K, s.K, d_act, nullptr);
                ck(cudaMemset(d_ref, 0xA5, mx::act_bytes(T, s.N)), "r2 clr ref");
                ck(cudaMemset(d_got, 0x5A, mx::act_bytes(T, s.N)), "r2 clr got");
                run_moe_r2(T);
                mx::dense_relu2_mxfp8(dw, s.N, s.K, d_act, T, kCap, d_got, nullptr);
                ck(cudaDeviceSynchronize(), "r2 sync");
                check_eq("random", T);
            }
            // Edge cases: all-zero, negative, large positive, NaN/inf inputs
            const int64_t Te = 256;
            const int32_t hb[2] = {0, (int32_t) Te};
            ck(cudaMemcpy(d_bounds, hb, 8, cudaMemcpyHostToDevice), "r2e bounds");
            mx::plan_blocks(d_bounds, 1, d_bounds + 2, nullptr);
            std::vector<uint16_t> he((size_t) Te * s.K, 0);
            const uint16_t h_pos = 0x5640 /*100.0*/, h_neg = 0xD640 /*-100.0*/, h_big = 0x7BFF /*65504*/;
            const uint16_t h_nan = 0x7E00, h_pinf = 0x7C00, h_ninf = 0xFC00;
            for (int64_t t = 0; t < Te; ++t) {
                uint16_t fill = 0;
                if (t < 32) fill = 0;                          // zero
                else if (t < 96) fill = (t & 1) ? h_neg : h_pos;  // neg/pos alternating
                else if (t < 160) fill = h_big;                // huge -> saturates tanh
                for (int64_t k = 0; k < s.K; ++k) he[(size_t) t * s.K + k] = (t >= 160) ? hx[(size_t) t * s.K + k] : fill;
            }
            he[(size_t) 160 * s.K + 7] = h_nan;
            he[(size_t) 161 * s.K + 511] = h_pinf;
            he[(size_t) 162 * s.K + s.K - 1] = h_ninf;
            uint16_t* dxe = nullptr;
            ck(cudaMalloc(&dxe, he.size() * 2), "r2e x");
            ck(cudaMemcpy(dxe, he.data(), he.size() * 2, cudaMemcpyHostToDevice), "r2e h2d");
            mx::quantize_f16(dxe, Te, s.K, s.K, d_act, nullptr);
            ck(cudaMemset(d_ref, 0xA5, mx::act_bytes(Te, s.N)), "r2e clr ref");
            ck(cudaMemset(d_got, 0x5A, mx::act_bytes(Te, s.N)), "r2e clr got");
            run_moe_r2(Te);
            mx::dense_relu2_mxfp8(dw, s.N, s.K, d_act, Te, kCap, d_got, nullptr);
            ck(cudaDeviceSynchronize(), "r2e sync");
            check_eq("edge+nan", Te);
            cudaFree(dxe);
        }

        cudaEvent_t e0 = nullptr, e1 = nullptr;
        ck(cudaEventCreate(&e0), "r2 ev0");
        ck(cudaEventCreate(&e1), "r2 ev1");
        const int reps = bench_full ? 20 : 10;
        for (int64_t T : bench_m) {
            const int32_t hb[2] = {0, (int32_t) T};
            ck(cudaMemcpy(d_bounds, hb, 8, cudaMemcpyHostToDevice), "r2b bounds");
            mx::plan_blocks(d_bounds, 1, d_bounds + 2, nullptr);
            mx::quantize_f16(dx, T, s.K, s.K, d_act, nullptr);
            const auto time_us = [&](auto&& f) {
                for (int i = 0; i < 3; ++i) f();
                ck(cudaEventRecord(e0), "r2 rec0");
                for (int i = 0; i < reps; ++i) f();
                ck(cudaEventRecord(e1), "r2 rec1");
                ck(cudaEventSynchronize(e1), "r2 sync ev");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, e0, e1), "r2 el");
                return 1000.0 * ms / reps;
            };
            const double us_old = time_us([&] { run_moe_r2(T); });
            const double us_new = time_us([&] { mx::dense_relu2_mxfp8(dw, s.N, s.K, d_act, T, kCap, d_got, nullptr); });
            std::printf("| %-11s | %4lld | %4lld | %5lld | %12.1f | %12.1f | %6.2fx |\n", s.name, (long long) s.N,
                        (long long) s.K, (long long) T, us_old, us_new, us_old / us_new);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(dw);
        cudaFree(dx);
        cudaFree(d_act);
        cudaFree(d_ref);
        cudaFree(d_got);
        cudaFree(d_bounds);
    }
    return fails;
}

std::vector<uint8_t> pack_pairs_host(const std::vector<uint8_t>& src, int64_t rows, int64_t K) {
    const int64_t nkt = K / 128, nb = K / 32, stride = nkt * 132;
    std::vector<uint8_t> dst(src.size(), 0);
    for (int64_t row = 0; row < rows; row += 16) {
        uint8_t* tile = dst.data() + (size_t) row * stride;
        for (int64_t u = 0; u < nb; ++u) {
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane % 8, t = lane / 8;
                const uint8_t* a = src.data() + (size_t) (row + g) * stride + (size_t) (u >> 2) * 132;
                const uint8_t* b = a + (size_t) 8 * stride;
                if (t == 0) {
                    const uint16_t sc = (uint16_t) (a[u & 3] | (b[u & 3] << 8));
                    std::memcpy(tile + (size_t) 512 * nb + (size_t) (8 * u + g) * 2, &sc, 2);
                }
                uint32_t* word = reinterpret_cast<uint32_t*>(tile + (size_t) 512 * u) + lane;
                for (int j = 0; j < 2; ++j) {
                    const int k = 4 + 32 * (u & 3) + 4 * t + 16 * j;
                    const uint8_t* ap = a + k;
                    const uint8_t* bp = b + k;
                    const uint32_t w0 = (uint32_t) ap[0] | ((uint32_t) ap[1] << 8) | ((uint32_t) bp[0] << 16) |
                                        ((uint32_t) bp[1] << 24);
                    const uint32_t w1 = (uint32_t) ap[2] | ((uint32_t) ap[3] << 8) | ((uint32_t) bp[2] << 16) |
                                        ((uint32_t) bp[3] << 24);
                    word[64 * j] = w0;
                    word[64 * j + 32] = w1;
                }
            }
        }
    }
    return dst;
}

int run_paired_tests(bool bench_full) {
    int fails = 0;
    std::mt19937 rng(0x50a12u);
    struct PShape {
        const char* name;
        int64_t N, K;
    };
    const std::vector<PShape> shapes = {
        {"sh_down", 3072, 2048},
        {"mlp.dn", 3072, 6144},
        {"sh_dn full", 3072, 4096},
        {"K768", 3072, 768},
    };
    const std::vector<int64_t> parity_m = {1, 17, 192, 1857};
    const std::vector<int64_t> bench_m = bench_full ? std::vector<int64_t>{2048, 14856, 16384}
                                                    : std::vector<int64_t>{2048, 14856};
    const int64_t max_m = 16384;
    std::printf("\n| paired shape |   N  |   K  |   M   | moe_n1 us    | TMA_pairs us | speedup |\n"
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for (const PShape& s : shapes) {
        const size_t wbytes = (size_t) s.N * (size_t) (s.K / 128) * 132;
        std::vector<uint8_t> hw(wbytes);
        fill_blocks(hw, rng);
        const std::vector<uint8_t> hwp = pack_pairs_host(hw, s.N, s.K);
        std::vector<uint16_t> hx((size_t) max_m * (size_t) s.K);
        fill_x(hx, rng);
        uint8_t *dw = nullptr, *dwp = nullptr;
        uint16_t* dx = nullptr;
        void* d_act = nullptr;
        float *y_ref = nullptr, *y_got = nullptr;
        int32_t* d_bounds = nullptr;
        ck(cudaMalloc(&dw, wbytes), "p dw");
        ck(cudaMalloc(&dwp, wbytes), "p dwp");
        ck(cudaMalloc(&dx, hx.size() * 2), "p dx");
        ck(cudaMalloc(&d_act, mx::act_bytes(max_m, s.K)), "p act");
        ck(cudaMalloc(&y_ref, (size_t) max_m * (size_t) s.N * 4), "p yref");
        ck(cudaMalloc(&y_got, (size_t) max_m * (size_t) s.N * 4), "p ygot");
        ck(cudaMalloc(&d_bounds, 16), "p bounds");
        ck(cudaMemcpy(dw, hw.data(), wbytes, cudaMemcpyHostToDevice), "p h2d w");
        ck(cudaMemcpy(dwp, hwp.data(), wbytes, cudaMemcpyHostToDevice), "p h2d wp");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "p h2d x");

        auto run_moe_ref = [&](int64_t T) {
            mx::Product pr;
            pr.base = dw;
            pr.w_rows = s.N;
            pr.w_cols = s.K;
            pr.n = 1;
            pr.act = d_act;
            pr.act_rows = T;
            pr.bounds = d_bounds;
            pr.blk_off = d_bounds + 2;
            pr.blocks = mx::max_blocks(T, 1);
            pr.dst = y_ref;
            pr.ld_dst = s.N;
            mx::run(pr, nullptr);
        };
        if (!bench_full) {
            for (int64_t T : parity_m) {
                const int32_t hb[2] = {0, (int32_t) T};
                ck(cudaMemcpy(d_bounds, hb, 8, cudaMemcpyHostToDevice), "p b");
                mx::plan_blocks(d_bounds, 1, d_bounds + 2, nullptr);
                mx::quantize_f16(dx, T, s.K, s.K, d_act, nullptr);
                ck(cudaMemset(y_ref, 0xA5, (size_t) T * (size_t) s.N * 4), "p clr0");
                ck(cudaMemset(y_got, 0x5A, (size_t) T * (size_t) s.N * 4), "p clr1");
                run_moe_ref(T);
                const mx::DenseOut out{dwp, s.N, y_got, s.N};
                mx::dense_paired(out, s.K, d_act, T, false, nullptr);
                ck(cudaDeviceSynchronize(), "p sync");
                std::vector<uint32_t> a((size_t) T * (size_t) s.N), b((size_t) T * (size_t) s.N);
                ck(cudaMemcpy(a.data(), y_ref, a.size() * 4, cudaMemcpyDeviceToHost), "p d2h a");
                ck(cudaMemcpy(b.data(), y_got, b.size() * 4, cudaMemcpyDeviceToHost), "p d2h b");
                int64_t bad = 0;
                for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
                fails += bad != 0;
                std::printf("paired %-11s T=%5lld FP32 vs moe_n1:   %lld/%zu diff %s\n", s.name, (long long) T,
                            (long long) bad, a.size(), bad == 0 ? "OK" : "FAIL");
                // Also verify bit-exact equality against unpaired dense() when K % 512 == 0.
                if (s.K % 512 == 0 && T == 1857) {
                    const mx::DenseOut uout{dw, s.N, y_ref, s.N};
                    mx::dense(&uout, 1, s.K, d_act, T, false, nullptr);
                    ck(cudaDeviceSynchronize(), "p sync u");
                    ck(cudaMemcpy(a.data(), y_ref, a.size() * 4, cudaMemcpyDeviceToHost), "p d2h u");
                    int64_t ubad = 0;
                    for (size_t i = 0; i < a.size(); ++i) ubad += a[i] != b[i];
                    fails += ubad != 0;
                    std::printf("paired %-11s T=%5lld FP32 vs unpaired: %lld/%zu diff %s\n", s.name, (long long) T,
                                (long long) ubad, a.size(), ubad == 0 ? "OK" : "FAIL");
                }
            }
        }
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        ck(cudaEventCreate(&e0), "pe0");
        ck(cudaEventCreate(&e1), "pe1");
        const int reps = bench_full ? 20 : 10;
        for (int64_t T : bench_m) {
            const int32_t hb[2] = {0, (int32_t) T};
            ck(cudaMemcpy(d_bounds, hb, 8, cudaMemcpyHostToDevice), "pb");
            mx::plan_blocks(d_bounds, 1, d_bounds + 2, nullptr);
            mx::quantize_f16(dx, T, s.K, s.K, d_act, nullptr);
            const auto time_us = [&](auto&& f) {
                for (int i = 0; i < 3; ++i) f();
                ck(cudaEventRecord(e0), "pr0");
                for (int i = 0; i < reps; ++i) f();
                ck(cudaEventRecord(e1), "pr1");
                ck(cudaEventSynchronize(e1), "ps");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, e0, e1), "pel");
                return 1000.0 * ms / reps;
            };
            const double us_old = time_us([&] { run_moe_ref(T); });
            const mx::DenseOut out{dwp, s.N, y_got, s.N};
            const double us_new = time_us([&] { mx::dense_paired(out, s.K, d_act, T, false, nullptr); });
            std::printf("| %-12s | %4lld | %4lld | %5lld | %12.1f | %12.1f | %6.2fx |\n", s.name, (long long) s.N,
                        (long long) s.K, (long long) T, us_old, us_new, us_old / us_new);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(dw);
        cudaFree(dwp);
        cudaFree(dx);
        cudaFree(d_act);
        cudaFree(y_ref);
        cudaFree(y_got);
        cudaFree(d_bounds);
    }
    return fails;
}// `rows` token rows of MXFP8 planes, `pitch` bytes a row from byte `at`
std::vector<uint8_t> plane_rows(const void* planes, size_t pitch, size_t at, int64_t rows) {
    std::vector<uint8_t> h((size_t) rows * pitch);
    ck(cudaMemcpy2D(h.data(), pitch, static_cast<const uint8_t*>(planes) + at, pitch, pitch, (size_t) rows,
                    cudaMemcpyDeviceToHost), "plane rows to host");
    return h;
}

// `f` three times untimed, then its average over `reps` calls, in microseconds
double timed_us(int reps, const auto& f) {
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event"), ck(cudaEventCreate(&e1), "event");
    for (int i = 0; i < 3; ++i) f();
    ck(cudaEventRecord(e0), "record");
    for (int i = 0; i < reps; ++i) f();
    ck(cudaEventRecord(e1), "record"), ck(cudaEventSynchronize(e1), "event sync");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed"), cudaEventDestroy(e0), cudaEventDestroy(e1);
    return 1000.0 * ms / reps;
}

struct SwShape {
    const char* name;
    int64_t F, K;   // the FFN's hidden and embedding sizes; the gate and up weight is [2 F][K]
};

// The fused SwiGLU's sampled blocks against the FP64 reference on the quantized planes: dequantized gate and up rows
// times dequantized activations, g sigmoid(g) u in double, rounded to FP16. An element passes inside half an E4M3 step
// (2^-4) of its block's largest value, and the FP32 products' error (a few epsilons of their absolute terms). A block
// with a value beyond the FP16 range is counted and left to the parity checks.
bool swiglu_fp64(const SwShape& s, const std::vector<uint8_t>& hw, const void* d_act, const void* d_planes, int64_t T) {
    const int64_t K = s.K, F = s.F, nb = std::min<int64_t>(F / 32, 48), bs = F / 32 / nb;   // blocks of 32 F rows
    constexpr int nt = 16;   // the sampled tokens, spread over the rows
    const auto act = plane_rows(d_act, (size_t) K, 0, T), got = plane_rows(d_planes, (size_t) F, 0, T);
    const size_t as = scale_off(T, K), gs = scale_off(T, F);
    const auto sc = plane_rows(d_act, (size_t) (K / 32), as, T), gsc = plane_rows(d_planes, (size_t) (F / 32), gs, T);
    std::vector<double> xq((size_t) nt * K);
    for (int i = 0; i < nt; ++i)
        for (int64_t k = 0; k < K; ++k) xq[i * K + k] = e4m3(act[(size_t) i * K + k]) * ue8m0(sc[i * (K / 32) + k / 32]);
    const int64_t rp = (K / 128) * 132;   // a gate or up row's blocks
    std::vector<double> wg((size_t) 32 * K), wu((size_t) 32 * K), gv(32), gg(32), uv(32), lg(32), lu(32);
    double max_abs = 0.0, max_ref = 0.0;
    int64_t over = 0, beyond = 0;
    for (int64_t b = 0; b < nb; ++b) {
        const int64_t r0 = b * bs * 32;
        for (int64_t j = 0; j < 32; ++j)
            for (int64_t k = 0; k < K; ++k) {
                const uint8_t* bg = hw.data() + (size_t) (r0 + j) * rp + (k / 128) * 132;
                const uint8_t* bu = bg + (size_t) F * rp;
                wg[j * K + k] = e4m3(bg[4 + k % 128]) * ue8m0(bg[(k % 128) / 32]);
                wu[j * K + k] = e4m3(bu[4 + k % 128]) * ue8m0(bu[(k % 128) / 32]);
            }
        for (int i = 0; i < nt; ++i) {
            double amax = 0.0;
            for (int64_t j = 0; j < 32; ++j) {
                double g = 0.0, u = 0.0;
                lg[j] = lu[j] = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    const double pg = wg[j * K + k] * xq[i * K + k], pu = wu[j * K + k] * xq[i * K + k];
                    g += pg, u += pu, lg[j] += std::fabs(pg), lu[j] += std::fabs(pu);
                }
                gg[j] = g, uv[j] = u, gv[j] = (double) __half2float(__double2half(g * (1.0 / (1.0 + std::exp(-g))) * u));
                amax = std::max(amax, std::fabs(gv[j]));
            }
            if (!std::isfinite(amax)) {   // a value beyond the FP16 range
                ++beyond;
                continue;
            }
            for (int64_t j = 0; j < 32; ++j) {
                const double ref = e4m3(got[(size_t) i * F + r0 + j]) * ue8m0(gsc[i * (F / 32) + r0 / 32]);
                const double tol = 0.0645 * amax + 6e-4 * std::fabs(gv[j]) +
                                   1e-4 * (lg[j] * std::fabs(uv[j]) + lu[j] * std::fabs(gg[j]));
                over += std::fabs(ref - gv[j]) > tol;
                max_abs = std::max(max_abs, std::fabs(ref - gv[j])), max_ref = std::max(max_ref, std::fabs(gv[j]));
            }
        }
    }
    const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
    std::printf("  fp64 ref %-12s K=%5lld F=%5lld T=%5lld: max_abs=%.3e rel=%.3e over=%lld beyond FP16=%lld %s\n", s.name,
                (long long) K, (long long) F, (long long) T, max_abs, rel, (long long) over, (long long) beyond,
                over == 0 ? "OK" : "FAIL");
    return over == 0;
}

int run_swiglu_tests(bool bench_full) {
    int fails = 0;
    alignas(16) static uint8_t w16[16], o16[16];
    struct FitCase {
        const char* what;
        bool got, want;
    } fcs[] = {
        {"(19968,6656)", mx::dense_swiglu_fits(6656, w16, 19968, o16), true},
        {"(6144,3072)", mx::dense_swiglu_fits(3072, w16, 6144, o16), true},
        {"cols 768 (not mult 512)", mx::dense_swiglu_fits(768, w16, 19968, o16), false},
        {"n_ff 19904 (not mult 128)", mx::dense_swiglu_fits(6656, w16, 19904, o16), false},
        {"n_ff 64 (not mult 128)", mx::dense_swiglu_fits(3072, w16, 64, o16), false},
        {"w 8B off 16", mx::dense_swiglu_fits(6656, w16 + 8, 19968, o16), false},
        {"out 8B off 16", mx::dense_swiglu_fits(6656, w16, 19968, o16 + 8), false},
    };
    if (!bench_full)
        for (const FitCase& c : fcs) {
            fails += c.got != c.want;
            std::printf("dense_swiglu_fits %-26s %s (%s)\n", c.what, c.got ? "accept" : "refuse",
                        c.got == c.want ? "OK" : "FAIL");
        }
    const SwShape shapes[] = {{"ffn gate_up", 19968, 6656}, {"small", 256, 512}};
    const std::vector<int64_t> parity_m = {1, 13, 193, 512, 2048, 4096};
    const int64_t bench_m[] = {4096, 8192};
    constexpr int64_t Tmax = 8192;
    std::mt19937 rng(0x5751474cu);
    std::printf("\n| swiglu shape | F | K | M | moe+quant us | TFLOP/s | TMA us | TFLOP/s | speedup |\n"
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for (const SwShape& s : shapes) {
        std::vector<uint8_t> hw((size_t) 2 * s.F * (s.K / 128) * 132);
        fill_blocks(hw, rng);
        std::vector<uint16_t> hx((size_t) Tmax * s.K);
        fill_x(hx, rng);
        for (uint16_t& v : hx)   // a 32nd of the magnitudes (the smaller flush to zero): the SwiGLU inside the FP16 range
            v = (uint16_t) ((v & 0x8000u) | ((v & 0x7FFFu) < (6u << 10) ? 0u : (v & 0x7FFFu) - (5u << 10)));
        uint8_t *dw = nullptr, *d_ref = nullptr, *d_got = nullptr, *d_keep = nullptr;
        uint16_t *dx = nullptr, *d_h16 = nullptr;
        void* d_act = nullptr;
        int32_t* d_bounds = nullptr;
        ck(cudaMalloc(&dw, hw.size()), "sw w"), ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "sw w h2d");
        ck(cudaMalloc(&dx, hx.size() * 2), "sw x");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "sw x h2d");
        ck(cudaMalloc(&d_h16, (size_t) Tmax * s.F * 2), "sw h16"), ck(cudaMalloc(&d_bounds, 64), "sw bounds");
        ck(cudaMalloc(&d_act, mx::act_bytes(Tmax, s.K)), "sw act"), ck(cudaMalloc(&d_ref, mx::act_bytes(Tmax, s.F)), "sw ref");
        ck(cudaMalloc(&d_got, mx::act_bytes(Tmax, s.F)), "sw got"), ck(cudaMalloc(&d_keep, mx::act_bytes(4096, s.F)), "sw keep");
        // the two launches this kernel replaces: the gate and up product with its SwiGLU into FP16 rows, rounded again
        const auto run_ref = [&](int64_t T, bool plan) {
            if (plan) {
                const int32_t hb[2] = {0, (int32_t) T};
                ck(cudaMemcpy(d_bounds, hb, 8, cudaMemcpyHostToDevice), "sw bounds");
                mx::plan_blocks(d_bounds, 1, d_bounds + 2, nullptr);
            }
            mx::Product p;
            p.base = dw, p.w_rows = 2 * s.F, p.w_cols = s.K, p.n = 1;
            p.act = d_act, p.act_rows = T, p.bounds = d_bounds, p.blk_off = d_bounds + 2, p.blocks = mx::max_blocks(T, 1);
            p.swiglu = true, p.dst_f16 = d_h16, p.ld_dst = s.F;
            mx::run(p, nullptr), mx::quantize_f16(d_h16, T, s.F, s.F, d_ref, nullptr);
        };
        // both paths over T rows of `x`: the reference planes in d_ref, the kernel's in d_got
        const auto both = [&](int64_t T, const uint16_t* x) {
            mx::quantize_f16(x, T, s.K, s.K, d_act, nullptr);
            ck(cudaMemset(d_ref, 0xA5, mx::act_bytes(T, s.F)), "sw clear ref");
            ck(cudaMemset(d_got, 0x5A, mx::act_bytes(T, s.F)), "sw clear got");
            run_ref(T, true), mx::dense_swiglu_mxfp8(dw, s.F, s.K, d_act, T, d_got, nullptr);
            ck(cudaDeviceSynchronize(), "sw sync");
        };
        // whether the codes and scales of `rows` tokens differ: `ref`'s from token `ra` of a `Tr`-row run, the kernel's
        // (d_got) from token `ga` of a `Tg`-row one
        const auto rows_differ = [&](const void* ref, int64_t rows, int64_t ra, int64_t ga, int64_t Tr, int64_t Tg) {
            const size_t ns = (size_t) (s.F / 32);
            const auto a = plane_rows(ref, (size_t) s.F, (size_t) ra * s.F, rows);
            const auto b = plane_rows(d_got, (size_t) s.F, (size_t) ga * s.F, rows);
            const auto as = plane_rows(ref, ns, scale_off(Tr, s.F) + (size_t) ra * ns, rows);
            const auto bs = plane_rows(d_got, ns, scale_off(Tg, s.F) + (size_t) ga * ns, rows);
            return a != b || as != bs;
        };
        const auto report = [&](const char* what, int64_t T, bool same) {
            fails += !same;
            std::printf("swiglu %-12s T=%5lld %-22s codes and scales %s\n", s.name, (long long) T, what,
                        same ? "identical" : "DIFFER");
        };
        if (!bench_full) {
            for (int64_t T : parity_m) {
                both(T, dx);
                report("random", T, !rows_differ(d_ref, T, 0, 0, T, T));
            }
            fails += !swiglu_fp64(s, hw, d_act, d_got, 4096);
            // Edge cases: negative and positive constants, the half maximum, the random rows, a wide dynamic range
            // (2^-14 .. 2^15 a 32-value block), a NaN and both infinities, each in otherwise zero rows
            const int64_t Te = 512;
            std::vector<uint16_t> he((size_t) Te * s.K, 0);
            const uint16_t h_pos = 0x5640 /*100.0*/, h_neg = 0xD640 /*-100.0*/, h_big = 0x7BFF /*65504*/;
            const uint16_t h_nan = 0x7E00, h_pinf = 0x7C00, h_ninf = 0xFC00;
            for (int64_t t = 0; t < 480; ++t)
                for (int64_t k = 0; k < s.K; ++k) {
                    uint16_t v = 0;
                    if (t >= 32 && t < 96) v = (t & 1) ? h_neg : h_pos;
                    else if (t < 160) v = h_big;
                    else if (t < 224) v = hx[(size_t) t * s.K + k];
                    else {
                        const int e = (int) ((t * 7 + (k / 32) * 13) % 30) - 14;
                        const __half hs = __float2half_rn(std::ldexp((k & 1) ? 1.0f : -1.0f, e));
                        v = *reinterpret_cast<const uint16_t*>(&hs);
                    }
                    he[(size_t) t * s.K + k] = v;
                }
            he[(size_t) 480 * s.K + 7] = h_nan, he[(size_t) 481 * s.K + 11] = h_pinf, he[(size_t) 482 * s.K + s.K - 1] = h_ninf;
            uint16_t* dxe = nullptr;
            ck(cudaMalloc(&dxe, he.size() * 2), "swe x");
            ck(cudaMemcpy(dxe, he.data(), he.size() * 2, cudaMemcpyHostToDevice), "swe h2d");
            both(Te, dxe), cudaFree(dxe);
            report("edge values", Te, !rows_differ(d_ref, Te, 0, 0, Te, Te));
            // A token's rows are the same at another token count and in another place in the chunk: shorter runs from
            // token 0 and from later tokens against the 4096-row run
            both(4096, dx);
            ck(cudaMemcpy(d_keep, d_got, mx::act_bytes(4096, s.F), cudaMemcpyDeviceToDevice), "sw keep");
            for (const auto& [T, from] : {std::pair<int64_t, int64_t>{193, 0}, {193, 100}, {13, 1000}, {512, 3581}}) {
                both(T, dx + from * s.K);
                report("short run vs T=4096", T, !rows_differ(d_keep, T, from, 0, 4096, T));
            }
        }
        for (int64_t T : bench_m) {
            mx::quantize_f16(dx, T, s.K, s.K, d_act, nullptr), run_ref(T, true);   // the plan is set, not timed
            const int reps = bench_full ? 20 : 10;
            const double us_old = timed_us(reps, [&] { run_ref(T, false); });
            const double us_new =
                timed_us(reps, [&] { mx::dense_swiglu_mxfp8(dw, s.F, s.K, d_act, T, d_got, nullptr); });
            const double fl = 4.0 * (double) T * (double) s.F * (double) s.K;   // the gate's and the up's products
            std::printf("| %-12s | %5lld | %4lld | %5lld | %12.1f | %6.1f | %6.1f | %6.1f | %5.2fx |\n", s.name,
                        (long long) s.F, (long long) s.K, (long long) T, us_old, fl / us_old * 1e-6, us_new,
                        fl / us_new * 1e-6, us_old / us_new);
        }
        cudaFree(dw), cudaFree(dx), cudaFree(d_h16), cudaFree(d_act), cudaFree(d_ref), cudaFree(d_got), cudaFree(d_keep), cudaFree(d_bounds);
    }
    return fails;
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("mx8_dense_test: no CUDA device, skipped\n");
        return 77;
    }
    const bool bench_full = argc > 1 && std::string(argv[1]) == "--bench";
    const int fails =
        run(bench_full) + run_relu2_tests(bench_full) + run_paired_tests(bench_full) + run_swiglu_tests(bench_full);
    if (!bench_full) std::printf("mx8_dense_test: %s\n", fails == 0 ? "all bitwise equal" : "FAILED");
    return fails == 0 ? 0 : 1;
}
