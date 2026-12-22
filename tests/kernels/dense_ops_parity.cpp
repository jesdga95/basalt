// tests/kernels/dense_ops_parity.cpp - the dense stack's element-wise kernels (basalt/kernels/dense_ops.hpp) and the block
// drafters' windowed attention (gqa_window_attn) against CPU references in double precision, at the Qwen3.8-27B widths
// (5120 hidden, 17408 FFN) and its DFlash 2 drafter's (32 x 128 query heads, 8 KV heads, a 2048-cell window, groups of
// 16 channels, 16 candidates of rank 256), and Inkling 2's DSpark window (24 x 128 query heads, 8 KV heads, a block's
// shared 1,024-position window).  Prints max abs / rel error per kernel.  Exit 77 without a GPU.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

std::mt19937 rng(11);
std::normal_distribution<float> nd(0.f, 1.f);
cudaStream_t S;
int fails = 0;

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaStreamSynchronize(S);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
std::vector<float> randn(size_t n, float sd = 1.f) {
    std::vector<float> v(n);
    for (auto& x : v) x = sd * nd(rng);
    return v;
}
void report(const char* what, const std::vector<float>& got, const std::vector<double>& want, double tol) {
    double a = 0, r = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double e = std::fabs(got[i] - want[i]);
        a = std::max(a, e);
        r = std::max(r, e / std::max(std::fabs(want[i]), 1e-3));
    }
    std::printf("%-22s max abs %.3g rel %.3g%s\n", what, a, r, a > tol ? "  FAIL" : "");
    if (a > tol) ++fails;
}
uint16_t bf(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float fb(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    cudaStreamCreate(&S);
    const int H = 5120, FF = 17408, T = 8;
    {   // rms_norm_rows into a strided output
        auto x = randn((size_t) T * H), w = randn(H, 0.2f);
        for (auto& v : w) v += 1.0f;
        float *dx = up(x), *dw = up(w), *dy = nullptr;
        cudaMalloc(&dy, (size_t) T * 2 * H * 4);
        basalt::kernels::rms_norm_rows(dx, dw, dy, T, H, 1e-6f, S, 2 * H);
        auto y = down(dy, (size_t) T * 2 * H);
        std::vector<float> got;
        std::vector<double> want;
        for (int t = 0; t < T; ++t) {
            double ss = 0;
            for (int c = 0; c < H; ++c) ss += (double) x[(size_t) t * H + c] * x[(size_t) t * H + c];
            const double inv = 1.0 / std::sqrt(ss / H + 1e-6);
            for (int c = 0; c < H; ++c) {
                got.push_back(y[(size_t) t * 2 * H + c]);
                want.push_back(x[(size_t) t * H + c] * inv * w[c]);
            }
        }
        report("rms_norm_rows", got, want, 1e-4);
    }
    {   // swiglu_scaled with NVFP4 tensor scales
        auto g = randn((size_t) T * FF, 3.f), u = randn((size_t) T * FF, 3.f);
        std::vector<float> sg = {0.37f}, su = {1.9f};
        float *dg = up(g), *du = up(u), *dsg = up(sg), *dsu = up(su), *dh = nullptr;
        cudaMalloc(&dh, (size_t) T * FF * 4);
        basalt::kernels::swiglu_scaled(dg, du, dsg, dsu, dh, T, FF, FF, S);
        auto h = down(dh, (size_t) T * FF);
        std::vector<double> want(h.size());
        for (size_t i = 0; i < h.size(); ++i) {
            const double a = (double) g[i] * sg[0], b = (double) u[i] * su[0];
            want[i] = a / (1 + std::exp(-a)) * b;
        }
        report("swiglu_scaled", h, want, 1e-4);
    }
    {   // swiglu_clamped: the gate's upper clamp, the up stream's two-sided clamp, and the row stride.
        // The spread is wider than the limit on purpose - a fixture that never reaches the limit would test
        // swiglu and call it swiglu_clamped. ld_gu wider than width is what a caller with the two streams
        // interleaved passes, and a kernel that read them contiguously would pass the flat case alone.
        const float limit = 2.5f;
        const int W = FF / 2;
        std::mt19937 local(4242);   // its own stream: the cases after this one must see the numbers they saw before
        std::normal_distribution<float> nrm(0.f, 3.f);
        std::vector<float> g((size_t) T * FF), u((size_t) T * FF);
        for (auto& v : g) v = nrm(local);
        for (auto& v : u) v = nrm(local);
        size_t clamped_g = 0, clamped_u = 0;
        for (size_t i = 0; i < g.size(); ++i) {
            if (g[i] > limit) ++clamped_g;
            if (u[i] > limit || u[i] < -limit) ++clamped_u;
        }
        float *dg = up(g), *du = up(u), *dh = nullptr;
        cudaMalloc(&dh, (size_t) T * FF * 4);
        basalt::kernels::swiglu_clamped(dg, du, limit, dh, T, FF, FF, S);
        auto h = down(dh, (size_t) T * FF);
        std::vector<double> want(h.size());
        for (size_t i = 0; i < h.size(); ++i) {
            const double a = std::min((double) g[i], (double) limit);
            const double b = std::min(std::max((double) u[i], -(double) limit), (double) limit);
            want[i] = a / (1 + std::exp(-a)) * b;
        }
        report("swiglu_clamped", h, want, 1e-4);
        std::printf("                      (%zu of %zu gates above the limit, %zu up-stream values clamped)\n",
                    clamped_g, g.size(), clamped_u);

        std::vector<float> gs((size_t) T * FF), us((size_t) T * FF);
        for (int r = 0; r < T; ++r)
            for (int c = 0; c < W; ++c) {
                gs[(size_t) r * FF + c] = g[(size_t) r * FF + 2 * c];        // two streams living in wider rows
                us[(size_t) r * FF + c] = u[(size_t) r * FF + 2 * c + 1];
            }
        float* dgs = up(gs);
        float* dus = up(us);
        cudaMemset(dh, 0, (size_t) T * FF * 4);
        basalt::kernels::swiglu_clamped(dgs, dus, limit, dh, T, W, FF, S);
        auto hs = down(dh, (size_t) T * FF);
        std::vector<float> got;
        std::vector<double> want_s;
        for (int r = 0; r < T; ++r)
            for (int c = 0; c < W; ++c) {
                got.push_back(hs[(size_t) r * W + c]);  // the output is packed: width per row, whatever ld_gu was
                const double a = std::min((double) gs[(size_t) r * FF + c], (double) limit);
                const double b = std::min(std::max((double) us[(size_t) r * FF + c], -(double) limit), (double) limit);
                want_s.push_back(a / (1 + std::exp(-a)) * b);
            }
        report("swiglu_clamped strided", got, want_s, 1e-4);
        // swiglu_clamped_q8_1: bitwise identical to swiglu_clamped + native_quantize_q8_1 at real shared-expert width.
        {
            const int sh_w = 2304;
            for (int nt : {1, 6, 8}) {
                const int64_t n = (int64_t) nt * sh_w;
                std::vector<float> sg((size_t) n), su((size_t) n);
                for (int64_t i = 0; i < n; ++i) {
                    sg[(size_t) i] = nrm(local);
                    su[(size_t) i] = nrm(local);
                }
                // Include an all-zero block to verify zero-scale handling.
                for (int i = 0; i < 32; ++i) sg[(size_t) i] = 0.f, su[(size_t) i] = 0.f;
                float *dsg = up(sg), *dsu = up(su), *dsh = nullptr;
                void *dq_ref = nullptr, *dq_fused = nullptr;
                const size_t qb = basalt::kernels::native_q8_1_bytes(sh_w, nt);
                cudaMalloc(&dsh, (size_t) n * sizeof(float));
                cudaMalloc(&dq_ref, qb);
                cudaMalloc(&dq_fused, qb);
                cudaMemsetAsync(dq_ref, 0xA5, qb, S);
                cudaMemsetAsync(dq_fused, 0x5A, qb, S);
                basalt::kernels::swiglu_clamped(dsg, dsu, limit, dsh, 1, n, n, S);
                basalt::kernels::native_quantize_q8_1(dsh, dq_ref, sh_w, nt, S);
                basalt::kernels::swiglu_clamped_q8_1(dsg, dsu, limit, dq_fused, n, S);
                const auto b_ref = down(static_cast<const uint8_t*>(dq_ref), qb);
                const auto b_fused = down(static_cast<const uint8_t*>(dq_fused), qb);
                const bool bit_same = std::memcmp(b_ref.data(), b_fused.data(), qb) == 0;
                if (!bit_same) ++fails;
                std::printf("  %-24s T=%d  %s (%zu bytes)\n", "swiglu_clamped_q8_1", nt,
                            bit_same ? "BITWISE OK" : "FAIL", qb);
                if (nt == 6) {
                    float* d_deq = nullptr;
                    cudaMalloc(&d_deq, (size_t) n * sizeof(float));
                    basalt::kernels::dequant_q8_1_rows(dq_fused, d_deq, n, S);
                    const auto deq = down(d_deq, (size_t) n);
                    std::vector<double> want_q((size_t) n);
                    for (int64_t i = 0; i < n; ++i) {
                        const double a = std::min((double) sg[(size_t) i], (double) limit);
                        const double b = std::min(std::max((double) su[(size_t) i], -(double) limit), (double) limit);
                        want_q[(size_t) i] = a / (1.0 + std::exp(-a)) * b;
                    }
                    report("swiglu_clamped_q8_1 deq", deq, want_q, 0.1);
                    cudaFree(d_deq);
                }
                cudaFree(dsg); cudaFree(dsu); cudaFree(dsh); cudaFree(dq_ref); cudaFree(dq_fused);
            }
        }
        cudaFree(dg); cudaFree(du); cudaFree(dgs); cudaFree(dus); cudaFree(dh);
    }
    {   // bf16_rows_dot (the GDN gates' and the selector's projections)
        const int N = 96;
        auto x = randn((size_t) T * H);
        std::vector<uint16_t> w((size_t) N * H);
        for (auto& v : w) v = bf(0.02f * nd(rng));
        float* dx = up(x);
        uint16_t* dw = up(w);
        float* dy = nullptr;
        cudaMalloc(&dy, (size_t) T * N * 4);
        basalt::kernels::bf16_rows_dot(dx, dw, dy, T, N, H, S);
        auto y = down(dy, (size_t) T * N);
        std::vector<double> want(y.size());
        for (int t = 0; t < T; ++t)
            for (int n = 0; n < N; ++n) {
                double a = 0;
                for (int k = 0; k < H; ++k) a += (double) x[(size_t) t * H + k] * fb(w[(size_t) n * H + k]);
                want[(size_t) t * N + n] = a;
            }
        report("bf16_rows_dot", y, want, 3e-4);   // tf32 tensor cores: two-term x, but the mma accumulates below fp32
    }
    {   // gdn_gating_proj against bf16_rows_dot + gdn_gates and a double reference, a 2,048-row chunk and a ragged one
        const int HV = 48, N = 2 * HV;
        std::vector<uint16_t> w((size_t) N * H);
        for (auto& v : w) v = bf(0.02f * nd(rng));
        auto dt = randn(HV, 0.5f), sa = randn(HV, 0.3f);
        for (auto& v : sa) v = -std::exp(v);
        uint16_t* dw = up(w);
        float *ddt = up(dt), *dsa = up(sa);
        for (const int Tc : {2048, 37}) {
            auto x = randn((size_t) Tc * H);
            for (size_t i = 0; i < x.size(); i += 97) x[i] *= 8.f;   // a few large activations
            float *dx = up(x), *dg = nullptr, *db = nullptr, *dab = nullptr, *dg0 = nullptr, *db0 = nullptr;
            cudaMalloc(&dg, (size_t) Tc * HV * 4);
            cudaMalloc(&db, (size_t) Tc * HV * 4);
            cudaMalloc(&dg0, (size_t) Tc * HV * 4);
            cudaMalloc(&db0, (size_t) Tc * HV * 4);
            cudaMalloc(&dab, (size_t) Tc * N * 4);
            basalt::kernels::gdn_gating_proj(dx, dw, ddt, dsa, dg, db, Tc, HV, H, S);
            basalt::kernels::bf16_rows_dot(dx, dw, dab, Tc, N, H, S);
            basalt::kernels::gdn_gates(dab, ddt, dsa, dg0, db0, Tc, S);
            auto g = down(dg, (size_t) Tc * HV), b = down(db, (size_t) Tc * HV), g0 = down(dg0, (size_t) Tc * HV),
                 b0 = down(db0, (size_t) Tc * HV);
            std::vector<float> gg, bb, gg0, bb0;
            std::vector<double> wg, wb;
            for (int t = 0; t < Tc; t += (Tc > 100 ? 7 : 1))
                for (int h = 0; h < HV; ++h) {
                    double a = 0, bs = 0;
                    for (int k = 0; k < H; ++k) {
                        a += (double) x[(size_t) t * H + k] * fb(w[(size_t) h * H + k]);
                        bs += (double) x[(size_t) t * H + k] * fb(w[(size_t) (HV + h) * H + k]);
                    }
                    const double v = a + dt[h];
                    wg.push_back((v > 20 ? v : std::log1p(std::exp(v))) * sa[h]);
                    wb.push_back(1.0 / (1.0 + std::exp(-bs)));
                    gg.push_back(g[(size_t) t * HV + h]); bb.push_back(b[(size_t) t * HV + h]);
                    gg0.push_back(g0[(size_t) t * HV + h]); bb0.push_back(b0[(size_t) t * HV + h]);
                }
            std::printf("T = %d  new kernel:\n", Tc);
            report("  gdn_gating_proj g", gg, wg, 3e-4);
            report("  gdn_gating_proj beta", bb, wb, 3e-5);
            std::printf("T = %d  old bf16_rows_dot + gdn_gates:\n", Tc);
            report("  old g", gg0, wg, 3e-4);
            report("  old beta", bb0, wb, 3e-5);
            if (Tc == 2048) {   // microbench
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                const int R = 200;
                for (int pass = 0; pass < 2; ++pass) {
                    cudaEventRecord(e0, S);
                    for (int r = 0; r < R; ++r) {
                        if (pass == 0) {
                            basalt::kernels::bf16_rows_dot(dx, dw, dab, Tc, N, H, S);
                            basalt::kernels::gdn_gates(dab, ddt, dsa, dg0, db0, Tc, S);
                        } else basalt::kernels::gdn_gating_proj(dx, dw, ddt, dsa, dg, db, Tc, HV, H, S);
                    }
                    cudaEventRecord(e1, S);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    std::printf("  bench T=2048 %s: %.1f us per call\n", pass ? "gdn_gating_proj" : "bf16_rows_dot + gdn_gates", 1e3 * ms / R);
                }
            }
        }
    }
    {   // dyn_conv2: base + dynamic two-tap convolution along the block, 16-channel groups
        const int G = 16, groups = H / G, LD = 4 * groups;
        auto x = randn((size_t) T * H), dyn = randn((size_t) T * LD, 0.3f), base = randn(2 * (size_t) H, 0.5f);
        float *dx = up(x), *dd = up(dyn), *db = up(base), *dy = nullptr;
        cudaMalloc(&dy, (size_t) T * H * 4);
        basalt::kernels::dyn_conv2(dx, dd + 2 * groups, LD, db, dy, T, H, G, S);   // the second half, as `finish` reads
        auto y = down(dy, (size_t) T * H);
        std::vector<double> want(y.size());
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < H; ++c) {
                const float* dr = &dyn[(size_t) t * LD + 2 * groups];
                double a = ((double) base[c] + dr[c / G]) * x[(size_t) t * H + c];
                if (t > 0) a += ((double) base[H + c] + dr[groups + c / G]) * x[(size_t) (t - 1) * H + c];
                want[(size_t) t * H + c] = a;
            }
        report("dyn_conv2", y, want, 1e-5);
    }
    {   // dyn_conv2_add_norm_pack: bitwise vs dyn_conv2_add + rms_norm_rows + to_bf16 across segments, row0, and widths
        int bad = 0, cases = 0;
        for (const int Hc : {2048, 5120, 9216})
            for (const int ns : {1, 4, 8})
                for (const int Bc : {2, 8, 16})
                    for (const int r0 : {0, 1}) {
                        if (Hc > 2048 && (ns != 4 || Bc != 8)) continue;
                        const int Gc = 16, grp = Hc / Gc, LD = 4 * grp, Tc = ns * Bc, Tn = Tc - r0;
                        if (Tn <= 0) continue;
                        auto x = randn((size_t) Tc * Hc), d = randn((size_t) Tc * LD, 0.3f), b = randn(2 * (size_t) Hc, 0.5f);
                        auto r = randn((size_t) Tc * Hc), w = randn((size_t) Hc, 0.2f);
                        for (auto& v : w) v += 1.0f;
                        basalt::kernels::WindowSegs sg; sg.n = ns;
                        for (int i = 0; i <= ns; ++i) sg.row0[i] = i * Bc;
                        float *dx = up(x), *dd = up(d), *db = up(b), *dw = up(w), *dr0 = up(r), *dr1 = up(r), *dxn0 = nullptr, *dxn1 = nullptr;
                        uint16_t *do0 = nullptr, *do1 = nullptr;
                        cudaMalloc(&dxn0, (size_t) Tn * Hc * 4); cudaMalloc(&dxn1, (size_t) Tn * Hc * 4);
                        cudaMalloc(&do0, (size_t) Tn * Hc * 2);  cudaMalloc(&do1, (size_t) Tn * Hc * 2);
                        basalt::kernels::dyn_conv2_add(dx, dd + 2 * grp, LD, db, dr0, Tc, Hc, Gc, S, &sg);
                        basalt::kernels::rms_norm_rows(dr0 + (size_t) r0 * Hc, dw, dxn0, Tn, Hc, 1e-6f, S);
                        basalt::kernels::to_bf16(dxn0, do0, (int64_t) Tn * Hc, S);
                        basalt::kernels::dyn_conv2_add_norm_pack(dx, dd + 2 * grp, LD, db, dr1, dw, 1e-6f, do1, dxn1, Tc, Hc, Gc, r0, S, &sg);
                        auto hr0 = down(dr0, r.size()), hr1 = down(dr1, r.size());
                        auto hn0 = down(dxn0, (size_t) Tn * Hc), hn1 = down(dxn1, (size_t) Tn * Hc);
                        auto ho0 = down(do0, (size_t) Tn * Hc), ho1 = down(do1, (size_t) Tn * Hc);
                        const bool eq = std::memcmp(hr0.data(), hr1.data(), r.size() * 4) == 0 &&
                                        std::memcmp(hn0.data(), hn1.data(), hn0.size() * 4) == 0 &&
                                        std::memcmp(ho0.data(), ho1.data(), ho0.size() * 2) == 0;
                        if (!eq) { std::printf("FAIL dyn_conv2_add_norm_pack H=%d ns=%d B=%d r0=%d\n", Hc, ns, Bc, r0); ++bad; }
                        ++cases;
                        cudaFree(dx); cudaFree(dd); cudaFree(db); cudaFree(dw); cudaFree(dr0); cudaFree(dr1);
                        cudaFree(dxn0); cudaFree(dxn1); cudaFree(do0); cudaFree(do1);
                    }
        std::printf("dyn_conv2_add_norm_pack bitwise cases differing: %d of %d\n", bad, cases);
        if (bad) ++fails;
        for (const int Tc : {8, 320}) {   // microbench at solo (T=8) and batch (T=320) shapes
            const int Hc = 2048, Gc = 16, grp = Hc / Gc, LD = 4 * grp;
            auto x = randn((size_t) Tc * Hc), d = randn((size_t) Tc * LD, 0.3f), b = randn(2 * (size_t) Hc, 0.5f);
            auto r = randn((size_t) Tc * Hc), w = randn((size_t) Hc, 0.2f);
            float *dx = up(x), *dd = up(d), *db = up(b), *dw = up(w), *dr = up(r), *dxn = nullptr;
            uint16_t* do16 = nullptr;
            cudaMalloc(&dxn, (size_t) Tc * Hc * 4); cudaMalloc(&do16, (size_t) Tc * Hc * 2);
            basalt::kernels::WindowSegs sg; sg.n = 1; sg.row0[1] = Tc;
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = -5; i < 200; ++i) {
                    if (i == 0) cudaEventRecord(e0, S);
                    if (pass == 0) {
                        basalt::kernels::dyn_conv2_add(dx, dd + 2 * grp, LD, db, dr, Tc, Hc, Gc, S, &sg);
                        basalt::kernels::rms_norm_rows(dr, dw, dxn, Tc, Hc, 1e-6f, S);
                        basalt::kernels::to_bf16(dxn, do16, (int64_t) Tc * Hc, S);
                    } else {
                        basalt::kernels::dyn_conv2_add_norm_pack(dx, dd + 2 * grp, LD, db, dr, dw, 1e-6f, do16, dxn, Tc, Hc, Gc, 0, S, &sg);
                    }
                }
                cudaEventRecord(e1, S); cudaEventSynchronize(e1);
                float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  bench T=%d %s: %.2f us\n", Tc, pass ? "dyn_conv2_add_norm_pack" : "dyn_conv2_add+rms+bf16", 1e3 * ms / 200);
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            cudaFree(dx); cudaFree(dd); cudaFree(db); cudaFree(dw); cudaFree(dr); cudaFree(dxn); cudaFree(do16);
        }
    }
    {   // candidate_path against the same walk on the CPU
        const int V = 4096, R = 256, K = 64, P = 7;
        std::vector<uint16_t> pred((size_t) V * R), succ((size_t) V * R);
        for (auto& v : pred) v = bf(0.3f * nd(rng));
        for (auto& v : succ) v = bf(0.3f * nd(rng));
        auto h = randn((size_t) P * R, 0.3f);
        std::vector<float> lp((size_t) P * basalt::kernels::kLogprobStride, 0.f);
        for (int p = 0; p < P; ++p)
            for (int k = 0; k < K; ++k) {
                int32_t id = (int32_t) (rng() % V);
                std::memcpy(&lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], &id, 4);
                lp[(size_t) p * basalt::kernels::kLogprobStride + 3 + 2 * k] = -0.3f * k + 0.1f * nd(rng);
            }
        const int32_t anchor = 17;
        float *dlp = up(lp), *dh = up(h), *dconf = nullptr;
        uint16_t *dp = up(pred), *ds = up(succ);
        int32_t *da = up(std::vector<int32_t>{anchor}), *dids = nullptr;
        cudaMalloc(&dids, P * 4);
        cudaMalloc(&dconf, P * 4);
        basalt::kernels::candidate_path(dlp, basalt::kernels::kLogprobStride, K, dh, dp, ds, R, da, P, dids, dconf, {}, S);
        auto ids = down(dids, P);
        auto conf = down(dconf, P);
        int32_t prev = anchor;
        int differ = 0;
        std::vector<float> gc;
        std::vector<double> wc;
        for (int p = 0; p < P; ++p) {
            double best = -1e300, z = 0;
            int bk = 0;
            std::vector<double> sc(K);
            for (int k = 0; k < K; ++k) {
                int32_t c;
                std::memcpy(&c, &lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], 4);
                double d = 0;
                for (int r = 0; r < R; ++r) d += (double) fb(pred[(size_t) prev * R + r]) * h[(size_t) p * R + r] * fb(succ[(size_t) c * R + r]);
                sc[(size_t) k] = lp[(size_t) p * basalt::kernels::kLogprobStride + 3 + 2 * k] + d;
                if (sc[(size_t) k] > best) { best = sc[(size_t) k]; bk = k; }
            }
            for (double v : sc) z += std::exp(v - best);
            std::memcpy(&prev, &lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * bk], 4);
            differ += prev != ids[(size_t) p];
            prev = ids[(size_t) p];   // follow the GPU's path so one tie does not cascade
            gc.push_back(conf[(size_t) p]);
            wc.push_back(1.0 / z);
        }
        std::printf("candidate_path          picks differing from the CPU walk: %d of %d\n", differ, P);
        if (differ) ++fails;
        report("candidate_path conf", gc, wc, 1e-4);
        {   // has_tail_lse=true: conf reflects full-vocab tail mass; selector_ctx_sync mirror parity
            std::vector<float> lp_t = lp; std::vector<double> wct(P);
            for (int p = 0; p < P; ++p)
                lp_t[(size_t) p * basalt::kernels::kLogprobStride] = p == 0 ? 5.0f : (p == 1 ? -INFINITY : (p == 2 ? std::numeric_limits<float>::quiet_NaN() : 0.2f * p));
            float *dlpt = up(lp_t), *dct = nullptr; int32_t* dit = nullptr;
            cudaMalloc(&dct, P * 4); cudaMalloc(&dit, P * 4);
            basalt::kernels::candidate_path(dlpt, basalt::kernels::kLogprobStride, K, dh, dp, ds, R, da, P, dit, dct, {}, S, nullptr, nullptr, nullptr, {}, nullptr, true);
            auto ct = down(dct, P); auto idt = down(dit, P); int32_t pv = anchor;
            for (int p = 0; p < P; ++p) {
                double best = -1e300, z = 0; std::vector<double> sc(K);
                for (int k = 0; k < K; ++k) {
                    int32_t c; std::memcpy(&c, &lp_t[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], 4);
                    double d = 0;
                    for (int r = 0; r < R; ++r) d += (double) fb(pred[(size_t) pv * R + r]) * h[(size_t) p * R + r] * fb(succ[(size_t) c * R + r]);
                    sc[(size_t) k] = lp_t[(size_t) p * basalt::kernels::kLogprobStride + 3 + 2 * k] + d; best = std::max(best, sc[(size_t) k]);
                }
                for (double v : sc) z += std::exp(v - best);
                const float tl = lp_t[(size_t) p * basalt::kernels::kLogprobStride];
                const double ma = std::isfinite(tl) ? std::max(best, (double) tl) : best;
                wct[(size_t) p] = std::isfinite(tl) ? std::exp(best - ma) / (z * std::exp(best - ma) + std::exp((double) tl - ma)) : 1.0 / z;
                pv = idt[(size_t) p];
            }
            report("candidate_path tail", ct, wct, 1e-4);
            cudaFree(dlpt); cudaFree(dct); cudaFree(dit);
            const int n_base = 8, rsz = 4;
            std::vector<int32_t> ring = {11, 13, 15, 17}, st_tok = {11, 19, -1, -1}, col(V, -1); col[11] = n_base; col[19] = n_base + 1;
            int32_t *dr = up(ring), *dst = up(st_tok), *dcol = up(col); uint16_t *mp = nullptr, *ms = nullptr;
            cudaMalloc(&mp, (size_t) (n_base + rsz) * R * 2); cudaMalloc(&ms, (size_t) (n_base + rsz) * R * 2);
            cudaMemset(mp, 0xcd, (size_t) (n_base + rsz) * R * 2); cudaMemset(ms, 0xcd, (size_t) (n_base + rsz) * R * 2);
            cudaMemcpy(mp + (size_t) n_base * R, pred.data() + (size_t) 11 * R, R * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(ms + (size_t) n_base * R, succ.data() + (size_t) 11 * R, R * 2, cudaMemcpyHostToDevice);
            basalt::kernels::selector_ctx_sync(dr, 2, rsz, rsz, dst, n_base, R, mp, ms, dp, ds, dcol, S);
            auto hcol = down(dcol, V); auto hmp = down(mp, (size_t) (n_base + rsz) * R), hms = down(ms, (size_t) (n_base + rsz) * R);
            int sbad = (hcol[19] != -1);
            for (int i = 0; i < rsz; ++i)
                sbad += (hcol[ring[(size_t) i]] != n_base + i) || std::memcmp(&hmp[(size_t) (n_base + i) * R], &pred[(size_t) ring[(size_t) i] * R], R * 2) != 0 ||
                        std::memcmp(&hms[(size_t) (n_base + i) * R], &succ[(size_t) ring[(size_t) i] * R], R * 2) != 0;
            std::printf("selector_ctx_sync       mismatches: %d\n", sbad); if (sbad) ++fails;
            cudaFree(dr); cudaFree(dst); cudaFree(dcol); cudaFree(mp); cudaFree(ms);
        }
        // the walk over precomputed pair scores against the walk alone: ids, conf and the draw's q bit for bit, argmax
        // and sampled, at both candidate counts, with missing candidates and a row of none
        {
            float* dpairs = nullptr;
            cudaMalloc(&dpairs, basalt::kernels::candidate_path_pair_floats(P, K) * 4);
            int32_t* dq_ids = nullptr;
            float* dq_p = nullptr;
            cudaMalloc(&dq_ids, (size_t) P * K * 4);
            cudaMalloc(&dq_p, (size_t) P * K * 4);
            int bad = 0, cases = 0;
            for (int top : {K, 16})
                for (int holes = 0; holes < 2; ++holes)
                    for (float temp : {0.0f, 0.8f}) {
                        std::vector<float> lp2 = lp;
                        if (holes) {   // a few missing candidates, row 3 without any
                            const int32_t none = -1;
                            for (int p = 0; p < P; ++p)
                                for (int k = 0; k < top; ++k)
                                    if (p == 3 || (k * 7 + p) % 5 == 0)
                                        std::memcpy(&lp2[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], &none, 4);
                        }
                        float* dlp2 = up(lp2);
                        basalt::kernels::CandidateDraw dr;
                        dr.temperature = temp;
                        dr.seed = 1234;
                        dr.pos0 = 99;
                        dr.q_ids = dq_ids;
                        dr.q_p = dq_p;
                        std::vector<int32_t> ri[2], rq[2];
                        std::vector<float> rc[2], rp[2];
                        for (int f = 0; f < 2; ++f) {
                            cudaMemset(dids, 0xff, P * 4);
                            cudaMemset(dconf, 0xff, P * 4);
                            cudaMemset(dq_ids, 0xff, (size_t) P * K * 4);
                            cudaMemset(dq_p, 0xff, (size_t) P * K * 4);
                            basalt::kernels::candidate_path(dlp2, basalt::kernels::kLogprobStride, top, dh, dp, ds, R, da, P,
                                                            dids, dconf, dr, S, nullptr, nullptr, f ? dpairs : nullptr);
                            ri[f] = down(dids, P);
                            rc[f] = down(dconf, P);
                            rq[f] = down(dq_ids, (size_t) P * top);
                            rp[f] = down(dq_p, (size_t) P * top);
                        }
                        const bool d = ri[0] != ri[1] || std::memcmp(rc[0].data(), rc[1].data(), P * 4) != 0 ||
                                       rq[0] != rq[1] || std::memcmp(rp[0].data(), rp[1].data(), rp[0].size() * 4) != 0;
                        if (d) std::printf("candidate_path pairs    top %d holes %d temperature %.1f: FAIL\n", top, holes, temp);
                        bad += d;
                        ++cases;
                        cudaFree(dlp2);
                    }
            std::printf("candidate_path pairs    cases differing from the walk alone: %d of %d\n", bad, cases);
            if (bad) ++fails;
            {   // more positions than a grid's height: with a pair buffer it takes the walk alone, the same picks
                const int LP = 65536, LT = 1, LR = 32;
                std::vector<float> lpl((size_t) LP * basalt::kernels::kLogprobStride, 0.f);
                for (int p = 0; p < LP; ++p) {
                    const int32_t id = (int32_t) (rng() % V);
                    std::memcpy(&lpl[(size_t) p * basalt::kernels::kLogprobStride + 2], &id, 4);
                    lpl[(size_t) p * basalt::kernels::kLogprobStride + 3] = 0.1f * nd(rng);
                }
                auto hl = randn((size_t) LP * LR, 0.3f);
                float *dlpl = up(lpl), *dhl = up(hl), *dcl = nullptr, *dpl = nullptr;
                int32_t* dil = nullptr;
                cudaMalloc(&dcl, (size_t) LP * 4);
                cudaMalloc(&dil, (size_t) LP * 4);
                cudaMalloc(&dpl, basalt::kernels::candidate_path_pair_floats(LP, LT) * 4);
                std::vector<int32_t> li[2];
                for (int f = 0; f < 2; ++f) {
                    cudaMemset(dil, 0xff, (size_t) LP * 4);
                    basalt::kernels::candidate_path(dlpl, basalt::kernels::kLogprobStride, LT, dhl, dp, ds, LR, da, LP, dil,
                                                    dcl, {}, S, nullptr, nullptr, f ? dpl : nullptr);
                    li[f] = down(dil, LP);
                }
                const bool d = cudaGetLastError() != cudaSuccess || li[0] != li[1];
                std::printf("candidate_path pairs    %d positions (past the grid height): %s\n", LP, d ? "FAIL" : "same picks");
                if (d) ++fails;
                cudaFree(dlpl);
                cudaFree(dhl);
                cudaFree(dcl);
                cudaFree(dil);
                cudaFree(dpl);
            }
            cudaFree(dq_ids);
            cudaFree(dq_p);
            cudaFree(dpairs);
        }
        {   // shortlisted codebooks (SelectorRows): the listed tokens' rows on the device, the whole tables in mapped host
            // memory for the others (a third of the vocabulary here, among the candidates and as the anchor).  Ids, conf and
            // the draw's q bit for bit as the whole tables, through the walk alone, the pairs and the slots launch
            std::vector<int32_t> listed, col((size_t) V, -1);
            for (int v = 0; v < V; ++v)
                if (v % 3 != 1) listed.push_back(v);
            std::vector<uint16_t> lpred(listed.size() * R), lsucc(listed.size() * R);
            for (size_t i = 0; i < listed.size(); ++i) {
                col[(size_t) listed[i]] = (int32_t) i;
                std::memcpy(&lpred[i * R], &pred[(size_t) listed[i] * R], (size_t) R * 2);
                std::memcpy(&lsucc[i * R], &succ[(size_t) listed[i] * R], (size_t) R * 2);
            }
            uint16_t *hpa = nullptr, *hsa = nullptr, *vpa = nullptr, *vsa = nullptr;
            cudaHostAlloc((void**) &hpa, pred.size() * 2, cudaHostAllocMapped);
            cudaHostAlloc((void**) &hsa, succ.size() * 2, cudaHostAllocMapped);
            std::memcpy(hpa, pred.data(), pred.size() * 2);
            std::memcpy(hsa, succ.data(), succ.size() * 2);
            cudaHostGetDevicePointer((void**) &vpa, hpa, 0);
            cudaHostGetDevicePointer((void**) &vsa, hsa, 0);
            uint16_t *dlpred = up(lpred), *dlsucc = up(lsucc);
            int32_t* dcol = up(col);
            const basalt::kernels::SelectorRows sel{dcol, vpa, vsa};
            float* dpairs = nullptr;
            cudaMalloc(&dpairs, basalt::kernels::candidate_path_pair_floats(P, K) * 4);
            int32_t *dq_ids = nullptr, *dan = up(std::vector<int32_t>{17, 16}), *dsi = nullptr;   // a listed and an unlisted anchor
            float *dq_p = nullptr, *dsc = nullptr;
            cudaMalloc(&dq_ids, (size_t) P * K * 4);
            cudaMalloc(&dq_p, (size_t) P * K * 4);
            cudaMalloc(&dsi, (size_t) 2 * P * 4);
            cudaMalloc(&dsc, (size_t) 2 * P * 4);
            int unlisted = 0;
            for (int p = 0; p < P; ++p)
                for (int k = 0; k < K; ++k) {
                    int32_t c;
                    std::memcpy(&c, &lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], 4);
                    unlisted += col[(size_t) c] < 0;
                }
            int bad = 0, cases = 0;
            for (int a = 0; a < 2; ++a)
                for (int top : {K, 16})
                    for (float temp : {0.0f, 0.8f})
                        for (int f = 0; f < 2; ++f) {
                            basalt::kernels::CandidateDraw dr;
                            dr.temperature = temp;
                            dr.seed = 77;
                            dr.pos0 = 5;
                            dr.q_ids = dq_ids;
                            dr.q_p = dq_p;
                            std::vector<int32_t> ri[2], rq[2];
                            std::vector<float> rc[2], rp[2];
                            for (int sl = 0; sl < 2; ++sl) {
                                cudaMemset(dids, 0xff, P * 4);
                                cudaMemset(dconf, 0xff, P * 4);
                                cudaMemset(dq_ids, 0xff, (size_t) P * K * 4);
                                cudaMemset(dq_p, 0xff, (size_t) P * K * 4);
                                basalt::kernels::candidate_path(dlp, basalt::kernels::kLogprobStride, top, dh, sl ? dlpred : dp,
                                                                sl ? dlsucc : ds, R, dan + a, P, dids, dconf, dr, S, nullptr,
                                                                nullptr, f ? dpairs : nullptr,
                                                                sl ? sel : basalt::kernels::SelectorRows{});
                                ri[sl] = down(dids, P);
                                rc[sl] = down(dconf, P);
                                rq[sl] = down(dq_ids, (size_t) P * top);
                                rp[sl] = down(dq_p, (size_t) P * top);
                            }
                            const bool d = cudaGetLastError() != cudaSuccess || ri[0] != ri[1] ||
                                           std::memcmp(rc[0].data(), rc[1].data(), P * 4) != 0 || rq[0] != rq[1] ||
                                           std::memcmp(rp[0].data(), rp[1].data(), rp[0].size() * 4) != 0;
                            if (d)
                                std::printf("candidate_path shortlist anchor %d top %d temperature %.1f %s: FAIL\n", a ? 16 : 17,
                                            top, temp, f ? "pairs" : "walk");
                            bad += d;
                            ++cases;
                        }
            {   // the slots launch: both anchors at once
                std::vector<int32_t> si[2];
                std::vector<float> sc[2];
                for (int sl = 0; sl < 2; ++sl) {
                    cudaMemset(dsi, 0xff, (size_t) 2 * P * 4);
                    cudaMemset(dsc, 0xff, (size_t) 2 * P * 4);
                    basalt::kernels::candidate_path_slots(dlp, basalt::kernels::kLogprobStride, K, dh, sl ? dlpred : dp,
                                                          sl ? dlsucc : ds, R, dan, P, dsi, dsc, 2, 0, 0, 1, P, S,
                                                          sl ? sel : basalt::kernels::SelectorRows{});
                    si[sl] = down(dsi, (size_t) 2 * P);
                    sc[sl] = down(dsc, (size_t) 2 * P);
                }
                const bool d = cudaGetLastError() != cudaSuccess || si[0] != si[1] ||
                               std::memcmp(sc[0].data(), sc[1].data(), sc[0].size() * 4) != 0;
                if (d) std::printf("candidate_path_slots shortlist: FAIL\n");
                bad += d;
                ++cases;
            }
            std::printf("candidate_path shortlist cases differing from the whole tables: %d of %d (%d of %d candidates "
                        "unlisted)\n", bad, cases, unlisted, P * K);
            if (bad || unlisted == 0 || unlisted == P * K) ++fails;
            cudaFree(dlpred);
            cudaFree(dlsucc);
            cudaFree(dcol);
            cudaFree(dpairs);
            cudaFree(dq_ids);
            cudaFree(dq_p);
            cudaFree(dan); cudaFree(dsi); cudaFree(dsc);
            cudaFreeHost(hpa); cudaFreeHost(hsa);
        }
        {   // microbench at the DFlash 2 selector's shape: a full-vocabulary codebook, 16 candidates, 7 positions; 64
            // candidate sets in turn, so most codebook rows come from DRAM
            const int BV = 248320, BK = 16, NS = 64;
            uint16_t *bp = nullptr, *bs = nullptr;
            float *blp = nullptr, *bpairs = nullptr;
            cudaMalloc(&bp, (size_t) BV * R * 2); cudaMalloc(&bs, (size_t) BV * R * 2);
            cudaMemset(bp, 0x3c, (size_t) BV * R * 2); cudaMemset(bs, 0x3c, (size_t) BV * R * 2);
            std::vector<float> lps((size_t) NS * P * basalt::kernels::kLogprobStride, 0.f);
            for (int q = 0; q < NS * P; ++q)
                for (int k = 0; k < BK; ++k) {
                    const int32_t id = (int32_t) (rng() % BV);
                    std::memcpy(&lps[(size_t) q * basalt::kernels::kLogprobStride + 2 + 2 * k], &id, 4);
                    lps[(size_t) q * basalt::kernels::kLogprobStride + 3 + 2 * k] = -0.3f * k + 0.1f * nd(rng);
                }
            blp = up(lps);
            cudaMalloc(&bpairs, basalt::kernels::candidate_path_pair_floats(P, BK) * 4);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            for (int f = 0; f < 2; ++f) {
                const int iters = 640;
                for (int it = -NS; it < iters; ++it) {
                    if (it == 0) cudaEventRecord(e0, S);
                    basalt::kernels::candidate_path(blp + (size_t) ((it + NS) % NS) * P * basalt::kernels::kLogprobStride,
                                                    basalt::kernels::kLogprobStride, BK, dh, bp, bs, R, da, P, dids, dconf, {},
                                                    S, nullptr, nullptr, f ? bpairs : nullptr);
                }
                cudaEventRecord(e1, S);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  bench candidate_path K=%d R=%d P=%d vocab %d %s: %.2f us per call\n", BK, R, P, BV,
                            f ? "pairs + walk" : "walk alone", 1e3 * ms / iters);
            }
            {   // the shortlist at that shape: a sixth of the vocabulary listed, the candidates listed and every eighth
                // set's anchor not (its predecessor rows from mapped host memory)
                std::vector<int32_t> col((size_t) BV, -1);
                int64_t nl = 0;
                for (int v = 0; v < BV; v += 6) col[(size_t) v] = (int32_t) nl++;
                for (int q = 0; q < NS * P; ++q)
                    for (int k = 0; k < BK; ++k) {
                        const int32_t id = (int32_t) (rng() % (BV / 6)) * 6;
                        std::memcpy(&lps[(size_t) q * basalt::kernels::kLogprobStride + 2 + 2 * k], &id, 4);
                    }
                cudaMemcpy(blp, lps.data(), lps.size() * 4, cudaMemcpyHostToDevice);
                uint16_t *lp_ = nullptr, *ls_ = nullptr, *hpa = nullptr, *hsa = nullptr, *vpa = nullptr, *vsa = nullptr;
                cudaMalloc(&lp_, (size_t) nl * R * 2);
                cudaMalloc(&ls_, (size_t) nl * R * 2);
                cudaMemset(lp_, 0x3c, (size_t) nl * R * 2);
                cudaMemset(ls_, 0x3c, (size_t) nl * R * 2);
                cudaHostAlloc((void**) &hpa, (size_t) BV * R * 2, cudaHostAllocMapped);
                cudaHostAlloc((void**) &hsa, (size_t) BV * R * 2, cudaHostAllocMapped);
                std::memset(hpa, 0x3c, (size_t) BV * R * 2);
                std::memset(hsa, 0x3c, (size_t) BV * R * 2);
                cudaHostGetDevicePointer((void**) &vpa, hpa, 0);
                cudaHostGetDevicePointer((void**) &vsa, hsa, 0);
                int32_t *dcol = up(col), *anc = nullptr;
                std::vector<int32_t> av(NS);
                for (int q = 0; q < NS; ++q) av[(size_t) q] = q % 8 == 0 ? 6 * (int32_t) (rng() % (BV / 6)) + 1 : 6 * q;
                anc = up(av);
                const basalt::kernels::SelectorRows sel{dcol, vpa, vsa};
                for (int c = 0; c < 4; ++c) {   // the whole tables, then the shortlist; the walk alone, then the pairs
                    const int iters = 640;
                    const bool sl = c >= 2, f = c % 2;
                    for (int it = -NS; it < iters; ++it) {
                        if (it == 0) cudaEventRecord(e0, S);
                        const int q = (it + NS) % NS;
                        basalt::kernels::candidate_path(blp + (size_t) q * P * basalt::kernels::kLogprobStride,
                                                        basalt::kernels::kLogprobStride, BK, dh, sl ? lp_ : bp, sl ? ls_ : bs, R,
                                                        anc + q, P, dids, dconf, {}, S, nullptr, nullptr, f ? bpairs : nullptr,
                                                        sl ? sel : basalt::kernels::SelectorRows{});
                    }
                    cudaEventRecord(e1, S);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    std::printf("  bench candidate_path listed candidates, an eighth of the anchors unlisted, %s %s: %.2f us "
                                "per call\n", sl ? "shortlist" : "whole tables", f ? "pairs + walk" : "walk alone",
                                1e3 * ms / iters);
                }
                cudaFree(lp_); cudaFree(ls_); cudaFree(dcol); cudaFree(anc);
                cudaFreeHost(hpa); cudaFreeHost(hsa);
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            cudaFree(bp); cudaFree(bs); cudaFree(blp); cudaFree(bpairs);
        }
        // Best-first tree versus a double-precision CPU queue, including parent/depth/visibility metadata.
        using basalt::kernels::DraftTree;
        DraftTree* dtree = nullptr;
        cudaMalloc(&dtree, sizeof(DraftTree));
        basalt::kernels::candidate_tree(dlp, basalt::kernels::kLogprobStride, K, dh, dp, ds, R, da, P, 32, dtree, S);
        const auto tree = down(dtree, 1)[0];
        struct Edge { double score; int parent, token; };
        std::vector<Edge> queue;
        std::vector<int> tokens{anchor}, parents{-1}, depths{0};
        std::vector<uint32_t> masks{1};
        auto expand = [&](int parent, double base) {
            const int p = depths[parent];
            if (p >= P) return;
            std::vector<double> scores(K);
            double mx = -INFINITY;
            for (int k = 0; k < K; ++k) {
                int32_t token;
                std::memcpy(&token, &lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], 4);
                double dot = 0;
                for (int r = 0; r < R; ++r)
                    dot += (double) fb(pred[(size_t) tokens[parent] * R + r]) * h[(size_t) p * R + r] * fb(succ[(size_t) token * R + r]);
                scores[k] = dot + lp[(size_t) p * basalt::kernels::kLogprobStride + 3 + 2 * k];
                mx = std::max(mx, scores[k]);
            }
            double sum = 0;
            for (double score : scores) sum += std::exp(score - mx);
            const double lse = mx + std::log(sum);
            for (int k = 0; k < K; ++k) {
                int32_t token;
                std::memcpy(&token, &lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], 4);
                queue.push_back({base + scores[k] - lse, parent, token});
            }
        };
        expand(0, 0);
        for (int i = 1; i < 32; ++i) {
            const auto best = std::max_element(queue.begin(), queue.end(), [](const Edge& a, const Edge& b) { return a.score < b.score; });
            const Edge edge = *best;
            queue.erase(best);
            tokens.push_back(edge.token);
            parents.push_back(edge.parent);
            depths.push_back(depths[edge.parent] + 1);
            masks.push_back(masks[edge.parent] | (1u << i));
            expand(i, edge.score);
        }
        int tree_diff = tree.n_nodes != 32;
        for (int i = 0; i < 32; ++i)
            tree_diff += tree.tokens[i] != tokens[i] || tree.parent[i] != parents[i] || tree.depth[i] != depths[i] || tree.mask[i] != masks[i];
        std::printf("candidate_tree          nodes differing from CPU best-first: %d\n", tree_diff);
        if (tree_diff) ++fails;
        cudaEvent_t begin, end;
        cudaEventCreate(&begin); cudaEventCreate(&end);
        for (int nodes : {16, 32}) {
            cudaEventRecord(begin, S);
            for (int repeat = 0; repeat < 100; ++repeat)
                basalt::kernels::candidate_tree(dlp, basalt::kernels::kLogprobStride, K, dh, dp, ds, R, da, P, nodes, dtree, S);
            cudaEventRecord(end, S);
            cudaEventSynchronize(end);
            float ms;
            cudaEventElapsedTime(&ms, begin, end);
            int expanded = 0;
            for (int i = 0; i + 1 < nodes; ++i) expanded += depths[i] < P;
            std::printf("  bench candidate_tree nodes=%d K=64 R=256 cache-warm: %.1f us, %.1f effective GB/s\n",
                        nodes, ms * 10.0, expanded * R * (6.0 + 2.0 * K) / (ms * 10.0) / 1e3);
        }
        cudaEventDestroy(begin); cudaEventDestroy(end);
        std::fill(lp.begin(), lp.end(), 0.0f);
        for (int p = 0; p < P; ++p)
            for (int k = 0; k < K; ++k)
                std::memcpy(&lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], &k, sizeof(k));
        cudaMemcpyAsync(dlp, lp.data(), lp.size() * sizeof(float), cudaMemcpyHostToDevice, S);
        cudaMemsetAsync(dh, 0, h.size() * sizeof(float), S);
        basalt::kernels::candidate_tree(dlp, basalt::kernels::kLogprobStride, K, dh, dp, ds, R, da, P, 32, dtree, S);
        const auto tied = down(dtree, 1)[0];
        int tie_diff = tied.n_nodes != 32;
        for (int i = 1; i < 32; ++i)
            tie_diff += tied.tokens[i] != i - 1 || tied.parent[i] != 0 || tied.depth[i] != 1 || tied.mask[i] != (1u | (1u << i));
        std::printf("candidate_tree          stable tied frontier differences: %d\n", tie_diff);
        if (tie_diff) ++fails;
        // the tree from every pair's dots at once (the pairs scratch) against the tree alone, bit for bit: the tied rows
        // above, then random rows at several candidate counts, depths, node counts and depth scales, with missing
        // candidates and a missing anchor
        {
            const auto same_tree = [&](int top, int depth, int nodes, const float* us, const float* cs, const int32_t* anc) {
                float* dpairs = nullptr;
                cudaMalloc(&dpairs, basalt::kernels::candidate_path_pair_floats(depth, top) * 4);
                DraftTree t[2];
                for (int f = 0; f < 2; ++f) {
                    cudaMemset(dtree, 0xff, sizeof(DraftTree));
                    basalt::kernels::candidate_tree(dlp, basalt::kernels::kLogprobStride, top, dh, dp, ds, R, anc, depth, nodes,
                                                    dtree, S, us, cs, f ? dpairs : nullptr);
                    t[f] = down(dtree, 1)[0];
                }
                cudaFree(dpairs);
                return std::memcmp(&t[0], &t[1], sizeof(DraftTree)) == 0;
            };
            int bad = !same_tree(K, P, 32, nullptr, nullptr, da), cases = 1;
            // A tie across the warp boundary: candidate 31 in lane 31 beats candidate 32 in lane 0.
            const int32_t missing = -1;
            for (int k = 0; k < 31; ++k) std::memcpy(&lp[2 + 2 * k], &missing, sizeof(missing));
            cudaMemcpyAsync(dlp, lp.data(), lp.size() * sizeof(float), cudaMemcpyHostToDevice, S);
            bad += !same_tree(33, 1, 5, nullptr, nullptr, da);
            ++cases;
            int32_t* dnone = up(std::vector<int32_t>{-1});
            // Cover both the short block and the full 15 positions of a Glimmer tree.
            constexpr int tree_depth = 15;
            lp.resize((size_t) tree_depth * basalt::kernels::kLogprobStride);
            h.resize((size_t) tree_depth * R);
            cudaFree(dlp);
            cudaFree(dh);
            dlp = up(lp);
            dh = up(h);
            for (int top : {8, 16, 64})
                for (int holes = 0; holes < 2; ++holes) {
                    for (int p = 0; p < tree_depth; ++p)
                        for (int k = 0; k < K; ++k) {
                            int32_t id = holes && (p == 2 || (k * 7 + p) % 5 == 0) ? -1 : (int32_t) (rng() % V);
                            std::memcpy(&lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], &id, 4);
                            lp[(size_t) p * basalt::kernels::kLogprobStride + 3 + 2 * k] = -0.3f * k + 0.1f * nd(rng);
                        }
                    if (holes) lp[(size_t) 1 * basalt::kernels::kLogprobStride + 3] = lp[(size_t) 1 * basalt::kernels::kLogprobStride + 5];
                    cudaMemcpyAsync(dlp, lp.data(), lp.size() * sizeof(float), cudaMemcpyHostToDevice, S);
                    auto hr = randn(h.size(), 0.3f);
                    cudaMemcpyAsync(dh, hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice, S);
                    std::vector<float> u(tree_depth), c(tree_depth);
                    for (int p = 0; p < tree_depth; ++p) u[p] = 0.5f + 0.25f * p, c[p] = 1.5f - 0.125f * p;
                    float *du = up(u), *dc = up(c);
                    for (int depth : {1, 3, P, tree_depth})
                        for (int nodes : {2, 5, 16, 32})
                            for (int sc = 0; sc < 2; ++sc)
                                for (int an = 0; an < 2; ++an) {
                                    const bool d = !same_tree(top, depth, nodes, sc ? du : nullptr, sc ? dc : nullptr, an ? dnone : da);
                                    if (d) std::printf("candidate_tree pairs    top %d holes %d depth %d nodes %d scales %d anchor %d: FAIL\n",
                                                       top, holes, depth, nodes, sc, an ? -1 : anchor);
                                    bad += d;
                                    ++cases;
                                }
                    cudaFree(du);
                    cudaFree(dc);
                }
            cudaFree(dnone);
            std::printf("candidate_tree pairs    trees differing from the tree alone: %d of %d\n", bad, cases);
            if (bad) ++fails;
            cudaEvent_t b0, b1;
            cudaEventCreate(&b0); cudaEventCreate(&b1);
            float* bpairs = nullptr;
            cudaMalloc(&bpairs, basalt::kernels::candidate_path_pair_floats(P, K) * 4);
            for (int top : {16, 64})
                for (int nodes : {16, 32})
                    for (int f = 0; f < 2; ++f) {
                        cudaEventRecord(b0, S);
                        for (int repeat = 0; repeat < 100; ++repeat)
                            basalt::kernels::candidate_tree(dlp, basalt::kernels::kLogprobStride, top, dh, dp, ds, R, da, P, nodes,
                                                            dtree, S, nullptr, nullptr, f ? bpairs : nullptr);
                        cudaEventRecord(b1, S);
                        cudaEventSynchronize(b1);
                        float ms;
                        cudaEventElapsedTime(&ms, b0, b1);
                        std::printf("  bench candidate_tree top %d nodes %d %s: %.1f us\n", top, nodes, f ? "pairs" : "alone", ms * 10.0);
                    }
            cudaFree(bpairs);
            cudaEventDestroy(b0); cudaEventDestroy(b1);
        }
        cudaFree(dtree); cudaFree(dlp); cudaFree(dh);
    }
    // gqa_window_attn: the DFlash 2 drafter's shape (8 non-causal rows over a 2048-cell window, each row its own), then
    // Inkling 2's DSpark (24 query heads, every row of the block in the anchor's 1,024-position window); both caches wrap
    struct WinCase {
        const char* name;
        int NH, W, CAP;
        int64_t pos;
        bool block;
    };
    for (const WinCase& wc : {WinCase{"gqa_window_attn", 32, 2048, 2048 + 256, 5000, false},
                              WinCase{"gqa_window_attn block", 24, 1025, 1088, 3000, true}}) {
        const int NH = wc.NH, NKV = 8, HD = 128, W = wc.W, CAP = wc.CAP, B = 8;
        const int64_t pos = wc.pos;
        std::vector<uint16_t> kc((size_t) CAP * NKV * HD), vc(kc.size());
        for (auto& v : kc) v = basalt::kernels::f16_from_f32(nd(rng));
        for (auto& v : vc) v = basalt::kernels::f16_from_f32(nd(rng));
        auto q = randn((size_t) B * NH * HD);
        float* dq = up(q);
        uint16_t *dk = up(kc), *dv = up(vc);
        float *dout = nullptr, *dscr = nullptr;
        cudaMalloc(&dout, (size_t) B * NH * HD * 4);
        cudaMalloc(&dscr, basalt::kernels::gqa_decode_scratch_floats(CAP, B, NH, HD) * 4);
        basalt::kernels::gqa_window_attn(dq, dk, dv, NH, NKV, HD, pos, B, pos + B, W, CAP, dscr, CAP, dout, S, wc.block);
        auto out = down(dout, (size_t) B * NH * HD);
        std::vector<double> want(out.size());
        for (int t = 0; t < B; ++t)
            for (int h = 0; h < NH; ++h) {
                const int kvh = h / (NH / NKV);
                const int64_t lo = pos + (wc.block ? 0 : t) - W + 1, hi = pos + B;
                std::vector<double> s;
                double mx = -1e300;
                for (int64_t p = lo; p < hi; ++p) {
                    double d = 0;
                    for (int i = 0; i < HD; ++i)
                        d += (double) q[((size_t) t * NH + h) * HD + i] * basalt::kernels::f32_from_f16(kc[(((size_t) (p % CAP)) * NKV + kvh) * HD + i]);
                    s.push_back(d / std::sqrt((double) HD));
                    mx = std::max(mx, s.back());
                }
                double l = 0;
                for (auto& v : s) { v = std::exp(v - mx); l += v; }
                for (int i = 0; i < HD; ++i) {
                    double a = 0;
                    for (size_t j = 0; j < s.size(); ++j)
                        a += s[j] * basalt::kernels::f32_from_f16(vc[(((size_t) ((lo + (int64_t) j) % CAP)) * NKV + kvh) * HD + i]);
                    want[((size_t) t * NH + h) * HD + i] = a / l;
                }
            }
        report(wc.name, out, want, 2e-4);
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dscr);
    }
    {   // f32_rows_dot: K % 32 != 0 fallback (K = 48, K % 16 == 0) and T = 1023, 1024, 3072 dispatch boundaries
        for (const int TR : {65, 1024}) {
            const int NR = 67, KR = 48;
            auto x = randn((size_t) TR * KR), w = randn((size_t) NR * KR, 0.2f);
            float *dx = up(x), *dw = up(w), *dy = nullptr;
            cudaMalloc(&dy, (size_t) TR * NR * 4);
            basalt::kernels::f32_rows_dot(dx, dw, dy, TR, NR, KR, S);
            auto y = down(dy, (size_t) TR * NR);
            std::vector<double> want(y.size());
            for (int r = 0; r < TR; ++r)
                for (int n = 0; n < NR; ++n) {
                    double acc = 0;
                    for (int k = 0; k < KR; ++k) acc += (double) x[(size_t) r * KR + k] * w[(size_t) n * KR + k];
                    want[(size_t) r * NR + n] = acc;
                }
            report(TR == 65 ? "f32_rows_dot K=48" : "f32_rows_dot K=48 1K", y, want, 1e-4);
            cudaFree(dx); cudaFree(dw); cudaFree(dy);
        }
        {
            const int TMAX = 3072, NR = 130, KR = 64;
            auto x = randn((size_t) TMAX * KR), w = randn((size_t) NR * KR, 0.2f);
            float *dx = up(x), *dw = up(w), *dy_1023 = nullptr, *dy_1024 = nullptr, *dy_3072 = nullptr;
            cudaMalloc(&dy_1023, (size_t) 1023 * NR * 4); cudaMalloc(&dy_1024, (size_t) 1024 * NR * 4); cudaMalloc(&dy_3072, (size_t) TMAX * NR * 4);
            basalt::kernels::f32_rows_dot(dx, dw, dy_1023, 1023, NR, KR, S);
            basalt::kernels::f32_rows_dot(dx, dw, dy_1024, 1024, NR, KR, S);
            basalt::kernels::f32_rows_dot(dx, dw, dy_3072, TMAX, NR, KR, S);
            auto y1023 = down(dy_1023, (size_t) 1023 * NR), y1024 = down(dy_1024, (size_t) 1024 * NR), y3072 = down(dy_3072, (size_t) TMAX * NR);
            auto cpu_check = [&](const char* label, const std::vector<float>& yv, const std::vector<int>& rows) {
                std::vector<double> want; std::vector<float> got;
                for (const int r : rows)
                    for (int n = 0; n < NR; ++n) {
                        double acc = 0;
                        for (int k = 0; k < KR; ++k) acc += (double) x[(size_t) r * KR + k] * w[(size_t) n * KR + k];
                        want.push_back(acc); got.push_back(yv[(size_t) r * NR + n]);
                    }
                report(label, got, want, 1e-4);
            };
            cpu_check("f32_rows_dot T=1023", y1023, {0, 15, 16, 1008, 1022});
            cpu_check("f32_rows_dot T=1024", y1024, {0, 31, 32, 992, 1022, 1023});
            cpu_check("f32_rows_dot T=3072", y3072, {0, 47, 48, 1022, 1023, 1024, 3024, 3071});
            const bool bit_1023 = std::memcmp(y1023.data(), y3072.data(), y1023.size() * 4) == 0;
            const bool bit_1024 = std::memcmp(y1024.data(), y3072.data(), y1024.size() * 4) == 0;
            std::printf("f32_rows_dot tiles    T=1023/1024/3072 %s\n", (bit_1023 && bit_1024) ? "bitwise" : "FAIL");
            if (!(bit_1023 && bit_1024)) ++fails;
            cudaFree(dx); cudaFree(dw); cudaFree(dy_1023); cudaFree(dy_1024); cudaFree(dy_3072);
        }
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
