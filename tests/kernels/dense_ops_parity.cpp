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
#include <random>
#include <tuple>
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

#include "dense_ops_parity_candidate_paths.inc"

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
    struct ConvShape { int group, cols, rows; };
    for (const auto [group, cols, rows] : {ConvShape{7, 546, T}, ConvShape{16, 6656, T}, ConvShape{16, 16, 65539}}) {
        // Padded controls, partial blocks and a segment boundary after grid.y wraps.
        const int groups = cols / group, ld = 2 * groups + 3;
        const size_t n = (size_t) rows * cols;
        auto x = randn(n), dyn = randn(rows * ld), base = randn(2 * cols);
        auto *dx = up(x), *dd = up(dyn), *db = up(base), *dy = up(x), *da = up(x);
        auto* dz = up(std::vector<uint16_t>(n));
        basalt::kernels::WindowSegs segs{};
        segs.n = 3;
        segs.row0[1] = 1;
        segs.row0[2] = rows > 65535 ? 65536 : 5;
        segs.row0[3] = rows;
        basalt::kernels::dyn_conv2(dx, dd, ld, db, dy, rows, cols, group, S, &segs);
        basalt::kernels::dyn_conv2_add(dx, dd, ld, db, da, rows, cols, group, S, &segs);
        basalt::kernels::dyn_conv2_bf16(dx, dd, ld, db, dz, rows, cols, group, S, &segs);
        auto y = down(dy, n), a = down(da, n);
        auto z = down(dz, n);
        for (int j = 0; j < segs.n; ++j) {
            const int t = segs.row0[j], len = segs.row0[j + 1] - t;
            const int i = t * cols;
            basalt::kernels::dyn_conv2(dx + i, dd + t * ld, ld, db, dy + i, len, cols, group, S);
        }
        if (down(dy, n) != y) ++fails;
        std::vector<double> want(n);
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < cols; ++c) {
                const int i = t * cols + c, j = t * ld + c / group;
                double v = ((double) base[c] + dyn[j]) * x[i];
                if (t != 0 && t != 1 && t != segs.row0[2]) v += ((double) base[c + cols] + dyn[j + groups]) * x[i - cols];
                want[i] = v;
                if (z[i] != bf(y[i]) || a[i] != x[i] + y[i]) ++fails;
            }
        }
        report("dyn_conv2 segments", y, want, 1e-5);
        cudaFree(dx);
        cudaFree(dd);
        cudaFree(db);
        cudaFree(dy);
        cudaFree(da);
        cudaFree(dz);
    }
    check_candidate_paths();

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
        cudaFree(dq);
        cudaFree(dk);
        cudaFree(dv);
        cudaFree(dout);
        cudaFree(dscr);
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
            cudaFree(dx);
            cudaFree(dw);
            cudaFree(dy);
        }
        // Exercise the last partial row and output tiles at the router's full reduction width.
        for (const int TMAX : {3072, 3073}) {
            const int NR = TMAX == 3072 ? 130 : 385, KR = TMAX == 3072 ? 64 : 5120;
            auto x = randn((size_t) TMAX * KR), w = randn((size_t) NR * KR, KR == 64 ? 0.2f : 0.005f);
            float *dx = up(x), *dw = up(w), *dy_1023 = nullptr, *dy_1024 = nullptr, *dy_long = nullptr;
            cudaMalloc(&dy_1023, (size_t) 1023 * NR * 4);
            cudaMalloc(&dy_1024, (size_t) 1024 * NR * 4);
            cudaMalloc(&dy_long, (size_t) TMAX * NR * 4);
            basalt::kernels::f32_rows_dot(dx, dw, dy_1023, 1023, NR, KR, S);
            basalt::kernels::f32_rows_dot(dx, dw, dy_1024, 1024, NR, KR, S);
            basalt::kernels::f32_rows_dot(dx, dw, dy_long, TMAX, NR, KR, S);
            auto y1023 = down(dy_1023, (size_t) 1023 * NR);
            auto y1024 = down(dy_1024, (size_t) 1024 * NR);
            auto y_long = down(dy_long, (size_t) TMAX * NR);
            auto cpu_check = [&](const char* label, const std::vector<float>& yv, const std::vector<int>& rows) {
                std::vector<double> want;
                std::vector<float> got;
                for (const int r : rows)
                    for (int n = 0; n < NR; ++n) {
                        double acc = 0;
                        for (int k = 0; k < KR; ++k) acc += (double) x[(size_t) r * KR + k] * w[(size_t) n * KR + k];
                        want.push_back(acc);
                        got.push_back(yv[(size_t) r * NR + n]);
                    }
                report(label, got, want, 1e-4);
            };
            cpu_check("f32_rows_dot T=1023", y1023, {0, 15, 16, 1008, 1022});
            cpu_check("f32_rows_dot T=1024", y1024, {0, 31, 32, 992, 1022, 1023});
            cpu_check(TMAX == 3072 ? "f32_rows_dot T=3072" : "f32_rows_dot T=3073", y_long,
                      {0, 47, 48, 63, 64, 127, 128, 1022, 1023, 1024, 3024, TMAX - 2, TMAX - 1});
            const bool bit_1023 = std::memcmp(y1023.data(), y_long.data(), y1023.size() * 4) == 0;
            const bool bit_1024 = std::memcmp(y1024.data(), y_long.data(), y1024.size() * 4) == 0;
            std::printf("f32_rows_dot tiles    T=1023/1024/%d %s\n", TMAX, (bit_1023 && bit_1024) ? "bitwise" : "FAIL");
            if (!(bit_1023 && bit_1024)) ++fails;
            cudaFree(dx);
            cudaFree(dw);
            cudaFree(dy_1023);
            cudaFree(dy_1024);
            cudaFree(dy_long);
        }
        {   // BF16-weight f32_rows_dot: exact 0-ULP bitwise match to F32 f32_rows_dot across fallback (K=48) and all cpasync tiles
            bool bf16_ok = true;
            for (const auto& [TR, NR, KR] : std::vector<std::tuple<int, int, int>>{{65, 67, 48}, {1023, 130, 64}, {1024, 130, 64}, {3072, 130, 64}, {3073, 385, 5120}}) {
                auto x = randn((size_t) TR * KR);
                std::vector<uint16_t> wb((size_t) NR * KR);
                std::vector<float> wf((size_t) NR * KR);
                const float wscale = KR == 5120 ? 0.005f : 0.2f;
                for (size_t i = 0; i < wb.size(); ++i) { wb[i] = bf(wscale * nd(rng)); wf[i] = fb(wb[i]); }
                float *dx = up(x), *dwf = up(wf), *dyf = nullptr, *dyb = nullptr;
                uint16_t* dwb = up(wb);
                cudaMalloc(&dyf, (size_t) TR * NR * 4);
                cudaMalloc(&dyb, (size_t) TR * NR * 4);
                basalt::kernels::f32_rows_dot(dx, dwf, dyf, TR, NR, KR, S);
                basalt::kernels::f32_rows_dot(dx, dwb, dyb, TR, NR, KR, S);
                const auto yf = down(dyf, (size_t) TR * NR), yb = down(dyb, (size_t) TR * NR);
                const bool same = std::memcmp(yf.data(), yb.data(), yf.size() * 4) == 0;
                if (!same) std::printf("f32_rows_dot bf16     T=%d N=%d K=%d: FAIL\n", TR, NR, KR);
                bf16_ok = bf16_ok && same;
                cudaFree(dx); cudaFree(dwf); cudaFree(dwb); cudaFree(dyf); cudaFree(dyb);
            }
            std::printf("f32_rows_dot bf16     K=48 + T=1023/1024/3072 vs F32: %s\n", bf16_ok ? "bitwise" : "FAIL");
            if (!bf16_ok) ++fails;
        }
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
