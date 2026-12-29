// src/models/hy4flash/kernels/kernels_parity.cpp - the Hy4-flash decode kernels against plain CPU references (double
// accumulation) at the model's geometry: the identity hyper-connections, the per-head Q8_0 products, the MLA
// preparation and attention with a sink, the router and the Engram apply. Exit 77 without a GPU.
#include "kernels_parity_common.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/hy4flash/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::hy4flash;
namespace bk = basalt::kernels;

namespace {

// The small-window path keeps only the codes and scales. Check both planes and
// the final product, including inputs exactly at quantization half steps.
void test_output_q8() {
    auto saved_rng = rng;
    constexpr int E = 3072;
    cudaStream_t st = nullptr;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    for (int K : {8192, 16384}) {
        const int blocks = K / 32;
        std::vector<int8_t> weights(E * K + 2 * E * blocks);
        for (int i = 0; i < E * K; ++i) weights[i] = int8_t(int(rng() % 255) - 127);
        std::vector<uint16_t> scales(E * blocks);
        for (auto& s : scales) s = f2h(float(1 + rng() % 32) / 1024.f);
        std::memcpy(weights.data() + E * K, scales.data(), scales.size() * 2);
        auto* w = dev(weights);
        for (int R : {2, 3}) {
            const int n = R * K;
            auto x = randn(n), gate = randn(n, 2.f);
            for (int i = 0; i < K; i += 32) {
                const float a = i == 0 ? 0.f : i == 32 ? 1.e8f : std::fabs(x[i]);
                std::fill_n(gate.begin() + i, 32, 30.f);
                x[i] = a;
                for (int j = 1; j < 32; ++j)
                    x[i + j] = (a / 127.f) * (float(rng() % 126) + .5f) * (j & 1 ? -1.f : 1.f);
            }
            auto* g = dev(gate);
            auto* u = dev(x);
            auto* v = dev(x);
            auto* a = devf(R * E);
            auto* b = devf(R * E);
            const size_t bytes = bk::native_q8_1_bytes(K, R);
            auto* qa = dev(std::vector<int8_t>(bytes));
            auto* qb = dev(std::vector<int8_t>(bytes));
            // dev() stages pageable uploads on the default stream. The test stream is non-blocking.
            failures += cudaStreamSynchronize(nullptr) != cudaSuccess;
            mul_sigmoid(g, u, n, st);
            bk::native_quantize_q8_1(u, qa, K, R, st);
            bk::native_q8_planes_mmvq(w, qa, a, K, E, R, st);
            for (int r : {1, 4}) failures += try_output_q8(w, g, v, qb, b, r, K, E, st);
            bool same = try_output_q8(w, g, v, qb, b, R, K, E, st);
            same &= cudaStreamSynchronize(st) == cudaSuccess;
            auto ref = host(a, R * E), got = host(b, R * E);
            auto q = host(qa, bytes), p = host(qb, bytes);
            for (int i = 0; i < n / 32; ++i) {
                same &= !std::memcmp(&q[36 * i], &p[n + 2 * i], 2);
                same &= !std::memcmp(&q[36 * i + 4], &p[32 * i], 32);
            }
            same &= !std::memcmp(got.data(), ref.data(), got.size() * sizeof(float));
            for (float z : got) same &= std::isfinite(z);
            // Move each token through every position of both window widths.
            if (R == 3) {
                for (int shift = 1; shift <= R; ++shift) {
                    std::rotate(gate.begin(), gate.begin() + K, gate.end());
                    std::rotate(x.begin(), x.begin() + K, x.end());
                    same &= cudaMemcpyAsync(g, gate.data(), n * sizeof(float), cudaMemcpyHostToDevice, st) == cudaSuccess;
                    same &= cudaMemcpyAsync(v, x.data(), n * sizeof(float), cudaMemcpyHostToDevice, st) == cudaSuccess;
                    for (int width : {2, 3}) {
                        same &= try_output_q8(w, g, v, qb, b, width, K, E, st);
                        same &= cudaStreamSynchronize(st) == cudaSuccess;
                        const auto moved = host(b, width * E);
                        for (int t = 0; t < width; ++t)
                            same &= !std::memcmp(&moved[t * E], &ref[((t + shift) % R) * E], E * sizeof(float));
                    }
                }
            }
            std::printf("output Q8 %d x %d same bits %s, hash %016llx\n", R, K, same ? "ok" : "FAIL",
                        (unsigned long long) fnv(got));
            failures += !same;
            std::vector<double> cpu(R * E);
            for (int t = 0; t < R; ++t) {
                for (int row = 0; row < E; ++row) {
                    for (int j = 0; j < blocks; ++j) {
                        const int wi = row * blocks + j, xi = (t * blocks + j) * 36;
                        uint16_t scale;
                        std::memcpy(&scale, &q[xi], 2);
                        int dot = 0;
                        for (int k = 0; k < 32; ++k) dot += weights[wi * 32 + k] * q[xi + 4 + k];
                        cpu[t * E + row] += double(h2f(scale)) * h2f(scales[wi]) * dot;
                    }
                }
            }
            report("output Q8 vs CPU", got, cpu, 1.e-5);
            cudaFree(g);
            cudaFree(u);
            cudaFree(v);
            cudaFree(a);
            cudaFree(b);
            cudaFree(qa);
            cudaFree(qb);
        }
        cudaFree(w);
    }
    cudaStreamDestroy(st);
    rng = saved_rng;
}

void test_hc() {
    const int E = 3072, T = 3;
    for (int n_mix : {8, 4}) {
        std::vector<float> x = randn((size_t) T * 4 * E), fn = randn((size_t) n_mix * 4 * E, 0.02f), base = randn(n_mix, 0.5f),
                           scale = {0.7f, 0.3f};
        bk::HcPlainArgs a;
        const int stride = bk::hc_plain_coef_stride(n_mix);
        float *dx = dev(x), *dfn = dev(fn), *dbase = dev(base), *dscale = dev(scale);
        float* ws = devf(bk::hc_plain_workspace_floats(T, n_mix));
        float* coef = devf((size_t) T * stride);
        bk::hc_mixes_plain(dx, dfn, dscale, dbase, T, n_mix, a, ws, coef, nullptr);
        std::vector<float> got = host(coef, (size_t) T * stride);
        std::vector<double> ref((size_t) T * stride, 0.0);
        for (int t = 0; t < T; ++t) {
            double ss = 0;
            for (int i = 0; i < 4 * E; ++i) ss += (double) x[(size_t) t * 4 * E + i] * x[(size_t) t * 4 * E + i];
            const double rs = 1.0 / std::sqrt(ss / (4 * E) + a.rms_eps);
            for (int m = 0; m < n_mix; ++m) {
                double d = 0;
                for (int i = 0; i < 4 * E; ++i) d += (double) x[(size_t) t * 4 * E + i] * fn[(size_t) m * 4 * E + i];
                d *= rs;
                double* o = &ref[(size_t) t * stride];
                if (m < 4) o[m] = sig(d * scale[0] + base[m]) + a.hc_eps;
                else if (n_mix == 8) o[m] = a.magnitude * sig(d * scale[1] + base[m]) + a.hc_eps;
            }
            if (n_mix == 8)
                for (int e = 0; e < 16; ++e) ref[(size_t) t * stride + 8 + e] = (e / 4 == e % 4) ? 1.0 : 0.0;
        }
        report(n_mix == 8 ? "hc_mixes_plain (8 mixes)" : "hc_mixes_plain (head)", got, ref, 1e-5);
        // T invariance: token 1 alone
        float* coef1 = devf(stride);
        bk::hc_mixes_plain(dx + 4 * E, dfn, dscale, dbase, 1, n_mix, a, ws, coef1, nullptr);
        std::vector<float> one = host(coef1, stride);
        bool same = std::memcmp(one.data(), got.data() + stride, stride * 4) == 0;
        std::printf("%-30s %s\n", "  T invariance", same ? "bitwise" : "FAIL");
        failures += !same;
        if (n_mix == 8) {   // post: out[i] = x[i] + post[i] f, through hc_post
            std::vector<float> f = randn((size_t) T * E);
            float *df = dev(f), *dout = devf((size_t) T * 4 * E);
            bk::hc_post(df, dx, coef, stride, T, E, dout, nullptr);
            std::vector<float> o = host(dout, (size_t) T * 4 * E);
            std::vector<double> r2(o.size());
            for (int t = 0; t < T; ++t)
                for (int s = 0; s < 4; ++s)
                    for (int d = 0; d < E; ++d)
                        r2[((size_t) t * 4 + s) * E + d] = (double) x[((size_t) t * 4 + s) * E + d] + ref[(size_t) t * stride + 4 + s] * f[(size_t) t * E + d];
            report("hc_post (identity comb)", o, r2, 1e-6);
            // the MoE's end fused: add_vectors, rms_norm_rows and hc_post in one launch, bit for bit
            std::vector<float> ra = randn((size_t) T * E), rb = randn((size_t) T * E, 0.3f), w = randn(E, 0.2f);
            for (float& v : w) v += 1.0f;
            float *da = dev(ra), *db = dev(rb), *dw = dev(w), *dsum = devf((size_t) T * E), *dn = devf((size_t) T * E);
            float *d3 = devf((size_t) T * 4 * E), *d1 = devf((size_t) T * 4 * E);
            cudaStream_t st;
            cudaStreamCreate(&st);
            add_vectors(da, db, dsum, T * E, st);
            bk::rms_norm_rows(dsum, dw, dn, T, E, 1e-6f, st);
            bk::hc_post(dn, dx, coef, stride, T, E, d3, st);
            add_norm_hc_post(da, db, dw, 1e-6f, dx, coef, stride, T, E, d1, st);
            cudaStreamSynchronize(st);
            std::vector<float> h3 = host(d3, (size_t) T * 4 * E), h1 = host(d1, (size_t) T * 4 * E);
            const bool fused_same = std::memcmp(h3.data(), h1.data(), h3.size() * 4) == 0;
            std::printf("%-30s %s\n", "add_norm_hc_post", fused_same ? "bitwise" : "FAIL");
            failures += !fused_same;
            // and without the add (the attention's end): rms_norm_rows and hc_post
            bk::rms_norm_rows(da, dw, dn, T, E, 1e-6f, st);
            bk::hc_post(dn, dx, coef, stride, T, E, d3, st);
            add_norm_hc_post(da, nullptr, dw, 1e-6f, dx, coef, stride, T, E, d1, st);
            cudaStreamSynchronize(st);
            h3 = host(d3, (size_t) T * 4 * E);
            h1 = host(d1, (size_t) T * 4 * E);
            const bool norm_same = std::memcmp(h3.data(), h1.data(), h3.size() * 4) == 0;
            std::printf("%-30s %s\n", "add_norm_hc_post (no add)", norm_same ? "bitwise" : "FAIL");
            failures += !norm_same;
            cudaStreamDestroy(st);
        }
    }
}

// add_norm_hc_post at a window's row counts (4 blocks a row) and a chunk's (a block a row): against add_vectors, rms_norm_rows and
// hc_post bit for bit, a row alone as it is among 12, and its time at 2 rows
void test_add_norm_rows() {
    const int E = 3072, stride = 24, T = 12;
    std::vector<float> ra = randn((size_t) T * E), rb = randn((size_t) T * E, 0.3f), w = randn(E, 0.2f), x = randn((size_t) T * 4 * E),
                       cf = randn((size_t) T * stride, 0.5f);
    for (float& v : w) v += 1.0f;
    float *da = dev(ra), *db = dev(rb), *dw = dev(w), *dx = dev(x), *dc = dev(cf), *dsum = devf((size_t) T * E), *dn = devf((size_t) T * E);
    float *d3 = devf((size_t) T * 4 * E), *d1 = devf((size_t) T * 4 * E);
    cudaStream_t st;
    cudaStreamCreate(&st);
    bool same = true;
    for (const float* b : {(const float*) db, (const float*) nullptr}) {
        if (b) add_vectors(da, db, dsum, T * E, st);
        bk::rms_norm_rows(b ? dsum : da, dw, dn, T, E, 1e-6f, st);
        bk::hc_post(dn, dx, dc, stride, T, E, d3, st);
        const std::vector<float> want = host(d3, (size_t) T * 4 * E);
        for (int rows : {1, 2, 8, 12}) {
            cudaMemset(d1, 0, (size_t) T * 4 * E * 4);
            add_norm_hc_post(da, b, dw, 1e-6f, dx, dc, stride, rows, E, d1, st);
            cudaStreamSynchronize(st);
            same = same && std::memcmp(host(d1, (size_t) rows * 4 * E).data(), want.data(), (size_t) rows * 4 * E * 4) == 0;
        }
        // row 5 alone (4 blocks) against row 5 of the 12-row call (one block)
        add_norm_hc_post(da + 5 * E, b ? db + 5 * E : nullptr, dw, 1e-6f, dx + 5 * 4 * E, dc + 5 * stride, stride, 1, E, d1, st);
        cudaStreamSynchronize(st);
        same = same && std::memcmp(host(d1, (size_t) 4 * E).data(), want.data() + (size_t) 5 * 4 * E, (size_t) 4 * E * 4) == 0;
    }
    std::printf("%-30s %s\n", "add_norm_hc_post 1/2/8/12 rows", same ? "bitwise" : "FAIL");
    failures += !same;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    add_norm_hc_post(da, db, dw, 1e-6f, dx, dc, stride, 2, E, d1, st);
    cudaEventRecord(e0, st);
    for (int i = 0; i < 200; ++i) add_norm_hc_post(da, db, dw, 1e-6f, dx, dc, stride, 2, E, d1, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("bench: add_norm_hc_post 2 rows %.2f us a launch (back to back)\n", 1000.0 * ms / 200);
    cudaStreamDestroy(st);
}

void test_router() {
    const int NE = 512, E = 3072, K = 16;
    std::vector<float> x = randn(E), gate = randn((size_t) NE * E, 0.05f), bias = randn(NE, 0.3f);
    float *dx = dev(x), *dg = dev(gate), *db = dev(bias), *dl = devf(NE), *dw = devf(K);
    int32_t* di = nullptr;
    cudaMalloc(&di, K * 4);
    bk::RouterArgs ra;
    ra.n_expert = NE;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = 3.998f;
    ra.gate = bk::RouterGate::Sigmoid;
    bk::router(dx, dg, db, 1, ra, dl, di, dw, nullptr);
    std::vector<int32_t> ids = host(di, K);
    std::vector<float> w = host(dw, K), logits = host(dl, NE);
    std::vector<double> s(NE), sel(NE), rlog(NE);
    for (int e = 0; e < NE; ++e) {
        double d = 0;
        for (int i = 0; i < E; ++i) d += (double) gate[(size_t) e * E + i] * x[i];
        rlog[e] = d;
        s[e] = sig(d);
        sel[e] = s[e] + bias[e];
    }
    std::vector<int> order(NE);
    for (int i = 0; i < NE; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sel[a] > sel[b]; });
    double sum = 0;
    for (int r = 0; r < K; ++r) sum += s[order[r]];
    bool same = true;
    std::vector<double> rw(K);
    for (int r = 0; r < K; ++r) {
        same = same && ids[r] == order[r];
        rw[r] = s[order[r]] / sum * 3.998;
    }
    report("router logits", logits, rlog, 1e-5);
    report("router weights", w, rw, 1e-5);
    std::printf("%-30s %s\n", "router ids", same ? "equal" : "FAIL");
    failures += !same;
    // BF16 router must be bit-for-bit identical to FP32 router on BF16-exact weights (both decode and prefill paths).
    for (int T : {1, 6, 128}) {
        std::vector<float> xt = randn((size_t) T * E), g32((size_t) NE * E);
        std::vector<uint16_t> g16((size_t) NE * E);
        for (size_t i = 0; i < g32.size(); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &gate[i], 4);
            u &= 0xffff0000u;
            g16[i] = (uint16_t) (u >> 16);
            std::memcpy(&g32[i], &u, 4);
        }
        float *dxt = dev(xt), *dg32 = dev(g32), *dl32 = devf((size_t) T * NE), *dl16 = devf((size_t) T * NE);
        float *dw32 = devf((size_t) T * K), *dw16 = devf((size_t) T * K);
        uint16_t* dg16 = nullptr;
        int32_t *di32 = nullptr, *di16 = nullptr;
        cudaMalloc(&dg16, g16.size() * 2);
        cudaMemcpy(dg16, g16.data(), g16.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&di32, (size_t) T * K * 4);
        cudaMalloc(&di16, (size_t) T * K * 4);
        bk::router(dxt, dg32, db, T, ra, dl32, di32, dw32, nullptr);
        bk::router_bf16(dxt, dg16, db, T, ra, dl16, di16, dw16, nullptr);
        const std::vector<float> l32 = host(dl32, (size_t) T * NE), l16 = host(dl16, (size_t) T * NE);
        const std::vector<float> w32 = host(dw32, (size_t) T * K), w16 = host(dw16, (size_t) T * K);
        const std::vector<int32_t> i32 = host(di32, (size_t) T * K), i16 = host(di16, (size_t) T * K);
        const bool eq = l32 == l16 && w32 == w16 && i32 == i16;
        std::printf("router_bf16 bit-exact T=%-5d  %s\n", T, eq ? "equal" : "FAIL");
        failures += !eq;
        cudaFree(dxt); cudaFree(dg32); cudaFree(dg16); cudaFree(dl32); cudaFree(dl16);
        cudaFree(dw32); cudaFree(dw16); cudaFree(di32); cudaFree(di16);
    }
}

void bench_hc_plain() {
    const int E = 3072, TMAX = 16384;
    cudaStream_t st;
    cudaStreamCreate(&st);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    auto time_us = [&](int iters, auto&& fn) {
        fn();
        cudaStreamSynchronize(st);
        cudaEventRecord(e0, st);
        for (int i = 0; i < iters; ++i) fn();
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, e0, e1);
        return (double) ms * 1e3 / iters;
    };
    // hc_mixes_plain (8 mixes, 4 * 3072 = 12288 floats/tok)
    {
        bk::HcPlainArgs a;
        const int n_mix = 8, stride = bk::hc_plain_coef_stride(n_mix);
        float *dx = devf((size_t) TMAX * 4 * E), *dfn = devf((size_t) n_mix * 4 * E), *ds = devf(2), *db = devf(n_mix);
        float *ws = devf(bk::hc_plain_workspace_floats(TMAX, n_mix)), *coef = devf((size_t) TMAX * stride);
        cudaMemset(dx, 0, (size_t) TMAX * 4 * E * 4);
        cudaMemset(dfn, 0, (size_t) n_mix * 4 * E * 4);
        for (int T : {1, 2, 6, 128, 2048, 16384}) {
            const int iters = T >= 2048 ? 10 : 50;
            const double us = time_us(iters, [&] { bk::hc_mixes_plain(dx, dfn, ds, db, T, n_mix, a, ws, coef, st); });
            const double bytes = ((double) T * 4 * E + (double) n_mix * 4 * E) * 4.0;
            std::printf("bench: hc_mixes_plain T=%-5d: %8.1f us (%.1f GB/s)\n", T, us, bytes / (us * 1e3));
        }
        cudaFree(dx); cudaFree(dfn); cudaFree(ds); cudaFree(db); cudaFree(ws); cudaFree(coef);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(st);
}

// The kernel's own arithmetic on the CPU: the q8_1 rounding of each 32 values, exact integer block sums, the blocks added in
// order with fmaf. Equal bits are expected.
std::vector<float> gemv_emulated(const Q8& w, const std::vector<float>& x, int xs, int tok, int heads, int rows, int k, int T) {
    std::vector<float> y((size_t) T * heads * rows);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < heads; ++h)
            for (int r = 0; r < rows; ++r) {
                const uint8_t* row = &w.bytes[((size_t) h * rows + r) * (k / 32) * 34];
                float acc = 0.f;
                for (int b = 0; b < k / 32; ++b) {
                    const uint8_t* blk = row + (size_t) b * 34;
                    const float* xv = &x[(size_t) t * tok + (size_t) h * xs + b * 32];
                    float amax = 0.f;
                    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xv[i]));
                    const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
                    int isum = 0;
                    for (int i = 0; i < 32; ++i) isum += (int) (int8_t) blk[2 + i] * (int) std::round(xv[i] * id);
                    acc = std::fmaf(h2f((uint16_t) (blk[0] | (blk[1] << 8))) * d, (float) isum, acc);
                }
                y[((size_t) t * heads + h) * rows + r] = acc;
            }
    return y;
}

void test_gemv() {
    const int T = 9;   // two launches of up to 8 rows
    for (auto [heads, rows, k] : {std::tuple<int, int, int>{32, 512, 192}, {64, 256, 512}}) {
        Q8 w = make_q8(heads * rows, k);
        const int xs = k == 192 ? 256 : k;   // the query's head stride vs a packed latent
        const int tok = heads * xs;
        std::vector<float> x = randn((size_t) T * tok);
        uint8_t* dw = dev(w.bytes);
        float *dx = dev(x), *dy = devf((size_t) T * heads * rows);
        q8_0_heads_gemv(dw, dx, xs, tok, heads, rows, k, T, dy, nullptr);
        std::vector<float> got = host(dy, (size_t) T * heads * rows);
        // the reference rounds the activation to q8_1 per 32 values as the kernel does (d = amax / 127, half away from zero) and
        // keeps the integer sums exact; the exact-activation product is compared too
        std::vector<double> ref((size_t) T * heads * rows), exact((size_t) T * heads * rows);
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < heads; ++h)
                for (int r = 0; r < rows; ++r) {
                    const uint8_t* row = &w.bytes[((size_t) h * rows + r) * (k / 32) * 34];
                    double acc = 0, ex = 0;
                    for (int b = 0; b < k / 32; ++b) {
                        const uint8_t* blk = row + (size_t) b * 34;
                        const float dw = h2f((uint16_t) (blk[0] | (blk[1] << 8)));
                        const float* xv = &x[(size_t) t * tok + (size_t) h * xs + b * 32];
                        float amax = 0;
                        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xv[i]));
                        const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
                        long isum = 0;
                        for (int i = 0; i < 32; ++i) {
                            isum += (long) (int8_t) blk[2 + i] * (long) std::lround(xv[i] * id);
                            ex += (double) dw * (int8_t) blk[2 + i] * xv[i];
                        }
                        acc += (double) (dw * d) * (double) isum;
                    }
                    ref[((size_t) t * heads + h) * rows + r] = acc;
                    exact[((size_t) t * heads + h) * rows + r] = ex;
                }
        char name[64];
        std::snprintf(name, sizeof name, "q8_0_heads_gemv %dx%dx%d", heads, rows, k);
        report(name, got, ref, 2e-5);
        report("  against exact activations", got, exact, 5e-2);   // the q8_1 rounding
        const std::vector<float> emu = gemv_emulated(w, x, xs, tok, heads, rows, k, T);
        const bool bit = std::memcmp(emu.data(), got.data(), got.size() * 4) == 0;
        std::printf("%-30s %s\n", "  against the emulation", bit ? "bitwise" : "FAIL");
        failures += !bit;
        float* d1 = devf((size_t) heads * rows);
        q8_0_heads_gemv(dw, dx + (size_t) 1 * tok, xs, tok, heads, rows, k, 1, d1, nullptr);
        const bool same = std::memcmp(host(d1, (size_t) heads * rows).data(), got.data() + (size_t) heads * rows, (size_t) heads * rows * 4) == 0;
        std::printf("%-30s %s\n", "  row independence", same ? "bitwise" : "FAIL");
        failures += !same;
    }
}

void test_engram() {
    const int n = 3072, T = 3;
    EngramArgs a;
    std::vector<float> x = randn((size_t) T * 4 * n), kv = randn((size_t) T * 5 * n), kvb = randn((size_t) 5 * n, 0.1f), gw = randn((size_t) 4 * n, 0.3f),
                       gamma = randn(n, 0.5f), hs = randn((size_t) 4 * n, 0.2f);
    std::vector<float> valid = {1.f, 0.f, 1.f};
    float *dx = dev(x), *dkv = dev(kv), *dkb = dev(kvb), *dgw = dev(gw), *dgm = dev(gamma), *dhs = dev(hs), *dv = dev(valid);
    engram_apply(dkv, dkb, dgw, dgm, dhs, dv, T, a, dx, nullptr);
    std::vector<float> got = host(dx, (size_t) T * 4 * n);
    std::vector<double> ref((size_t) T * 4 * n);
    auto rms = [&](const std::vector<double>& v, double eps) {
        double ss = 0;
        for (double e : v) ss += e * e;
        return 1.0 / std::sqrt(ss / v.size() + eps);
    };
    for (int t = 0; t < T; ++t) {
        std::vector<double> val(n);
        for (int j = 0; j < n; ++j) val[j] = (double) kv[((size_t) t * 5 + 4) * n + j] + kvb[(size_t) 4 * n + j];
        const double rv = rms(val, a.eps);
        for (int i = 0; i < 4; ++i) {
            std::vector<double> xi(n), key(n);
            for (int j = 0; j < n; ++j) {
                xi[j] = x[((size_t) t * 4 + i) * n + j];
                key[j] = (double) kv[((size_t) t * 5 + i) * n + j] + kvb[(size_t) i * n + j];
            }
            const double rx = rms(xi, a.eps), rk = rms(key, a.eps);
            double d = 0;
            for (int j = 0; j < n; ++j) d += xi[j] * rx * key[j] * rk * gw[(size_t) i * n + j];
            d /= std::sqrt((double) n);
            const double mag = std::sqrt(std::max(std::fabs(d), 1e-6));
            const double g = sig(d < 0 ? -mag : mag);
            for (int j = 0; j < n; ++j)
                ref[((size_t) t * 4 + i) * n + j] = xi[j] + valid[t] * val[j] * rv * gamma[j] * (g + hs[(size_t) i * n + j]);
        }
    }
    report("engram_apply (rows, one masked)", got, ref, 2e-6);
    // GPU engram_norm_e4m3 vs host E4M3 LUT + sequential RMSNorm (bit-exact check).
    {
        const int RT = 67, NC = 16, W = 96;
        std::vector<uint8_t> raw((size_t) RT * NC * W);
        for (size_t i = 0; i < raw.size(); ++i) {
            uint8_t b = (uint8_t) ((i * 73u + 19u) & 0xffu);
            if ((b & 0x7fu) == 0x7fu) b = 0x7eu;   // avoid NaN codes
            raw[i] = b;
        }
        std::vector<float> nrm = randn((size_t) NC * W, 0.7f), vld(RT, 1.f);
        vld[0] = 0.f;
        vld[17] = 0.f;
        uint8_t* draw = nullptr;
        cudaMalloc(&draw, raw.size());
        cudaMemcpy(draw, raw.data(), raw.size(), cudaMemcpyHostToDevice);
        float *dnrm = dev(nrm), *dvld = dev(vld), *dout = devf((size_t) RT * NC * W);
        engram_norm_e4m3(draw, dnrm, dvld, RT, NC, W, dout, nullptr);
        const std::vector<float> gpu = host(dout, (size_t) RT * NC * W);
        auto e4m3 = [](uint8_t b) -> float {
            const int e = (b >> 3) & 15, m = b & 7;
            if (e == 15 && m == 7) return NAN;
            const float v = e ? std::ldexp(1.f + (float) m / 8.f, e - 7) : std::ldexp((float) m, -9);
            return (b & 0x80) ? -v : v;
        };
        std::vector<float> cpu((size_t) RT * NC * W);
        std::vector<double> cpu_d((size_t) RT * NC * W);
        for (int t = 0; t < RT; ++t) {
            for (int c = 0; c < NC; ++c) {
                float ss = 0.f;
                const size_t base = ((size_t) t * NC + c) * W;
                for (int d = 0; d < W; ++d) {
                    const float v = e4m3(raw[base + d]);
                    cpu[base + d] = v;
                    ss += v * v;
                }
                const float r = 1.0f / std::sqrt(ss / (float) W + 1.1920929e-07f);
                for (int d = 0; d < W; ++d) {
                    cpu[base + d] = cpu[base + d] * r * nrm[(size_t) c * W + d] * vld[t];
                    cpu_d[base + d] = cpu[base + d];
                }
            }
        }
        int diff_bits = 0;
        for (size_t i = 0; i < gpu.size(); ++i) {
            uint32_t a_b = 0, b_b = 0;
            std::memcpy(&a_b, &gpu[i], 4);
            std::memcpy(&b_b, &cpu[i], 4);
            if (a_b != b_b) ++diff_bits;
        }
        report("engram_norm_e4m3 vs host", gpu, cpu_d, 1e-6);
        std::printf("%-30s %d diff bits (%s)\n", "engram_norm_e4m3 exact", diff_bits, diff_bits == 0 ? "bit-exact" : "within tol");
        cudaFree(draw); cudaFree(dnrm); cudaFree(dvld); cudaFree(dout);
    }
    // Multi-matrix q8x_mmvq vs native_q8_0_mmvq (bit-exact check for n_in = 3072 and 6144).
    {
        cudaStream_t qst = nullptr;
        cudaStreamCreate(&qst);
        for (int n_in : {3072, 6144}) {
            const int n0 = 1024, n1 = 576;
            const Q8 w0 = make_q8(n0, n_in);
            const Q8 w1 = make_q8(n1, n_in);
            void *dw0 = nullptr, *dw1 = nullptr;
            cudaMalloc(&dw0, w0.bytes.size());
            cudaMalloc(&dw1, w1.bytes.size());
            cudaMemcpy(dw0, w0.bytes.data(), w0.bytes.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dw1, w1.bytes.data(), w1.bytes.size(), cudaMemcpyHostToDevice);
            for (int nc : {1, 2, 6, 8}) {
                if (n_in == 6144 && nc > 1) continue;
                const std::vector<float> x = randn((size_t) nc * n_in, 0.5f);
                float *dx = dev(x), *y0r = devf((size_t) nc * n0), *y1r = devf((size_t) nc * n1),
                      *y0g = devf((size_t) nc * n0), *y1g = devf((size_t) nc * n1);
                void* xq = nullptr;
                cudaMalloc(&xq, bk::native_q8_1_bytes(n_in, nc));
                bk::native_quantize_q8_1(dx, xq, n_in, nc, qst);
                bk::native_q8_0_mmvq(dw0, xq, y0r, n_in, n0, nc, qst);
                bk::native_q8_0_mmvq(dw1, xq, y1r, n_in, n1, nc, qst);
                const Q8xMat mats[2] = {{dw0, xq, y0g, n0}, {dw1, xq, y1g, n1}};
                q8x_mmvq(mats, 2, n_in, nc, qst);
                cudaStreamSynchronize(qst);
                const bool eq = host(y0r, (size_t) nc * n0) == host(y0g, (size_t) nc * n0) &&
                                host(y1r, (size_t) nc * n1) == host(y1g, (size_t) nc * n1);
                std::printf("q8x_mmvq K=%-4d nc=%d           %s\n", n_in, nc, eq ? "equal" : "FAIL");
                failures += !eq;
                cudaFree(dx); cudaFree(xq); cudaFree(y0r); cudaFree(y1r); cudaFree(y0g); cudaFree(y1g);
            }
            cudaFree(dw0); cudaFree(dw1);
        }
        cudaStreamDestroy(qst);
    }
}

// The wait with a mark and the L2 read-ahead: the wait holds its stream until the host's word and then marks; the read-ahead
// stops at the mark and writes nothing; and the gate product's time (2 rows, 64 heads) with its rows in memory and read ahead.
void test_read_ahead() {
    cudaStream_t st;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    uint32_t *h_word = nullptr, *d_word = nullptr, *mark = nullptr;
    cudaHostAlloc((void**) &h_word, 64, cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**) &d_word, h_word, 0);
    *(volatile uint32_t*) h_word = 0;
    cudaMalloc(&mark, 8);
    cudaMemset(mark, 0, 8);
    wait_word_mark(d_word, 7, mark, st);
    std::vector<uint32_t> m0(2);
    basalt::core::device_copy(m0.data(), mark, 8, cudaMemcpyDeviceToHost);   // another stream: the wait is still holding its own
    const bool held = cudaStreamQuery(st) == cudaErrorNotReady && m0[0] == 0;
    *(volatile uint32_t*) h_word = 7;
    cudaStreamSynchronize(st);
    std::vector<uint32_t> m1 = host(mark, 2);
    const bool marked = m1[0] == 7 && m1[1] == 0;
    std::printf("%-30s held %s, marked %s  %s\n", "wait_word_mark", held ? "yes" : "no", marked ? "yes" : "no", held && marked ? "ok" : "FAIL");
    failures += !(held && marked);
    // a gate product's rows (3072 -> 16384) as two ranges, and a buffer past L2's size that evicts them
    const int n_in = 3072, n_out = 16384, R = 2;
    const size_t wb = (size_t) n_out * (n_in / 32) * 34, flush_b = (size_t) 256 << 20;
    const Q8 q = make_q8(256, n_in);
    std::vector<uint8_t> wbytes(wb);
    for (size_t i = 0; i < wb; ++i) wbytes[i] = q.bytes[i % q.bytes.size()];
    uint8_t *w = dev(wbytes), *flush = nullptr;
    cudaMalloc(&flush, flush_b);
    cudaMemset(flush, 0, flush_b);
    L2Ranges r, rf;
    r.p[0] = w;
    r.n[0] = (wb / 2) & ~15ull;
    r.p[1] = w + r.n[0];
    r.n[1] = (wb - r.n[0]) & ~15ull;
    rf.p[0] = flush;
    // Flush both ordinary lines and the lines retained for later projections.
    rf.n[0] = flush_b / 2;
    rf.p[1] = flush + rf.n[0];
    rf.n[1] = flush_b - rf.n[0];
    auto timed = [&](auto&& before, auto&& fn) {
        double us = 0;
        for (int i = 0; i < 20; ++i) {
            before();
            cudaEventRecord(e0, st);
            fn();
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            us += 1000.0 * ms / 20;
        }
        return us;
    };
    const uint32_t never = 0xffffffffu;   // a mark the wait never writes: the read-ahead goes through its ranges
    const auto cold = [&] { l2_read_ahead(rf, mark, never, st); };
    const double stopped = timed(cold, [&] { l2_read_ahead(r, mark, 7, st); });   // the mark is already 7
    const double ra = timed(cold, [&] { l2_read_ahead(r, mark, 8, st); });
    const bool kept = host(mark, 2)[1] == 0 && fnv(std::vector<float>((const float*) wbytes.data(), (const float*) wbytes.data() + wb / 4)) ==
                                                   fnv(host((const float*) w, wb / 4));
    std::printf("%-30s at the mark %.1f us, through %.1f MB %.1f us (%.0f GB/s), reads only %s  %s\n", "l2_read_ahead", stopped, wb / 1e6, ra,
                wb / ra / 1e3, kept ? "yes" : "no", kept && stopped < 0.5 * ra ? "ok" : "FAIL");
    failures += !(kept && stopped < 0.5 * ra);
    float *x = dev(randn((size_t) R * n_in)), *y = devf((size_t) R * n_out);
    void* xq = nullptr;
    cudaMalloc(&xq, bk::native_q8_1_bytes(n_in, R));
    bk::native_quantize_q8_1(x, xq, n_in, R, st);
    const auto product = [&] { bk::native_mmvq(8, w, xq, y, n_in, n_out, R, st); };
    const double u_cold = timed(cold, product);
    const std::vector<float> y_cold = host(y, (size_t) R * n_out);
    const double u_ahead = timed([&] { cold(); l2_read_ahead(r, mark, never, st); }, product);
    const auto result = host(y, (size_t) R * n_out);
    const bool same = std::memcmp(result.data(), y_cold.data(), result.size() * sizeof(float)) == 0;
    std::printf("%-30s %016llx\n", "  read-ahead hash", (unsigned long long) fnv(result));
    std::printf("bench: gate product %d -> %d, %d rows: %.1f us from memory (%.0f GB/s), %.1f us read ahead (%.0f GB/s), same bits %s\n", n_in, n_out,
                R, u_cold, wb / u_cold / 1e3, u_ahead, wb / u_ahead / 1e3, same ? "yes" : "NO");
    failures += !same;
    cudaFree(w);
    cudaFree(flush);
    cudaFree(x);
    cudaFree(y);
    cudaFree(xq);
    cudaFree(mark);
    cudaFreeHost(h_word);
    cudaStreamDestroy(st);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.major < 12) {
        // an older peer card (a -DPEER_ADA=ON build) runs only the expert tier: its MMQ products and the prompt chain
        std::printf("compute capability %d.%d: the expert-tier kernels only\n", prop.major, prop.minor);
        peer_only = true;
        test_mmq_expert(12, "mmq experts Q4_K");
        test_mmq_expert(14, "mmq experts Q6_K");
        test_prompt_vs_decode_nvfp4();
        std::printf(failures ? "FAILED\n" : "all ok\n");
        return failures ? 1 : 0;
    }
    test_output_q8();
    test_hc();
    test_add_norm_rows();
    test_gemv();
    test_mla();
    test_router();
    test_engram();
    test_indexer();
    test_select_long();
    test_select_crowded_bin();
    bench_indexer_batch();
    test_fp8();
    test_query();
    test_mla_long();
    test_fp8_chunk();
    test_mmq_dense();
    test_mmq_expert(12, "mmq experts Q4_K");
    test_mmq_expert(14, "mmq experts Q6_K");
    test_prompt_vs_decode_nvfp4();
    test_fp4_batch_nvfp4();
    test_fused_q8_planes();
    test_stq_prompt_helpers();
    test_exl3_dense();
    test_exl3_mxfp8_prompt();
    test_read_ahead();
    bench_hc_plain();
    bench_mla();
    std::printf(failures ? "FAILED\n" : "all ok\n");
    return failures ? 1 : 0;
}
