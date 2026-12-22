// src/models/gemma4/kernels/kernels_parity_ple.hpp - the Gemma 4 kernels parity test's checks of the E4B's own paths: the
// per-layer embeddings (ple_combine, ple_gate_mul) against a reference in double, the queries alone of a layer that reads
// another layer's caches; and the per-layer embeddings' microbench lines (--bench). Included by kernels_parity.cpp alone.
#pragma once

#include "kernels_parity_common.hpp"

#include "basalt/models/gemma4/kernels.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace gemma4_kernels_parity_detail {

using namespace basalt::models::gemma4;

// The per-layer embeddings (E4B): every layer's input from the context product and the token table, and a layer's gate
// times its input.
inline void ple_checks(std::mt19937& rng) {
    const int R = 3, L = 42, W = 256, V = 7;   // the E4B's layers and per-layer width
    const double eps = 1e-6, ps = 1 / std::sqrt(2560.0), ts = 16.0;
    auto ctx = randv((size_t) R * L * W, rng, 4.f), w = randv(W, rng, 0.5f);
    std::vector<uint16_t> tab((size_t) V * L * W);
    for (size_t i = 0; i < tab.size(); ++i) tab[i] = (uint16_t) (0x3c00 + (i * 7919) % 2000);
    std::vector<int32_t> tok{6, 0, 3};
    float *dc = dev(ctx), *dw = dev(w);
    uint16_t* dt = dev(tab);
    int32_t* dtok = dev(tok);
    ple_combine(dc, dt, dtok, dw, (float) ps, (float) ts, (float) eps, R, L, W, nullptr);
    std::vector<float> got = host(dc, ctx.size());
    double err = 0;
    for (int r = 0; r < R; ++r)
        for (int l = 0; l < L; ++l) {
            const size_t at = ((size_t) r * L + l) * W;
            double ss = 0;
            for (int i = 0; i < W; ++i) ss += (ctx[at + i] * ps) * (ctx[at + i] * ps);
            const double inv = 1 / std::sqrt(ss / W + eps);
            for (int i = 0; i < W; ++i) {
                uint32_t b = (uint32_t) tab[((size_t) tok[r] * L + l) * W + i] << 16;
                float t;
                std::memcpy(&t, &b, 4);
                const double want = (ctx[at + i] * ps * inv * w[i] + t * ts) * std::sqrt(0.5);
                err = std::max(err, std::fabs(want - got[at + i]) / (1 + std::fabs(want)));
            }
        }
    expect(err < 1e-5, "ple_combine", err);
    // a layer's gate rows W apart, its inputs the second layer's of rows L * W apart
    auto g = randv((size_t) R * W, rng, 2.f);
    float* dg = dev(g);
    ple_gate_mul(dg, W, dc + W, (int64_t) L * W, W, R, nullptr);
    std::vector<float> gg = host(dg, g.size());
    err = 0;
    for (int r = 0; r < R; ++r)
        for (int i = 0; i < W; ++i) {
            const double a = g[(size_t) r * W + i];
            const double in = got[((size_t) r * L + 1) * W + i];   // (large: the error is the GELU's, scaled by it)
            const double want = 0.5 * a * (1 + std::tanh(0.7978845608028654 * (a + 0.044715 * a * a * a))) * in;
            err = std::max(err, std::fabs(want - gg[(size_t) r * W + i]) / (1 + std::fabs(in)));
        }
    expect(err < 1e-5, "ple_gate_mul", err);
    // the last row alone gives its values in the batch, bitwise (the output holds no other row's)
    float* one = dev(ctx);
    ple_combine(one + (size_t) (R - 1) * L * W, dt, dtok + R - 1, dw, (float) ps, (float) ts, (float) eps, 1, L, W, nullptr);
    const std::vector<float> alone = host(one + (size_t) (R - 1) * L * W, (size_t) L * W);
    expect(std::memcmp(alone.data(), got.data() + (size_t) (R - 1) * L * W, alone.size() * 4) == 0, "  a row alone: bitwise the same",
           0.0);
    for (void* p : {(void*) dc, (void*) dw, (void*) dt, (void*) dtok, (void*) dg, (void*) one}) cudaFree(p);
}

// The queries alone (a layer reading another layer's caches): bitwise the queries of a full preparation, the caches left as
// they were.
inline void q_only_check(std::mt19937& rng) {
    const LayerShape sh{16, 8, 256, 128, 64, false};
    const int hd = sh.hd, qd = sh.n_head * hd, kd = sh.n_kv * hd, R = 5;
    const int64_t cap = sh.window + kRows;
    std::vector<float> lo(rope_lo_floats(hd)), hi(rope_hi_floats(hd, 1024));
    rope_tables(hd, sh.rot, 1e4, 1024, lo.data(), hi.data());
    std::vector<int32_t> pos{40, 41, 42, 43, 44};
    float *dq = dev(randv((size_t) R * qd, rng, 2.f)), *dk = dev(randv((size_t) R * kd, rng, 2.f)), *dqn = dev(randv(hd, rng)),
          *dkn = dev(randv(hd, rng)), *dlo = dev(lo), *dhi = dev(hi), *full = dev(std::vector<float>((size_t) R * qd)),
          *alone = dev(std::vector<float>((size_t) R * qd));
    int32_t* dpos = dev(pos);
    const std::vector<uint16_t> mark((size_t) cap * kd, 0x3c00);
    uint16_t *ck = dev(mark), *cv = dev(mark);
    Prep pr;
    pr.q = dq, pr.k = dk, pr.v = dk, pr.ldq = qd, pr.ldk = kd, pr.ldv = kd, pr.pos = dpos, pr.q_norm = dqn, pr.k_norm = dkn;
    pr.rope = {dlo, dhi}, pr.sh = sh, pr.kv.c[0] = {ck, cv, cap};
    pr.q_out = alone, pr.q_only = true;
    attn_prep(pr, R, nullptr);
    cudaDeviceSynchronize();
    const bool untouched = host(ck, mark.size()) == mark && host(cv, mark.size()) == mark;
    pr.q_out = full, pr.q_only = false;
    attn_prep(pr, R, nullptr);
    cudaDeviceSynchronize();
    const std::vector<float> a = host(alone, (size_t) R * qd), f = host(full, (size_t) R * qd);
    expect(untouched && std::memcmp(a.data(), f.data(), a.size() * 4) == 0, "queries alone: bitwise, caches untouched", 0.0);
    for (void* p : {(void*) dq, (void*) dk, (void*) dqn, (void*) dkn, (void*) dlo, (void*) dhi, (void*) full, (void*) alone,
                    (void*) dpos, (void*) ck, (void*) cv})
        cudaFree(p);
}

// The per-layer embeddings' microbench lines at the E4B's sizes: one decode row, and a prompt chunk of 2,048.
inline void ple_bench(std::mt19937& rng) {
    const int L = 42, W = 256, V = 64;
    for (const int R : {1, 2048}) {
        float *dc = dev(randv((size_t) R * L * W, rng)), *dw = dev(randv(W, rng)), *dg = dev(randv((size_t) R * W, rng));
        uint16_t* dt = dev(std::vector<uint16_t>((size_t) V * L * W, 0x3c00));
        int32_t* dtok = dev(std::vector<int32_t>((size_t) R, 5));
        const auto time = [&](auto&& f) {
            for (int i = 0; i < 20; ++i) f();
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 200; ++i) f();
            cudaDeviceSynchronize();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
        };
        const double c = time([&] { ple_combine(dc, dt, dtok, dw, 0.02f, 16.f, 1e-6f, R, L, W, nullptr); });
        const double g = time([&] { ple_gate_mul(dg, W, dc, (int64_t) L * W, W, R, nullptr); });
        std::printf("bench ple_combine %d rows: %.1f us, %.0f GB/s; ple_gate_mul %.1f us, %.0f GB/s\n", R, c,
                    (double) R * L * W * 10 / c / 1e3, g, (double) R * W * 12 / g / 1e3);
        for (void* p : {(void*) dc, (void*) dw, (void*) dg, (void*) dt, (void*) dtok}) cudaFree(p);
    }
}

}  // namespace gemma4_kernels_parity_detail
