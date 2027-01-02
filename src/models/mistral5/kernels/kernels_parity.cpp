// src/models/mistral5/kernels/kernels_parity.cpp - GPU parity of the Mistral 5 kernels (basalt/models/mistral5/kernels.hpp)
// against FP64 host references, the row-independence every kernel promises (a row's bits the same whether it runs alone,
// in a window or in a chunk), and one microbench line each for the kernels a prompt chunk spends its time in:
//   1. the wide residual: stream_step (write, reads, q8_1 codes); the glue: relu2, relu2_q8_1, latent_combine, mtp_concat
//   2. the DeltaProduct: gdp_conv, gdp_prep and gdp_scan (one call against row by row, bitwise),
//      gdp_gate_norm
//   3. the sparse MQA: kv_store (FP8, int8) and sdsa_attend over the stored rows; idx_prepare, idx_scores, idx_topk
//   4. the vision glue: v_qkv_rope, v_softmax_bf16, v_unfold2, v_swiglu
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "bench_mma_peak.hpp"
#include "conv_prompt_parity.hpp"
#include "decode_bench.hpp"
#include "gate_norm_parity.hpp"
#include "kernel_test.hpp"
#include "latent_parity.hpp"
#include "residual_parity.hpp"
#include "peer_tiles_parity.hpp"
#include "scan_parity.hpp"
#include "moe_ring_parity.hpp"
#include "prompt_prefill_bench.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;
using namespace basalt::models::mistral5::kernel_test;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

// ---- 2. the DeltaProduct --------------------------------------------------------------------------------------------
// Partial acceptance replays a prefix of each layer's window, with a full window between records.
void test_gdp_commit() {
    const GdpShape s;
    constexpr int layers = 32;
    const int C = s.conv_cols(), A = s.heads * (1 + s.n);
    const size_t S = (size_t) s.heads * kGdpV * kGdpK;
    Rng rng(73);
    const auto random_rows = [&](size_t n, float scale, float bias) {
        std::vector<float> v(n);
        for (float& x : v) x = scale * rng.unit() + bias;
        return dev(v);
    };
    float* conv = random_rows((size_t) layers * kRows * C, 0.25f, -0.125f);
    float* ab = random_rows((size_t) layers * kRows * A, 0.5f, 0.5f);
    float* initial = random_rows(layers * S, 0.5f, -0.25f);
    float* ref = zeros<float>(layers * S);
    const auto serial = [&](int n) {
        for (int l = 0; l < layers; ++l)
            gdp_scan(conv + (size_t) l * kRows * C, ab + (size_t) l * kRows * A, A, ref + l * S, ref + l * S,
                     n, s, nullptr, nullptr);
    };
    float* got = zeros<float>(layers * S);
    const size_t bytes = layers * S * sizeof(float);
    const uint64_t hashes[] = {0x92ca6fac71944a62ull, 0xb159d1125efe0031ull, 0xb4dc7fe8075fc122ull, 0x9e462745ae805510ull};
    int i = 0;
    for (int n : {1, 2, 3, kRows - 1}) {
        cudaMemcpy(ref, initial, bytes, cudaMemcpyDeviceToDevice);
        cudaMemcpy(got, initial, bytes, cudaMemcpyDeviceToDevice);
        serial(n);
        gdp_commit(conv, ab, got, layers, n, s, nullptr);
        const auto expected = host(ref, layers * S), actual = host(got, layers * S);
        expect(std::memcmp(actual.data(), expected.data(), bytes) == 0, "gdp_commit: the bits of separate layers");
        expect(fnv1a64(actual.data(), bytes) == hashes[i++], "gdp_commit: frozen state");
        if (n <= 3) {
            const double before = time_us([&] { serial(n); });
            const double after = time_us([&] { gdp_commit(conv, ab, got, layers, n, s, nullptr); });
            const double traffic = 2.0 * bytes + (double) layers * n * (C - s.q_cols() + A) * sizeof(float);
            std::printf("bench gdp_commit %d rows: separate %.2f us, together %.2f us (%.0f effective GB/s, warm)\n", n, before, after,
                        traffic / (after * 1e3));
        }
    }
    for (float* p : {conv, ab, initial, ref, got}) cudaFree(p);
}

void test_gdp() {
    GdpShape s;
    const int R = 37, C = s.conv_cols(), H = s.heads, N = s.n, ABW = H * (1 + N);
    const int64_t ld = C + 64;
    auto proj = rnd((size_t) R * ld, -1, 1, 21), w = rnd((size_t) C * s.conv, -0.5f, 0.5f, 22);
    auto st0 = rnd((size_t) (s.conv - 1) * C, -1, 1, 23);
    auto ab = rnd((size_t) R * ABW, -2, 2, 24), alog = rnd(H, -1, 1, 25), dtb = rnd(H, -1, 1, 26);
    auto S0 = rnd((size_t) H * kGdpV * kGdpK, -0.2f, 0.2f, 27);
    float *d_proj = dev(proj), *d_w = dev(w), *d_st0 = dev(st0), *d_ab = dev(ab), *d_al = dev(alog), *d_dt = dev(dtb);
    float* d_conv = zeros<float>((size_t) R * C);
    float* d_inc = zeros<float>((size_t) R * C);
    gdp_conv(d_proj, ld, d_w, d_st0, R, s, d_conv, d_inc, nullptr);
    {
        const auto inc = host(d_inc, (size_t) R * C);
        bool same = true;
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) same = same && inc[(size_t) r * C + c] == proj[(size_t) r * ld + c];
        expect(same, "gdp_conv: the inputs' copy");
        cudaFree(d_inc);
    }
    const auto conv = host(d_conv, (size_t) R * C);
    std::vector<double> cref((size_t) R * C);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            double a = 0;
            for (int j = 0; j < s.conv; ++j) {
                const int t = r - (s.conv - 1) + j;
                a += (double) w[(size_t) c * s.conv + j] * (t >= 0 ? proj[(size_t) t * ld + c] : st0[(size_t) (s.conv - 1 + t) * C + c]);
            }
            cref[(size_t) r * C + c] = a * sig(a);
        }
    expect(rel_err(conv, cref, 1e-2) < 1e-5, "gdp_conv");

    // the scan: FP64 reference from the GPU's conv rows
    std::vector<double> S(S0.begin(), S0.end()), oref((size_t) R * H * kGdpV);
    const int qc = H * kGdpK, kc = H * N * kGdpK;
    for (int r = 0; r < R; ++r) {
        const float* cr = conv.data() + (size_t) r * C;
        for (int h = 0; h < H; ++h) {
            const double sp = std::log1p(std::exp((double) ab[(size_t) r * ABW + h] + dtb[h]));
            const double decay = std::exp(-std::exp((double) alog[h]) * sp);
            double* Sh = S.data() + (size_t) h * kGdpV * kGdpK;
            for (int i = 0; i < kGdpV * kGdpK; ++i) Sh[i] *= decay;
            for (int j = 0; j < N; ++j) {
                const float* kr = cr + qc + ((size_t) h * N + j) * kGdpK;
                double kk = 0;
                for (int i = 0; i < kGdpK; ++i) kk += (double) kr[i] * kr[i];
                const double kinv = 1.0 / std::sqrt(kk + 1e-6);
                const double beta = sig(ab[(size_t) r * ABW + H + h * N + j]);
                for (int v = 0; v < kGdpV; ++v) {
                    double sk = 0;
                    for (int i = 0; i < kGdpK; ++i) sk += Sh[v * kGdpK + i] * kr[i] * kinv;
                    const double d = beta * (cr[qc + kc + ((size_t) h * N + j) * kGdpV + v] - sk);
                    for (int i = 0; i < kGdpK; ++i) Sh[v * kGdpK + i] += d * kr[i] * kinv;
                }
            }
            const float* qr = cr + (size_t) h * kGdpK;
            double qq = 0;
            for (int i = 0; i < kGdpK; ++i) qq += (double) qr[i] * qr[i];
            const double qinv = 1.0 / std::sqrt(qq + 1e-6);
            for (int v = 0; v < kGdpV; ++v) {
                double o = 0;
                for (int i = 0; i < kGdpK; ++i) o += Sh[v * kGdpK + i] * qr[i] * qinv;
                oref[((size_t) r * H + h) * kGdpV + v] = o / std::sqrt((double) kGdpK);
            }
        }
    }
    float* d_S = dev(S0);
    float* d_out = zeros<float>((size_t) R * H * kGdpV);
    {   // the fused window form: the bits of gdp_conv then gdp_prep
        float *f_conv = zeros<float>((size_t) R * C), *f_ab = dev(ab), *f_in = zeros<float>((size_t) R * C);
        gdp_conv_prep(d_proj, ld, d_w, d_st0, R, s, f_conv, f_in, f_ab, ABW, d_al, d_dt, nullptr);
        float *p_conv = dev(conv), *p_ab = dev(ab);
        gdp_prep(p_conv, p_ab, ABW, d_al, d_dt, R, s, nullptr);
        expect(host(f_conv, (size_t) R * C) == host(p_conv, (size_t) R * C), "gdp_conv_prep: conv and norms are bitwise");
        expect(host(f_ab, ab.size()) == host(p_ab, ab.size()), "gdp_conv_prep: decays and betas are bitwise");
        for (void* p : {(void*) f_conv, (void*) f_ab, (void*) f_in, (void*) p_conv, (void*) p_ab}) cudaFree(p);
    }
    // Keep the entire reference on one device. The incoming peer suffix is tightly packed and its
    // corresponding columns in the local copy are poisoned, so accidentally reading them cannot pass.
    {
        constexpr int width = 18432, gates = 1536, qb = gates / 32 * 36;
        const auto all = rnd(4 * width, -1, 1, 122);
        auto* full = dev(all);
        auto* norm = dev(rnd(gates, 0.1, 1.5, 123));
        auto *fc = zeros<float>(4 * C), *fi = zeros<float>(4 * C), *fa = dev(ab);
        auto *tc = zeros<float>(4 * C), *ti = zeros<float>(4 * C), *ta = dev(ab);
        auto *next = dev(S0), *want = dev(S0), *o = zeros<float>(4 * gates);
        auto *q = zeros<uint8_t>(4 * qb), *ref = zeros<uint8_t>(4 * qb);
        for (int rows = 1; rows <= 4; ++rows) {
            cudaMemcpy(fa, d_ab, rows * ABW * sizeof(float), cudaMemcpyDeviceToDevice);
            gdp_conv_prep(full, width, d_w, d_st0, rows, s, fc, fi, fa, ABW, d_al, d_dt, nullptr);
            gdp_scan(fc, fa, ABW, d_S, want, rows, s, o, nullptr);
            gdp_gate_norm(o, full + C, width, norm, 1e-5f, rows, s, nullptr, ref, GdpCodes::Q8_1, nullptr);
            for (int n : {2048, 2560, 3072, 3584, 4096, 4608}) {
                auto split = all;
                std::vector<float> tail(rows * n);
                for (int r = 0; r < rows; ++r) {
                    const int end = (r + 1) * width;
                    std::copy_n(all.data() + end - n, n, tail.data() + r * n);
                    std::fill_n(split.data() + end - n, n, -321.f);
                }
                auto *local = dev(split), *remote = dev(tail);
                auto run = [&] {
                    if (rows == 1)
                        asym::grid_run(local, remote, n, d_w, d_st0, rows, tc, ti, ta, d_al, d_dt, d_S, next, o, norm,
                                       1e-5f, q, nullptr, nullptr, nullptr);
                    else
                        asym::fold_prep(local, remote, n, d_w, d_st0, rows, tc, ti, ta, d_al, d_dt, nullptr);
                };
                cudaMemcpy(ta, d_ab, rows * ABW * sizeof(float), cudaMemcpyDeviceToDevice);
                run();
                ck("peer suffix");
                expect(host(tc, rows * C) == host(fc, rows * C), "peer: conv");
                expect(host(ti, rows * C) == host(fi, rows * C), "peer: history");
                expect(host(ta, rows * ABW) == host(fa, rows * ABW), "peer: coefficients");
                if (rows == 1) {
                    expect(host(next, S0.size()) == host(want, S0.size()), "peer: next state");
                    expect(host(q, qb) == host(ref, qb), "peer: normalized Q8");
                } else {
                    for (int r = 0; r < rows; ++r)
                        expect(host(local + r * width + C, gates) == host(full + r * width + C, gates), "peer: gates");
                }
                if (n == 3072) {
                    const double us = time_us(run);
                    const int bytes = (rows * (width + 2 * C) + 7 * C + (rows == 1 ? 2 * (int) S0.size() : 0)) * 4;
                    std::printf("bench peer suffix T%d %.3f us, %.1f logical GB/s\n", rows, us, bytes / (us * 1000.));
                }
                cudaFree(local);
                cudaFree(remote);
            }
        }
        for (auto* p : {full, norm, fc, fi, fa, tc, ti, ta, next, want, o}) cudaFree(p);
        cudaFree(q);
        cudaFree(ref);
    }
    expect(test_conv_prompt(), "prompt convolution, gate, history and strided scan");
    {   // a batch window's segments in one launch each (gdp_conv_prep_segs, gdp_scan_segs): each segment the bits of its own
        // window's calls on its own buffers
        const int row0[2] = {0, 16}, rows[2] = {16, R - 16};
        GdpSeg sg_h[2];
        std::vector<void*> own;
        float* d_abin = dev(ab);
        float* d_go = zeros<float>((size_t) R * H * kGdpV);
        float* d_go_ref = zeros<float>((size_t) R * H * kGdpV);
        bool same = true;
        std::vector<float*> refs;
        for (int k = 0; k < 2; ++k) {
            float *in = zeros<float>((size_t) rows[k] * C), *cv = zeros<float>((size_t) rows[k] * C), *abk = zeros<float>((size_t) rows[k] * ABW);
            float *st = dev(S0), *sw = zeros<float>(S0.size());
            sg_h[k] = GdpSeg{d_st0, in, cv, abk, st, sw, row0[k], rows[k]};
            // the reference: the segment's own window
            float *rin = zeros<float>((size_t) rows[k] * C), *rcv = zeros<float>((size_t) rows[k] * C);
            float* rab = dev(std::vector<float>(ab.begin() + (size_t) row0[k] * ABW, ab.begin() + (size_t) (row0[k] + rows[k]) * ABW));
            float* rsw = zeros<float>(S0.size());
            gdp_conv_prep(d_proj + (size_t) row0[k] * ld, ld, d_w, d_st0, rows[k], s, rcv, rin, rab, ABW, d_al, d_dt, nullptr);
            gdp_scan(rcv, rab, ABW, st, rsw, rows[k], s, d_go_ref + (size_t) row0[k] * H * kGdpV, nullptr);
            refs.insert(refs.end(), {rin, rcv, rab, rsw});
            own.insert(own.end(), {in, cv, abk, st, sw, rin, rcv, rab, rsw});
        }
        GdpSeg* d_sg = nullptr;
        cudaMalloc((void**) &d_sg, sizeof sg_h);
        cudaMemcpy(d_sg, sg_h, sizeof sg_h, cudaMemcpyHostToDevice);
        gdp_conv_prep_segs(d_proj, ld, d_w, R, s, d_abin, ABW, d_al, d_dt, d_sg, 2, GdpOff{}, nullptr);
        gdp_scan_segs(ABW, s, d_go, d_sg, 2, GdpOff{}, nullptr);
        for (int k = 0; k < 2; ++k) {
            same = same && host(sg_h[k].rec_in, (size_t) rows[k] * C) == host(refs[4 * k], (size_t) rows[k] * C);
            same = same && host(sg_h[k].rec_conv, (size_t) rows[k] * C) == host(refs[4 * k + 1], (size_t) rows[k] * C);
            same = same && host(sg_h[k].rec_ab, (size_t) rows[k] * ABW) == host(refs[4 * k + 2], (size_t) rows[k] * ABW);
            same = same && host(sg_h[k].state_win, S0.size()) == host(refs[4 * k + 3], S0.size());
        }
        same = same && host(d_go, (size_t) R * H * kGdpV) == host(d_go_ref, (size_t) R * H * kGdpV);
        std::printf("gdp segments in one launch: %s\n", same ? "each the bits of its own window" : "DIFFER");
        expect(same, "gdp_conv_prep_segs / gdp_scan_segs");
        own.insert(own.end(), {(void*) d_sg, (void*) d_abin, (void*) d_go, (void*) d_go_ref});
        for (void* p : own) cudaFree(p);
    }
    {   // a segment of one row leaves its history as gdp_conv_commit does; seg_of maps each row directly
        const int row0[4] = {0, 1, 4, 5}, rows[4] = {1, 3, 1, 4};
        GdpSeg sg_h[4], *d_sg = nullptr;
        std::vector<uint8_t> seg_of_h(9, 0);
        std::vector<float*> ref_h, ref_c, own = {dev(ab)};
        bool same = true;
        for (int k = 0; k < 4; ++k) {
            for (int r = 0; r < rows[k]; ++r) seg_of_h[(size_t) (row0[k] + r)] = (uint8_t) k;
            const size_t cn = (size_t) rows[k] * C;
            float *in = zeros<float>(cn), *cv = zeros<float>(cn), *abk = zeros<float>((size_t) rows[k] * ABW), *rh = dev(st0);
            float *rin = zeros<float>(cn), *rc = zeros<float>(cn), *hist = dev(st0);
            float* rab = dev(std::vector<float>(ab.begin() + (size_t) row0[k] * ABW, ab.begin() + (size_t) (row0[k] + rows[k]) * ABW));
            sg_h[k] = GdpSeg{hist, in, cv, abk, nullptr, nullptr, row0[k], rows[k]};
            gdp_conv_prep(d_proj + (size_t) row0[k] * ld, ld, d_w, rh, rows[k], s, rc, rin, rab, ABW, d_al, d_dt, nullptr);
            if (rows[k] == 1) gdp_conv_commit(rin, C, 0, rh, 1, 1, s, nullptr);
            ref_h.push_back(rh);
            ref_c.push_back(rc);
            own.insert(own.end(), {in, cv, abk, rin, rc, rh, rab, hist});
        }
        uint8_t* d_seg_of = dev(seg_of_h);
        cudaMalloc((void**) &d_sg, sizeof sg_h);
        cudaMemcpy(d_sg, sg_h, sizeof sg_h, cudaMemcpyHostToDevice);
        gdp_conv_prep_segs(d_proj, ld, d_w, 9, s, own[0], ABW, d_al, d_dt, d_sg, 4, GdpOff{}, nullptr, d_seg_of);
        for (int k = 0; k < 4; ++k) {
            same = same && host(sg_h[k].conv_state, st0.size()) == host(ref_h[(size_t) k], st0.size());
            same = same && host(sg_h[k].rec_conv, (size_t) rows[k] * C) == host(ref_c[(size_t) k], (size_t) rows[k] * C);
        }
        expect(same, "gdp_conv_prep_segs: one-row history in place and direct seg_of");
        cudaFree(d_seg_of);
        cudaFree(d_sg);
        for (void* p : own) cudaFree(p);
    }
    for (int W : {3072, 3075}) {   // batched row copies: aligned float4 path and odd-width scalar fallback
        const int NR = W == 3072 ? 16 : 5;
        auto src_h = rnd((size_t) NR * W, -1.f, 1.f, 91 + W);
        float* d_src = dev(src_h);
        std::vector<float*> bufs(NR), ptr_h(NR);
        for (int r = 0; r < NR; ++r) bufs[(size_t) r] = zeros<float>(W);
        for (int r = 0; r < NR; ++r) ptr_h[(size_t) r] = bufs[(size_t) ((r * 7 + 3) % NR)];
        float** d_ptrs = nullptr;
        cudaMalloc((void**) &d_ptrs, sizeof(float*) * NR);
        cudaMemcpy(d_ptrs, ptr_h.data(), sizeof(float*) * NR, cudaMemcpyHostToDevice);
        copy_rows_to_ptrs(d_src, d_ptrs, NR, W, nullptr);
        bool same = true;
        for (int r = 0; r < NR && same; ++r) {
            const auto got = host(ptr_h[(size_t) r], (size_t) W);
            same = std::equal(got.begin(), got.end(), src_h.begin() + (size_t) r * W);
        }
        expect(same, W == 3072 ? "copy_rows_to_ptrs" : "copy_rows_to_ptrs (scalar)");
        cudaFree(d_ptrs);
        for (float* p : bufs) cudaFree(p);
        cudaFree(d_src);
    }
    gdp_prep(d_conv, d_ab, ABW, d_al, d_dt, R, s, nullptr);
    gdp_scan(d_conv, d_ab, ABW, d_S, d_S, R, s, d_out, nullptr);
    const auto out = host(d_out, oref.size());
    expect(rel_err(out, oref, 1e-2) < 1e-3, "gdp_scan output");
    expect(rel_err(host(d_S, S.size()), S, 1e-2) < 1e-3, "gdp_scan state");

    {   // Rebuild the same state from partial windows at different offsets.
        float* committed = dev(S0);
        for (int r = 0; r < R; r += kRows - 1)
            gdp_commit(d_conv + (size_t) r * C, d_ab + (size_t) r * ABW, committed, 1, std::min(kRows - 1, R - r), s, nullptr);
        const auto got = host(committed, S.size());
        expect(got == host(d_S, S.size()), "gdp_commit: prefix splits are bitwise the full scan");
        double abs_err = 0;
        for (size_t i = 0; i < S.size(); ++i) abs_err = std::max(abs_err, std::fabs(got[i] - S[i]));
        std::printf("gdp_commit vs FP64: max abs %.2e, max relative %.2e\n", abs_err, rel_err(got, S, 0));
        expect(rel_err(got, S, 1e-2) < 1e-3, "gdp_commit vs FP64");
        cudaFree(committed);
    }
    // row by row from the same state: the same bits
    float* d_S1 = dev(S0);
    float* d_o1 = zeros<float>(oref.size());
    for (int r = 0; r < R; ++r)
        gdp_scan(d_conv + (size_t) r * C, d_ab + (size_t) r * ABW, ABW, d_S1, d_S1, 1, s,
                 d_o1 + (size_t) r * H * kGdpV, nullptr);
    expect(host(d_o1, oref.size()) == out, "gdp_scan row by row is bitwise the call");
    expect(host(d_S1, S.size()) == host(d_S, S.size()), "gdp_scan state row by row is bitwise the call");

    // Alternate the multi-row launch and its single-row tail on the same state.
    cudaMemcpy(d_S1, S0.data(), S0.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_o1, 0, oref.size() * sizeof(float));
    for (int r = 0; r < R; r += 4)
        gdp_scan(d_conv + (size_t) r * C, d_ab + (size_t) r * ABW, ABW, d_S1, d_S1, std::min(R - r, 4), s,
                 d_o1 + (size_t) r * H * kGdpV, nullptr);
    expect(host(d_o1, oref.size()) == out, "gdp_scan four-row windows and tail match the full scan");
    expect(host(d_S1, S.size()) == host(d_S, S.size()), "gdp_scan four-row windows and tail preserve state");

    float* d_initial = dev(S0);
    const auto clear_results = [&] {
        cudaMemset(d_S1, 0xff, S.size() * sizeof(float));
        cudaMemset(d_o1, 0xff, oref.size() * sizeof(float));
    };
    const auto check_inplace = [&](const float* state, const float* output, const char* name) {
        const auto a = host(state, S.size()), b = host(d_S1, S.size());
        const auto x = host(output, oref.size()), y = host(d_o1, oref.size());
        expect(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0 &&
                   std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0, name);
    };
    clear_results();
    gdp_scan(d_conv, d_ab, ABW, d_initial, d_S1, R, s, d_o1, nullptr);
    check_inplace(d_S, d_out, "gdp_scan in-place state and output match separate buffers");
    {   // the prompt scan: the inner products of gdp_gram and one reduction a row, the same recurrence (the sums associate differently)
        const int LW = ABW + H * s.rec_n();
        float* d_abw = zeros<float>((size_t) R * LW);
        cudaMemcpy2D(d_abw, (size_t) LW * 4, d_ab, (size_t) ABW * 4, (size_t) ABW * 4, R, cudaMemcpyDeviceToDevice);
        gdp_gram(d_conv, C, d_abw, LW, R, s, nullptr);
        float* d_S2 = dev(S0);
        float* d_o2 = zeros<float>(oref.size());
        gdp_scan_prompt(d_conv, C, d_abw, LW, d_S2, d_S2, R, s, d_o2, nullptr);
        clear_results();
        gdp_scan_prompt(d_conv, C, d_abw, LW, d_initial, d_S1, R, s, d_o1, nullptr);
        check_inplace(d_S2, d_o2, "gdp_scan_prompt in-place state and output match separate buffers");
        cudaFree(d_initial);
        report_error("prompt scan output", host(d_o2, oref.size()), oref);
        report_error("prompt scan state", host(d_S2, S.size()), S);
        expect(rel_err(host(d_o2, oref.size()), oref, 1e-2) < 1e-3, "gdp_scan_prompt output");
        expect(rel_err(host(d_S2, S.size()), S, 1e-2) < 1e-3, "gdp_scan_prompt state");
        std::printf("gdp_scan vs FP64: output %.2e state %.2e; gdp_scan_prompt: output %.2e state %.2e\n", rel_err(out, oref, 1e-2),
                    rel_err(host(d_S, S.size()), S, 1e-2), rel_err(host(d_o2, oref.size()), oref, 1e-2),
                    rel_err(host(d_S2, S.size()), S, 1e-2));
        cudaFree(d_abw), cudaFree(d_S2), cudaFree(d_o2);
    }

    // the gated group norm
    auto gate = rnd((size_t) R * ld, -2, 2, 28), gw = rnd((size_t) H * kGdpV, 0.5f, 1.5f, 29);
    float *d_g = dev(gate), *d_gw = dev(gw), *d_y = zeros<float>(oref.size());
    const size_t gq = (size_t) R * H * kGdpV / 32 * 36;
    uint8_t *d_gq = zeros<uint8_t>(gq), *d_gqr = zeros<uint8_t>(gq);
    gdp_gate_norm(d_out, d_g, ld, d_gw, 1e-5f, R, s, d_y, d_gq, GdpCodes::Q8_1, nullptr);
    cudaStream_t qs;
    cudaStreamCreate(&qs);
    basalt::kernels::native_quantize_q8_1(d_y, d_gqr, H * kGdpV, R, qs);
    cudaStreamSynchronize(qs);
    cudaStreamDestroy(qs);
    expect(host(d_gq, gq) == host(d_gqr, gq), "gdp_gate_norm: q8_1 codes are native_quantize_q8_1's bits");
    namespace mx = basalt::prefill::mxfp8;
    const int width = H * kGdpV;
    const size_t nb = mx::act_bytes(R, width);
    gdp_gate_norm(d_out, d_g, ld, d_gw, 1e-5f, R, s, nullptr, d_gq, GdpCodes::MXFP8, nullptr);
    mx::quantize_tokens(d_y, R, width, width, d_gqr, nullptr);
    expect(host(d_gq, nb) == host(d_gqr, nb), "gdp_gate_norm: MXFP8 codes and scales match quantize_tokens");
    cudaFree(d_gq);
    cudaFree(d_gqr);
    std::vector<double> yref(oref.size());
    for (int r = 0; r < R; ++r)
        for (int h = 0; h < H; ++h) {
            double t[kGdpV], ss = 0;
            for (int v = 0; v < kGdpV; ++v) {
                const double g = gate[(size_t) r * ld + h * kGdpV + v];
                t[v] = out[((size_t) r * H + h) * kGdpV + v] * g * sig(g);
                ss += t[v] * t[v];
            }
            for (int v = 0; v < kGdpV; ++v) yref[((size_t) r * H + h) * kGdpV + v] = t[v] / std::sqrt(ss / kGdpV + 1e-5) * gw[h * kGdpV + v];
        }
    expect(rel_err(host(d_y, yref.size()), yref, 1e-2) < 1e-4, "gdp_gate_norm");

    // microbench: a 2,048-row chunk of the release's 24 heads
    GdpShape full;
    const int RB = 2048, CB = full.conv_cols(), AB = full.heads * (1 + full.n);
    float *b_conv = dev(rnd((size_t) RB * CB, -1, 1, 30)), *b_ab = dev(rnd((size_t) RB * AB, -2, 2, 31));
    float *b_al = dev(rnd(full.heads, -1, 1, 32)), *b_dt = dev(rnd(full.heads, -1, 1, 33));
    float *b_S = zeros<float>((size_t) full.heads * kGdpV * kGdpK), *b_o = zeros<float>((size_t) RB * full.heads * kGdpV);
    gdp_prep(b_conv, b_ab, AB, b_al, b_dt, RB, full, nullptr);
    std::printf("bench gdp_prep 2048 rows x 24 heads: %.0f us\n",
                time_us([&] { gdp_prep(b_conv, b_ab, AB, b_al, b_dt, RB, full, nullptr); }, 5));
    std::printf("bench gdp_scan 2048 rows x 24 heads: %.0f us\n",
                time_us([&] { gdp_scan(b_conv, b_ab, AB, b_S, b_S, RB, full, b_o, nullptr); }, 5));
    {
        const int LW = AB + full.heads * full.rec_n();
        float* b_abw = zeros<float>((size_t) RB * LW);
        cudaMemcpy2D(b_abw, (size_t) LW * 4, b_ab, (size_t) AB * 4, (size_t) AB * 4, RB, cudaMemcpyDeviceToDevice);
        gdp_gram(b_conv, CB, b_abw, LW, RB, full, nullptr);
        const double gram = time_us([&] { gdp_gram(b_conv, CB, b_abw, LW, RB, full, nullptr); }, 5);
        const double scan = time_us([&] { gdp_scan_prompt(b_conv, CB, b_abw, LW, b_S, b_S, RB, full, b_o, nullptr); }, 5);
        const int records = full.heads * full.rec_n();
        const double gram_bytes = 4. * RB * (full.q_cols() + full.k_cols() + records);
        const double scan_bytes = 4. * (RB * (CB + records + full.out_cols()) + 2 * full.out_cols() * kGdpK);
        std::printf("bench gdp_gram 2048 rows x 24 heads: %.1f us, %.0f effective GB/s\n", gram, gram_bytes / (gram * 1000.));
        std::printf("bench gdp_scan_prompt 2048 rows x 24 heads: %.1f us, %.0f effective GB/s\n", scan, scan_bytes / (scan * 1000.));
        cudaFree(b_abw);
    }
    for (void* p : {(void*) d_proj, (void*) d_w, (void*) d_st0, (void*) d_ab, (void*) d_al, (void*) d_dt, (void*) d_conv,
                    (void*) d_S, (void*) d_out, (void*) d_S1, (void*) d_o1, (void*) d_g, (void*) d_gw, (void*) d_y,
                    (void*) b_conv, (void*) b_ab, (void*) b_al, (void*) b_dt, (void*) b_S, (void*) b_o})
        cudaFree(p);
}

#include "kernels_parity_sdsa.inc"

// The top-k of long rows over several blocks: the keys the reference takes, in position order, and the same keys as one block
// a row (`wide` rows fill any card, so those take the whole-row kernel).
void test_topk_split() {
    const int top_k = 2048, wide = 512;
    const int64_t LK = 200000;
    struct Case {
        const char* name;
        int64_t n;
        int kind;
    };
    for (const Case cs : {Case{"random", 200000, 0}, Case{"ties", 150001, 1}, Case{"ties above the rest", 66000, 2},
                          Case{"two chunks", 40000, 0}, Case{"one chunk", 20000, 0}}) {
        auto v = rnd((size_t) LK, -1, 1, 70 + cs.kind);
        if (cs.kind == 1)
            for (auto& x : v) x = std::floor(x * 8.f) / 8.f;
        if (cs.kind == 2)
            for (size_t i = 0; i < v.size(); i += 13) v[i] = 2.f;
        float* d_s = dev(v);
        const std::vector<int32_t> p1(1, (int32_t) (cs.n - 1)), pw(wide, (int32_t) (cs.n - 1));
        int32_t *d_p1 = dev(p1), *d_pw = dev(pw);
        int32_t *d_a = zeros<int32_t>(top_k), *d_b = zeros<int32_t>((size_t) wide * top_k);
        void* scr = zeros<uint8_t>(idx_topk_scratch_bytes(1, top_k, LK));
        idx_topk(d_s, 0, d_p1, 1, top_k, LK, d_a, scr, nullptr);
        idx_topk(d_s, 0, d_pw, wide, top_k, LK, d_b, nullptr, nullptr);
        cudaDeviceSynchronize();
        const auto a = host(d_a, (size_t) top_k), b = host(d_b, (size_t) wide * top_k);
        std::vector<int> k((size_t) cs.n);
        std::iota(k.begin(), k.end(), 0);
        std::stable_sort(k.begin(), k.end(), [&](int x, int y) { return v[(size_t) x] > v[(size_t) y]; });
        k.resize(top_k);
        std::sort(k.begin(), k.end());
        bool one = true;
        for (int r = 0; r < wide; ++r) one = one && std::equal(a.begin(), a.end(), b.begin() + (size_t) r * top_k);
        expect(std::equal(k.begin(), k.end(), a.begin()), (std::string("idx_topk over blocks matches the reference: ") + cs.name).c_str());
        expect(one, (std::string("idx_topk over blocks is the whole-row kernel's: ") + cs.name).c_str());
        for (void* p : {(void*) d_s, (void*) d_p1, (void*) d_pw, (void*) d_a, (void*) d_b, scr}) cudaFree(p);
    }
}

// ---- 4. the vision glue ---------------------------------------------------------------------------------------------
void test_vision() {
    const int gx = 6, gy = 4, rows = gx * gy, heads = 2, hd = 64;
    const float theta = 10000.f;
    auto qkv = rnd((size_t) rows * 3 * heads * hd, -2, 2, 61);
    float* d_qkv = dev(qkv);
    uint16_t *d_q = zeros<uint16_t>((size_t) rows * heads * hd), *d_k = zeros<uint16_t>((size_t) rows * heads * hd),
             *d_v = zeros<uint16_t>((size_t) rows * heads * hd);
    v_qkv_rope(d_qkv, rows, gx, heads, hd, theta, d_q, d_k, d_v, nullptr);
    const auto q = host(d_q, (size_t) rows * heads * hd), v = host(d_v, (size_t) rows * heads * hd);
    // pair i of a head: (2i, 2i + 1); the first half of the pairs turn by the row, the second by the column, frequency
    // theta^(-2m / hd) with m = 2i (first half) or 2(i - half) + 1 (second half)
    double qerr = 0, verr = 0;
    const int half = hd / 4;
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h)
            for (int i = 0; i < hd / 2; ++i) {
                const int m = i < half ? 2 * i : 2 * (i - half) + 1;
                const double f = std::pow((double) theta, -2.0 * m / hd), a = (i < half ? r / gx : r % gx) * f;
                const double x0 = qkv[(size_t) r * 3 * heads * hd + h * hd + 2 * i], x1 = qkv[(size_t) r * 3 * heads * hd + h * hd + 2 * i + 1];
                const double y0 = x0 * std::cos(a) - x1 * std::sin(a), y1 = x0 * std::sin(a) + x1 * std::cos(a);
                const size_t at = ((size_t) r * heads + h) * hd + 2 * i;
                qerr = std::max({qerr, std::fabs(bf16(q[at]) - y0), std::fabs(bf16(q[at + 1]) - y1)});
                verr = std::max(verr, (double) std::fabs(bf16(v[at]) - qkv[(size_t) r * 3 * heads * hd + 2 * heads * hd + h * hd + 2 * i]));
            }
    expect(qerr < 0.02 && verr < 0.01, "v_qkv_rope");

    auto s = rnd(5 * 77, -8, 8, 62);
    float* d_s = dev(s);
    uint16_t* d_p = zeros<uint16_t>(s.size());
    v_softmax_bf16(d_s, 5, 77, d_p, nullptr);
    const auto p = host(d_p, s.size());
    double perr = 0;
    for (int r = 0; r < 5; ++r) {
        double mx = -1e300, sum = 0;
        for (int i = 0; i < 77; ++i) mx = std::max(mx, (double) s[r * 77 + i]);
        for (int i = 0; i < 77; ++i) sum += std::exp(s[r * 77 + i] - mx);
        for (int i = 0; i < 77; ++i) perr = std::max(perr, std::fabs(bf16(p[r * 77 + i]) - std::exp(s[r * 77 + i] - mx) / sum));
    }
    expect(perr < 4e-3, "v_softmax_bf16");

    // unfold: merged row (y, x) holds, for each channel c, the patches (2y + dy, 2x + dx) at c * 4 + dy * 2 + dx
    const int w = 8;
    std::vector<uint16_t> xin((size_t) rows * w);
    for (size_t i = 0; i < xin.size(); ++i) xin[i] = (uint16_t) i;
    uint16_t* d_x = dev(xin);
    uint16_t* d_u = zeros<uint16_t>(xin.size());
    v_unfold2(d_x, gx, gy, w, d_u, nullptr);
    const auto u = host(d_u, xin.size());
    bool ok = true;
    for (int y = 0; y < gy / 2; ++y)
        for (int x = 0; x < gx / 2; ++x)
            for (int c = 0; c < w; ++c)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        ok = ok && u[((size_t) y * (gx / 2) + x) * 4 * w + c * 4 + dy * 2 + dx] ==
                                       xin[((size_t) (2 * y + dy) * gx + 2 * x + dx) * w + c];
    expect(ok, "v_unfold2");

    auto gu = rnd(3 * 2 * 40, -4, 4, 63);
    float* d_gu = dev(gu);
    uint16_t* d_h = zeros<uint16_t>(3 * 40);
    v_swiglu(d_gu, 3, 40, d_h, nullptr);
    const auto hh = host(d_h, 3 * 40);
    double herr = 0;
    for (int r = 0; r < 3; ++r)
        for (int i = 0; i < 40; ++i) {
            const double g = gu[r * 80 + i], ref = g * sig(g) * gu[r * 80 + 40 + i];
            herr = std::max(herr, std::fabs(bf16(hh[r * 40 + i]) - ref) / (std::fabs(ref) + 1e-2));
        }
    expect(herr < 8e-3, "v_swiglu");
    for (void* x : {(void*) d_qkv, (void*) d_q, (void*) d_k, (void*) d_v, (void*) d_s, (void*) d_p, (void*) d_x, (void*) d_u,
                    (void*) d_gu, (void*) d_h})
        cudaFree(x);
}


// The head's 2-bit screen (mx_screen_top1) and its exact rows (native_mxfp8_mmvq_rows) against the full MXFP8 head.
void test_head_screen() {
    constexpr int K = 3072, N = 32768, kBlk = 132;
    std::mt19937 g(77);
    std::vector<uint8_t> head((size_t) N * (K / 128) * kBlk);
    std::vector<float> deq((size_t) N * K);
    auto e4m3 = [](uint8_t c) {
        const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
        const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
        return s ? -v : v;
    };
    for (int r = 0; r < N; ++r)
        for (int b = 0; b < K / 128; ++b) {
            uint8_t* blk = head.data() + ((size_t) r * (K / 128) + b) * kBlk;
            for (int j = 0; j < 4; ++j) blk[j] = (uint8_t) (118 + g() % 4);
            for (int i = 0; i < 128; ++i) {
                uint8_t c;
                do c = (uint8_t) (g() & 0xff); while ((c & 0x7f) == 0x7f || ((c >> 3) & 15) > 9);
                blk[4 + i] = c;
                deq[(size_t) r * K + b * 128 + i] = std::ldexp(1.0f, blk[i / 32] - 127) * e4m3(c);
            }
        }
    cudaStream_t st;
    cudaStreamCreate(&st);
    uint8_t* d_head = dev(head);
    const size_t sb = basalt::kernels::mx_screen_bytes(K, N), scr = basalt::kernels::mx_screen_scratch_bytes(N);
    uint8_t *d_screen = zeros<uint8_t>(sb), *d_scr = zeros<uint8_t>(scr);
    basalt::kernels::mx_screen_pack(d_head, K, N, d_screen, st);
    float* d_y = zeros<float>(N);
    uint8_t* d_xq = zeros<uint8_t>((size_t) K / 32 * 36);
    int32_t* d_id = zeros<int32_t>(1);
    float* d_lp = zeros<float>(1);
    int* d_list = zeros<int>(64);
    int* d_cnt = zeros<int>(1);
    float* d_ex = zeros<float>(64);
    int found = 0, trials = 0, rows_same = 1;
    double worst_lp = 0;
    for (int t = 0; t < 24; ++t) {
        // an activation near row `plant` (a confident pick) or, every fourth, a random one
        const int plant = (int) (g() % N);
        auto x = rnd(K, -1, 1, 900 + t);
        if (t % 4) for (int i = 0; i < K; ++i) x[i] = 0.3f * x[i] + deq[(size_t) plant * K + i] * 40.0f;
        float* d_x = dev(x);
        basalt::kernels::native_quantize_q8_1(d_x, d_xq, K, 1, st);
        basalt::kernels::native_mxfp8_mmvq(d_head, d_xq, d_y, K, N, 1, st);
        cudaStreamSynchronize(st);
        const auto y = host(d_y, N);
        int best = 0;
        for (int r = 1; r < N; ++r) if (y[r] > y[best]) best = r;
        double mx = y[best], sum = 0;
        for (int r = 0; r < N; ++r) sum += std::exp((double) y[r] - mx);
        std::vector<int> list(64);
        for (int& v : list) v = (int) (g() % N);
        const int cnt = 40;
        cudaMemcpy(d_list, list.data(), 64 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_cnt, &cnt, 4, cudaMemcpyHostToDevice);
        basalt::kernels::native_mxfp8_mmvq_rows(d_head, d_xq, K, d_list, d_cnt, 64, 1, d_ex, st);
        cudaStreamSynchronize(st);
        const auto ex = host(d_ex, 64);
        for (int i = 0; i < cnt; ++i) rows_same &= std::memcmp(&ex[i], &y[list[i]], 4) == 0;
        basalt::kernels::mx_screen_top1(d_screen, d_head, d_xq, K, N, nullptr, d_scr, d_id, nullptr, d_lp, st);
        cudaStreamSynchronize(st);
        const int id = host(d_id, 1)[0];
        const float lp = host(d_lp, 1)[0];
        ++trials;
        found += id == best;
        if (id == best) worst_lp = std::max(worst_lp, std::fabs(lp - (-std::log(sum))));
        if (t % 4) expect(id == best, "mx_screen_top1: a confident pick is the head's argmax");
        cudaFree(d_x);
    }
    std::printf("head screen: %d/%d picks the full head's, log prob within %.2e; listed rows %s\n", found, trials, worst_lp,
                rows_same ? "the bits of the head" : "DIFFER");
    expect(rows_same, "native_mxfp8_mmvq_rows: the bits of native_mxfp8_mmvq");
    {   // rows rewritten in place and repacked: the copy a whole pack of the new head makes
        std::vector<uint8_t> h2(head.rbegin(), head.rend());   // another head of the same size
        const int64_t rb = K / 128 * kBlk, row0 = 1000, n = 37;
        uint8_t* d_h2 = dev(h2);
        uint8_t *d_s2 = zeros<uint8_t>(sb), *d_s3 = zeros<uint8_t>(sb);
        basalt::kernels::mx_screen_pack(d_h2, K, N, d_s2, st);
        std::copy(head.begin() + row0 * rb, head.begin() + (row0 + n) * rb, h2.begin() + row0 * rb);
        cudaMemcpyAsync(d_h2 + row0 * rb, d_head + row0 * rb, (size_t) (n * rb), cudaMemcpyDeviceToDevice, st);
        basalt::kernels::mx_screen_pack_rows(d_h2, K, N, row0, n, d_s2, st);
        basalt::kernels::mx_screen_pack(d_h2, K, N, d_s3, st);
        cudaStreamSynchronize(st);
        const auto a = host(d_s2, sb), b = host(d_s3, sb);
        const bool same = std::memcmp(a.data(), b.data(), sb) == 0;
        std::printf("head screen: rows repacked in place %s\n", same ? "the whole pack's bytes" : "DIFFER");
        expect(same, "mx_screen_pack_rows: the bytes of a whole pack");
        for (void* p : {(void*) d_h2, (void*) d_s2, (void*) d_s3}) cudaFree(p);
    }
    for (void* p : {(void*) d_head, (void*) d_screen, (void*) d_scr, (void*) d_y, (void*) d_xq, (void*) d_id, (void*) d_lp,
                    (void*) d_list, (void*) d_cnt, (void*) d_ex})
        cudaFree(p);
    cudaStreamDestroy(st);
}


void run_batch_exact_bench() {
    const int NR = 64, W = 3072;
    const GdpShape gs{24, 3, 4};
    const int H = gs.heads, C = gs.conv_cols(), ABW = gs.heads * (1 + gs.n);
    float *src = zeros<float>((size_t) NR * W), *dst = zeros<float>((size_t) NR * W), **d_ptrs = nullptr;
    std::vector<float*> ptrs(NR);
    for (int r = 0; r < NR; ++r) ptrs[(size_t) r] = dst + (size_t) r * W;
    cudaMalloc((void**) &d_ptrs, sizeof(float*) * NR);
    cudaMemcpy(d_ptrs, ptrs.data(), sizeof(float*) * NR, cudaMemcpyHostToDevice);
    const double cp_us = time_us([&] { copy_rows_to_ptrs(src, d_ptrs, NR, W, nullptr); }, 100);
    std::printf("bench copy_rows_to_ptrs 64 x 3072: %.2f us (%.1f GB/s)\n", cp_us, 2.0 * NR * W * 4 / (cp_us * 1e3));
    float *st = zeros<float>((size_t) NR * kStreams * W), *up = zeros<float>((size_t) NR * W), *wn = dev(std::vector<float>(W, 1.f));
    float *lg = dev(std::vector<float>(kStreams, 0.f));
    StreamRead rd[2] = {{lg, wn, dst, nullptr}, {lg, wn, src, nullptr}};
    const double st_us = time_us([&] { stream_step(st, up, nullptr, lg, lg, 1.f, rd, 2, 1e-6f, NR, W, nullptr); }, 100);
    const double st_bytes = (double) (NR * W * (2 * kStreams + 3) + 2 * W + 3 * kStreams) * 4;
    std::printf("bench stream_step 64 rows (write + 2 reads): %.2f us (%.1f GB/s)\n", st_us, st_bytes / (st_us * 1e3));
    float *pr = zeros<float>((size_t) NR * C), *cw = zeros<float>((size_t) 4 * C), *abi = zeros<float>((size_t) NR * ABW);
    float *al = zeros<float>(H), *dt = zeros<float>(H), *hs = zeros<float>((size_t) NR * 3 * C), *rc = zeros<float>((size_t) NR * C), *ra = zeros<float>((size_t) NR * ABW);
    std::vector<GdpSeg> sg_h(NR);
    std::vector<uint8_t> so_h(NR);
    for (int r = 0; r < NR; ++r) {
        so_h[(size_t) r] = (uint8_t) r;
        sg_h[(size_t) r] = GdpSeg{hs + (size_t) r * 3 * C, nullptr, rc + (size_t) r * C, ra + (size_t) r * ABW, nullptr, nullptr, r, 1};
    }
    GdpSeg* d_sg = nullptr;
    cudaMalloc((void**) &d_sg, sizeof(GdpSeg) * NR);
    cudaMemcpy(d_sg, sg_h.data(), sizeof(GdpSeg) * NR, cudaMemcpyHostToDevice);
    uint8_t* d_so = dev(so_h);
    const double gp_us = time_us([&] { gdp_conv_prep_segs(pr, C, cw, NR, gs, abi, ABW, al, dt, d_sg, NR, GdpOff{}, nullptr, d_so); }, 100);
    const double gp_bytes = (double) (NR * (8 * C + 2 * ABW) + 4 * C) * 4;
    std::printf("bench gdp_conv_prep_segs 64 x 1 segs (v4 + seg_of): %.2f us (%.1f GB/s)\n", gp_us, gp_bytes / (gp_us * 1e3));
    for (void* p : {(void*) src, (void*) dst, (void*) d_ptrs, (void*) st, (void*) up, (void*) wn, (void*) lg,
                    (void*) pr, (void*) cw, (void*) abi, (void*) al, (void*) dt, (void*) hs, (void*) rc, (void*) ra, (void*) d_sg, (void*) d_so})
        cudaFree(p);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mistral5_kernels_parity: no GPU\n");
        return 1;
    }
    try {
        test_residual(expect);
        test_peer_product(expect);
        test_peer_tiles(expect);
        expect(test_latent_combine(), "latent_combine: weighted rows, normalization and offset");
        expect(test_moe_ring(), "moe_ring host visibility, masks and abort");
        test_gdp();
        expect(test_gate_norm_projection(), "gate norm and output projection as programmatic dependents");
        expect(test_scan_bits(), "gdp_scan_prompt seeded state and output");
        test_gdp_commit();
        test_idx_batch();
        test_sdsa(KvFmt::Fp8);
        test_sdsa(KvFmt::Int8);
        test_topk_split();
        test_vision();
        test_head_screen();
        if (do_bench) {
            run_batch_exact_bench();
            decode_bench_detail::run_decode_grouped_bench();
            mma_peak_detail::run_mma_peak_bench();
            prefill_bench_detail::run_prompt_prefill_bench();
        }
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf(g_fail ? "mistral5_kernels_parity: %d failed\n" : "mistral5_kernels_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
