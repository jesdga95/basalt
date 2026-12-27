// src/models/mistral5/kernels/kernels_parity.cpp - GPU parity of the Mistral 5 kernels (basalt/models/mistral5/kernels.hpp)
// against FP64 host references, the row-independence every kernel promises (a row's bits the same whether it runs alone,
// in a window or in a chunk), and one microbench line each for the kernels a prompt chunk spends its time in:
//   1. the wide residual: stream_step (write, reads, q8_1 codes); the glue: relu2, relu2_q8_1, latent_combine, mtp_concat
//   2. the DeltaProduct: gdp_conv, gdp_prep and gdp_scan (one call against row by row, bitwise),
//      gdp_gate_norm
//   3. the sparse MQA: kv_store (FP8, int8) and sdsa_attend over the stored rows; idx_prepare, idx_scores, idx_topk
//   4. the vision tower: v_rms_f16, v_qkv_rope, v_attention, v_unfold2, v_swiglu, v_gelu_f16
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "bench_mma_peak.hpp"
#include "conv_prompt_parity.hpp"
#include "decode_bench.hpp"
#include "kernel_test.hpp"
#include "latent_parity.hpp"
#include "residual_parity.hpp"
#include "scan_parity.hpp"
#include "moe_ring_parity.hpp"
#include "prompt_prefill_bench.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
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

// ---- 3. the sparse MQA ------------------------------------------------------------------------------------------------
// The value of element i of part (0 key, 1 value) of a host copy of a cache row.
double kv_host(const uint8_t* row, int part, int i, KvFmt f) {
    float s;
    std::memcpy(&s, row + 2 * kSdsaHeadDim + 4 * (part * 2 + (i >> 7)), 4);
    const uint8_t c = row[part * 256 + i];
    return (f == KvFmt::Fp8 ? e4m3(c) : (float) (int8_t) c) * (double) s;
}

void test_sdsa(KvFmt fmt) {
    const char* tag = fmt == KvFmt::Fp8 ? "fp8" : "int8";
    const int P = 300, heads = 16, D = kSdsaHeadDim, topk = 64, R = 6;
    const int64_t ld = 2 * D + 32;
    auto kv = rnd((size_t) P * ld, -3, 3, 41);
    std::vector<int32_t> pos(P);
    std::iota(pos.begin(), pos.end(), 0);
    SdsaCache c;
    c.fmt = fmt;
    c.kv = zeros<uint8_t>((size_t) P * kv_row_bytes(fmt));
    c.idx = zeros<uint8_t>((size_t) P * kIdxRowBytes);
    float* d_kv = dev(kv);
    int32_t* d_pos = dev(pos);
    kv_store(d_kv, d_kv + D, ld, d_pos, P, c, nullptr);
    const auto rows = host(c.kv, (size_t) P * kv_row_bytes(fmt));
    double qerr = 0;
    for (int p = 0; p < P; ++p)
        for (int part = 0; part < 2; ++part)
            for (int i = 0; i < D; ++i) {
                const double ref = kv[(size_t) p * ld + part * D + i];
                qerr = std::max(qerr, std::fabs(kv_host(rows.data() + (size_t) p * kv_row_bytes(fmt), part, i, fmt) - ref));
            }
    std::printf("kv_store %s: max |stored - value| %.4f\n", tag, qerr);
    expect(qerr < (fmt == KvFmt::Fp8 ? 0.26 : 0.013), "kv_store rounding");

    // rows at the last positions, a selection of every other key for the rows past top_k
    std::vector<int32_t> qpos = {3, 63, 64, 150, 298, 299};
    auto q = rnd((size_t) R * heads * D, -1, 1, 42);
    std::vector<int32_t> sel((size_t) R * topk, 0);
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < topk; ++j) sel[(size_t) r * topk + j] = std::min(j * 2, qpos[r]);
    float* d_q = dev(q);
    int32_t *d_qp = dev(qpos), *d_sel = dev(sel);
    const float scale = 1.0f / 16.0f;
    constexpr int64_t score_cap = (int64_t) R * P;
    void* scr = zeros<uint8_t>(std::max(score_cap * sizeof(float), attn_scratch_bytes(R, heads, topk, P)));
    float* d_o = zeros<float>((size_t) R * heads * D);
    sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, P, scr, d_o, nullptr);
    const auto o = host(d_o, (size_t) R * heads * D);
    std::vector<double> oref(o.size());
    for (int r = 0; r < R; ++r) {
        std::vector<int> keys;
        if (qpos[r] + 1 > topk) keys.assign(sel.begin() + (size_t) r * topk, sel.begin() + (size_t) (r + 1) * topk);
        else for (int k = 0; k <= qpos[r]; ++k) keys.push_back(k);
        for (int h = 0; h < heads; ++h) {
            std::vector<double> sc(keys.size());
            double mx = -1e300;
            for (size_t j = 0; j < keys.size(); ++j) {
                const uint8_t* row = rows.data() + (size_t) keys[j] * kv_row_bytes(fmt);
                double d = 0;
                for (int i = 0; i < D; ++i) d += bf16_round(q[((size_t) r * heads + h) * D + i]) * kv_host(row, 0, i, fmt);
                sc[j] = d * scale;
                mx = std::max(mx, sc[j]);
            }
            double sum = 0;
            for (double& v : sc) sum += (v = std::exp(v - mx));
            for (int i = 0; i < D; ++i) {
                double a = 0;
                for (size_t j = 0; j < keys.size(); ++j)
                    a += sc[j] * kv_host(rows.data() + (size_t) keys[j] * kv_row_bytes(fmt), 1, i, fmt);
                oref[((size_t) r * heads + h) * D + i] = a / sum;
            }
        }
    }
    // the query rounds to BF16 and each probability x value scale to BF16: a few parts in a thousand of the values' scale
    const double aerr = rel_err(o, oref, 1.0);
    std::printf("sdsa_attend %s: max rel err %.2e\n", tag, aerr);
    // each row alone: the same bits
    bool same = true;
    for (int r = 0; r < R; ++r) {
        sdsa_attend(d_q + (size_t) r * heads * D, (int64_t) heads * D, d_qp + r, d_sel + (size_t) r * topk, 1, heads, topk,
                    scale, c, P, scr, d_o, nullptr);
        const auto one = host(d_o, (size_t) heads * D);
        same = same && std::equal(one.begin(), one.end(), o.begin() + (size_t) r * heads * D);
    }
    expect(same, "sdsa_attend row alone is bitwise the window");
    // a prompt chunk's rows: one block a row over all its keys, against the same reference and the chunked kernel
    {
        float* d_o2 = zeros<float>((size_t) R * heads * D);
        sdsa_attend_rows(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, d_o2, nullptr);
        const auto o2 = host(d_o2, (size_t) R * heads * D);
        const double rerr = rel_err(o2, oref, 1.0);
        std::vector<double> ow(o.begin(), o.end());
        const double werr = rel_err(o2, ow, 1.0);
        std::printf("sdsa_attend_rows %s: max rel err %.2e, against the chunked kernel %.2e\n", tag, rerr, werr);
        expect(rerr <= aerr * 1.05 + 1e-6 && werr < 1e-5, "sdsa_attend_rows");
    }

    // the indexer: keys and queries prepared, scores against FP64 over the stored codes, the top-k of those scores
    if (fmt == KvFmt::Fp8) {
        const int ih = 4, itop = 32;
        auto kw = rnd((size_t) P * (kIdxDim + ih), -2, 2, 43), kn = rnd(kIdxDim, 0.5f, 1.5f, 44), kb = rnd(kIdxDim, -0.1f, 0.1f, 45);
        auto iq = rnd((size_t) P * ih * kIdxDim, -2, 2, 46);
        float *d_kw = dev(kw), *d_kn = dev(kn), *d_kb = dev(kb), *d_iq = dev(iq);
        float *d_qf = zeros<float>((size_t) P * ih * kIdxDim), *d_qw = zeros<float>((size_t) P * ih);
        idx_prepare(d_iq, d_kw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_pos, P, ih, 0.125f, c, d_qf, d_qw, nullptr);
        const auto irow = host(c.idx, (size_t) P * kIdxRowBytes);
        const auto qf = host(d_qf, (size_t) P * ih * kIdxDim), qw = host(d_qw, (size_t) P * ih);
        const int64_t lds = P;
        float* d_sc = zeros<float>((size_t) P * lds);
        idx_scores(d_qf, d_qw, d_pos, P, ih, itop, c, P, d_sc, lds, nullptr);
        const auto sc = host(d_sc, (size_t) P * lds);
        std::vector<double> sref, sgot;
        for (int r = itop; r < P; r += 17)
            for (int k = 0; k <= r; ++k) {
                const uint8_t* row = irow.data() + (size_t) k * kIdxRowBytes;
                float ks;
                std::memcpy(&ks, row + kIdxDim, 4);
                double s = 0;
                for (int h = 0; h < ih; ++h) {
                    double d = 0;
                    for (int i = 0; i < kIdxDim; ++i) d += (double) qf[((size_t) r * ih + h) * kIdxDim + i] * e4m3(row[i]);
                    s += qw[(size_t) r * ih + h] * std::max(d, 0.0) * ks;
                }
                sref.push_back(s);
                sgot.push_back(sc[(size_t) r * lds + k]);
            }
        expect(rel_err(std::vector<float>(sgot.begin(), sgot.end()), sref, 1e-1) < 1e-4, "idx_scores");
        {   // a row alone: the same bits
            float* d_one = zeros<float>((size_t) lds);
            bool same_s = true;
            for (int r = itop; r < P; r += 37) {
                idx_scores(d_qf + (size_t) r * ih * kIdxDim, d_qw + (size_t) r * ih, d_pos + r, 1, ih, itop, c, P, d_one, lds, nullptr);
                const auto one = host(d_one, (size_t) r + 1);
                same_s = same_s && std::equal(one.begin(), one.end(), sc.begin() + (size_t) r * lds);
            }
            expect(same_s, "idx_scores row alone is bitwise the window");
            cudaFree(d_one);
        }
        int32_t* d_isel = zeros<int32_t>((size_t) P * itop);
        idx_topk(d_sc, lds, d_pos, P, itop, P, d_isel, nullptr, nullptr);
        const auto isel = host(d_isel, (size_t) P * itop);
        bool ok = true;
        for (int r = itop; r < P; ++r) {   // the larger score first, the lower position on a tie, in position order
            std::vector<int> k(r + 1);
            std::iota(k.begin(), k.end(), 0);
            std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return sc[(size_t) r * lds + a] > sc[(size_t) r * lds + b]; });
            k.resize(itop);
            std::sort(k.begin(), k.end());
            ok = ok && std::equal(k.begin(), k.end(), isel.begin() + (size_t) r * itop);
        }
        expect(ok, "idx_topk");
        {   // the caches in one range, a position's cells side by side (SdsaCache::cs): the same bits as packed rows
            const int64_t kvb = ((int64_t) kv_row_bytes(fmt) + 15) / 16 * 16, cs = kvb + ((int64_t) kIdxRowBytes + 15) / 16 * 16 + 48;
            uint8_t* range = zeros<uint8_t>((size_t) P * cs);
            SdsaCache c2;
            c2.fmt = fmt, c2.kv = range, c2.idx = range + kvb, c2.cs = cs;
            kv_store(d_kv, d_kv + D, ld, d_pos, P, c2, nullptr);
            idx_prepare(d_iq, d_kw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_pos, P, ih, 0.125f, c2, d_qf, d_qw, nullptr);
            float *d_o3 = zeros<float>((size_t) R * heads * D), *d_o4 = zeros<float>((size_t) R * heads * D);
            float* d_sc2 = zeros<float>((size_t) P * lds);
            sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c2, P, scr, d_o3, nullptr);
            sdsa_attend_rows(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c2, d_o4, nullptr);
            idx_scores(d_qf, d_qw, d_pos, P, ih, itop, c2, P, d_sc2, lds, nullptr);
            sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, P, scr, d_o, nullptr);   // packed again
            const auto o3 = host(d_o3, (size_t) R * heads * D), o4 = host(d_o4, (size_t) R * heads * D), op = host(d_o, (size_t) R * heads * D);
            float* d_o5 = zeros<float>((size_t) R * heads * D);
            sdsa_attend_rows(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, d_o5, nullptr);
            const auto o5 = host(d_o5, (size_t) R * heads * D), sc2 = host(d_sc2, (size_t) P * lds);
            // a launch's rows from a table of caches (as a batch's conversations): each row the same bits
            const uint8_t* tab_h[64];
            for (int r = 0; r < R; ++r) tab_h[r] = c2.kv;
            const uint8_t** tab = nullptr;
            cudaMalloc((void**) &tab, sizeof(void*) * (size_t) R);
            cudaMemcpy(tab, tab_h, sizeof(void*) * (size_t) R, cudaMemcpyHostToDevice);
            float* d_o6 = zeros<float>((size_t) R * heads * D);
            SdsaCache none = c2;
            none.kv = nullptr;
            sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, none, P, scr, d_o6, nullptr, tab);
            const bool rows_same = host(d_o6, (size_t) R * heads * D) == o3;
            std::printf("sdsa_attend with a row table: %s\n", rows_same ? "the same bits" : "DIFFER");
            expect(rows_same, "sdsa_attend row table");
            // Prepared random queries and both cache layouts. Check the selected rows through final attention,
            // not just as a set: every split must reproduce the corresponding independent attention's bits.
            const IdxSeg segs[] = {{&c, 0, 1, 64}, {&c2, 1, 2, 128}, {&c, 3, 3, P}};
            int32_t* picks = zeros<int32_t>((size_t) R * topk);
            int32_t* alone = zeros<int32_t>((size_t) R * topk);
            for (const IdxSeg& sg : segs) {
                const int b = sg.row0;
                idx_scores(d_qf + b * ih * kIdxDim, d_qw + b * ih, d_qp + b, sg.rows, ih, topk, *sg.cache,
                           sg.keys, d_sc, P, nullptr);
                idx_topk(d_sc, P, d_qp + b, sg.rows, topk, sg.keys, alone + b * topk, nullptr, nullptr);
                sdsa_attend(d_q + b * heads * D, heads * D, d_qp + b, alone + b * topk, sg.rows, heads, topk,
                            scale, *sg.cache, sg.keys, scr, d_o + b * heads * D, nullptr);
            }
            // Selection finishes reading the score tile before row-table attention reuses it for partials.
            {
                const basalt::kernels::PdlScope pdl(true, true);
                idx_select_segs(d_qf, d_qw, d_qp, segs, 3, ih, topk, static_cast<float*>(scr), score_cap,
                                picks, nullptr, nullptr);
                sdsa_attend(d_q, heads * D, d_qp, picks, R, heads, topk, scale, none, P, scr, d_o6, nullptr, tab);
            }
            expect(host(picks, R * topk) == host(alone, R * topk), "segmented indexer selected positions");
            const auto split = host(d_o, (size_t) R * heads * D), joined = host(d_o6, (size_t) R * heads * D);
            expect(std::memcmp(split.data(), joined.data(), split.size() * sizeof(float)) == 0, "segmented attention bits");
            cudaFree(picks); cudaFree(alone);
            for (void* q : {(void*) tab, (void*) d_o6}) cudaFree(q);
            const bool same = o3 == op && o4 == o5 && sc2 == sc;
            std::printf("sdsa cells %lld bytes apart in one range: %s\n", (long long) cs, same ? "the same bits" : "DIFFER");
            expect(same, "sdsa caches in one range");
            for (void* q : {(void*) range, (void*) d_o3, (void*) d_o4, (void*) d_o5, (void*) d_sc2}) cudaFree(q);
        }
        // microbench: 2,048 rows at the end of 16,384 keys
        const int64_t BK = 16384;
        const int BR = 2048;
        SdsaCache bc;
        bc.kv = zeros<uint8_t>((size_t) BK * kv_row_bytes(KvFmt::Fp8));
        bc.idx = zeros<uint8_t>((size_t) BK * kIdxRowBytes);
        std::vector<int32_t> bp(BR);
        for (int r = 0; r < BR; ++r) bp[r] = (int32_t) (BK - BR + r);
        int32_t* d_bp = dev(bp);
        float *b_qf = dev(rnd((size_t) BR * ih * kIdxDim, -1, 1, 47)), *b_qw = dev(rnd((size_t) BR * ih, 0, 1, 48));
        float* b_sc = zeros<float>((size_t) BR * BK);
        int32_t* b_sel = zeros<int32_t>((size_t) BR * 2048);
        float *b_q = dev(rnd((size_t) BR * heads * D, -1, 1, 49)), *b_o = zeros<float>((size_t) BR * heads * D);
        void* b_scr = zeros<uint8_t>(attn_scratch_bytes(BR, heads, 2048, BK));
        std::printf("bench idx_scores 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_scores(b_qf, b_qw, d_bp, BR, ih, 2048, bc, BK, b_sc, BK, nullptr); }, 3));
        std::printf("bench idx_topk 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_topk(b_sc, BK, d_bp, BR, 2048, BK, b_sel, nullptr, nullptr); }, 3));
        std::printf("bench sdsa_attend 2048 rows x 2048 keys x 16 heads: %.0f us\n",
                    time_us([&] { sdsa_attend(b_q, (int64_t) heads * D, d_bp, b_sel, BR, heads, 2048, scale, bc, BK, b_scr, b_o, nullptr); }, 3));
        for (const int dk : {1024, 2048}) {   // a decode window's row: the last position, its dk chosen keys
            std::printf("bench sdsa_attend 1 row x %d keys x 16 heads: %.1f us\n", dk,
                        time_us([&] { sdsa_attend(b_q, (int64_t) heads * D, d_bp + BR - 1, b_sel, 1, heads, dk, scale, bc, BK, b_scr,
                                                  b_o, nullptr); }, 200));
        }
        std::printf("bench sdsa_attend_rows 2048 rows x 2048 keys x 16 heads: %.0f us\n",
                    time_us([&] { sdsa_attend_rows(b_q, (int64_t) heads * D, d_bp, b_sel, BR, heads, 2048, scale, bc, b_o, nullptr); }, 3));
        {   // a decode window at a long context: its rows are the last positions of 131,072 keys
            const int64_t LK = 131072;
            const int jh = 4;
            SdsaCache lc;
            lc.kv = zeros<uint8_t>((size_t) LK * kv_row_bytes(KvFmt::Fp8));
            lc.idx = zeros<uint8_t>((size_t) LK * kIdxRowBytes);
            for (const int LR : {1, 6, 16}) {
                std::vector<int32_t> lp(LR), ls((size_t) LR * 2048);
                for (int r = 0; r < LR; ++r) lp[r] = (int32_t) (LK - LR + r);
                for (int r = 0; r < LR; ++r)
                    for (int j = 0; j < 2048; ++j) ls[(size_t) r * 2048 + j] = (int32_t) (j * (LK / 2048));
                int32_t *d_lp = dev(lp), *d_ls = dev(ls);
                float *l_qf = dev(rnd((size_t) LR * jh * kIdxDim, -1, 1, 51)), *l_qw = dev(rnd((size_t) LR * jh, 0, 1, 52));
                float* l_sc = dev(rnd((size_t) LR * LK, -1, 1, 53));
                int32_t* l_sel = zeros<int32_t>((size_t) LR * 2048);
                float *l_q = dev(rnd((size_t) LR * heads * D, -1, 1, 54)), *l_o = zeros<float>((size_t) LR * heads * D);
                void* l_scr = zeros<uint8_t>(attn_scratch_bytes(LR, heads, 2048, LK));
                void* l_top = zeros<uint8_t>(idx_topk_scratch_bytes(LR, 2048, LK));
                std::printf("bench decode %2d rows x 131072 keys: idx_scores %.0f us, idx_topk %.0f us, sdsa_attend %.0f us\n", LR,
                            time_us([&] { idx_scores(l_qf, l_qw, d_lp, LR, jh, 2048, lc, LK, l_sc, LK, nullptr); }, 10),
                            time_us([&] { idx_topk(l_sc, LK, d_lp, LR, 2048, LK, l_sel, l_top, nullptr); }, 10),
                            time_us([&] { sdsa_attend(l_q, (int64_t) heads * D, d_lp, d_ls, LR, heads, 2048, scale, lc, LK, l_scr, l_o, nullptr); }, 10));
                for (void* p : {(void*) d_lp, (void*) d_ls, (void*) l_qf, (void*) l_qw, (void*) l_sc, (void*) l_sel, (void*) l_q, (void*) l_o, l_scr, l_top})
                    cudaFree(p);
            }
            cudaFree(lc.kv);
            cudaFree(lc.idx);
        }
        for (void* p : {(void*) d_kw, (void*) d_kn, (void*) d_kb, (void*) d_iq, (void*) d_qf, (void*) d_qw, (void*) d_sc,
                        (void*) d_isel, (void*) bc.kv, (void*) bc.idx, (void*) d_bp, (void*) b_qf, (void*) b_qw,
                        (void*) b_sc, (void*) b_sel, (void*) b_q, (void*) b_o, b_scr})
            cudaFree(p);
    }
    for (void* p : {(void*) c.kv, (void*) c.idx, (void*) d_kv, (void*) d_pos, (void*) d_q, (void*) d_qp, (void*) d_sel, scr,
                    (void*) d_o})
        cudaFree(p);
}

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

// ---- 4. the vision tower -------------------------------------------------------------------------------------------
float f16(uint16_t bits) { return __half2float(__half_raw{bits}); }

struct VisionError {
    double abs = 0., rel = 0.;
    void add(uint16_t bits, double want) {
        const double diff = std::fabs(f16(bits) - want);
        if (!std::isfinite(diff)) throw std::runtime_error("non-finite vision value");
        abs = std::max(abs, diff);
        if (want != 0.) rel = std::max(rel, diff / std::fabs(want));
    }
    void check(const char* label, double limit) const {
        std::printf("%s vs FP64: max abs %.3e relative %.3e\n", label, abs, rel);
        expect(abs < limit, label);
    }
};

void test_vision_attention(int gx, int gy, bool bench) {
    constexpr int heads = 16, D = kVisionHeadDim, W = heads * D;
    const int n = gx * gy;
    const size_t count = (size_t) n * W;
    auto qkv = seeded_uniform(count * 3, -2, 2, 61);
    std::fill_n(qkv.begin(), W, 0.f);   // a uniform row catches unmasked padding in the last tile
    float* src = dev(qkv);
    uint16_t *q = zeros<uint16_t>(count), *k = zeros<uint16_t>(count), *v = zeros<uint16_t>(count);
    uint16_t *out = zeros<uint16_t>(count);
    auto rotate = [&] { v_qkv_rope(src, n, gx, heads, 10000.f, q, k, v, nullptr); };
    auto attend = [&] { v_attention(q, k, v, out, n, heads, 0, n, nullptr); };
    rotate();
    attend();
    const auto Q = host(q, count), K = host(k, count), V = host(v, count), y = host(out, count);
    VisionError rope, attn;
    for (int r = 0; r < n; ++r)
        for (int j = 0; j < D / 2; ++j) {
            const int m = j < D / 4 ? 2 * j : 2 * (j - D / 4) + 1;
            const double a = (j < D / 4 ? r / gx : r % gx) * std::pow(10000., -2.0 * m / D);
            const double c = std::cos(a), s = std::sin(a);
            for (int h = 0; h < heads; ++h) {
                const size_t at = ((size_t) h * n + r) * D + 2 * j;
                const float* x = qkv.data() + (size_t) r * 3 * W + h * D + 2 * j;
                rope.add(Q[at], x[0] * c - x[1] * s);
                rope.add(Q[at + 1], x[0] * s + x[1] * c);
                rope.add(K[at], x[W] * c - x[W + 1] * s);
                rope.add(K[at + 1], x[W] * s + x[W + 1] * c);
                rope.add(V[at], x[2 * W]);
                rope.add(V[at + 1], x[2 * W + 1]);
            }
        }
    rope.check("v_qkv_rope", 0.0011);
    // Compare every query in a short grid, and the tile boundaries and extremes in a large one.
    std::vector<double> scores(n);
    for (int r = 0; r < n; ++r) {
        if (n > 256 && r != 0 && r != 63 && r != 64 && r != n / 2 && r != n - 1) continue;
        for (int h = 0; h < heads; ++h) {
            const size_t base = (size_t) h * n * D;
            for (int t = 0; t < n; ++t) {
                double dot = 0.;
                for (int i = 0; i < D; ++i) dot += (double) f16(Q[base + r * D + i]) * f16(K[base + t * D + i]);
                scores[t] = dot / std::sqrt((double) D);
            }
            const double mx = *std::max_element(scores.begin(), scores.end());
            double sum = 0., acc[D] = {};
            for (int t = 0; t < n; ++t) {
                const double p = std::exp(scores[t] - mx);
                sum += p;
                for (int i = 0; i < D; ++i) acc[i] += p * f16(V[base + t * D + i]);
            }
            for (int i = 0; i < D; ++i) attn.add(y[(size_t) r * W + h * D + i], acc[i] / sum);
        }
    }
    attn.check("v_attention", 0.0015);
    // Keep the entire key set. Move a query to another warp and test a partial first and last query tile.
    for (int begin : {1, n / 2, n - 1}) {
        const int end = std::min(n, begin + 65);
        v_attention(q, k, v, out, n, heads, begin, end, nullptr);
        const auto part = host(out, (size_t) (end - begin) * W);
        expect(std::equal(part.begin(), part.end(), y.begin() + (size_t) begin * W), "v_attention query window");
    }
    if (bench) {
        const double rotation = time_us(rotate), attention = time_us(attend, 5);
        std::printf("v_qkv_rope n=%d: %.2f us %.2f GB/s\n", n, rotation, 18. * count / rotation / 1e3);
        std::printf("v_attention n=%d: %.2f us %.2f TFLOP/s\n", n, attention, 4. * W * n * n / attention / 1e6);
    }
    // Change the head stride, keeping the patch coordinates of the first rows.
    const int prefix = std::min(n / 2, 65);
    v_qkv_rope(src, prefix, gx, heads, 10000.f, q, k, v, nullptr);
    auto same = [&](const uint16_t* ptr, const std::vector<uint16_t>& full) {
        const auto part = host(ptr, prefix * W);
        for (int h = 0; h < heads; ++h) {
            const auto first = part.begin() + h * prefix * D;
            if (!std::equal(first, first + prefix * D, full.begin() + h * n * D)) return false;
        }
        return true;
    };
    expect(same(q, Q) && same(k, K) && same(v, V), "v_qkv_rope head stride");
    for (void* p : {(void*) src, (void*) q, (void*) k, (void*) v, (void*) out}) cudaFree(p);
}

void test_vision_products(bool bench) {
    constexpr int rows = 68, width = 2048, ff = 6144, dim = 3072;
    const auto x = seeded_uniform(rows * width, -2, 2, 62), w = seeded_uniform(width, -1, 1, 63);
    const auto gu = seeded_uniform(rows * 2 * ff, -4, 4, 64), a = seeded_uniform(rows * dim, -3, 3, 65);
    float *dx = dev(x), *dw = dev(w), *dg = dev(gu), *da = dev(a);
    uint16_t* out = zeros<uint16_t>(rows * ff);
    auto norm = [&](int n, int r) { v_rms_f16(dx + r * width, dw, n, width, 1e-5f, out, nullptr); };
    auto gate = [&](int n, int r) { v_swiglu(dg + r * 2 * ff, n, ff, out, nullptr); };
    auto gelu = [&](int n, int r) { v_gelu_f16(da + r * dim, n * dim, out, nullptr); };
    auto product = [&](const char* label, auto run, int cols, int bytes) {
        run(rows, 0);
        const auto all = host(out, rows * cols);
        for (int r : {1, 31, rows - 1}) {
            run(1, r);
            const auto one = host(out, cols);
            expect(std::equal(one.begin(), one.end(), all.begin() + r * cols), label);
        }
        if (bench) {
            const double us = time_us([&] { run(rows, 0); });
            std::printf("%s: %.2f us %.2f GB/s\n", label, us, bytes / us / 1e3);
        }
        return all;
    };
    const auto y = product("v_rms_f16", norm, width, (6 * rows + 4) * width);
    const auto z = product("v_swiglu", gate, ff, 10 * rows * ff);
    const auto g = product("v_gelu_f16", gelu, dim, 6 * rows * dim);
    VisionError yn, zn, gn;
    for (int r = 0; r < rows; ++r) {
        double ss = 0.;
        for (int i = 0; i < width; ++i) ss += (double) x[r * width + i] * x[r * width + i];
        for (int i = 0; i < width; ++i) yn.add(y[r * width + i], x[r * width + i] / std::sqrt(ss / width + 1e-5) * w[i]);
        for (int i = 0; i < ff; ++i) {
            const double u = gu[r * 2 * ff + i];
            zn.add(z[r * ff + i], u * sig(u) * gu[r * 2 * ff + ff + i]);
        }
        for (int i = 0; i < dim; ++i) {
            const double u = a[r * dim + i];
            gn.add(g[r * dim + i], 0.5 * u * (1. + std::tanh(0.7978845608028654 * (u + 0.044715 * u * u * u))));
        }
    }
    yn.check("v_rms_f16", 0.0006);
    zn.check("v_swiglu", 0.004);
    gn.check("v_gelu_f16", 0.0011);
    for (void* p : {(void*) dx, (void*) dw, (void*) dg, (void*) da, (void*) out}) cudaFree(p);
}

void test_vision(bool bench) {
    test_vision_products(bench);
    test_vision_attention(2, 2, false);
    test_vision_attention(10, 6, false);
    test_vision_attention(8, 8, false);
    test_vision_attention(34, 2, bench);
    test_vision_attention(16, 18, bench);
    if (bench) test_vision_attention(110, 110, true);
    const int gx = 6, gy = 4, rows = gx * gy;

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

    cudaFree(d_x);
    cudaFree(d_u);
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
        expect(test_latent_combine(), "latent_combine: weighted rows, normalization and offset");
        expect(test_moe_ring(), "moe_ring host visibility, masks and abort");
        test_gdp();
        expect(test_scan_bits(), "gdp_scan_prompt seeded state and output");
        test_gdp_commit();
        test_sdsa(KvFmt::Fp8);
        test_sdsa(KvFmt::Int8);
        test_topk_split();
        test_vision(do_bench);
        test_head_screen();
        if (do_bench) {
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
