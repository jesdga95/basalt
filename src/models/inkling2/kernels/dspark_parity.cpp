// src/models/inkling2/kernels/dspark_parity.cpp - the DSpark drafter's kernels against plain CPU references (double
// accumulation) at the drafter's geometry: the target features' mixes (and a row's bits alone), the block's inputs, the
// Markov recurrence, the screened head over the whole vocabulary (against its exact rows, its tie rule), the head folds and
// the recurrence's split (each timed), and the cache writes into the int8 cache against their fp16 writes. Exit 77 without
// a GPU.
#include "dspark_parity_common.hpp"

#include "basalt/models/inkling2/dspark_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace basalt::models::inkling2;

namespace {

void test_mix() {
    const int R = 8, cap = 16;
    const auto tap = randn((size_t) kDsTargets * R * E);
    std::vector<float> alpha((size_t) kDsMixes * kDsTargets);
    for (int j = 0; j < kDsMixes; ++j) {   // softmaxed rows
        const auto raw = randn(kDsTargets);
        double z = 0;
        for (float v : raw) z += std::exp(v);
        for (int k = 0; k < kDsTargets; ++k) alpha[j * kDsTargets + k] = (float) (std::exp(raw[k]) / z);
    }
    std::vector<std::vector<float>> norm(kDsMixes);
    DsMixArgs a;
    a.alpha = dev(alpha);
    for (int j = 0; j < kDsMixes; ++j) {
        norm[j] = randn(E, 0.2f, 1.f);
        a.norm[j] = dev(norm[j]);
    }
    std::vector<int32_t> pos(R);
    for (int r = 0; r < R; ++r) pos[r] = 1000 + 3 * r;
    float* d_tap = dev(tap);
    int32_t* d_pos = dev(pos);
    float* d_out = zeros<float>((size_t) 3 * R * E);
    float* d_fr = zeros<float>((size_t) cap * E);
    int32_t* d_pos3 = zeros<int32_t>((size_t) R * 3);
    dspark_mix(d_tap, (int64_t) R * E, R, a, d_out, (int64_t) R * E, d_pos, d_fr, cap, d_pos3, nullptr);
    const auto out = host(d_out, (size_t) 3 * R * E);
    const auto fr = host(d_fr, (size_t) cap * E);
    const auto pos3 = host(d_pos3, (size_t) R * 3);
    std::vector<float> got_m, got_f;
    std::vector<double> ref_m, ref_f;
    for (int j = 0; j < kDsMixes; ++j)
        for (int r = 0; r < R; ++r) {
            std::vector<double> m(E);
            double ss = 0;
            for (int c = 0; c < E; ++c) {
                for (int k = 0; k < kDsTargets; ++k) m[c] += (double) alpha[j * kDsTargets + k] * tap[((size_t) k * R + r) * E + c];
                ss += m[c] * m[c];
            }
            const double inv = 1.0 / std::sqrt(ss / E + 1e-6);
            for (int c = 0; c < E; ++c) {
                const double y = m[c] * inv * norm[j][c];
                if (j < 3) {
                    got_m.push_back(out[((size_t) j * R + r) * E + c]);
                    ref_m.push_back(y);
                } else {
                    got_f.push_back(fr[(size_t) (pos[r] % cap) * E + c]);
                    ref_f.push_back(y);
                }
            }
        }
    report("mix (layer contexts)", got_m, ref_m, 2e-6);
    report("mix (Markov context ring)", got_f, ref_f, 2e-6);
    bool pos_ok = true;
    for (int r = 0; r < R; ++r)
        for (int i = 0; i < 3; ++i) pos_ok = pos_ok && pos3[r * 3 + i] == pos[r];
    check("mix positions", pos_ok);
    // row 3 alone gives the same bits
    float* d_out1 = zeros<float>((size_t) 3 * R * E);
    dspark_mix(d_tap + 3 * E, (int64_t) R * E, 1, a, d_out1, (int64_t) R * E, d_pos + 3, d_fr, cap, d_pos3, nullptr);
    const auto out1 = host(d_out1, (size_t) 3 * R * E);
    bool same = true;
    for (int j = 0; j < 3; ++j) same = same && std::memcmp(&out1[(size_t) j * R * E], &out[((size_t) j * R + 3) * E], E * 4) == 0;
    check("mix row 3 alone: same bits", same);
    const double us = time_us([&] { dspark_mix(d_tap, (int64_t) R * E, R, a, d_out, (int64_t) R * E, d_pos, d_fr, cap, d_pos3, nullptr); });
    timing("mix, 8 rows", us, (double) kDsTargets * R * E * 4 + (double) kDsMixes * R * E * 4);
}

void test_block_inputs() {
    const int V = 64, anchor = 37;
    const int64_t pos0 = 500;
    const auto emb = randn((size_t) V * E, 0.05f);
    const auto embb = bf16s(emb);
    const auto norm = randn(E, 0.2f, 1.f);
    const auto mask = randn(E, 0.3f);
    uint16_t* d_emb = dev(embb);
    float* d_norm = dev(norm);
    float* d_mask = dev(mask);
    float* d_x = zeros<float>((size_t) kBlock * E);
    int32_t* d_pos3 = zeros<int32_t>(kBlock * 3);
    int32_t* d_prev = zeros<int32_t>(1);
    float* d_state = dev(randn(kDsRank));
    const auto fr = randn((size_t) 16 * E);
    float* d_fr = dev(fr);
    float* d_frc = zeros<float>(E);
    int32_t* d_meta = dev(std::vector<int32_t>{anchor, (int32_t) pos0});
    const auto w1 = bf16s(randn((size_t) V * kDsRank, 0.5f));
    uint16_t* d_w1 = dev(w1);
    uint16_t* d_w1r = zeros<uint16_t>(kDsRank);
    auto run = [&] {
        dspark_block_inputs(d_emb, d_meta, d_norm, 1e-6f, d_mask, kBlock, d_x, d_pos3, d_prev, d_state, d_fr, 16, d_frc, d_w1, d_w1r, nullptr);
    };
    run();
    const auto x = host(d_x, (size_t) kBlock * E);
    std::vector<float> got;
    std::vector<double> ref;
    double ss = 0;
    for (int c = 0; c < E; ++c) ss += (double) from_bf16(embb[(size_t) anchor * E + c]) * from_bf16(embb[(size_t) anchor * E + c]);
    const double inv = 1.0 / std::sqrt(ss / E + 1e-6);
    for (int c = 0; c < E; ++c) {
        got.push_back(x[c]);
        ref.push_back(from_bf16(embb[(size_t) anchor * E + c]) * inv * norm[c]);
    }
    report("block inputs (anchor row)", got, ref, 2e-6);
    bool ok = std::memcmp(x.data() + E, mask.data(), E * 4) == 0 && std::memcmp(x.data() + 7 * E, mask.data(), E * 4) == 0;
    const auto pos3 = host(d_pos3, kBlock * 3);
    for (int t = 0; t < kBlock; ++t) ok = ok && pos3[t * 3] == pos0 + t && pos3[t * 3 + 2] == pos0 + t;
    const auto prev = host(d_prev, 1);
    const auto state = host(d_state, kDsRank);
    ok = ok && prev[0] == anchor;
    for (float s : state) ok = ok && s == 0.f;
    ok = ok && std::memcmp(host(d_frc, E).data(), fr.data() + (size_t) ((pos0 - 1) % 16) * E, E * 4) == 0;
    ok = ok && std::memcmp(host(d_w1r, kDsRank).data(), w1.data() + (size_t) anchor * kDsRank, kDsRank * 2) == 0;
    check("block inputs (masks, positions, start)", ok);
    const double us = time_us(run);
    timing("block inputs", us, (double) kBlock * E * 4 + E * 6);
}

void test_markov_step() {
    const int V = 64, prev = 11;
    const auto wsp = bf16s(randn((size_t) kDsRnn * 2 * kDsRank, 0.05f));
    const auto w1 = bf16s(randn((size_t) V * kDsRank, 0.5f));
    auto state = randn(kDsRank, 0.5f);
    for (auto& s : state) s = std::tanh(s);
    const auto ch = randn(kDsRnn), cf = randn(kDsRnn), b = randn(kDsRnn, 0.3f);
    uint16_t *d_wsp = dev(wsp), *d_w1 = dev(w1);
    float *d_ch = dev(ch), *d_cf = dev(cf), *d_b = dev(b), *d_state = dev(state);
    float* d_out = zeros<float>(kDsRank);
    float* d_lat = zeros<float>(kDsRank);
    dspark_markov_step(d_ch, d_cf, d_b, d_wsp, d_w1 + (size_t) prev * kDsRank, d_state, d_out, d_lat, nullptr);
    const auto out = host(d_out, kDsRank), lat = host(d_lat, kDsRank);
    std::vector<double> x(2 * kDsRank);
    for (int i = 0; i < kDsRank; ++i) {
        x[i] = state[i];
        x[kDsRank + i] = from_bf16(w1[(size_t) prev * kDsRank + i]);
    }
    std::vector<double> raw(kDsRnn);
    for (int o = 0; o < kDsRnn; ++o) {
        double acc = (double) ch[o] + cf[o] + b[o];
        for (int k = 0; k < 2 * kDsRank; ++k) acc += (double) from_bf16(wsp[(size_t) o * 2 * kDsRank + k]) * x[k];
        raw[o] = acc;
    }
    std::vector<double> ref_s(kDsRank), ref_l(kDsRank);
    for (int j = 0; j < kDsRank; ++j) {
        const double g = 1.0 / (1.0 + std::exp(-raw[j]));
        ref_s[j] = g * state[j] + (1.0 - g) * std::tanh(raw[kDsRank + j]);
        ref_l[j] = std::tanh(raw[2 * kDsRank + j]);
    }
    report("Markov step (state)", out, ref_s, 2e-5);
    report("Markov step (latent)", lat, ref_l, 2e-5);
    // Verify fused q8_1 output matches native_quantize_q8_1(latent) closely (and bitwise on codes/scales).
    const size_t q8b = basalt::kernels::native_q8_1_bytes(kDsRank, 1);
    void* d_lq_fused = zeros<uint8_t>(q8b);
    void* d_lq_ref = zeros<uint8_t>(q8b);
    cudaStream_t qs = nullptr;
    cudaStreamCreate(&qs);
    dspark_markov_step(d_ch, d_cf, d_b, d_wsp, d_w1 + (size_t) prev * kDsRank, d_state, d_out, d_lat, qs, d_lq_fused);
    basalt::kernels::native_quantize_q8_1(d_lat, d_lq_ref, kDsRank, 1, qs);
    cudaStreamSynchronize(qs);
    cudaStreamDestroy(qs);
    const auto h_fused = host<uint8_t>((const uint8_t*) d_lq_fused, q8b);
    const auto h_ref = host<uint8_t>((const uint8_t*) d_lq_ref, q8b);
    check("Markov step (fused q8_1)", h_fused == h_ref);
    cudaFree(d_lq_fused);
    cudaFree(d_lq_ref);
    const double us = time_us([&] { dspark_markov_step(d_ch, d_cf, d_b, d_wsp, d_w1 + (size_t) prev * kDsRank, d_state, d_out, d_lat, nullptr, nullptr); });
    timing("Markov step", us, (double) kDsRnn * 2 * kDsRank * 2 + 3.0 * kDsRnn * 4);
}

void test_fold() {
    const int64_t V = kVocab, check_rows = 512;
    // the head's Q8_0 blocks made directly: random codes, scales near the real head's
    std::vector<uint8_t> head((size_t) V * (E / 32) * 34);
    uint32_t s = 12345u;
    for (size_t blk = 0; blk < head.size() / 34; ++blk) {
        const __half hd = __float2half(1.5e-4f * (1.f + (float) (blk % 13) / 13.f));
        std::memcpy(&head[blk * 34], &hd, 2);
        for (int i = 0; i < 32; ++i) {
            s = s * 1664525u + 1013904223u;
            head[blk * 34 + 2 + i] = (uint8_t) (s >> 24);
        }
    }
    const auto w = bf16s(randn((size_t) E * kDsRank, 0.02f));
    const auto b = randn(E, 0.05f);
    uint8_t* d_head = dev(head);
    uint16_t* d_w = dev(w);
    float* d_b = dev(b);
    uint8_t* d_fold = zeros<uint8_t>((size_t) V * (kDsRank / 32) * 34);
    float* d_fb = zeros<float>((size_t) V);
    dspark_fold(d_head, V, d_w, d_b, d_fold, d_fb, nullptr);
    const auto fold = host(d_fold, (size_t) V * (kDsRank / 32) * 34);
    const auto fbv = host(d_fb, (size_t) V);
    // rows spread over the vocabulary: each block of 32 outputs is within half a Q8_0 step of the exact product
    double worst = 0;
    std::vector<float> got_b;
    std::vector<double> ref_b;
    for (int64_t i = 0; i < check_rows; ++i) {
        const int64_t v = i * (V - 1) / (check_rows - 1);
        std::vector<double> ex(kDsRank, 0.0);
        double eb = 0;
        for (int e = 0; e < E; ++e) {
            const double h = q8_value(head.data(), E, v, e);
            eb += h * b[e];
            for (int r = 0; r < kDsRank; ++r) ex[r] += h * from_bf16(w[(size_t) e * kDsRank + r]);
        }
        for (int blk = 0; blk < kDsRank / 32; ++blk) {
            double amax = 0;
            for (int r = blk * 32; r < blk * 32 + 32; ++r) amax = std::max(amax, std::fabs(ex[r]));
            for (int r = blk * 32; r < blk * 32 + 32; ++r)
                worst = std::max(worst, std::fabs(q8_value(fold.data(), kDsRank, v, r) - ex[r]) / std::max(amax, 1e-30));
        }
        got_b.push_back(fbv[v]);
        ref_b.push_back(eb);
    }
    // half a step of amax / 127, the fp16 rounding of the step (2^-11 of it, on codes up to 127), and a little for the sums
    const bool ok = worst <= 0.5 / 127.0 + 1.0 / 2048.0 + 1e-5;
    std::printf("%-34s worst error / block max %.3e  %s\n", "fold (Q8_0 rows)", worst, ok ? "ok" : "FAIL");
    failures += !ok;
    report("fold bias", got_b, ref_b, 2e-5);
    const double us = time_us([&] { dspark_fold(d_head, V, d_w, d_b, d_fold, d_fb, nullptr); }, 3);
    timing("folds (once at load)", us, (double) head.size() * 2 + (double) fold.size());
}

void test_split() {
    constexpr int kIn = 2 * kDsRank + 2 * E;
    std::vector<uint16_t> w((size_t) kDsRnn * kIn);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint16_t) (i * 2654435761u >> 7);
    uint16_t* d_w = dev(w);
    uint16_t* d_sp = zeros<uint16_t>((size_t) kDsRnn * 2 * kDsRank);
    uint16_t* d_h = zeros<uint16_t>((size_t) kDsRnn * E);
    uint16_t* d_f = zeros<uint16_t>((size_t) kDsRnn * E);
    dspark_split_rnn(d_w, d_sp, d_h, d_f, nullptr);
    const auto sp = host(d_sp, (size_t) kDsRnn * 2 * kDsRank), h = host(d_h, (size_t) kDsRnn * E), f = host(d_f, (size_t) kDsRnn * E);
    bool ok = true;
    for (int o = 0; o < kDsRnn && ok; ++o) {
        ok = std::memcmp(&sp[(size_t) o * 2 * kDsRank], &w[(size_t) o * kIn], 2 * kDsRank * 2) == 0 &&
             std::memcmp(&h[(size_t) o * E], &w[(size_t) o * kIn + 2 * kDsRank], E * 2) == 0 &&
             std::memcmp(&f[(size_t) o * E], &w[(size_t) o * kIn + 2 * kDsRank + E], E * 2) == 0;
    }
    check("recurrence split", ok);
}

void test_combine_h() {
    const int B = 4, R = 3;
    const auto hd = randn((size_t) B * R * E, 1.5f);
    const auto lat = randn((size_t) B * kDsRank, 0.8f);
    const auto ow = bf16s(randn((size_t) E * kDsRank, 0.05f));
    const auto ob = randn(E, 0.1f);
    float *d_hd = dev(hd), *d_lat = dev(lat), *d_ob = dev(ob);
    uint16_t* d_ow = dev(ow);
    const size_t qrow = basalt::kernels::native_q8_1_bytes(E, 1);
    uint8_t* d_q_solo = zeros<uint8_t>(qrow);
    uint8_t* d_q_batch = zeros<uint8_t>((size_t) B * qrow);
    uint8_t* d_q_ref = zeros<uint8_t>(qrow);

    cudaStream_t qs = nullptr;
    cudaStreamCreate(&qs);
    // Reference on CPU: hd + out_w * lat + out_b, quantized via native_quantize_q8_1
    bool all_ok = true;
    const int step_i = 1;
    dspark_combine_h_batch(d_hd, d_lat, d_ow, d_ob, step_i, R, B, d_q_batch, qs);
    const auto h_batch = host(d_q_batch, (size_t) B * qrow);
    for (int b = 0; b < B; ++b) {
        dspark_combine_h(d_hd + ((size_t) b * R + step_i) * E, d_lat + (size_t) b * kDsRank, d_ow, d_ob, d_q_solo, qs);
        const auto h_solo = host(d_q_solo, qrow);
        if (std::memcmp(h_solo.data(), h_batch.data() + (size_t) b * qrow, qrow) != 0) all_ok = false;

        std::vector<float> ref(E, 0.f);
        for (int e = 0; e < E; ++e) {
            double acc = 0.0;
            for (int k = 0; k < kDsRank; ++k) acc += (double) from_bf16(ow[(size_t) e * kDsRank + k]) * (double) lat[(size_t) b * kDsRank + k];
            ref[e] = (float) (acc + (double) hd[((size_t) b * R + step_i) * E + e] + (double) ob[e]);
        }
        float* d_ref = dev(ref);
        basalt::kernels::native_quantize_q8_1(d_ref, d_q_ref, E, 1, qs);
        const auto h_ref = host(d_q_ref, qrow);
        cudaFree(d_ref);
        // Check dequantized values match within 1 Q8_1 step + fp32/bf16 rounding
        for (int blk = 0; blk < E / 32; ++blk) {
            __half h1, h2;
            std::memcpy(&h1, &h_solo[blk * 36], 2);
            std::memcpy(&h2, &h_ref[blk * 36], 2);
            const float d1 = __half2float(h1), d2 = __half2float(h2);
            for (int j = 0; j < 32; ++j) {
                const float v1 = d1 * (float) (int8_t) h_solo[blk * 36 + 4 + j];
                const float v2 = d2 * (float) (int8_t) h_ref[blk * 36 + 4 + j];
                if (std::fabs(v1 - v2) > std::max(2.0f * d2, 1e-4f)) all_ok = false;
            }
        }
    }
    cudaStreamDestroy(qs);
    check("dspark combine_h solo/batch == ref", all_ok);
    const double us = time_us([&] { dspark_combine_h(d_hd, d_lat, d_ow, d_ob, d_q_solo, nullptr); });
    timing("combine_h (1 draft)", us, (double) E * kDsRank * 2 + E * 8);

    // Also verify exact_logit with h.fold == nullptr matches head.(h + out_w*lat + out_b)
    const int64_t V = 4096;
    const auto head = q8_0_rows(V, E, 1.5e-4f, 777u);
    uint8_t* d_head = dev(head);
    float* d_logits = zeros<float>((size_t) V);
    DsHead h{};
    h.head = d_head;
    h.fold = nullptr;
    h.n_vocab = V;
    h.cap = 30.f;
    dspark_combine_h(d_hd, d_lat, d_ow, d_ob, d_q_solo, nullptr);
    dspark_head_exact(h, d_q_solo, nullptr, 0, d_logits, nullptr);
    const auto got_l = host(d_logits, (size_t) V);
    const auto h_q = host(d_q_solo, qrow);
    std::vector<double> ref_l((size_t) V, 0.0);
    for (int64_t v = 0; v < V; ++v) {
        double dot = 0.0;
        for (int blk = 0; blk < E / 32; ++blk) {
            __half d8;
            std::memcpy(&d8, &h_q[blk * 36], 2);
            const double ds = __half2float(d8);
            for (int j = 0; j < 32; ++j)
                dot += q8_value(head.data(), E, v, blk * 32 + j) * ds * (double) (int8_t) h_q[blk * 36 + 4 + j];
        }
        ref_l[(size_t) v] = 30.0 * std::tanh(dot / 30.0);
    }
    report("head_exact (fold==null, h_eff)", got_l, ref_l, 2e-4);

    cudaFree(d_hd); cudaFree(d_lat); cudaFree(d_ob); cudaFree(d_ow);
    cudaFree(d_q_solo); cudaFree(d_q_batch); cudaFree(d_q_ref);
    cudaFree(d_head); cudaFree(d_logits);
}

// The cache writes of the commit (dspark_kv_commit_batch) and the block (dspark_block_qk_prep_batch) into the int8 cache
// against their fp16 writes of the same rows: the same cells written and no other, each scale the fp16 of its 64 values'
// amax / 127 and each code within half a step of the value (the fp16 write's value: its own rounding added).
void check_int8_rows(const char* what, const std::vector<uint16_t>& k16, const std::vector<uint16_t>& v16, const std::vector<int8_t>& k8,
                     const std::vector<int8_t>& v8, const std::vector<uint16_t>& ks, const std::vector<uint16_t>& vs) {
    int bad = 0, rows = 0;
    double worst = 0;
    const auto f16 = [](uint16_t h) { return __half2float(__ushort_as_half(h)); };
    for (size_t g = 0; g < ks.size(); ++g) {
        for (int t = 0; t < 2; ++t) {
            const std::vector<uint16_t>& x16 = t ? v16 : k16;
            const std::vector<int8_t>& x8 = t ? v8 : k8;
            const float sc = f16((t ? vs : ks)[g]);
            float amax = 0;
            bool written16 = false, written8 = sc != 0;
            for (int i = 0; i < 64; ++i) {
                amax = std::max(amax, std::fabs(f16(x16[g * 64 + i])));
                written16 = written16 || x16[g * 64 + i] != 0;
                written8 = written8 || x8[g * 64 + i] != 0;
            }
            if (written16 != written8) { ++bad; continue; }
            if (!written16) continue;
            ++rows;
            const float want = amax / 127.0f;   // from the fp16 values: the scale of the fp32 values within their rounding
            if (std::fabs(sc - want) > want * 2e-3f) ++bad;
            for (int i = 0; i < 64; ++i) {
                const float x = f16(x16[g * 64 + i]), e = std::fabs((float) x8[g * 64 + i] * sc - x);
                worst = std::max(worst, (double) (e / sc));
                if (e > 0.5f * sc + std::fabs(x) * 1e-3f + 1e-7f) ++bad;
            }
        }
    }
    std::printf("%s int8: %d groups of 64, max |code x scale - fp16 value| %.3f of a step%s\n", what, rows, worst, bad ? "  FAIL" : "");
    if (bad || rows == 0) ++failures;
}

void test_kv_int8() {
    constexpr int KV = kKvHeads * kHeadDim, R = 8, B = 2;
    constexpr int64_t cap = 4096;
    const std::vector<float> kb = randn((size_t) B * kBlock * KV), vb = randn((size_t) B * kBlock * KV, 0.7f);
    const std::vector<float> q = randn((size_t) B * kBlock * kHeads * kHeadDim), qn = randn(kHeadDim, 0.1f, 1.0f),
                             kn = randn(kHeadDim, 0.1f, 1.0f);
    std::vector<int32_t> pos(R);
    for (int t = 0; t < R; ++t) pos[(size_t) t] = 1000 + 517 * t;   // cells far apart, two wrapped past cap
    const std::vector<int32_t> meta = {11, 300, 12, 3990};          // the block: two sessions at positions 300 and 3990 (wraps)
    float *dkb = dev(kb), *dvb = dev(vb), *dq = dev(q), *dqn = dev(qn), *dkn = dev(kn);
    int32_t *dpos = dev(pos), *dmeta = dev(meta);
    float* dqo = zeros<float>(q.size());
    const size_t cells = (size_t) cap * KV, scales = (size_t) cap * kKvHeads * (kHeadDim / 64);
    for (int which = 0; which < 2; ++which) {   // the commit, then the block
        std::vector<uint16_t*> k16(B), v16(B), ks(B), vs(B);
        std::vector<int8_t*> k8(B), v8(B);
        DsCommitSegs s16, s8;
        DsBatchKv b16, b8;
        for (int b = 0; b < B; ++b) {
            k16[(size_t) b] = zeros<uint16_t>(cells);
            v16[(size_t) b] = zeros<uint16_t>(cells);
            k8[(size_t) b] = zeros<int8_t>(cells);
            v8[(size_t) b] = zeros<int8_t>(cells);
            ks[(size_t) b] = zeros<uint16_t>(scales);
            vs[(size_t) b] = zeros<uint16_t>(scales);
            s16.k[b] = b16.k[b] = k16[(size_t) b];
            s16.v[b] = b16.v[b] = v16[(size_t) b];
            s8.k[b] = b8.k[b] = (uint16_t*) k8[(size_t) b];
            s8.v[b] = b8.v[b] = (uint16_t*) v8[(size_t) b];
            s8.ks[b] = b8.ks[b] = ks[(size_t) b];
            s8.vs[b] = b8.vs[b] = vs[(size_t) b];
        }
        if (which == 0) {
            dspark_kv_commit_batch(dkb, dvb, dkn, 1e-6f, 1e6f, dpos, R, s16, cap, nullptr);
            dspark_kv_commit_batch(dkb, dvb, dkn, 1e-6f, 1e6f, dpos, R, s8, cap, nullptr);
        } else {
            dspark_block_qk_prep_batch(dq, dkb, dvb, dqn, dkn, 1e-6f, 1e6f, dmeta, kBlock, B, dqo, b16, cap, nullptr);
            dspark_block_qk_prep_batch(dq, dkb, dvb, dqn, dkn, 1e-6f, 1e6f, dmeta, kBlock, B, dqo, b8, cap, nullptr);
        }
        for (int b = 0; b < (which == 0 ? 1 : B); ++b)
            check_int8_rows(which == 0 ? "kv commit" : "block qk prep", host(k16[(size_t) b], cells), host(v16[(size_t) b], cells),
                            host(k8[(size_t) b], cells), host(v8[(size_t) b], cells), host(ks[(size_t) b], scales),
                            host(vs[(size_t) b], scales));
        for (int b = 0; b < B; ++b) {
            cudaFree(k16[(size_t) b]); cudaFree(v16[(size_t) b]); cudaFree(k8[(size_t) b]); cudaFree(v8[(size_t) b]);
            cudaFree(ks[(size_t) b]); cudaFree(vs[(size_t) b]);
        }
    }
    cudaFree(dkb); cudaFree(dvb); cudaFree(dq); cudaFree(dqn); cudaFree(dkn); cudaFree(dpos); cudaFree(dmeta); cudaFree(dqo);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    test_mix();
    test_block_inputs();
    test_markov_step();
    test_head();
    test_fold();
    test_split();
    test_head_batch();
    test_combine_h();
    test_head_base_batch();
    test_kv_int8();
    std::printf("inkling2_dspark_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
