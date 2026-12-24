// src/models/inkling2/kernels/dspark_parity_head.cpp - the DSpark parity test's head checks: the screened head over
// the whole vocabulary against its exact rows, the batched recurrence and head against each slot alone, and the
// batched head screen against the single one.
#include "dspark_parity_common.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/models/inkling2/dspark_kernels.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::inkling2;

namespace inkling2_dspark_parity_detail {

// The screened head over the real vocabulary: planted drafts (the activation leans toward a chosen row, so the best leads by a
// few units, as a confident draft's does) against the exact head's first argmax (dspark_head_exact, itself checked against a
// CPU reference), the pick's probability against the exact softmax, a tie, and unplanted (flat) drafts counted.
void test_head() {
    const int64_t V = kVocab;
    const int R = kDsDrafts;
    const auto head = q8_0_rows(V, E, 1.5e-4f, 777u), fold = q8_0_rows(V, kDsRank, 2e-3f, 4242u);
    const auto fb = randn((size_t) V, 0.5f);
    uint8_t *d_head = dev(head), *d_fold = dev(fold);
    float* d_fb = dev(fb);
    void* d_hsc = zeros<uint8_t>(dspark_screen_bytes(E, V));
    void* d_fsc = zeros<uint8_t>(dspark_screen_bytes(kDsRank, V));
    dspark_screen_pack(d_head, E, V, d_hsc, nullptr);
    dspark_screen_pack(d_fold, kDsRank, V, d_fsc, nullptr);
    DsHead h;
    h.head = d_head;
    h.fold = d_fold;
    h.fold_b = d_fb;
    h.head_sc = d_hsc;
    h.fold_sc = d_fsc;
    h.n_vocab = V;
    h.cap = 30.f;
    float* d_approx = zeros<float>((size_t) R * dspark_screen_rows(V));
    float* d_fbp = zeros<float>((size_t) dspark_screen_rows(V));
    dspark_screen_order(d_fb, V, d_fbp, nullptr);
    h.fold_bp = d_fbp;
    float* d_logits = zeros<float>((size_t) V);
    void* scr = zeros<uint8_t>(dspark_head_scratch_bytes(V));
    int32_t* d_prev = zeros<int32_t>(1);
    int32_t* d_ids = zeros<int32_t>(8);
    float* d_conf = zeros<float>(8);
    std::vector<uint16_t> w1((size_t) V * kDsRank);   // the Markov head's token rows: a pattern that names its row
    for (size_t k = 0; k < w1.size(); ++k) w1[k] = (uint16_t) ((k / kDsRank) * 131 + k % kDsRank);
    uint16_t* d_w1 = dev(w1);
    uint16_t* d_w1r = zeros<uint16_t>(kDsRank);
    bool rows_ok = true;
    const size_t hrow = (size_t) E / 32 * 36, lrow = (size_t) kDsRank / 32 * 36;
    std::uniform_int_distribution<int64_t> pick_row(0, V - 1);
    std::uniform_real_distribution<float> lean(0.f, 1.f);
    // one block of R drafts: the rows (planted toward plant[i] when given), the latents; the screened picks and the exact
    // head's argmax and probability for each
    int differ = 0, prob_bad = 0, drafts = 0;
    double worst_prob = 0;
    const int64_t cluster[6] = {8, 11, 12, 13, 25, 30};
    auto block = [&](const std::vector<int64_t>& plant, float strength, bool count_probs, bool clustered = false) {
        std::vector<uint8_t> hq, lq;
        for (int i = 0; i < R; ++i) {
            auto x = randn(E, 5.f);
            if (clustered) {   // six rows of one tile in token order lead the rest, within a unit of each other
                for (int k = 0; k < 6; ++k) {
                    const int64_t t = cluster[k];
                    double n2 = 0;
                    for (int e = 0; e < E; ++e) n2 += q8_value(head.data(), E, t, e) * q8_value(head.data(), E, t, e);
                    const float a = strength * (1.f - 0.04f * lean(rng));
                    for (int e = 0; e < E; ++e) x[e] += (float) (a * q8_value(head.data(), E, t, e) / n2);
                }
            } else if (!plant.empty()) {
                double n2 = 0;
                for (int e = 0; e < E; ++e) n2 += q8_value(head.data(), E, plant[(size_t) i], e) * q8_value(head.data(), E, plant[(size_t) i], e);
                for (int e = 0; e < E; ++e) x[e] += (float) (strength * q8_value(head.data(), E, plant[(size_t) i], e) / n2);
            }
            const auto q = q8_1(x);
            hq.insert(hq.end(), q.begin(), q.end());
            auto lat = randn(kDsRank, 0.5f);
            for (auto& v : lat) v = std::tanh(v);
            const auto ql = q8_1(lat);
            lq.insert(lq.end(), ql.begin(), ql.end());
        }
        uint8_t *d_hq = dev(hq), *d_lq = dev(lq);
        dspark_head_base(h, d_hq, R, d_approx, nullptr);
        for (int i = 0; i < R; ++i) dspark_head_pick(h, d_hq, d_lq + i * lrow, d_approx, i, scr, d_prev, d_ids, d_conf, d_w1, d_w1r, nullptr);
        const auto ids = host(d_ids, 8);
        rows_ok = rows_ok && std::memcmp(host(d_w1r, kDsRank).data(), w1.data() + (size_t) ids[R - 1] * kDsRank, kDsRank * 2) == 0;
        const auto cf = host(d_conf, 8);
        for (int i = 0; i < R; ++i) {
            dspark_head_exact(h, d_hq, d_lq + i * lrow, i, d_logits, nullptr);
            const auto l = host(d_logits, (size_t) V);
            const int64_t best = std::max_element(l.begin(), l.end()) - l.begin();
            double z = 0;
            for (int64_t v = 0; v < V; ++v) z += std::exp((double) l[v] - l[best]);
            ++drafts;
            differ += best != ids[i];
            if (count_probs) {
                const double rel = std::fabs(cf[i] - 1.0 / z) / (1.0 / z);
                worst_prob = std::max(worst_prob, std::fabs(cf[i] - 1.0 / z));
                prob_bad += std::fabs(cf[i] - 1.0 / z) > 0.05 && rel > 0.1;
            }
        }
        cudaFree(d_hq);
        cudaFree(d_lq);
        return ids;
    };
    // the exact logits against a CPU reference on a few rows
    {
        std::vector<int64_t> plant(R);
        for (auto& p : plant) p = pick_row(rng);
        std::vector<uint8_t> hq = q8_1(randn((size_t) E * R, 5.f)), lq = q8_1(randn((size_t) kDsRank * R, 0.5f));
        uint8_t *d_hq = dev(hq), *d_lq = dev(lq);
        dspark_head_exact(h, d_hq, d_lq + 3 * lrow, 3, d_logits, nullptr);
        const auto l = host(d_logits, (size_t) V);
        std::vector<float> got;
        std::vector<double> ref;
        for (int k = 0; k < 64; ++k) {
            const int64_t v = k * (V - 1) / 63;
            double a = 0, b = 0;
            for (int e = 0; e < E; ++e) a += q8_value(head.data(), E, v, e) * q8_1_value(hq.data() + 3 * hrow, e);
            for (int e = 0; e < kDsRank; ++e) b += q8_value(fold.data(), kDsRank, v, e) * q8_1_value(lq.data() + 3 * lrow, e);
            got.push_back(l[(size_t) v]);
            ref.push_back(30.0 * std::tanh((a + b + fb[(size_t) v]) / 30.0));
        }
        report("head: exact logits", got, ref, 1e-5);
        cudaFree(d_hq);
        cudaFree(d_lq);
    }
    for (int t = 0; t < 12; ++t) {
        std::vector<int64_t> plant(R);
        for (auto& p : plant) p = pick_row(rng);
        block(plant, 22.f + 12.f * lean(rng), true);
    }
    std::printf("%-34s %d of %d picks differ from the exact head; probability worst abs error %.3e\n", "head: planted", differ,
                drafts, worst_prob);
    check("head: planted picks are the exact head's", differ == 0);
    check("head: planted probabilities", prob_bad == 0);
    differ = drafts = 0;
    for (int t = 0; t < 6; ++t) block({}, 26.f, false, true);
    std::printf("%-34s %d of %d picks differ from the exact head\n", "head: six near-best rows together", differ, drafts);
    check("head: near-best rows of one token tile", differ == 0);
    // a tie: row 150000 copied to row 777 (head, fold and bias), the drafts planted at 150000 take 777
    {
        std::vector<uint8_t> h2 = head, f2 = fold;
        std::vector<float> fb2 = fb;
        std::memcpy(&h2[(size_t) 777 * (E / 32) * 34], &head[(size_t) 150000 * (E / 32) * 34], (size_t) (E / 32) * 34);
        std::memcpy(&f2[(size_t) 777 * (kDsRank / 32) * 34], &fold[(size_t) 150000 * (kDsRank / 32) * 34], (size_t) (kDsRank / 32) * 34);
        fb2[777] = fb[150000];
        basalt::core::device_copy(d_head, h2.data(), h2.size(), cudaMemcpyHostToDevice);
        basalt::core::device_copy(d_fold, f2.data(), f2.size(), cudaMemcpyHostToDevice);
        basalt::core::device_copy(d_fb, fb2.data(), fb2.size() * 4, cudaMemcpyHostToDevice);
        dspark_screen_pack(d_head, E, V, d_hsc, nullptr);
        dspark_screen_pack(d_fold, kDsRank, V, d_fsc, nullptr);
        dspark_screen_order(d_fb, V, d_fbp, nullptr);
        differ = drafts = 0;
        const auto ids = block(std::vector<int64_t>(R, 150000), 30.f, false);
        bool ok = differ == 0;
        for (int i = 0; i < R; ++i) ok = ok && ids[i] == 777;
        check("head: a tie takes the lower row", ok);
        basalt::core::device_copy(d_head, head.data(), head.size(), cudaMemcpyHostToDevice);
        basalt::core::device_copy(d_fold, fold.data(), fold.size(), cudaMemcpyHostToDevice);
        basalt::core::device_copy(d_fb, fb.data(), fb.size() * 4, cudaMemcpyHostToDevice);
        dspark_screen_pack(d_head, E, V, d_hsc, nullptr);
        dspark_screen_pack(d_fold, kDsRank, V, d_fsc, nullptr);
        dspark_screen_order(d_fb, V, d_fbp, nullptr);
    }
    // flat logits (no plant): every tile near the best, the overflow path; counted, not failed
    differ = drafts = 0;
    for (int t = 0; t < 4; ++t) block({}, 0.f, false);
    std::printf("%-34s %d of %d picks differ from the exact head (flat logits, the overflow path)\n", "head: unplanted", differ, drafts);
    check("head: the pick's w1 row copied out", rows_ok);
    // timing: the head term of seven rows once, then a draft's pick, on flat and on planted rows
    std::vector<float> xp = randn((size_t) E * R, 5.f);
    for (int i = 0; i < R; ++i) {
        const int64_t t = pick_row(rng);
        double n2 = 0;
        for (int e = 0; e < E; ++e) n2 += q8_value(head.data(), E, t, e) * q8_value(head.data(), E, t, e);
        for (int e = 0; e < E; ++e) xp[(size_t) i * E + e] += (float) (28.0 * q8_value(head.data(), E, t, e) / n2);
    }
    std::vector<uint8_t> hq = q8_1(randn((size_t) E * R, 5.f)), hp = q8_1(xp), lq = q8_1(randn((size_t) kDsRank * R, 0.5f));
    uint8_t *d_hq = dev(hq), *d_hp = dev(hp), *d_lq = dev(lq);
    double us = time_us([&] { dspark_head_base(h, d_hq, R, d_approx, nullptr); });
    timing("head base, 7 rows", us, (double) dspark_screen_bytes(E, V) + (double) R * V * 4);
    us = time_us([&] { dspark_head_pick(h, d_hq, d_lq, d_approx, 0, scr, d_prev, d_ids, d_conf, d_w1, d_w1r, nullptr); });
    timing("head pick, one draft (flat)", us, (double) dspark_screen_bytes(kDsRank, V) + 2.0 * V * 4);
    dspark_head_base(h, d_hp, R, d_approx, nullptr);
    us = time_us([&] { dspark_head_pick(h, d_hp, d_lq, d_approx, 0, scr, d_prev, d_ids, d_conf, d_w1, d_w1r, nullptr); });
    timing("head pick, one draft (planted)", us, (double) dspark_screen_bytes(kDsRank, V) + 2.0 * V * 4);
    d_hq = d_hp;
    us = time_us([&] {
        dspark_head_base(h, d_hq, R, d_approx, nullptr);
        for (int i = 0; i < R; ++i) dspark_head_pick(h, d_hq, d_lq + i * lrow, d_approx, i, scr, d_prev, d_ids, d_conf, d_w1, d_w1r, nullptr);
    });
    timing("head, a block of 7 drafts", us, (double) dspark_screen_bytes(E, V) + R * (double) dspark_screen_bytes(kDsRank, V));
    // timing with real mapped host w1 (PCIe) and stochastic draw mode
    {
        uint16_t* h_w1 = nullptr;
        uint16_t* d_w1_mapped = nullptr;
        cudaHostAlloc((void**) &h_w1, w1.size() * 2, cudaHostAllocMapped | cudaHostAllocPortable);
        std::memcpy(h_w1, w1.data(), w1.size() * 2);
        cudaHostGetDevicePointer((void**) &d_w1_mapped, h_w1, 0);
        DsDrawMeta dm_h{};
        dm_h.pos = 100;
        dm_h.temperature = 1.0f;
        dm_h.top_k = 0;
        dm_h.top_p = 1.0f;
        dm_h.min_p = 0.0f;
        dm_h.min_keep = 1;
        dm_h.seed = 424242ull;
        DsDrawMeta* d_dm = nullptr;
        cudaMalloc(&d_dm, sizeof(DsDrawMeta));
        cudaMemcpy(d_dm, &dm_h, sizeof(DsDrawMeta), cudaMemcpyHostToDevice);
        int32_t* d_qids = zeros<int32_t>((size_t) R * kDsQMax);
        float* d_qp = zeros<float>((size_t) R * kDsQMax);
        dspark_head_base(h, d_hq, R, d_approx, nullptr);
        for (int i = 0; i < R; ++i)
            dspark_head_pick(h, d_hq, d_lq + i * lrow, d_approx, i, scr, d_prev, d_ids, d_conf, d_w1_mapped, d_w1r, nullptr,
                             nullptr, d_dm, d_qids + (size_t) i * kDsQMax, d_qp + (size_t) i * kDsQMax);
        const auto dids = host(d_ids, R);
        const auto dcf = host(d_conf, R);
        const auto hqids = host(d_qids, (size_t) R * kDsQMax);
        const auto hqp = host(d_qp, (size_t) R * kDsQMax);
        bool draw_ok = std::memcmp(host(d_w1r, kDsRank).data(), w1.data() + (size_t) dids[R - 1] * kDsRank, kDsRank * 2) == 0;
        for (int i = 0; i < R && draw_ok; ++i) {
            double qs = 0.0;
            bool in_q = false;
            for (int j = 0; j < kDsQMax; ++j) {
                const int id = hqids[(size_t) i * kDsQMax + j];
                const float pr = hqp[(size_t) i * kDsQMax + j];
                if (id >= 0) {
                    qs += (double) pr;
                    if (id == dids[i] && pr > 0.0f) in_q = true;
                    for (int k = 0; k < j; ++k)
                        if (hqids[(size_t) i * kDsQMax + k] == id) draw_ok = false;   // distinct ids
                }
            }
            if (!in_q || std::fabs(qs - 1.0) > 1e-4 || !(dcf[i] >= 0.0f && dcf[i] <= 1.001f)) draw_ok = false;
        }
        check("head: stochastic draw + q export + mapped w1", draw_ok);
        double us_m = time_us([&] {
            dspark_head_base(h, d_hq, R, d_approx, nullptr);
            for (int i = 0; i < R; ++i)
                dspark_head_pick(h, d_hq, d_lq + i * lrow, d_approx, i, scr, d_prev, d_ids, d_conf, d_w1_mapped, d_w1r, nullptr,
                                 nullptr, d_dm, d_qids + (size_t) i * kDsQMax, d_qp + (size_t) i * kDsQMax);
        });
        timing("head, 7 drafts (mapped w1, drawn)", us_m, (double) dspark_screen_bytes(E, V) + R * (double) dspark_screen_bytes(kDsRank, V));
        cudaFree(d_dm); cudaFree(d_qids); cudaFree(d_qp);
        cudaFreeHost(h_w1);
    }
    // Force the radix path through every digit of the row ID by tying the entire vocabulary.
    check("head: clear tied inputs", cudaMemset(d_fb, 0, V * sizeof(float)) == cudaSuccess &&
                                     cudaMemset(d_hq, 0, R * hrow) == cudaSuccess &&
                                     cudaMemset(d_lq, 0, R * lrow) == cudaSuccess &&
                                     cudaMemset(d_ids, 0xff, R * sizeof(int32_t)) == cudaSuccess);
    dspark_screen_order(d_fb, V, d_fbp, nullptr);
    dspark_head_base(h, d_hq, R, d_approx, nullptr);
    for (int i = 0; i < R; ++i)
        dspark_head_pick(h, d_hq, d_lq + i * lrow, d_approx, i, scr, d_prev, d_ids, d_conf, d_w1, d_w1r, nullptr);
    const auto tied = host(d_ids, R);
    check("head: full tie takes row zero", std::all_of(tied.begin(), tied.end(), [](int id) { return id == 0; }));
}

// Multi-session batched Markov recurrence + screened head (B = 2, 4, 8, 64), both plain and inside a PdlScope (where four short
// recurrence/quantize launches sit between dspark_head_base_batch and dspark_head_pick_batch): every slot's draft ids and
// confidences must match running that slot's solo recurrence + dspark_head_base + dspark_head_pick path bit for bit.
void test_head_batch() {
    const int64_t V = kVocab;
    const int R = kDsDrafts, BMax = 64;
    const auto head = q8_0_rows(V, E, 1.5e-4f, 913u), fold = q8_0_rows(V, kDsRank, 2e-3f, 5151u);
    const auto fb = randn((size_t) V, 0.5f);
    uint8_t *d_head = dev(head), *d_fold = dev(fold);
    float* d_fb = dev(fb);
    void* d_hsc = zeros<uint8_t>(dspark_screen_bytes(E, V));
    void* d_fsc = zeros<uint8_t>(dspark_screen_bytes(kDsRank, V));
    dspark_screen_pack(d_head, E, V, d_hsc, nullptr);
    dspark_screen_pack(d_fold, kDsRank, V, d_fsc, nullptr);
    float* d_fbp = zeros<float>((size_t) dspark_screen_rows(V));
    dspark_screen_order(d_fb, V, d_fbp, nullptr);
    DsHead h{};
    h.head = d_head; h.fold = d_fold; h.fold_b = d_fb;
    h.head_sc = d_hsc; h.fold_sc = d_fsc; h.fold_bp = d_fbp;
    h.n_vocab = V; h.cap = 30.f;

    const auto wsp = bf16s(randn((size_t) kDsRnn * 2 * kDsRank, 0.05f));
    const auto wh = bf16s(randn((size_t) kDsRnn * E, 0.03f));
    const auto wf = bf16s(randn((size_t) kDsRnn * E, 0.03f));
    const auto rb = randn(kDsRnn, 0.2f);
    std::vector<uint16_t> w1((size_t) V * kDsRank);
    for (size_t k = 0; k < w1.size(); ++k) w1[k] = (uint16_t) (((k / kDsRank) * 131 + k % kDsRank) & 0x3fffu);
    uint16_t *d_wsp = dev(wsp), *d_wh = dev(wh), *d_wf = dev(wf), *d_w1 = dev(w1);
    float* d_rb = dev(rb);

    const auto hd = randn((size_t) BMax * R * E, 2.5f);
    const auto frc = randn((size_t) BMax * E, 1.5f);
    std::vector<int32_t> anchors(BMax);
    for (int b = 0; b < BMax; ++b) anchors[b] = 17 + b * 101;
    float *d_hd = dev(hd), *d_frc = dev(frc);

    const size_t hrow = basalt::kernels::native_q8_1_bytes(E, 1);
    const size_t lrow = basalt::kernels::native_q8_1_bytes(kDsRank, 1);
    const size_t scr_stride = (dspark_head_scratch_bytes(V) + 255) & ~(size_t) 255;

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    std::vector<int32_t> ref_ids((size_t) BMax * 8, 0);
    std::vector<float> ref_conf((size_t) BMax * 8, 0.f);
    {
        uint8_t* s_hq = zeros<uint8_t>(R * hrow);
        uint8_t* s_lq = zeros<uint8_t>(R * lrow);
        float* s_approx = zeros<float>((size_t) R * dspark_screen_rows(V));
        float *s_ch = zeros<float>((size_t) R * kDsRnn), *s_cf = zeros<float>(kDsRnn);
        float *s_st = zeros<float>(2 * kDsRank), *s_lat = zeros<float>(kDsRank);
        uint16_t* s_w1r = zeros<uint16_t>(kDsRank);
        void* s_scr = zeros<uint8_t>(scr_stride);
        int32_t *s_prev = zeros<int32_t>(1), *s_ids = zeros<int32_t>(8);
        float* s_conf = zeros<float>(8);
        for (int b = 0; b < BMax; ++b) {
            cudaMemsetAsync(s_st, 0, 2 * kDsRank * 4, st);
            cudaMemcpyAsync(s_prev, &anchors[b], 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(s_w1r, w1.data() + (size_t) anchors[b] * kDsRank, kDsRank * 2, cudaMemcpyHostToDevice, st);
            basalt::kernels::native_quantize_q8_1(d_hd + (size_t) b * R * E, s_hq, E, R, st);
            dspark_head_base(h, s_hq, R, s_approx, st);
            basalt::kernels::bf16_gemv_fp32_mmvf_multi(d_hd + (size_t) b * R * E, E, d_wh, s_ch, kDsRnn, E, kDsRnn, R, st);
            basalt::kernels::bf16_gemv_fp32_mmvf_multi(d_frc + (size_t) b * E, E, d_wf, s_cf, kDsRnn, E, kDsRnn, 1, st);
            for (int i = 0; i < R; ++i) {
                dspark_markov_step(s_ch + (size_t) i * kDsRnn, s_cf, d_rb, d_wsp, s_w1r,
                                   s_st + (i & 1) * kDsRank, s_st + ((i + 1) & 1) * kDsRank, s_lat, st);
                basalt::kernels::native_quantize_q8_1(s_lat, s_lq + i * lrow, kDsRank, 1, st);
                dspark_head_pick(h, s_hq, s_lq + i * lrow, s_approx, i, s_scr, s_prev, s_ids, s_conf, d_w1, s_w1r, st);
            }
            cudaStreamSynchronize(st);
            const auto gi = host(s_ids, R);
            const auto gc = host(s_conf, R);
            std::copy(gi.begin(), gi.end(), ref_ids.begin() + (size_t) b * 8);
            std::copy(gc.begin(), gc.end(), ref_conf.begin() + (size_t) b * 8);
        }
        cudaFree(s_hq); cudaFree(s_lq); cudaFree(s_approx); cudaFree(s_ch); cudaFree(s_cf);
        cudaFree(s_st); cudaFree(s_lat); cudaFree(s_w1r); cudaFree(s_scr);
        cudaFree(s_prev); cudaFree(s_ids); cudaFree(s_conf);
    }

    uint8_t* b_hq = zeros<uint8_t>((size_t) BMax * R * hrow);
    uint8_t* b_lq = zeros<uint8_t>((size_t) BMax * R * lrow);
    float* b_approx = zeros<float>((size_t) BMax * R * dspark_screen_rows(V));
    void* b_cols = zeros<uint8_t>(dspark_head_base_cols_bytes(BMax * R));
    void* b_lc = zeros<uint8_t>(dspark_head_step_cols_bytes(BMax));
    float *b_ch = zeros<float>((size_t) BMax * R * kDsRnn), *b_cf = zeros<float>((size_t) BMax * kDsRnn);
    float *b_st = zeros<float>((size_t) BMax * 2 * kDsRank), *b_lat = zeros<float>((size_t) BMax * kDsRank);
    uint16_t* b_w1r = zeros<uint16_t>((size_t) BMax * kDsRank);
    void* b_scr = zeros<uint8_t>((size_t) BMax * scr_stride);
    int32_t *b_prev = zeros<int32_t>(BMax), *b_ids = zeros<int32_t>((size_t) BMax * 8);
    float* b_conf = zeros<float>((size_t) BMax * 8);

    bool ok = true;
    for (const bool pdl_on : {false, true}) {
        for (const int B : {2, 4, 8, 64}) {
            cudaMemsetAsync(b_st, 0, (size_t) B * 2 * kDsRank * 4, st);
            cudaMemsetAsync(b_approx, 0x7f, (size_t) B * R * dspark_screen_rows(V) * 4, st);
            cudaMemcpyAsync(b_prev, anchors.data(), (size_t) B * 4, cudaMemcpyHostToDevice, st);
            for (int b = 0; b < B; ++b)
                cudaMemcpyAsync(b_w1r + (size_t) b * kDsRank, w1.data() + (size_t) anchors[b] * kDsRank,
                                kDsRank * 2, cudaMemcpyHostToDevice, st);
            {
                basalt::kernels::PdlScope pdl(pdl_on, true);
                for (int r0 = 0; r0 < B * R; r0 += 128)   // the quantizer takes 128 rows a call
                    basalt::kernels::native_quantize_q8_1(d_hd + (size_t) r0 * E, b_hq + (size_t) r0 * hrow, E,
                                                          std::min(128, B * R - r0), st);
                dspark_head_base_batch(h, b_hq, B, R, b_cols, b_approx, st);
                basalt::kernels::bf16_gemv_fp32_mmvf_cols(d_hd, d_wh, b_ch, E, kDsRnn, B * R, st);
                basalt::kernels::bf16_gemv_fp32_mmvf_cols(d_frc, d_wf, b_cf, E, kDsRnn, B, st);
                for (int i = 0; i < R; ++i) {
                    dspark_markov_step_batch(b_ch, b_cf, d_rb, d_wsp, b_w1r, b_st, i, R, B, b_lat, st);
                    void* lq_step = b_lq + (size_t) i * B * lrow;
                    basalt::kernels::native_quantize_q8_1(b_lat, lq_step, kDsRank, B, st);
                    dspark_head_pick_batch(h, b_hq, lq_step, b_approx, i, R, B, b_lc, b_scr, scr_stride,
                                           b_prev, b_ids, b_conf, d_w1, b_w1r, st);
                }
            }
            cudaStreamSynchronize(st);
            const auto gi = host(b_ids, (size_t) B * 8);
            const auto gc = host(b_conf, (size_t) B * 8);
            for (int b = 0; b < B; ++b) {
                ok = ok && std::memcmp(&gi[(size_t) b * 8], &ref_ids[(size_t) b * 8], R * 4) == 0;
                ok = ok && std::memcmp(&gc[(size_t) b * 8], &ref_conf[(size_t) b * 8], R * 4) == 0;
            }
        }
    }
    check("batched Markov + head vs solo (B=2,4,8,64, plain & PDL)", ok);
    std::printf("  head pick batch, one draft of 64 slots: %8.1f us\n", time_us([&] {
                    dspark_head_pick_batch(h, b_hq, b_lq, b_approx, 0, R, 64, b_lc, b_scr, scr_stride, b_prev, b_ids, b_conf, d_w1,
                                           b_w1r, st);
                }));

    cudaStreamDestroy(st);
    cudaFree(b_cols);
    cudaFree(b_hq); cudaFree(b_lq); cudaFree(b_approx); cudaFree(b_ch); cudaFree(b_cf);
    cudaFree(b_st); cudaFree(b_lat); cudaFree(b_w1r); cudaFree(b_scr);
    cudaFree(b_prev); cudaFree(b_ids); cudaFree(b_conf);
    cudaFree(d_head); cudaFree(d_fold); cudaFree(d_fb); cudaFree(d_hsc); cudaFree(d_fsc); cudaFree(d_fbp);
    cudaFree(d_wsp); cudaFree(d_wh); cudaFree(d_wf); cudaFree(d_w1); cudaFree(d_rb);
    cudaFree(d_hd); cudaFree(d_frc);
}

// The batched head screen (int8 tensor cores) against dspark_head_base, bit for bit, for every row of count x n_max columns
// (n_max 1..7, up to 64 sessions x 4 = 256 columns, column counts that are not a multiple of 8), and its time at 8, 128 and
// 256 columns.
void test_head_base_batch() {
    const int64_t V = kVocab;
    const int CMax = 256;
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    const auto head = q8_0_rows(V, E, 1.5e-4f, 2718u);
    uint8_t* d_head = dev(head);
    void* d_hsc = zeros<uint8_t>(dspark_screen_bytes(E, V));
    dspark_screen_pack(d_head, E, V, d_hsc, nullptr);
    DsHead h{};
    h.head = d_head; h.head_sc = d_hsc; h.n_vocab = V;
    const int64_t n_pad = dspark_screen_rows(V);
    const size_t hrow = basalt::kernels::native_q8_1_bytes(E, 1);
    const auto hd = randn((size_t) CMax * E, 2.5f);
    float* d_hd = dev(hd);
    uint8_t* d_hq = zeros<uint8_t>((size_t) CMax * hrow);
    for (int c0 = 0; c0 < CMax; c0 += 128)
        basalt::kernels::native_quantize_q8_1(d_hd + (size_t) c0 * E, d_hq + (size_t) c0 * hrow, E, 128, st);
    float* ref = zeros<float>((size_t) CMax * n_pad);
    for (int r0 = 0; r0 < CMax; r0 += kDsDrafts) {
        const int rows = std::min(kDsDrafts, CMax - r0);
        dspark_head_base(h, d_hq + (size_t) r0 * hrow, rows, ref + (size_t) r0 * n_pad, st);
    }
    const auto want = host(ref, (size_t) CMax * n_pad);
    float* got = zeros<float>((size_t) CMax * n_pad);
    void* cols = zeros<uint8_t>(dspark_head_base_cols_bytes(CMax));
    bool ok = true;
    const int shapes[][2] = {{1, 1}, {1, 7}, {3, 5}, {16, 7}, {33, 3}, {64, 2}, {64, 4}, {36, 7}};
    for (const auto& sh : shapes) {
        const int count = sh[0], n_max = sh[1], c = count * n_max;
        cudaMemset(got, 0x7f, (size_t) c * n_pad * 4);
        dspark_head_base_batch(h, d_hq, count, n_max, cols, got, st);
        const auto g = host(got, (size_t) c * n_pad);
        const bool same = std::memcmp(g.data(), want.data(), (size_t) c * n_pad * 4) == 0;
        if (!same) std::printf("  head base batch %d x %d differs\n", count, n_max);
        ok = ok && same;
    }
    check("head base batch == head base (bits)", ok);
    for (const int c : {8, 128, 256})
        std::printf("  head base batch %3d columns: %8.1f us\n", c,
                    time_us([&] { dspark_head_base_batch(h, d_hq, c / 4 ? c / 4 : 1, c >= 4 ? 4 : c, cols, got, st); }));
    cudaFree(d_head); cudaFree(d_hsc); cudaFree(d_hd); cudaFree(d_hq); cudaFree(ref); cudaFree(got); cudaFree(cols);
    cudaStreamDestroy(st);
}

}  // namespace inkling2_dspark_parity_detail
