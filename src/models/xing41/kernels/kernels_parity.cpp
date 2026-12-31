// src/models/xing41/kernels/kernels_parity.cpp - GPU parity tests for Xing4.1-Flash MLA + DSA + IndexShare kernels.
#include "models/xing41/kernels/mla_dsa.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

using namespace basalt::models::xing41;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA FAIL (%s): %s\n", what, cudaGetErrorString(e));
        ++g_fail;
    }
}

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        if (count) ck(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc");
    }
    ~DevBuf() {
        if (p) cudaFree(p);
    }
    void upload(const std::vector<T>& v) { ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D"); }
    void zero() { ck(cudaMemset(p, 0, n * sizeof(T)), "memset"); }
    std::vector<T> download() const {
        std::vector<T> out(n);
        ck(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
        return out;
    }
};

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return std::sqrt(num / (den + 1e-24));
}

std::vector<float> rand_vec(std::mt19937& rng, size_t n, float scale = 0.5f) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

void test_yarn_math() {
    // Anti-tautology ground truth for Xing4.1-Flash release config:
    // qk_head_dim=192, factor=32, mscale_all_dim=1.0:
    // mscale = 0.1 * ln(32) + 1 = 1.34657359028 -> mscale^2 / sqrt(192) = 0.13086055...
    const float sc = yarn_attn_scale(192, 32.0f, 1.0f);
    check(std::fabs(sc - 0.13086055f) < 1e-6f, "yarn_attn_scale matches analytical ground truth");

    const RopeTable rt = make_yarn_rope_table(64, 100000.0f, 32.0f, 32768, 32.0f, 1.0f);
    // First pair (i=0) is high frequency (ramp=0): inv_freq = 1 / 100000^0 = 1.0
    check(std::fabs(rt.step[0] - 1.0f) < 1e-6f, "YaRN high-freq pair 0 stays unscaled (1.0)");
    // Last pair (i=31) is low frequency (ramp=1): inv_freq = 1 / (32 * 100000^(62/64))
    const double want31 = 1.0 / (32.0 * std::pow(100000.0, 62.0 / 64.0));
    check(std::fabs((double) rt.step[31] - want31) / want31 < 1e-5, "YaRN low-freq pair 31 interpolated by 1/32");
}

void test_indexer_select_ties() {
    constexpr int T = 6, stride = 4099, top_k = 257;
    const std::vector<int32_t> pos = {30, top_k - 1, top_k, 1028, 4096, stride - 1};
    std::vector<float> scores(T * stride, 1000.0f);
    std::vector<int32_t> expected;
    for (int t = 0; t < T; ++t) {
        float* row = scores.data() + t * stride;
        std::vector<int32_t> ids;
        for (int k = 0; k <= pos[t]; ++k) {
            row[k] = t == 3 ? -1.0f : (float) ((k * 37) % 19 - 9);
            if (t == 5) row[k] = 1.0f + (float) ((k * 71) % 521) * 0x1p-23f;
            ids.push_back(k);
        }
        if ((int) ids.size() > top_k) {
            std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return row[a] > row[b]; });
            ids.resize(top_k);
            const float threshold = row[ids.back()];
            const auto ties = std::find_if(ids.begin(), ids.end(), [&](int k) { return row[k] == threshold; });
            std::sort(ids.begin(), ties);
        }
        ids.resize(top_k, -1);
        expected.insert(expected.end(), ids.begin(), ids.end());
    }

    DevBuf<float> d_scores(scores.size());
    DevBuf<int32_t> d_pos(T), d_sel(expected.size());
    d_scores.upload(scores);
    d_pos.upload(pos);
    dsa_indexer_select_cached(d_scores.p, stride, d_pos.p, T, top_k, d_sel.p, nullptr);
    check(d_sel.download() == expected, "causal top-k exact winners, lower-index ties and padding");
}

void test_indexer_and_mla(bool fp8) {
    std::mt19937 rng(fp8 ? 102 : 101);
    const int T = 28;        // > top_k so both seq_len <= top_k and seq_len > top_k are exercised
    const int NH = 16;
    const int NOPE = 128;
    const int ROPE = 64;
    const int LORA = 512;
    const int IH = 64;
    const int IDIM = 128;
    const int TOPK = 16;

    const RopeTable rt = make_yarn_rope_table(ROPE, 100000.0f, 32.0f, 32768, 32.0f, 1.0f);
    DevBuf<float> d_rope_step(32);
    d_rope_step.upload(std::vector<float>(rt.step, rt.step + 32));
    const float attn_scale = yarn_attn_scale(NOPE + ROPE, 32.0f, 1.0f);

    std::vector<int32_t> pos(T);
    for (int t = 0; t < T; ++t) pos[t] = t;

    // 1. Indexer prepare + causal Top-K
    auto h_iq = rand_vec(rng, (size_t) T * IH * IDIM, 0.3f);
    auto h_ik = rand_vec(rng, (size_t) T * IDIM, 0.5f);
    auto h_knw = rand_vec(rng, IDIM, 0.2f);
    for (float& x : h_knw) x += 1.0f;
    auto h_knb = rand_vec(rng, IDIM, 0.05f);
    auto h_iw = rand_vec(rng, (size_t) T * IH, 0.4f);

    // Independent FP64 CPU reference for indexer
    std::vector<double> ref_iq(h_iq.begin(), h_iq.end());
    std::vector<double> ref_ik(h_ik.begin(), h_ik.end());
    for (int t = 0; t < T; ++t) {
        double mean = 0.0;
        for (int d = 0; d < IDIM; ++d) mean += ref_ik[(size_t) t * IDIM + d];
        mean /= IDIM;
        double var = 0.0;
        for (int d = 0; d < IDIM; ++d) {
            const double diff = ref_ik[(size_t) t * IDIM + d] - mean;
            var += diff * diff;
        }
        const double inv = 1.0 / std::sqrt(var / IDIM + 1e-6);
        for (int d = 0; d < IDIM; ++d) {
            ref_ik[(size_t) t * IDIM + d] = (ref_ik[(size_t) t * IDIM + d] - mean) * inv * h_knw[d] + h_knb[d];
        }
        // NeoX partial RoPE on ik and iq
        for (int i = 0; i < ROPE / 2; ++i) {
            const double ang = (double) t * (double) rt.step[i];
            const double c = std::cos(ang), s = std::sin(ang);
            double& k0 = ref_ik[(size_t) t * IDIM + i];
            double& k1 = ref_ik[(size_t) t * IDIM + i + ROPE / 2];
            const double nk0 = k0 * c - k1 * s, nk1 = k0 * s + k1 * c;
            k0 = nk0;
            k1 = nk1;
            for (int h = 0; h < IH; ++h) {
                double& q0 = ref_iq[((size_t) t * IH + h) * IDIM + i];
                double& q1 = ref_iq[((size_t) t * IH + h) * IDIM + i + ROPE / 2];
                const double nq0 = q0 * c - q1 * s, nq1 = q0 * s + q1 * c;
                q0 = nq0;
                q1 = nq1;
            }
        }
    }

    DevBuf<float> d_iq(h_iq.size()), d_ik(h_ik.size()), d_knw(IDIM), d_knb(IDIM), d_iw(h_iw.size());
    DevBuf<int32_t> d_pos(T), d_sel((size_t) T * TOPK);
    const size_t idx_row_bytes = fp8 ? (size_t) kIdxFp4RowBytes : (size_t) IDIM * 2;
    DevBuf<uint8_t> d_idx_cache((size_t) T * idx_row_bytes);
    DevBuf<float> d_scores((size_t) T * T);
    d_iq.upload(h_iq);
    d_ik.upload(h_ik);
    d_knw.upload(h_knw);
    d_knb.upload(h_knb);
    d_iw.upload(h_iw);
    d_pos.upload(pos);

    dsa_indexer_prepare(d_iq.p, d_ik.p, d_knw.p, d_knb.p, d_pos.p, T, IH, IDIM, ROPE, 1e-6f, d_rope_step.p,
                        d_idx_cache.p, fp8, nullptr);
    dsa_indexer_topk(d_iq.p, d_iw.p, d_idx_cache.p, d_pos.p, T, IH, IDIM, TOPK, fp8, d_scores.p, T, d_sel.p, nullptr);
    ck(cudaDeviceSynchronize(), "indexer sync");
    const auto got_sel = d_sel.download();

    int bad_bounds = 0, exact_matches = 0, total_checked = 0;
    const double wscale = 1.0 / std::sqrt((double) (IDIM * IH));
    for (int t = 0; t < T; ++t) {
        const int seq_len = t + 1;
        std::set<int32_t> got_set;
        for (int j = 0; j < TOPK; ++j) {
            const int32_t c = got_sel[(size_t) t * TOPK + j];
            if (j < seq_len) {
                if (c < 0 || c > t) ++bad_bounds;
                got_set.insert(c);
            } else if (c != -1) {
                ++bad_bounds;
            }
        }
        if ((int) got_set.size() != std::min(TOPK, seq_len)) ++bad_bounds;
        if (seq_len > TOPK) {
            std::vector<std::pair<double, int>> sc(seq_len);
            for (int k = 0; k < seq_len; ++k) {
                double tot = 0.0;
                for (int h = 0; h < IH; ++h) {
                    double dot = 0.0;
                    for (int d = 0; d < IDIM; ++d)
                        dot += ref_iq[((size_t) t * IH + h) * IDIM + d] * ref_ik[(size_t) k * IDIM + d];
                    if (dot > 0.0) tot += dot * (double) h_iw[(size_t) t * IH + h] * wscale;
                }
                sc[k] = {tot, k};
            }
            std::stable_sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (int j = 0; j < TOPK; ++j) {
                ++total_checked;
                if (got_set.count(sc[j].second)) ++exact_matches;
            }
        }
    }
    check(bad_bounds == 0, fp8 ? "indexer fp8 causal bounds & uniqueness" : "indexer fp16 causal bounds & uniqueness");
    const double overlap = (double) exact_matches / (double) std::max(total_checked, 1);
    std::printf("  indexer (%s): top-%d overlap vs fp64 = %.4f (%d/%d)\n", fp8 ? "fp8/mxfp4" : "fp16", TOPK, overlap,
                exact_matches, total_checked);
    check(overlap >= (fp8 ? 0.85 : 0.99), fp8 ? "indexer fp8/mxfp4 top-k overlap >= 85%" : "indexer fp16 top-k overlap >= 99%");

    // 2. MLA Q/KV RoPE + Store + Pre-absorbed Sparse Attention (NO sink, explicit YaRN attn_scale)
    auto h_q = rand_vec(rng, (size_t) T * NH * (NOPE + ROPE), 0.3f);
    auto h_kva = rand_vec(rng, (size_t) T * (LORA + ROPE), 0.4f);
    auto h_kvnw = rand_vec(rng, LORA, 0.1f);
    for (float& x : h_kvnw) x += 1.0f;
    auto h_qlat = rand_vec(rng, (size_t) NH * T * LORA, 0.25f);

    DevBuf<float> d_q(h_q.size()), d_kva(h_kva.size()), d_kvnw(LORA), d_qlat(h_qlat.size()), d_olat((size_t) NH * T * LORA);
    const size_t kv_row_bytes = fp8 ? (size_t) kDsaFp8RowBytes : (size_t) (LORA + ROPE) * 2;
    DevBuf<uint8_t> d_kv_cache((size_t) T * kv_row_bytes);
    d_q.upload(h_q);
    d_kva.upload(h_kva);
    d_kvnw.upload(h_kvnw);
    d_qlat.upload(h_qlat);

    dsa_qkv_rope_and_store(d_q.p, d_kva.p, d_kvnw.p, d_pos.p, T, NH, NOPE, ROPE, LORA, 1e-6f, d_rope_step.p,
                           d_kv_cache.p, fp8, nullptr);
    dsa_mla_attention_preabsorbed(d_qlat.p, d_q.p, d_kv_cache.p, d_sel.p, T, NH, NOPE, TOPK, attn_scale, fp8, d_olat.p,
                                  nullptr);
    ck(cudaDeviceSynchronize(), "mla sync");
    const auto got_olat = d_olat.download();

    // Independent FP64 CPU reference for MLA
    std::vector<double> ref_ckv((size_t) T * LORA), ref_kpe((size_t) T * ROPE);
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int c = 0; c < LORA; ++c) {
            const double v = h_kva[(size_t) t * (LORA + ROPE) + c];
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / LORA + 1e-6);
        for (int c = 0; c < LORA; ++c) ref_ckv[(size_t) t * LORA + c] = h_kva[(size_t) t * (LORA + ROPE) + c] * inv * h_kvnw[c];
        for (int pr = 0; pr < ROPE / 2; ++pr) {
            const double ang = (double) t * (double) rt.step[pr];
            const double cs = std::cos(ang), sn = std::sin(ang);
            const double x0 = h_kva[(size_t) t * (LORA + ROPE) + LORA + 2 * pr];
            const double x1 = h_kva[(size_t) t * (LORA + ROPE) + LORA + 2 * pr + 1];
            ref_kpe[(size_t) t * ROPE + 2 * pr] = x0 * cs - x1 * sn;
            ref_kpe[(size_t) t * ROPE + 2 * pr + 1] = x0 * sn + x1 * cs;
        }
    }
    std::vector<float> ref_olat((size_t) NH * T * LORA, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < NH; ++h) {
            std::vector<double> qpe(ROPE);
            for (int pr = 0; pr < ROPE / 2; ++pr) {
                const double ang = (double) t * (double) rt.step[pr];
                const double cs = std::cos(ang), sn = std::sin(ang);
                const size_t base = ((size_t) t * NH + h) * (NOPE + ROPE) + NOPE + 2 * pr;
                qpe[2 * pr] = h_q[base] * cs - h_q[base + 1] * sn;
                qpe[2 * pr + 1] = h_q[base] * sn + h_q[base + 1] * cs;
            }
            std::vector<int> cells;
            std::vector<double> scs;
            double m = -1e300;
            for (int j = 0; j < TOPK; ++j) {
                const int c = got_sel[(size_t) t * TOPK + j];
                if (c < 0) break;
                double dot = 0.0;
                for (int d = 0; d < LORA; ++d) dot += (double) h_qlat[((size_t) h * T + t) * LORA + d] * ref_ckv[(size_t) c * LORA + d];
                for (int d = 0; d < ROPE; ++d) dot += qpe[d] * ref_kpe[(size_t) c * ROPE + d];
                dot *= (double) attn_scale;
                if (dot > m) m = dot;
                cells.push_back(c);
                scs.push_back(dot);
            }
            double l = 0.0;
            for (double& s : scs) {
                s = std::exp(s - m);
                l += s;
            }
            for (int d = 0; d < LORA; ++d) {
                double acc = 0.0;
                for (size_t i = 0; i < cells.size(); ++i) acc += (scs[i] / l) * ref_ckv[(size_t) cells[i] * LORA + d];
                ref_olat[((size_t) h * T + t) * LORA + d] = (float) acc;
            }
        }
    }
    const double err = rel_l2(got_olat, ref_olat);
    std::printf("  mla_preabsorbed (%s, no sink, YaRN): rel_l2 = %.3e\n", fp8 ? "fp8" : "fp16", err);
    check(err < (fp8 ? 3e-2 : 2e-3), fp8 ? "mla fp8 rel_l2 < 3e-2" : "mla fp16 rel_l2 < 2e-3");
}

void test_ops() {
    std::mt19937 rng(7);
    const int T = 5, K = 4, E = 256;
    auto h_rows = rand_vec(rng, (size_t) T * K * E);
    auto h_w = rand_vec(rng, (size_t) T * K);
    auto h_out = rand_vec(rng, (size_t) T * E);
    auto ref_out = h_out;
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < E; ++d) {
            double acc = ref_out[(size_t) t * E + d];
            for (int k = 0; k < K; ++k) acc += (double) h_w[(size_t) t * K + k] * h_rows[((size_t) t * K + k) * E + d];
            ref_out[(size_t) t * E + d] = (float) acc;
        }
    }
    DevBuf<float> d_rows(h_rows.size()), d_w(h_w.size()), d_out(h_out.size());
    d_rows.upload(h_rows);
    d_w.upload(h_w);
    d_out.upload(h_out);
    expert_weighted_sum_add(d_rows.p, d_w.p, T, K, E, d_out.p, nullptr);
    ck(cudaDeviceSynchronize(), "expert_sum sync");
    const double err = rel_l2(d_out.download(), ref_out);
    check(err < 1e-6, "expert_weighted_sum_add matches fp64 ref");

    // Verify weighted_sum_map (including -1 skipped entries and non-identity permutation)
    std::vector<int32_t> h_map((size_t) T * K);
    for (int i = 0; i < T * K; ++i) h_map[(size_t) i] = (i % 7 == 0) ? -1 : (T * K - 1 - i);
    std::vector<float> ref_map((size_t) T * E, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < E; ++d) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                const int32_t r = h_map[(size_t) t * K + k];
                if (r >= 0) acc += (double) h_w[(size_t) t * K + k] * h_rows[(size_t) r * E + d];
            }
            ref_map[(size_t) t * E + d] = (float) acc;
        }
    }
    DevBuf<int32_t> d_map(h_map.size());
    DevBuf<float> d_map_out((size_t) T * E);
    d_map.upload(h_map);
    weighted_sum_map(d_rows.p, d_map.p, d_w.p, T, K, E, d_map_out.p, nullptr);
    ck(cudaDeviceSynchronize(), "weighted_sum_map sync");
    check(rel_l2(d_map_out.download(), ref_map) < 1e-6, "weighted_sum_map matches fp64 ref");

    // Verify mla_unpack_kv_b_f32 for F32
    const int NH = 4, NOPE = 128, VD = 128, LORA = 512;
    auto h_kvb = rand_vec(rng, (size_t) NH * (NOPE + VD) * LORA);
    DevBuf<float> d_kvb(h_kvb.size()), d_uk((size_t) NH * NOPE * LORA), d_uv((size_t) NH * VD * LORA);
    d_kvb.upload(h_kvb);
    mla_unpack_kv_b_f32(d_kvb.p, 0 /* F32 */, NH, NOPE, VD, LORA, d_uk.p, d_uv.p, nullptr);
    ck(cudaDeviceSynchronize(), "unpack kv_b sync");
    const auto uk = d_uk.download();
    const auto uv = d_uv.download();
    bool exact = true;
    for (int h = 0; h < NH; ++h) {
        for (int r = 0; r < NOPE; ++r)
            for (int c = 0; c < LORA; ++c)
                if (uk[((size_t) h * NOPE + r) * LORA + c] != h_kvb[((size_t) h * (NOPE + VD) + r) * LORA + c]) exact = false;
        for (int r = 0; r < VD; ++r)
            for (int c = 0; c < LORA; ++c)
                if (uv[((size_t) h * VD + r) * LORA + c] != h_kvb[((size_t) h * (NOPE + VD) + NOPE + r) * LORA + c]) exact = false;
    }
    check(exact, "mla_unpack_kv_b_f32 F32 splits W_UK and W_UV bit-exact");

    // Verify direct Q-absorb and V-unabsorb (T=1 and T=5) for F32 against FP64 reference.
    for (int Tq : {1, 5}) {
        const int ROPE = 64;
        auto h_q = rand_vec(rng, (size_t) Tq * NH * (NOPE + ROPE), 0.3f);
        auto h_olat = rand_vec(rng, (size_t) NH * Tq * LORA, 0.3f);
        DevBuf<float> d_q(h_q.size()), d_qlat((size_t) NH * Tq * LORA);
        DevBuf<float> d_ol(h_olat.size()), d_oth((size_t) Tq * NH * VD);
        d_q.upload(h_q);
        d_ol.upload(h_olat);
        mla_q_absorb_direct(d_kvb.p, 0 /* F32 */, d_q.p, Tq, NH, NOPE, ROPE, VD, LORA, d_qlat.p, nullptr);
        mla_v_unabsorb_direct(d_kvb.p, 0 /* F32 */, d_ol.p, Tq, NH, NOPE, VD, LORA, d_oth.p, nullptr);
        ck(cudaDeviceSynchronize(), "direct kv_b sync");
        const auto got_ql = d_qlat.download();
        const auto got_ot = d_oth.download();

        std::vector<float> ref_ql((size_t) NH * Tq * LORA, 0.0f);
        std::vector<float> ref_ot((size_t) Tq * NH * VD, 0.0f);
        for (int h = 0; h < NH; ++h) {
            for (int t = 0; t < Tq; ++t) {
                for (int c = 0; c < LORA; ++c) {
                    double acc = 0.0;
                    for (int d = 0; d < NOPE; ++d)
                        acc += (double) h_q[((size_t) t * NH + h) * (NOPE + ROPE) + d] *
                               (double) h_kvb[((size_t) h * (NOPE + VD) + d) * LORA + c];
                    ref_ql[((size_t) h * Tq + t) * LORA + c] = (float) acc;
                }
                for (int v = 0; v < VD; ++v) {
                    double acc = 0.0;
                    for (int c = 0; c < LORA; ++c)
                        acc += (double) h_olat[((size_t) h * Tq + t) * LORA + c] *
                               (double) h_kvb[((size_t) h * (NOPE + VD) + NOPE + v) * LORA + c];
                    ref_ot[((size_t) t * NH + h) * VD + v] = (float) acc;
                }
            }
        }
        const double eq = rel_l2(got_ql, ref_ql);
        const double ev = rel_l2(got_ot, ref_ot);
        std::printf("  direct kv_b (F32, T=%d): q_absorb rel_l2=%.3e, v_unabsorb rel_l2=%.3e\n", Tq, eq, ev);
        check(eq < 1e-6, "mla_q_absorb_direct F32 matches fp64 ref");
        check(ev < 1e-6, "mla_v_unabsorb_direct F32 matches fp64 ref");
    }
}

void test_mla_split_k(bool fp8) {
    std::mt19937 rng(fp8 ? 302 : 301);
    const int SEQ = 300;
    const int TOPK = 256;
    const int NH = 32;
    const int NOPE = 128;
    const int ROPE = 64;
    const int LORA = 512;
    const float attn_scale = yarn_attn_scale(NOPE + ROPE, 32.0f, 1.0f);

    const RopeTable rt = make_yarn_rope_table(ROPE, 100000.0f, 32.0f, 32768, 32.0f, 1.0f);
    DevBuf<float> d_rope_step(32);
    d_rope_step.upload(std::vector<float>(rt.step, rt.step + 32));

    // Populate SEQ KV cache entries
    auto h_kva = rand_vec(rng, (size_t) SEQ * (LORA + ROPE), 0.4f);
    auto h_kvnw = rand_vec(rng, LORA, 0.1f);
    for (float& x : h_kvnw) x += 1.0f;
    std::vector<int32_t> pos_all(SEQ);
    for (int i = 0; i < SEQ; ++i) pos_all[i] = i;
    auto h_q_dummy = rand_vec(rng, (size_t) SEQ * NH * (NOPE + ROPE), 0.1f);

    DevBuf<float> d_qd(h_q_dummy.size()), d_kva(h_kva.size()), d_kvnw(LORA);
    DevBuf<int32_t> d_pos_all(SEQ);
    const size_t kv_row_bytes = fp8 ? (size_t) kDsaFp8RowBytes : (size_t) (LORA + ROPE) * 2;
    DevBuf<uint8_t> d_kv_cache((size_t) SEQ * kv_row_bytes);
    d_qd.upload(h_q_dummy);
    d_kva.upload(h_kva);
    d_kvnw.upload(h_kvnw);
    d_pos_all.upload(pos_all);
    dsa_qkv_rope_and_store(d_qd.p, d_kva.p, d_kvnw.p, d_pos_all.p, SEQ, NH, NOPE, ROPE, LORA, 1e-6f, d_rope_step.p,
                           d_kv_cache.p, fp8, nullptr);

    // Test T=1 (full 256 active) and T=3 (mixed: 256 active, 80 active + -1 padding, 10 active + -1 padding)
    for (int T : {1, 3}) {
        auto h_q = rand_vec(rng, (size_t) T * NH * (NOPE + ROPE), 0.3f);
        auto h_qlat = rand_vec(rng, (size_t) NH * T * LORA, 0.25f);
        std::vector<int32_t> h_sel((size_t) T * TOPK, -1);
        for (int t = 0; t < T; ++t) {
            const int active = (t == 0) ? TOPK : (t == 1 ? 80 : 10);
            for (int j = 0; j < active; ++j) h_sel[(size_t) t * TOPK + j] = (j * 7 + t * 3) % SEQ;
        }
        DevBuf<float> d_q(h_q.size()), d_qlat(h_qlat.size());
        DevBuf<int32_t> d_sel(h_sel.size());
        DevBuf<float> d_single((size_t) NH * T * LORA), d_split((size_t) NH * T * LORA);
        DevBuf<float> d_ws(dsa_mla_split_ws_floats(8, NH, T));
        d_q.upload(h_q);
        d_qlat.upload(h_qlat);
        d_sel.upload(h_sel);

        dsa_mla_attention_preabsorbed(d_qlat.p, d_q.p, d_kv_cache.p, d_sel.p, T, NH, NOPE, TOPK, attn_scale, fp8,
                                      d_single.p, nullptr, nullptr, 0);
        dsa_mla_attention_preabsorbed(d_qlat.p, d_q.p, d_kv_cache.p, d_sel.p, T, NH, NOPE, TOPK, attn_scale, fp8,
                                      d_split.p, nullptr, d_ws.p, 8);
        ck(cudaDeviceSynchronize(), "split_k mla sync");
        const double diff = rel_l2(d_split.download(), d_single.download());
        std::printf("  mla_split_k (%s, T=%d, top_k=%d): rel_l2 vs single = %.3e\n", fp8 ? "fp8" : "fp16", T, TOPK,
                    diff);
        check(diff < 1e-6, "mla Split-K matches single-pass within 1e-6");
    }
}

void test_tc_indexer(bool fp8) {
    std::mt19937 rng(fp8 ? 9021 : 9022);
    const int SEQ = 620;
    const int T = 16;
    const int IH = 16;
    const int ID = 128;
    const int ROPE = 64;
    const int TOPK = 64;
    const int TILE = 256;

    const RopeTable rt = make_yarn_rope_table(ROPE, 10000.0f, 32.0f, 4096, 32.0f, 1.0f);
    DevBuf<float> d_rope_step(32);
    d_rope_step.upload(std::vector<float>(rt.step, rt.step + 32));

    auto h_iq_all = rand_vec(rng, (size_t) SEQ * IH * ID, 0.4f);
    auto h_ik_all = rand_vec(rng, (size_t) SEQ * ID, 0.4f);
    auto h_knw = rand_vec(rng, ID, 0.5f);
    auto h_knb = rand_vec(rng, ID, 0.1f);
    auto h_iw = rand_vec(rng, (size_t) T * IH, 0.5f);
    std::vector<int32_t> pos_all(SEQ);
    for (int i = 0; i < SEQ; ++i) pos_all[i] = i;

    const size_t idx_row_bytes = fp8 ? (size_t) kIdxFp4RowBytes : (size_t) ID * 2;
    DevBuf<float> d_iq_all(h_iq_all.size()), d_ik_all(h_ik_all.size()), d_knw(ID), d_knb(ID);
    DevBuf<int32_t> d_pos_all(SEQ);
    DevBuf<uint8_t> d_idx_cache((size_t) SEQ * idx_row_bytes);
    d_iq_all.upload(h_iq_all);
    d_ik_all.upload(h_ik_all);
    d_knw.upload(h_knw);
    d_knb.upload(h_knb);
    d_pos_all.upload(pos_all);
    dsa_indexer_prepare(d_iq_all.p, d_ik_all.p, d_knw.p, d_knb.p, d_pos_all.p, SEQ, IH, ID, ROPE, 1e-6f, d_rope_step.p,
                        d_idx_cache.p, fp8, nullptr);

    // Query last T tokens [SEQ-T .. SEQ-1]
    const int q0 = SEQ - T;
    std::vector<int32_t> q_pos(T);
    for (int t = 0; t < T; ++t) q_pos[t] = q0 + t;
    DevBuf<int32_t> d_qpos(T);
    DevBuf<float> d_iw(h_iw.size());
    d_qpos.upload(q_pos);
    d_iw.upload(h_iw);

    DevBuf<float> d_sc_ref((size_t) T * SEQ), d_sc_tc((size_t) T * SEQ);
    DevBuf<int32_t> d_sel_ref((size_t) T * TOPK), d_sel_tc((size_t) T * TOPK);
    const float* d_iq_q = d_iq_all.p + (size_t) q0 * IH * ID;
    dsa_indexer_topk(d_iq_q, d_iw.p, d_idx_cache.p, d_qpos.p, T, IH, ID, TOPK, fp8, d_sc_ref.p, SEQ, d_sel_ref.p,
                     nullptr);

    // BF16 TC-indexer path
    cublasHandle_t blas = nullptr;
    check(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS, "cublasCreate in tc_indexer test");
    DevBuf<uint16_t> d_q_bf16((size_t) T * IH * ID), d_k_bf16((size_t) TILE * ID);
    DevBuf<float> d_dots((size_t) T * IH * TILE);
    basalt::kernels::f32_to_bf16_bulk(d_iq_q, d_q_bf16.p, (int64_t) T * IH * ID, nullptr);
    const float alpha = 1.0f, beta = 0.0f;
    for (int k0 = 0; k0 < SEQ; k0 += TILE) {
        const int kn = std::min(TILE, SEQ - k0);
        dsa_dequant_idx_k_bf16(d_idx_cache.p, k0, kn, ID, fp8, d_k_bf16.p, nullptr);
        check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, kn, T * IH, ID, &alpha, d_k_bf16.p, CUDA_R_16BF, ID,
                           d_q_bf16.p, CUDA_R_16BF, ID, &beta, d_dots.p, CUDA_R_32F, kn, CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS,
              "cublasGemmEx BF16 TC indexer");
        dsa_indexer_reduce_tile(d_dots.p, d_iw.p, d_qpos.p, T, IH, ID, TOPK, k0, kn, d_sc_tc.p, SEQ, nullptr);
    }
    dsa_indexer_select_cached(d_sc_tc.p, SEQ, d_qpos.p, T, TOPK, d_sel_tc.p, nullptr);
    ck(cudaDeviceSynchronize(), "tc_indexer sync");
    cublasDestroy(blas);

    const auto sc_ref = d_sc_ref.download();
    const auto sc_tc = d_sc_tc.download();
    double num = 0.0, den = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k <= q_pos[t]; ++k) {
            const double a = sc_tc[(size_t) t * SEQ + k];
            const double b = sc_ref[(size_t) t * SEQ + k];
            num += (a - b) * (a - b);
            den += b * b;
        }
    }
    const double rel = std::sqrt(num / std::max(den, 1e-12));
    const auto sel_ref = d_sel_ref.download();
    const auto sel_tc = d_sel_tc.download();
    int match = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> a(sel_ref.begin() + t * TOPK, sel_ref.begin() + (t + 1) * TOPK);
        std::vector<int32_t> b(sel_tc.begin() + t * TOPK, sel_tc.begin() + (t + 1) * TOPK);
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        size_t i = 0, j = 0;
        while (i < a.size() && j < b.size()) {
            if (a[i] == b[j]) { ++match; ++i; ++j; }
            else if (a[i] < b[j]) ++i;
            else ++j;
        }
    }
    const double overlap = (double) match / (double) (T * TOPK);
    std::printf("  tc_indexer (%s, SEQ=%d, T=%d, top_k=%d): score_rel_l2=%.3e topk_overlap=%.4f\n",
                fp8 ? "fp8" : "fp16", SEQ, T, TOPK, rel, overlap);
    check(rel < 1e-2, "BF16 TC indexer scores match FP32 scorer within 1e-2");
    check(overlap > 0.98, "BF16 TC indexer top-K overlap > 98%");
}

void test_mla_mma512(bool fp8) {
    std::mt19937 rng(fp8 ? 8101 : 8102);
    const int SEQ = 300;
    const int T = 4;
    const int NH = 64;
    const int NOPE = 128;
    const int ROPE = 64;
    const int LORA = 512;
    const int TOPK = 256;
    const float attn_scale = yarn_attn_scale(NOPE + ROPE, 32.0f, 1.0f);

    const RopeTable rt = make_yarn_rope_table(ROPE, 10000.0f, 32.0f, 4096, 32.0f, 1.0f);
    DevBuf<float> d_rope_step(32);
    d_rope_step.upload(std::vector<float>(rt.step, rt.step + 32));

    auto h_kva = rand_vec(rng, (size_t) SEQ * (LORA + ROPE), 0.35f);
    auto h_kvnw = rand_vec(rng, LORA, 0.5f);
    std::vector<int32_t> pos_all(SEQ);
    for (int i = 0; i < SEQ; ++i) pos_all[i] = i;
    auto h_q_dummy = rand_vec(rng, (size_t) SEQ * NH * (NOPE + ROPE), 0.1f);

    const size_t kv_row_bytes = fp8 ? (size_t) kDsaFp8RowBytes : (size_t) (LORA + ROPE) * 2;
    DevBuf<float> d_qd(h_q_dummy.size()), d_kva(h_kva.size()), d_kvnw(LORA);
    DevBuf<int32_t> d_pos_all(SEQ);
    DevBuf<uint8_t> d_kv_cache((size_t) SEQ * kv_row_bytes);
    d_qd.upload(h_q_dummy);
    d_kva.upload(h_kva);
    d_kvnw.upload(h_kvnw);
    d_pos_all.upload(pos_all);
    dsa_qkv_rope_and_store(d_qd.p, d_kva.p, d_kvnw.p, d_pos_all.p, SEQ, NH, NOPE, ROPE, LORA, 1e-6f, d_rope_step.p,
                           d_kv_cache.p, fp8, nullptr);

    auto h_q = rand_vec(rng, (size_t) T * NH * (NOPE + ROPE), 0.3f);
    auto h_qlat = rand_vec(rng, (size_t) NH * T * LORA, 0.25f);
    std::vector<int32_t> h_sel((size_t) T * TOPK, -1);
    const int actives[4] = {TOPK, 80, 17, 1};
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < actives[t]; ++j) h_sel[(size_t) t * TOPK + j] = (j * 5 + t * 11) % SEQ;
    }

    DevBuf<float> d_q(h_q.size()), d_qlat(h_qlat.size()), d_ref((size_t) NH * T * LORA);
    DevBuf<int32_t> d_sel(h_sel.size());
    DevBuf<uint16_t> d_mma_f16((size_t) NH * T * LORA);
    d_q.upload(h_q);
    d_qlat.upload(h_qlat);
    d_sel.upload(h_sel);

    dsa_mla_attention_preabsorbed(d_qlat.p, d_q.p, d_kv_cache.p, d_sel.p, T, NH, NOPE, TOPK, attn_scale, fp8,
                                  d_ref.p, nullptr);
    const bool launched = dsa_mla_attention_preabsorbed_f16(d_qlat.p, d_q.p, d_kv_cache.p, d_sel.p, T, NH, NOPE, TOPK,
                                                            attn_scale, fp8, d_mma_f16.p, nullptr);
    ck(cudaDeviceSynchronize(), "mla_mma512 sync");
    check(launched, "mla_mma512 launched on sm_80+");
    const auto ref = d_ref.download();
    const auto mma_u16 = d_mma_f16.download();
    std::vector<float> mma_f32(mma_u16.size());
    for (size_t i = 0; i < mma_u16.size(); ++i) {
        const uint16_t h = mma_u16[i];
        const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
        const uint32_t e = (h >> 10) & 0x1fu;
        const uint32_t m = h & 0x03ffu;
        uint32_t f = 0;
        if (e == 0) {
            if (m != 0) {
                float v = std::ldexp((float) m, -24);
                mma_f32[i] = s ? -v : v;
                continue;
            }
            f = s;
        } else if (e == 31) {
            f = s | 0x7f800000u | (m << 13);
        } else {
            f = s | ((e + 112u) << 23) | (m << 13);
        }
        std::memcpy(&mma_f32[i], &f, 4);
    }
    const double diff = rel_l2(mma_f32, ref);
    std::printf("  mla_mma512 (%s, NH=%d, T=%d, top_k=%d): rel_l2 vs scalar = %.3e\n", fp8 ? "fp8" : "fp16", NH, T,
                TOPK, diff);
    check(diff < 3e-3, "mla_mma512 matches scalar FP32 within 3e-3");
}

void test_q8x_mmvq() {
    std::mt19937 rng(7331);
    const int K = 4096;
    const int N0 = 1536, N1 = 576, N2 = 128;
    const int bpr = K / 32;
    auto make_q80 = [&](int N) {
        std::vector<uint8_t> buf((size_t) N * (size_t) bpr * 34u);
        std::uniform_int_distribution<int> qd(-120, 120);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < bpr; ++b) {
                uint8_t* p = buf.data() + ((size_t) r * bpr + b) * 34u;
                // FP16 0.03125 = 0x2800
                p[0] = 0x00;
                p[1] = 0x28;
                for (int i = 0; i < 32; ++i) p[2 + i] = static_cast<uint8_t>((int8_t) qd(rng));
            }
        }
        return buf;
    };
    const auto w0 = make_q80(N0), w1 = make_q80(N1), w2 = make_q80(N2);
    DevBuf<uint8_t> dw0(w0.size()), dw1(w1.size()), dw2(w2.size());
    dw0.upload(w0);
    dw1.upload(w1);
    dw2.upload(w2);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "q8x stream create");
    for (int NC : {1, 4, 8}) {
        auto hx = rand_vec(rng, (size_t) NC * K, 0.5f);
        DevBuf<float> dx(hx.size());
        dx.upload(hx);
        DevBuf<uint8_t> dq8(basalt::kernels::native_q8_1_bytes(K, NC));
        basalt::kernels::native_quantize_q8_1(dx.p, dq8.p, K, NC, st);

        DevBuf<float> yr0((size_t) NC * N0), yr1((size_t) NC * N1), yr2((size_t) NC * N2);
        DevBuf<float> yx0((size_t) NC * N0), yx1((size_t) NC * N1), yx2((size_t) NC * N2);
        basalt::kernels::native_q8_0_mmvq(dw0.p, dq8.p, yr0.p, K, N0, NC, st);
        basalt::kernels::native_q8_0_mmvq(dw1.p, dq8.p, yr1.p, K, N1, NC, st);
        basalt::kernels::native_q8_0_mmvq(dw2.p, dq8.p, yr2.p, K, N2, NC, st);

        const Q8xMat mats[3] = {
            {dw0.p, dq8.p, yx0.p, N0},
            {dw1.p, dq8.p, yx1.p, N1},
            {dw2.p, dq8.p, yx2.p, N2},
        };
        q8x_mmvq(mats, 3, K, NC, st);
        ck(cudaStreamSynchronize(st), "q8x_mmvq sync");
        const double d0 = rel_l2(yx0.download(), yr0.download());
        const double d1 = rel_l2(yx1.download(), yr1.download());
        const double d2 = rel_l2(yx2.download(), yr2.download());
        std::printf("  q8x_mmvq (K=%d, NC=%d, 3 mats): rel_l2=(%.3e, %.3e, %.3e)\n", K, NC, d0, d1, d2);
        check(d0 < 1e-6 && d1 < 1e-6 && d2 < 1e-6, "q8x_mmvq matches native_q8_0_mmvq within 1e-6");
    }
    cudaStreamDestroy(st);
}

void test_argmax_softmax_top1() {
    std::mt19937 rng(9123);
    const int V = 131072;
    auto h = rand_vec(rng, V, 3.0f);
    // Inject an exact tie to verify lowest-index tie-breaking.
    h[42100] = 14.25f;
    h[99001] = 14.25f;
    DevBuf<float> d_log(V), d_conf(1);
    DevBuf<int32_t> d_id(1);
    d_log.upload(h);
    argmax_softmax_top1(d_log.p, V, d_id.p, d_conf.p, nullptr);
    ck(cudaDeviceSynchronize(), "argmax_softmax_top1 sync");
    const int32_t got_id = d_id.download()[0];
    const float got_conf = d_conf.download()[0];
    double ref_sum = 0.0;
    for (int i = 0; i < V; ++i) ref_sum += std::exp((double) h[i] - 14.25);
    const double ref_conf = 1.0 / ref_sum;
    const double rel = std::abs((double) got_conf - ref_conf) / std::max(ref_conf, 1e-12);
    std::printf("  argmax_softmax_top1 (V=%d): id=%d (exp 42100) conf=%.7f (ref=%.7f rel=%.3e)\n",
                V, got_id, got_conf, ref_conf, rel);
    check(got_id == 42100, "argmax_softmax_top1 lowest-index tie break");
    check(rel < 1e-5, "argmax_softmax_top1 matches FP64 softmax top-1 within 1e-5");
}

void test_stq_prefill_helpers() {
    std::mt19937 rng(4242);
    const int T = 16, R = 24, E = 256, F = 128;
    auto hx = rand_vec(rng, (size_t) T * E, 1.0f);
    DevBuf<float> dx(hx.size());
    dx.upload(hx);
    DevBuf<uint16_t> dxf16(hx.size()), dgather((size_t) R * E);
    f32_to_f16(dx.p, dxf16.p, (int64_t) hx.size(), nullptr);
    std::vector<int32_t> htok(R);
    for (int r = 0; r < R; ++r) htok[r] = (r * 7 + 3) % T;
    DevBuf<int32_t> dtok(R);
    dtok.upload(htok);
    gather_f16(dxf16.p, dtok.p, dgather.p, R, E, nullptr);

    auto hgu = rand_vec(rng, (size_t) R * 2 * F, 2.0f);
    DevBuf<float> dgu(hgu.size());
    dgu.upload(hgu);
    DevBuf<uint16_t> dhout((size_t) R * F);
    swiglu_interleaved_f16(dgu.p, dhout.p, R, F, nullptr);
    ck(cudaDeviceSynchronize(), "stq prefill helpers sync");

    const auto xf16 = dxf16.download();
    const auto gath = dgather.download();
    int g_mismatch = 0;
    for (int r = 0; r < R; ++r) {
        for (int i = 0; i < E; ++i) {
            if (gath[(size_t) r * E + i] != xf16[(size_t) htok[r] * E + i]) ++g_mismatch;
        }
    }
    check(g_mismatch == 0, "gather_f16 bit-exact row gather");

    const auto hout = dhout.download();
    std::vector<float> got_f((size_t) R * F), ref_f((size_t) R * F);
    auto f16_to_f32 = [](uint16_t h) -> float {
        const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
        const uint32_t e = (h >> 10) & 0x1fu;
        const uint32_t m = h & 0x3ffu;
        uint32_t f = 0;
        if (e == 0) {
            if (m != 0) {
                float v = std::ldexp((float) m, -24);
                return s ? -v : v;
            }
            f = s;
        } else if (e == 31) {
            f = s | 0x7f800000u | (m << 13);
        } else {
            f = s | ((e + 112u) << 23) | (m << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &f, 4);
        return out;
    };
    for (size_t i = 0; i < ref_f.size(); ++i) {
        const double g = hgu[2 * i], u = hgu[2 * i + 1];
        ref_f[i] = (float) ((g / (1.0 + std::exp(-g))) * u);
        got_f[i] = f16_to_f32(hout[i]);
    }
    const double diff = rel_l2(got_f, ref_f);
    std::printf("  stq_prefill_helpers: gather_mismatch=%d swiglu_interleaved_f16 rel_l2=%.3e\n", g_mismatch, diff);
    check(diff < 1e-3, "swiglu_interleaved_f16 matches FP64 within 1e-3");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("xing41_kernels_parity: no GPU, skipping\n");
        return 77;
    }
    test_yarn_math();
    test_indexer_select_ties();
    test_indexer_and_mla(false);
    test_indexer_and_mla(true);
    test_ops();
    test_mla_split_k(false);
    test_mla_split_k(true);
    test_tc_indexer(false);
    test_tc_indexer(true);
    test_mla_mma512(false);
    test_mla_mma512(true);
    test_q8x_mmvq();
    test_argmax_softmax_top1();
    test_stq_prefill_helpers();
    if (g_fail) {
        std::printf("xing41_kernels_parity: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("xing41_kernels_parity: ok\n");
    return 0;
}
