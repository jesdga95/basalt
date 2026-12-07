// src/models/inkling2/kernels/dflash2_parity.cpp - CPU vs GPU parity & solo/batched bit-identity tests for Inkling 2's
// DFlash 2 block-diffusion drafter kernels (dflash2_kernels.hpp), both plain and inside PdlScope. Exit 77 without a GPU.
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/models/inkling2/dflash2_kernels.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <random>
#include <vector>

using namespace basalt::models::inkling2;

namespace {

constexpr int E = kWidth;
constexpr int kVocab = 200064;
std::mt19937 rng(42);
int failures = 0;

std::vector<float> randn(size_t n, float s = 1.f) {
    std::normal_distribution<float> d(0.f, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<uint16_t> bf16s(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = to_bf16(v[i]);
    return o;
}

template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16));
    basalt::core::device_copy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

template <class T> T* zeros(size_t n) {
    T* p = nullptr;
    const size_t b = std::max<size_t>(n * sizeof(T), 16);
    cudaMalloc(&p, b);
    cudaMemset(p, 0, b);
    return p;
}

template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    basalt::core::device_copy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

void check_close(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0, max_ref = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs((double) got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const double rel = max_abs / std::max(max_ref, 1e-30);
    const bool ok = rel <= tol && std::isfinite(max_abs);
    std::printf("  %-44s max_abs=%.3e rel=%.3e %s\n", what, max_abs, rel, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

void test_pack_tap_and_split_fc() {
    const int rows = 5, tap_rows = 16;
    auto tap_h = randn((size_t) kDf2Targets * tap_rows * E);
    std::vector<float> cat_h((size_t) rows * kDf2Targets * E);
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < kDf2Targets; ++k)
            std::memcpy(&cat_h[((size_t) r * kDf2Targets + k) * E], &tap_h[((size_t) k * tap_rows + r) * E], E * 4);

    float* tap_d = dev(tap_h);
    float* cat_d = dev(cat_h);
    const size_t q81_b = basalt::kernels::native_q8_1_bytes(kDf2Targets * E, rows);
    uint8_t *got_d = zeros<uint8_t>(q81_b), *ref_d = zeros<uint8_t>(q81_b);
    uint16_t *bf_got_d = zeros<uint16_t>((size_t) rows * kDf2Targets * E);
    uint16_t *bf_ref_d = zeros<uint16_t>((size_t) rows * kDf2Targets * E);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    dflash2_pack_tap_bf16(tap_d, (int64_t) tap_rows * E, rows, bf_got_d, st);
    basalt::kernels::wgemm::pack(cat_d, kDf2Targets * E, kDf2Targets * E, rows, bf_ref_d, st);
    dflash2_pack_tap_q8_1(tap_d, (int64_t) tap_rows * E, rows, got_d, st);
    basalt::kernels::native_quantize_q8_1(cat_d, ref_d, kDf2Targets * E, rows, st);
    cudaStreamSynchronize(st);

    const bool ok_bf = (host(bf_got_d, (size_t) rows * kDf2Targets * E) == host(bf_ref_d, (size_t) rows * kDf2Targets * E));
    std::printf("  %-44s %s\n", "pack_tap_bf16 bitwise vs wgemm::pack", ok_bf ? "PASS" : "FAIL");
    if (!ok_bf) ++failures;

    const auto got = host(got_d, q81_b), ref = host(ref_d, q81_b);
    const bool ok_tap = (got == ref);
    std::printf("  %-44s %s\n", "pack_tap_q8_1 bitwise vs native_quantize", ok_tap ? "PASS" : "FAIL");
    if (!ok_tap) ++failures;

    // Test split_fc_q8 layout
    const size_t full_b = (size_t) E * (kDf2Targets * E / 32) * 34;
    std::vector<uint8_t> fc_h(full_b);
    for (size_t i = 0; i < full_b; ++i) fc_h[i] = (uint8_t) (rng() & 0xff);
    uint8_t* fc_d = dev(fc_h);
    uint8_t* sp_d = zeros<uint8_t>(full_b);
    dflash2_split_fc_q8(fc_d, sp_d, st);
    const auto sp_h = host(sp_d, full_b);
    bool ok_sp = true;
    const size_t row_blk = (size_t) kDf2Targets * (E / 32);
    const size_t part_blk = E / 32;
    for (int p = 0; p < kDf2Targets && ok_sp; ++p)
        for (int r = 0; r < E && ok_sp; ++r) {
            const uint8_t* s0 = &fc_h[(r * row_blk + p * part_blk) * 34];
            const uint8_t* d0 = &sp_h[((p * E + r) * part_blk) * 34];
            if (std::memcmp(s0, d0, part_blk * 34) != 0) ok_sp = false;
        }
    std::printf("  %-44s %s\n", "split_fc_q8 exact block slice", ok_sp ? "PASS" : "FAIL");
    if (!ok_sp) ++failures;

    cudaStreamDestroy(st);
    cudaFree(tap_d);
    cudaFree(cat_d);
    cudaFree(got_d);
    cudaFree(ref_d);
    cudaFree(bf_got_d);
    cudaFree(bf_ref_d);
    cudaFree(fc_d);
    cudaFree(sp_d);
}

void test_conv2_and_qk_prep() {
    const int count = 3, B = kDf2Block, R = count * B;
    auto z_h = randn((size_t) R * E);
    auto dyn_h = randn((size_t) R * kDf2Dyn, 0.2f);
    auto base_h = randn(4 * E, 0.5f);
    auto x_h = randn((size_t) R * E);
    auto nw_h = randn(E, 0.4f);

    std::vector<double> ref_pre((size_t) R * E), ref_add((size_t) R * E);
    std::vector<uint16_t> ref_bf16((size_t) R * E);
    for (int r = 0; r < R; ++r) {
        const int t = r % B;
        for (int c = 0; c < E; ++c) {
            const int g = c / kDf2ConvGroup;
            double a0 = ((double) base_h[c] + (double) dyn_h[(size_t) r * kDf2Dyn + g]) * (double) z_h[(size_t) r * E + c];
            if (t > 0)
                a0 += ((double) base_h[E + c] + (double) dyn_h[(size_t) r * kDf2Dyn + kDf2ConvGroups + g]) *
                      (double) z_h[(size_t) (r - 1) * E + c];
            ref_pre[(size_t) r * E + c] = a0;
            ref_bf16[(size_t) r * E + c] = to_bf16((float) a0);

            double a1 = ((double) base_h[2 * E + c] + (double) dyn_h[(size_t) r * kDf2Dyn + 2 * kDf2ConvGroups + g]) *
                        (double) z_h[(size_t) r * E + c];
            if (t > 0)
                a1 += ((double) base_h[3 * E + c] + (double) dyn_h[(size_t) r * kDf2Dyn + 3 * kDf2ConvGroups + g]) *
                      (double) z_h[(size_t) (r - 1) * E + c];
            ref_add[(size_t) r * E + c] = (double) x_h[(size_t) r * E + c] + a1;
        }
    }

    float *z_d = dev(z_h), *dyn_d = dev(dyn_h), *base_d = dev(base_h), *x_d = dev(x_h), *x2_d = dev(x_h);
    float *nw_d = dev(nw_h), *y_d = zeros<float>((size_t) R * E);
    float *xn_sep_d = zeros<float>((size_t) R * E), *xn_fus_d = zeros<float>((size_t) R * E);
    uint16_t *act_d = zeros<uint16_t>((size_t) R * E);
    uint16_t *act_sep_d = zeros<uint16_t>((size_t) R * E), *act_fus_d = zeros<uint16_t>((size_t) R * E);
    {
        basalt::kernels::PdlScope pdl(true);
        dflash2_conv2_pack(z_d, dyn_d, kDf2Dyn, base_d, B, count, act_d, y_d, nullptr);
        dflash2_conv2_add(z_d, dyn_d, kDf2Dyn, base_d, B, count, x_d, nullptr);
        basalt::kernels::wgemm::norm_pack(x_d, nw_d, 1e-6f, E, R, act_sep_d, xn_sep_d, nullptr);
        dflash2_conv2_add_norm_pack(z_d, dyn_d, kDf2Dyn, base_d, B, count, x2_d, nw_d, 1e-6f, act_fus_d, xn_fus_d,
                                    nullptr);
    }
    check_close("conv2_pack fp32", host(y_d, (size_t) R * E), ref_pre, 1e-6);
    check_close("conv2_add residual", host(x_d, (size_t) R * E), ref_add, 1e-6);
    const bool fus_ok = (host(x_d, (size_t) R * E) == host(x2_d, (size_t) R * E)) &&
                        (host(xn_sep_d, (size_t) R * E) == host(xn_fus_d, (size_t) R * E)) &&
                        (host(act_sep_d, (size_t) R * E) == host(act_fus_d, (size_t) R * E));
    std::printf("  %-44s %s\n", "conv2_add_norm_pack bitwise vs unfused", fus_ok ? "PASS" : "FAIL");
    if (!fus_ok) ++failures;

    const auto got_bf16 = host(act_d, (size_t) R * E);
    bool bf_ok = true;
    for (size_t i = 0; i < got_bf16.size(); ++i)
        if (std::abs((int) got_bf16[i] - (int) ref_bf16[i]) > 1) bf_ok = false;
    std::printf("  %-44s %s\n", "conv2_pack bf16 <= 1 ULP", bf_ok ? "PASS" : "FAIL");
    if (!bf_ok) ++failures;

    // Solo vs batched bit-identity on block_qk_prep_batch + norm_draft_pack
    const int cap = 2112;
    auto q_h = randn((size_t) R * kDf2Q), kb_h = randn((size_t) R * kDf2KV), vb_h = randn((size_t) R * kDf2KV);
    auto qn_h = randn(kDf2HeadDim, 0.3f), kn_h = randn(kDf2HeadDim, 0.3f);
    std::vector<int32_t> meta_h = {100, 17, 200, 2045, 300, 512};
    float *q_d = dev(q_h), *kb_d = dev(kb_h), *vb_d = dev(vb_h), *qn_d = dev(qn_h), *kn_d = dev(kn_h);
    int32_t* meta_d = dev(meta_h);
    float *qout_b = zeros<float>((size_t) R * kDf2Q), *qout_s = zeros<float>((size_t) R * kDf2Q);
    DsBatchKv kv_b{}, kv_s{};
    for (int s = 0; s < count; ++s) {
        kv_b.k[s] = zeros<uint16_t>((size_t) cap * kDf2KV);
        kv_b.v[s] = zeros<uint16_t>((size_t) cap * kDf2KV);
        kv_s.k[s] = zeros<uint16_t>((size_t) cap * kDf2KV);
        kv_s.v[s] = zeros<uint16_t>((size_t) cap * kDf2KV);
    }
    dflash2_block_qk_prep_batch(q_d, kb_d, vb_d, qn_d, kn_d, 1e-6f, 1e4f, meta_d, B, count, qout_b, kv_b, cap, nullptr);
    for (int s = 0; s < count; ++s) {
        DsBatchKv one{};
        one.k[0] = kv_s.k[s];
        one.v[0] = kv_s.v[s];
        dflash2_block_qk_prep_batch(q_d + (size_t) s * B * kDf2Q, kb_d + (size_t) s * B * kDf2KV,
                                    vb_d + (size_t) s * B * kDf2KV, qn_d, kn_d, 1e-6f, 1e4f, meta_d + 2 * s, B, 1,
                                    qout_s + (size_t) s * B * kDf2Q, one, cap, nullptr);
    }
    bool qk_id = (host(qout_b, (size_t) R * kDf2Q) == host(qout_s, (size_t) R * kDf2Q));
    for (int s = 0; s < count; ++s) {
        if (host(kv_b.k[s], (size_t) cap * kDf2KV) != host(kv_s.k[s], (size_t) cap * kDf2KV)) qk_id = false;
        if (host(kv_b.v[s], (size_t) cap * kDf2KV) != host(kv_s.v[s], (size_t) cap * kDf2KV)) qk_id = false;
    }
    std::printf("  %-44s %s\n", "block_qk_prep solo vs batch bitwise", qk_id ? "PASS" : "FAIL");
    if (!qk_id) ++failures;

    const int D = count * kDf2Drafts;
    const size_t hq_b = basalt::kernels::native_q8_1_bytes(E, D);
    uint16_t *nd_act_b = zeros<uint16_t>((size_t) D * E), *nd_act_s = zeros<uint16_t>((size_t) D * E);
    uint8_t *nd_hq_b = zeros<uint8_t>(hq_b), *nd_hq_s = zeros<uint8_t>(hq_b);
    float* nd_f_b = zeros<float>((size_t) D * E);
    dflash2_norm_draft_pack(z_d, nw_d, 1e-6f, B, count, kDf2Drafts, nd_act_b, nd_hq_b, nd_f_b, nullptr);
    const size_t hq_one = basalt::kernels::native_q8_1_bytes(E, kDf2Drafts);
    for (int s = 0; s < count; ++s) {
        dflash2_norm_draft_pack(z_d + (size_t) s * B * E, nw_d, 1e-6f, B, 1, kDf2Drafts,
                                nd_act_s + (size_t) s * kDf2Drafts * E, nd_hq_s + s * hq_one, nullptr, nullptr);
    }
    const bool nd_id = (host(nd_act_b, (size_t) D * E) == host(nd_act_s, (size_t) D * E)) &&
                       (host(nd_hq_b, hq_b) == host(nd_hq_s, hq_b));
    std::printf("  %-44s %s\n", "norm_draft_pack solo vs batch bitwise", nd_id ? "PASS" : "FAIL");
    if (!nd_id) ++failures;

    cudaFree(z_d); cudaFree(dyn_d); cudaFree(base_d); cudaFree(x_d); cudaFree(x2_d); cudaFree(y_d); cudaFree(act_d);
    cudaFree(xn_sep_d); cudaFree(xn_fus_d); cudaFree(act_sep_d); cudaFree(act_fus_d);
    cudaFree(q_d); cudaFree(kb_d); cudaFree(vb_d); cudaFree(qn_d); cudaFree(kn_d); cudaFree(nw_d); cudaFree(meta_d);
    cudaFree(qout_b); cudaFree(qout_s);
    for (int s = 0; s < count; ++s) {
        cudaFree(kv_b.k[s]); cudaFree(kv_b.v[s]); cudaFree(kv_s.k[s]); cudaFree(kv_s.v[s]);
    }
    cudaFree(nd_act_b); cudaFree(nd_act_s); cudaFree(nd_hq_b); cudaFree(nd_hq_s); cudaFree(nd_f_b);
}

void test_top16_and_selector() {
    const int count = 2, n_dr = kDf2Drafts, rows = count * n_dr;
    const float cap = 30.0f;
    auto logits_h = randn((size_t) rows * kVocab, 3.0f);
    // Inject an exact tie to verify deterministic lower-id tie-breaking.
    logits_h[123] = 25.5f;
    logits_h[45] = 25.5f;

    float* logits_d = dev(logits_h);
    uint8_t* scr_d = zeros<uint8_t>(dflash2_top16_scratch_bytes(rows, kVocab));
    int32_t* cand_d = zeros<int32_t>((size_t) rows * 2 * kDf2TopK);
    float* tail_lse_d = zeros<float>((size_t) rows * 2);
    dflash2_top16(logits_d, nullptr, false, nullptr, rows, kVocab, kVocab, cap, scr_d, cand_d, tail_lse_d, nullptr);
    const auto cand_h = host(cand_d, (size_t) rows * 2 * kDf2TopK);
    const auto tail_h = host(tail_lse_d, (size_t) rows * 2);

    bool top_ok = true;
    std::vector<double> ref_full_p;
    std::vector<float> got_full_p;
    for (int r = 0; r < rows && top_ok; ++r) {
        std::vector<int> ord(kVocab);
        for (int i = 0; i < kVocab; ++i) ord[i] = i;
        const float* lr = &logits_h[(size_t) r * kVocab];
        std::partial_sort(ord.begin(), ord.begin() + kDf2TopK, ord.end(), [&](int a, int b) {
            return lr[a] > lr[b] || (lr[a] == lr[b] && a < b);
        });
        for (int k = 0; k < kDf2TopK; ++k) {
            float gv;
            std::memcpy(&gv, &cand_h[(size_t) r * 32 + 16 + k], 4);
            if (cand_h[(size_t) r * 32 + k] != ord[k] || gv != lr[ord[k]]) top_ok = false;
        }
        // Check full-200,064-vocabulary softmax probability recovered from Top-16 + tail_lse
        const double top_c = cap * std::tanh((double) lr[ord[0]] / cap);
        double z_exact = 0.0;
        for (int i = 0; i < kVocab; ++i) z_exact += std::exp(cap * std::tanh((double) lr[i] / cap) - top_c);
        ref_full_p.push_back(1.0 / z_exact);

        const double m_t = tail_h[2 * r], l_t = tail_h[2 * r + 1];
        const double m_ref = std::max(top_c, m_t);
        double z16 = 0.0;
        for (int k = 0; k < kDf2TopK; ++k)
            z16 += std::exp(cap * std::tanh((double) lr[ord[k]] / cap) - m_ref);
        got_full_p.push_back((float) (std::exp(top_c - m_ref) / (z16 + l_t * std::exp(m_t - m_ref))));
    }
    std::printf("  %-44s %s\n", "top16 exact ids & tie-break over 200,064", top_ok ? "PASS" : "FAIL");
    if (!top_ok) ++failures;
    check_close("top16 + tail_lse full-200k softmax prob", got_full_p, ref_full_p, 1e-4);

    // Test 16-warp selector path walk with after_correction softcap = 30.0 + tail_lse calibration
    const int small_v = 512;
    auto pred_f = randn((size_t) small_v * kDf2Rank, 0.25f);
    auto succ_f = randn((size_t) small_v * kDf2Rank, 0.25f);
    auto pred_h = bf16s(pred_f), succ_h = bf16s(succ_f);
    auto g_h = randn((size_t) rows * kDf2Rank, 0.5f);
    std::vector<int32_t> sc_cand_h((size_t) rows * 32);
    std::vector<float> sc_tail_h((size_t) rows * 2);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < kDf2TopK; ++c) {
            sc_cand_h[(size_t) r * 32 + c] = (r * 19 + c * 7 + 3) % small_v;
            const float lv = -1.5f * (float) c + 4.0f;
            std::memcpy(&sc_cand_h[(size_t) r * 32 + 16 + c], &lv, 4);
        }
        sc_tail_h[2 * r] = 2.5f;
        sc_tail_h[2 * r + 1] = 18.0f + (float) r;
    }
    std::vector<int32_t> meta_h = {11, 0, 77, 0};

    uint16_t *pred_d = dev(pred_h), *succ_d = dev(succ_h);
    float *g_d = dev(g_h), *sc_tail_d = dev(sc_tail_h);
    int32_t *sc_cand_d = dev(sc_cand_h), *meta_d = dev(meta_h);
    int32_t *ids_d = zeros<int32_t>(count * kDf2Block), *ids_s = zeros<int32_t>(count * kDf2Block);
    float *conf_d = zeros<float>(count * kDf2Block), *conf_s = zeros<float>(count * kDf2Block);

    dflash2_select(meta_d, 2, sc_cand_d, sc_tail_d, g_d, pred_d, succ_d, count, n_dr, cap, ids_d, kDf2Block, conf_d,
                   kDf2Block, nullptr);
    for (int s = 0; s < count; ++s) {
        dflash2_select(meta_d + 2 * s, 2, sc_cand_d + (size_t) s * n_dr * 32, sc_tail_d + (size_t) s * n_dr * 2,
                       g_d + (size_t) s * n_dr * kDf2Rank, pred_d, succ_d, 1, n_dr, cap, ids_s + s * kDf2Block,
                       kDf2Block, conf_s + s * kDf2Block, kDf2Block, nullptr);
    }

    const auto got_ids = host(ids_d, count * kDf2Block), solo_ids = host(ids_s, count * kDf2Block);
    const auto got_conf = host(conf_d, count * kDf2Block), solo_conf = host(conf_s, count * kDf2Block);
    bool sel_id_ok = (got_ids == solo_ids && got_conf == solo_conf);
    std::vector<double> ref_conf;
    std::vector<float> got_conf_vec;
    for (int s = 0; s < count; ++s) {
        int32_t prev = meta_h[2 * s];
        for (int d = 0; d < n_dr; ++d) {
            const int r = s * n_dr + d;
            double sc[kDf2TopK];
            int best = 0;
            int32_t best_id = sc_cand_h[(size_t) r * 32];
            for (int c = 0; c < kDf2TopK; ++c) {
                const int32_t cid = sc_cand_h[(size_t) r * 32 + c];
                float lv;
                std::memcpy(&lv, &sc_cand_h[(size_t) r * 32 + 16 + c], 4);
                double dot = 0.0;
                for (int i = 0; i < kDf2Rank; ++i) {
                    const double pg = (double) from_bf16(pred_h[(size_t) prev * kDf2Rank + i]) *
                                      (double) g_h[(size_t) r * kDf2Rank + i];
                    dot += pg * (double) from_bf16(succ_h[(size_t) cid * kDf2Rank + i]);
                }
                sc[c] = (double) lv + dot;
                if (c > 0 && (sc[c] > sc[best] || (sc[c] == sc[best] && cid < best_id))) {
                    best = c;
                    best_id = cid;
                }
            }
            if (got_ids[s * kDf2Block + d] != best_id) sel_id_ok = false;
            const double top = cap * std::tanh(sc[best] / cap);
            const double m_t = sc_tail_h[2 * r], l_t = sc_tail_h[2 * r + 1];
            const double m_ref = std::max(top, m_t);
            double z = l_t * std::exp(m_t - m_ref);
            for (int c = 0; c < kDf2TopK; ++c) z += std::exp(cap * std::tanh(sc[c] / cap) - m_ref);
            ref_conf.push_back(std::exp(top - m_ref) / z);
            got_conf_vec.push_back(got_conf[s * kDf2Block + d]);
            prev = best_id;
        }
    }
    std::printf("  %-44s %s\n", "select 16-warp greedy path & solo==batch", sel_id_ok ? "PASS" : "FAIL");
    if (!sel_id_ok) ++failures;
    check_close("select calibrated full-vocab conf", got_conf_vec, ref_conf, 1e-4);

    cudaFree(logits_d); cudaFree(scr_d); cudaFree(cand_d); cudaFree(tail_lse_d);
    cudaFree(pred_d); cudaFree(succ_d); cudaFree(g_d); cudaFree(sc_tail_d); cudaFree(sc_cand_d); cudaFree(meta_d);
    cudaFree(ids_d); cudaFree(ids_s); cudaFree(conf_d); cudaFree(conf_s);
}

// A Q8 head in planes (int8 codes [V][E], then fp16 scales [V][NB]) and R draft rows in Q8_1, for the rescore tests.
struct Q81h {
    __half d, s;
    int8_t q[32];
};
static_assert(sizeof(Q81h) == 36, "block_q8_1");
struct RescoreHead {
    int V = 0;
    std::vector<uint8_t> planes;
    std::vector<float> scale;   // the fp16 scales' values
    std::vector<Q81h> hq;
    size_t code_b() const { return (size_t) V * E; }
};

RescoreHead make_rescore_head(int V, int R) {
    constexpr int NB = E / 32;
    RescoreHead h;
    h.V = V;
    h.planes.resize(h.code_b() + (size_t) V * NB * 2);
    uint64_t st = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < h.code_b(); i += 8) {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        std::memcpy(&h.planes[i], &st, 8);
    }
    h.scale.resize((size_t) V * NB);
    for (size_t i = 0; i < h.scale.size(); ++i) {
        const __half s = __float2half(0.001f + 0.0005f * (float) ((i * 2654435761u) % 7));
        h.scale[i] = __half2float(s);
        std::memcpy(&h.planes[h.code_b() + 2 * i], &s, 2);
    }
    h.hq.resize((size_t) R * NB);
    const auto x = randn((size_t) R * E, 1.f);
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < NB; ++b) {
            float amax = 0;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[(size_t) r * E + b * 32 + j]));
            Q81h& o = h.hq[(size_t) r * NB + b];
            const float d = amax / 127.f;
            o.d = __float2half(d);
            o.s = __float2half(0.f);
            for (int j = 0; j < 32; ++j) o.q[j] = (int8_t) std::lrint(d > 0 ? x[(size_t) r * E + b * 32 + j] / d : 0.f);
        }
    return h;
}

// Head row `to` a copy of row `from` (codes and scales).
void copy_head_row(RescoreHead& h, int from, int to) {
    constexpr int NB = E / 32;
    std::memcpy(&h.planes[(size_t) to * E], &h.planes[(size_t) from * E], E);
    std::memcpy(&h.planes[h.code_b() + (size_t) to * NB * 2], &h.planes[h.code_b() + (size_t) from * NB * 2], NB * 2);
    std::memcpy(&h.scale[(size_t) to * NB], &h.scale[(size_t) from * NB], NB * 4);
}

// Head row `id` aligned with draft row r's codes: its rescore far above any random row's.
void strong_head_row(RescoreHead& h, int r, int id) {
    constexpr int NB = E / 32;
    for (int b = 0; b < NB; ++b)
        for (int j = 0; j < 32; ++j) {
            const int8_t q = h.hq[(size_t) r * NB + b].q[j];
            h.planes[(size_t) id * E + b * 32 + j] = (uint8_t) (int8_t) (q > 0 ? 100 : q < 0 ? -100 : 0);
        }
}

// Packed Q8_0 blocks ({fp16 scale, 32 codes} a block) of the same head.
std::vector<uint8_t> packed_q8_0(const RescoreHead& h) {
    constexpr int NB = E / 32;
    std::vector<uint8_t> o((size_t) h.V * NB * 34);
    for (size_t v = 0; v < (size_t) h.V; ++v)
        for (int b = 0; b < NB; ++b) {
            uint8_t* blk = &o[(v * NB + b) * 34];
            std::memcpy(blk, &h.planes[h.code_b() + (v * NB + b) * 2], 2);
            std::memcpy(blk + 2, &h.planes[v * E + b * 32], 32);
        }
    return o;
}

double rescore_ref(const RescoreHead& h, int r, int id) {
    constexpr int NB = E / 32;
    double acc = 0;
    for (int b = 0; b < NB; ++b) {
        const Q81h& q = h.hq[(size_t) r * NB + b];
        int sumi = 0;
        for (int j = 0; j < 32; ++j) sumi += (int) (int8_t) h.planes[(size_t) id * E + b * 32 + j] * q.q[j];
        acc += (double) h.scale[(size_t) id * NB + b] * (double) __half2float(q.d) * sumi;
    }
    return acc;
}

// The chunks' candidates of a row in stage-1 order: each 4,096-column chunk's best min(16, its columns) by logit, then
// lower id; NaN logits never elected.
std::vector<int> unary_order(const float* lr, int V) {
    const auto better = [&](int a, int b) { return lr[a] > lr[b] || (lr[a] == lr[b] && a < b); };
    std::vector<int> uni;
    for (int c0 = 0; c0 < V; c0 += 4096) {
        std::vector<int> ids;
        for (int i = c0; i < std::min(V, c0 + 4096); ++i)
            if (!std::isnan(lr[i])) ids.push_back(i);
        const size_t k = std::min<size_t>(kDf2TopK, ids.size());
        std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), better);
        uni.insert(uni.end(), ids.begin(), ids.begin() + k);
    }
    std::sort(uni.begin(), uni.end(), better);
    return uni;
}

// CPU top16 of draft row r: the best 64 by stage-1 logit, ordered by double rescore, then lower id.
std::vector<std::pair<double, int>> top16_ref(const RescoreHead& h, const float* lr, int r) {
    auto uni = unary_order(lr, h.V);
    uni.resize(std::min<size_t>(uni.size(), kDf2Rescore));
    std::vector<std::pair<double, int>> rs;
    for (int id : uni) rs.push_back({rescore_ref(h, r, id), id});
    std::sort(rs.begin(), rs.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    return rs;
}

// Every row's 16 kept ids exactly the CPU's, in order, and their values near the double rescore; a row with fewer than 16
// candidates pads with empty slots (id 0x7fffffff, logit -inf).
void check_top16_exact(const char* what, const RescoreHead& h, const std::vector<float>& logits, int R,
                       const std::vector<int32_t>& cand) {
    bool ids_ok = true;
    std::vector<float> got;
    std::vector<double> ref;
    for (int r = 0; r < R; ++r) {
        const auto rs = top16_ref(h, &logits[(size_t) r * h.V], r);
        for (int k = 0; k < kDf2TopK; ++k) {
            float gv;
            std::memcpy(&gv, &cand[(size_t) r * 32 + 16 + k], 4);
            if (k >= (int) rs.size()) {
                if (cand[(size_t) r * 32 + k] != 0x7fffffff || !(std::isinf(gv) && gv < 0)) ids_ok = false;
            } else if (cand[(size_t) r * 32 + k] != rs[(size_t) k].second) ids_ok = false;
            else {
                got.push_back(gv);
                ref.push_back(rs[(size_t) k].first);
            }
        }
    }
    std::printf("  %-44s %s\n", what, ids_ok ? "exact PASS" : "FAIL");
    if (!ids_ok) ++failures;
    check_close((std::string(what) + ": values").c_str(), got, ref, 1e-5);
}

// The production top16: candidates rescored on a 200,064-row Q8 head in planes. Against the CPU: the 16 kept ids exactly
// the CPU's (the best 64 of the chunks' Top-16 by stage-1 logit, ordered by double rescore), their values and the tail
// LSE in double. Bits: a row's output the same at 1, 3 and 7 rows a call, and the outputs' hash (old and new builds must
// print the same). `bench`: us a call at 1, 3 and 7 rows, the head's rows out of L2 and the logits in it, as the head gemm
// leaves them.
void test_top16_rescore(bool bench) {
    constexpr int V = kVocab, NB = E / 32, R = kDf2Drafts;
    const float cap = 30.0f;
    const RescoreHead h = make_rescore_head(V, R);
    auto logits_h = randn((size_t) R * V, 3.0f);
    logits_h[(size_t) V + 4096 * 3 + 7] = logits_h[(size_t) V + 4096 * 9 + 1] = 13.5f;   // a tie across chunks

    uint8_t* planes_d = dev(h.planes);
    Q81h* hq_d = dev(h.hq);
    float* logits_d = dev(logits_h);
    uint8_t* scr_d = zeros<uint8_t>(dflash2_top16_scratch_bytes(R, V));
    int32_t* cand_d = zeros<int32_t>((size_t) R * 2 * kDf2TopK);
    float* tail_d = zeros<float>((size_t) R * 2);
    const auto run = [&](int rows, int r0) {
        dflash2_top16(logits_d + (size_t) r0 * V, planes_d, true, hq_d + (size_t) r0 * NB, rows, V, V, cap, scr_d,
                      cand_d + (size_t) r0 * 2 * kDf2TopK, tail_d + (size_t) r0 * 2, nullptr);
    };
    run(R, 0);
    const auto cand_h = host(cand_d, (size_t) R * 2 * kDf2TopK);
    const auto tail_h = host(tail_d, (size_t) R * 2);
    check_top16_exact("top16 rescore: kept ids", h, logits_h, R, cand_h);

    std::vector<float> got_tail;
    std::vector<double> ref_tail;
    for (int r = 0; r < R; ++r) {
        const float* lr = &logits_h[(size_t) r * V];
        double m_all = -INFINITY;
        for (int i = 0; i < V; ++i) m_all = std::max(m_all, cap * std::tanh((double) lr[i] / cap));
        double l_all = 0;
        for (int i = 0; i < V; ++i) l_all += std::exp(cap * std::tanh((double) lr[i] / cap) - m_all);
        bool ids_in = true;
        for (int k = 0; k < kDf2TopK; ++k) {
            const int32_t id = cand_h[(size_t) r * 32 + k];
            if (id < 0 || id >= V) ids_in = false;
            else l_all -= std::exp(cap * std::tanh((double) lr[id] / cap) - m_all);
        }
        if (!ids_in) {
            std::printf("  top16 rescore: row %d kept an id out of the vocabulary FAIL\n", r);
            ++failures;
            continue;
        }
        got_tail.push_back(tail_h[2 * r]);
        ref_tail.push_back(m_all);
        got_tail.push_back(tail_h[2 * r + 1]);
        ref_tail.push_back(l_all);
    }
    check_close("top16 rescore: tail LSE vs double", got_tail, ref_tail, 1e-2);

    bool rows_ok = true;
    for (const int n : {1, 3}) {
        cudaMemset(cand_d, 0, (size_t) R * 2 * kDf2TopK * 4);
        cudaMemset(tail_d, 0, (size_t) R * 2 * 4);
        for (int r0 = 0; r0 + n <= R; r0 += n) run(n, r0);
        const size_t done = (size_t) (R / n) * n;
        rows_ok = rows_ok && host(cand_d, done * 2 * kDf2TopK) == std::vector<int32_t>(cand_h.begin(), cand_h.begin() + done * 32) &&
                  host(tail_d, done * 2) == std::vector<float>(tail_h.begin(), tail_h.begin() + done * 2);
    }
    std::printf("  %-44s %s\n", "top16 rescore: rows at 1 / 3 / 7 a call", rows_ok ? "bitwise PASS" : "FAIL");
    if (!rows_ok) ++failures;
    unsigned long long hash = 1469598103934665603ull;
    for (const int32_t v : cand_h) hash = (hash ^ (uint32_t) v) * 1099511628211ull;
    for (const float v : tail_h) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        hash = (hash ^ u) * 1099511628211ull;
    }
    std::printf("  top16 rescore hash: %016llx\n", hash);

    if (bench) {
        // 192 MiB written before each call, then the logits read back into L2
        uint8_t* flush = zeros<uint8_t>((size_t) 192 << 20);
        float* warm = zeros<float>((size_t) R * V);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (const int n : {1, 3, 7}) {
            for (const bool rescored : {false, true}) {
                double us = 0;
                const int iters = 20;
                for (int i = 0; i < iters + 2; ++i) {
                    cudaMemsetAsync(flush, i & 0xff, (size_t) 192 << 20);
                    cudaMemcpyAsync(warm, logits_d, (size_t) n * V * 4, cudaMemcpyDeviceToDevice);
                    cudaEventRecord(e0);
                    dflash2_top16(logits_d, rescored ? planes_d : nullptr, true, hq_d, n, V, V, cap, scr_d, cand_d, tail_d,
                                  nullptr);
                    cudaEventRecord(e1);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (i >= 2) us += 1e3 * ms;
                }
                std::printf("  bench top16 %s %d rows x %d: %.1f us (head cold, logits in L2)\n", rescored ? "Q8-rescored" : "unrescored", n, V,
                            us / iters);
            }
        }
        cudaFree(flush);
        cudaFree(warm);
    }
    cudaFree(planes_d); cudaFree(hq_d); cudaFree(logits_d); cudaFree(scr_d); cudaFree(cand_d); cudaFree(tail_d);
}

// The selector over rows whose top16 holds empty slots (id 0x7fffffff, logit -inf: fewer than 16 usable logits): it picks
// the CPU's best real candidate, reads no codebook row for an empty slot and gives empty slots no confidence mass; a row
// with no real candidate returns the empty id with confidence 0.
void test_select_empty() {
    const int n_dr = 4, small_v = 512, n_real = 10;
    const float cap = 30.0f;
    const auto pred_f = randn((size_t) small_v * kDf2Rank, 0.25f), succ_f = randn((size_t) small_v * kDf2Rank, 0.25f);
    const auto pred_h = bf16s(pred_f), succ_h = bf16s(succ_f);
    const auto g_h = randn((size_t) n_dr * kDf2Rank, 0.5f);
    const auto n_of = [&](int r) { return r == n_dr - 1 ? 0 : n_real; };
    std::vector<int32_t> cand_h((size_t) n_dr * 32);
    for (int r = 0; r < n_dr; ++r)
        for (int c = 0; c < kDf2TopK; ++c) {
            const bool real = c < n_of(r);
            cand_h[(size_t) r * 32 + c] = real ? (r * 31 + c * 13 + 5) % small_v : 0x7fffffff;
            const float lv = real ? 3.0f - 0.5f * (float) c : -INFINITY;
            std::memcpy(&cand_h[(size_t) r * 32 + 16 + c], &lv, 4);
        }
    const std::vector<float> tail_h = {2.0f, 5.0f, 2.0f, 5.0f, 2.0f, 5.0f, 2.0f, 5.0f};
    const std::vector<int32_t> meta_h = {17, 0};
    uint16_t *pred_d = dev(pred_h), *succ_d = dev(succ_h);
    float *g_d = dev(g_h), *tail_d = dev(tail_h);
    int32_t *cand_d = dev(cand_h), *meta_d = dev(meta_h);
    int32_t* ids_d = zeros<int32_t>(kDf2Block);
    float* conf_d = zeros<float>(kDf2Block);
    bool ok = true;
    try {
        dflash2_select(meta_d, 2, cand_d, tail_d, g_d, pred_d, succ_d, 1, n_dr, cap, ids_d, kDf2Block, conf_d, kDf2Block,
                       nullptr);
    } catch (const std::exception& e) {
        std::printf("  select with empty slots: %s\n", e.what());
        ok = false;
    }
    const auto ids = host(ids_d, kDf2Block);
    const auto conf = host(conf_d, kDf2Block);
    std::vector<float> got_conf;
    std::vector<double> ref_conf;
    int32_t prev = meta_h[0];
    for (int d = 0; ok && d < n_dr - 1; ++d) {
        std::vector<double> sc;
        double best = -INFINITY;
        int32_t best_id = -1;
        for (int c = 0; c < n_real; ++c) {
            const int32_t cid = cand_h[(size_t) d * 32 + c];
            float lv;
            std::memcpy(&lv, &cand_h[(size_t) d * 32 + 16 + c], 4);
            double dot = 0;
            for (int i = 0; i < kDf2Rank; ++i)
                dot += (double) from_bf16(pred_h[(size_t) prev * kDf2Rank + i]) * (double) g_h[(size_t) d * kDf2Rank + i] *
                       (double) from_bf16(succ_h[(size_t) cid * kDf2Rank + i]);
            sc.push_back(lv + dot);
            if (lv + dot > best || (lv + dot == best && cid < best_id)) {
                best = lv + dot;
                best_id = cid;
            }
        }
        if (ids[d] != best_id) ok = false;
        const double top = cap * std::tanh(best / cap);
        const double m_t = tail_h[2 * d], l_t = tail_h[2 * d + 1];
        const double m_ref = std::max(top, m_t);
        double z = l_t * std::exp(m_t - m_ref);
        for (const double v : sc) z += std::exp(cap * std::tanh(v / cap) - m_ref);
        ref_conf.push_back(std::exp(top - m_ref) / z);
        got_conf.push_back(conf[d]);
        prev = best_id;
    }
    const bool empty_ok = ids[n_dr - 1] == 0x7fffffff && conf[n_dr - 1] == 0.f;
    std::printf("  %-44s %s\n", "select: rows with 6 empty slots of 16", ok ? "PASS" : "FAIL");
    std::printf("  %-44s %s\n", "select: a row of 16 empty slots", empty_ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
    if (!empty_ok) ++failures;
    if (ok) check_close("select: conf with empty slots", got_conf, ref_conf, 1e-4);
    cudaFree(pred_d); cudaFree(succ_d); cudaFree(g_d); cudaFree(tail_d); cudaFree(cand_d); cudaFree(meta_d);
    cudaFree(ids_d); cudaFree(conf_d);
}

// The --draft-vocab shortlist: the head scores K columns, column c token map[c] (a scattered permutation of K of the
// 200,064 ids). Against the CPU: stage 1's per-chunk best over the K columns, mapped to ids, the best 64 by (logit, id)
// rescored on the whole Q8 head; the 16 kept ids exactly, their values, and the tail LSE over the shortlist's columns.
void test_top16_shortlist(bool bench) {
    constexpr int V = kVocab, R = 3, K = 3 * 4096 + 1000, LD = (K + 127) / 128 * 128;
    const float cap = 30.0f;
    const RescoreHead h = make_rescore_head(V, R);
    std::vector<int32_t> map(V);
    for (int i = 0; i < V; ++i) map[(size_t) i] = i;
    uint64_t st = 0x2545f4914f6cdd1dull;
    for (int i = V - 1; i > 0; --i) {   // Fisher-Yates, the first K kept
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        std::swap(map[(size_t) i], map[(size_t) (st % (uint64_t) (i + 1))]);
    }
    map.resize(K);
    // the head product's stride: whole 128-row tiles, the padding columns far above any real logit (top16 must not read them)
    auto logits_h = randn((size_t) R * LD, 3.0f);
    for (int r = 0; r < R; ++r)
        for (int c = K; c < LD; ++c) logits_h[(size_t) r * LD + c] = 1e30f;
    logits_h[(size_t) LD + 4096 + 5] = logits_h[(size_t) LD + 2 * 4096 + 9] = 12.5f;   // a logit tie across chunks

    uint8_t* planes_d = dev(h.planes);
    Q81h* hq_d = dev(h.hq);
    float* logits_d = dev(logits_h);
    int32_t* map_d = dev(map);
    uint8_t* scr_d = zeros<uint8_t>(dflash2_top16_scratch_bytes(R, K));
    int32_t* cand_d = zeros<int32_t>((size_t) R * 2 * kDf2TopK);
    float* tail_d = zeros<float>((size_t) R * 2);
    dflash2_top16(logits_d, planes_d, true, hq_d, R, V, LD, cap, scr_d, cand_d, tail_d, nullptr, map_d, K);
    const auto cand = host(cand_d, (size_t) R * 2 * kDf2TopK);
    const auto tail = host(tail_d, (size_t) R * 2);

    bool ids_ok = true;
    std::vector<float> got, got_tail;
    std::vector<double> ref, ref_tail;
    for (int r = 0; r < R; ++r) {
        const float* lr = &logits_h[(size_t) r * LD];
        auto cols = unary_order(lr, K);   // stage 1 over the shortlist's columns
        std::vector<std::pair<float, int>> by_id;
        for (int c : cols) by_id.push_back({lr[c], map[(size_t) c]});
        std::sort(by_id.begin(), by_id.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        by_id.resize(std::min<size_t>(by_id.size(), kDf2Rescore));
        std::vector<std::pair<double, int>> rs;
        for (const auto& p : by_id) rs.push_back({rescore_ref(h, r, p.second), p.second});
        std::sort(rs.begin(), rs.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        double m_all = -INFINITY, l_all = 0;
        for (int c = 0; c < K; ++c) m_all = std::max(m_all, cap * std::tanh((double) lr[c] / cap));
        for (int c = 0; c < K; ++c) l_all += std::exp(cap * std::tanh((double) lr[c] / cap) - m_all);
        for (int k = 0; k < kDf2TopK; ++k) {
            const int32_t id = cand[(size_t) r * 32 + k];
            float gv;
            std::memcpy(&gv, &cand[(size_t) r * 32 + 16 + k], 4);
            if (id != rs[(size_t) k].second) ids_ok = false;
            got.push_back(gv);
            ref.push_back(rs[(size_t) k].first);
            for (const auto& p : by_id)
                if (p.second == id) l_all -= std::exp(cap * std::tanh((double) p.first / cap) - m_all);
        }
        got_tail.push_back(tail[2 * r]);
        ref_tail.push_back(m_all);
        got_tail.push_back(tail[2 * r + 1]);
        ref_tail.push_back(l_all);
    }
    std::printf("  %-44s %s\n", "top16 shortlist: kept ids", ids_ok ? "exact PASS" : "FAIL");
    if (!ids_ok) ++failures;
    check_close("top16 shortlist: values", got, ref, 1e-5);
    check_close("top16 shortlist: tail LSE vs double", got_tail, ref_tail, 1e-2);
    if (bench) {   // us a call at 7 draft rows: a 32,768-token shortlist against the whole vocabulary, head rows out of L2
        constexpr int D = kDf2Drafts, KS = 32768;
        std::vector<int32_t> map32(map.begin(), map.end());
        for (int i = (int) map32.size(); i < KS; ++i) map32.push_back((int32_t) ((size_t) i * 6151 % V));
        std::vector<char> used((size_t) V, 0);
        map32.clear();
        for (int i = 0; (int) map32.size() < KS; ++i)
            if (!used[(size_t) (i * 6151 % V)]) {
                used[(size_t) (i * 6151 % V)] = 1;
                map32.push_back(i * 6151 % V);
            }
        auto lg = randn((size_t) D * V, 3.0f);
        auto hq7 = make_rescore_head(1, D).hq;
        float* lg_d = dev(lg);
        int32_t* m32_d = dev(map32);
        Q81h* hq7_d = dev(hq7);
        uint8_t* scr7 = zeros<uint8_t>(dflash2_top16_scratch_bytes(D, V));
        int32_t* c7 = zeros<int32_t>((size_t) D * 2 * kDf2TopK);
        float* t7 = zeros<float>((size_t) D * 2);
        uint8_t* flush = zeros<uint8_t>((size_t) 192 << 20);
        cudaStream_t st = nullptr;
        cudaStreamCreate(&st);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (const bool shortlist : {false, true}) {
            const int iters = 20;
            double us = 0;
            for (int i = 0; i < iters + 2; ++i) {
                cudaMemsetAsync(flush, i & 0xff, (size_t) 192 << 20, st);   // head rows and logits out of L2
                cudaEventRecord(e0, st);
                dflash2_top16(lg_d, planes_d, true, hq7_d, D, V, shortlist ? KS : V, cap, scr7, c7, t7, st,
                              shortlist ? m32_d : nullptr, KS);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                if (i >= 2) us += 1e3 * ms;
            }
            std::printf("  bench top16 %d rows x %d columns%s: %.1f us (after a 192 MiB flush)\n", D, shortlist ? KS : V,
                        shortlist ? " (shortlist)" : "", us / iters);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaStreamDestroy(st);
        cudaFree(lg_d); cudaFree(m32_d); cudaFree(hq7_d); cudaFree(scr7); cudaFree(c7); cudaFree(t7); cudaFree(flush);
    }
    cudaFree(planes_d); cudaFree(hq_d); cudaFree(logits_d); cudaFree(map_d); cudaFree(scr_d); cudaFree(cand_d); cudaFree(tail_d);
}

// The selector with a shortlist: the card holds the listed tokens' pred/succ rows, an unlisted token's row is read from
// the whole tables in mapped host memory. Its ids and confidences bitwise those of the whole tables, with an unlisted
// anchor and unlisted candidates among listed ones.
void test_select_shortlist() {
    const int n_dr = 7, V = 2048, count = 3;
    const float cap = 30.0f;
    const auto pred_h = bf16s(randn((size_t) V * kDf2Rank, 0.25f)), succ_h = bf16s(randn((size_t) V * kDf2Rank, 0.25f));
    const auto g_h = randn((size_t) count * n_dr * kDf2Rank, 0.5f);
    std::vector<int32_t> cand_h((size_t) count * n_dr * 32);
    std::vector<float> tail_h((size_t) count * n_dr * 2);
    for (int r = 0; r < count * n_dr; ++r) {
        for (int c = 0; c < kDf2TopK; ++c) {
            cand_h[(size_t) r * 32 + c] = (r * 131 + c * 97 + 11) % V;
            const float lv = 4.0f - 0.3f * (float) c + 0.01f * (float) (r % 5);
            std::memcpy(&cand_h[(size_t) r * 32 + 16 + c], &lv, 4);
        }
        tail_h[(size_t) 2 * r] = 2.0f;
        tail_h[(size_t) 2 * r + 1] = 5.0f;
    }
    const std::vector<int32_t> meta_h = {1999, 0, 8, 0, 1500, 0};   // slots 0 and 2 start from unlisted anchors, slot 1 a listed one
    std::vector<int32_t> col((size_t) V, -1), ids_list;
    for (int t = 0; t < V; t += 2)
        if (t != 1999 && t != 1500 && t % 6 != 4) ids_list.push_back(t);   // even tokens, a third of them left out
    std::vector<uint16_t> pred_s(ids_list.size() * kDf2Rank), succ_s(ids_list.size() * kDf2Rank);
    for (size_t c = 0; c < ids_list.size(); ++c) {
        col[(size_t) ids_list[c]] = (int32_t) c;
        std::memcpy(&pred_s[c * kDf2Rank], &pred_h[(size_t) ids_list[c] * kDf2Rank], kDf2Rank * 2);
        std::memcpy(&succ_s[c * kDf2Rank], &succ_h[(size_t) ids_list[c] * kDf2Rank], kDf2Rank * 2);
    }
    uint16_t *pred_d = dev(pred_h), *succ_d = dev(succ_h), *pred_sd = dev(pred_s), *succ_sd = dev(succ_s);
    void *pred_host = nullptr, *succ_host = nullptr, *pred_view = nullptr, *succ_view = nullptr;
    cudaHostAlloc(&pred_host, pred_h.size() * 2, cudaHostAllocMapped);
    cudaHostAlloc(&succ_host, succ_h.size() * 2, cudaHostAllocMapped);
    std::memcpy(pred_host, pred_h.data(), pred_h.size() * 2);
    std::memcpy(succ_host, succ_h.data(), succ_h.size() * 2);
    cudaHostGetDevicePointer(&pred_view, pred_host, 0);
    cudaHostGetDevicePointer(&succ_view, succ_host, 0);
    float *g_d = dev(g_h), *tail_d = dev(tail_h);
    int32_t *cand_d = dev(cand_h), *meta_d = dev(meta_h), *col_d = dev(col);
    int32_t* ids_a = zeros<int32_t>((size_t) count * kDf2Block);
    int32_t* ids_b = zeros<int32_t>((size_t) count * kDf2Block);
    float* conf_a = zeros<float>((size_t) count * kDf2Block);
    float* conf_b = zeros<float>((size_t) count * kDf2Block);
    dflash2_select(meta_d, 2, cand_d, tail_d, g_d, pred_d, succ_d, count, n_dr, cap, ids_a, kDf2Block, conf_a, kDf2Block,
                   nullptr);
    dflash2_select(meta_d, 2, cand_d, tail_d, g_d, pred_sd, succ_sd, count, n_dr, cap, ids_b, kDf2Block, conf_b, kDf2Block,
                   nullptr, col_d, static_cast<const uint16_t*>(pred_view), static_cast<const uint16_t*>(succ_view));
    const auto ia = host(ids_a, (size_t) count * kDf2Block), ib = host(ids_b, (size_t) count * kDf2Block);
    const auto ca = host(conf_a, (size_t) count * kDf2Block), cb = host(conf_b, (size_t) count * kDf2Block);
    bool listed_unlisted = false;
    for (int r = 0; r < count * n_dr; ++r)
        for (int c = 0; c < kDf2TopK; ++c) listed_unlisted |= col[(size_t) cand_h[(size_t) r * 32 + c]] < 0;
    const bool ok = ia == ib && std::memcmp(ca.data(), cb.data(), ca.size() * 4) == 0 && listed_unlisted;
    std::printf("  %-44s %s\n", "select shortlist: ids + conf vs whole tables", ok ? "bitwise PASS" : "FAIL");
    if (!ok) ++failures;
    cudaFree(pred_d); cudaFree(succ_d); cudaFree(pred_sd); cudaFree(succ_sd); cudaFree(g_d); cudaFree(tail_d);
    cudaFree(cand_d); cudaFree(meta_d); cudaFree(col_d); cudaFree(ids_a); cudaFree(ids_b); cudaFree(conf_a); cudaFree(conf_b);
    cudaFreeHost(pred_host); cudaFreeHost(succ_host);
}

// The selection's cutoffs, exact against the CPU. A 200,064-row head: in row 0 the 64th and 65th candidates tie on their
// logit and their head rows are equal and far above the rest (only the lower id is rescored, and kept first), and the 16th
// and 17th kept tie on their rescore (the lower id kept); row 1 has -inf logits. A 12,298-row head (a last chunk of 10
// columns, so 6 empty slots among the 64; one chunk -inf but for 3 columns), in planes and as packed Q8_0 blocks. NaN
// logits on that head: a third of row 0's, and all but 10 of row 1's (its last 6 kept slots empty).
void test_top16_cutoffs() {
    const float cap = 30.0f;
    const auto run = [&](const RescoreHead& h, const void* head_d, bool planes, const std::vector<float>& logits, int R) {
        float* logits_d = dev(logits);
        Q81h* hq_d = dev(h.hq);
        uint8_t* scr_d = zeros<uint8_t>(dflash2_top16_scratch_bytes(R, h.V));
        int32_t* cand_d = zeros<int32_t>((size_t) R * 2 * kDf2TopK);
        float* tail_d = zeros<float>((size_t) R * 2);
        dflash2_top16(logits_d, head_d, planes, hq_d, R, h.V, h.V, cap, scr_d, cand_d, tail_d, nullptr);
        auto cand = host(cand_d, (size_t) R * 2 * kDf2TopK);
        cudaFree(logits_d); cudaFree(hq_d); cudaFree(scr_d); cudaFree(cand_d); cudaFree(tail_d);
        return cand;
    };
    {
        constexpr int V = kVocab, R = 3;
        RescoreHead h = make_rescore_head(V, R);
        auto logits = randn((size_t) R * V, 3.0f);
        const auto u = unary_order(logits.data(), V);
        const int a = u[kDf2Rescore - 1], b = u[kDf2Rescore];
        logits[(size_t) b] = logits[(size_t) a];
        strong_head_row(h, 0, a);
        copy_head_row(h, a, b);
        const auto rs = top16_ref(h, logits.data(), 0);
        copy_head_row(h, rs[kDf2TopK - 1].second, rs[kDf2TopK].second);
        const auto tie = top16_ref(h, logits.data(), 0);
        const bool fixed = tie[0].second == std::min(a, b) && tie[kDf2TopK - 1].first == tie[kDf2TopK].first;
        for (int i = 0; i < 200; ++i) logits[(size_t) V + (size_t) i * 997] = -INFINITY;
        uint8_t* planes_d = dev(h.planes);
        const auto cand = run(h, planes_d, true, logits, R);
        cudaFree(planes_d);
        std::printf("  %-44s %s\n", "top16 cutoffs: the fixture's ties in place", fixed ? "PASS" : "FAIL");
        if (!fixed) ++failures;
        check_top16_exact("top16 cutoffs: ties at ranks 64 and 16", h, logits, R, cand);
    }
    {
        constexpr int V = 3 * 4096 + 10, R = 2;
        const RescoreHead h = make_rescore_head(V, R);
        auto logits = randn((size_t) R * V, 3.0f);
        for (int i = 4096; i < 2 * 4096; ++i)
            if (i % 1000 != 7) logits[(size_t) i] = -INFINITY;
        uint8_t* planes_d = dev(h.planes);
        uint8_t* q80_d = dev(packed_q8_0(h));
        const auto cp = run(h, planes_d, true, logits, R);
        const auto c0 = run(h, q80_d, false, logits, R);
        cudaFree(planes_d);
        cudaFree(q80_d);
        check_top16_exact("top16 short chunk + -inf, planes", h, logits, R, cp);
        check_top16_exact("top16 short chunk + -inf, Q8_0 blocks", h, logits, R, c0);
    }
    {
        constexpr int V = 3 * 4096 + 10, R = 2;
        const RescoreHead h = make_rescore_head(V, R);
        auto logits = randn((size_t) R * V, 3.0f);
        for (int i = 0; i < V; ++i) {
            if (i % 3 == 0) logits[(size_t) i] = std::nanf("");
            if (i % 1229 != 11) logits[(size_t) V + i] = std::nanf("");
        }
        uint8_t* planes_d = dev(h.planes);
        uint8_t* q80_d = dev(packed_q8_0(h));
        const auto cp = run(h, planes_d, true, logits, R);
        const auto c0 = run(h, q80_d, false, logits, R);
        cudaFree(planes_d);
        cudaFree(q80_d);
        check_top16_exact("top16 NaN logits, 10 left in a row, planes", h, logits, R, cp);
        check_top16_exact("top16 NaN logits, 10 left in a row, Q8_0", h, logits, R, c0);
    }
}


}  // namespace

// The batched drafter's head screen on the FP4 block-scaled tensor cores (fp4_dense over the head's NVFP4 planes, the
// normed draft rows rounded to NVFP4): against double sums over the Q8 head it was made from (the screen hands its top
// candidates to dflash2_top16, which rescores them on the Q8 head), and a row's logits bitwise the same in calls of 1, 64
// and 320 rows. `bench`: us a call at 200064 rows for 4, 64, 256 and 320 draft rows.
void test_head_screen(bool bench) {
    namespace fd = basalt::prefill::fp4_dense;
    constexpr int kE = kWidth;
    const int V = 128 * 64, D = 320;
    std::vector<uint8_t> q8((size_t) V * (kE / 32) * 34);
    std::vector<double> wdeq((size_t) V * kE);
    std::uniform_int_distribution<int> q(-127, 127);
    for (int r = 0; r < V; ++r)
        for (int b = 0; b < kE / 32; ++b) {
            uint8_t* blk = q8.data() + ((size_t) r * (kE / 32) + b) * 34;
            const float d = 0.002f + 0.0001f * (float) (b % 7);
            const __half h = __float2half(d);
            std::memcpy(blk, &h, 2);
            for (int j = 0; j < 32; ++j) {
                const int8_t v = (int8_t) q(rng);
                blk[2 + j] = (uint8_t) v;
                wdeq[(size_t) r * kE + b * 32 + j] = (double) __half2float(h) * v;
            }
        }
    uint8_t* d_q8 = dev(q8);
    void* planes = zeros<uint8_t>(basalt::kernels::nvfp4p::bytes(V, kE));
    float* scale = zeros<float>(1);
    basalt::kernels::nvfp4p::from_q8(d_q8, V, kE, planes, scale, nullptr);
    const std::vector<float> x = randn((size_t) D * kE, 1.f);
    float* dx = dev(x);
    void* act = zeros<uint8_t>(fd::act_bytes(D, kE));
    float* gs = zeros<float>(D);
    float* logits = zeros<float>((size_t) D * V);
    fd::quantize(dx, D, kE, kE, act, gs, nullptr);
    fd::product(planes, scale, V, kE, act, gs, D, logits, V, false, nullptr);
    const std::vector<float> got = host(logits, (size_t) 4 * V);
    std::vector<double> ref((size_t) 4 * V);
    for (int t = 0; t < 4; ++t)
        for (int r = 0; r < V; ++r) {
            double acc = 0;
            for (int k = 0; k < kE; ++k) acc += wdeq[(size_t) r * kE + k] * x[(size_t) t * kE + k];
            ref[(size_t) t * V + r] = acc;
        }
    check_close("head screen (W4A4) vs the Q8 head, double", got, ref, 0.15);
    // a row's bits at 1 and 64 rows a call, against the 320-row call
    const std::vector<float> all = host(logits, (size_t) D * V);
    bool same = true;
    for (const int n : {1, 64}) {
        float* l2 = zeros<float>((size_t) n * V);
        void* a2 = zeros<uint8_t>(fd::act_bytes(n, kE));
        float* g2 = zeros<float>(n);
        fd::quantize(dx, n, kE, kE, a2, g2, nullptr);
        fd::product(planes, scale, V, kE, a2, g2, n, l2, V, false, nullptr);
        same = same && host(l2, (size_t) n * V) == std::vector<float>(all.begin(), all.begin() + (size_t) n * V);
    }
    std::printf("  %-44s %s\n", "head screen: rows at 1 / 64 / 320 a call", same ? "bitwise PASS" : "FAIL");
    if (!same) ++failures;
    if (bench) {
        const int VB = 200064;
        void* pb = zeros<uint8_t>(basalt::kernels::nvfp4p::bytes(VB, kE));
        cudaMemset(pb, 0x22, basalt::kernels::nvfp4p::bytes(VB, kE));   // finite codes and scales
        float* lb = zeros<float>((size_t) D * VB);
        for (const int n : {4, 64, 256, 320}) {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            fd::product(pb, scale, VB, kE, act, gs, n, lb, VB, false, nullptr);
            cudaEventRecord(e0);
            for (int i = 0; i < 20; ++i) fd::product(pb, scale, VB, kE, act, gs, n, lb, VB, false, nullptr);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            const double us = 1e3 * ms / 20;
            std::printf("  bench head screen %d x %d: %.1f us, %.0f TFLOP/s, %.0f GB/s of planes\n", VB, n, us,
                        2.0 * VB * kE * n / (us * 1e6), (double) basalt::kernels::nvfp4p::bytes(VB, kE) / (us * 1e3));
        }
    }
}

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("inkling2_dflash2_parity: no CUDA device, skipping\n");
        return 77;
    }
    std::printf("inkling2_dflash2_parity:\n");
    test_pack_tap_and_split_fc();
    test_conv2_and_qk_prep();
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    test_top16_and_selector();
    test_top16_rescore(bench);
    test_top16_cutoffs();
    test_top16_shortlist(bench);
    test_select_shortlist();
    test_select_empty();
    test_head_screen(bench);
    return failures ? 1 : 0;
}
