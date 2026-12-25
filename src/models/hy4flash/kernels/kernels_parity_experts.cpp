// src/models/hy4flash/kernels/kernels_parity_experts.cpp - the Hy4-flash kernels parity test's expert-tier checks:
// the dense and expert matrices through MMQ, the NVFP4 prompt chain against the decode path, the FP4 batch pipeline
// and the fused Q8 planes.
#include "kernels_parity_common.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "basalt/kernels/window_gemm.hpp"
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

namespace hy4flash_kernels_parity_detail {

void test_mmq_dense() {
    namespace mmq = basalt::prefill::mmq;
    const int R = 64, rows = 1536, K = 3072;
    if (!mmq::built() || !mmq::fits(8, rows)) {
        std::printf("%-30s skipped (no MMQ for Q8_0)\n", "mmq dense Q8_0");
        return;
    }
    Q8 w = make_q8(rows, K);
    std::vector<float> x = randn((size_t) R * K);
    uint8_t* dw = dev(w.bytes);
    float *dx = dev(x), *dy = devf((size_t) R * rows);
    void* xq = nullptr;
    cudaMalloc(&xq, mmq::q8_bytes(R, K));
    int32_t *bounds = nullptr, *ident = nullptr;
    cudaMalloc(&bounds, 8);
    cudaMalloc(&ident, R * 4);
    mmq::iota(ident, R, nullptr);
    const int32_t b[2] = {0, R};
    basalt::core::device_copy(bounds, b, 8, cudaMemcpyHostToDevice);
    mmq::load(8, rows);
    mmq::quantize(dx, nullptr, xq, 8, K, K, R, nullptr);
    mmq::Product p;
    p.w = dw;
    p.type = 8;
    p.w_rows = rows;
    p.w_cols = K;
    p.expert_bytes = mmq::matrix_bytes(8, rows, K);
    p.n = 1;
    p.xq = xq;
    p.bounds = bounds;
    p.ids = ident;
    p.total_rows = R;
    p.max_rows = R;
    p.dst = dy;
    p.ld_dst = rows;
    mmq::Context ctx;
    ctx.run(p, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> got = host(dy, (size_t) R * rows);
    std::vector<double> ref((size_t) R * rows);
    for (int t = 0; t < R; ++t)
        for (int r = 0; r < rows; ++r) {
            double d = 0;
            for (int i = 0; i < K; ++i) d += (double) w.vals[(size_t) r * K + i] * x[(size_t) t * K + i];
            ref[(size_t) t * rows + r] = d;
        }
    report("mmq dense Q8_0 64x1536x3072", got, ref, 2e-2);   // the activations are rounded to q8_1
}

// the expert matrices of the K-quant formats through MMQ, as the prompt path runs them: n experts at a stride, rows given by bounds
void test_mmq_expert(int type, const char* label) {
    namespace mmq = basalt::prefill::mmq;
    const int rows = 1536, K = 1536, NE = 3, R0 = 5, R1 = 3, R2 = 9;
    if (!mmq::built() || !mmq::fits(type, rows)) {
        std::printf("%-30s skipped\n", label);
        return;
    }
    const size_t row_b = ggml_row_size((ggml_type) type, K), mat = row_b * rows, unit = ggml_type_size((ggml_type) type) * 16, stride = (mat + 4096 + unit - 1) / unit * unit;   // whole blocks, as MMQ steps
    std::vector<uint8_t> blobs(stride * NE, 0);
    std::vector<std::vector<float>> deq(NE, std::vector<float>((size_t) rows * K));
    for (int e = 0; e < NE; ++e) {
        std::vector<float> w((size_t) rows * K);
        for (auto& v : w) v = randn(1, 0.05f)[0];
        ggml_quantize_chunk((ggml_type) type, w.data(), blobs.data() + stride * e, 0, rows, K);
        for (int r = 0; r < rows; ++r)
            ggml_get_type_traits((ggml_type) type)->to_float(blobs.data() + stride * e + (size_t) r * row_b, deq[e].data() + (size_t) r * K, K);
    }
    const int R = R0 + R1 + R2;
    std::vector<float> x = randn((size_t) R * K);
    std::vector<int32_t> bounds = {0, R0, R0 + R1, R}, tok(R);
    for (int i = 0; i < R; ++i) tok[i] = i;
    uint8_t* dw = dev(blobs);
    float *dx = dev(x), *dy = devf((size_t) R * rows);
    int32_t *db = dev(bounds), *dt = dev(tok), *ident = nullptr;
    void* xq = nullptr;
    cudaMalloc(&xq, mmq::q8_bytes(R, K));
    cudaMalloc(&ident, R * 4);
    mmq::iota(ident, R, nullptr);
    mmq::load(type, rows);
    mmq::quantize(dx, dt, xq, type, K, K, R, nullptr);
    mmq::Product p;
    p.w = dw;
    p.type = type;
    p.w_rows = rows;
    p.w_cols = K;
    p.expert_bytes = stride;
    p.n = NE;
    p.xq = xq;
    p.bounds = db;
    p.ids = ident;
    p.total_rows = R;
    p.max_rows = std::max(R0, std::max(R1, R2));
    p.dst = dy;
    p.ld_dst = rows;
    mmq::Context ctx;
    ctx.run(p, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> got = host(dy, (size_t) R * rows);
    std::vector<double> ref((size_t) R * rows);
    for (int e = 0; e < NE; ++e)
        for (int t = bounds[e]; t < bounds[e + 1]; ++t)
            for (int r = 0; r < rows; ++r) {
                double d = 0;
                for (int i = 0; i < K; ++i) d += (double) deq[e][(size_t) r * K + i] * x[(size_t) t * K + i];
                ref[(size_t) t * rows + r] = d;
            }
    for (int t = 0; t < R; ++t) {
        int bad = 0;
        for (int r = 0; r < rows; ++r) bad += !(std::fabs(got[(size_t) t * rows + r] - ref[(size_t) t * rows + r]) <= 0.05 * 3 + 0.03 * std::fabs(ref[(size_t) t * rows + r]));
        std::printf("  row %d (expert %d): %d of %d outputs off, first got %g want %g\n", t, t < bounds[1] ? 0 : t < bounds[2] ? 1 : 2, bad, rows, got[(size_t) t * rows], ref[(size_t) t * rows]);
    }
    report(label, got, ref, 3e-2);
}

// An NVFP4 expert (blob [gate | up | down] and its FP32 tail {s_gate, s_up, s_down, 0}) through the prompt path's chain - MMQ
// gate/up, the clamped SwiGLU with the blob's scales, MMQ down - against the decode path's grouped kernel on the same rows. The
// MMQ products leave the tail out, so a prompt path that forgets it is off by the scales.
void test_prompt_vs_decode_nvfp4() {
    namespace mmq = basalt::prefill::mmq;
    constexpr int kNvfp4 = 40;
    const int L = 1536, F = 1536, NE = 3, R0 = 5, R1 = 3, R2 = 9, R = R0 + R1 + R2;
    const float limit = 10.f;
    const char* label = "prompt vs decode NVFP4 expert";
    if (!mmq::built() || !mmq::fits(kNvfp4, 2 * F) || !mmq::fits(kNvfp4, L) || !bk::native_expert_supported(kNvfp4, kNvfp4, L, F)) {
        std::printf("%-30s skipped\n", label);
        return;
    }
    const bk::NativeExpertLayout lay = bk::native_expert_layout(kNvfp4, kNvfp4, L, F, limit);
    const size_t unit = 144, stride = (lay.bytes + 4096 + unit - 1) / unit * unit;   // whole 36-byte blocks and 16 bytes, as MMQ steps
    std::vector<uint8_t> blobs(stride * NE, 0);
    const float scales[NE][3] = {{3.f, 2.f, 0.5f}, {0.25f, 4.f, 2.f}, {1.5f, 0.75f, 0.125f}};
    // random NVFP4 blocks (64 values: four UE4M3 sub-block scales near 1/16 to 1/8, then 32 bytes of E2M1 codes), the tails set
    std::uniform_int_distribution<int> sd(0x18, 0x20), code(0, 255);
    for (int e = 0; e < NE; ++e) {
        uint8_t* b = blobs.data() + stride * e;
        for (size_t o = 0; o + 36 <= lay.bytes - 16; o += 36) {
            for (int i = 0; i < 4; ++i) b[o + i] = (uint8_t) sd(rng);
            for (int i = 4; i < 36; ++i) b[o + i] = (uint8_t) code(rng);
        }
        const float tail[4] = {scales[e][0], scales[e][1], scales[e][2], 0.f};
        std::memcpy(b + lay.bytes - 16, tail, 16);
    }
    std::vector<float> x = randn((size_t) R * L);
    std::vector<int32_t> bounds = {0, R0, R0 + R1, R}, tok(R);
    for (int i = 0; i < R; ++i) tok[i] = i;
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);   // the native kernels take an explicit stream
    uint8_t* dw = dev(blobs);
    float* dx = dev(x);
    int32_t *db = dev(bounds), *dt = dev(tok), *ident = nullptr;
    cudaMalloc(&ident, R * 4);
    mmq::iota(ident, R, st);
    // the decode path: one group per expert
    std::vector<unsigned long long> gp(NE);
    for (int e = 0; e < NE; ++e) gp[e] = (unsigned long long) (dw + stride * e);
    std::vector<int32_t> ng = {NE, R, 0, 0};
    unsigned long long* dgp = dev(gp);
    int32_t* dng = dev(ng);
    void *x8 = nullptr, *scr = nullptr;
    cudaMalloc(&x8, bk::native_q8_1_bytes(L, 1) * R);
    cudaMalloc(&scr, bk::native_expert_scratch_bytes(R, F));
    float* dec = devf((size_t) R * L);
    const size_t row_q8 = bk::native_q8_1_bytes(L, 1);
    if (peer_only)   // the peer's own quantizer, as PeerExperts runs it before the grouped kernel
        bk::quantize_q8_1_rows_copy(dx, R, L, x8, nullptr, nullptr, 0, st);
    else
        for (int c0 = 0; c0 < R; c0 += 8)   // the decode quantizer takes up to 8 rows a launch
            bk::native_quantize_q8_1(dx + (size_t) c0 * L, (uint8_t*) x8 + row_q8 * c0, L, std::min(8, R - c0), st);
    bk::native_expert_grouped_clamped(lay, limit, dgp, db, dng, dt, dt, NE, R, x8, scr, dec, st);
    // the prompt path's chain
    void *xq1 = nullptr, *xq2 = nullptr;
    cudaMalloc(&xq1, mmq::q8_bytes(R, L));
    cudaMalloc(&xq2, mmq::q8_bytes(R, F));
    float *gu = devf((size_t) R * 2 * F), *h = devf((size_t) R * F), *out = devf((size_t) R * L);
    mmq::load(kNvfp4, 2 * F);
    mmq::load(kNvfp4, L);
    mmq::Context ctx;
    mmq::quantize(dx, dt, xq1, kNvfp4, L, L, R, st);
    mmq::Product p;
    p.w = dw; p.type = kNvfp4; p.w_rows = 2 * F; p.w_cols = L; p.expert_bytes = stride; p.n = NE; p.xq = xq1; p.bounds = db;
    p.ids = ident; p.total_rows = R; p.max_rows = R2; p.dst = gu; p.ld_dst = 2 * F;
    ctx.run(p, st);
    const ExpertTails tails{dw, stride, lay.bytes - 16, db, NE};
    const auto chain = [&](const ExpertTails* t) {
        swiglu_split_clamped(gu, h, R, F, limit, st, t);
        mmq::quantize(h, nullptr, xq2, kNvfp4, F, F, R, st);
        mmq::Product d = p;
        d.w = dw + lay.down_off; d.w_rows = L; d.w_cols = F; d.xq = xq2; d.dst = out; d.ld_dst = L;
        ctx.run(d, st);
        cudaStreamSynchronize(st);
        return host(out, (size_t) R * L);
    };
    cudaStreamSynchronize(st);
    const std::vector<float> want = host(dec, (size_t) R * L);
    const std::vector<double> ref(want.begin(), want.end());
    const std::vector<float> got = chain(&tails);
    report(label, got, ref, 3e-2);
    // the same chain without the scales must not pass: the test sees a prompt path that forgets them
    const std::vector<float> bare = chain(nullptr);
    double max_abs = 0, max_ref = 0;
    for (size_t i = 0; i < bare.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(bare[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const bool caught = max_abs / std::max(max_ref, 1e-30) > 3e-2;
    std::printf("%-30s max rel %.3e without the tails  %s\n", label, max_abs / std::max(max_ref, 1e-30), caught ? "ok (caught)" : "FAIL (not caught)");
    failures += !caught;
    // Zero-copy w_ptrs + single-pass xlat quantize + gather_q8 + fused swiglu_clamped_quantize vs baseline chain.
    void* xq_all = nullptr;
    cudaMalloc(&xq_all, mmq::q8_bytes(R, L));
    std::vector<const void*> h_gu_ptrs(NE), h_dn_ptrs(NE);
    for (int e = 0; e < NE; ++e) {
        h_gu_ptrs[(size_t) e] = dw + (size_t) e * stride;
        h_dn_ptrs[(size_t) e] = dw + (size_t) e * stride + lay.down_off;
    }
    const void** d_gu_ptrs = dev(h_gu_ptrs);
    const void** d_dn_ptrs = dev(h_dn_ptrs);
    mmq::quantize(dx, nullptr, xq_all, kNvfp4, L, L, R, st);
    mmq::gather_q8(xq_all, R, dt, xq1, R, L, st);
    mmq::Product p_zc = p;
    p_zc.w = nullptr;
    p_zc.w_ptrs = d_gu_ptrs;
    ctx.run(p_zc, st);
    mmq::ClampedTails ct;
    ct.ptrs = (const uint8_t* const*) d_gu_ptrs;
    ct.tail_off = lay.bytes - 16;
    ct.bounds = db;
    ct.n = NE;
    mmq::swiglu_clamped_quantize(gu, nullptr, xq2, kNvfp4, R, F, limit, st, &ct, /*exact_exp=*/true);
    mmq::Product d_zc = p;
    d_zc.w = nullptr;
    d_zc.w_ptrs = d_dn_ptrs;
    d_zc.w_rows = L;
    d_zc.w_cols = F;
    d_zc.xq = xq2;
    d_zc.dst = out;
    d_zc.ld_dst = L;
    ctx.run(d_zc, st);
    cudaStreamSynchronize(st);
    const std::vector<float> got_zc = host(out, (size_t) R * L);
    const bool zc_bitwise = std::memcmp(got_zc.data(), got.data(), got.size() * sizeof(float)) == 0;
    const std::vector<double> got_ref(got.begin(), got.end());
    report("prompt zero-copy+fused vs ref", got_zc, ref, 3e-2);
    std::printf("%-30s %s\n", "prompt zero-copy vs baseline", zc_bitwise ? "bitwise identical  ok" : "DIFFERS  FAIL");
    failures += !zc_bitwise;
    // Unclamped separate gate/up exact_exp fused SwiGLU-MMQ quantize vs 2-step swiglu_scaled + mmq::quantize (Q8_0/DS4).
    {
        const int kQ8_0 = 8;
        const std::vector<float> gs = randn((size_t) R * F, 3.f), us = randn((size_t) R * F, 3.f);
        float *dg = dev(gs), *du = dev(us), *dh = nullptr;
        void *xq_ref = nullptr, *xq_f = nullptr;
        const size_t qb = mmq::q8_bytes(R, F), qused = qb - mmq::q8_bytes(0, F);
        cudaMalloc(&dh, (size_t) R * F * sizeof(float));
        cudaMalloc(&xq_ref, qb);
        cudaMalloc(&xq_f, qb);
        bk::swiglu_scaled(dg, du, nullptr, nullptr, dh, R, F, F, st);
        mmq::quantize(dh, nullptr, xq_ref, kQ8_0, F, F, R, st);
        mmq::swiglu_clamped_quantize(dg, du, xq_f, kQ8_0, R, F, 0.0f, st, nullptr, /*exact_exp=*/true);
        cudaStreamSynchronize(st);
        const std::vector<uint8_t> hr = host((const uint8_t*) xq_ref, qused), hf = host((const uint8_t*) xq_f, qused);
        const bool sep_bitwise = std::memcmp(hr.data(), hf.data(), qused) == 0;
        std::printf("%-30s %s\n", "prompt shared fused vs 2-step", sep_bitwise ? "bitwise identical  ok" : "DIFFERS  FAIL");
        failures += !sep_bitwise;
        cudaFree(dg);
        cudaFree(du);
        cudaFree(dh);
        cudaFree(xq_ref);
        cudaFree(xq_f);
    }
    cudaFree(xq_all);
    cudaFree(d_gu_ptrs);
    cudaFree(d_dn_ptrs);
}

// 2-term W4A8 FP4 expert pipeline (1536x1536, NE=140, clamped & unclamped SwiGLU, fp16 H/down + weighted_sum_tokens_f16)
// against the MMQ NVFP4 prompt chain.
void test_fp4_batch_nvfp4() {
    namespace fp4 = basalt::prefill::fp4;
    namespace mmq = basalt::prefill::mmq;
    const int kNvfp4 = 40, L = 1536, F = 1536, NE = 140, R = 64, K = 4, NP = R * K;
    if (!mmq::built()) return;
    const bk::NativeExpertLayout lay = bk::native_expert_layout(kNvfp4, kNvfp4, L, F, 10.0f);
    const size_t stride = (lay.bytes + 255) & ~(size_t) 255;
    constexpr int kTemplates = 4;
    std::vector<uint8_t> blobs(stride * kTemplates, 0);
    std::uniform_int_distribution<int> sd(0x18, 0x20), code(0, 255);
    for (int t = 0; t < kTemplates; ++t) {
        uint8_t* b = blobs.data() + stride * t;
        for (size_t o = 0; o + 36 <= lay.bytes - 16; o += 36) {
            for (int i = 0; i < 4; ++i) b[o + i] = (uint8_t) sd(rng);
            for (int i = 4; i < 36; ++i) b[o + i] = (uint8_t) code(rng);
        }
        const float tail[4] = {1.5f + 0.25f * t, 1.25f + 0.25f * t, 0.5f + 0.1f * t, 0.f};
        std::memcpy(b + lay.bytes - 16, tail, 16);
    }
    // Scale inputs so some gate/up values exceed 10.0 (exercising clamped SwiGLU) while keeping fp16 intermediates well in range;
    // row 0 stays all-zero to test zero-scale guards.
    std::vector<float> x = randn((size_t) R * L, 1.0f);
    std::fill(x.begin(), x.begin() + L, 0.0f);
    std::vector<int32_t> h_ids(NP);
    std::vector<float> h_rw(NP);
    std::uniform_int_distribution<int> edist(0, NE - 1);
    for (int r = 0; r < R; ++r) {
        for (int k = 0; k < K; ++k) {
            h_ids[r * K + k] = (k == 0 && (r & 1)) ? (128 + (r % (NE - 128))) : edist(rng);
            h_rw[r * K + k] = 0.25f + 0.1f * k;
        }
    }
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    uint8_t* dw = dev(blobs);
    float *dx = dev(x), *drw = dev(h_rw);
    int32_t* dids = dev(h_ids);

    std::vector<unsigned long long> h_blobs(NE);
    for (int e = 0; e < NE; ++e) h_blobs[e] = (unsigned long long) (uintptr_t) (dw + stride * (e % kTemplates));
    unsigned long long* d_blobs = dev(h_blobs);

    void *a4x = nullptr, *a4h = nullptr, *sort_scr = nullptr;
    uint16_t* h16 = nullptr;
    float *gsx = devf(R), *gsh = devf(fp4::scale_count(NP, NE)), *out_fp4 = devf((size_t) R * L);
    int32_t *bounds = nullptr, *tile_off = nullptr, *blk_off = nullptr;
    int32_t *tok = nullptr, *dst = nullptr, *exp_arr = nullptr;
    cudaMalloc(&a4x, 2 * fp4::token_bytes(R, L));
    cudaMalloc(&a4h, fp4::a4_bytes(NP, 2 * F, NE));
    cudaMalloc(&h16, (size_t) NP * F * 2);
    cudaMalloc(&sort_scr, bk::moe_sort_scratch(NP, NE));
    cudaMalloc(&bounds, (NE + 1) * 4);
    cudaMalloc(&tile_off, (NE + 1) * 4);
    cudaMalloc(&blk_off, (NE + 1) * 4);
    cudaMalloc(&tok, NP * 4);
    cudaMalloc(&dst, NP * 4);
    cudaMalloc(&exp_arr, NP * 4);

    auto run_fp4_chain = [&](float limit) {
        fp4::quantize_tokens(dx, R, L, L, a4x, gsx, st, /*two=*/true);
        bk::moe_sort(dids, R, K, NE, sort_scr, bounds, tok, dst, exp_arr, st);
        fp4::plan_blocks(bounds, NE, tile_off, blk_off, st);
        fp4::Product gu;
        gu.blobs = d_blobs; gu.blk_off = blk_off; gu.blocks = fp4::max_blocks(NP, NE); gu.n = NE;
        gu.w_rows = 2 * F; gu.w_cols = L; gu.a4 = a4x; gu.gs = gsx; gu.bounds = bounds;
        gu.ids = tok; gu.tokens = R; gu.swiglu = true; gu.tail_off = lay.bytes - 16;
        gu.swiglu_limit = limit; gu.dst_f16 = h16; gu.ld_dst = F; gu.two = true;
        fp4::run(gu, st);
        fp4::quantize_f16(h16, bounds, tile_off, NE, a4h, gsh, F, F, NP, st);
        fp4::Product dn = gu;
        dn.swiglu = false; dn.ids = nullptr; dn.w_off = lay.down_off; dn.w_rows = L; dn.w_cols = F;
        dn.a4 = a4h; dn.gs = gsh; dn.tile_off = tile_off; dn.dst_f16 = h16; dn.dst_ids = dst; dn.ld_dst = L;
        fp4::run(dn, st);
        weighted_sum_tokens_f16(h16, drw, R, K, L, out_fp4, st);
        cudaStreamSynchronize(st);
        return host(out_fp4, (size_t) R * L);
    };

    // Reference MMQ chain using the exact same sorted order and weights
    mmq::load(kNvfp4, 2 * F);
    mmq::load(kNvfp4, L);
    mmq::Context ctx;
    void *xq1 = nullptr, *xq2 = nullptr;
    cudaMalloc(&xq1, mmq::q8_bytes(NP, L));
    cudaMalloc(&xq2, mmq::q8_bytes(NP, F));
    float *gu = devf((size_t) NP * 2 * F), *dm_ref = devf((size_t) NP * L), *out_ref = devf((size_t) R * L);
    int32_t *ident = nullptr, *pair_map = nullptr;
    cudaMalloc(&ident, (NP + 128) * 4);
    cudaMalloc(&pair_map, NP * 4);
    mmq::iota(ident, NP + 128, st);
    std::vector<const void*> h_gu_ptrs(NE), h_dn_ptrs(NE);
    for (int e = 0; e < NE; ++e) {
        h_gu_ptrs[e] = dw + stride * (e % kTemplates);
        h_dn_ptrs[e] = dw + stride * (e % kTemplates) + lay.down_off;
    }
    const void** d_gu_ptrs = dev(h_gu_ptrs);
    const void** d_dn_ptrs = dev(h_dn_ptrs);

    auto run_mmq_chain = [&](float limit) {
        bk::moe_sort(dids, R, K, NE, sort_scr, bounds, tok, dst, exp_arr, st);
        const std::vector<int32_t> hb = host(bounds, NE + 1);
        const std::vector<int32_t> hdst = host(dst, NP);
        std::vector<int32_t> hmap(NP);
        for (int i = 0; i < NP; ++i) hmap[hdst[i]] = i;
        basalt::core::device_copy(pair_map, hmap.data(), NP * 4, cudaMemcpyHostToDevice);
        int64_t maxr = 0;
        for (int e = 0; e < NE; ++e) maxr = std::max<int64_t>(maxr, hb[e + 1] - hb[e]);
        mmq::quantize(dx, tok, xq1, kNvfp4, L, L, NP, st);
        mmq::Product p;
        p.w_ptrs = d_gu_ptrs; p.type = kNvfp4; p.w_rows = 2 * F; p.w_cols = L; p.n = NE; p.xq = xq1; p.bounds = bounds;
        p.ids = ident; p.total_rows = NP; p.max_rows = maxr; p.dst = gu; p.ld_dst = 2 * F;
        ctx.run(p, st);
        mmq::ClampedTails ct;
        ct.ptrs = (const uint8_t* const*) d_gu_ptrs;
        ct.tail_off = lay.bytes - 16;
        ct.bounds = bounds;
        ct.n = NE;
        mmq::swiglu_clamped_quantize(gu, nullptr, xq2, kNvfp4, NP, F, limit, st, &ct, /*exact_exp=*/true);
        mmq::Product d = p;
        d.w_ptrs = d_dn_ptrs; d.w_rows = L; d.w_cols = F; d.xq = xq2; d.dst = dm_ref; d.ld_dst = L;
        ctx.run(d, st);
        weighted_sum_tokens(dm_ref, pair_map, drw, R, K, L, out_ref, st);
        cudaStreamSynchronize(st);
        return host(out_ref, (size_t) R * L);
    };

    auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += (double) a[i] * b[i];
            na += (double) a[i] * a[i];
            nb += (double) b[i] * b[i];
        }
        return dot / std::max(std::sqrt(na * nb), 1e-30);
    };

    const std::vector<float> fp4_c = run_fp4_chain(10.0f);
    const std::vector<float> ref_c = run_mmq_chain(10.0f);
    const std::vector<float> fp4_u = run_fp4_chain(0.0f);
    const std::vector<float> ref_u = run_mmq_chain(0.0f);
    bool finite_zero_ok = true;
    for (int i = 0; i < L; ++i)
        if (!std::isfinite(fp4_c[i]) || fp4_c[i] != 0.0f) finite_zero_ok = false;
    for (float v : fp4_c) if (!std::isfinite(v)) finite_zero_ok = false;
    for (float v : fp4_u) if (!std::isfinite(v)) finite_zero_ok = false;
    const double cos_c = cos_sim(fp4_c, ref_c);
    const double cos_u = cos_sim(fp4_u, ref_u);
    double diff_cu = 0;
    for (size_t i = 0; i < fp4_c.size(); ++i) diff_cu = std::max(diff_cu, std::fabs((double) fp4_c[i] - fp4_u[i]));
    const bool ok_c = finite_zero_ok && cos_c > 0.998;
    const bool ok_u = finite_zero_ok && cos_u > 0.998;
    const bool ok_clamp = diff_cu > 1e-2;
    std::printf("%-30s cos=%.6f  %s\n", "fp4 2term 1536x1536 clamped", cos_c, ok_c ? "ok" : "FAIL");
    std::printf("%-30s cos=%.6f  %s\n", "fp4 2term 1536x1536 unclamped", cos_u, ok_u ? "ok" : "FAIL");
    std::printf("%-30s max|c-u|=%.3e  %s\n", "fp4 2term swiglu_limit active", diff_cu, ok_clamp ? "ok" : "FAIL");
    failures += (!ok_c) + (!ok_u) + (!ok_clamp);

    cudaFree(dw); cudaFree(dx); cudaFree(drw); cudaFree(dids); cudaFree(d_blobs);
    cudaFree(a4x); cudaFree(a4h); cudaFree(h16); cudaFree(sort_scr);
    cudaFree(gsx); cudaFree(gsh); cudaFree(out_fp4);
    cudaFree(bounds); cudaFree(tile_off); cudaFree(blk_off);
    cudaFree(tok); cudaFree(dst); cudaFree(exp_arr);
    cudaFree(xq1); cudaFree(xq2); cudaFree(gu); cudaFree(dm_ref); cudaFree(out_ref);
    cudaFree(ident); cudaFree(pair_map); cudaFree(d_gu_ptrs); cudaFree(d_dn_ptrs);
    cudaStreamDestroy(st);
}

void test_fused_q8_planes() {
    namespace q8 = basalt::prefill::q8;
    const int R = 131, R_sub = 17, M = 128;
    auto check_case = [&](const char* label, bool swiglu, int C) {
        const std::vector<float> hg = randn((size_t) R * C, 1.5f);
        const std::vector<float> hx = randn((size_t) R * C, 1.5f);
        const Q8 w = make_q8(M, C);
        float *dg = dev(hg), *dx = dev(hx), *dtmp = devf((size_t) R * C);
        float *dy_f = devf((size_t) R * M), *dy_r = devf((size_t) R * M), *dy_sub = devf((size_t) R_sub * M);
        void *act_f = nullptr, *act_r = nullptr, *act_sub = nullptr, *dw_raw = nullptr, *dw_pl = nullptr;
        uint16_t* dsc = nullptr;
        const size_t act_b = q8::act_bytes(R, C), act_sub_b = q8::act_bytes(R_sub, C);
        cudaMalloc(&act_f, act_b);
        cudaMalloc(&act_r, act_b);
        cudaMalloc(&act_sub, act_sub_b);
        cudaMalloc(&dw_raw, w.bytes.size());
        cudaMalloc(&dw_pl, w.bytes.size());
        cudaMalloc(&dsc, q8::scale_plane_bytes(M, C));
        basalt::core::device_copy(dw_raw, w.bytes.data(), w.bytes.size(), cudaMemcpyHostToDevice);
        bk::wgemm::q8_planes(dw_raw, M, C, dw_pl, nullptr);
        q8::transpose_scales(reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(dw_pl) + (size_t) M * C), M, C, dsc, nullptr);
        cudaMemset(act_f, 0, act_b);
        cudaMemset(act_r, 0, act_b);
        cudaMemset(act_sub, 0, act_sub_b);
        if (swiglu) {
            swiglu_q8_planes(dg, dx, R, C, act_f, nullptr);
            swiglu_q8_planes(dg, dx, R_sub, C, act_sub, nullptr);
            bk::swiglu_scaled(dg, dx, nullptr, nullptr, dtmp, R, C, C, nullptr);
        } else {
            mul_sigmoid_q8_planes(dg, dx, R, C, act_f, nullptr);
            mul_sigmoid_q8_planes(dg, dx, R_sub, C, act_sub, nullptr);
            basalt::core::device_copy(dtmp, dx, (size_t) R * C * 4, cudaMemcpyDeviceToDevice);
            mul_sigmoid(dg, dtmp, R * C, nullptr);
        }
        q8::quantize(dtmp, R, C, C, act_r, nullptr);
        q8::gemm(static_cast<const int8_t*>(dw_pl), dsc, M, C, act_f, R, dy_f, M, q8::Epilogue::Store, nullptr);
        q8::gemm(static_cast<const int8_t*>(dw_pl), dsc, M, C, act_r, R, dy_r, M, q8::Epilogue::Store, nullptr);
        q8::gemm(static_cast<const int8_t*>(dw_pl), dsc, M, C, act_sub, R_sub, dy_sub, M, q8::Epilogue::Store, nullptr);
        cudaDeviceSynchronize();
        const std::vector<uint8_t> af = host(static_cast<const uint8_t*>(act_f), act_b);
        const std::vector<uint8_t> ar = host(static_cast<const uint8_t*>(act_r), act_b);
        const std::vector<float> yf = host(dy_f, (size_t) R * M);
        const std::vector<float> yr = host(dy_r, (size_t) R * M);
        const std::vector<float> ys = host(dy_sub, (size_t) R_sub * M);
        const bool bit_eq = (af == ar) && (yf == yr);
        const bool row_inv = std::equal(ys.begin(), ys.end(), yf.begin());
        double max_abs = 0.0, max_ref = 0.0;
        for (int r = 0; r < R_sub; ++r) {
            std::vector<double> gated((size_t) C);
            for (int c = 0; c < C; ++c) {
                const double g = hg[(size_t) r * C + c], x = hx[(size_t) r * C + c];
                gated[(size_t) c] = swiglu ? (g / (1.0 + std::exp(-g))) * x : x / (1.0 + std::exp(-g));
            }
            for (int m = 0; m < M; ++m) {
                double acc = 0.0;
                for (int c = 0; c < C; ++c) acc += (double) w.vals[(size_t) m * C + c] * gated[(size_t) c];
                max_abs = std::max(max_abs, std::fabs((double) yf[(size_t) r * M + m] - acc));
                max_ref = std::max(max_ref, std::fabs(acc));
            }
        }
        const double max_rel = max_ref > 0.0 ? max_abs / max_ref : 0.0;
        const bool ok = bit_eq && row_inv && max_rel < 1e-2;
        std::printf("%-30s C=%-5d bitwise=%s row_inv=%s fp64_abs=%.3e fp64_rel=%.3e  %s\n",
                    label, C, bit_eq ? "exact" : "DIFF", row_inv ? "exact" : "DIFF",
                    max_abs, max_rel, ok ? "ok" : "FAIL");
        failures += !ok;
        cudaFree(dg); cudaFree(dx); cudaFree(dtmp); cudaFree(dy_f); cudaFree(dy_r); cudaFree(dy_sub);
        cudaFree(act_f); cudaFree(act_r); cudaFree(act_sub); cudaFree(dw_raw); cudaFree(dw_pl); cudaFree(dsc);
    };
    check_case("mul_sigmoid_q8_planes", false, 16384);
    check_case("swiglu_q8_planes", true, 1536);

    auto bench_fused = [&](const char* label, bool swiglu, int rows, int cols) {
        const std::vector<float> hg = randn((size_t) rows * cols, 1.0f);
        const std::vector<float> hx = randn((size_t) rows * cols, 1.0f);
        float *dg = dev(hg), *dx = dev(hx);
        void* act = nullptr;
        const size_t act_b = q8::act_bytes(rows, cols);
        cudaMalloc(&act, act_b);
        cudaStream_t st = nullptr;
        cudaStreamCreate(&st);
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0); cudaEventCreate(&t1);
        const int iters = 40;
        for (int i = 0; i < 5; ++i) {
            if (swiglu) swiglu_q8_planes(dg, dx, rows, cols, act, st);
            else mul_sigmoid_q8_planes(dg, dx, rows, cols, act, st);
        }
        cudaStreamSynchronize(st);
        cudaEventRecord(t0, st);
        for (int i = 0; i < iters; ++i) {
            if (swiglu) swiglu_q8_planes(dg, dx, rows, cols, act, st);
            else mul_sigmoid_q8_planes(dg, dx, rows, cols, act, st);
        }
        cudaEventRecord(t1, st);
        cudaEventSynchronize(t1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, t0, t1);
        const double us = (double) ms * 1e3 / iters;
        const double bytes = 2.0 * (double) rows * cols * 4.0 + (double) rows * cols + (double) rows * (cols / 32) * 4.0;
        std::printf("bench: %-22s %dx%d: %.1f us (%.1f GB/s)\n", label, rows, cols, us, bytes / (us * 1e3));
        cudaEventDestroy(t0); cudaEventDestroy(t1); cudaStreamDestroy(st);
        cudaFree(dg); cudaFree(dx); cudaFree(act);
    };
    bench_fused("mul_sigmoid_q8_planes", false, 2048, 16384);
    bench_fused("swiglu_q8_planes", true, 2048, 1536);
}

void test_stq_prompt_helpers() {
    std::mt19937 grng(2026);
    std::uniform_real_distribution<float> ud(-8.0f, 8.0f);
    // 1. gather_f32_to_f16: bit-exact against __float2half_rn
    {
        const int T = 17, R = 29, N = 1536;
        std::vector<float> hx((size_t) T * N);
        for (float& v : hx) v = ud(grng);
        std::vector<int32_t> htok((size_t) R);
        for (int i = 0; i < R; ++i) htok[(size_t) i] = (int32_t) (grng() % (unsigned) T);
        float* dx = dev(hx);
        int32_t* dtok = dev(htok);
        uint16_t* ddst = nullptr;
        cudaMalloc(&ddst, (size_t) R * N * sizeof(uint16_t));
        gather_f32_to_f16(dx, dtok, ddst, R, N, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> hgot = host(ddst, (size_t) R * N);
        int bad = 0;
        for (int r = 0; r < R; ++r) {
            const int src = htok[(size_t) r];
            for (int c = 0; c < N; ++c) {
                const uint16_t want = __half_as_ushort(__float2half_rn(hx[(size_t) src * N + c]));
                if (hgot[(size_t) r * N + c] != want) ++bad;
            }
        }
        std::printf("%-30s bad %d  %s\n", "gather_f32_to_f16", bad, bad == 0 ? "ok" : "FAIL");
        failures += (bad != 0);
        cudaFree(dx);
        cudaFree(dtok);
        cudaFree(ddst);
    }
    // 2. swiglu_interleaved_clamped_f16: clamped (Hy4 limit = 10.0) and unclamped (limit = 0.0) vs fp64
    for (float limit : {10.0f, 0.0f}) {
        const int R = 19, F = 1536;
        std::vector<float> hgu((size_t) R * 2 * F);
        for (float& v : hgu) v = ud(grng) * 3.0f;   // spans [-24, 24] so limit=10.0 triggers on both gate and up
        float* dgu = dev(hgu);
        uint16_t* dh = nullptr;
        cudaMalloc(&dh, (size_t) R * F * sizeof(uint16_t));
        swiglu_interleaved_clamped_f16(dgu, dh, R, F, limit, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> hgot = host(dh, (size_t) R * F);
        std::vector<float> got_f((size_t) R * F);
        std::vector<double> ref_d((size_t) R * F);
        for (size_t i = 0; i < got_f.size(); ++i) {
            got_f[i] = __half2float(__ushort_as_half(hgot[i]));
            double g = hgu[2 * i], u = hgu[2 * i + 1];
            if (limit > 0.0f) {
                g = std::min(g, (double) limit);
                u = std::min(std::max(u, -(double) limit), (double) limit);
            }
            ref_d[i] = g * sig(g) * u;
        }
        report(limit > 0.0f ? "swiglu_interleaved_clamped" : "swiglu_interleaved_unclamped", got_f, ref_d, 1e-3);
        cudaFree(dgu);
        cudaFree(dh);
    }
    // 3. f32_to_f16: bit-exact against __float2half_rn, on the vec4 fast path and the scalar tail
    for (int64_t total : {(int64_t) 64, (int64_t) 17}) {
        std::vector<float> hx((size_t) total);
        for (float& v : hx) v = ud(grng);
        float* dx = dev(hx);
        uint16_t* ddst = nullptr;
        cudaMalloc(&ddst, (size_t) total * sizeof(uint16_t));
        f32_to_f16(dx, ddst, total, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> hgot = host(ddst, (size_t) total);
        int bad = 0;
        for (int64_t i = 0; i < total; ++i)
            if (hgot[(size_t) i] != __half_as_ushort(__float2half_rn(hx[(size_t) i]))) ++bad;
        std::printf("%-30s bad %d  %s\n", (total % 4) == 0 ? "f32_to_f16 vec4" : "f32_to_f16 scalar", bad,
                    bad == 0 ? "ok" : "FAIL");
        failures += (bad != 0);
        cudaFree(dx);
        cudaFree(ddst);
    }
    // 4. gather_f16_to_f16: bit-exact against the source rows, on the vec8 fast path and the scalar path
    for (int N : {1536, 1535}) {
        const int T = 17, R = 29;
        std::vector<uint16_t> hx((size_t) T * N);
        for (uint16_t& v : hx) v = __half_as_ushort(__float2half_rn(ud(grng)));
        std::vector<int32_t> htok((size_t) R);
        for (int i = 0; i < R; ++i) htok[(size_t) i] = (int32_t) (grng() % (unsigned) T);
        uint16_t* dx = dev(hx);
        int32_t* dtok = dev(htok);
        uint16_t* ddst = nullptr;
        cudaMalloc(&ddst, (size_t) R * N * sizeof(uint16_t));
        gather_f16_to_f16(dx, dtok, ddst, R, N, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> hgot = host(ddst, (size_t) R * N);
        int bad = 0;
        for (int r = 0; r < R; ++r) {
            const int src = htok[(size_t) r];
            for (int c = 0; c < N; ++c)
                if (hgot[(size_t) r * N + c] != hx[(size_t) src * N + c]) ++bad;
        }
        std::printf("%-30s bad %d  %s\n", (N % 8) == 0 ? "gather_f16_to_f16 vec8" : "gather_f16_to_f16 scalar", bad,
                    bad == 0 ? "ok" : "FAIL");
        failures += (bad != 0);
        cudaFree(dx);
        cudaFree(dtok);
        cudaFree(ddst);
    }
    // 5. weighted_sum_tokens_mixed: bit-exact vs weighted_sum_tokens on FP16-widened peer rows, fp64 ref, and T invariance
    {
        const int T = 13, K = 16, N = 3072, R = T * K;
        std::vector<float> hrows = randn((size_t) R * N, 1.0f);
        std::vector<float> hw = randn((size_t) T * K, 0.25f);
        std::vector<int32_t> hmap((size_t) R);
        for (int i = 0; i < R; ++i) hmap[(size_t) i] = i;
        std::shuffle(hmap.begin(), hmap.end(), grng);
        for (int peer_start : {R, R / 2, 0}) {
            const int n_peer = R - peer_start;
            std::vector<uint16_t> hpeer((size_t) std::max(n_peer, 1) * N, 0);
            std::vector<float> hwide = hrows;
            for (int r = 0; r < n_peer; ++r) {
                for (int c = 0; c < N; ++c) {
                    const uint16_t h = __half_as_ushort(__float2half_rn(hrows[(size_t) (peer_start + r) * N + c]));
                    hpeer[(size_t) r * N + c] = h;
                    hwide[(size_t) (peer_start + r) * N + c] = __half2float(__ushort_as_half(h));
                }
            }
            float *drows = dev(hrows), *dwide = dev(hwide), *dw = dev(hw);
            float *dout_mix = devf((size_t) T * N), *dout_ref = devf((size_t) T * N), *dout_one = devf((size_t) N);
            uint16_t* dpeer = dev(hpeer);
            int32_t* dmap = dev(hmap);
            weighted_sum_tokens_mixed(drows, dpeer, peer_start, dmap, dw, T, K, N, dout_mix, nullptr);
            weighted_sum_tokens(dwide, dmap, dw, T, K, N, dout_ref, nullptr);
            weighted_sum_tokens_mixed(drows, dpeer, peer_start, dmap + 5 * K, dw + 5 * K, 1, K, N, dout_one, nullptr);
            const std::vector<float> hmix = host(dout_mix, (size_t) T * N);
            const std::vector<float> href = host(dout_ref, (size_t) T * N);
            const std::vector<float> hone = host(dout_one, (size_t) N);
            const bool bit_same = std::memcmp(hmix.data(), href.data(), hmix.size() * 4) == 0;
            const bool tok_same = std::memcmp(hone.data(), hmix.data() + (size_t) 5 * N, (size_t) N * 4) == 0;
            std::vector<double> ref_d((size_t) T * N, 0.0);
            for (int t = 0; t < T; ++t)
                for (int k = 0; k < K; ++k) {
                    const int r = hmap[(size_t) t * K + k];
                    const double wk = (double) hw[(size_t) t * K + k];
                    for (int c = 0; c < N; ++c) ref_d[(size_t) t * N + c] += wk * (double) hwide[(size_t) r * N + c];
                }
            const char* tag = peer_start == R ? "wsum_mixed (all f32)"
                                              : (peer_start == 0 ? "wsum_mixed (all f16)" : "wsum_mixed (50/50)");
            report(tag, hmix, ref_d, 1e-5);
            std::printf("%-30s bitwise_vs_wsum=%s  T_inv=%s\n", tag, bit_same ? "ok" : "FAIL",
                        tok_same ? "ok" : "FAIL");
            failures += (!bit_same || !tok_same);
            cudaFree(drows); cudaFree(dwide); cudaFree(dw);
            cudaFree(dout_mix); cudaFree(dout_ref); cudaFree(dout_one);
            cudaFree(dpeer); cudaFree(dmap);
        }
    }
    // Microbench the STQ prompt helpers at Hy4-flash prompt geometry.
    {
        const int R = 2048, N = 1536, iters = 40;
        const std::vector<float> hx_f = randn((size_t) R * N, 1.0f);
        const std::vector<float> hgu = randn((size_t) R * 2 * N, 3.0f);
        std::vector<uint16_t> hx_h((size_t) R * N);
        for (size_t i = 0; i < hx_h.size(); ++i) hx_h[i] = __half_as_ushort(__float2half_rn(hx_f[i]));
        std::vector<int32_t> htok((size_t) R);
        for (int i = 0; i < R; ++i) htok[(size_t) i] = (i * 131) % R;
        float *dx_f = dev(hx_f), *dgu = dev(hgu);
        uint16_t *dx_h = dev(hx_h), *ddst = nullptr;
        int32_t* dtok = dev(htok);
        cudaMalloc(&ddst, (size_t) R * N * sizeof(uint16_t));
        cudaStream_t st = nullptr;
        cudaStreamCreate(&st);
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0); cudaEventCreate(&t1);
        auto run_bench = [&](const char* label, double bytes, auto fn) {
            for (int i = 0; i < 5; ++i) fn();
            cudaStreamSynchronize(st);
            cudaEventRecord(t0, st);
            for (int i = 0; i < iters; ++i) fn();
            cudaEventRecord(t1, st);
            cudaEventSynchronize(t1);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, t0, t1);
            const double us = (double) ms * 1e3 / iters;
            std::printf("bench: %-30s %dx%d: %.1f us (%.1f GB/s)\n", label, R, N, us, bytes / (us * 1e3));
        };
        run_bench("f32_to_f16", (double) R * N * 6.0, [&] { f32_to_f16(dx_f, ddst, (int64_t) R * N, st); });
        run_bench("gather_f32_to_f16", (double) R * N * 6.0 + (double) R * 4.0,
                  [&] { gather_f32_to_f16(dx_f, dtok, ddst, R, N, st); });
        run_bench("gather_f16_to_f16", (double) R * N * 4.0 + (double) R * 4.0,
                  [&] { gather_f16_to_f16(dx_h, dtok, ddst, R, N, st); });
        run_bench("swiglu_interleaved_clamped_f16", (double) R * N * 10.0,
                  [&] { swiglu_interleaved_clamped_f16(dgu, ddst, R, N, 10.0f, st); });
        // wsum_tokens vs wsum_tokens_mixed (50% FP16 peer rows) at n_tok=1024, K=16, n_embd=3072
        {
            const int T = 1024, K = 16, E = 3072, P = T * K, ps = P / 2;
            std::vector<int32_t> hmap((size_t) P);
            for (int i = 0; i < P; ++i) hmap[(size_t) i] = i;
            std::vector<float> hw((size_t) P, 0.0625f);
            float *drows = devf((size_t) P * E), *dw = dev(hw), *dout = devf((size_t) T * E);
            uint16_t* dpeer = nullptr;
            cudaMalloc(&dpeer, (size_t) (P - ps) * E * sizeof(uint16_t));
            cudaMemset(drows, 0, (size_t) P * E * 4);
            cudaMemset(dpeer, 0, (size_t) (P - ps) * E * 2);
            int32_t* dmap = dev(hmap);
            auto run_wsum = [&](const char* label, double bytes, auto fn) {
                for (int i = 0; i < 5; ++i) fn();
                cudaStreamSynchronize(st);
                cudaEventRecord(t0, st);
                for (int i = 0; i < iters; ++i) fn();
                cudaEventRecord(t1, st);
                cudaEventSynchronize(t1);
                float ms = 0.f;
                cudaEventElapsedTime(&ms, t0, t1);
                const double us = (double) ms * 1e3 / iters;
                std::printf("bench: %-30s %dx%dx%d: %.1f us (%.1f GB/s)\n", label, T, K, E, us, bytes / (us * 1e3));
            };
            const double meta = (double) P * 8.0 + (double) T * E * 4.0;
            run_wsum("weighted_sum_tokens (f32)", (double) P * E * 4.0 + meta,
                     [&] { weighted_sum_tokens(drows, dmap, dw, T, K, E, dout, st); });
            run_wsum("weighted_sum_tokens_mixed", (double) ps * E * 4.0 + (double) (P - ps) * E * 2.0 + meta,
                     [&] { weighted_sum_tokens_mixed(drows, dpeer, ps, dmap, dw, T, K, E, dout, st); });
            cudaFree(drows); cudaFree(dw); cudaFree(dout); cudaFree(dpeer); cudaFree(dmap);
        }
        cudaEventDestroy(t0); cudaEventDestroy(t1); cudaStreamDestroy(st);
        cudaFree(dx_f); cudaFree(dgu); cudaFree(dx_h); cudaFree(ddst); cudaFree(dtok);
    }
}

}  // namespace hy4flash_kernels_parity_detail
