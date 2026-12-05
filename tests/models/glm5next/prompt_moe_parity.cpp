// tests/models/glm5next/prompt_moe_parity.cpp - GLM-5.3-Flash prompt MoE parity & microbench at real geometry
// (hidden 4096, FF 2048, SwiGLU clamp 10): verifies chunk-level q8_1 quantize + gather_q8, zero-copy VRAM w_ptrs,
// and fused swiglu_clamped_quantize (with and without NVFP4 scale tails) against the strided unfused baseline and a
// double-precision CPU reference. Pass --bench for timing comparisons.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace mmq = basalt::prefill::mmq;
namespace kg = basalt::kernels;

namespace {

constexpr int kE = 4096;
constexpr int kF = 2048;
constexpr float kClamp = 10.0f;

int g_fail = 0;

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA FAIL (%s): %s\n", what, cudaGetErrorString(e));
    ++g_fail;
    return false;
}

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count = 0) { alloc(count); }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    bool alloc(size_t count) {
        if (p) cudaFree(p);
        p = nullptr;
        n = count;
        return count == 0 || ck(cudaMalloc((void**) &p, count * sizeof(T)), "cudaMalloc");
    }
    bool upload(const T* h, size_t count) {
        return count == 0 || ck(cudaMemcpy(p, h, count * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    bool download(T* h, size_t count) const {
        return count == 0 || ck(cudaMemcpy(h, p, count * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    }
};

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

std::vector<uint8_t> quant_rows(int type, int64_t rows, int64_t cols, float sd, std::mt19937& rng) {
    const size_t rb = ggml_row_size((ggml_type) type, cols);
    std::vector<uint8_t> w((size_t) rows * rb);
    const auto* tr = ggml_get_type_traits((ggml_type) type);
    if (tr && tr->from_float_ref) {
        std::vector<float> x((size_t) cols);
        std::normal_distribution<float> nd(0.f, sd);
        for (int64_t r = 0; r < rows; ++r) {
            for (float& v : x) v = nd(rng);
            tr->from_float_ref(x.data(), w.data() + (size_t) r * rb, cols);
        }
        return w;
    }
    // Types without from_float_ref (e.g. IQ2_XXS / IQ3_XXS): fill deterministic bytes and set finite fp16 block scales
    // at byte 0 of each 256-value superblock so dequantized values stay well-conditioned and finite.
    const size_t bs = ggml_type_size((ggml_type) type);
    const size_t nblk = w.size() / bs;
    for (uint8_t& b : w) b = (uint8_t) (rng() & 0xffu);
    for (size_t b = 0; b < nblk; ++b) {
        const uint16_t h = sane_half(rng);
        std::memcpy(w.data() + b * bs, &h, 2);
    }
    return w;
}

std::vector<float> dequant_rows(int type, const uint8_t* w, int64_t rows, int64_t cols, float scale) {
    const size_t rb = ggml_row_size((ggml_type) type, cols);
    std::vector<float> o((size_t) rows * cols);
    const auto* tr = ggml_get_type_traits((ggml_type) type);
    for (int64_t r = 0; r < rows; ++r) tr->to_float(w + (size_t) r * rb, o.data() + (size_t) r * cols, cols);
    for (float& v : o) v *= scale;
    return o;
}

size_t align_stride(int gu_type, int d_type, size_t blob_bytes) {
    uint64_t unit = 16;
    unit = std::lcm<uint64_t>(unit, ggml_type_size((ggml_type) gu_type));
    unit = std::lcm<uint64_t>(unit, ggml_type_size((ggml_type) d_type));
    return (size_t) ((blob_bytes + unit - 1) / unit * unit);
}

void test_quant_pair(const char* name, int gu_type, int d_type, cudaStream_t st) {
    std::mt19937 rng(gu_type * 131 + d_type * 17 + 7);
    const kg::NativeExpertLayout L = kg::native_expert_layout(gu_type, d_type, kE, kF, kClamp);
    const size_t stride = align_stride(gu_type, d_type, L.bytes);
    const size_t past = std::max<size_t>(16, std::max(mmq::read_past_bytes(gu_type, kE), mmq::read_past_bytes(d_type, kF)));
    expect(mmq::read_past_bytes(gu_type, kE) == 0 && mmq::read_past_bytes(d_type, kF) == 0,
           "real GLM-5.3-Flash geometry has zero read_past_bytes");

    constexpr int NB = 6;   // expert 2 deliberately gets 0 rows
    constexpr int T = 16;
    const int32_t h_bounds[NB + 1] = {0, 5, 9, 9, 14, 18, 22};
    const int rows = h_bounds[NB];
    const int max_rows = 5;
    std::vector<int32_t> h_tok(rows);
    for (int i = 0; i < rows; ++i) h_tok[i] = (i * 7 + 3) % T;

    std::vector<float> h_x((size_t) T * kE);
    std::normal_distribution<float> xd(0.f, 0.4f);
    for (float& v : h_x) v = xd(rng);

    // Build NB experts and place them in both a contiguous strided buffer (baseline) and scattered individual
    // device allocations (zero-copy VRAM experts).
    std::vector<uint8_t> h_blobs(NB * stride + past, 0);
    std::vector<std::unique_ptr<DevBuf<uint8_t>>> scattered;
    std::vector<const void*> h_w_gu(NB), h_w_d(NB);
    std::vector<std::vector<float>> ref_wg(NB), ref_wu(NB), ref_wd(NB);
    const bool nvfp4 = gu_type == GGML_TYPE_NVFP4;
    std::uniform_real_distribution<float> ts(0.85f, 1.45f);

    for (int q = 0; q < NB; ++q) {
        auto g = quant_rows(gu_type, kF, kE, 0.08f, rng);
        auto u = quant_rows(gu_type, kF, kE, 0.08f, rng);
        auto d = quant_rows(d_type, kE, kF, 0.08f, rng);
        std::vector<uint8_t> blob;
        blob.reserve(L.bytes);
        blob.insert(blob.end(), g.begin(), g.end());
        blob.insert(blob.end(), u.begin(), u.end());
        blob.insert(blob.end(), d.begin(), d.end());
        float t4[4] = {1.f, 1.f, 1.f, 0.f};
        if (nvfp4) {
            t4[0] = ts(rng);
            t4[1] = ts(rng);
            t4[2] = 0.05f * ts(rng);
            blob.insert(blob.end(), (const uint8_t*) t4, (const uint8_t*) t4 + kg::cpu::kNvfp4Tail);
            ref_wg[q] = dequant_rows(gu_type, g.data(), kF, kE, t4[0]);
            ref_wu[q] = dequant_rows(gu_type, u.data(), kF, kE, t4[1]);
            ref_wd[q] = dequant_rows(d_type, d.data(), kE, kF, t4[2]);
        }
        expect(blob.size() == L.bytes, "synthetic expert blob matches NativeExpertLayout::bytes");
        std::memcpy(h_blobs.data() + (size_t) q * stride, blob.data(), L.bytes);
        auto db = std::make_unique<DevBuf<uint8_t>>(L.bytes);
        db->upload(blob.data(), L.bytes);
        h_w_gu[q] = db->p;
        h_w_d[q] = db->p + L.down_off;
        scattered.push_back(std::move(db));
    }

    DevBuf<uint8_t> d_blobs(h_blobs.size());
    d_blobs.upload(h_blobs.data(), h_blobs.size());
    DevBuf<const void*> d_w_gu(NB), d_w_d(NB);
    d_w_gu.upload(h_w_gu.data(), NB);
    d_w_d.upload(h_w_d.data(), NB);
    DevBuf<float> d_x(h_x.size()), d_gu_ref((size_t) rows * 2 * kF), d_gu_opt((size_t) rows * 2 * kF);
    DevBuf<float> d_h((size_t) rows * kF), d_out_ref((size_t) rows * kE), d_out_opt((size_t) rows * kE);
    d_x.upload(h_x.data(), h_x.size());
    DevBuf<int32_t> d_bounds(NB + 1), d_tok(rows), d_ident(rows + 256);
    d_bounds.upload(h_bounds, NB + 1);
    d_tok.upload(h_tok.data(), rows);
    mmq::iota(d_ident.p, rows + 256, st);

    const size_t q1_bytes = mmq::q8_bytes(rows, kE);
    const size_t q1_tok_bytes = mmq::q8_bytes(T, kE);
    const size_t q2_bytes = mmq::q8_bytes(rows, kF);
    const size_t q1_active = q1_bytes - mmq::q8_bytes(0, kE);
    DevBuf<uint8_t> d_xq_tok(q1_tok_bytes), d_xq1_ref(q1_bytes), d_xq1_opt(q1_bytes);
    DevBuf<uint8_t> d_xq2_ref(q2_bytes), d_xq2_opt(q2_bytes);

    mmq::Context ctx;

    // 1. Check chunk-level quantize + gather_q8 is bitwise equal to per-launch quantize(x, tok).
    mmq::quantize(d_x.p, d_tok.p, d_xq1_ref.p, gu_type, kE, kE, rows, st);
    mmq::quantize(d_x.p, nullptr, d_xq_tok.p, gu_type, kE, kE, T, st);
    mmq::gather_q8(d_xq_tok.p, T, d_tok.p, d_xq1_opt.p, rows, kE, st);
    std::vector<uint8_t> hq_ref(q1_active), hq_opt(q1_active);
    ck(cudaStreamSynchronize(st), "sync q8");
    d_xq1_ref.download(hq_ref.data(), q1_active);
    d_xq1_opt.download(hq_opt.data(), q1_active);
    const bool q8_bitexact = std::memcmp(hq_ref.data(), hq_opt.data(), q1_active) == 0;
    expect(q8_bitexact, "gather_q8(xq_tok) matches per-launch mmq::quantize bitwise");

    // 2. Optimized path: zero-copy w_ptrs + gather_q8 + fused swiglu_clamped_quantize.
    mmq::Product p_opt;
    p_opt.w_ptrs = d_w_gu.p;
    p_opt.type = gu_type;
    p_opt.w_rows = 2 * kF;
    p_opt.w_cols = kE;
    p_opt.expert_bytes = stride;
    p_opt.n = NB;
    p_opt.xq = d_xq1_opt.p;
    p_opt.bounds = d_bounds.p;
    p_opt.ids = d_ident.p;
    p_opt.total_rows = rows;
    p_opt.max_rows = max_rows;
    p_opt.dst = d_gu_opt.p;
    p_opt.ld_dst = 2 * kF;
    ctx.run(p_opt, st);

    mmq::ClampedTails tails;
    if (nvfp4) {
        tails.ptrs = reinterpret_cast<const uint8_t* const*>(d_w_gu.p);
        tails.tail_off = L.bytes - kg::cpu::kNvfp4Tail;
        tails.bounds = d_bounds.p;
        tails.n = NB;
    }
    mmq::swiglu_clamped_quantize(d_gu_opt.p, nullptr, d_xq2_opt.p, d_type, rows, kF, kClamp, st,
                                 nvfp4 ? &tails : nullptr);

    mmq::Product d_opt;
    d_opt.w_ptrs = d_w_d.p;
    d_opt.type = d_type;
    d_opt.w_rows = kE;
    d_opt.w_cols = kF;
    d_opt.expert_bytes = stride;
    d_opt.n = NB;
    d_opt.xq = d_xq2_opt.p;
    d_opt.bounds = d_bounds.p;
    d_opt.ids = d_ident.p;
    d_opt.total_rows = rows;
    d_opt.max_rows = max_rows;
    d_opt.dst = d_out_opt.p;
    d_opt.ld_dst = kE;
    ctx.run(d_opt, st);

    std::vector<float> h_out_opt((size_t) rows * kE);
    ck(cudaStreamSynchronize(st), "sync opt");
    d_out_opt.download(h_out_opt.data(), h_out_opt.size());

    if (!nvfp4) {
        // 3a. Non-NVFP4: compare directly against strided unfused baseline (blobs + swiglu_clamped + quantize).
        mmq::Product p_ref = p_opt;
        p_ref.w = d_blobs.p;
        p_ref.w_ptrs = nullptr;
        p_ref.xq = d_xq1_ref.p;
        p_ref.dst = d_gu_ref.p;
        ctx.run(p_ref, st);
        kg::swiglu_clamped(d_gu_ref.p, d_gu_ref.p + kF, kClamp, d_h.p, rows, kF, 2 * kF, st);
        mmq::quantize(d_h.p, nullptr, d_xq2_ref.p, d_type, kF, kF, rows, st);
        mmq::Product d_ref = d_opt;
        d_ref.w = d_blobs.p + L.down_off;
        d_ref.w_ptrs = nullptr;
        d_ref.xq = d_xq2_ref.p;
        d_ref.dst = d_out_ref.p;
        ctx.run(d_ref, st);

        std::vector<float> h_out_ref((size_t) rows * kE);
        ck(cudaStreamSynchronize(st), "sync ref");
        d_out_ref.download(h_out_ref.data(), h_out_ref.size());

        double num = 0.0, den = 0.0, max_abs = 0.0;
        long long diff_bits = 0;
        for (size_t i = 0; i < h_out_opt.size(); ++i) {
            expect(std::isfinite(h_out_opt[i]), "optimized output is finite");
            const double diff = (double) h_out_opt[i] - (double) h_out_ref[i];
            num += diff * diff;
            den += (double) h_out_ref[i] * (double) h_out_ref[i];
            max_abs = std::max(max_abs, std::fabs(diff));
            diff_bits += std::memcmp(&h_out_opt[i], &h_out_ref[i], 4) != 0;
        }
        const double rms_rel = std::sqrt(num / std::max(den, 1e-30));
        std::printf("%-16s: q8_bitexact=%s rms_rel=%.3e max_abs=%.3e diff_bits=%lld/%zu\n", name,
                    q8_bitexact ? "yes" : "NO", rms_rel, max_abs, diff_bits, h_out_opt.size());
        expect(rms_rel < 1e-4, "zero-copy + fused chain matches strided unfused baseline");
    } else {
        // 3b. NVFP4: verify against double-precision CPU reference with non-trivial scale tails, and also verify
        // zero-copy w_ptrs matches strided blobs bitwise.
        mmq::Product p_str = p_opt;
        p_str.w = d_blobs.p;
        p_str.w_ptrs = nullptr;
        p_str.dst = d_gu_ref.p;
        ctx.run(p_str, st);
        mmq::ClampedTails t_str;
        t_str.blobs = d_blobs.p;
        t_str.stride = stride;
        t_str.tail_off = L.bytes - kg::cpu::kNvfp4Tail;
        t_str.bounds = d_bounds.p;
        t_str.n = NB;
        mmq::swiglu_clamped_quantize(d_gu_ref.p, nullptr, d_xq2_ref.p, d_type, rows, kF, kClamp, st, &t_str);
        mmq::Product d_str = d_opt;
        d_str.w = d_blobs.p + L.down_off;
        d_str.w_ptrs = nullptr;
        d_str.xq = d_xq2_ref.p;
        d_str.dst = d_out_ref.p;
        ctx.run(d_str, st);

        std::vector<float> h_out_str((size_t) rows * kE);
        ck(cudaStreamSynchronize(st), "sync nvfp4 strided");
        d_out_ref.download(h_out_str.data(), h_out_str.size());
        const bool ptr_bitexact = std::memcmp(h_out_opt.data(), h_out_str.data(), h_out_opt.size() * 4) == 0;
        expect(ptr_bitexact, "NVFP4 zero-copy w_ptrs matches strided blobs bitwise");

        // Double-precision reference on first row of each non-empty expert.
        double num = 0.0, den = 0.0;
        for (int q = 0; q < NB; ++q) {
            if (h_bounds[q] == h_bounds[q + 1]) continue;
            const int r = h_bounds[q];
            const float* x = h_x.data() + (size_t) h_tok[r] * kE;
            std::vector<double> h(kF);
            for (int f = 0; f < kF; ++f) {
                double gv = 0.0, uv = 0.0;
                for (int k = 0; k < kE; ++k) {
                    gv += (double) ref_wg[q][(size_t) f * kE + k] * x[k];
                    uv += (double) ref_wu[q][(size_t) f * kE + k] * x[k];
                }
                gv = std::min(gv, (double) kClamp);
                uv = std::max(std::min(uv, (double) kClamp), -(double) kClamp);
                h[f] = gv / (1.0 + std::exp(-gv)) * uv;
            }
            for (int e = 0; e < kE; ++e) {
                double s = 0.0;
                for (int f = 0; f < kF; ++f) s += (double) ref_wd[q][(size_t) e * kF + f] * h[f];
                const double diff = (double) h_out_opt[(size_t) r * kE + e] - s;
                num += diff * diff;
                den += s * s;
            }
        }
        const double rms_rel = std::sqrt(num / std::max(den, 1e-30));
        std::printf("%-16s: q8_bitexact=%s ptr_bitexact=%s cpu_rms_rel=%.3e\n", name, q8_bitexact ? "yes" : "NO",
                    ptr_bitexact ? "yes" : "NO", rms_rel);
        expect(rms_rel < 2e-2, "NVFP4 fused path matches CPU double reference with scale tails");
    }

    // 4. Token-position and batch-width invariance: reversed per-expert row order matches bitwise, and a 1-row
    // launch for one (expert, token) matches the multi-expert batch.
    {
        std::vector<int32_t> rev_tok = h_tok;
        for (int q = 0; q < NB; ++q)
            std::reverse(rev_tok.begin() + h_bounds[q], rev_tok.begin() + h_bounds[q + 1]);
        DevBuf<int32_t> d_rev_tok(rows);
        d_rev_tok.upload(rev_tok.data(), rows);
        DevBuf<uint8_t> d_xq1_rev(q1_bytes), d_xq2_rev(q2_bytes);
        DevBuf<float> d_gu_rev((size_t) rows * 2 * kF), d_out_rev((size_t) rows * kE);
        mmq::gather_q8(d_xq_tok.p, T, d_rev_tok.p, d_xq1_rev.p, rows, kE, st);
        mmq::Product p_rev = p_opt;
        p_rev.xq = d_xq1_rev.p;
        p_rev.dst = d_gu_rev.p;
        ctx.run(p_rev, st);
        mmq::swiglu_clamped_quantize(d_gu_rev.p, nullptr, d_xq2_rev.p, d_type, rows, kF, kClamp, st,
                                     nvfp4 ? &tails : nullptr);
        mmq::Product d_rev = d_opt;
        d_rev.xq = d_xq2_rev.p;
        d_rev.dst = d_out_rev.p;
        ctx.run(d_rev, st);
        std::vector<float> h_out_rev((size_t) rows * kE);
        ck(cudaStreamSynchronize(st), "sync rev");
        d_out_rev.download(h_out_rev.data(), h_out_rev.size());
        bool pos_same = true;
        for (int q = 0; q < NB; ++q) {
            const int n = h_bounds[q + 1] - h_bounds[q];
            for (int k = 0; k < n; ++k) {
                const int r_orig = h_bounds[q] + k;
                const int r_rev = h_bounds[q + 1] - 1 - k;
                if (std::memcmp(&h_out_rev[(size_t) r_rev * kE], &h_out_opt[(size_t) r_orig * kE],
                                (size_t) kE * sizeof(float)) != 0)
                    pos_same = false;
            }
        }
        expect(pos_same, "zero-copy fused chain is bitwise invariant to row position");

        // Width=1 single-expert single-row launch vs batched row 0 (expert 0).
        const int32_t b1[2] = {0, 1};
        const int32_t t1[1] = {h_tok[0]};
        DevBuf<int32_t> db1(2), dt1(1);
        db1.upload(b1, 2);
        dt1.upload(t1, 1);
        DevBuf<uint8_t> d_xq1_1(mmq::q8_bytes(1, kE)), d_xq2_1(mmq::q8_bytes(1, kF));
        DevBuf<float> d_gu_1(2 * kF), d_out_1(kE);
        mmq::gather_q8(d_xq_tok.p, T, dt1.p, d_xq1_1.p, 1, kE, st);
        mmq::Product p1 = p_opt;
        p1.n = 1;
        p1.xq = d_xq1_1.p;
        p1.bounds = db1.p;
        p1.total_rows = 1;
        p1.max_rows = 1;
        p1.dst = d_gu_1.p;
        ctx.run(p1, st);
        mmq::ClampedTails t_one = tails;
        t_one.bounds = db1.p;
        t_one.n = 1;
        mmq::swiglu_clamped_quantize(d_gu_1.p, nullptr, d_xq2_1.p, d_type, 1, kF, kClamp, st,
                                     nvfp4 ? &t_one : nullptr);
        mmq::Product d1 = d_opt;
        d1.n = 1;
        d1.xq = d_xq2_1.p;
        d1.bounds = db1.p;
        d1.total_rows = 1;
        d1.max_rows = 1;
        d1.dst = d_out_1.p;
        ctx.run(d1, st);
        std::vector<float> h_out_1(kE);
        ck(cudaStreamSynchronize(st), "sync width1");
        d_out_1.download(h_out_1.data(), kE);
        double wnum = 0.0, wden = 0.0;
        for (int e = 0; e < kE; ++e) {
            const double df = (double) h_out_1[e] - (double) h_out_opt[e];
            wnum += df * df;
            wden += (double) h_out_opt[e] * (double) h_out_opt[e];
        }
        const double w_rms = std::sqrt(wnum / std::max(wden, 1e-30));
        expect(w_rms < 1e-5, "zero-copy fused chain is invariant to batch width (width=1 vs batch)");
    }
}

void bench_prompt_moe(int gu_type, int d_type, const char* name, cudaStream_t st) {
    const kg::NativeExpertLayout L = kg::native_expert_layout(gu_type, d_type, kE, kF, kClamp);
    const size_t stride = align_stride(gu_type, d_type, L.bytes);
    const size_t past = std::max<size_t>(16, std::max(mmq::read_past_bytes(gu_type, kE), mmq::read_past_bytes(d_type, kF)));
    constexpr int NB = 16;   // kPromptRingLaunch experts per launch
    constexpr int K = 8;

    std::mt19937 rng(42);
    auto g0 = quant_rows(gu_type, kF, kE, 0.08f, rng);
    auto u0 = quant_rows(gu_type, kF, kE, 0.08f, rng);
    auto d0 = quant_rows(d_type, kE, kF, 0.08f, rng);
    std::vector<uint8_t> blob;
    blob.insert(blob.end(), g0.begin(), g0.end());
    blob.insert(blob.end(), u0.begin(), u0.end());
    blob.insert(blob.end(), d0.begin(), d0.end());
    if (gu_type == GGML_TYPE_NVFP4) {
        const float t4[4] = {1.f, 1.f, 0.05f, 0.f};
        blob.insert(blob.end(), (const uint8_t*) t4, (const uint8_t*) t4 + kg::cpu::kNvfp4Tail);
    }

    DevBuf<uint8_t> d_vram(NB * stride + past), d_stage(NB * stride + past);
    cudaMemset(d_vram.p, 0, d_vram.n);
    cudaMemset(d_stage.p, 0, d_stage.n);
    std::vector<const void*> h_w_gu(NB), h_w_d(NB);
    for (int q = 0; q < NB; ++q) {
        cudaMemcpy(d_vram.p + (size_t) q * stride, blob.data(), L.bytes, cudaMemcpyHostToDevice);
        h_w_gu[q] = d_vram.p + (size_t) q * stride;
        h_w_d[q] = d_vram.p + (size_t) q * stride + L.down_off;
    }
    DevBuf<const void*> d_w_gu(NB), d_w_d(NB);
    d_w_gu.upload(h_w_gu.data(), NB);
    d_w_d.upload(h_w_d.data(), NB);

    mmq::Context ctx;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    std::printf("\n=== --bench: %s (E=%d F=%d NB=%d VRAM-resident launch) ===\n", name, kE, kF, NB);
    for (int T : {512, 2048}) {
        // Simulate one launch of NB experts taking ~T rows total (exact prompt_moe per-launch cap).
        const int rows = T;
        const int rpe = rows / NB;
        std::vector<int32_t> h_bounds(NB + 1), h_tok(rows);
        for (int q = 0; q <= NB; ++q) h_bounds[q] = q * rpe;
        h_bounds[NB] = rows;
        const int max_rows = h_bounds[NB] - h_bounds[NB - 1];
        for (int i = 0; i < rows; ++i) h_tok[i] = (i * 13) % T;

        DevBuf<float> d_x((size_t) T * kE), d_gu((size_t) rows * 2 * kF), d_h((size_t) rows * kF), d_out((size_t) rows * kE);
        std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
        std::vector<float> h_x((size_t) T * kE);
        for (float& v : h_x) v = xdist(rng);
        d_x.upload(h_x.data(), h_x.size());
        DevBuf<int32_t> d_bounds(NB + 1), d_tok(rows), d_ident(rows + 256);
        d_bounds.upload(h_bounds.data(), NB + 1);
        d_tok.upload(h_tok.data(), rows);
        mmq::iota(d_ident.p, rows + 256, st);
        DevBuf<uint8_t> d_xq_tok(mmq::q8_bytes(T, kE)), d_xq1(mmq::q8_bytes(rows, kE)), d_xq2(mmq::q8_bytes(rows, kF));

        auto run_base = [&](bool with_d2d) {
            if (with_d2d) {
                for (int q = 0; q < NB; ++q)
                    cudaMemcpyAsync(d_stage.p + (size_t) q * stride, d_vram.p + (size_t) q * stride, L.bytes,
                                    cudaMemcpyDeviceToDevice, st);
            }
            mmq::quantize(d_x.p, d_tok.p, d_xq1.p, gu_type, kE, kE, rows, st);
            mmq::Product p;
            p.w = with_d2d ? d_stage.p : d_vram.p;
            p.type = gu_type; p.w_rows = 2 * kF; p.w_cols = kE; p.expert_bytes = stride;
            p.n = NB; p.xq = d_xq1.p; p.bounds = d_bounds.p; p.ids = d_ident.p;
            p.total_rows = rows; p.max_rows = max_rows; p.dst = d_gu.p; p.ld_dst = 2 * kF;
            ctx.run(p, st);
            kg::swiglu_clamped(d_gu.p, d_gu.p + kF, kClamp, d_h.p, rows, kF, 2 * kF, st);
            mmq::quantize(d_h.p, nullptr, d_xq2.p, d_type, kF, kF, rows, st);
            mmq::Product d;
            d.w = (with_d2d ? d_stage.p : d_vram.p) + L.down_off;
            d.type = d_type; d.w_rows = kE; d.w_cols = kF; d.expert_bytes = stride;
            d.n = NB; d.xq = d_xq2.p; d.bounds = d_bounds.p; d.ids = d_ident.p;
            d.total_rows = rows; d.max_rows = max_rows; d.dst = d_out.p; d.ld_dst = kE;
            ctx.run(d, st);
        };

        auto run_opt = [&](int iter) {
            // Amortize once-per-layer xq_tok quantize across K launches (1 per K launches).
            if ((iter % K) == 0) mmq::quantize(d_x.p, nullptr, d_xq_tok.p, gu_type, kE, kE, T, st);
            mmq::gather_q8(d_xq_tok.p, T, d_tok.p, d_xq1.p, rows, kE, st);
            mmq::Product p;
            p.w_ptrs = d_w_gu.p;
            p.type = gu_type; p.w_rows = 2 * kF; p.w_cols = kE; p.expert_bytes = stride;
            p.n = NB; p.xq = d_xq1.p; p.bounds = d_bounds.p; p.ids = d_ident.p;
            p.total_rows = rows; p.max_rows = max_rows; p.dst = d_gu.p; p.ld_dst = 2 * kF;
            ctx.run(p, st);
            mmq::ClampedTails tails;
            const bool nvfp4 = gu_type == GGML_TYPE_NVFP4;
            if (nvfp4) {
                tails.ptrs = reinterpret_cast<const uint8_t* const*>(d_w_gu.p);
                tails.tail_off = L.bytes - kg::cpu::kNvfp4Tail;
                tails.bounds = d_bounds.p;
                tails.n = NB;
            }
            mmq::swiglu_clamped_quantize(d_gu.p, nullptr, d_xq2.p, d_type, rows, kF, kClamp, st,
                                         nvfp4 ? &tails : nullptr);
            mmq::Product d;
            d.w_ptrs = d_w_d.p;
            d.type = d_type; d.w_rows = kE; d.w_cols = kF; d.expert_bytes = stride;
            d.n = NB; d.xq = d_xq2.p; d.bounds = d_bounds.p; d.ids = d_ident.p;
            d.total_rows = rows; d.max_rows = max_rows; d.dst = d_out.p; d.ld_dst = kE;
            ctx.run(d, st);
        };

        constexpr int kWarm = 8, kReps = 32;
        for (int i = 0; i < kWarm; ++i) run_base(true);
        cudaEventRecord(e0, st);
        for (int i = 0; i < kReps; ++i) run_base(true);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms_d2d = 0;
        cudaEventElapsedTime(&ms_d2d, e0, e1);

        for (int i = 0; i < kWarm; ++i) run_base(false);
        cudaEventRecord(e0, st);
        for (int i = 0; i < kReps; ++i) run_base(false);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms_nod2d = 0;
        cudaEventElapsedTime(&ms_nod2d, e0, e1);

        for (int i = 0; i < kWarm; ++i) run_opt(i);
        cudaEventRecord(e0, st);
        for (int i = 0; i < kReps; ++i) run_opt(i);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms_opt = 0;
        cudaEventElapsedTime(&ms_opt, e0, e1);

        std::printf("T=%4d: base(+D2D)=%.3f ms  base(noD2D)=%.3f ms  opt=%.3f ms  (vs +D2D: %.2fx, vs noD2D: %.2fx)\n",
                    T, ms_d2d / kReps, ms_nod2d / kReps, ms_opt / kReps, ms_d2d / ms_opt, ms_nod2d / ms_opt);
    }

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) do_bench |= std::string(argv[i]) == "--bench";

    if (!mmq::built()) {
        std::printf("glm5next_prompt_moe_parity: MMQ not built, skipping\n");
        return 0;
    }
    cudaStream_t st = nullptr;
    if (!ck(cudaStreamCreate(&st), "stream create")) return 1;

    test_quant_pair("Q4_K / Q6_K", GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, st);
    test_quant_pair("IQ2_XXS/IQ3_XXS", GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS, st);
    test_quant_pair("NVFP4 / NVFP4", GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, st);

    if (do_bench) {
        bench_prompt_moe(GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, "Q4_K / Q6_K", st);
        bench_prompt_moe(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS, "IQ2_XXS / IQ3_XXS", st);
        bench_prompt_moe(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, "NVFP4 / NVFP4", st);
    }

    cudaStreamDestroy(st);
    std::printf("\nglm5next_prompt_moe_parity: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
