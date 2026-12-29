// src/models/inkling2/kernels/prompt_parity_experts.cpp - the prompt parity test's expert-path checks: the
// router's scores, the experts' sort, the softcapped SwiGLU, and the routed experts as MMQ products and on the
// FP4 tensor cores.
#include "prompt_parity_common.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/prompt_kernels.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>


using namespace basalt::models::inkling2;
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;
namespace fp4 = basalt::prefill::fp4;

namespace {

double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

}  // namespace

namespace inkling2_prompt_parity_detail {

// ---- router ----------------------------------------------------------------------------------------------------------------

void test_router() {
    const int R = 512, NE = 128, K = 8;
    const std::vector<float> x = randn((size_t) R * E, 1.0f), gate = randn((size_t) NE * E, 0.02f), bias = randn(NE, 0.05f);
    float *dx = dev(x), *dg = dev(gate), *db = dev(bias);
    float *lg_a = zeros<float>((size_t) R * NE), *lg_b = zeros<float>((size_t) R * NE), *wa = zeros<float>((size_t) R * K), *wb = zeros<float>((size_t) R * K);
    int32_t *ia = zeros<int32_t>((size_t) R * K), *ib = zeros<int32_t>((size_t) R * K);
    bk::RouterArgs ra;
    ra.n_expert = NE;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = 8.f;
    ra.gate = bk::RouterGate::Sigmoid;
    bk::router(dx, dg, db, R, ra, lg_a, ia, wa, S);
    bk::f32_rows_dot(dx, dg, lg_b, R, NE, E, S);
    bk::router_select(lg_b, db, R, ra, ib, wb, S);
    cudaDeviceSynchronize();
    const std::vector<float> la = host(lg_a, (size_t) R * NE), lb = host(lg_b, (size_t) R * NE);
    std::vector<double> ref((size_t) R * NE);
    for (int r = 0; r < R; ++r)
        for (int e = 0; e < NE; ++e) {
            double s = 0;
            for (int c = 0; c < E; ++c) s += (double) x[(size_t) r * E + c] * gate[(size_t) e * E + c];
            ref[(size_t) r * NE + e] = s;
        }
    report("f32_rows_dot (router scores) vs CPU", lb, ref, 1e-5);
    report("  router's own scores vs CPU", la, ref, 1e-5);
    const std::vector<int32_t> ha = host(ia, (size_t) R * K), hb = host(ib, (size_t) R * K);
    int differ = 0;
    for (int r = 0; r < R; ++r) differ += std::memcmp(&ha[(size_t) r * K], &hb[(size_t) r * K], K * 4) != 0;
    std::printf("%-44s %d of %d rows choose other experts%s\n", "  f32_rows_dot + router_select vs router", differ, R, differ ? "" : " (none)");
    failures += differ > R / 100;
    const double us = time_us([&] { bk::f32_rows_dot(dx, dg, lg_b, R, NE, E, S); });
    std::printf("  f32_rows_dot %d x %d x %d: %.1f us (%.1f TFLOP/s)\n", R, NE, E, us, 2.0 * R * NE * E / us / 1e6);
}

// ---- the experts' sort -----------------------------------------------------------------------------------------------------

void test_sort() {
    const int R = 2048, NE = 128, K = 8, P = R * K;
    std::vector<int32_t> ids((size_t) P);
    std::vector<int> perm(NE);
    std::iota(perm.begin(), perm.end(), 0);
    for (int r = 0; r < R; ++r) {   // distinct experts a row, skewed toward the low ones
        std::shuffle(perm.begin(), perm.end(), rng);
        std::partial_sort(perm.begin(), perm.begin() + K, perm.end(), [&](int a, int b) { return (a % 37) < (b % 37); });
        for (int s = 0; s < K; ++s) ids[(size_t) r * K + s] = perm[s];
    }
    int32_t* dids = dev(ids);
    int32_t *bounds = zeros<int32_t>(NE + 1), *tok = zeros<int32_t>(P), *dst = zeros<int32_t>(P), *ex = zeros<int32_t>(P);
    void* scr = zeros<uint8_t>(bk::moe_sort_scratch(P, NE));
    bk::moe_sort(dids, R, K, NE, scr, bounds, tok, dst, ex, S);
    std::vector<int32_t> rb(NE + 1, 0), rt, rd, re;
    for (int e = 0; e < NE; ++e) {
        rb[e] = (int32_t) rt.size();
        for (int i = 0; i < P; ++i)
            if (ids[(size_t) i] == e) {
                rt.push_back(i / K);
                rd.push_back(i);
                re.push_back(e);
            }
    }
    rb[NE] = P;
    const bool ok = host(bounds, NE + 1) == rb && host(tok, P) == rt && host(dst, P) == rd && host(ex, P) == re;
    std::printf("%-44s %s\n", "moe_sort vs CPU stable sort (2,048 rows)", ok ? "exact" : "FAIL");
    failures += !ok;
    const double us = time_us([&] { bk::moe_sort(dids, R, K, NE, scr, bounds, tok, dst, ex, S); });
    std::printf("  moe_sort 2,048 rows x 8: %.1f us\n", us);

    // pairs another card computes (id -1) are left out; bounds[NE] counts the rest
    std::vector<int32_t> part = ids;
    for (size_t i = 0; i < part.size(); ++i)
        if (part[i] % 3 == 0) part[i] = -1;
    bk::moe_sort(dev(part), R, K, NE, scr, bounds, tok, dst, ex, S);
    std::vector<int32_t> pb(NE + 1, 0), pt, pd, pe;
    for (int e = 0; e < NE; ++e) {
        pb[e] = (int32_t) pt.size();
        for (int i = 0; i < P; ++i)
            if (part[(size_t) i] == e) {
                pt.push_back(i / K);
                pd.push_back(i);
                pe.push_back(e);
            }
    }
    pb[NE] = (int32_t) pt.size();
    const std::vector<int32_t> gt = host(tok, P), gd = host(dst, P), ge = host(ex, P);
    const bool ok2 = host(bounds, NE + 1) == pb && std::equal(pt.begin(), pt.end(), gt.begin()) &&
                     std::equal(pd.begin(), pd.end(), gd.begin()) && std::equal(pe.begin(), pe.end(), ge.begin());
    std::printf("%-44s %s\n", "moe_sort leaving pairs out (id -1)", ok2 ? "exact" : "FAIL");
    failures += !ok2;
}

// ---- the softcapped SwiGLU of the MMQ path ---------------------------------------------------------------------------------

void test_swiglu() {
    const int P = 4096, F = 1152, NE = 128;
    const std::vector<float> gu = randn((size_t) P * 2 * F, 3.0f);
    std::vector<float> tails((size_t) NE * 4);
    for (int e = 0; e < NE; ++e) {
        tails[(size_t) e * 4] = 0.5f + 0.01f * e;
        tails[(size_t) e * 4 + 1] = 1.5f - 0.005f * e;
        tails[(size_t) e * 4 + 2] = 0.8f + 0.002f * e;
    }
    std::vector<int32_t> rexp((size_t) P);
    for (int i = 0; i < P; ++i) rexp[(size_t) i] = (int32_t) (rng() % NE);
    float *dgu = dev(gu), *dt = dev(tails), *h = zeros<float>((size_t) P * F);
    int32_t* dre = dev(rexp);
    mmq::SwigluForm form;
    form.gate_softcap = 4.f;
    form.up_softcap = 25.f;
    form.row_expert = dre;
    mmq::swiglu(dgu, h, P, F, false, S, dt, nullptr, 0, form);
    const std::vector<float> got = host(h, (size_t) P * F);
    std::vector<double> ref((size_t) P * F);
    for (int i = 0; i < P; ++i) {
        const float* t = &tails[(size_t) rexp[(size_t) i] * 4];
        for (int f = 0; f < F; ++f) {
            const double g = (double) gu[(size_t) i * 2 * F + f] * t[0], u = (double) gu[(size_t) i * 2 * F + F + f] * t[1];
            ref[(size_t) i * F + f] = 4.0 * std::tanh(g / 4.0) * sig(g) * 25.0 * std::tanh(u / 25.0) * t[2];
        }
    }
    report("mmq::swiglu softcapped, tail by row", got, ref, 5e-5);   // the mmq library builds with -use_fast_math
}


}  // namespace inkling2_prompt_parity_detail

namespace {

// ---- the routed experts ------------------------------------------------------------------------------------------------------

// n_expert blobs of `type` (NVFP4 with a random scale tail, or Q8_0) at `stride` bytes, and their dequantized weights.
struct Experts {
    bk::NativeExpertLayout L;
    size_t stride = 0;
    std::vector<uint8_t> blobs;
    std::vector<std::vector<float>> wg, wu, wd;
    std::vector<float> tail;   // [n][4]
    void make(int type, int n, int F) {
        const auto* tr = ggml_get_type_traits((ggml_type) type);
        L = bk::native_expert_layout(type, type, E, F);
        L.gate_softcap = 4.f;
        L.up_softcap = 25.f;
        const size_t unit = type == 40 ? 144 : 272;
        stride = (L.bytes + unit - 1) / unit * unit;
        blobs.assign((size_t) n * stride, 0);
        wg.resize(n);
        wu.resize(n);
        wd.resize(n);
        tail.assign((size_t) n * 4, 1.f);
        for (int e = 0; e < n; ++e) {
            uint8_t* b = blobs.data() + (size_t) e * stride;
            auto put = [&](std::vector<float>& deq, int rows, int k, size_t row_bytes, uint8_t* dst) {
                const std::vector<float> w = randn((size_t) rows * k, 0.05f);
                deq.resize((size_t) rows * k);
                for (int r = 0; r < rows; ++r) {
                    tr->from_float_ref(&w[(size_t) r * k], dst + (size_t) r * row_bytes, k);
                    tr->to_float(dst + (size_t) r * row_bytes, &deq[(size_t) r * k], k);
                }
            };
            put(wg[e], F, E, L.gu_row, b);
            put(wu[e], F, E, L.up_row, b + L.up_off);
            put(wd[e], E, F, L.d_row, b + L.down_off);
            if (type == 40) {
                float* t = &tail[(size_t) e * 4];
                t[0] = 0.7f + 0.004f * e;
                t[1] = 1.3f - 0.003f * e;
                t[2] = 0.9f + 0.001f * e;
                t[3] = 0.f;
                std::memcpy(b + L.bytes - 16, t, 16);
            }
        }
    }
};


}  // namespace

namespace inkling2_prompt_parity_detail {

void test_experts(int type) {
    const int NE = 128, K = 8, F = 1152, R = 256, P = R * K;
    Experts ex;
    ex.make(type, NE, F);
    std::vector<int32_t> ids((size_t) P);
    std::vector<int> perm(NE);
    std::iota(perm.begin(), perm.end(), 0);
    for (int r = 0; r < R; ++r) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int s = 0; s < K; ++s) ids[(size_t) r * K + s] = perm[s];
    }
    const std::vector<float> w = randn((size_t) P, 0.5f, 1.f), x = randn((size_t) R * E, 1.0f);
    uint8_t* blobs = dev(ex.blobs);
    int32_t* dids = dev(ids);
    float *dw = dev(w), *dx = dev(x);
    // the prompt path: sort, q8_1 rows by expert, gate/up, softcapped SwiGLU, q8_1 H, down, the weighted sum
    int32_t *bounds = zeros<int32_t>(NE + 1), *tok = zeros<int32_t>(P), *dst = zeros<int32_t>(P), *rexp = zeros<int32_t>(P), *ident = zeros<int32_t>(P);
    void* scr = zeros<uint8_t>(bk::moe_sort_scratch(P, NE));
    void* xq = zeros<uint8_t>(mmq::q8_bytes(P, E));
    float *gu = zeros<float>((size_t) P * 2 * F), *h = zeros<float>((size_t) P * F), *y = zeros<float>((size_t) R * E);
    mmq::iota(ident, P, S);
    mmq::load(type, 2 * F);
    mmq::load(type, E);
    mmq::Context ctx;
    const auto prompt = [&](int rows, const int32_t* ids_r, const float* x_r, const float* w_r, float* y_r) {
        const int pairs = rows * K;
        bk::moe_sort(ids_r, rows, K, NE, scr, bounds, tok, dst, rexp, S);
        mmq::quantize(x_r, tok, xq, type, E, E, pairs, S);
        mmq::Product p;
        p.w = blobs;
        p.type = type;
        p.w_rows = 2 * F;
        p.w_cols = E;
        p.expert_bytes = ex.stride;
        p.n = NE;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = pairs;
        p.max_rows = rows;
        p.opt_rows = (pairs + NE - 1) / NE;
        p.dst = gu;
        p.ld_dst = 2 * F;
        ctx.run(p, S);
        mmq::SwigluForm form;
        form.gate_softcap = 4.f;
        form.up_softcap = 25.f;
        form.row_expert = rexp;
        form.tail_stride = ex.stride;   // the tails read in the blobs, as the engine reads them
        mmq::swiglu(gu, h, pairs, F, false, S, type == 40 ? (const float*) (blobs + ex.L.bytes - 16) : nullptr, nullptr, 0, form);
        mmq::quantize(h, nullptr, xq, type, F, F, pairs, S);
        mmq::Product d = p;
        d.w = blobs + ex.L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.ids = dst;
        d.dst = gu;
        d.ld_dst = E;
        ctx.run(d, S);
        moe_combine(gu, w_r, rows, K, y_r, S);
    };
    prompt(R, dids, dx, dw, y);
    const std::vector<float> got = host(y, (size_t) R * E);
    // the decode path, 8 rows a window: moe_plan, native_expert_grouped, moe_combine
    std::vector<float> dec;
    {
        const int W = 8, WP = W * K;
        int32_t *start = zeros<int32_t>(WP + 2), *ng = zeros<int32_t>(4), *ddst = zeros<int32_t>(WP), *dtok = zeros<int32_t>(WP);
        unsigned long long* ptr = zeros<unsigned long long>(WP);
        std::vector<unsigned long long> table((size_t) NE);
        for (int e = 0; e < NE; ++e) table[(size_t) e] = (unsigned long long) (blobs + (size_t) e * ex.stride);
        unsigned long long* dtable = dev(table);
        void* dxq = zeros<uint8_t>(bk::native_q8_1_bytes(E, W));
        void* dscr = zeros<uint8_t>(bk::native_expert_scratch_bytes(WP, F));
        float *rows = zeros<float>((size_t) WP * E), *yd = zeros<float>((size_t) R * E);
        for (int r0 = 0; r0 < R; r0 += W) {
            basalt::kernels::moe_plan(dids + (size_t) r0 * K, W, K, NE, dtable, ptr, start, ng, ddst, dtok, S);
            bk::native_quantize_q8_1(dx + (size_t) r0 * E, dxq, E, W, S);
            bk::native_expert_grouped(ex.L, ptr, start, ng, ddst, dtok, std::min(WP, NE), WP, dxq, dscr, rows, S);
            moe_combine(rows, dw + (size_t) r0 * K, W, K, yd + (size_t) r0 * E, S);
        }
        dec = host(yd, (size_t) R * E);
        cudaFree(start);
        cudaFree(ng);
        cudaFree(ddst);
        cudaFree(dtok);
        cudaFree(ptr);
        cudaFree(dtable);
        cudaFree(dxq);
        cudaFree(dscr);
        cudaFree(rows);
        cudaFree(yd);
    }
    // the CPU reference on the first 8 rows (exact weights, fp32 activations)
    std::vector<double> ref((size_t) 8 * E, 0.0);
    for (int r = 0; r < 8; ++r)
        for (int s = 0; s < K; ++s) {
            const int e = ids[(size_t) r * K + s];
            const float* t = &ex.tail[(size_t) e * 4];
            std::vector<double> hh(F);
            for (int f = 0; f < F; ++f) {
                double g = 0, u = 0;
                for (int c = 0; c < E; ++c) {
                    g += (double) ex.wg[e][(size_t) f * E + c] * x[(size_t) r * E + c];
                    u += (double) ex.wu[e][(size_t) f * E + c] * x[(size_t) r * E + c];
                }
                g *= t[0];
                u *= t[1];
                hh[f] = 4.0 * std::tanh(g / 4.0) * sig(g) * 25.0 * std::tanh(u / 25.0);
            }
            for (int c = 0; c < E; ++c) {
                double o = 0;
                for (int f = 0; f < F; ++f) o += (double) ex.wd[e][(size_t) c * F + f] * hh[f];
                ref[(size_t) r * E + c] += (double) w[(size_t) r * K + s] * o * t[2];
            }
        }
    char name[96];
    std::snprintf(name, sizeof name, "experts by MMQ (%s) vs CPU, 8 rows", type == 40 ? "NVFP4" : "Q8_0");
    report(name, std::vector<float>(got.begin(), got.begin() + 8 * E), ref, 2e-2);
    report("  vs the decode path's native_expert_grouped", got, dec, 5e-3);   // two q8_1 roundings of x and H
    std::vector<double> dref(ref);
    report("  (decode path vs CPU, 8 rows)", std::vector<float>(dec.begin(), dec.begin() + 8 * E), dref, 2e-2);
    // the first 100 rows as a chunk of their own
    float* y2 = zeros<float>((size_t) 100 * E);
    prompt(100, dids, dx, dw, y2);
    const std::vector<float> g2 = host(y2, (size_t) 100 * E);
    const bool same = std::memcmp(g2.data(), got.data(), g2.size() * 4) == 0;
    std::printf("%-44s %s\n", "  rows 0..99 as a chunk of their own", same ? "bitwise" : "differ (MMQ's split of K follows the chunk)");
    if (!same) report("    the difference", g2, std::vector<float>(got.begin(), got.begin() + 100 * E), 1e-5);
    // timing at a 2,048-row chunk's shape: 16,384 pairs over the 128 experts
    {
        const int RR = 2048, PP = RR * K;
        std::vector<int32_t> big((size_t) PP);
        for (int r = 0; r < RR; ++r) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int s = 0; s < K; ++s) big[(size_t) r * K + s] = perm[s];
        }
        int32_t *bids = dev(big), *bb = zeros<int32_t>(NE + 1), *bt = zeros<int32_t>(PP), *bd = zeros<int32_t>(PP), *be = zeros<int32_t>(PP), *bi = zeros<int32_t>(PP);
        void* bscr = zeros<uint8_t>(bk::moe_sort_scratch(PP, NE));
        void* bxq = zeros<uint8_t>(mmq::q8_bytes(PP, E));
        float *bgu = zeros<float>((size_t) PP * 2 * F), *bh = zeros<float>((size_t) PP * F), *bx = dev(randn((size_t) RR * E, 1.f));
        mmq::iota(bi, PP, S);
        bk::moe_sort(bids, RR, K, NE, bscr, bb, bt, bd, be, S);
        mmq::quantize(bx, bt, bxq, type, E, E, PP, S);
        mmq::Product p;
        p.w = blobs;
        p.type = type;
        p.w_rows = 2 * F;
        p.w_cols = E;
        p.expert_bytes = ex.stride;
        p.n = NE;
        p.xq = bxq;
        p.bounds = bb;
        p.ids = bi;
        p.total_rows = PP;
        p.max_rows = RR;
        p.opt_rows = PP / NE;
        p.dst = bgu;
        p.ld_dst = 2 * F;
        const double us_gu = time_us([&] { ctx.run(p, S); }, 10);
        mmq::Product d = p;
        d.w = blobs + ex.L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.ids = bd;
        d.dst = bgu;
        d.ld_dst = E;
        mmq::quantize(bh, nullptr, bxq, type, F, F, PP, S);
        const double us_d = time_us([&] { ctx.run(d, S); }, 10);
        const double fl = 2.0 * PP * 2 * F * E, fd = 2.0 * PP * F * E;
        std::printf("  MMQ %s experts, 2,048 rows: gate/up %.0f us (%.0f TOP/s), down %.0f us (%.0f TOP/s)\n", type == 40 ? "NVFP4" : "Q8_0",
                    us_gu, fl / us_gu / 1e6, us_d, fd / us_d / 1e6);
        cudaFree(bids);
        cudaFree(bb);
        cudaFree(bt);
        cudaFree(bd);
        cudaFree(be);
        cudaFree(bi);
        cudaFree(bscr);
        cudaFree(bxq);
        cudaFree(bgu);
        cudaFree(bh);
        cudaFree(bx);
    }
    cudaFree(blobs);
    cudaFree(dids);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(bounds);
    cudaFree(tok);
    cudaFree(dst);
    cudaFree(rexp);
    cudaFree(ident);
    cudaFree(scr);
    cudaFree(xq);
    cudaFree(gu);
    cudaFree(h);
    cudaFree(y);
    cudaFree(y2);
}


}  // namespace inkling2_prompt_parity_detail

namespace {

// ---- the NVFP4 experts on the FP4 tensor cores (moe_fp4) ------------------------------------------------------------------------------------

float e4m3_round(float v) {
    const __nv_fp8_storage_t b = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}
// x to the E2M1 grid, nearest, ties to the even code, saturating at 6
float e2m1_round(float x) {
    static const float grid[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float a = std::fabs(x);
    int best = 7;
    for (int i = 0; i < 7; ++i) {
        const float mid = 0.5f * (grid[i] + grid[i + 1]);
        if (a < mid || (a == mid && (i % 2) == 0)) { best = i; break; }
    }
    return std::copysign(grid[best], x);
}
// a row as the FP4 experts round it, dequantized: token scale amax / (6 * 448), per 16 values an E4M3 scale of their
// largest |value| / 6, then the same for what the first term leaves (two terms)
std::vector<float> fp4_two_round(const float* x, int cols) {
#if BASALT_CUDA_CC < 100
    // no FP4 tensor cores: the product reads activations as int8, a row with the scale max / 127
    // (prefill/moe_fp4_ada.cuh)
    float amax = 0.f;
    for (int i = 0; i < cols; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float sc = amax * (1.0f / 127.0f), inv = sc > 0.f ? 127.0f / amax : 0.f;
    std::vector<float> h((size_t) cols);
    for (int i = 0; i < cols; ++i) h[(size_t) i] = std::max(-127.0f, std::min(127.0f, std::nearbyint(x[i] * inv))) * sc;
    return h;
#else
    float amax = 0.f;
    for (int i = 0; i < cols; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float g = amax * (1.0f / (6.0f * 448.0f)), inv_g = amax > 0.f ? 1.0f / g : 0.f;
    std::vector<float> out((size_t) cols);
    for (int b = 0; b < cols / 16; ++b) {
        float v[16];
        std::memcpy(v, x + 16 * b, sizeof v);
        for (int term = 0; term < 2; ++term) {
            float bm = 0.f;
            for (int i = 0; i < 16; ++i) bm = std::max(bm, std::fabs(v[i]));
            const float sd = e4m3_round(bm * inv_g * (1.0f / 6.0f));
            const float inv = sd > 0.f ? 1.0f / (sd * g) : 0.f;
            for (int i = 0; i < 16; ++i) {
                const float q = e2m1_round(v[i] * inv) * (sd * g);
                out[(size_t) 16 * b + i] = term == 0 ? q : out[(size_t) 16 * b + i] + q;
                v[i] -= q;
            }
        }
    }
    return out;
#endif
}


// The weights of one NVFP4 row (`w`, decoded) as the FP4 experts read them: below sm_100 int8 with the row's scale,
// rounded as the converter does it (code * (block scale * 127 / max), so a tie can fall either way).
void fp4_weights(const uint8_t* blob, float* w, int cols) {
#if BASALT_CUDA_CC < 100
    float amax = 0.f;
    for (int i = 0; i < cols; ++i) amax = std::max(amax, std::fabs(w[i]));
    const float sc = amax * (1.0f / 127.0f), inv = sc > 0.f ? 127.0f / amax : 0.f;
    for (int i = 0; i < cols; ++i) {
        const unsigned b = blob[(i / 64) * 36 + (i % 64) / 16], e = (b >> 3) & 15u, m = b & 7u;   // UE4M3
        const float bs = e == 0 ? std::ldexp((float) m, -9) : std::ldexp((float) (8 + m), (int) e - 10);
        const float q = bs > 0.f ? std::nearbyint((w[i] / bs) * (bs * inv)) : 0.f;
        w[i] = std::max(-127.0f, std::min(127.0f, q)) * sc;
    }
#else
    (void) blob, (void) w, (void) cols;
#endif
}

}  // namespace

namespace inkling2_prompt_parity_detail {

void test_experts_fp4() {
    const int NE = 128, K = 8, F = 1152, R = 256, P = R * K;
    Experts ex;
    ex.make(40, NE, F);
    std::vector<int32_t> ids((size_t) P);
    std::vector<int> perm(NE);
    std::iota(perm.begin(), perm.end(), 0);
    for (int r = 0; r < R; ++r) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int s = 0; s < K; ++s) ids[(size_t) r * K + s] = perm[s];
    }
    const std::vector<float> w = randn((size_t) P, 0.5f, 1.f), x = randn((size_t) R * E, 1.0f);
    uint8_t* blobs = dev(ex.blobs);
    int32_t* dids = dev(ids);
    float *dw = dev(w), *dx = dev(x);
    const int RMAX = 8192, PMAX = RMAX * K;   // the longest prompt chunk (prompt.hpp kSpillPromptChunk)
    int32_t *bounds = zeros<int32_t>(NE + 1), *tok = zeros<int32_t>(PMAX), *dst = zeros<int32_t>(PMAX), *rexp = zeros<int32_t>(PMAX);
    int32_t *toff = zeros<int32_t>(NE + 1), *boff = zeros<int32_t>(NE + 1);
    void* scr = zeros<uint8_t>(bk::moe_sort_scratch(PMAX, NE));
    void* a4x = zeros<uint8_t>(fp4::token_bytes(RMAX, 2 * E));   // two terms a row
    void* a4h = zeros<uint8_t>(fp4::a4_bytes(PMAX, 2 * F, NE));
    float *gsx = zeros<float>(RMAX), *gsh = zeros<float>(fp4::scale_count(PMAX, NE));
    float *h = zeros<float>((size_t) PMAX * F), *o = zeros<float>((size_t) PMAX * E), *y = zeros<float>((size_t) R * E);
    const auto run = [&](int rows, const int32_t* ids_r, const float* x_r, const float* w_r, float* y_r, bool combine) {
        const int pairs = rows * K;
        bk::moe_sort(ids_r, rows, K, NE, scr, bounds, tok, dst, rexp, S);
        fp4::plan_blocks(bounds, NE, toff, boff, S);
        fp4::quantize_tokens(x_r, rows, E, E, a4x, gsx, S, true);
        fp4::Product gu;
        gu.base = blobs;
        gu.stride = ex.stride;
        gu.blk_off = boff;
        gu.blocks = fp4::max_blocks(pairs, NE);
        gu.n = NE;
        gu.w_rows = 2 * F;
        gu.w_cols = E;
        gu.a4 = a4x;
        gu.gs = gsx;
        gu.bounds = bounds;
        gu.ids = tok;
        gu.tokens = rows;
        gu.swiglu = true;
        gu.tail_off = ex.L.bytes - 16;
        gu.gate_softcap = 4.f;
        gu.up_softcap = 25.f;
        gu.dst = h;
        gu.ld_dst = F;
        gu.two = true;
        fp4::run(gu, S);
        fp4::quantize(h, nullptr, bounds, toff, NE, a4h, gsh, F, F, pairs, S, true);
        fp4::Product d = gu;
        d.swiglu = false;
        d.ids = nullptr;
        d.w_off = ex.L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.a4 = a4h;
        d.gs = gsh;
        d.tile_off = toff;
        d.dst = o;
        d.dst_ids = dst;
        d.ld_dst = E;
        fp4::run(d, S);
        if (combine) moe_combine(o, w_r, rows, K, y_r, S);
    };
    run(R, dids, dx, dw, y, true);
    const std::vector<float> got = host(y, (size_t) R * E);
    // the CPU reference on the first 8 rows: x and H as the experts round them, the weights as they read them
    std::vector<std::vector<float>>&wg = ex.wg, &wu = ex.wu, &wd = ex.wd;   // rounded in place: nothing reads them after
    for (int e = 0; e < NE; ++e) {
        const uint8_t* b = ex.blobs.data() + (size_t) e * ex.stride;
        for (int f = 0; f < F; ++f) {
            fp4_weights(b + (size_t) f * ex.L.gu_row, &wg[(size_t) e][(size_t) f * E], E);
            fp4_weights(b + (size_t) (F + f) * ex.L.gu_row, &wu[(size_t) e][(size_t) f * E], E);
        }
        for (int c = 0; c < E; ++c) fp4_weights(b + ex.L.down_off + (size_t) c * ex.L.d_row, &wd[(size_t) e][(size_t) c * F], F);
    }
    std::vector<double> ref((size_t) 8 * E, 0.0);
    for (int r = 0; r < 8; ++r) {
        const std::vector<float> xq = fp4_two_round(&x[(size_t) r * E], E);
        for (int s = 0; s < K; ++s) {
            const int e = ids[(size_t) r * K + s];
            const float* t = &ex.tail[(size_t) e * 4];
            std::vector<float> hh(F);
            for (int f = 0; f < F; ++f) {
                double g = 0, u = 0;
                for (int c = 0; c < E; ++c) {
                    g += (double) wg[(size_t) e][(size_t) f * E + c] * xq[(size_t) c];
                    u += (double) wu[(size_t) e][(size_t) f * E + c] * xq[(size_t) c];
                }
                g *= t[0];
                u *= t[1];
                hh[f] = (float) (4.0 * std::tanh(g / 4.0) * sig(g) * 25.0 * std::tanh(u / 25.0) * t[2]);
            }
            const std::vector<float> hq = fp4_two_round(hh.data(), F);
            for (int c = 0; c < E; ++c) {
                double ov = 0;
                for (int f = 0; f < F; ++f) ov += (double) wd[(size_t) e][(size_t) c * F + f] * hq[(size_t) f];
                ref[(size_t) r * E + c] += (double) w[(size_t) r * K + s] * ov;
            }
        }
    }
    // a value of H on a rounding edge can take the other code, so the tolerance is a few FP4 steps of one value
    report("experts FP4 (NVFP4, two terms) vs CPU, 8 rows", std::vector<float>(got.begin(), got.begin() + 8 * E), ref, 2e-2);
    double se = 0, sr = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        se += (got[i] - ref[i]) * (got[i] - ref[i]);
        sr += ref[i] * ref[i];
    }
    const double rms = std::sqrt(se / std::max(sr, 1e-30));
    // below sm_100 H is rounded to int8 again, so small differences in it move codes: 4.8e-4 with the capped SwiGLU's
    // tanh.approx, 2.4e-4 with tanhf in its place
    const double rms_tol = BASALT_CUDA_CC < 100 ? 1e-3 : 3e-3;
    std::printf("%-44s %.3e %s\n", "  relative rms vs CPU", rms, rms < rms_tol ? "ok" : "FAIL");
    failures += rms >= rms_tol;
    // the first 100 rows as a chunk of their own: every row's codes, chain over K and H are its own
    float* y2 = zeros<float>((size_t) 100 * E);
    run(100, dids, dx, dw, y2, true);
    const std::vector<float> g2 = host(y2, (size_t) 100 * E);
    same_bits("  rows 0..99 as a chunk of their own", g2.data(), got.data(), g2.size() * 4);
    {   // the same rows first in a chunk of the longest width
        std::vector<int32_t> ids_w((size_t) RMAX * K);
        std::copy(ids.begin(), ids.end(), ids_w.begin());
        for (int r = R; r < RMAX; ++r) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int s = 0; s < K; ++s) ids_w[(size_t) r * K + s] = perm[s];
        }
        std::vector<float> w_w = randn((size_t) RMAX * K, 0.5f, 1.f), x_w = randn((size_t) RMAX * E, 1.0f);
        std::copy(w.begin(), w.end(), w_w.begin());
        std::copy(x.begin(), x.end(), x_w.begin());
        int32_t* dids_w = dev(ids_w);
        float *dw_w = dev(w_w), *dx_w = dev(x_w), *yw = zeros<float>((size_t) RMAX * E);
        run(RMAX, dids_w, dx_w, dw_w, yw, true);
        const std::vector<float> gw = host(yw, (size_t) R * E);
        same_bits("  rows 0..255 first in a 8,192-row chunk", gw.data(), got.data(), gw.size() * 4);
        for (void* q : {(void*) dids_w, (void*) dw_w, (void*) dx_w, (void*) yw}) cudaFree(q);
    }
    // deterministic fp16 intermediate pipeline matches fp32 down + moe_combine and CPU double
    {
        float* yf = zeros<float>((size_t) R * E);
        bk::moe_sort(dids, R, K, NE, scr, bounds, tok, dst, rexp, S);
        fp4::plan_blocks(bounds, NE, toff, boff, S);
        fp4::quantize_tokens(dx, R, E, E, a4x, gsx, S, true);
        fp4::Product gu;
        gu.base = blobs; gu.stride = ex.stride; gu.blk_off = boff; gu.blocks = fp4::max_blocks(R * K, NE); gu.n = NE;
        gu.w_rows = 2 * F; gu.w_cols = E; gu.a4 = a4x; gu.gs = gsx; gu.bounds = bounds; gu.ids = tok; gu.tokens = R;
        auto* h16 = reinterpret_cast<uint16_t*>(h);
        gu.swiglu = true; gu.tail_off = ex.L.bytes - 16; gu.gate_softcap = 4.f; gu.up_softcap = 25.f; gu.dst_f16 = h16; gu.ld_dst = F; gu.two = true;
        fp4::run(gu, S);
        fp4::quantize_f16(h16, bounds, toff, NE, a4h, gsh, F, F, R * K, S);
        fp4::Product d = gu;
        d.swiglu = false; d.ids = nullptr; d.w_off = ex.L.down_off; d.w_rows = E; d.w_cols = F;
        auto* o16 = reinterpret_cast<uint16_t*>(o);
        d.a4 = a4h; d.gs = gsh; d.tile_off = toff; d.dst = nullptr; d.dst_f16 = o16; d.dst_ids = dst; d.ld_dst = E;
        fp4::run(d, S);
        moe_combine_f16(o16, dw, R, K, yf, S);
        const std::vector<float> gf = host(yf, (size_t) R * E);
        report("  fp16 H + fp16 down + combine_f16 vs fp32", gf, std::vector<double>(got.begin(), got.end()), 5e-3);
        report("  fp16 H + fp16 down + combine_f16 vs CPU", std::vector<float>(gf.begin(), gf.begin() + 8 * E), ref, 2e-2);
        // Chunk invariance of the fp16 pipeline: rows 0..99 alone must be bitwise identical
        float* yf2 = zeros<float>((size_t) 100 * E);
        bk::moe_sort(dids, 100, K, NE, scr, bounds, tok, dst, rexp, S);
        fp4::plan_blocks(bounds, NE, toff, boff, S);
        fp4::quantize_tokens(dx, 100, E, E, a4x, gsx, S, true);
        gu.blocks = fp4::max_blocks(100 * K, NE); gu.tokens = 100;
        fp4::run(gu, S);
        fp4::quantize_f16(h16, bounds, toff, NE, a4h, gsh, F, F, 100 * K, S);
        d.blocks = gu.blocks; d.tokens = 100;
        fp4::run(d, S);
        moe_combine_f16(o16, dw, 100, K, yf2, S);
        same_bits("  fp16 pipeline rows 0..99 alone", host(yf2, (size_t) 100 * E).data(), gf.data(), (size_t) 100 * E * 4);
        cudaFree(yf2);
        cudaFree(yf);
    }
    // timing at a 2,048-row chunk's shape: 16,384 pairs over the 128 experts
    {
        const int RT = 2048, PT = RT * K;
        std::vector<int32_t> big((size_t) PT);
        for (int r = 0; r < RT; ++r) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int s = 0; s < K; ++s) big[(size_t) r * K + s] = perm[s];
        }
        int32_t* bids = dev(big);
        float *bx = dev(randn((size_t) RT * E, 1.f)), *bw = dev(randn((size_t) PT, 0.5f, 1.f)), *by = zeros<float>((size_t) RT * E);
        const double us = time_us([&] { run(RT, bids, bx, bw, by, true); }, 10);
        const double fl = 2.0 * PT * 3 * F * E;
        std::printf("  FP4 experts, 2,048 rows: sort + quantize + gate/up + H + down + sum %.0f us (%.0f TOP/s)\n", us, fl / us / 1e6);
        cudaFree(bids);
        cudaFree(bx);
        cudaFree(bw);
        cudaFree(by);
    }
    for (void* p : {(void*) blobs, (void*) dids, (void*) dw, (void*) dx, (void*) bounds, (void*) tok, (void*) dst, (void*) rexp,
                    (void*) toff, (void*) boff, scr, a4x, a4h, (void*) gsx, (void*) gsh, (void*) h, (void*) o, (void*) y, (void*) y2})
        cudaFree(p);
}


}  // namespace inkling2_prompt_parity_detail
