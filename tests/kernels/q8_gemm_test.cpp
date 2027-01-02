// tests/kernels/q8_gemm_test.cpp - parity, invariance, and microbench for prefill::q8 (2-CTA TMA block-32 Q8_0 GEMM).
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include "q8_gemm_fixture.hpp"

namespace {

using namespace basalt::prefill;
using namespace q8_fixture;

void ref_q8_double(const std::vector<float>& x, int64_t ntok, int64_t cols, const std::vector<block_q8_0>& w,
                   int64_t rows, std::vector<float>& out, bool add) {
    const int64_t nb = cols / 32;
    // Quantize activations per block-32 matching q8::quantize, then double-precision accumulate.
    std::vector<int8_t> aq((size_t) (ntok * cols));
    std::vector<float> ad((size_t) (ntok * nb));
    for (int64_t t = 0; t < ntok; ++t)
        quantize_row_q8(&x[(size_t) (t * cols)], cols, &aq[(size_t) (t * cols)], &ad[(size_t) (t * nb)]);
    if (!add) out.assign((size_t) (ntok * rows), 0.0f);
    for (int64_t t = 0; t < ntok; ++t) {
        for (int64_t r = 0; r < rows; ++r) {
            const double s = dot_q8_double(&aq[(size_t) (t * cols)], &ad[(size_t) (t * nb)], &w[(size_t) (r * nb)], nb);
            if (add) out[(size_t) (t * rows + r)] += (float) s;
            else out[(size_t) (t * rows + r)] = (float) s;
        }
    }
}

void test_case(std::mt19937& rng, int64_t ntok, int64_t rows, int64_t cols, bool add, int64_t ld_pad = 0) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x((size_t) (ntok * cols));
    std::vector<float> wf((size_t) (rows * cols));
    for (float& v : x) v = dist(rng);
    for (float& v : wf) v = dist(rng);

    std::vector<block_q8_0> wb;
    make_q8_0(wf, rows, cols, wb);

    const int64_t ld = rows + ld_pad;
    std::vector<float> base((size_t) (ntok * rows), 0.0f);
    if (add) {
        for (float& v : base) v = dist(rng) * 3.0f;
    }
    std::vector<float> ref = base;
    ref_q8_double(x, ntok, cols, wb, rows, ref, add);

    GpuWeight gw;
    gw.init(wb, rows, cols);

    float* d_x = nullptr;
    void* d_act = nullptr;
    float* d_y = nullptr;
    ck(cudaMalloc(&d_x, x.size() * sizeof(float)), "malloc x");
    ck(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x");
    ck(cudaMalloc(&d_act, q8::act_bytes(ntok, cols)), "malloc act");
    ck(cudaMalloc(&d_y, (size_t) (ntok * ld) * sizeof(float)), "malloc y");
    std::vector<float> y_init((size_t) (ntok * ld), 123.45f);
    if (add) {
        for (int64_t t = 0; t < ntok; ++t)
            for (int64_t r = 0; r < rows; ++r) y_init[(size_t) (t * ld + r)] = base[(size_t) (t * rows + r)];
    }
    ck(cudaMemcpy(d_y, y_init.data(), y_init.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy y");

    q8::quantize(d_x, ntok, cols, cols, d_act, nullptr);
    q8::gemm(gw.codes(), gw.scales_t, rows, cols, d_act, ntok, d_y, ld,
             add ? q8::Epilogue::Add : q8::Epilogue::Store, nullptr);
    ck(cudaDeviceSynchronize(), "sync case");

    std::vector<float> got((size_t) (ntok * ld));
    ck(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y");

    double max_abs = 0.0, max_ref = 0.0;
    for (int64_t t = 0; t < ntok; ++t) {
        for (int64_t r = 0; r < rows; ++r) {
            const float g = got[(size_t) (t * ld + r)];
            const float e = ref[(size_t) (t * rows + r)];
            max_abs = std::max(max_abs, (double) std::fabs(g - e));
            max_ref = std::max(max_ref, (double) std::fabs(e));
        }
        for (int64_t r = rows; r < ld; ++r) {
            if (got[(size_t) (t * ld + r)] != 123.45f) {
                std::printf("FAIL: OOB write past rows at t=%lld r=%lld\n", (long long) t, (long long) r);
                std::exit(1);
            }
        }
    }
    const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
    if (rel > 2e-5) {
        std::printf("FAIL [%lldx%lldx%lld add=%d ld_pad=%lld]: max_abs=%.3e rel=%.3e\n", (long long) ntok,
                    (long long) rows, (long long) cols, (int) add, (long long) ld_pad, max_abs, rel);
        std::exit(1);
    }
    std::printf("PASS [%4lld x %4lld x %4lld add=%d pad=%lld]: max_abs=%.2e rel=%.2e\n", (long long) ntok,
                (long long) rows, (long long) cols, (int) add, (long long) ld_pad, max_abs, rel);

    cudaFree(d_x);
    cudaFree(d_act);
    cudaFree(d_y);
    gw.destroy();
}

void test_invariance_and_segmented(std::mt19937& rng) {
    // 1) Token-count invariance: row 0..16 bits in ntok=17 must equal row 0..16 bits in ntok=257.
    // 2) Segmented bitwise equality: 3 segments in one launch must equal 3 separate launches bitwise.
    const int64_t cols = 2304;
    const int64_t r0 = 6552, r1 = 1056, r2 = 1056;
    const int64_t n_small = 17, n_big = 257;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x((size_t) (n_big * cols));
    for (float& v : x) v = dist(rng);

    auto mk_w = [&](int64_t r) {
        std::vector<float> wf((size_t) (r * cols));
        for (float& v : wf) v = dist(rng);
        std::vector<block_q8_0> wb;
        make_q8_0(wf, r, cols, wb);
        GpuWeight gw;
        gw.init(wb, r, cols);
        return gw;
    };
    GpuWeight w0 = mk_w(r0), w1 = mk_w(r1), w2 = mk_w(r2);

    float* d_x = nullptr;
    ck(cudaMalloc(&d_x, x.size() * sizeof(float)), "malloc x");
    ck(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x");

    void *d_act_s = nullptr, *d_act_b = nullptr;
    ck(cudaMalloc(&d_act_s, q8::act_bytes(n_small, cols)), "act s");
    ck(cudaMalloc(&d_act_b, q8::act_bytes(n_big, cols)), "act b");
    q8::quantize(d_x, n_small, cols, cols, d_act_s, nullptr);
    q8::quantize(d_x, n_big, cols, cols, d_act_b, nullptr);

    float *y0s, *y0b, *y1b, *y2b, *y0seg, *y1seg, *y2seg;
    ck(cudaMalloc(&y0s, (size_t) (n_small * r0) * sizeof(float)), "y0s");
    ck(cudaMalloc(&y0b, (size_t) (n_big * r0) * sizeof(float)), "y0b");
    ck(cudaMalloc(&y1b, (size_t) (n_big * r1) * sizeof(float)), "y1b");
    ck(cudaMalloc(&y2b, (size_t) (n_big * r2) * sizeof(float)), "y2b");
    ck(cudaMalloc(&y0seg, (size_t) (n_big * r0) * sizeof(float)), "y0seg");
    ck(cudaMalloc(&y1seg, (size_t) (n_big * r1) * sizeof(float)), "y1seg");
    ck(cudaMalloc(&y2seg, (size_t) (n_big * r2) * sizeof(float)), "y2seg");

    q8::gemm(w0.codes(), w0.scales_t, r0, cols, d_act_s, n_small, y0s, r0, q8::Epilogue::Store, nullptr);
    q8::gemm(w0.codes(), w0.scales_t, r0, cols, d_act_b, n_big, y0b, r0, q8::Epilogue::Store, nullptr);
    q8::gemm(w1.codes(), w1.scales_t, r1, cols, d_act_b, n_big, y1b, r1, q8::Epilogue::Store, nullptr);
    q8::gemm(w2.codes(), w2.scales_t, r2, cols, d_act_b, n_big, y2b, r2, q8::Epilogue::Store, nullptr);

    const q8::Segment segs[3] = {
        {w0.codes(), r0, w0.scales_t, y0seg, r0},
        {w1.codes(), r1, w1.scales_t, y1seg, r1},
        {w2.codes(), r2, w2.scales_t, y2seg, r2},
    };
    q8::gemm_segmented(segs, 3, cols, d_act_b, n_big, q8::Epilogue::Store, nullptr);
    ck(cudaDeviceSynchronize(), "sync inv");

    auto check_eq = [](const float* da, const float* db, size_t n, const char* name) {
        std::vector<uint32_t> a(n), b(n);
        ck(cudaMemcpy(a.data(), da, n * 4, cudaMemcpyDeviceToHost), "d2h a");
        ck(cudaMemcpy(b.data(), db, n * 4, cudaMemcpyDeviceToHost), "d2h b");
        size_t diff = 0;
        for (size_t i = 0; i < n; ++i)
            if (a[i] != b[i]) ++diff;
        if (diff) {
            std::printf("FAIL %s: %zu/%zu bits differ\n", name, diff, n);
            std::exit(1);
        }
        std::printf("PASS %s: bitwise equal (%zu floats)\n", name, n);
    };
    check_eq(y0s, y0b, (size_t) (n_small * r0), "row-count invariance (17 vs 257)");
    check_eq(y0b, y0seg, (size_t) (n_big * r0), "segmented[0] (Q 6552) vs standalone");
    check_eq(y1b, y1seg, (size_t) (n_big * r1), "segmented[1] (K 1056) vs standalone");
    check_eq(y2b, y2seg, (size_t) (n_big * r2), "segmented[2] (V 1056) vs standalone");

    cudaFree(d_x);
    cudaFree(d_act_s);
    cudaFree(d_act_b);
    cudaFree(y0s);
    cudaFree(y0b);
    cudaFree(y1b);
    cudaFree(y2b);
    cudaFree(y0seg);
    cudaFree(y1seg);
    cudaFree(y2seg);
    w0.destroy();
    w1.destroy();
    w2.destroy();
}

// Segment.act_col0: segments read disjoint column ranges of ONE activation plane (the DS4.1 dense attention wo_a
// slice geometry: 8 slices of 4096 columns into one 8*4096-wide plane, and a gapped 3-segment case). Bitwise equal
// to the separate quantize + gemm calls, on both kernel paths (64x64 at ntok 257, persistent at ntok 1024).
void test_act_col0_segmented(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const auto run_case = [&](int64_t ntok, int G, int64_t w_cols, int64_t rows,
                              const std::vector<int64_t>& col0) {
        int64_t act_cols = 0;
        for (int g = 0; g < G; ++g) act_cols = std::max(act_cols, col0[(size_t) g] + w_cols);
        const int64_t ld = (int64_t) G * rows;
        std::vector<float> x((size_t) (ntok * act_cols));
        for (float& v : x) v = dist(rng);
        std::vector<GpuWeight> w((size_t) G);
        for (int g = 0; g < G; ++g) {
            std::vector<float> wf((size_t) (rows * w_cols));
            for (float& v : wf) v = dist(rng);
            std::vector<block_q8_0> wb;
            make_q8_0(wf, rows, w_cols, wb);
            w[(size_t) g].init(wb, rows, w_cols);
        }
        float *d_x = nullptr, *d_ref = nullptr, *d_seg = nullptr;
        void* d_wide = nullptr;
        ck(cudaMalloc(&d_x, x.size() * 4), "malloc x");
        ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "cpy x");
        ck(cudaMalloc(&d_ref, (size_t) (ntok * ld) * 4), "malloc ref");
        ck(cudaMalloc(&d_seg, (size_t) (ntok * ld) * 4), "malloc seg");
        ck(cudaMemset(d_ref, 0xaa, (size_t) (ntok * ld) * 4), "ref sentinel");
        ck(cudaMemset(d_seg, 0xbb, (size_t) (ntok * ld) * 4), "seg sentinel");
        ck(cudaMalloc(&d_wide, q8::act_bytes(ntok, act_cols)), "malloc wide");
        for (int g = 0; g < G; ++g) {
            void* d_act_g = nullptr;
            ck(cudaMalloc(&d_act_g, q8::act_bytes(ntok, w_cols)), "malloc act g");
            q8::quantize(d_x + col0[(size_t) g], ntok, w_cols, act_cols, d_act_g, nullptr);
            q8::gemm(w[(size_t) g].codes(), w[(size_t) g].scales_t, rows, w_cols, d_act_g, ntok,
                     d_ref + (size_t) g * rows, ld, q8::Epilogue::Store, nullptr);
            cudaFree(d_act_g);
        }
        q8::quantize(d_x, ntok, act_cols, act_cols, d_wide, nullptr);
        std::vector<q8::Segment> seg((size_t) G);
        for (int g = 0; g < G; ++g)
            seg[(size_t) g] = {w[(size_t) g].codes(), rows, w[(size_t) g].scales_t, d_seg + (size_t) g * rows, ld,
                               col0[(size_t) g]};
        q8::gemm_segmented(seg.data(), G, w_cols, d_wide, ntok, q8::Epilogue::Store, nullptr);
        ck(cudaDeviceSynchronize(), "sync act_col0");
        std::vector<uint32_t> a((size_t) (ntok * ld)), b((size_t) (ntok * ld));
        ck(cudaMemcpy(a.data(), d_ref, a.size() * 4, cudaMemcpyDeviceToHost), "d2h ref");
        ck(cudaMemcpy(b.data(), d_seg, b.size() * 4, cudaMemcpyDeviceToHost), "d2h seg");
        size_t diff = 0;
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i] != b[i]) ++diff;
        if (diff) {
            std::printf("FAIL act_col0 segmented G=%d [%lld cols] ntok=%lld: %zu/%zu bits differ\n", G,
                        (long long) w_cols, (long long) ntok, diff, a.size());
            std::exit(1);
        }
        std::printf("PASS act_col0 segmented G=%d x[%lld x %lld] plane %lld ntok=%lld: bitwise equal (%zu floats)\n", G,
                    (long long) rows, (long long) w_cols, (long long) act_cols, (long long) ntok, a.size());
        cudaFree(d_x);
        cudaFree(d_ref);
        cudaFree(d_seg);
        cudaFree(d_wide);
        for (int g = 0; g < G; ++g) w[(size_t) g].destroy();
    };
    std::vector<int64_t> ds41;
    for (int g = 0; g < 8; ++g) ds41.push_back((int64_t) g * 4096);
    run_case(257, 8, 4096, 1024, ds41);    // 64x64 kernel path
    run_case(1024, 8, 4096, 1024, ds41);   // persistent kernel path
    run_case(130, 3, 256, 128, {0, 512, 768});   // gaps, plane 1024
}

// Microbench of the segmented act_col0 product under --bench: the 8-slice wo_a batching (8 weight matrices of
// [1024 x 4096] rows x columns reading disjoint 4096-column ranges of one 32768-column activation plane) at the 64x64
// (ntok 257) and persistent (ntok 1024) kernel paths, printed as microseconds per call, ms per chunk, TFLOP/s and
// GB/s of the weight planes read.
void run_bench_act_col0(std::mt19937& rng) {
    const int G = 8;
    const int64_t rows = 1024, w_cols = 4096, act_cols = (int64_t) G * 4096, ld = (int64_t) G * rows;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<GpuWeight> w((size_t) G);
    for (int g = 0; g < G; ++g) {
        std::vector<float> wf((size_t) (rows * w_cols));
        for (float& v : wf) v = dist(rng);
        std::vector<block_q8_0> wb;
        make_q8_0(wf, rows, w_cols, wb);
        w[(size_t) g].init(wb, rows, w_cols);
    }
    const double w_bytes = (double) G * ((double) rows * w_cols + (double) (w_cols / 32) * rows * 2);
    for (int64_t ntok : {257, 1024}) {
        std::vector<float> x((size_t) (ntok * act_cols), 0.25f);
        float* d_x = nullptr;
        float* d_seg = nullptr;
        void* d_wide = nullptr;
        ck(cudaMalloc(&d_x, x.size() * sizeof(float)), "bench x");
        ck(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "bench x up");
        ck(cudaMalloc(&d_seg, (size_t) (ntok * ld) * sizeof(float)), "bench seg");
        ck(cudaMalloc(&d_wide, q8::act_bytes(ntok, act_cols)), "bench wide");
        q8::quantize(d_x, ntok, act_cols, act_cols, d_wide, nullptr);
        std::vector<q8::Segment> seg((size_t) G);
        for (int g = 0; g < G; ++g)
            seg[(size_t) g] = {w[(size_t) g].codes(), rows, w[(size_t) g].scales_t, d_seg + (size_t) g * rows, ld,
                               (int64_t) g * 4096};
        const int warm = 10, iters = 40;
        for (int i = 0; i < warm; ++i)
            q8::gemm_segmented(seg.data(), G, w_cols, d_wide, ntok, q8::Epilogue::Store, nullptr);
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "e0");
        ck(cudaEventCreate(&e1), "e1");
        ck(cudaEventRecord(e0), "r0");
        for (int i = 0; i < iters; ++i)
            q8::gemm_segmented(seg.data(), G, w_cols, d_wide, ntok, q8::Epilogue::Store, nullptr);
        ck(cudaEventRecord(e1), "r1");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "el");
        ms /= iters;
        const double ops = 2.0 * (double) ntok * (double) G * rows * w_cols;
        std::printf("bench act_col0 segmented 8x[1024x4096] ntok=%lld  %8.1f us/call  %.3f ms/chunk  %6.1f TFLOP/s  "
                    "%7.1f GB/s\n", (long long) ntok, ms * 1000.0, ms, ops / (ms * 1e9), w_bytes / (ms * 1e-3) / 1e9);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(d_x);
        cudaFree(d_seg);
        cudaFree(d_wide);
    }
    for (int g = 0; g < G; ++g) w[(size_t) g].destroy();
}

// The int8-row products (the shared expert's gate/up and down at the Qwen4 shapes) at wide windows: every column's rows are
// bitwise the one-column launch's (native_i8row_mmvq's one-column path is the gemv kernel), for windows up to the
// column cap; native_i8row_mmvq_tiles (the tile blocks at every width) at 1 to 8 columns the same, also on a shape with
// a partial last tile and an input width off the gemv's 512 step, and it writes no column past the window; a second
// matrix beside the first in one launch (native_i8row_mmvq_tiles_multi, native_i8row_mmvq_multi) the same.
void test_i8row_window_invariance(std::mt19937& rng) {
    namespace bk = basalt::kernels;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> code(-127, 127);
    struct Sh { const char* name; int M, K; bool wide; };
    const Sh shs[] = {{"shared gate [512x2048]", 512, 2048, true}, {"shared down [2048x512]", 2048, 512, true},
                      {"partial tile [768x520]", 520, 768, false}};
    constexpr int TMAX = 320;
    for (const auto& s : shs) {
        std::vector<uint8_t> w((size_t) s.M * s.K + (size_t) s.M * 4);
        for (size_t i = 0; i < (size_t) s.M * s.K; ++i) w[i] = (uint8_t) (int8_t) code(rng);
        std::vector<float> sc(s.M);
        for (float& v : sc) v = 0.001f + 0.01f * std::abs(dist(rng));
        std::memcpy(w.data() + (size_t) s.M * s.K, sc.data(), (size_t) s.M * 4);
        std::vector<float> hx((size_t) TMAX * s.K);
        for (float& v : hx) v = dist(rng);
        void *dw = nullptr, *dxq = nullptr;
        float *dx = nullptr, *y1 = nullptr;
        ck(cudaMalloc(&dw, w.size()), "i8 w");
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "i8 w up");
        ck(cudaMalloc(&dx, hx.size() * 4), "i8 x");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "i8 x up");
        ck(cudaMalloc(&dxq, bk::native_q8_1_bytes(s.K, TMAX)), "i8 xq");
        bk::native_quantize_q8_1(dx, dxq, s.K, TMAX, st);
        ck(cudaMalloc(&y1, (size_t) TMAX * s.M * 4), "i8 y");
        const size_t colb = bk::native_q8_1_bytes(s.K, 1);
        for (int c = 0; c < TMAX; ++c)
            bk::native_i8row_mmvq(dw, (const char*) dxq + (size_t) c * colb, y1 + (size_t) c * s.M, s.K, s.M, 1, st);
        std::vector<float> ref((size_t) TMAX * s.M), got((size_t) TMAX * s.M);
        ck(cudaMemcpyAsync(ref.data(), y1, ref.size() * 4, cudaMemcpyDeviceToHost, st), "i8 ref");
        ck(cudaStreamSynchronize(st), "i8 sync");
        for (int T : {4, 16, 17, 31, 32, 33, 64, 65, 96, 127, 128, 129, 192, 242, 255, 256, 257, 320}) {
            if (!s.wide) break;
            ck(cudaMemsetAsync(y1, 0xff, (size_t) TMAX * s.M * 4, st), "i8 clear");
            bk::native_i8row_mmvq(dw, dxq, y1, s.K, s.M, T, st);
            ck(cudaMemcpyAsync(got.data(), y1, (size_t) T * s.M * 4, cudaMemcpyDeviceToHost, st), "i8 got");
            ck(cudaStreamSynchronize(st), "i8 sync");
            if (std::memcmp(ref.data(), got.data(), (size_t) T * s.M * 4) != 0) {
                std::printf("FAIL native_i8row_mmvq %s T=%d: not bitwise the one-column launches\n", s.name, T);
                std::exit(1);
            }
        }
        for (int T = 1; T <= 8; ++T) {
            ck(cudaMemsetAsync(y1, 0xff, (size_t) TMAX * s.M * 4, st), "i8 clear");
            bk::native_i8row_mmvq_tiles(dw, dxq, y1, s.K, s.M, T, st);
            ck(cudaMemcpyAsync(got.data(), y1, (size_t) (T + 1) * s.M * 4, cudaMemcpyDeviceToHost, st), "i8 got");
            ck(cudaStreamSynchronize(st), "i8 sync");
            if (std::memcmp(ref.data(), got.data(), (size_t) T * s.M * 4) != 0) {
                std::printf("FAIL native_i8row_mmvq_tiles %s T=%d: not bitwise the one-column launches\n", s.name, T);
                std::exit(1);
            }
            const auto* past = reinterpret_cast<const uint8_t*>(got.data() + (size_t) T * s.M);
            for (size_t i = 0; i < (size_t) s.M * 4; ++i)
                if (past[i] != 0xff) {
                    std::printf("FAIL native_i8row_mmvq_tiles %s T=%d: wrote column %d\n", s.name, T, T);
                    std::exit(1);
                }
        }
        std::printf("PASS native_i8row_mmvq %s T up to %d, native_i8row_mmvq_tiles T 1..8: bitwise one column each\n", s.name,
                    s.wide ? TMAX : 1);
        // a second matrix of the same input (its rows off the tile step) beside the first in one launch: each matrix's
        // columns bitwise its own one-column launches, and no column past the window
        const int M2 = s.M + 8;
        std::vector<uint8_t> w2((size_t) M2 * s.K + (size_t) M2 * 4);
        for (size_t i = 0; i < (size_t) M2 * s.K; ++i) w2[i] = (uint8_t) (int8_t) code(rng);
        for (int r = 0; r < M2; ++r) {
            const float v = 0.001f + 0.01f * std::abs(dist(rng));
            std::memcpy(w2.data() + (size_t) M2 * s.K + (size_t) r * 4, &v, 4);
        }
        void* dw2 = nullptr;
        float* y2 = nullptr;
        ck(cudaMalloc(&dw2, w2.size()), "i8 w2");
        ck(cudaMemcpy(dw2, w2.data(), w2.size(), cudaMemcpyHostToDevice), "i8 w2 up");
        ck(cudaMalloc(&y2, (size_t) TMAX * M2 * 4), "i8 y2");
        for (int c = 0; c < TMAX; ++c)
            bk::native_i8row_mmvq(dw2, (const char*) dxq + (size_t) c * colb, y2 + (size_t) c * M2, s.K, M2, 1, st);
        std::vector<float> ref2((size_t) TMAX * M2), got2((size_t) TMAX * M2);
        ck(cudaMemcpyAsync(ref2.data(), y2, ref2.size() * 4, cudaMemcpyDeviceToHost, st), "i8 ref2");
        auto pair_check = [&](int T, bool tiles) {
            const char* fn = tiles ? "native_i8row_mmvq_tiles_multi" : "native_i8row_mmvq_multi";
            ck(cudaMemsetAsync(y1, 0xff, (size_t) TMAX * s.M * 4, st), "i8 clear");
            ck(cudaMemsetAsync(y2, 0xff, (size_t) TMAX * M2 * 4, st), "i8 clear2");
            const bk::I8RowMat m[2] = {{dw, y1, s.M}, {dw2, y2, M2}};
            if (tiles) bk::native_i8row_mmvq_tiles_multi(m, 2, dxq, s.K, T, st);
            else bk::native_i8row_mmvq_multi(m, 2, dxq, s.K, T, st);
            const int cols = std::min(T + 1, TMAX);
            ck(cudaMemcpyAsync(got.data(), y1, (size_t) cols * s.M * 4, cudaMemcpyDeviceToHost, st), "i8 got");
            ck(cudaMemcpyAsync(got2.data(), y2, (size_t) cols * M2 * 4, cudaMemcpyDeviceToHost, st), "i8 got2");
            ck(cudaStreamSynchronize(st), "i8 sync");
            if (std::memcmp(ref.data(), got.data(), (size_t) T * s.M * 4) != 0 ||
                std::memcmp(ref2.data(), got2.data(), (size_t) T * M2 * 4) != 0) {
                std::printf("FAIL %s %s + %d rows T=%d: not bitwise the one-column launches\n", fn, s.name, M2, T);
                std::exit(1);
            }
            if (T == TMAX) return;
            const auto* p1 = reinterpret_cast<const uint8_t*>(got.data() + (size_t) T * s.M);
            const auto* p2 = reinterpret_cast<const uint8_t*>(got2.data() + (size_t) T * M2);
            for (size_t i = 0; i < (size_t) M2 * 4; ++i)
                if ((i < (size_t) s.M * 4 && p1[i] != 0xff) || p2[i] != 0xff) {
                    std::printf("FAIL %s %s + %d rows T=%d: wrote column %d\n", fn, s.name, M2, T, T);
                    std::exit(1);
                }
        };
        for (int T = 1; T <= 8; ++T) pair_check(T, true);
        for (int T : {1, 2, 3, 4, 8, 16, 17, 64, 129, 320}) pair_check(T, false);
        std::printf("PASS native_i8row_mmvq_tiles_multi T 1..8, native_i8row_mmvq_multi T 1..320 %s + %d rows: bitwise one "
                    "column each\n", s.name, M2);
        cudaFree(dw2); cudaFree(y2);
        cudaFree(dw); cudaFree(dxq); cudaFree(dx); cudaFree(y1);
    }
    cudaStreamDestroy(st);
}

void test_q8_planes_mmvq_parity(std::mt19937& rng) {
    namespace bk = basalt::kernels;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    struct Sh { const char* name; int M, K; };
    const Sh shs[] = {{"w.proj [8664x2304]", 8664, 2304}, {"w.out [2304x3072]", 2304, 3072}, {"lm_head [65536x2304]", 65536, 2304},
                      {"shared gate [512x2048]", 512, 2048}, {"shared down [2048x512]", 2048, 512}};
    constexpr int TMAX = 128;
    for (const auto& s : shs) {
        std::vector<float> wf((size_t) s.M * s.K);
        for (float& v : wf) v = dist(rng);
        std::vector<block_q8_0> wb;
        make_q8_0(wf, s.M, s.K, wb);
        const size_t bytes = wb.size() * sizeof(block_q8_0);
        std::vector<float> hx((size_t) TMAX * s.K);
        for (float& v : hx) v = dist(rng);
        void *draw = nullptr, *dpl = nullptr, *dxq = nullptr;
        float *dx = nullptr, *y0 = nullptr, *y1 = nullptr;
        ck(cudaMalloc(&draw, bytes), "raw");
        ck(cudaMemcpy(draw, wb.data(), bytes, cudaMemcpyHostToDevice), "cpy raw");
        ck(cudaMalloc(&dpl, bytes), "pl");
        bk::wgemm::q8_planes(draw, s.M, s.K, dpl, st);
        ck(cudaMalloc(&dx, hx.size() * sizeof(float)), "dx");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy dx");
        ck(cudaMalloc(&dxq, bk::native_q8_1_bytes(s.K, TMAX)), "dxq");
        bk::native_quantize_q8_1(dx, dxq, s.K, TMAX, st);
        ck(cudaMalloc(&y0, (size_t) 8 * s.M * sizeof(float)), "y0");
        ck(cudaMalloc(&y1, (size_t) TMAX * s.M * sizeof(float)), "y1");
        const size_t q81_col_bytes = bk::native_q8_1_bytes(s.K, 1);
        std::vector<float> single_ref((size_t) TMAX * s.M);
        for (int c = 0; c < TMAX; ++c) {
            bk::native_q8_planes_mmvq(dpl, static_cast<const char*>(dxq) + (size_t) c * q81_col_bytes, y1 + (size_t) c * s.M, s.K, s.M, 1, st);
        }
        ck(cudaStreamSynchronize(st), "sync single ref");
        ck(cudaMemcpy(single_ref.data(), y1, single_ref.size() * 4, cudaMemcpyDeviceToHost), "d2h single ref");
        for (int T = 1; T <= TMAX; ++T) {
            if (T > 8 && T != 9 && T != 15 && T != 16 && T != 17 && T != 24 && T != 25 && T != 31 && T != 32 && T != 33 && T != 48 && T != 49 && T != 63 && T != 64 && T != 65 && T != 96 && T != 97 && T != 127 && T != 128) continue;
            bk::native_q8_planes_mmvq(dpl, dxq, y1, s.K, s.M, T, st);
            if (T <= 8) bk::native_q8_0_mmvq(draw, dxq, y0, s.K, s.M, T, st);
            ck(cudaStreamSynchronize(st), "sync mmvq");
            std::vector<float> b((size_t) T * s.M);
            ck(cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost), "d2h b");
            if (std::memcmp(single_ref.data(), b.data(), b.size() * sizeof(float)) != 0) {
                size_t bad = 0, first = 0;
                for (size_t i = 0; i < b.size(); ++i)
                    if (std::memcmp(&single_ref[i], &b[i], 4) != 0) { if (!bad) first = i; ++bad; }
                std::printf("FAIL native_q8_planes_mmvq row-invariance %s T=%d (not bitwise identical to T=1): %zu differ, first col %zu row %zu: %.9g vs %.9g\n",
                            s.name, T, bad, first / s.M, first % s.M, single_ref[first], b[first]);
                std::exit(1);
            }
            if (T <= 8) {
                std::vector<float> a((size_t) T * s.M);
                ck(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost), "d2h a");
                double max_abs = 0.0, max_ref = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    max_abs = std::max(max_abs, std::abs((double) a[i] - (double) b[i]));
                    max_ref = std::max(max_ref, std::abs((double) a[i]));
                }
                const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
                if (rel > 1e-5) {
                    std::printf("FAIL native_q8_planes_mmvq %s T=%d max_abs=%.3e rel=%.3e\n", s.name, T, max_abs, rel);
                    std::exit(1);
                }
            }
        }
        std::printf("PASS native_q8_planes_mmvq %s T=1..128: bitwise row-invariant & matches native_q8_0_mmvq (rel <= 1e-5)\n", s.name);
        if (s.M == 8664) {
            bk::Q80Segments sg0, sg1;
            sg0.n = sg1.n = 3;
            sg0.row0[0] = sg1.row0[0] = 0;    sg0.n_out[0] = sg1.n_out[0] = 6552;
            sg0.row0[1] = sg1.row0[1] = 6552; sg0.n_out[1] = sg1.n_out[1] = 1056;
            sg0.row0[2] = sg1.row0[2] = 7608; sg0.n_out[2] = sg1.n_out[2] = 1056;
            for (int k = 0; k < 3; ++k) sg0.x[k] = sg1.x[k] = dxq;
            sg0.y[0] = y0; sg0.y[1] = y0 + 8 * 6552; sg0.y[2] = y0 + 8 * 7608;
            sg1.y[0] = y1; sg1.y[1] = y1 + TMAX * 6552; sg1.y[2] = y1 + TMAX * 7608;
            std::vector<float> seg_ref((size_t) TMAX * s.M);
            for (int c = 0; c < TMAX; ++c) {
                bk::Q80Segments sgc = sg1;
                for (int k = 0; k < 3; ++k) sgc.x[k] = static_cast<const char*>(dxq) + (size_t) c * q81_col_bytes;
                sgc.y[0] = y1 + (size_t) c * 6552;
                sgc.y[1] = y1 + TMAX * 6552 + (size_t) c * 1056;
                sgc.y[2] = y1 + TMAX * 7608 + (size_t) c * 1056;
                bk::native_q8_planes_mmvq_segments(dpl, s.M, sgc, s.K, 1, st);
            }
            ck(cudaStreamSynchronize(st), "sync seg ref");
            ck(cudaMemcpy(seg_ref.data(), y1, seg_ref.size() * 4, cudaMemcpyDeviceToHost), "d2h seg ref");
            for (int T = 1; T <= TMAX; ++T) {
                if (T > 8 && T != 9 && T != 15 && T != 16 && T != 17 && T != 24 && T != 25 && T != 31 && T != 32 && T != 33 && T != 48 && T != 49 && T != 63 && T != 64 && T != 65 && T != 96 && T != 97 && T != 127 && T != 128) continue;
                if (T <= 8) bk::native_q8_0_mmvq_segments(draw, sg0, s.K, T, st);
                bk::native_q8_planes_mmvq_segments(dpl, s.M, sg1, s.K, T, st);
                ck(cudaStreamSynchronize(st), "sync seg");
                std::vector<float> b((size_t) TMAX * s.M);
                ck(cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost), "d2h sb");
                std::vector<float> a;
                if (T <= 8) {
                    a.resize((size_t) 8 * s.M);
                    ck(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost), "d2h sa");
                }
                auto check_range = [&](size_t off_ref, size_t off_a, size_t cnt, const char* tag) {
                    if (std::memcmp(seg_ref.data() + off_ref, b.data() + off_ref, cnt * sizeof(float)) != 0) {
                        std::printf("FAIL seg row-invariance %s T=%d (not bitwise identical to T=1)\n", tag, T);
                        std::exit(1);
                    }
                    if (T <= 8) {
                        double ma = 0.0, mr = 0.0;
                        for (size_t i = 0; i < cnt; ++i) {
                            ma = std::max(ma, std::abs((double) a[off_a + i] - (double) b[off_ref + i]));
                            mr = std::max(mr, std::abs((double) a[off_a + i]));
                        }
                        if ((mr > 0.0 ? ma / mr : ma) > 1e-5) {
                            std::printf("FAIL seg %s T=%d rel=%.3e\n", tag, T, mr > 0.0 ? ma / mr : ma);
                            std::exit(1);
                        }
                    }
                };
                check_range(0, 0, (size_t) T * 6552, "Q");
                check_range(TMAX * 6552, 8 * 6552, (size_t) T * 1056, "K");
                check_range(TMAX * 7608, 8 * 7608, (size_t) T * 1056, "V");
            }
            std::printf("PASS native_q8_planes_mmvq_segments [6552,1056,1056]x2304 T=1..128: bitwise row-invariant & matches (rel <= 1e-5)\n");
        }
        cudaFree(draw); cudaFree(dpl); cudaFree(dx); cudaFree(dxq); cudaFree(y0); cudaFree(y1);
    }
    cudaStreamDestroy(st);
}

void run_bench(std::mt19937& rng) {
    struct Shape {
        const char* name;
        int64_t ntok, rows, cols;
    };
    const Shape shapes[] = {
        {"w.proj fused [8664x2304] T=4096", 4096, 8664, 2304},
        {"w.proj Q     [6552x2304] T=4096", 4096, 6552, 2304},
        {"w.proj K/V   [1056x2304] T=4096", 4096, 1056, 2304},
        {"w.out        [2304x3072] T=4096", 4096, 2304, 3072},
        {"w.proj fused [8664x2304] T=2048", 2048, 8664, 2304},
        {"w.out        [2304x3072] T=2048", 2048, 2304, 3072},
        {"q4 GDN qkv / attn q [8192x2048] T=4096", 4096, 8192, 2048},
        {"q4 GDN z            [4096x2048] T=4096", 4096, 4096, 2048},
        {"q4 GDN out / attn o [2048x4096] T=4096", 4096, 2048, 4096},
        {"q4 attn k, v        [512x2048]  T=4096", 4096, 512, 2048},
        {"q4 shared down      [2048x512]  T=4096", 4096, 2048, 512},
        {"q4 hc down          [256x8192]  T=4096", 4096, 256, 8192},
        {"q4 hc up            [8192x256]  T=4096", 4096, 8192, 256},
    };
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");

    for (const auto& s : shapes) {
        std::vector<float> x((size_t) (s.ntok * s.cols), 0.25f);
        std::vector<float> wf((size_t) (s.rows * s.cols));
        for (float& v : wf) v = dist(rng);
        std::vector<block_q8_0> wb;
        make_q8_0(wf, s.rows, s.cols, wb);
        GpuWeight gw;
        gw.init(wb, s.rows, s.cols);

        void* d_raw = nullptr;
        const size_t pad = basalt::prefill::mmq::read_past_bytes(8, s.cols);
        ck(cudaMalloc(&d_raw, wb.size() * sizeof(block_q8_0) + pad), "raw");
        ck(cudaMemset(d_raw, 0, wb.size() * sizeof(block_q8_0) + pad), "zero raw");
        ck(cudaMemcpy(d_raw, wb.data(), wb.size() * sizeof(block_q8_0), cudaMemcpyHostToDevice), "cpy raw");

        float *d_x = nullptr, *d_y = nullptr;
        void *d_act = nullptr, *d_q81 = nullptr;
        int32_t *d_bounds = nullptr, *d_ids = nullptr;
        ck(cudaMalloc(&d_x, x.size() * sizeof(float)), "x");
        ck(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x");
        ck(cudaMalloc(&d_act, q8::act_bytes(s.ntok, s.cols)), "act");
        ck(cudaMalloc(&d_q81, basalt::prefill::mmq::q8_bytes(s.ntok, s.cols)), "q81");
        ck(cudaMalloc(&d_y, (size_t) (s.ntok * s.rows) * sizeof(float)), "y");
        ck(cudaMalloc(&d_bounds, 2 * sizeof(int32_t)), "bounds");
        ck(cudaMalloc(&d_ids, (size_t) s.ntok * sizeof(int32_t)), "ids");
        const int32_t hb[2] = {0, (int32_t) s.ntok};
        ck(cudaMemcpy(d_bounds, hb, sizeof(hb), cudaMemcpyHostToDevice), "cpy bounds");
        basalt::prefill::mmq::iota(d_ids, s.ntok, nullptr);

        q8::quantize(d_x, s.ntok, s.cols, s.cols, d_act, nullptr);
        basalt::prefill::mmq::quantize(d_x, nullptr, d_q81, 8, s.cols, s.cols, s.ntok, nullptr);
        basalt::prefill::mmq::Context mmq_ctx;
        basalt::prefill::mmq::Product prod{};
        prod.w = d_raw;
        prod.type = 8;
        prod.w_rows = s.rows;
        prod.w_cols = s.cols;
        prod.expert_bytes = wb.size() * sizeof(block_q8_0);
        prod.n = 1;
        prod.xq = d_q81;
        prod.bounds = d_bounds;
        prod.ids = d_ids;
        prod.total_rows = s.ntok;
        prod.max_rows = s.ntok;
        prod.dst = d_y;
        prod.ld_dst = s.rows;

        const int warm = 10, iters = 40;
        for (int i = 0; i < warm; ++i)
            q8::gemm(gw.codes(), gw.scales_t, s.rows, s.cols, d_act, s.ntok, d_y, s.rows, q8::Epilogue::Store, nullptr);
        ck(cudaEventRecord(e0), "r0");
        for (int i = 0; i < iters; ++i)
            q8::gemm(gw.codes(), gw.scales_t, s.rows, s.cols, d_act, s.ntok, d_y, s.rows, q8::Epilogue::Store, nullptr);
        ck(cudaEventRecord(e1), "r1");
        ck(cudaEventSynchronize(e1), "sync");
        float ms_q8 = 0.0f;
        ck(cudaEventElapsedTime(&ms_q8, e0, e1), "el");
        ms_q8 /= iters;
        {   // the product's bits, to compare two builds of the kernel
            std::vector<float> y((size_t) (s.ntok * s.rows));
            ck(cudaMemcpy(y.data(), d_y, y.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy y");
            uint64_t h = 1469598103934665603ull;
            for (float v : y) { uint32_t u; std::memcpy(&u, &v, 4); h = (h ^ u) * 1099511628211ull; }
            std::printf("  y hash %016llx\n", (unsigned long long) h);
        }

        for (int i = 0; i < warm; ++i) mmq_ctx.run(prod, nullptr);
        ck(cudaEventRecord(e0), "r0");
        for (int i = 0; i < iters; ++i) mmq_ctx.run(prod, nullptr);
        ck(cudaEventRecord(e1), "r1");
        ck(cudaEventSynchronize(e1), "sync");
        float ms_mmq = 0.0f;
        ck(cudaEventElapsedTime(&ms_mmq, e0, e1), "el");
        ms_mmq /= iters;

        // Quantize cost
        for (int i = 0; i < warm; ++i) q8::quantize(d_x, s.ntok, s.cols, s.cols, d_act, nullptr);
        ck(cudaEventRecord(e0), "r0");
        for (int i = 0; i < iters; ++i) q8::quantize(d_x, s.ntok, s.cols, s.cols, d_act, nullptr);
        ck(cudaEventRecord(e1), "r1");
        ck(cudaEventSynchronize(e1), "sync");
        float ms_quant = 0.0f;
        ck(cudaEventElapsedTime(&ms_quant, e0, e1), "el");
        ms_quant /= iters;

        const double ops = 2.0 * (double) s.ntok * (double) s.rows * (double) s.cols;
        const double tops_q8 = ops / (ms_q8 * 1e9);
        const double tops_mmq = ops / (ms_mmq * 1e9);
        std::printf("%-34s  q8=%6.1f us (%5.1f TOP/s)  mmq=%6.1f us (%5.1f TOP/s)  speedup=%.2fx  quant=%.1f us\n",
                    s.name, ms_q8 * 1000.0, tops_q8, ms_mmq * 1000.0, tops_mmq, ms_mmq / ms_q8, ms_quant * 1000.0);

        cudaFree(d_raw);
        cudaFree(d_x);
        cudaFree(d_act);
        cudaFree(d_q81);
        cudaFree(d_y);
        cudaFree(d_bounds);
        cudaFree(d_ids);
        gw.destroy();
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

// Decode-window projections through Q8_0 planes (native_q8_planes_mmvq) at the batch round's row counts.
void run_bench_planes(std::mt19937& rng) {
    namespace bk = basalt::kernels;
    struct Sh { const char* name; int M, K; };
    const Sh shs[] = {{"w.proj [8664x2304]", 8664, 2304}, {"w.out [2304x3072]", 2304, 3072}, {"lm_head [200064x2304]", 200064, 2304},
                      {"shared gate [512x2048]", 512, 2048}, {"shared down [2048x512]", 2048, 512}};
    const int Ts[] = {1, 2, 3, 4, 8, 16, 32, 64, 96, 128};
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    for (const auto& s : shs) {
        std::vector<float> wf((size_t) s.M * s.K);
        for (float& v : wf) v = dist(rng);
        std::vector<block_q8_0> wb;
        make_q8_0(wf, s.M, s.K, wb);
        const size_t bytes = wb.size() * sizeof(block_q8_0);
        std::vector<float> hx((size_t) 128 * s.K);
        for (float& v : hx) v = dist(rng);
        void *draw = nullptr, *dpl = nullptr, *dxq = nullptr;
        float *dx = nullptr, *y = nullptr;
        ck(cudaMalloc(&draw, bytes), "raw");
        ck(cudaMemcpy(draw, wb.data(), bytes, cudaMemcpyHostToDevice), "cpy raw");
        ck(cudaMalloc(&dpl, bytes), "pl");
        bk::wgemm::q8_planes(draw, s.M, s.K, dpl, st);
        ck(cudaMalloc(&dx, hx.size() * sizeof(float)), "dx");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy dx");
        ck(cudaMalloc(&dxq, bk::native_q8_1_bytes(s.K, 128)), "dxq");
        bk::native_quantize_q8_1(dx, dxq, s.K, 128, st);
        ck(cudaMalloc(&y, (size_t) 128 * s.M * sizeof(float)), "y");
        std::printf("%-24s", s.name);
        for (const int T : Ts) {
            for (int i = 0; i < 5; ++i) bk::native_q8_planes_mmvq(dpl, dxq, y, s.K, s.M, T, st);
            ck(cudaEventRecord(e0, st), "r0");
            for (int i = 0; i < 50; ++i) bk::native_q8_planes_mmvq(dpl, dxq, y, s.K, s.M, T, st);
            ck(cudaEventRecord(e1, st), "r1");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "el");
            std::printf("  T=%d %.1f us", T, ms * 1000.0f / 50);
        }
        std::printf("\n");
        cudaFree(draw); cudaFree(dpl); cudaFree(dx); cudaFree(dxq); cudaFree(y);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(st);
}

}  // namespace

// from_q8_0 (rows [row0, row0 + n) of ggml blocks) must give the bytes of q8_planes + transpose_scales over those rows,
// tail padding zero; quantize_h over FP16 / BF16 rows the bytes of quantize over the widened floats.
void test_native_entry(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int64_t rows = 300, cols = 640, row0 = 44, n = 202;
    std::vector<float> wf((size_t) (rows * cols));
    for (float& v : wf) v = dist(rng);
    std::vector<block_q8_0> wb;
    make_q8_0(wf, rows, cols, wb);
    std::vector<block_q8_0> sub(wb.begin() + row0 * (cols / 32), wb.begin() + (row0 + n) * (cols / 32));
    GpuWeight gw;
    gw.init(sub, n, cols);
    void* d_raw = nullptr;
    int8_t* d_codes = nullptr;
    uint16_t* d_sc = nullptr;
    const size_t scb = q8::scale_plane_bytes(n, cols);
    ck(cudaMalloc(&d_raw, wb.size() * sizeof(block_q8_0)), "malloc raw");
    ck(cudaMemcpy(d_raw, wb.data(), wb.size() * sizeof(block_q8_0), cudaMemcpyHostToDevice), "cpy raw");
    ck(cudaMalloc(&d_codes, (size_t) (n * cols)), "malloc codes");
    ck(cudaMalloc(&d_sc, scb), "malloc sc");
    ck(cudaMemset(d_sc, 0x5a, scb), "memset sc");
    q8::from_q8_0(d_raw, row0, n, cols, d_codes, d_sc, nullptr);
    ck(cudaDeviceSynchronize(), "sync from_q8_0");
    std::vector<uint8_t> a((size_t) (n * cols)), b((size_t) (n * cols)), sa(scb), sb(scb);
    ck(cudaMemcpy(a.data(), d_codes, a.size(), cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(b.data(), gw.codes(), b.size(), cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(sa.data(), d_sc, scb, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(sb.data(), gw.scales_t, scb, cudaMemcpyDeviceToHost), "d2h");
    if (a != b || sa != sb) {
        std::printf("FAIL: from_q8_0 differs from q8_planes + transpose_scales\n");
        std::exit(1);
    }
    cudaFree(d_raw); cudaFree(d_codes); cudaFree(d_sc);
    gw.destroy();

    const int64_t tok = 37, k = 448;
    for (int bf = 0; bf < 2; ++bf) {
        std::vector<uint16_t> h((size_t) (tok * k));
        std::vector<float> w((size_t) (tok * k));
        for (size_t i = 0; i < h.size(); ++i) {
            const float v = dist(rng) * 8.0f;
            if (bf) {
                uint32_t u; std::memcpy(&u, &v, 4); h[i] = (uint16_t) (u >> 16);
                const uint32_t back = (uint32_t) h[i] << 16; std::memcpy(&w[i], &back, 4);
            } else {
                const __half hv = __float2half(v); std::memcpy(&h[i], &hv, 2); w[i] = __half2float(hv);
            }
        }
        if (bf == 0) h[5] = 0, w[5] = 0.0f;
        uint16_t* d_h = nullptr; float* d_w = nullptr; void* d_a1 = nullptr; void* d_a2 = nullptr;
        const size_t ab = q8::act_bytes(tok, k);
        ck(cudaMalloc(&d_h, h.size() * 2), "m"); ck(cudaMalloc(&d_w, w.size() * 4), "m");
        ck(cudaMalloc(&d_a1, ab), "m"); ck(cudaMalloc(&d_a2, ab), "m");
        // Distinct sentinels expose any scale padding left untouched by either producer.
        ck(cudaMemset(d_a1, 0xaa, ab), "poison"); ck(cudaMemset(d_a2, 0xbb, ab), "poison");
        ck(cudaMemcpy(d_h, h.data(), h.size() * 2, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "c");
        q8::quantize_h(d_h, bf != 0, tok, k, k, d_a1, nullptr);
        q8::quantize(d_w, tok, k, k, d_a2, nullptr);
        std::vector<uint8_t> x1(ab), x2(ab);
        ck(cudaMemcpy(x1.data(), d_a1, ab, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(x2.data(), d_a2, ab, cudaMemcpyDeviceToHost), "d2h");
        // the scalar kernel: rows k + 1 apart (not 8-byte aligned)
        std::vector<uint16_t> hp((size_t) (tok * (k + 1)));
        for (int64_t t = 0; t < tok; ++t) std::memcpy(&hp[(size_t) (t * (k + 1))], &h[(size_t) (t * k)], (size_t) k * 2);
        uint16_t* d_hp = nullptr; void* d_a3 = nullptr;
        ck(cudaMalloc(&d_hp, hp.size() * 2), "m"); ck(cudaMalloc(&d_a3, ab), "m"); ck(cudaMemset(d_a3, 0xcc, ab), "poison");
        ck(cudaMemcpy(d_hp, hp.data(), hp.size() * 2, cudaMemcpyHostToDevice), "c");
        q8::quantize_h(d_hp, bf != 0, tok, k, k + 1, d_a3, nullptr);
        std::vector<uint8_t> x3(ab);
        ck(cudaMemcpy(x3.data(), d_a3, ab, cudaMemcpyDeviceToHost), "d2h");
        cudaFree(d_hp); cudaFree(d_a3);
        const int64_t stride = q8::act_scale_ld(tok);
        for (int64_t b = 0; b < k / 32; ++b) {
            const auto start = x2.begin() + tok * k + (b * stride + tok) * 4;
            if (std::any_of(start, start + (stride - tok) * 4, [](uint8_t v) { return v != 0; })) {
                std::printf("FAIL: nonzero activation scale padding in block %lld\n", (long long) b);
                std::exit(1);
            }
        }
        if (x1 != x2 || x3 != x2) {
            std::printf("FAIL: quantize_h (%s) differs from quantize of the widened rows\n", bf ? "bf16" : "fp16");
            std::exit(1);
        }
        cudaFree(d_h); cudaFree(d_w); cudaFree(d_a1); cudaFree(d_a2);
    }
    std::printf("PASS native entry: from_q8_0 rows [%lld, %lld) and quantize_h fp16/bf16 bitwise\n", (long long) row0,
                (long long) (row0 + n));
}

// StoreBF16 must write the bits of Store's FP32 rounded to nearest-even BF16, at a BF16 row stride, both kernels
void test_store_bf16(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int64_t ntok : {37, 4096}) {   // the 64x64 and the 128x128 kernel
        const int64_t rows = 4096, cols = 2048, ld = rows + 6;
        std::vector<float> x((size_t) (ntok * cols)), wf((size_t) (rows * cols));
        for (float& v : x) v = dist(rng);
        for (float& v : wf) v = dist(rng);
        std::vector<block_q8_0> wb;
        make_q8_0(wf, rows, cols, wb);
        GpuWeight gw;
        gw.init(wb, rows, cols);
        float *d_x = nullptr, *d_y = nullptr; void* d_act = nullptr; uint16_t* d_b = nullptr;
        ck(cudaMalloc(&d_x, x.size() * 4), "m"); ck(cudaMalloc(&d_y, (size_t) (ntok * rows) * 4), "m");
        ck(cudaMalloc(&d_act, q8::act_bytes(ntok, cols)), "m"); ck(cudaMalloc(&d_b, (size_t) (ntok * ld) * 2), "m");
        ck(cudaMemset(d_b, 0x7f, (size_t) (ntok * ld) * 2), "z");
        ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "c");
        q8::quantize(d_x, ntok, cols, cols, d_act, nullptr);
        q8::gemm(gw.codes(), gw.scales_t, rows, cols, d_act, ntok, d_y, rows, q8::Epilogue::Store, nullptr);
        q8::gemm(gw.codes(), gw.scales_t, rows, cols, d_act, ntok, reinterpret_cast<float*>(d_b), ld,
                 q8::Epilogue::StoreBF16, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> y((size_t) (ntok * rows));
        std::vector<uint16_t> b((size_t) (ntok * ld));
        ck(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(b.data(), d_b, b.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        int bad = 0;
        for (int64_t t = 0; t < ntok; ++t) {
            for (int64_t r = 0; r < rows; ++r) {
                uint32_t u; std::memcpy(&u, &y[(size_t) (t * rows + r)], 4);
                const uint16_t want = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
                bad += b[(size_t) (t * ld + r)] != want;
            }
            for (int64_t r = rows; r < ld; ++r) bad += b[(size_t) (t * ld + r)] != 0x7f7f;
        }
        if (bad) {
            std::printf("FAIL: StoreBF16 T=%lld: %d values differ from Store rounded to BF16\n", (long long) ntok, bad);
            std::exit(1);
        }
        cudaFree(d_x); cudaFree(d_y); cudaFree(d_act); cudaFree(d_b);
        gw.destroy();
        std::printf("PASS StoreBF16 [%lld x %lld x %lld]: Store's FP32 rounded to BF16, bitwise\n", (long long) ntok,
                    (long long) rows, (long long) cols);
    }
}

int main(int argc, char** argv) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major < 12) {
        std::printf("SKIP: requires Blackwell (sm_120+)\n");
        return 77;
    }
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    std::mt19937 rng(42);
    test_case(rng, 1, 18, 64, false);
    test_case(rng, 7, 66, 192, false);
    test_case(rng, 63, 64, 128, true, 4);
    test_case(rng, 65, 130, 320, true, 2);
    test_case(rng, 130, 1056, 2304, false);
    test_case(rng, 130, 2304, 3072, true);
    test_case(rng, 257, 6552, 2304, false);
    test_invariance_and_segmented(rng);
    test_act_col0_segmented(rng);
    test_q8_planes_mmvq_parity(rng);
    test_i8row_window_invariance(rng);
    test_native_entry(rng);
    test_store_bf16(rng);
    // Fresh allocations keep unwritten scale padding visible to Compute Sanitizer Initcheck.
    // Exercise a two-float tail and a final partial K tile, then nearly two rounds of 128x128 tiles.
    std::mt19937 tails(43);
    test_case(tails, 126, 128, 192, false);
    test_case(tails, 1025, std::max(1, 2 * prop.multiProcessorCount / 9) * 128, 512, false);
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) { run_bench(rng); run_bench_act_col0(rng); }
        if (std::strcmp(argv[i], "--bench-planes") == 0) run_bench_planes(rng);
    }
    std::printf("ALL Q8 GEMM TESTS PASSED\n");
    return 0;
}
