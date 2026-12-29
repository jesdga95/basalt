// tests/kernels/moe_fp4_ada_test.cpp - the NVFP4 expert product of builds below sm_100 (src/prefill/moe_fp4_ada.cuh).
//   - every UE4M3 scale byte with every E2M1 code at every place of a sub-block, read back through one-hot int8 rows,
//     against the dequantized values of the format (within half an int8 step per row);
//   - a 2,048-wide product of random NVFP4 weights and symmetric int8 activations against double precision;
//   - quantize_tokens() + run() accuracy (NRMSE vs FP64) and row-count invariance (exact bitwise match);
// --bench: us a call and TFLOP/s of that product at 4,096 rows (including weight dequantization).
// Exit 77 without a card or in an sm_100+ build.
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace fp4 = basalt::prefill::fp4;

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

namespace {

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { CK(cudaMalloc(&p, n)); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

double scale_value(int b) {
    const int a = b & 127, e = a >> 3, m = a & 7;
    if (a == 127) return 0.0;
    return e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
}
double code_value(int c) {
    static const double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return c & 8 ? -v[c & 7] : v[c & 7];
}

struct Nvfp4Weights {
    int64_t rows, cols;
    std::vector<uint8_t> blob;
    std::vector<double> val;
    Nvfp4Weights(int64_t r, int64_t c) : rows(r), cols(c), blob((size_t) (r * (c / 64) * 36)), val((size_t) (r * c)) {}
    void set_sub(int64_t row, int64_t sub, int scale, const int* codes) {
        uint8_t* b = blob.data() + (row * (cols / 64) + sub / 4) * 36;
        b[sub % 4] = (uint8_t) scale;
        for (int i = 0; i < 8; ++i) b[4 + (sub % 4) * 8 + i] = (uint8_t) (codes[i] | codes[i + 8] << 4);
        for (int i = 0; i < 16; ++i) val[(size_t) (row * cols + sub * 16 + i)] = scale_value(scale) * code_value(codes[i]);
    }
};

std::vector<float> product(const Nvfp4Weights& w, const Dev& blob, const Dev& act, const Dev& gs, int64_t t0, int64_t n) {
    const int32_t bh[2] = {0, (int32_t) n};
    Dev bounds(8), out((size_t) (n * w.rows) * 4);
    CK(cudaMemcpy(bounds.p, bh, 8, cudaMemcpyHostToDevice));
    fp4::Product p;
    p.blob[0] = static_cast<const uint8_t*>(blob.p);
    p.w_rows = w.rows;
    p.w_cols = w.cols;
    p.n = 1;
    p.a4 = static_cast<const int8_t*>(act.p) + t0 * w.cols;
    p.gs = static_cast<const float*>(gs.p) + t0;
    p.bounds = static_cast<const int32_t*>(bounds.p);
    p.dst = static_cast<float*>(out.p);
    p.ld_dst = w.rows;
    p.max_rows = n;
    fp4::run(p, nullptr);
    std::vector<float> h((size_t) (n * w.rows));
    CK(cudaMemcpy(h.data(), out.p, h.size() * 4, cudaMemcpyDeviceToHost));
    return h;
}

int every_value() {
    Nvfp4Weights w(256 * 16, 64);
    std::vector<double> row_step((size_t) w.rows, 0.0);
    for (int64_t r = 0; r < w.rows; ++r) {
        double amax = 0.0;
        for (int sub = 0; sub < 4; ++sub) {
            int c[16];
            for (int i = 0; i < 16; ++i) c[i] = (int) (i + r / 256) & 15;
            w.set_sub(r, sub, (int) (r + 64 * sub) & 255, c);
            for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(w.val[(size_t) (r * 64 + sub * 16 + i)]));
        }
        row_step[(size_t) r] = amax / 127.0;
    }
    std::vector<int8_t> one(64 * 64, 0);
    for (int k = 0; k < 64; ++k) one[(size_t) (k * 65)] = 1;
    std::vector<float> gs(64, 1.0f);
    Dev blob(w.blob.size()), a(one.size()), dgs(gs.size() * 4);
    CK(cudaMemcpy(blob.p, w.blob.data(), w.blob.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(a.p, one.data(), one.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dgs.p, gs.data(), gs.size() * 4, cudaMemcpyHostToDevice));
    const std::vector<float> got = product(w, blob, a, dgs, 0, 64);
    int64_t bad = 0;
    double max_step_err = 0.0;
    for (int64_t k = 0; k < 64; ++k)
        for (int64_t r = 0; r < w.rows; ++r) {
            const double ref = w.val[(size_t) (r * 64 + k)];
            const double step = row_step[(size_t) r];
            const double err = std::fabs((double) got[(size_t) (k * w.rows + r)] - ref);
            if (step == 0.0) {
                bad += !(err == 0.0);
            } else {
                const double ratio = err / step;
                if (!std::isfinite(ratio) || ratio > 0.5005) {
                    ++bad;
                } else {
                    max_step_err = std::max(max_step_err, ratio);
                }
            }
        }
    std::printf("%s   256 scales x 16 codes x 16 places in 4 sub-blocks: %lld outside 0.5 int8 step (max %.4f step)\n",
                bad ? "FAIL" : "ok", (long long) bad, max_step_err);
    return bad != 0;
}

int random_product(bool bench) {
    constexpr int64_t T = 4096, TC = 300;
    std::mt19937 rng(31);
    Nvfp4Weights w(1024, 2048);
    for (int64_t r = 0; r < w.rows; ++r)
        for (int64_t sub = 0; sub < w.cols / 16; ++sub) {
            int c[16];
            for (int& v : c) v = (int) (rng() >> 28);
            w.set_sub(r, sub, (int) (rng() % 64), c);
        }
    std::vector<float> fx((size_t) (T * w.cols));
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (float& v : fx) v = dist(rng);

    Dev blob(w.blob.size()), dx(fx.size() * 4), qa(fp4::token_bytes(T, w.cols)), qgs((size_t) T * 4);
    CK(cudaMemcpy(blob.p, w.blob.data(), w.blob.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx.p, fx.data(), fx.size() * 4, cudaMemcpyHostToDevice));
    fp4::quantize_tokens(static_cast<const float*>(dx.p), T, w.cols, w.cols, qa.p, static_cast<float*>(qgs.p), nullptr);

    const std::vector<float> all = product(w, blob, qa, qgs, 0, TC);
    double sum_err2 = 0, sum_ref2 = 0, max_abs = 0, max_rel = 0, max_rel_all = 0;
    for (int64_t t = 0; t < TC; t += 17)
        for (int64_t r = 0; r < w.rows; r += 7) {
            double ref = 0;
            for (int64_t k = 0; k < w.cols; ++k) ref += (double) fx[(size_t) (t * w.cols + k)] * w.val[(size_t) (r * w.cols + k)];
            const double e = (double) all[(size_t) (t * w.rows + r)] - ref;
            sum_err2 += e * e;
            sum_ref2 += ref * ref;
            max_abs = std::max(max_abs, std::fabs(e));
            if (std::fabs(ref) > 0.0) max_rel_all = std::max(max_rel_all, std::fabs(e) / std::fabs(ref));
            if (std::fabs(ref) > 1.0) max_rel = std::max(max_rel, std::fabs(e) / std::fabs(ref));
        }
    const double nrmse = std::sqrt(sum_err2 / sum_ref2);
    const bool ok_err = std::isfinite(nrmse) && std::isfinite(max_abs) && nrmse < 0.05;
    std::printf("%s   per-row int8 m16n8k32 vs FP64 ref: NRMSE %.4f, max|e| %.4f, max rel (>1) %.4f, max rel (>0) %.4f\n",
                ok_err ? "ok" : "FAIL", nrmse, max_abs, max_rel, max_rel_all);

    int differ = 0;
    for (const int64_t n : {1, 63, 64, 65, 128, 129, 200})
        for (const int64_t t0 : {(int64_t) 0, (int64_t) 37, TC - n}) {
            Dev wqa(fp4::token_bytes(n, w.cols)), wqgs((size_t) n * 4);
            fp4::quantize_tokens(static_cast<const float*>(dx.p) + t0 * w.cols, n, w.cols, w.cols,
                                 wqa.p, static_cast<float*>(wqgs.p), nullptr);
            const std::vector<float> part = product(w, blob, wqa, wqgs, 0, n);
            if (std::memcmp(part.data(), all.data() + t0 * w.rows, part.size() * 4) == 0) continue;
            std::printf("FAIL   rows [%lld, %lld) alone differ from the %lld-row product\n", (long long) t0, (long long) (t0 + n), (long long) TC);
            ++differ;
        }
    std::printf("%s   windows of 1 to 200 rows (re-quantized per window) at 3 places: %s\n", differ ? "FAIL" : "ok", differ ? "differ" : "the whole product's bits");

    if (bench) {
        const int32_t bh[2] = {0, (int32_t) T};
        Dev bounds(8), out((size_t) (T * w.rows) * 4);
        CK(cudaMemcpy(bounds.p, bh, 8, cudaMemcpyHostToDevice));
        fp4::Product p;
        p.blob[0] = static_cast<const uint8_t*>(blob.p);
        p.w_rows = w.rows;
        p.w_cols = w.cols;
        p.n = 1;
        p.a4 = qa.p;
        p.gs = static_cast<const float*>(qgs.p);
        p.bounds = static_cast<const int32_t*>(bounds.p);
        p.dst = static_cast<float*>(out.p);
        p.ld_dst = w.rows;
        p.max_rows = T;
        // Warm up (including scratch alloc) before timing.
        fp4::run(p, nullptr);
        CK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        double best = 1e30;
        for (int set = 0; set < 10; ++set) {
            CK(cudaEventRecord(e0));
            for (int i = 0; i < 20; ++i) fp4::run(p, nullptr);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            best = std::min(best, 1e3 * ms / 20);
        }
        std::printf("bench  %lld rows x %lld x %lld (incl. dequant): %.1f us a call, %.2f TFLOP/s\n",
                    (long long) T, (long long) w.cols, (long long) w.rows, best, 2e-6 * (double) (T * w.cols * w.rows) / best);
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
    }
    return (!ok_err) + differ;
}

int tiny_row_quant() {
    constexpr int64_t R = 5, K = 64;
    const float mags[R] = {0.0f, 1.0e-38f, 1.0e-40f, 1.0e-44f, 1.0f};
    std::vector<float> fx((size_t) (R * K), 0.0f);
    for (int64_t r = 0; r < R; ++r) {
        fx[(size_t) (r * K + 0)] = mags[r];
        fx[(size_t) (r * K + 1)] = -0.5f * mags[r];
    }
    Dev dx(fx.size() * 4), qa(fp4::token_bytes(R, K)), qgs((size_t) R * 4);
    CK(cudaMemcpy(dx.p, fx.data(), fx.size() * 4, cudaMemcpyHostToDevice));
    fp4::quantize_tokens(static_cast<const float*>(dx.p), R, K, K, qa.p, static_cast<float*>(qgs.p), nullptr);
    std::vector<int8_t> hq((size_t) (R * K));
    std::vector<float> hs((size_t) R);
    CK(cudaMemcpy(hq.data(), qa.p, hq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hs.data(), qgs.p, hs.size() * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int64_t r = 0; r < R; ++r) {
        if (!std::isfinite(hs[(size_t) r]) || hs[(size_t) r] < 0.0f) ++bad;
        if (mags[r] == 0.0f || mags[r] == 1.0e-44f) {
            if (hs[(size_t) r] != 0.0f) ++bad;
            for (int64_t k = 0; k < K; ++k) bad += hq[(size_t) (r * K + k)] != 0;
        } else {
            if (hq[(size_t) (r * K + 0)] != 127 || hq[(size_t) (r * K + 1)] != -64) ++bad;
            for (int64_t k = 2; k < K; ++k) bad += hq[(size_t) (r * K + k)] != 0;
        }
    }
    std::printf("%s   tiny-row quantize (0, 1e-38, 1e-40, 1e-44, 1.0): %d bad\n", bad ? "FAIL" : "ok", bad);
    return bad != 0;
}

int chunked_experts_flat() {
    // 128 experts x 2304 x 2304 = 648 MiB int8 scratch (> 256 MiB cap), matching Inkling 2's flat call shape.
    constexpr int NE = 128, DISTINCT = 4;
    constexpr int64_t W_ROWS = 2304, W_COLS = 2304;
    std::mt19937 rng(73);
    std::vector<Nvfp4Weights> ws;
    std::vector<Dev*> dblobs;
    ws.reserve(DISTINCT);
    dblobs.reserve(DISTINCT);
    for (int d = 0; d < DISTINCT; ++d) {
        ws.emplace_back(W_ROWS, W_COLS);
        auto& w = ws.back();
        for (int64_t r = 0; r < W_ROWS; ++r)
            for (int64_t sub = 0; sub < W_COLS / 16; ++sub) {
                int c[16];
                for (int& v : c) v = (int) (rng() >> 28);
                w.set_sub(r, sub, (int) (rng() % 64), c);
            }
        auto* db = new Dev(w.blob.size());
        CK(cudaMemcpy(db->p, w.blob.data(), w.blob.size(), cudaMemcpyHostToDevice));
        dblobs.push_back(db);
    }
    std::vector<unsigned long long> hptrs((size_t) NE);
    std::vector<int32_t> hbounds((size_t) (NE + 1), 0);
    for (int e = 0; e < NE; ++e) {
        hptrs[(size_t) e] = (unsigned long long) (uintptr_t) dblobs[(size_t) (e % DISTINCT)]->p;
        hbounds[(size_t) (e + 1)] = hbounds[(size_t) e] + 2;
    }
    const int64_t total_rows = hbounds[(size_t) NE];
    std::vector<float> fx((size_t) (total_rows * W_COLS));
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (float& v : fx) v = dist(rng);

    Dev dptrs(hptrs.size() * sizeof(unsigned long long)), dbounds(hbounds.size() * 4);
    Dev dtile((size_t) (NE + 1) * 4), dblk((size_t) (NE + 1) * 4);
    Dev dx(fx.size() * 4), qa(fp4::token_bytes(total_rows, W_COLS)), qgs((size_t) total_rows * 4);
    Dev out_flat((size_t) (total_rows * W_ROWS) * 4);
    CK(cudaMemcpy(dptrs.p, hptrs.data(), hptrs.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dbounds.p, hbounds.data(), hbounds.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx.p, fx.data(), fx.size() * 4, cudaMemcpyHostToDevice));
    fp4::quantize_tokens(static_cast<const float*>(dx.p), total_rows, W_COLS, W_COLS, qa.p, static_cast<float*>(qgs.p), nullptr);
    fp4::plan_blocks(static_cast<const int32_t*>(dbounds.p), NE, static_cast<int32_t*>(dtile.p), static_cast<int32_t*>(dblk.p), nullptr);

    fp4::Product pf;
    pf.blobs = static_cast<const unsigned long long*>(dptrs.p);
    pf.blk_off = static_cast<const int32_t*>(dblk.p);
    pf.blocks = fp4::max_blocks(total_rows, NE);
    pf.n = NE;
    pf.w_rows = W_ROWS;
    pf.w_cols = W_COLS;
    pf.a4 = qa.p;
    pf.gs = static_cast<const float*>(qgs.p);
    pf.bounds = static_cast<const int32_t*>(dbounds.p);
    pf.dst = static_cast<float*>(out_flat.p);
    pf.ld_dst = W_ROWS;
    fp4::run(pf, nullptr);

    std::vector<float> got_flat((size_t) (total_rows * W_ROWS));
    CK(cudaMemcpy(got_flat.data(), out_flat.p, got_flat.size() * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int e : {0, 49, 50, 99, 100, 127}) {
        const int64_t r0 = hbounds[(size_t) e], nr = hbounds[(size_t) (e + 1)] - r0;
        const std::vector<float> ref = product(ws[(size_t) (e % DISTINCT)], *dblobs[(size_t) (e % DISTINCT)], qa, qgs, r0, nr);
        if (std::memcmp(ref.data(), got_flat.data() + r0 * W_ROWS, ref.size() * 4) != 0) {
            std::printf("FAIL   chunked flat expert %d differs from single-expert run\n", e);
            ++bad;
        }
    }
    for (Dev* db : dblobs) delete db;
    std::printf("%s   chunked flat 128 x 2304 x 2304 (648 MiB > 256 MiB cap): %d chunk checks failed\n", bad ? "FAIL" : "ok", bad);
    return bad != 0;
}

}  // namespace

int main(int argc, char** argv) {
#if BASALT_CUDA_CC >= 100
    (void) argc; (void) argv;
    std::printf("skip: this build has the FP4 tensor core kernels\n");
    return 77;
#else
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("skip: no card\n");
        return 77;
    }
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const int bad = every_value() + random_product(bench) + tiny_row_quant() + chunked_experts_flat();
    std::printf(bad ? "FAILED\n" : "all passed\n");
    return bad ? 1 : 0;
#endif
}
