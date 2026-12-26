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
                bad += err != 0.0;
            } else {
                const double ratio = err / step;
                max_step_err = std::max(max_step_err, ratio);
                bad += ratio > 0.5005;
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
    double sum_err2 = 0, sum_ref2 = 0, max_rel = 0;
    for (int64_t t = 0; t < TC; t += 17)
        for (int64_t r = 0; r < w.rows; r += 7) {
            double ref = 0;
            for (int64_t k = 0; k < w.cols; ++k) ref += (double) fx[(size_t) (t * w.cols + k)] * w.val[(size_t) (r * w.cols + k)];
            const double e = (double) all[(size_t) (t * w.rows + r)] - ref;
            sum_err2 += e * e;
            sum_ref2 += ref * ref;
            if (std::fabs(ref) > 1.0) max_rel = std::max(max_rel, std::fabs(e) / std::fabs(ref));
        }
    const double nrmse = std::sqrt(sum_err2 / sum_ref2);
    const bool ok_err = std::isfinite(nrmse) && nrmse < 0.05;
    std::printf("%s   per-row int8 m16n8k32 vs FP64 ref: NRMSE %.4f, max rel (>1) %.4f\n",
                ok_err ? "ok" : "FAIL", nrmse, max_rel);

    int differ = 0;
    for (const int64_t n : {1, 63, 64, 65, 128, 129, 200})
        for (const int64_t t0 : {(int64_t) 0, (int64_t) 37, TC - n}) {
            const std::vector<float> part = product(w, blob, qa, qgs, t0, n);
            if (std::memcmp(part.data(), all.data() + t0 * w.rows, part.size() * 4) == 0) continue;
            std::printf("FAIL   rows [%lld, %lld) alone differ from the %lld-row product\n", (long long) t0, (long long) (t0 + n), (long long) TC);
            ++differ;
        }
    std::printf("%s   windows of 1 to 200 rows at 3 places: %s\n", differ ? "FAIL" : "ok", differ ? "differ" : "the whole product's bits");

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
    const int bad = every_value() + random_product(bench);
    std::printf(bad ? "FAILED\n" : "all passed\n");
    return bad ? 1 : 0;
#endif
}
