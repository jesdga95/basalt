// tests/kernels/row_norm_parity.cpp - the two row norms basalt/kernels/row_norm.hpp added beside rms_norm_rows, against
// the code they replace.
//
//     build/row_norm_parity
//
// WHY IT EXISTS.  GLM-5.3-Flash's indexer key norm ran on the host, in double, term for term over the row, and every
// layer paid two blocking device-to-host copies, a device-to-host copy of the row and a copy back for it.  Moving it to
// the card is only safe if the row it writes is the row the host wrote, so the check here is on the bits: a host
// transcription of the same loop (double mean, double variance, the same expression per element, one rounding to fp32)
// at the geometry the model uses (128 values a row, up to 3 rows a window).  Where the two differ the test prints the
// ULP distance, because the card's compiler and the host's may fuse a multiply and an add differently and one ULP is
// then the whole story.
//
// THE FUSED NORM.  rms_norm_rows_q8_1 writes the rms_norm_rows row and the q8_1 blocks native_quantize_q8_1 would write
// for it.  Both are compared byte for byte against those two calls on the same input at the widths the model uses: the
// residual width (4096) and the indexer's (128), at one and two rows.  The blocks hold fp16 scales and sums, so a
// difference in the last integer of a block or in the order of a warp reduction shows up here as bytes, not as a
// tolerance.
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/row_norm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// How many representable floats apart two finite values are, by their bit patterns (monotone over +0..inf).
long long ulps(float a, float b) {
    const uint32_t ua = bits(a), ub = bits(b);
    const long long ia = (ua & 0x80000000u) ? -(long long) (ua & 0x7fffffffu) : (long long) ua;
    const long long ib = (ub & 0x80000000u) ? -(long long) (ub & 0x7fffffffu) : (long long) ub;
    return ia > ib ? ia - ib : ib - ia;
}

// The host reference: mean and variance in double in index order, one rounding to fp32 at the end.
void layernorm_reference(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b, int rows,
                         int n, float eps, std::vector<float>& out) {
    out.assign((size_t) rows * n, 0.f);
    for (int t = 0; t < rows; ++t) {
        const float* r = x.data() + (size_t) t * n;
        double mean = 0, var = 0;
        for (int i = 0; i < n; ++i) mean += r[i];
        mean /= n;
        for (int i = 0; i < n; ++i) {
            const double dv = r[i] - mean;
            var += dv * dv;
        }
        var /= n;
        const double inv = 1.0 / std::sqrt(var + (double) eps);
        for (int i = 0; i < n; ++i) out[(size_t) t * n + i] = (float) ((r[i] - mean) * inv * w[i] + b[i]);
    }
}

int layernorm_section(cudaStream_t s) {
    std::printf("\n=== layernorm_affine_rows ===\n");
    int bad = 0;
    const int widths[2] = {128, 4096};      // the indexer's key width and the residual, for reference
    const int rows[3] = {1, 3, 64};
    for (const float eps : {1e-5f, 1e-6f}) {
        for (const int n : widths) {
            for (const int rows_n : rows) {
                std::mt19937 rng(2024u + (unsigned) n + (unsigned) rows_n + (unsigned) (eps * 1e7f));
                std::normal_distribution<float> nd(0.f, 1.f);
                std::vector<float> x((size_t) rows_n * n), w((size_t) n), b((size_t) n), ref, got((size_t) rows_n * n);
                for (auto& v : x) v = nd(rng) * 2.f;
                for (auto& v : w) v = 1.f + 0.1f * nd(rng);
                for (auto& v : b) v = 0.05f * nd(rng);
                layernorm_reference(x, w, b, rows_n, n, eps, ref);
                float *dx = nullptr, *dw = nullptr, *db = nullptr, *dy = nullptr;
                check(cudaMalloc(&dx, x.size() * 4), "malloc");
                check(cudaMalloc(&dw, w.size() * 4), "malloc");
                check(cudaMalloc(&db, b.size() * 4), "malloc");
                check(cudaMalloc(&dy, got.size() * 4), "malloc");
                check(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up");
                check(cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "up");
                check(cudaMemcpy(db, b.data(), b.size() * 4, cudaMemcpyHostToDevice), "up");
                basalt::kernels::layernorm_affine_rows(dx, dw, db, rows_n, n, eps, dy, s);
                check(cudaStreamSynchronize(s), "layernorm");
                check(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost), "down");
                long long differ = 0, worst = 0, nonfinite = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    differ += std::memcmp(&got[i], &ref[i], 4) != 0;
                    nonfinite += !std::isfinite(got[i]);
                    worst = std::max(worst, ulps(got[i], ref[i]));
                }
                const bool ok = differ == 0 && nonfinite == 0;
                bad += !ok;
                std::printf("n %4d, %2d row(s), eps %.0e: %lld of %zu differ from the host loop, worst %lld ULP, %lld "
                            "non-finite  %s\n", n, rows_n, (double) eps, differ, got.size(), worst, nonfinite,
                            ok ? "ok" : "FAIL");
                cudaFree(dx);
                cudaFree(dw);
                cudaFree(db);
                cudaFree(dy);
            }
        }
    }
    return bad;
}

int fused_section(cudaStream_t s) {
    namespace k = basalt::kernels;
    std::printf("\n=== rms_norm_rows_q8_1 ===\n");
    int bad = 0;
    struct Geom { int n, rows; };
    const Geom geoms[4] = {{4096, 1}, {4096, 2}, {128, 1}, {128, 3}};
    for (const Geom& g : geoms) {
        std::mt19937 rng(7u + (unsigned) g.n + 3u * (unsigned) g.rows);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) g.rows * g.n), w((size_t) g.n);
        for (auto& v : x) v = nd(rng);
        for (auto& v : w) v = 1.f + 0.1f * nd(rng);
        const std::size_t qbytes = k::native_q8_1_bytes(g.n, g.rows);
        std::vector<uint8_t> ref_q(qbytes), got_q(qbytes);
        std::vector<float> ref_y(x.size()), got_y(x.size());
        float *dx = nullptr, *dw = nullptr, *yr = nullptr, *yf = nullptr;
        uint8_t *qr = nullptr, *qf = nullptr;
        check(cudaMalloc(&dx, x.size() * 4), "malloc");
        check(cudaMalloc(&dw, w.size() * 4), "malloc");
        check(cudaMalloc(&yr, ref_y.size() * 4), "malloc");
        check(cudaMalloc(&yf, got_y.size() * 4), "malloc");
        check(cudaMalloc(&qr, qbytes), "malloc");
        check(cudaMalloc(&qf, qbytes), "malloc");
        check(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up");
        check(cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "up");
        cudaMemset(yr, 0x11, ref_y.size() * 4);
        cudaMemset(yf, 0x22, got_y.size() * 4);
        cudaMemset(qr, 0x33, qbytes);
        cudaMemset(qf, 0x44, qbytes);
        // the two calls the model made before this kernel existed
        k::rms_norm_rows(dx, dw, g.rows, g.n, 1e-6f, yr, s);
        k::native_quantize_q8_1(yr, qr, g.n, g.rows, s);
        // the one that replaces them
        k::rms_norm_rows_q8_1(dx, dw, g.rows, g.n, 1e-6f, yf, qf, s);
        check(cudaStreamSynchronize(s), "fused norm");
        check(cudaMemcpy(got_y.data(), yf, got_y.size() * 4, cudaMemcpyDeviceToHost), "down");
        check(cudaMemcpy(ref_y.data(), yr, ref_y.size() * 4, cudaMemcpyDeviceToHost), "down");
        check(cudaMemcpy(got_q.data(), qf, qbytes, cudaMemcpyDeviceToHost), "down");
        check(cudaMemcpy(ref_q.data(), qr, qbytes, cudaMemcpyDeviceToHost), "down");
        long long y_diff = 0, q_diff = 0, nonfinite = 0;
        for (size_t i = 0; i < got_y.size(); ++i) {
            y_diff += std::memcmp(&got_y[i], &ref_y[i], 4) != 0;
            nonfinite += !std::isfinite(got_y[i]);
        }
        for (size_t i = 0; i < qbytes; ++i) q_diff += got_q[i] != ref_q[i];
        const bool ok = y_diff == 0 && q_diff == 0 && nonfinite == 0;
        bad += !ok;
        std::printf("n %4d, %d row(s): %lld of %zu row values differ from rms_norm_rows, %lld of %zu q8_1 bytes differ, "
                    "%lld non-finite  %s\n", g.n, g.rows, y_diff, got_y.size(), q_diff, qbytes, nonfinite,
                    ok ? "ok" : "FAIL");
        cudaFree(dx);
        cudaFree(dw);
        cudaFree(yr);
        cudaFree(yf);
        cudaFree(qr);
        cudaFree(qf);
    }
    return bad;
}

// hc_pre_rms_norm_q8_1 against the two calls it replaces, at the residual width and one and two rows.
int hc_fused_section(cudaStream_t s) {
    namespace k = basalt::kernels;
    std::printf("\n=== hc_pre_rms_norm_q8_1 ===\n");
    int bad = 0;
    const int n = 4096, kMult = k::kHcMult, kCoef = k::kHcCoef;
    for (const int rows_n : {1, 2}) {
        std::mt19937 rng(11u + (unsigned) rows_n);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) rows_n * kMult * n), w((size_t) n), pre((size_t) rows_n * kCoef);
        for (auto& v : x) v = nd(rng);
        for (auto& v : w) v = 1.f + 0.1f * nd(rng);
        for (auto& v : pre) v = 0.5f + 0.1f * nd(rng);
        const std::size_t qbytes = k::native_q8_1_bytes(n, rows_n);
        std::vector<uint8_t> ref_q(qbytes), got_q(qbytes);
        std::vector<float> ref_y((size_t) rows_n * n), got_y((size_t) rows_n * n);
        std::vector<float> ref_c((size_t) rows_n * n), got_c((size_t) rows_n * n);
        float *dx = nullptr, *dw = nullptr, *dp = nullptr, *cr = nullptr, *cf = nullptr, *yr = nullptr, *yf = nullptr;
        uint8_t *qr = nullptr, *qf = nullptr;
        auto up = [&](std::vector<float>& v, float** d) {
            check(cudaMalloc(d, v.size() * 4), "malloc");
            check(cudaMemcpy(*d, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "up");
        };
        up(x, &dx);
        up(w, &dw);
        up(pre, &dp);
        check(cudaMalloc(&cr, ref_c.size() * 4), "malloc");
        check(cudaMalloc(&cf, got_c.size() * 4), "malloc");
        check(cudaMalloc(&yr, ref_y.size() * 4), "malloc");
        check(cudaMalloc(&yf, got_y.size() * 4), "malloc");
        check(cudaMalloc(&qr, qbytes), "malloc");
        check(cudaMalloc(&qf, qbytes), "malloc");
        cudaMemset(yr, 0x11, ref_y.size() * 4);
        cudaMemset(yf, 0x22, got_y.size() * 4);
        cudaMemset(qr, 0x33, qbytes);
        cudaMemset(qf, 0x44, qbytes);
        k::hc_pre_rms_norm(dx, dp, kCoef, dw, rows_n, n, 1e-6f, cr, yr, s);
        k::native_quantize_q8_1(yr, qr, n, rows_n, s);
        k::hc_pre_rms_norm_q8_1(dx, dp, kCoef, dw, rows_n, n, 1e-6f, cf, yf, qf, s);
        check(cudaStreamSynchronize(s), "hc fused norm");
        check(cudaMemcpy(got_y.data(), yf, got_y.size() * 4, cudaMemcpyDeviceToHost), "down");
        check(cudaMemcpy(ref_y.data(), yr, ref_y.size() * 4, cudaMemcpyDeviceToHost), "down");
        check(cudaMemcpy(got_c.data(), cf, got_c.size() * 4, cudaMemcpyDeviceToHost), "down");
        check(cudaMemcpy(ref_c.data(), cr, ref_c.size() * 4, cudaMemcpyDeviceToHost), "down");
        check(cudaMemcpy(got_q.data(), qf, qbytes, cudaMemcpyDeviceToHost), "down");
        check(cudaMemcpy(ref_q.data(), qr, qbytes, cudaMemcpyDeviceToHost), "down");
        long long y_diff = 0, c_diff = 0, q_diff = 0, nonfinite = 0;
        for (size_t i = 0; i < got_y.size(); ++i) {
            y_diff += std::memcmp(&got_y[i], &ref_y[i], 4) != 0;
            c_diff += std::memcmp(&got_c[i], &ref_c[i], 4) != 0;
            nonfinite += !std::isfinite(got_y[i]);
        }
        for (size_t i = 0; i < qbytes; ++i) q_diff += got_q[i] != ref_q[i];
        const bool ok = y_diff == 0 && c_diff == 0 && q_diff == 0 && nonfinite == 0;
        bad += !ok;
        std::printf("n %4d, %d row(s): %lld collapsed and %lld normalised values differ, %lld of %zu q8_1 bytes differ, "
                    "%lld non-finite  %s\n", n, rows_n, c_diff, y_diff, q_diff, qbytes, nonfinite, ok ? "ok" : "FAIL");
        cudaFree(dx);
        cudaFree(dw);
        cudaFree(dp);
        cudaFree(cr);
        cudaFree(cf);
        cudaFree(yr);
        cudaFree(yf);
        cudaFree(qr);
        cudaFree(qf);
    }
    return bad;
}

}  // namespace

int main() {
    cudaStream_t s;
    check(cudaStreamCreate(&s), "stream");
    const int bad = layernorm_section(s) + fused_section(s) + hc_fused_section(s);
    if (bad != 0) {
        std::printf("\nrow_norm_parity: FAILED. %d case(s) differ.\n", bad);
        return 1;
    }
    std::printf("\nrow_norm_parity: ok. The device layernorm is the host loop's bits, and the fused norm's row and q8_1 "
                "blocks are the two calls' bytes.\n");
    return 0;
}