// tests/kernels/row_norm_parity.cpp - the LayerNorms of basalt/kernels/row_norm.hpp: layernorm_affine_rows against the
// code it replaces, and layernorm_rows (a block a row) against FP64 with its time on a window and a prompt chunk.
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

// layernorm_rows: within a few parts in 1e6 of the FP64 norm at Mistral 5's width (3,072) and the widest (8,192), a row
// alone the same bits as in a batch, and its time.
int layernorm_rows_section(cudaStream_t s) {
    std::printf("\n=== layernorm_rows ===\n");
    int bad = 0;
    for (const int n : {3072, 8192}) {
        const int rows_n = 64;
        std::mt19937 rng(77u + (unsigned) n);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) rows_n * n), w((size_t) n), b((size_t) n), ref, got((size_t) rows_n * n), one((size_t) n);
        for (auto& v : x) v = 0.7f + nd(rng) * 2.f;   // an offset, so the mean matters
        for (auto& v : w) v = 1.f + 0.1f * nd(rng);
        for (auto& v : b) v = 0.05f * nd(rng);
        layernorm_reference(x, w, b, rows_n, n, 1e-6f, ref);
        float *dx = nullptr, *dw = nullptr, *db = nullptr, *dy = nullptr;
        check(cudaMalloc(&dx, x.size() * 4), "malloc");
        check(cudaMalloc(&dw, w.size() * 4), "malloc");
        check(cudaMalloc(&db, b.size() * 4), "malloc");
        check(cudaMalloc(&dy, got.size() * 4), "malloc");
        check(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up");
        check(cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "up");
        check(cudaMemcpy(db, b.data(), b.size() * 4, cudaMemcpyHostToDevice), "up");
        basalt::kernels::layernorm_rows(dx, dw, db, rows_n, n, 1e-6f, dy, s);
        check(cudaStreamSynchronize(s), "layernorm_rows");
        check(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost), "down");
        double worst = 0;
        bool finite = true;   // std::max drops a NaN
        for (size_t i = 0; i < got.size(); ++i) {
            finite &= std::isfinite(got[i]);
            worst = std::max(worst, std::fabs((double) got[i] - ref[i]) / (std::fabs(ref[i]) + 1.0));
        }
        basalt::kernels::layernorm_rows(dx + (size_t) 5 * n, dw, db, 1, n, 1e-6f, dy, s);
        check(cudaStreamSynchronize(s), "layernorm_rows");
        check(cudaMemcpy(one.data(), dy, one.size() * 4, cudaMemcpyDeviceToHost), "down");
        const bool alone = std::memcmp(one.data(), got.data() + (size_t) 5 * n, one.size() * 4) == 0;
        const bool ok = finite && worst < 4e-6 && alone;
        bad += !ok;
        std::printf("n %4d, %d rows: worst %.2e of FP64, a row alone %s  %s\n", n, rows_n, worst, alone ? "the same bits" : "DIFFERS",
                    ok ? "ok" : "FAIL");
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (const int r : {1, rows_n}) {
            cudaEventRecord(e0, s);
            for (int k = 0; k < 50; ++k) basalt::kernels::layernorm_rows(dx, dw, db, r, n, 1e-6f, dy, s);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("bench layernorm_rows %d row(s) x %d: %.1f us\n", r, n, ms * 1000 / 50);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(dx);
        cudaFree(dw);
        cudaFree(db);
        cudaFree(dy);
    }
    return bad;
}

}  // namespace

int main() {
    cudaStream_t s;
    check(cudaStreamCreate(&s), "stream");
    const int bad = layernorm_section(s) + layernorm_rows_section(s);
    if (bad != 0) {
        std::printf("\nrow_norm_parity: FAILED. %d case(s) differ.\n", bad);
        return 1;
    }
    std::printf("\nrow_norm_parity: ok. layernorm_affine_rows is the host loop's bits; layernorm_rows is within 4e-6 of FP64.\n");
    return 0;
}
