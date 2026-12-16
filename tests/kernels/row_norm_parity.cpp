// tests/kernels/row_norm_parity.cpp - the row norm basalt/kernels/row_norm.hpp added beside rms_norm_rows, against the
// code it replaces.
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
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/native_mmvq.hpp"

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

// DeepSeek 4.1 decode. Check the expanded streams, their collapse and the final RMS row together.
// Repeat the same random token in different window slots, including the last one.
int hc_section(cudaStream_t s) {
    using namespace basalt::kernels;
    constexpr int n = 5120, rows = 4, stride = kHcCoef, out_size = 6 * n;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(79);
    std::uniform_real_distribution<float> rf(-1.f, 1.f);
    std::vector<float> x(4 * n), f(n), coef(stride), w(n);
    for (auto& v : x) v = rf(rng);
    for (auto& v : f) v = rf(rng);
    for (auto& v : coef) v = 0.5f + 0.5f * rf(rng);
    for (auto& v : w) v = 1.f + rf(rng);
    std::vector<double> ref(out_size);
    double ss = 0.;
    for (int i = 0; i < n; ++i) {
        double y = 0.;
        for (int d = 0; d < 4; ++d) {
            double v = double(f[i]) * coef[4 + d];
            for (int j = 0; j < 4; ++j) v += double(x[j * n + i]) * coef[8 + 4 * j + d];
            ref[d * n + i] = v;
            y += v * coef[d];
        }
        ref[4 * n + i] = y;
        ss += y * y;
    }
    for (int i = 0; i < n; ++i) ref[5 * n + i] = ref[4 * n + i] * w[i] / std::sqrt(ss / n + eps);
    const auto upload = [&](const std::vector<float>& h) {
        float* p = nullptr;
        check(cudaMalloc(&p, rows * h.size() * sizeof(float)), "allocate rows");
        for (int t = 0; t < rows; ++t)
            check(cudaMemcpy(p + t * h.size(), h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "rows");
        return p;
    };
    float *dx = upload(x), *df = upload(f), *dc = upload(coef), *dw = upload(w), *out = nullptr;
    check(cudaMalloc(&out, rows * out_size * sizeof(float)), "output");
    const auto run = [&](int t, bool fused) {
        float *cur = out + 4 * n * t, *norm = cur + n * t;
        hc_post(df, dx, dc, stride, t, n, out, s, fused ? cur : nullptr);
        if (fused) rms_norm_rows(cur, dw, t, n, eps, norm, s);
        else hc_pre_rms_norm(out, dc, stride, dw, t, n, eps, cur, norm, s);
    };
    std::vector<float> got(rows * out_size), old(out_size);
    double abs_err = 0., rel_err = 0.;
    int bad = 0;
    for (int t : {1, rows}) {
        for (bool fused : {false, true}) {
            check(cudaMemsetAsync(out, 0xff, t * out_size * sizeof(float), s), "poison");
            run(t, fused);
            check(cudaStreamSynchronize(s), "hc");
            check(cudaMemcpy(got.data(), out, t * out_size * sizeof(float), cudaMemcpyDeviceToHost), "result");
            if (!fused && t == 1) std::copy_n(got.begin(), out_size, old.begin());
            for (int r = 0; r < t; ++r) {
                for (int i = 0; i < out_size; ++i) {
                    const int offset = i < 4 * n ? r * 4 * n + i : (i / n * t + r) * n + i % n;
                    const float v = got[offset];
                    const double err = std::abs(double(v) - ref[i]);
                    abs_err = std::max(abs_err, err);
                    rel_err = std::max(rel_err, err / std::max(1e-12, std::abs(ref[i])));
                    bad += bits(v) != bits(old[i]) || !std::isfinite(v) || err > 1e-5;
                }
            }
        }
    }
    std::printf("HC n=%d T=1,%d vs old/CPU failures %d, CPU max abs %.8g rel %.8g\n", n, rows, bad, abs_err, rel_err);
    if (!bad) {
        cudaEvent_t start, end;
        check(cudaEventCreate(&start), "start");
        check(cudaEventCreate(&end), "end");
        for (bool fused : {false, true, true, false}) {
            constexpr int reps = 1000;
            for (int i = 0; i < 100; ++i) run(1, fused);
            check(cudaEventRecord(start, s), "start");
            for (int i = 0; i < reps; ++i) run(1, fused);
            check(cudaEventRecord(end, s), "end");
            check(cudaEventSynchronize(end), "timing");
            float ms;
            check(cudaEventElapsedTime(&ms, start, end), "elapsed");
            const double us = ms * 1000. / reps;
            // post reads 5 rows, writes 4. Collapse reads 4 (fused reuses registers) and writes 1.
            // Fused RMS rereads that 1. Both read the scale weights and write the normed row.
            const double bytes = sizeof(float) * ((fused ? 13 : 16) * n + stride);
            std::printf("HC pair fused=%d %.3f us %.2f GB/s logical\n", int(fused), us, bytes / us / 1000.);
        }
        cudaEventDestroy(start);
        cudaEventDestroy(end);
    }
    for (float* p : {dx, df, dc, dw, out}) cudaFree(p);
    return bad;
}

}  // namespace

// The q8_1 rows the norms and the clamped SwiGLU store beside their fp32 output, against native_quantize_q8_1 of that
// output (the decode path they replace): the same bytes, the fp32 rows unchanged. Widths of DeepSeek 4.1 (n_embd, the
// shared expert), 1 and 3 rows, values with one large outlier a row so a block's scale spans a wide range.
int q8_section(cudaStream_t s) {
    using namespace basalt::kernels;
    int bad = 0;
    std::mt19937 rng(17);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int n : {4096, 2048}) {
        for (int T : {1, 3}) {
            const size_t N = (size_t) T * n, F = (size_t) T * kHcMult * n, qb = native_q8_1_bytes(n, T);
            std::vector<float> hx(F), hw(n), hp((size_t) T * kHcCoef);
            for (auto& v : hx) v = nd(rng);
            for (int t = 0; t < T; ++t) hx[(size_t) t * kHcMult * n + 37] = 300.f;
            for (auto& v : hw) v = 1.f + 0.2f * nd(rng);
            for (auto& v : hp) v = 0.5f + 0.25f * nd(rng);
            float *x, *w, *p, *cur, *o1, *o2;
            void *q1, *q2;
            check(cudaMalloc(&x, F * 4), "x"); check(cudaMalloc(&w, n * 4), "w"); check(cudaMalloc(&p, hp.size() * 4), "p");
            check(cudaMalloc(&cur, N * 4), "cur"); check(cudaMalloc(&o1, N * 4), "o1"); check(cudaMalloc(&o2, N * 4), "o2");
            check(cudaMalloc(&q1, qb), "q1"); check(cudaMalloc(&q2, qb), "q2");
            check(cudaMemcpy(x, hx.data(), F * 4, cudaMemcpyHostToDevice), "x");
            check(cudaMemcpy(w, hw.data(), n * 4, cudaMemcpyHostToDevice), "w");
            check(cudaMemcpy(p, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice), "p");
            const auto same = [&](const char* what) {
                check(cudaStreamSynchronize(s), what);
                std::vector<uint8_t> a(qb), b(qb);
                std::vector<float> fa(N), fb(N);
                check(cudaMemcpy(a.data(), q1, qb, cudaMemcpyDeviceToHost), "q1");
                check(cudaMemcpy(b.data(), q2, qb, cudaMemcpyDeviceToHost), "q2");
                check(cudaMemcpy(fa.data(), o1, N * 4, cudaMemcpyDeviceToHost), "o1");
                check(cudaMemcpy(fb.data(), o2, N * 4, cudaMemcpyDeviceToHost), "o2");
                const bool ok = a == b && std::memcmp(fa.data(), fb.data(), N * 4) == 0;
                std::printf("q8_1 %s n=%d T=%d: %s\n", what, n, T, ok ? "same bytes" : "DIFFERS");
                bad += !ok;
            };
            for (void* q : {q1, q2}) check(cudaMemsetAsync(q, 0x5a, qb, s), "poison");
            rms_norm_rows(x, w, T, n, 1e-6f, o1, s, q1);
            rms_norm_rows(x, w, T, n, 1e-6f, o2, s);
            native_quantize_q8_1(o2, q2, n, T, s);
            same("rms_norm_rows");
            for (void* q : {q1, q2}) check(cudaMemsetAsync(q, 0x5a, qb, s), "poison");
            hc_pre_rms_norm(x, p, kHcCoef, w, T, n, 1e-6f, cur, o1, s, q1);
            hc_pre_rms_norm(x, p, kHcCoef, w, T, n, 1e-6f, cur, o2, s);
            native_quantize_q8_1(o2, q2, n, T, s);
            same("hc_pre_rms_norm");
            // the clamped SwiGLU of x's first two rows of N (gate, up), limit 10 so the clamp is hit
            for (void* q : {q1, q2}) check(cudaMemsetAsync(q, 0x5a, qb, s), "poison");
            swiglu_clamped_q8_1(x, x + N, 10.f, q1, (int64_t) N, s);
            swiglu_clamped(x, x + N, 10.f, o2, 1, (int64_t) N, (int64_t) N, s);
            native_quantize_q8_1(o2, q2, n, T, s);
            check(cudaMemcpyAsync(o1, o2, N * 4, cudaMemcpyDeviceToDevice, s), "copy");
            same("swiglu_clamped");
            for (void* v : {(void*) x, (void*) w, (void*) p, (void*) cur, (void*) o1, (void*) o2, q1, q2}) cudaFree(v);
        }
    }
    return bad;
}

int main() {
    cudaStream_t s;
    check(cudaStreamCreate(&s), "stream");
    const int bad = layernorm_section(s) + hc_section(s) + q8_section(s);
    if (bad != 0) {
        std::printf("\nrow_norm_parity: FAILED. %d case(s) differ.\n", bad);
        return 1;
    }
    std::printf("\nrow_norm_parity: ok. The device layernorm is the host loop's bits.\n");
    return 0;
}
