// tests/cuda/f16_gemm_test.cu - prefill/f16_gemm.hpp against a double-precision product: its error next to the BF16 rounding
// its rows leave with and to the FP32-accumulate form's, the same bits at every launch width, the FP32 sums of a
// value whose FP16 partials overflow, rows past N and tokens past T left alone.  --bench: against cuBLAS at the prompt path's shapes.
#include "basalt/prefill/f16_gemm.hpp"

#include <algorithm>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace f16 = basalt::prefill::f16;
namespace {
template <class T> T* dev(size_t n) {
    T* p = nullptr;
    if (cudaMalloc((void**) &p, n * sizeof(T)) != cudaSuccess) { std::printf("out of device memory\n"); std::exit(1); }
    return p;
}
uint16_t h(float f) { return __half_as_ushort(__float2half_rn(std::fmin(std::fmax(f, -60000.0f), 60000.0f))); }   // finite
float f(uint16_t v) { return __half2float(__ushort_as_half(v)); }

struct Err { double rms = 0, max = 0, abs = 0; };
// the error relative to the RMS of the row's exact values; `abs`: the largest as it is
Err error_of(const std::vector<float>& y, const std::vector<double>& ref, int T, int N) {
    Err e;
    for (int t = 0; t < T; ++t) {
        double s = 0, d2 = 0;
        for (int n = 0; n < N; ++n) s += ref[t * N + n] * ref[t * N + n];
        s = std::sqrt(s / N);
        for (int n = 0; n < N; ++n) {
            const double d = (y[t * N + n] - ref[t * N + n]) / s;
            d2 += d * d;
            e.max = std::max(e.max, std::fabs(d));
            e.abs = std::max(e.abs, std::fabs(y[t * N + n] - ref[t * N + n]));
        }
        e.rms += d2 / N;
    }
    e.rms = std::sqrt(e.rms / T);
    return e;
}

bool accuracy(int T, int N, int K, float outlier, const char* what) {
    std::mt19937 rng(7);
    std::normal_distribution<float> g;
    std::vector<uint16_t> X((size_t) T * K), W((size_t) N * K);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) X[(size_t) t * K + k] = h(g(rng) * (k % 977 == 5 && (outlier <= 1000 || t == 3 || t == T - 2) ? outlier : 1.0f));   // past the range: two tokens
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) W[(size_t) n * K + k] = h(g(rng) * 0.03f * (outlier > 1000 && k % 977 == 5 ? 100.0f : 1.0f));
    std::vector<double> ref((size_t) T * N);
    for (int t = 0; t < T; ++t)
        for (int n = 0; n < N; ++n) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += (double) f(X[(size_t) t * K + k]) * f(W[(size_t) n * K + k]);
            ref[(size_t) t * N + n] = s;
        }
    uint16_t *dx = dev<uint16_t>(X.size()), *dw = dev<uint16_t>(W.size());
    const int ld = N + 6;
    float* dy = dev<float>((size_t) (T + 1) * ld);
    uint16_t* db = dev<uint16_t>((size_t) T * N);
    cudaMemcpy(dx, X.data(), X.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, W.data(), W.size() * 2, cudaMemcpyHostToDevice);
    auto run = [&](bool force, int t0, int n) {
        std::vector<float> raw((size_t) (T + 1) * ld), y((size_t) n * N);
        cudaMemset(dy, 0x5a, raw.size() * 4);
        f16::gemm(dx + (size_t) t0 * K, dw, dy, f16::Out::FP32, n, N, K, ld, nullptr, force);
        cudaDeviceSynchronize();
        cudaMemcpy(raw.data(), dy, raw.size() * 4, cudaMemcpyDeviceToHost);
        for (int t = 0; t < n; ++t) std::memcpy(&y[(size_t) t * N], &raw[(size_t) t * ld], N * 4);
        uint32_t guard;
        for (int t = 0; t <= T; ++t)
            for (int c = t < n ? N : 0; c < ld; ++c) {
                std::memcpy(&guard, &raw[(size_t) t * ld + c], 4);
                if (guard != 0x5a5a5a5au) { std::printf("%s: wrote outside the result at %d %d\n", what, t, c); std::exit(1); }
            }
        return y;
    };
    const std::vector<float> fast = run(false, 0, T), slow = run(true, 0, T);
    const Err ef = error_of(fast, ref, T, N), es = error_of(slow, ref, T, N);
    cublasHandle_t hd;   // the product it replaces
    cublasCreate(&hd);
    const float one = 1, zero = 0;
    std::vector<float> was(ref.size());
    if (cublasGemmEx(hd, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &one, dw, CUDA_R_16F, K, dx, CUDA_R_16F, K, &zero, dy, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) { std::printf("cuBLAS failed\n"); std::exit(1); }
    cudaMemcpy(was.data(), dy, was.size() * 4, cudaMemcpyDeviceToHost);
    cublasDestroy(hd);
    const Err ew = error_of(was, ref, T, N), ed = error_of(fast, std::vector<double>(was.begin(), was.end()), T, N);
    std::vector<float> rounded(ref.size());
    for (size_t i = 0; i < ref.size(); ++i) rounded[i] = __bfloat162float(__float2bfloat16_rn((float) ref[i]));
    const Err eb = error_of(rounded, ref, T, N);
    f16::gemm(dx, dw, db, f16::Out::BF16, T, N, K, N, nullptr);
    std::vector<uint16_t> b((size_t) T * N);
    cudaMemcpy(b.data(), db, b.size() * 2, cudaMemcpyDeviceToHost);
    bool ok = true;
    for (size_t i = 0; i < b.size() && ok; ++i) ok = b[i] == __bfloat16_as_ushort(__float2bfloat16_rn(fast[i]));
    if (!ok) std::printf("%s: the BF16 rows are not the FP32 ones rounded\n", what);
    for (int t0 : {0, 1, T / 2}) for (int n : {1, 37, T / 2 - 1}) {   // the same bits at another width and place
        if (t0 + n > T) continue;
        const std::vector<float> part = run(false, t0, n);
        if (std::memcmp(part.data(), &fast[(size_t) t0 * N], part.size() * 4) != 0) {
            std::printf("%s: the bits depend on the launch (%d + %d)\n", what, t0, n);
            ok = false;
        }
    }
    if (outlier > 1000) {   // the tokens beside the two keep the bits they have without them
        double top = 0;
        for (int n = 0; n < N; ++n) top = std::max(top, std::fabs(ref[3 * (size_t) N + n]));
        if (!(top > 65504)) { std::printf("%s: no sum leaves the range\n", what); ok = false; }
        std::vector<uint16_t> calm = X;
        for (int t : {3, T - 2}) std::copy_n(X.begin(), K, calm.begin() + (size_t) t * K);
        cudaMemcpy(dx, calm.data(), calm.size() * 2, cudaMemcpyHostToDevice);
        const std::vector<float> beside = run(false, 0, T);
        for (int t = 0; t < T; ++t)
            if (t != 3 && t != T - 2 && std::memcmp(&beside[(size_t) t * N], &fast[(size_t) t * N], N * 4) != 0) {
                std::printf("%s: token %d takes other bits beside a token past the range\n", what, t);
                ok = false;
            }
    }
    std::printf("%-22s T %4d N %5d K %5d  rms error %.2e (FP32 sums %.2e, BF16 rounding %.2e)  max %.2e (%.2e, %.2e)\n", what, T, N,
                K, ef.rms, es.rms, eb.rms, ef.max, es.max, eb.max);
    std::printf("%-22s   cuBLAS rms error %.2e max %.2e; the two apart: max %.2e; largest as they are: here %.2e, cuBLAS %.2e, apart %.2e\n", "",
                ew.rms, ew.max, ed.max, ef.abs, ew.abs, ed.abs);
    if (!(ef.rms < 0.5 * eb.rms)) { std::printf("%s: FAILED, the sums' error is not under half the rounding's\n", what); ok = false; }
    for (void* p : {(void*) dx, (void*) dw, (void*) dy, (void*) db}) cudaFree(p);
    return ok;
}

// A launch wide enough for the 256-token tiles against narrow ones (128): the same bits, two tokens past FP16's range.
bool wide_tiles(int T, int N, int K) {
    std::mt19937 rng(3);
    std::normal_distribution<float> g;
    std::vector<uint16_t> X((size_t) T * K), W((size_t) N * K);
    for (auto& v : X) v = h(g(rng));
    for (auto& v : W) v = h(g(rng) * 0.03f);
    for (int t : {70, T - 9}) for (int k = 0; k < 64; ++k) X[(size_t) t * K + k] = h(60000);
    for (int n = 0; n < N; ++n) W[(size_t) n * K + 7] = h(3);
    uint16_t *dx = dev<uint16_t>(X.size()), *dw = dev<uint16_t>(W.size());
    float *dy = dev<float>((size_t) T * N), *dp = dev<float>((size_t) T * N);
    cudaMemcpy(dx, X.data(), X.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, W.data(), W.size() * 2, cudaMemcpyHostToDevice);
    f16::gemm(dx, dw, dy, f16::Out::FP32, T, N, K, N, nullptr);
    for (int t0 = 0; t0 < T; t0 += 61) f16::gemm(dx + (size_t) t0 * K, dw, dp + (size_t) t0 * N, f16::Out::FP32, std::min(61, T - t0), N, K, N, nullptr);
    std::vector<float> a((size_t) T * N), b(a.size());
    cudaMemcpy(a.data(), dy, a.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), dp, b.size() * 4, cudaMemcpyDeviceToHost);
    bool ok = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    for (float v : a) ok = ok && std::isfinite(v);
    std::printf("wide launch            T %4d N %5d K %5d  %s\n", T, N, K, ok ? "the bits of narrow ones" : "FAILED: other bits than narrow ones, or not finite");
    for (void* p : {(void*) dx, (void*) dw, (void*) dy, (void*) dp}) cudaFree(p);
    return ok;
}

void bench(int T, int N, int K) {
    uint16_t *x = dev<uint16_t>((size_t) T * K), *w = dev<uint16_t>((size_t) N * K);
    float* y = dev<float>((size_t) T * N);
    std::vector<uint16_t> r((size_t) std::max(T, N) * K);
    std::mt19937 rng(1);
    for (auto& v : r) v = h(((int) (rng() & 1023) - 512) / 1024.0f);
    cudaMemcpy(x, r.data(), (size_t) T * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(w, r.data(), (size_t) N * K * 2, cudaMemcpyHostToDevice);
    cublasHandle_t hd;
    cublasCreate(&hd);
    const float one = 1, zero = 0;
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    auto time = [&](auto&& fn) {
        std::vector<float> ms;
        for (int i = 0; i < 12; ++i) {
            cudaEventRecord(a); fn(); cudaEventRecord(b); cudaEventSynchronize(b);
            float t; cudaEventElapsedTime(&t, a, b);
            if (i >= 3) ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    };
    const double fl = 2.0 * T * N * K / 1e9;
    const float tb = time([&] { cublasGemmEx(hd, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &one, w, CUDA_R_16F, K, x, CUDA_R_16F, K, &zero, y,
                                             CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT); });
    const float t32 = time([&] { f16::gemm(x, w, y, f16::Out::FP32, T, N, K, N, nullptr, true); });
    const float t16 = time([&] { f16::gemm(x, w, y, f16::Out::FP32, T, N, K, N, nullptr); });
    const float t16b = time([&] { f16::gemm(x, w, y, f16::Out::BF16, T, N, K, N, nullptr); });
    std::printf("T %5d N %5d K %5d  cuBLAS %7.3f ms %4.0f TFLOPS | FP32 sums %7.3f ms %4.0f | FP16 sums %7.3f ms %4.0f | BF16 rows %7.3f ms %4.0f\n",
                T, N, K, tb, fl / tb, t32, fl / t32, t16, fl / t16, t16b, fl / t16b);
    cublasDestroy(hd);
    cudaFree(x); cudaFree(w); cudaFree(y);
}
}  // namespace

int main(int argc, char** argv) {
    if (!f16::supported((const uint16_t*) 16, (const uint16_t*) 16, (const void*) 16, f16::Out::FP32, 16, 128, 2560, 128)) { std::printf("SKIPPED: not built for this card\n"); return 77; }
    bool ok = accuracy(300, 384, 2560, 1, "plain");
    ok = accuracy(130, 256, 6144, 1, "long K") && ok;
    ok = accuracy(257, 126, 2560, 40, "outlier columns") && ok;
    ok = accuracy(64, 126, 2560, 30000, "past FP16's range") && ok;
    ok = wide_tiles(4096, 2560, 2560) && ok;
    if (argc > 1 && !std::strcmp(argv[1], "--bench"))
        for (int T : {64, 256, 512, 1024, 2048, 4096, 16384}) { bench(T, 10240, 2560); bench(T, 6144, 2560); bench(T, 2560, 6144); }
    std::printf(ok ? "f16_gemm_test: PASSED\n" : "f16_gemm_test: FAILED\n");
    return ok ? 0 : 1;
}
