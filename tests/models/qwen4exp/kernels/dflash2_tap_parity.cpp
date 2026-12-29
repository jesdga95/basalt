// tests/models/qwen4exp/kernels/dflash2_tap_parity.cpp - the block drafter's hc_mean tap (kernels/dflash2_tap.cu) from fp32
// and bf16 rows with random inputs at both model widths: bit for bit the fp32 sum in stream order rounded to bf16, against a
// double precision mean (rel: of the largest one), one row at a time and a whole window alike, the other taps' columns left alone.
// Prints its time into device memory.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/dflash2_tap.hpp"
#include "basalt/platform/clock.hpp"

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

constexpr int HC = 4, TAPS = 5, SLOT = 3;
constexpr uint16_t kUntouched = 0xc641;
int bad = 0;

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}

void set(float& out, float v) { out = v; }
void set(uint16_t& out, float v) { out = basalt::kernels::bf16_from_f32(v); }
float get(float v) { return v; }
float get(uint16_t v) { return basalt::kernels::f32_from_bf16(v); }

template <class T>
void run(const char* type, int64_t rows, int n) {
    const int64_t ld = (int64_t) TAPS * n;
    const size_t out_n = (size_t) (rows * ld);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<T> R((size_t) rows * HC * n);
    for (size_t i = 0; i < R.size(); ++i) set(R[i], nd(rng) * std::ldexp(1.0f, 3 * (int) (i / n % HC)));   // a scale a stream
    std::vector<uint16_t> want(out_n, kUntouched), got(out_n), one(out_n);
    std::vector<double> ref(out_n, get(kUntouched));
    double largest = 0.0;
    for (int64_t r = 0; r < rows; ++r)
        for (int c = 0; c < n; ++c) {
            const T* x = &R[(size_t) r * HC * n + c];
            float s = get(x[0]);
            double d = s;
            for (int k = 1; k < HC; ++k) s += get(x[(size_t) k * n]), d += get(x[(size_t) k * n]);
            const size_t at = (size_t) (r * ld + SLOT * n + c);
            want[at] = basalt::kernels::bf16_from_f32(s * (1.0f / HC));
            ref[at] = d / HC;
            largest = std::max(largest, std::abs(ref[at]));
        }
    T* dR = nullptr;
    uint16_t* out = nullptr;
    ck(cudaMalloc(&dR, R.size() * sizeof(T)), "malloc");
    ck(cudaMalloc(&out, out_n * sizeof(uint16_t)), "malloc");
    ck(cudaMemcpy(dR, R.data(), R.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    for (std::vector<uint16_t>* h : {&got, &one}) {
        std::fill(h->begin(), h->end(), kUntouched);
        ck(cudaMemcpy(out, h->data(), out_n * sizeof(uint16_t), cudaMemcpyHostToDevice), "copy");
        const int64_t step = h == &got ? rows : 1;
        for (int64_t r = 0; r < rows; r += step)
            basalt::kernels::dflash2_tap(dR + r * HC * n, step, HC, n, out + r * ld + SLOT * n, ld, nullptr);
        ck(cudaMemcpy(h->data(), out, out_n * sizeof(uint16_t), cudaMemcpyDeviceToHost), "copy");
    }
    double max_abs = 0.0;
    for (size_t i = 0; i < out_n; ++i) max_abs = std::max(max_abs, std::abs((double) get(got[i]) - ref[i]));
    const bool bits = std::memcmp(got.data(), want.data(), out_n * sizeof(uint16_t)) == 0;
    const bool alone = std::memcmp(got.data(), one.data(), out_n * sizeof(uint16_t)) == 0;
    const bool ok = bits && alone && max_abs <= 0x1p-8 * largest;
    if (!ok) ++bad;

    constexpr int kCalls = 200;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kCalls; ++i) basalt::kernels::dflash2_tap(dR, rows, HC, n, out, ld, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kCalls;
    std::printf("%s %4lld rows x %d: bitwise %s, a row alone %s, vs double max abs %.2e rel %.2e; %.2f us (%.0f GB/s)  %s\n", type,
                (long long) rows, n, bits ? "yes" : "NO", alone ? "same" : "DIFFERS", max_abs, max_abs / largest, us,
                (double) (R.size() * sizeof(T) + (size_t) rows * n * sizeof(uint16_t)) / us * 1e-3, ok ? "ok" : "FAIL");
    cudaFree(dR);
    cudaFree(out);
}

}  // namespace

int main() {
    for (const int n : {2048, 2560})
        for (const int64_t rows : {1, 8, 2048}) {
            run<float>("fp32", rows, n);
            run<uint16_t>("bf16", rows, n);
        }
    std::printf(bad ? "%d FAILED\n" : "all ok\n", bad);
    return bad ? 1 : 0;
}
