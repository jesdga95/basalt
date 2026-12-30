// src/models/inkling2/kernels/dspark_parity_common.hpp - what the files of the DSpark parity test share: the
// drafter's geometry, the generator every random row is drawn from, the failure count, the copies between host and
// device, the BF16 and Q8 row helpers, the check and timing lines, and the tests that have a file of their own.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace inkling2_dspark_parity_detail {

using namespace basalt::models::inkling2;

constexpr int E = kWidth;
constexpr int kVocab = 200058;   // Inkling 2 Mini's real vocabulary
constexpr int kBlock = 8;        // the drafter's block: the anchor and seven masks
inline std::mt19937 rng(29);
inline int failures = 0;

inline std::vector<float> randn(size_t n, float s = 1.f, float mean = 0.f) {
    std::normal_distribution<float> d(mean, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T) + 16);
    basalt::core::device_copy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    basalt::core::device_copy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
template <class T> T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, n * sizeof(T) + 16);
    cudaMemset(p, 0, n * sizeof(T) + 16);
    return p;
}
inline uint16_t to_bf16(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
inline float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline std::vector<uint16_t> bf16s(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = to_bf16(v[i]);
    return o;
}
inline double q8_value(const uint8_t* rows, int n, int64_t r, int i) {
    const uint8_t* blk = rows + ((size_t) r * (n / 32) + i / 32) * 34;
    __half hd;
    std::memcpy(&hd, blk, 2);
    return (double) __half2float(hd) * (double) (int8_t) blk[2 + i % 32];
}

inline void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0, max_ref = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const double rel = max_abs / std::max(max_ref, 1e-30);
    const bool ok = rel <= tol && std::isfinite(max_abs);
    std::printf("%-34s max abs %.3e  max rel %.3e  %s\n", what, max_abs, rel, ok ? "ok" : "FAIL");
    failures += !ok;
}
inline void check(const char* what, bool ok) {
    std::printf("%-34s %s\n", what, ok ? "ok" : "FAIL");
    failures += !ok;
}
inline double time_us(const std::function<void()>& f, int n = 50) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
}
inline void timing(const char* what, double us, double bytes) {
    std::printf("%-34s %8.2f us  %7.1f GB/s\n", what, us, bytes / us * 1e-3);
}

// q8_1 blocks of a row (ggml's quantize_row_q8_1: d = amax / 127, the codes rounded, then d and d * sum of the codes)
inline std::vector<uint8_t> q8_1(const std::vector<float>& x) {
    std::vector<uint8_t> o(x.size() / 32 * 36);
    for (size_t b = 0; b < x.size() / 32; ++b) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        const float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        int sum = 0;
        for (int i = 0; i < 32; ++i) {
            const int q = (int) std::lround(x[b * 32 + i] * id);
            o[b * 36 + 4 + i] = (uint8_t) (int8_t) q;
            sum += q;
        }
        const __half hd = __float2half(d), hs = __float2half(d * (float) sum);
        std::memcpy(&o[b * 36], &hd, 2);
        std::memcpy(&o[b * 36 + 2], &hs, 2);
    }
    return o;
}
inline double q8_1_value(const uint8_t* x, int i) {
    __half hd;
    std::memcpy(&hd, x + (i / 32) * 36, 2);
    return (double) __half2float(hd) * (double) (int8_t) x[(i / 32) * 36 + 4 + i % 32];
}
// Q8_0 rows with random codes and scales of `scale` (1 to 2 times)
inline std::vector<uint8_t> q8_0_rows(int64_t rows, int n, float scale, uint32_t seed) {
    std::vector<uint8_t> w((size_t) rows * (n / 32) * 34);
    uint32_t s = seed;
    for (size_t blk = 0; blk < w.size() / 34; ++blk) {
        const __half hd = __float2half(scale * (1.f + (float) (blk % 13) / 13.f));
        std::memcpy(&w[blk * 34], &hd, 2);
        for (int i = 0; i < 32; ++i) {
            s = s * 1664525u + 1013904223u;
            w[blk * 34 + 2 + i] = (uint8_t) (s >> 24);
        }
    }
    return w;
}

// dspark_parity_head.cpp
void test_head();
void test_head_batch();
void test_head_base_batch();

}  // namespace inkling2_dspark_parity_detail

using namespace inkling2_dspark_parity_detail;
