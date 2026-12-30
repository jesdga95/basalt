// src/models/inkling2/kernels/prompt_parity_common.hpp - what the files of the Inkling 2 prompt parity test share:
// the generator every random input is drawn from, the failure count, the bench switch, the launch stream, the
// copies between host and device, the report and timing lines, and the tests that have a file of their own.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace inkling2_prompt_parity_detail {

using namespace basalt::models::inkling2;

constexpr int E = kWidth;
inline std::mt19937 rng(29);
inline int failures = 0;
inline bool g_no_bench = false;
inline cudaStream_t S = nullptr;   // every launch's stream (a blocking one: the copies back wait for it)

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
    basalt::core::device_copy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
template <class T> T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, n * sizeof(T) + 16);
    cudaMemset(p, 0, n * sizeof(T) + 16);
    return p;
}
// max |a - b| over max |b|, a and b over the same entries
inline void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0, max_ref = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const double rel = max_abs / std::max(max_ref, 1e-30);
    const bool ok = rel <= tol && std::isfinite(max_abs);
    std::printf("%-44s max abs %.3e  max rel %.3e  %s\n", what, max_abs, rel, ok ? "ok" : "FAIL");
    failures += !ok;
}
inline void report(const char* what, const std::vector<float>& got, const std::vector<float>& ref, double tol) {
    report(what, got, std::vector<double>(ref.begin(), ref.end()), tol);
}
inline void same_bits(const char* what, const void* a, const void* b, size_t bytes) {
    const bool ok = std::memcmp(a, b, bytes) == 0;
    std::printf("%-44s %s\n", what, ok ? "bitwise" : "FAIL");
    failures += !ok;
}
inline double time_us(const std::function<void()>& f, int n = 20) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
}

// prompt_parity_attention.cpp
void test_attention_prompt();
void test_stage_to_ring();
// prompt_parity_experts.cpp
void test_router();
void test_sort();
void test_swiglu();
void test_experts(int type);
void test_experts_fp4();

}  // namespace inkling2_prompt_parity_detail

using namespace inkling2_prompt_parity_detail;
