// src/models/flint/kernels/parity_common.hpp - what the Flint kernels' parity tests share: device copies, random inputs,
// the error report and the microbench loop.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace flint_parity {

inline int failures = 0;

/// The worst absolute error, and that over the reference's RMS.
struct Err {
    double worst = 0, ss = 0;
    size_t n = 0;
    void add(double got, double want) {
        worst = std::isfinite(got) ? std::max(worst, std::fabs(got - want)) : 1e300;
        ss += want * want, ++n;
    }
    double rel() const { return worst / std::max(std::sqrt(ss / (double) std::max<size_t>(n, 1)), 1e-300); }
};
inline void expect(const std::string& what, const Err& e, double max_rel) {
    const bool ok = e.n > 0 && e.rel() <= max_rel;
    std::printf("%-70s max abs %.2e  rel %.2e  %s\n", what.c_str(), e.worst, e.rel(), ok ? "ok" : "FAIL");
    failures += !ok;
}
inline void expect_same(const std::string& what, const void* a, const void* b, size_t bytes) {
    const bool ok = bytes > 0 && std::memcmp(a, b, bytes) == 0;
    std::printf("%-70s %s\n", what.c_str(), ok ? "bitwise ok" : "FAIL");
    failures += !ok;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T) + 16);
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
T* dev(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, n * sizeof(T) + 16);
    cudaMemset(p, 0, n * sizeof(T));
    return p;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
template <class... T>
void drop(T*... p) {
    (cudaFree((void*) p), ...);
}
inline std::vector<float> randv(size_t n, std::mt19937& rng, float scale = 1.f) {
    std::normal_distribution<float> d(0.f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}
inline float bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// us a call: `n` launches of f between two events, the best of five.
template <class F>
double time_us(int n, F&& f) {
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    float best = 1e30f;
    for (int r = 0; r < 6; ++r) {
        cudaEventRecord(a);
        for (int i = 0; i < n; ++i) f();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        if (r) best = std::min(best, ms);
    }
    cudaEventDestroy(a), cudaEventDestroy(b);
    return best * 1e3 / n;
}

void expert_checks(std::mt19937& rng, bool bench);

}  // namespace flint_parity
