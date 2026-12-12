// src/models/gemma4/kernels/kernels_parity_common.hpp - what the files of the Gemma 4 kernels parity test share: the
// failure count behind expect, the copies between host and device, the random rows, and the check groups that have a
// file of their own.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

namespace gemma4_kernels_parity_detail {

inline int failures = 0;

inline void expect(bool ok, const char* what, double err) {
    std::printf("%-58s %s (max err %.3g)\n", what, ok ? "ok" : "FAIL", err);
    if (!ok) ++failures;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T) + 16);
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

inline std::vector<float> randv(size_t n, std::mt19937& rng, float scale = 1.f) {
    std::normal_distribution<float> d(0.f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

void experts_mxfp8_checks(std::mt19937& rng);   // kernels_parity_experts.cpp

}  // namespace gemma4_kernels_parity_detail

using namespace gemma4_kernels_parity_detail;
