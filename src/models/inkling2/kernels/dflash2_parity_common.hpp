// src/models/inkling2/kernels/dflash2_parity_common.hpp - what the files of the DFlash 2 parity test share: the
// drafter's geometry, the generator every random row is drawn from, the failure count, the copies between host and
// device, the check line, and the tests that have a file of their own.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

namespace inkling2_dflash2_parity_detail {

using namespace basalt::models::inkling2;

constexpr int E = kWidth;
constexpr int kVocab = 200064;
inline std::mt19937 rng(42);
inline int failures = 0;

inline std::vector<float> randn(size_t n, float s = 1.f) {
    std::normal_distribution<float> d(0.f, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16));
    basalt::core::device_copy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

template <class T> T* zeros(size_t n) {
    T* p = nullptr;
    const size_t b = std::max<size_t>(n * sizeof(T), 16);
    cudaMalloc(&p, b);
    cudaMemset(p, 0, b);
    return p;
}

template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    basalt::core::device_copy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

inline void check_close(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0, max_ref = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs((double) got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const double rel = max_abs / std::max(max_ref, 1e-30);
    const bool ok = rel <= tol && std::isfinite(max_abs);
    std::printf("  %-44s max_abs=%.3e rel=%.3e %s\n", what, max_abs, rel, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

// dflash2_parity_top16.cpp
void test_top16_rescore(bool bench);
void test_top16_shortlist(bool bench);
void test_top16_cutoffs();

}  // namespace inkling2_dflash2_parity_detail

using namespace inkling2_dflash2_parity_detail;
