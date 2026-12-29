// src/models/hy4flash/kernels/kernels_parity_common.hpp - what the files of the Hy4-flash kernels parity test share:
// the generator every random row is drawn from, the failure count, the copies between host and device, the check
// line, the fp16 conversions, the Q8_0 rows, and the tests that have a file of their own.
#pragma once

#include "basalt/core/device_copy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace hy4flash_kernels_parity_detail {

inline std::mt19937 rng(11);
inline std::vector<float> randn(size_t n, float s = 1.f) {
    std::normal_distribution<float> d(0.f, s);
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
inline float* devf(size_t n) {
    float* p = nullptr;
    cudaMalloc(&p, n * 4 + 16);
    return p;
}
inline double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

inline int failures = 0;
inline uint64_t fnv(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
    for (size_t i = 0; i < v.size() * 4; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}
inline void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0, max_ref = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const double rel = max_abs / std::max(max_ref, 1e-30);
    const bool ok = rel <= tol && std::isfinite(max_abs);
    std::printf("%-30s max abs %.3e  max rel %.3e  %s\n", what, max_abs, rel, ok ? "ok" : "FAIL");
    failures += !ok;
}

inline uint16_t f2h(float f) {   // fp16, round to nearest even (normal range)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000, e = (u >> 23) & 0xff, m = u & 0x7fffff;
    if (e < 113) return (uint16_t) sign;
    uint32_t h = ((e - 112) << 10) | (m >> 13);
    const uint32_t rest = m & 0x1fff;
    if (rest > 0x1000 || (rest == 0x1000 && (h & 1))) ++h;
    return (uint16_t) (sign | h);
}
inline float h2f(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e ? std::ldexp(1.0 + m / 1024.0, e - 15) : std::ldexp((double) m, -24);
    return (float) ((h & 0x8000) ? -v : v);
}

// Q8_0 rows [rows][k]: the bytes and the dequantised values.
struct Q8 {
    std::vector<uint8_t> bytes;
    std::vector<float> vals;
};
inline Q8 make_q8(int rows, int k) {
    Q8 q;
    q.vals.resize((size_t) rows * k);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < k / 32; ++b) {
            const uint16_t d = f2h(std::fabs(randn(1, 0.02f)[0]) + 1e-3f);
            q.bytes.push_back((uint8_t) (d & 255));
            q.bytes.push_back((uint8_t) (d >> 8));
            for (int i = 0; i < 32; ++i) {
                const int8_t v = (int8_t) std::clamp((int) std::lround(randn(1, 40.f)[0]), -127, 127);
                q.bytes.push_back((uint8_t) v);
                q.vals[(size_t) r * k + b * 32 + i] = h2f(d) * (float) v;
            }
        }
    return q;
}

inline bool peer_only = false;   // an older peer card: only the expert-tier kernels it runs

// kernels_parity_mla.cpp
void test_mla();
void test_fp8();
void test_query();
void test_mla_long();
void bench_mla();
void test_fp8_chunk();
// kernels_parity_indexer.cpp
void test_indexer();
void bench_indexer_batch();
void test_select_long();
void test_select_crowded_bin();
// kernels_parity_experts.cpp
void test_mmq_dense();
void test_mmq_expert(int type, const char* label);
void test_prompt_vs_decode_nvfp4();
void test_fp4_batch_nvfp4();
void test_fused_q8_planes();
void test_stq_prompt_helpers();
// kernels_parity_exl3.cpp
void test_exl3_dense();
void test_exl3_mxfp8_prompt();

}  // namespace hy4flash_kernels_parity_detail

using namespace hy4flash_kernels_parity_detail;
