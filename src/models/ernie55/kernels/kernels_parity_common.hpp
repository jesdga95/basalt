// src/models/ernie55/kernels/kernels_parity_common.hpp - what the files of the ERNIE-5.5-Flash kernels parity test
// share: the CUDA error check, the device buffer, seeded random rows, the error measures, the failure count behind
// the check lines, the Q8_0 and E4M3 references, and the tests that have a file of their own.
#pragma once

#include "basalt/models/ernie55/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace ernie55_kernels_parity_detail {

using namespace basalt::models::ernie55;

#define CUDA_CHECK(expr)                                                                                 \
    do {                                                                                                 \
        cudaError_t _e = (expr);                                                                         \
        if (_e != cudaSuccess) {                                                                         \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
            std::exit(2);                                                                                \
        }                                                                                                \
    } while (0)

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n = 0) : count(n) {
        if (n) CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
    }
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const T* src, size_t n) { CUDA_CHECK(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice)); }
    void upload(const std::vector<T>& v) { upload(v.data(), v.size()); }
    void download(std::vector<T>& dst) const {
        CUDA_CHECK(cudaMemcpy(dst.data(), ptr, dst.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void zero() {
        if (count) CUDA_CHECK(cudaMemset(ptr, 0, count * sizeof(T)));
    }
};

inline std::vector<float> rand_vec(size_t n, float lo, float hi, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (float& v : out) v = dist(rng);
    return out;
}

inline double max_abs_err(const std::vector<float>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs((double) a[i] - b[i]));
    return m;
}

inline double rel_l2_err(const std::vector<float>& a, const std::vector<double>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double) a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

inline int g_failures = 0;

inline void check_tol(const char* name, double err, double tol) {
    if (err <= tol && std::isfinite(err)) {
        std::printf("[PASS] %-36s err=%.3e (tol=%.1e)\n", name, err, tol);
    } else {
        std::printf("[FAIL] %-36s err=%.3e (tol=%.1e)\n", name, err, tol);
        ++g_failures;
    }
}

inline void quantize_q8_0(const std::vector<float>& src, int rows, int cols, std::vector<uint8_t>& dst) {
    const int nb = cols / 32;
    dst.resize((size_t) rows * nb * 34);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float* x = src.data() + (size_t) r * cols + b * 32;
            float am = 0.0f;
            for (int k = 0; k < 32; ++k) am = std::max(am, std::abs(x[k]));
            const float d = am / 127.0f;
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            uint8_t* out = dst.data() + ((size_t) r * nb + b) * 34;
            const __half dh = __float2half_rn(d);
            std::memcpy(out, &dh, 2);
            int8_t* qs = reinterpret_cast<int8_t*>(out + 2);
            for (int k = 0; k < 32; ++k) {
                int q = (int) std::lrint(x[k] * inv);
                qs[k] = (int8_t) std::max(-127, std::min(127, q));
            }
        }
    }
}

inline std::vector<double> dequantize_q8_0(const std::vector<uint8_t>& src, int rows, int cols) {
    const int nb = cols / 32;
    std::vector<double> out((size_t) rows * cols);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* in = src.data() + ((size_t) r * nb + b) * 34;
            __half dh;
            std::memcpy(&dh, in, 2);
            const double d = __half2float(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(in + 2);
            for (int k = 0; k < 32; ++k) out[(size_t) r * cols + b * 32 + k] = d * (double) qs[k];
        }
    }
    return out;
}

inline double e4m3_code_f64(int b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const double sgn = (b & 0x80) ? -1.0 : 1.0;
    if (e == 0) return sgn * (double) m * std::ldexp(1.0, -9);
    return sgn * std::ldexp(1.0 + (double) m / 8.0, e - 7);
}

// kernels_parity_hca.cpp
void test_hca();
void test_hca_mma512();
// kernels_parity_dsa.cpp
void test_mla_dsa();
void test_dsa_split();
void test_dsa_preabsorbed_mma512();
void test_dsa_indexer_batched128();
// kernels_parity_prefill.cpp
void test_prefill_fast_kernels();
void test_stq_prompt_helpers();
// kernels_parity_long_ctx.cpp
void test_long_ctx_decode_kernels();

}  // namespace ernie55_kernels_parity_detail

using namespace ernie55_kernels_parity_detail;
