// src/models/deepseek41/dspine2_parity.hpp - what the files of ds41_dspine2_parity share.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ds2test {

extern int g_checks, g_failed;

inline void check(bool ok, const std::string& what) {
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    std::fflush(stdout);
    ++g_checks;
    if (!ok) ++g_failed;
}
inline void need(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "ds41_dspine2_parity: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

/// A device array.
template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) {
        need(cudaMalloc((void**) &p, n * sizeof(T)), "cudaMalloc");
        need(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset");
    }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) {
        need(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "copy to the card");
    }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};
template <class T>
std::vector<T> fetch(const T* p, size_t n, cudaStream_t s) {
    std::vector<T> v(n);
    need(cudaStreamSynchronize(s), "a kernel");
    need(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "copy from the card");
    return v;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9e3779b97f4a7c15ull + 1) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float uniform() { return (float) ((double) (next() >> 11) * 0x1p-53); }
    float normal() {
        const float u = uniform() + 1e-12f;
        return std::sqrt(-2.0f * std::log(u)) * std::cos(6.2831853f * uniform());
    }
    std::vector<float> normals(size_t n, float mean, float sd) {
        std::vector<float> v(n);
        for (float& x : v) x = mean + sd * normal();
        return v;
    }
};

struct Error {
    double max_abs = 0, rel_rms = 0;
    bool finite = true;
};
inline Error compare(const float* got, const float* want, size_t n) {
    Error e;
    double d2 = 0, w2 = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) got[i] - (double) want[i];
        if (!std::isfinite(got[i])) e.finite = false;
        e.max_abs = std::max(e.max_abs, std::fabs(d));
        d2 += d * d;
        w2 += (double) want[i] * want[i];
    }
    e.rel_rms = std::sqrt(d2 / std::max(w2, 1e-300));
    return e;
}
/// A check that prints the errors it judges.
inline void check_close(const std::vector<float>& got, const std::vector<float>& want, double rel_rms, const std::string& what) {
    const Error e = compare(got.data(), want.data(), std::min(got.size(), want.size()));
    char text[160];
    std::snprintf(text, sizeof text, "%s: max %.3g, rms %.3g (limit %.3g)", what.c_str(), e.max_abs, e.rel_rms, rel_rms);
    check(e.finite && got.size() == want.size() && e.rel_rms <= rel_rms, text);
}

inline float bf16_value(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float half_value(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(1024.0f + (float) m, e - 25) : std::ldexp((float) m, -24);
    return h & 0x8000 ? -v : v;
}
inline uint16_t half_bits(float f) {   // normal and zero values, to nearest even
    if (f == 0.0f) return 0;
    int e;
    const float m = std::frexp(std::fabs(f), &e);
    if (e < -13) return (uint16_t) ((f < 0 ? 0x8000 : 0) | (int) std::nearbyint(std::ldexp(std::fabs(f), 24)));
    int q = (int) std::nearbyint(std::ldexp(m, 11));
    if (q == 2048) {
        q = 1024;
        ++e;
    }
    return (uint16_t) ((f < 0 ? 0x8000 : 0) | (((e + 14) << 10) + (q - 1024)));
}
inline float e4m3_value(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const float v = e ? std::ldexp(8.0f + (float) m, e - 10) : std::ldexp((float) m, -9);
    return c & 0x80 ? -v : v;
}
inline float e8m0_value(uint8_t c) { return std::ldexp(1.0f, (int) c - 127); }
inline float e2m1_value(int c) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return c & 8 ? -mag[c & 7] : mag[c & 7];
}

/// Rows of the target's caches with plausible values: 512 E4M3 codes and 16 scales, or 256 E2M1 bytes and 32 E4M3 scales.
std::vector<uint8_t> random_fp8_rows(size_t rows, Rng& r);
std::vector<uint8_t> random_fp4_rows(size_t rows, Rng& r);

/// The selected rows of a draft: layer 36's 512 in place, then the first 256 of layer 32's that are
/// at least 0 and not among them; -1 beyond.
std::vector<int32_t> union_of(const std::vector<int32_t>& idx36, const std::vector<int32_t>& idx32);
void union_reference_tests();

/// Every kernel of dspine2_kernels.hpp, and sparse_mqa at this drafter's width, against references on the host.
void kernel_tests(cudaStream_t s);

}  // namespace ds2test
