#pragma once

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace gqa_attn_parity_test {

constexpr int NH = 24, NKV = 4, HD = 256, ROT = 64;
constexpr double kPi = 3.14159265358979323846;

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T> T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return (T*) p;
}

inline float h2f(uint16_t h) { return basalt::kernels::f32_from_f16(h); }

// out[h][d] for one query row at `visible` cells
inline void ref_attn(const float* q, const std::vector<uint16_t>& kc, const std::vector<uint16_t>& vc, int64_t visible, double* out,
              uint32_t tree_mask = ~0u, int64_t tree_start = -1) {
    for (int h = 0; h < NH; ++h) {
        const int kvh = h / (NH / NKV);
        std::vector<double> s((size_t) visible);
        double mx = -1e300;
        for (int64_t c = 0; c < visible; ++c) {
            if (tree_start >= 0 && c >= tree_start && !(tree_mask & (1u << (c - tree_start)))) {
                s[(size_t) c] = -INFINITY;
                continue;
            }
            double d = 0;
            for (int i = 0; i < HD; ++i) d += (double) q[h * HD + i] * h2f(kc[((size_t) c * NKV + kvh) * HD + i]);
            s[(size_t) c] = d / 16.0;
            mx = std::max(mx, s[(size_t) c]);
        }
        double l = 0;
        for (auto& x : s) { x = std::exp(x - mx); l += x; }
        for (int i = 0; i < HD; ++i) {
            double a = 0;
            for (int64_t c = 0; c < visible; ++c) a += s[(size_t) c] * h2f(vc[((size_t) c * NKV + kvh) * HD + i]);
            out[h * HD + i] = a / l;
        }
    }
}

struct Err {
    double abs = 0, rel = 0;
    void add(double got, double want) {
        if (!std::isfinite(got) || !std::isfinite(want)) {
            abs = rel = INFINITY;
            return;
        }
        abs = std::max(abs, std::fabs(got - want));
        rel = std::max(rel, std::fabs(got - want) / std::max(std::fabs(want), 1e-2));
    }
};

// NVFP4 cells as the cache stores them (KvInt8::fp4): an E4M3 scale byte per 16 values, E2M1 codes two to a byte (value 2i
// in byte i's low nibble)
inline float e4m3_value(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    return e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
}

// the nearest finite positive E4M3 code, ties to the even code, saturated at 448
inline uint8_t e4m3_code(float v) {
    uint8_t best = 0;
    float bd = INFINITY;
    for (int b = 0; b <= 0x7e; ++b) {
        const float d = std::fabs(v - e4m3_value((uint8_t) b));
        if (d < bd || (d == bd && !(b & 1))) {
            bd = d;
            best = (uint8_t) b;
        }
    }
    return best;
}

inline const float kE2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

// the nearest E2M1 code, ties to even, bit 3 the sign
inline uint8_t e2m1_code(float v) {
    const float a = std::fabs(v);
    const int m = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.0f ? 6 : 7;
    return (uint8_t) (m | (std::signbit(v) ? 8 : 0));
}

inline float e2m1_value(uint8_t c) { return (c & 8 ? -1.0f : 1.0f) * kE2m1[c & 7]; }

// The write rule: per 16 values the scale amax / 6 (floored so an all-zero group's is finite), each value the nearest
// code against the decoded scale.  `deq`: each value as the decode kernel reads it (code x scale, rounded to fp16).
inline void quant4(const std::vector<float>& x, std::vector<uint8_t>& codes, std::vector<uint8_t>& scales, std::vector<uint16_t>& deq) {
    codes.assign(x.size() / 2, 0);
    scales.assign(x.size() / 16, 0);
    deq.assign(x.size(), 0);
    for (size_t g = 0; g < x.size() / 16; ++g) {
        float amax = 0;
        for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(x[g * 16 + i]));
        scales[g] = e4m3_code(std::max(amax, 6.0f * 0.001953125f) / 6.0f);
        const float s = e4m3_value(scales[g]);
        for (int i = 0; i < 16; ++i) {
            const size_t at = g * 16 + i;
            const uint8_t c = e2m1_code(std::min(std::max(x[at] / s, -6.0f), 6.0f));
            codes[at / 2] |= (uint8_t) (c << (4 * (at & 1)));
            deq[at] = basalt::kernels::f16_from_f32(e2m1_value(c) * s);
        }
    }
}

inline uint8_t code_at(const std::vector<uint8_t>& codes, size_t at) { return (uint8_t) ((codes[at / 2] >> (4 * (at & 1))) & 15); }

// device NVFP4 buffers for `values` cache values (K and V each)
inline basalt::kernels::KvInt8 alloc4(size_t values) {
    basalt::kernels::KvInt8 f;
    f.fp4 = true;
    ck(cudaMalloc(&f.k, values / 2), "malloc");
    ck(cudaMalloc(&f.v, values / 2), "malloc");
    ck(cudaMalloc(&f.ks, values / 16), "malloc");
    ck(cudaMalloc(&f.vs, values / 16), "malloc");
    return f;
}

inline void free4(const basalt::kernels::KvInt8& f) {
    cudaFree(f.k);
    cudaFree(f.v);
    cudaFree(f.ks);
    cudaFree(f.vs);
}

// the normalized 256-point Hadamard transform (Sylvester order) of one head's values
inline void hadamard256(const double* y, double* out) {
    for (int i = 0; i < 256; ++i) {
        double a = 0;
        for (int j = 0; j < 256; ++j) {
            int bits = 0;
            for (unsigned m = (unsigned) (i & j); m; m &= m - 1) ++bits;
            a += (bits & 1) ? -y[j] : y[j];
        }
        out[i] = a / 16.0;
    }
}

inline uint16_t bf16_from_f32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

inline float f32_from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void nvfp4_qk_prepare_checks(std::normal_distribution<float>& nd, int& fails);
void nvfp4_to_int8_checks(int& fails, int argc, char** argv);
void nvfp4_decode_extra_checks(int& fails);
void decode_frozen_checks(int& fails);

}  // namespace gqa_attn_parity_test
