// src/adapter/add_expert_avx2.cpp - AVX2+F16C bit-exact kernels for CPU expert LoRA application.
//
// Compiled with AVX2/F16C flags and -ffp-contract=off on x86-64 only (TU-per-ISA, no AVX-512).
// Callers probe basalt::platform::cpu_has_avx2() first. Every operation matches the scalar
// 16-lane dot product and rank-ordered axpy bit-for-bit.
#include "add_expert_internal.hpp"

#include "basalt/artifact/dequant.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace basalt::adapter::detail {

namespace {

constexpr size_t kOutTile = 512;

struct LoadF16 {
    static constexpr size_t kUnit = 2;

    static inline __m256 load8(const uint8_t* base, size_t idx) {
        return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(base + idx * 2)));
    }

    static inline float load1(const uint8_t* base, size_t idx) {
        uint16_t u;
        std::memcpy(&u, base + idx * 2, 2);
        return fp16_to_fp32(u);
    }
};

struct LoadBF16 {
    static constexpr size_t kUnit = 2;

    static inline __m256 load8(const uint8_t* base, size_t idx) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(base + idx * 2));
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
    }

    static inline float load1(const uint8_t* base, size_t idx) {
        uint16_t u;
        std::memcpy(&u, base + idx * 2, 2);
        return bf16_to_fp32(u);
    }
};

struct LoadF32 {
    static constexpr size_t kUnit = 4;

    static inline __m256 load8(const uint8_t* base, size_t idx) {
        return _mm256_loadu_ps(reinterpret_cast<const float*>(base + idx * 4));
    }

    static inline float load1(const uint8_t* base, size_t idx) {
        float v;
        std::memcpy(&v, base + idx * 4, 4);
        return v;
    }
};

inline float reduce_16_lanes(__m256 acc0, __m256 acc1, const uint8_t* row,
                             size_t i_tail, size_t in, const float* h,
                             float (*load1)(const uint8_t*, size_t)) {
    alignas(32) float lane[16];
    _mm256_store_ps(lane, acc0);
    _mm256_store_ps(lane + 8, acc1);
    for (size_t i = i_tail; i < in; ++i) {
        lane[i & 15u] += load1(row, i) * h[i];
    }
    float sum = 0.0f;
    for (int k = 0; k < 16; ++k) sum += lane[k];
    return sum;
}

template <typename Loader>
void dot_rows_avx2_impl(const uint8_t* a_expert, size_t in, float scale,
                        const float* h, size_t r0, size_t r1, float* z) {
    const size_t row_bytes = in * Loader::kUnit;
    size_t r = r0;

    // Process 4 ranks at a time so h[] is loaded once per 4 ranks (12 YMM live, zero spills).
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* a0 = a_expert + (r + 0) * row_bytes;
        const uint8_t* a1 = a_expert + (r + 1) * row_bytes;
        const uint8_t* a2 = a_expert + (r + 2) * row_bytes;
        const uint8_t* a3 = a_expert + (r + 3) * row_bytes;

        __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
        __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
        __m256 s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps();
        __m256 s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps();

        size_t i = 0;
        for (; i + 16 <= in; i += 16) {
            const __m256 h0 = _mm256_loadu_ps(h + i);
            const __m256 h1 = _mm256_loadu_ps(h + i + 8);
            s00 = _mm256_add_ps(s00, _mm256_mul_ps(Loader::load8(a0, i), h0));
            s01 = _mm256_add_ps(s01, _mm256_mul_ps(Loader::load8(a0, i + 8), h1));
            s10 = _mm256_add_ps(s10, _mm256_mul_ps(Loader::load8(a1, i), h0));
            s11 = _mm256_add_ps(s11, _mm256_mul_ps(Loader::load8(a1, i + 8), h1));
            s20 = _mm256_add_ps(s20, _mm256_mul_ps(Loader::load8(a2, i), h0));
            s21 = _mm256_add_ps(s21, _mm256_mul_ps(Loader::load8(a2, i + 8), h1));
            s30 = _mm256_add_ps(s30, _mm256_mul_ps(Loader::load8(a3, i), h0));
            s31 = _mm256_add_ps(s31, _mm256_mul_ps(Loader::load8(a3, i + 8), h1));
        }
        z[r + 0] = reduce_16_lanes(s00, s01, a0, i, in, h, Loader::load1) * scale;
        z[r + 1] = reduce_16_lanes(s10, s11, a1, i, in, h, Loader::load1) * scale;
        z[r + 2] = reduce_16_lanes(s20, s21, a2, i, in, h, Loader::load1) * scale;
        z[r + 3] = reduce_16_lanes(s30, s31, a3, i, in, h, Loader::load1) * scale;
    }

    for (; r < r1; ++r) {
        const uint8_t* a0 = a_expert + r * row_bytes;
        __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + 16 <= in; i += 16) {
            const __m256 h0 = _mm256_loadu_ps(h + i);
            const __m256 h1 = _mm256_loadu_ps(h + i + 8);
            s00 = _mm256_add_ps(s00, _mm256_mul_ps(Loader::load8(a0, i), h0));
            s01 = _mm256_add_ps(s01, _mm256_mul_ps(Loader::load8(a0, i + 8), h1));
        }
        z[r] = reduce_16_lanes(s00, s01, a0, i, in, h, Loader::load1) * scale;
    }
}

template <typename Loader>
void axpy_cols_avx2_impl(const uint8_t* b_expert, size_t R, size_t out,
                         const float* z, size_t j0, size_t j1, float* y) {
    const size_t row_bytes = out * Loader::kUnit;

    // Tile [j0, j1) into L1-resident strips of 512 floats (2 KB) and unroll 4 ranks per pass.
    // Every y[j] is updated in exact rank order r = 0..R-1.
    for (size_t t0 = j0; t0 < j1; t0 += kOutTile) {
        const size_t t1 = std::min(t0 + kOutTile, j1);
        size_t r = 0;
        for (; r + 4 <= R; r += 4) {
            const uint8_t* b0 = b_expert + (r + 0) * row_bytes;
            const uint8_t* b1 = b_expert + (r + 1) * row_bytes;
            const uint8_t* b2 = b_expert + (r + 2) * row_bytes;
            const uint8_t* b3 = b_expert + (r + 3) * row_bytes;
            const float z0 = z[r + 0], z1 = z[r + 1], z2 = z[r + 2], z3 = z[r + 3];
            const __m256 vz0 = _mm256_set1_ps(z0);
            const __m256 vz1 = _mm256_set1_ps(z1);
            const __m256 vz2 = _mm256_set1_ps(z2);
            const __m256 vz3 = _mm256_set1_ps(z3);

            size_t j = t0;
            for (; j + 16 <= t1; j += 16) {
                __m256 y0 = _mm256_loadu_ps(y + j);
                __m256 y1 = _mm256_loadu_ps(y + j + 8);
                y0 = _mm256_add_ps(y0, _mm256_mul_ps(vz0, Loader::load8(b0, j)));
                y1 = _mm256_add_ps(y1, _mm256_mul_ps(vz0, Loader::load8(b0, j + 8)));
                y0 = _mm256_add_ps(y0, _mm256_mul_ps(vz1, Loader::load8(b1, j)));
                y1 = _mm256_add_ps(y1, _mm256_mul_ps(vz1, Loader::load8(b1, j + 8)));
                y0 = _mm256_add_ps(y0, _mm256_mul_ps(vz2, Loader::load8(b2, j)));
                y1 = _mm256_add_ps(y1, _mm256_mul_ps(vz2, Loader::load8(b2, j + 8)));
                y0 = _mm256_add_ps(y0, _mm256_mul_ps(vz3, Loader::load8(b3, j)));
                y1 = _mm256_add_ps(y1, _mm256_mul_ps(vz3, Loader::load8(b3, j + 8)));
                _mm256_storeu_ps(y + j, y0);
                _mm256_storeu_ps(y + j + 8, y1);
            }
            for (; j + 8 <= t1; j += 8) {
                __m256 y0 = _mm256_loadu_ps(y + j);
                y0 = _mm256_add_ps(y0, _mm256_mul_ps(vz0, Loader::load8(b0, j)));
                y0 = _mm256_add_ps(y0, _mm256_mul_ps(vz1, Loader::load8(b1, j)));
                y0 = _mm256_add_ps(y0, _mm256_mul_ps(vz2, Loader::load8(b2, j)));
                y0 = _mm256_add_ps(y0, _mm256_mul_ps(vz3, Loader::load8(b3, j)));
                _mm256_storeu_ps(y + j, y0);
            }
            for (; j < t1; ++j) {
                float yv = y[j];
                yv += z0 * Loader::load1(b0, j);
                yv += z1 * Loader::load1(b1, j);
                yv += z2 * Loader::load1(b2, j);
                yv += z3 * Loader::load1(b3, j);
                y[j] = yv;
            }
        }
        for (; r < R; ++r) {
            const uint8_t* b0 = b_expert + r * row_bytes;
            const float z0 = z[r];
            const __m256 vz0 = _mm256_set1_ps(z0);

            size_t j = t0;
            for (; j + 16 <= t1; j += 16) {
                __m256 y0 = _mm256_loadu_ps(y + j);
                __m256 y1 = _mm256_loadu_ps(y + j + 8);
                y0 = _mm256_add_ps(y0, _mm256_mul_ps(vz0, Loader::load8(b0, j)));
                y1 = _mm256_add_ps(y1, _mm256_mul_ps(vz0, Loader::load8(b0, j + 8)));
                _mm256_storeu_ps(y + j, y0);
                _mm256_storeu_ps(y + j + 8, y1);
            }
            for (; j + 8 <= t1; j += 8) {
                __m256 y0 = _mm256_loadu_ps(y + j);
                y0 = _mm256_add_ps(y0, _mm256_mul_ps(vz0, Loader::load8(b0, j)));
                _mm256_storeu_ps(y + j, y0);
            }
            for (; j < t1; ++j) {
                y[j] += z0 * Loader::load1(b0, j);
            }
        }
    }
}

}  // namespace

void dot_rows_avx2(const uint8_t* a_expert, Num type, size_t in, float scale,
                   const float* h, size_t r0, size_t r1, float* z) {
    if (type == Num::F16) {
        dot_rows_avx2_impl<LoadF16>(a_expert, in, scale, h, r0, r1, z);
    } else if (type == Num::BF16) {
        dot_rows_avx2_impl<LoadBF16>(a_expert, in, scale, h, r0, r1, z);
    } else {
        dot_rows_avx2_impl<LoadF32>(a_expert, in, scale, h, r0, r1, z);
    }
}

void axpy_cols_avx2(const uint8_t* b_expert, Num type, size_t R, size_t out,
                    const float* z, size_t j0, size_t j1, float* y) {
    if (type == Num::F16) {
        axpy_cols_avx2_impl<LoadF16>(b_expert, R, out, z, j0, j1, y);
    } else if (type == Num::BF16) {
        axpy_cols_avx2_impl<LoadBF16>(b_expert, R, out, z, j0, j1, y);
    } else {
        axpy_cols_avx2_impl<LoadF32>(b_expert, R, out, z, j0, j1, y);
    }
}

}  // namespace basalt::adapter::detail
