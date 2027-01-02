// src/kernels/cpu/iq_avx512_gfni.cpp - AVX-512 + GFNI i-quant rows (IQ2_XXS, IQ2_XS, IQ3_XXS).
// Compiled in its own translation unit with `-mgfni` and dispatched only behind `cpu_avx512_ok() && cpu_gfni_ok()`.
#include "basalt/kernels/cpu/iq_avx512.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/platform/compiler.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstring>

#define BASALT_IQ512_GFNI 1

namespace basalt::kernels::cpu {
namespace {

#include "iq_avx512_rows.inc"

inline float hsum8(__m256 x) {
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

template <int TY, int NT>
inline void row_dot_exact(const uint8_t* row, int nb, const block_q8_K* const* y, float* res) {
    __m256 accum[NT];
    for (int t = 0; t < NT; ++t) accum[t] = _mm256_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt<TY>::bytes;
        _mm_prefetch((const char*) blk + prefetch_ahead, _MM_HINT_T0);
        __m512i acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = zero;
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            Fmt<TY>::decode(blk, j, g, m, sc);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acc[t] = _mm512_dpwssd_epi32(acc[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        const float dw = h2f(u16(blk));
        for (int t = 0; t < NT; ++t) {
            const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(acc[t]), _mm512_extracti64x4_epi64(acc[t], 1));
            accum[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(sumi), accum[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = Fmt<TY>::K * hsum8(accum[t]);
}

template <int TY, int NT>
void exact_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, float sg, float su, bool scaled, float limit,
                   const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_exact<TY, NT>(blob + (size_t) r * gu_row, nb, y, g);
        row_dot_exact<TY, NT>(blob + up_off + (size_t) r * gu_row, nb, y, u);
        for (int t = 0; t < NT; ++t) {
            if (scaled) {
                g[t] *= sg;
                u[t] *= su;
            }
            if (limit > 0.f) {
                g[t] = std::fmin(g[t], limit);
                u[t] = std::fmax(std::fmin(u[t], limit), -limit);
            }
            ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

template <int TY, int NT>
void exact_rows(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_exact<TY, NT>(w + (size_t) r * row_bytes, nb, y, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

template <int TY>
void exact_gu_rows_k(int k, const uint8_t* blob, size_t gu_row, size_t up_off, int nb, float sg, float su, bool scaled,
                     float limit, const void* const* act, float* const* ff, int r0, int r1) {
    switch (k) {
        case 1: exact_gu_rows<TY, 1>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
        case 2: exact_gu_rows<TY, 2>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
        case 3: exact_gu_rows<TY, 3>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
        case 4: exact_gu_rows<TY, 4>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
        case 5: exact_gu_rows<TY, 5>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
        case 6: exact_gu_rows<TY, 6>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
        case 7: exact_gu_rows<TY, 7>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
        default: exact_gu_rows<TY, 8>(blob, gu_row, up_off, nb, sg, su, scaled, limit, act, ff, r0, r1); break;
    }
}

template <int TY>
void exact_rows_k(int k, const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1) {
    switch (k) {
        case 1: exact_rows<TY, 1>(w, row_bytes, nb, act, out, r0, r1); break;
        case 2: exact_rows<TY, 2>(w, row_bytes, nb, act, out, r0, r1); break;
        case 3: exact_rows<TY, 3>(w, row_bytes, nb, act, out, r0, r1); break;
        case 4: exact_rows<TY, 4>(w, row_bytes, nb, act, out, r0, r1); break;
        case 5: exact_rows<TY, 5>(w, row_bytes, nb, act, out, r0, r1); break;
        case 6: exact_rows<TY, 6>(w, row_bytes, nb, act, out, r0, r1); break;
        case 7: exact_rows<TY, 7>(w, row_bytes, nb, act, out, r0, r1); break;
        default: exact_rows<TY, 8>(w, row_bytes, nb, act, out, r0, r1); break;
    }
}

}  // namespace

void iq512_gu_rows_gfni(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                        int nt, float* const* ff, int r0, int r1) {
    switch (type) {
        case 16: gu_rows_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17: gu_rows_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: gu_rows_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

void iq512_rows_gfni(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                     float* const* out, int r0, int r1) {
    switch (type) {
        case 16: dot_rows_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: dot_rows_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: dot_rows_nt<18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

void iq_exact_512_gu_rows_gfni(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                               bool scaled, float limit, const void* const* act, int nt, float* const* ff, int r0,
                               int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int k = nt - t0 < 8 ? nt - t0 : 8;
        switch (type) {
            case 16: exact_gu_rows_k<16>(k, blob, gu_row, up_off, nb, sg, su, scaled, limit, act + t0, ff + t0, r0, r1); break;
            case 17: exact_gu_rows_k<17>(k, blob, gu_row, up_off, nb, sg, su, scaled, limit, act + t0, ff + t0, r0, r1); break;
            case 18: exact_gu_rows_k<18>(k, blob, gu_row, up_off, nb, sg, su, scaled, limit, act + t0, ff + t0, r0, r1); break;
            default: break;
        }
    }
}

void iq_exact_512_rows_gfni(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                            float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int k = nt - t0 < 8 ? nt - t0 : 8;
        switch (type) {
            case 16: exact_rows_k<16>(k, w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 17: exact_rows_k<17>(k, w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 18: exact_rows_k<18>(k, w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            default: break;
        }
    }
}

}  // namespace basalt::kernels::cpu
