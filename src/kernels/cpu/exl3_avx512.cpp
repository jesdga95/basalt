// src/kernels/cpu/exl3_avx512.cpp - the EXL3 rows, prep, and finish on AVX-512 (F + BW + VL + VNNI).
// See exl3_cpu.hpp for the format and exl3_avx2.cpp for the table math; this widens the trellis state decode,
// dot product, and Hadamard prep/finish to 512 bits (16 states per register instead of 8), computing the exact
// same integers and float chain as the AVX2 and scalar kernels.
// Compiled for AVX-512 VNNI without VBMI and reached behind cpu_avx512_novbmi_ok(), so nothing here can fault on an older CPU.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <cmath>
#include <cstdlib>
#include <immintrin.h>

namespace basalt::kernels::cpu::exl3_detail {
namespace {

#include "exl3_avx512_tables.hpp"

BASALT_FORCEINLINE __m512i weights16(__m512i st, __m512i mul1, __m512i ones8) {
    const __m512i x = _mm512_mullo_epi32(st, mul1);
#if defined(__AVX512VNNI__)
    return _mm512_dpbusd_epi32(_mm512_setzero_si512(), x, ones8);
#else
    return _mm512_madd_epi16(_mm512_maddubs_epi16(x, ones8), _mm512_set1_epi16(1));
#endif
}

BASALT_FORCEINLINE __m512i exl3_dpwssd_512(__m512i acc, __m512i w01, __m512i q) {
#if defined(__AVX512VNNI__)
    return _mm512_dpwssd_epi32(acc, w01, q);
#else
    return _mm512_add_epi32(acc, _mm512_madd_epi16(w01, q));
#endif
}

BASALT_FORCEINLINE __m256i fold512(__m512i v) {
    return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
}

// Pure-AVX512F reduction of 8 partial output-group vectors into one 512-bit vector [outputs 0..7 | outputs 8..15].
BASALT_FORCEINLINE __m512i reduce8_512(const __m256i (&acc)[8]) {
    __m512i p[4];
    for (int k = 0; k < 4; ++k)
        p[k] = _mm512_inserti64x4(_mm512_castsi256_si512(acc[k]), acc[k + 4], 1);
    const __m512i b01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[0], p[1]), _mm512_unpackhi_epi32(p[0], p[1]));
    const __m512i b23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p[2], p[3]), _mm512_unpackhi_epi32(p[2], p[3]));
    const __m512i q01 = _mm512_add_epi32(_mm512_unpacklo_epi64(b01, b23), _mm512_unpackhi_epi64(b01, b23));
    return _mm512_shuffle_i32x4(q01, q01, 0xD8);
}

template<int NT, int SH, bool FirstGroup>
BASALT_FORCEINLINE __m256i group_nt1(const uint8_t* bp, size_t tile, const Chunk512& lo, const Chunk512& hi,
                                     const __m512i (&q)[8], __m512i mul1, __m512i ones8, __m512i mask16) {
    (void) NT;
    const __m512i lo_bctl = _mm512_load_si512((const __m512i*) lo.bctl);
    const __m512i lo_bshr = _mm512_load_si512((const __m512i*) lo.bshr);
    const __m512i hi_bctl = _mm512_load_si512((const __m512i*) hi.bctl);
    const __m512i hi_bshr = _mm512_load_si512((const __m512i*) hi.bshr);
    const int lo_off0 = lo.boff[0], lo_off1 = lo.boff[1];
    const int hi_off0 = hi.boff[0], hi_off1 = hi.boff[1];
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 4
#endif
    for (int i = 0; i < 8; i += 2) {
        __m512i st0a, st1a, st0b, st1b;
        states32_512<SH, FirstGroup>(bp + (size_t) i * tile, tile, lo_off0, lo_off1, hi_off0, hi_off1,
                                     lo_bctl, lo_bshr, hi_bctl, hi_bshr, mask16, st0a, st1a);
        const __m512i w01a = _mm512_packs_epi32(weights16(st0a, mul1, ones8), weights16(st1a, mul1, ones8));
        states32_512<SH, FirstGroup>(bp + (size_t) (i + 1) * tile, tile, lo_off0, lo_off1, hi_off0, hi_off1,
                                     lo_bctl, lo_bshr, hi_bctl, hi_bshr, mask16, st0b, st1b);
        const __m512i w01b = _mm512_packs_epi32(weights16(st0b, mul1, ones8), weights16(st1b, mul1, ones8));
        acc0 = exl3_dpwssd_512(acc0, w01a, q[i]);
        acc1 = exl3_dpwssd_512(acc1, w01b, q[i + 1]);
    }
    return fold512(_mm512_add_epi32(acc0, acc1));
}

template<int NT, int SH, bool FirstGroup>
BASALT_FORCEINLINE void group_nt(const uint8_t* bp, size_t tile, const Chunk512& lo, const Chunk512& hi,
                                 const int16_t* const (&qp_b)[NT], __m512i mul1, __m512i ones8, __m512i mask16,
                                 __m256i (&blk)[NT][8], int g) {
    const __m512i lo_bctl = _mm512_load_si512((const __m512i*) lo.bctl);
    const __m512i lo_bshr = _mm512_load_si512((const __m512i*) lo.bshr);
    const __m512i hi_bctl = _mm512_load_si512((const __m512i*) hi.bctl);
    const __m512i hi_bshr = _mm512_load_si512((const __m512i*) hi.bshr);
    const int lo_off0 = lo.boff[0], lo_off1 = lo.boff[1];
    const int hi_off0 = hi.boff[0], hi_off1 = hi.boff[1];
    if constexpr (NT <= 2) {
        __m512i acc0[NT], acc1[NT];
        for (int t = 0; t < NT; ++t) acc0[t] = acc1[t] = _mm512_setzero_si512();
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 4
#endif
        for (int i = 0; i < 8; i += 2) {
            __m512i st0a, st1a, st0b, st1b;
            states32_512<SH, FirstGroup>(bp + (size_t) i * tile, tile, lo_off0, lo_off1, hi_off0, hi_off1,
                                         lo_bctl, lo_bshr, hi_bctl, hi_bshr, mask16, st0a, st1a);
            const __m512i w01a = _mm512_packs_epi32(weights16(st0a, mul1, ones8), weights16(st1a, mul1, ones8));
            states32_512<SH, FirstGroup>(bp + (size_t) (i + 1) * tile, tile, lo_off0, lo_off1, hi_off0, hi_off1,
                                         lo_bctl, lo_bshr, hi_bctl, hi_bshr, mask16, st0b, st1b);
            const __m512i w01b = _mm512_packs_epi32(weights16(st0b, mul1, ones8), weights16(st1b, mul1, ones8));
            for (int t = 0; t < NT; ++t) {
                const __m512i qa = _mm512_load_si512((const __m512i*) (qp_b[t] + 32 * i));
                const __m512i qb = _mm512_load_si512((const __m512i*) (qp_b[t] + 32 * (i + 1)));
                acc0[t] = exl3_dpwssd_512(acc0[t], w01a, qa);
                acc1[t] = exl3_dpwssd_512(acc1[t], w01b, qb);
            }
        }
        for (int t = 0; t < NT; ++t) blk[t][g] = fold512(_mm512_add_epi32(acc0[t], acc1[t]));
    } else {
        __m512i acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
        for (int i = 0; i < 8; ++i) {
            __m512i st0, st1;
            states32_512<SH, FirstGroup>(bp + (size_t) i * tile, tile, lo_off0, lo_off1, hi_off0, hi_off1,
                                         lo_bctl, lo_bshr, hi_bctl, hi_bshr, mask16, st0, st1);
            const __m512i w01 = _mm512_packs_epi32(weights16(st0, mul1, ones8), weights16(st1, mul1, ones8));
            for (int t = 0; t < NT; ++t) {
                const __m512i q = _mm512_load_si512((const __m512i*) (qp_b[t] + 32 * i));
                acc[t] = exl3_dpwssd_512(acc[t], w01, q);
            }
        }
        for (int t = 0; t < NT; ++t) blk[t][g] = fold512(acc[t]);
    }
}

template<int NT, int SH>
void rows_nt_512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1) {
    const Tables512& tb = tables512(k2);
    const int kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    const __m512i mul1 = _mm512_set1_epi32((int) kExl3Mul1);
    const __m512i ones8 = _mm512_set1_epi8(1);
    const __m512i mask16 = _mm512_set1_epi32(0xffff);
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * kt_n * tile;
        __m512 facc[NT];
        for (int t = 0; t < NT; ++t) facc[t] = _mm512_setzero_ps();
        for (int b = 0; b < kt_n / 8; ++b) {
            const uint8_t* bp = wb + (size_t) 8 * b * tile;
            const int16_t* qp_b[NT];
            for (int t = 0; t < NT; ++t) qp_b[t] = a[t]->qp[8 * b];
            __m256i blk[NT][8];
            group_nt<NT, SH, true>(bp, tile, tb.c[0], tb.c[1], qp_b, mul1, ones8, mask16, blk, 0);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (int g = 1; g < 8; ++g)
                group_nt<NT, SH, false>(bp, tile, tb.c[2 * g], tb.c[2 * g + 1], qp_b, mul1, ones8, mask16, blk, g);
            for (int t = 0; t < NT; ++t) {
                const __m512i s = reduce8_512(blk[t]);
                const __m512 d = _mm512_set1_ps(a[t]->d[b]);
                const __m512i c510 = _mm512_set1_epi32((int) ((uint32_t) a[t]->qs[b] * 510u));
                facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s, c510)), d, facc[t]);
            }
        }
        const __m512 kinv = _mm512_set1_ps(kExl3KInv);
        for (int t = 0; t < NT; ++t) {
            const __m512 off = _mm512_set1_ps(a[t]->off);
            _mm512_storeu_ps(out[t] + 16 * band, _mm512_fmadd_ps(facc[t], kinv, off));
        }
    }
}

template<int SH>
void rows_nt1_512(int k2, const uint8_t* w, int n_in, const Exl3Act* a, float* out, int r0, int r1) {
    const Tables512& tb = tables512(k2);
    const int kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    const __m512i mul1 = _mm512_set1_epi32((int) kExl3Mul1);
    const __m512i ones8 = _mm512_set1_epi8(1);
    const __m512i mask16 = _mm512_set1_epi32(0xffff);
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint8_t* wb = w + (size_t) band * kt_n * tile;
        __m512 facc = _mm512_setzero_ps();
        for (int b = 0; b < kt_n / 8; ++b) {
            if (a->d[b] == 0.0f) continue;
            const uint8_t* bp = wb + (size_t) 8 * b * tile;
            __m512i q[8];
            for (int i = 0; i < 8; ++i) q[i] = _mm512_load_si512((const __m512i*) a->qp[8 * b + i]);
            __m256i blk[8];
            blk[0] = group_nt1<1, SH, true>(bp, tile, tb.c[0], tb.c[1], q, mul1, ones8, mask16);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (int g = 1; g < 8; ++g)
                blk[g] = group_nt1<1, SH, false>(bp, tile, tb.c[2 * g], tb.c[2 * g + 1], q, mul1, ones8, mask16);
            const __m512i s = reduce8_512(blk);
            const __m512 d = _mm512_set1_ps(a->d[b]);
            const __m512i c510 = _mm512_set1_epi32((int) ((uint32_t) a->qs[b] * 510u));
            facc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s, c510)), d, facc);
        }
        const __m512 kinv = _mm512_set1_ps(kExl3KInv);
        const __m512 off = _mm512_set1_ps(a->off);
        _mm512_storeu_ps(out + 16 * band, _mm512_fmadd_ps(facc, kinv, off));
    }
}

template<int SH>
void rows_sh_512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: rows_nt1_512<SH>(k2, w, n_in, a[0], out[0], r0, r1); break;
        case 2: rows_nt_512<2, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 3: rows_nt_512<3, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 4: rows_nt_512<4, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 5: rows_nt_512<5, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 6: rows_nt_512<6, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 7: rows_nt_512<7, SH>(k2, w, n_in, a, out, r0, r1); break;
        default: rows_nt_512<8, SH>(k2, w, n_in, a, out, r0, r1); break;
    }
}

// hadamard128's butterflies on one block of 128 floats in eight 512-bit registers (pure AVX512F):
// identical addition/subtraction order and final scale as exl3_avx2.cpp's fwht128.
BASALT_FORCEINLINE void fwht128_512(__m512 r[8]) {
    for (int i = 0; i < 8; ++i) {
        __m512 v = r[i], b;
        b = _mm512_permute_ps(v, 0xB1);
        v = _mm512_mask_sub_ps(_mm512_add_ps(v, b), 0xAAAA, b, v);
        b = _mm512_permute_ps(v, 0x4E);
        v = _mm512_mask_sub_ps(_mm512_add_ps(v, b), 0xCCCC, b, v);
        b = _mm512_shuffle_f32x4(v, v, 0xB1);
        v = _mm512_mask_sub_ps(_mm512_add_ps(v, b), 0xF0F0, b, v);
        b = _mm512_shuffle_f32x4(v, v, 0x4E);
        r[i] = _mm512_mask_sub_ps(_mm512_add_ps(v, b), 0xFF00, b, v);
    }
    for (int len = 1; len < 8; len <<= 1)
        for (int i = 0; i < 8; i += len << 1)
            for (int j = i; j < i + len; ++j) {
                const __m512 a = r[j], c = r[j + len];
                r[j] = _mm512_add_ps(a, c);
                r[j + len] = _mm512_sub_ps(a, c);
            }
    const __m512 scale = _mm512_set1_ps(1.0f / std::sqrt((float) kExl3Had));
    for (int i = 0; i < 8; ++i) r[i] = _mm512_mul_ps(r[i], scale);
}

BASALT_FORCEINLINE __m512 f16x16(const uint8_t* p) {
    return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) p));
}

BASALT_FORCEINLINE float max8(__m256 m) {
    __m128 v = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_max_ss(v, _mm_shuffle_ps(v, v, 1)));
}

BASALT_FORCEINLINE int32_t sum4(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1)));
}

}  // namespace

void prep_avx512(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a) {
    alignas(64) static constexpr int32_t kQpIdx512[16] = {0, 4, 2, 6, 0, 4, 2, 6, 1, 5, 3, 7, 1, 5, 3, 7};
    const __m512i ix512 = _mm512_load_si512((const __m512i*) kQpIdx512);
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
    float sum = 0.0f;
    for (int b = 0; b < n / kExl3Had; ++b) {
        __m512 r[8];
        for (int i = 0; i < 8; ++i)
            r[i] = _mm512_mul_ps(_mm512_loadu_ps(x + b * kExl3Had + 16 * i), f16x16(suh_f16 + 2 * (b * kExl3Had + 16 * i)));
        fwht128_512(r);
        __m512 m = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(r[0]), abs_mask));
        for (int i = 1; i < 8; ++i)
            m = _mm512_max_ps(m, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(r[i]), abs_mask)));
        const __m256 m8 = _mm256_max_ps(_mm512_castps512_ps256(m),
                                        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(m), 1)));
        const float amax = max8(m8);
        const bool live = amax >= kExl3MinAmax;
        const __m512 inv = _mm512_set1_ps(live ? 32767.0f / amax : 0.0f);
        a.d[b] = live ? amax / 32767.0f : 0.0f;
        __m512i qs = _mm512_setzero_si512();
        for (int kt = 0; kt < 8; ++kt) {
            const __m512i q32 = _mm512_cvtps_epi32(_mm512_mul_ps(r[kt], inv));
            qs = _mm512_add_epi32(qs, q32);
            const __m256i q16_256 = _mm512_cvtepi32_epi16(q32);
            _mm512_store_si512((__m512i*) a.qp[8 * b + kt],
                               _mm512_permutexvar_epi32(ix512, _mm512_castsi256_si512(q16_256)));
        }
        const __m256i qs8 = _mm256_add_epi32(_mm512_castsi512_si256(qs), _mm512_extracti64x4_epi64(qs, 1));
        const int32_t qsum = sum4(_mm_add_epi32(_mm256_castsi256_si128(qs8), _mm256_extracti128_si256(qs8, 1)));
        a.qs[b] = qsum;
        sum = std::fma((float) qsum, a.d[b], sum);
    }
    a.off = sum * kExl3Offset;
}

void finish_avx512(float* v, const uint8_t* svh_f16, int r0, int r1) {
    for (int b = r0; b < r1; b += kExl3Had) {
        __m512 r[8];
        for (int i = 0; i < 8; ++i) r[i] = _mm512_loadu_ps(v + b + 16 * i);
        fwht128_512(r);
        for (int i = 0; i < 8; ++i) _mm512_storeu_ps(v + b + 16 * i, _mm512_mul_ps(r[i], f16x16(svh_f16 + 2 * (b + 16 * i))));
    }
}

void rows_avx512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    const int sh = tables512(k2).share;
    if (sh == 4) rows_sh_512<4>(k2, w, n_in, a, nt, out, r0, r1);
    else if (sh == 2) rows_sh_512<2>(k2, w, n_in, a, nt, out, r0, r1);
    else rows_sh_512<1>(k2, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
