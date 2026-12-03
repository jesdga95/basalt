// src/kernels/cpu/kq_avx2.cpp - AVX-2 multi-token dot products for K-quant (Q2_K..Q6_K), Q5_0, Q5_1, and Q8_0 expert
// rows, BIT-EXACT against ggml-cpu's own dot products.
//
// For Q2_K..Q6_K, ggml-cpu runs the same AVX2 integer chain in both its AVX2 and AVX-512 objects; moving the token
// loop inside the block loop (and unpacking only one sub-block at a time so weight vectors stay in YMM registers)
// amortizes weight loads and bit-unpacking across tokens while preserving every integer sum and float FMA order.
#include "basalt/kernels/cpu/kq_avx2.hpp"

#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

constexpr int MAXT = 8;   // the verify window's tokens per group (kVerifyMaxT)

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}
inline float half_at(const void* block, int i) {
    ggml_half h;
    std::memcpy(&h, (const uint8_t*) block + 2 * i, 2);
    return h2f(h);
}

// ---- ggml's helpers (ggml-cpu/arch/x86/quants.c, the AVX2 / non-VNNI forms), verbatim
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
inline __m256i bytes_from_bits_32(const uint8_t* x) {
    uint32_t x32;
    std::memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101,
                                                0x0000000000000000);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) x32), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}
inline __m256i bytes_from_nibbles_32(const uint8_t* rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i*) rsi);
    const __m256i bytes = _mm256_insertf128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1);
    const __m256i lowMask = _mm256_set1_epi8(0xF);
    return _mm256_and_si256(lowMask, bytes);
}
inline __m256 sum_i16_pairs_float(const __m256i x) {
    const __m256i ones = _mm256_set1_epi16(1);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, x));
}
inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
    return sum_i16_pairs_float(_mm256_maddubs_epi16(ax, sy));
}

alignas(32) const uint8_t k_shuffle_k4[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};
inline __m256i get_scale_shuffle_k4(int i) { return _mm256_load_si256((const __m256i*) k_shuffle_k4 + i); }

alignas(32) const uint8_t k_shuffle_q3k[128] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};
inline __m256i get_scale_shuffle_q3k(int i) { return _mm256_load_si256((const __m256i*) k_shuffle_q3k + i); }

alignas(16) const uint8_t k_shuffle_q6k[128] = {
     0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
     4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
     8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
    10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
    12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
    14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15};
inline __m128i get_scale_shuffle_q6k(int i) { return _mm_load_si128((const __m128i*) k_shuffle_q6k + i); }

// ---- Q2_K x Q8_K (ggml_vec_dot_q2_K_q8_K)
template<int NT, int K>
inline void q2k_step(const __m256i q2bits, const __m256i scales_j, const __m256i m3, const void* const* act, int i,
                     int q8_base, __m256i* sumi) {
    const __m256i q2 = (K == 0) ? _mm256_and_si256(q2bits, m3)
                                : _mm256_and_si256(_mm256_srli_epi16(q2bits, 2 * K), m3);
    const __m256i sc = _mm256_shuffle_epi8(scales_j, get_scale_shuffle_q3k(K));
    const int q8_off = q8_base + K * 32;
    for (int t = 0; t < NT; ++t) {
        const __m256i q8 = _mm256_loadu_si256((const __m256i*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(sc, _mm256_maddubs_epi16(q2, q8)));
    }
}

template<int NT>
void q2k_dot(const block_q2_K* x, int nb, const void* const* act, float* res) {
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0xF);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* dm_ptr = (const uint8_t*) &x[i] + sizeof(block_q2_K) - 4;
        const float xd = half_at(dm_ptr, 0), xdmin = half_at(dm_ptr, 1);
        const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*) x[i].scales);
        const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);
        const __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
        const __m256i mins = _mm256_cvtepi8_epi16(mins8);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float dmin = -y->d * xdmin;
            const __m256i prod = _mm256_madd_epi16(mins, _mm256_loadu_si256((const __m256i*) y->bsums));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(prod), acc[t]);
            sumi[t] = _mm256_setzero_si256();
        }
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales8);
        const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const __m256i sc0 = _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1);
        const __m256i sc1 = _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1);

        const __m256i q2_0 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 0));
        q2k_step<NT, 0>(q2_0, sc0, m3, act, i, 0, sumi);
        q2k_step<NT, 1>(q2_0, sc0, m3, act, i, 0, sumi);
        q2k_step<NT, 2>(q2_0, sc0, m3, act, i, 0, sumi);
        q2k_step<NT, 3>(q2_0, sc0, m3, act, i, 0, sumi);

        const __m256i q2_1 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32));
        q2k_step<NT, 0>(q2_1, sc1, m3, act, i, 128, sumi);
        q2k_step<NT, 1>(q2_1, sc1, m3, act, i, 128, sumi);
        q2k_step<NT, 2>(q2_1, sc1, m3, act, i, 128, sumi);
        q2k_step<NT, 3>(q2_1, sc1, m3, act, i, 128, sumi);

        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q3_K x Q8_K (ggml_vec_dot_q3_K_q8_K)
template<int NT, int B>
inline void q3k_quarter(const __m256i q3bits, const __m256i hbits, const __m256i scales_j, const __m256i m3,
                        const void* const* act, int i, __m256i* sumi) {
    constexpr int k = B & 3;
    const __m256i q3l = (k == 0) ? _mm256_and_si256(q3bits, m3)
                                 : _mm256_and_si256(_mm256_srli_epi16(q3bits, 2 * k), m3);
    const __m256i bitmask = _mm256_set1_epi8((char) (1u << B));
    const __m256i q3h = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, bitmask), B), 2);
    const __m256i sc = _mm256_shuffle_epi8(scales_j, get_scale_shuffle_q3k(k));
    constexpr int q8_off = B * 32;
    for (int t = 0; t < NT; ++t) {
        const __m256i q8 = _mm256_loadu_si256((const __m256i*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
        const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(q3l, q8), _mm256_maddubs_epi16(q3h, q8));
        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(sc, p16));
    }
}

template<int NT>
void q3k_dot(const block_q3_K* x, int nb, const void* const* act, float* res) {
    static const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m32 = _mm_set1_epi8(32);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float xd = h2f(x[i].d);
        uint32_t aux[3];
        std::memcpy(aux, x[i].scales, 12);
        __m128i scales128 = _mm_set_epi32(
            (int) (((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
            (int) (((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
            (int) ((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
            (int) ((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
        const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const __m256i sc0 = _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1);
        const __m256i sc1 = _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1);
        const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].hmask);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();

        const __m256i q3b0 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 0));
        q3k_quarter<NT, 0>(q3b0, hbits, sc0, m3, act, i, sumi);
        q3k_quarter<NT, 1>(q3b0, hbits, sc0, m3, act, i, sumi);
        q3k_quarter<NT, 2>(q3b0, hbits, sc0, m3, act, i, sumi);
        q3k_quarter<NT, 3>(q3b0, hbits, sc0, m3, act, i, sumi);

        const __m256i q3b1 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32));
        q3k_quarter<NT, 4>(q3b1, hbits, sc1, m3, act, i, sumi);
        q3k_quarter<NT, 5>(q3b1, hbits, sc1, m3, act, i, sumi);
        q3k_quarter<NT, 6>(q3b1, hbits, sc1, m3, act, i, sumi);
        q3k_quarter<NT, 7>(q3b1, hbits, sc1, m3, act, i, sumi);

        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q4_K x Q8_K (ggml_vec_dot_q4_K_q8_K)
template<int NT>
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, float* res) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
    for (int i = 0; i < nb; ++i) {
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float dmin = -y->d * xdmin;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
            sumi[t] = _mm256_setzero_si256();
        }
        for (int j = 0; j < QK_K / 64; ++j) {
            const int q8_off = j * 64;
            {
                const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
                const __m256i q4l = _mm256_and_si256(_mm256_loadu_si256((const __m256i*) (x[i].qs + j * 32)), m4);
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8l = _mm256_loadu_si256((const __m256i*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l)));
                }
            }
            {
                const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
                const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i*) (x[i].qs + j * 32)), 4), m4);
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8h = _mm256_loadu_si256((const __m256i*) (((const block_q8_K*) act[t] + i)->qs + q8_off + 32));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h)));
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = acc_m[t];
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum_float_8(acc[t]) + _mm_cvtss_f32(m);
    }
}

// ---- Q5_K x Q8_K (ggml_vec_dot_q5_K_q8_K)
template<int NT, int B>
inline void q5k_step(const __m256i q5bits, const __m256i hbits, const __m256i scales, const __m256i m4,
                     const void* const* act, int i, __m256i* sumi) {
    const __m256i scale = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(B));
    const __m256i q5l = (B & 1) == 0 ? _mm256_and_si256(q5bits, m4)
                                     : _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
    const __m256i q5h = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, _mm256_set1_epi8((char) (1u << B))), B), 4);
    const __m256i q5 = _mm256_add_epi8(q5l, q5h);
    constexpr int q8_off = B * 32;
    for (int t = 0; t < NT; ++t) {
        const __m256i q8 = _mm256_loadu_si256((const __m256i*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(scale, _mm256_maddubs_epi16(q5, q8)));
    }
}

template<int NT>
void q5k_dot(const block_q5_K* x, int nb, const void* const* act, float* res) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.f; }
    for (int i = 0; i < nb; ++i) {
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float dmin = -y->d * xdmin;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs[t] += dmin * (float) _mm_extract_epi32(hsum, 0);
            sumi[t] = _mm256_setzero_si256();
        }
        const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].qh);
        const __m256i qs0 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 0));
        q5k_step<NT, 0>(qs0, hbits, scales, m4, act, i, sumi);
        q5k_step<NT, 1>(qs0, hbits, scales, m4, act, i, sumi);
        const __m256i qs1 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32));
        q5k_step<NT, 2>(qs1, hbits, scales, m4, act, i, sumi);
        q5k_step<NT, 3>(qs1, hbits, scales, m4, act, i, sumi);
        const __m256i qs2 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 64));
        q5k_step<NT, 4>(qs2, hbits, scales, m4, act, i, sumi);
        q5k_step<NT, 5>(qs2, hbits, scales, m4, act, i, sumi);
        const __m256i qs3 = _mm256_loadu_si256((const __m256i*) (x[i].qs + 96));
        q5k_step<NT, 6>(qs3, hbits, scales, m4, act, i, sumi);
        q5k_step<NT, 7>(qs3, hbits, scales, m4, act, i, sumi);
        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q6_K x Q8_K (ggml_vec_dot_q6_K_q8_K)
template<int NT, int K>
inline void q6k_step(const __m256i q4bits, const __m256i q4bitsH, const __m128i scales, int is_base, int q8_base,
                     const __m256i m4, const __m256i m2, const __m256i m32s, const void* const* act, int i,
                     __m256i* sumi) {
    const __m256i q4l = (K < 2) ? _mm256_and_si256(q4bits, m4)
                                : _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
    const __m256i q4h = (K == 0) ? _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m2), 4)
                                 : _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bitsH, 2 * K), m2), 4);
    const __m256i q4 = _mm256_or_si256(q4l, q4h);
    const __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle_q6k(is_base + K)));
    const int q8_off = q8_base + K * 32;
    for (int t = 0; t < NT; ++t) {
        const __m256i q8 = _mm256_loadu_si256((const __m256i*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
        const __m256i p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(q4, q8), _mm256_maddubs_epi16(m32s, q8));
        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(sc, p16));
    }
}

template<int NT>
void q6k_dot(const block_q6_K* x, int nb, const void* const* act, float* res) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m2 = _mm256_set1_epi8(3);
    const __m256i m32s = _mm256_set1_epi8(32);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float xd = h2f(x[i].d);
        const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        for (int j = 0; j < QK_K / 128; ++j) {
            const __m256i ql0 = _mm256_loadu_si256((const __m256i*) (x[i].ql + j * 64 + 0));
            const __m256i ql1 = _mm256_loadu_si256((const __m256i*) (x[i].ql + j * 64 + 32));
            const __m256i qh = _mm256_loadu_si256((const __m256i*) (x[i].qh + j * 32));
            const int is = j * 4;
            const int q8_base = j * 128;
            q6k_step<NT, 0>(ql0, qh, scales, is, q8_base, m4, m2, m32s, act, i, sumi);
            q6k_step<NT, 1>(ql1, qh, scales, is, q8_base, m4, m2, m32s, act, i, sumi);
            q6k_step<NT, 2>(ql0, qh, scales, is, q8_base, m4, m2, m32s, act, i, sumi);
            q6k_step<NT, 3>(ql1, qh, scales, is, q8_base, m4, m2, m32s, act, i, sumi);
        }
        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q5_0 x Q8_0 (ggml_vec_dot_q5_0_q8_0, __AVX2__)
template<int NT>
void q5_0_dot(const block_q5_0* x, int nb, const void* const* act, float* res) {
    const __m256i mhi = _mm256_set1_epi8((char) 0xF0);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const float xd = h2f(x[ib].d);
        __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        __m256i bxhi = _mm256_andnot_si256(bytes_from_bits_32(x[ib].qh), mhi);
        qx = _mm256_or_si256(qx, bxhi);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m256 d = _mm256_set1_ps(xd * h2f(y->d));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = mul_sum_us8_pairs_float(ax, sy);
            acc[t] = _mm256_fmadd_ps(d, q, acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ---- Q5_1 x Q8_1 (ggml_vec_dot_q5_1_q8_1, __AVX2__)
template<int NT>
void q5_1_dot(const block_q5_1* x, int nb, const void* const* act, float* res) {
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.0f; }
    for (int ib = 0; ib < nb; ++ib) {
        const __m256 dx = _mm256_set1_ps(half_at(&x[ib], 0));
        const float xm = half_at(&x[ib], 1);
        __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        __m256i bxhi = bytes_from_bits_32(x[ib].qh);
        bxhi = _mm256_and_si256(bxhi, _mm256_set1_epi8(0x10));
        qx = _mm256_or_si256(qx, bxhi);
        for (int t = 0; t < NT; ++t) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            summs[t] += xm * half_at(y, 1);
            const __m256 dy = _mm256_set1_ps(half_at(y, 0));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256 q = mul_sum_us8_pairs_float(qx, qy);
            acc[t] = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q8_0 x Q8_0 (ggml_vec_dot_q8_0_q8_0, __AVX2__; mul_sum_i8_pairs_float without AVX-VNNI-INT8)
template<int NT>
void q8_0_dot(const block_q8_0* x, int nb, const void* const* act, float* res) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const float xd = h2f(x[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m256 d = _mm256_set1_ps(xd * h2f(y->d));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = mul_sum_us8_pairs_float(ax, sy);
            acc[t] = _mm256_fmadd_ps(d, q, acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

template<int NT, typename DotFn>
void rows_loop(DotFn dot, const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0,
               int r1) {
    float s[NT];
    for (int r = r0; r < r1; ++r) {
        dot(w + (size_t) r * row_bytes, nb, act, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

template<int NT>
void rows_nt(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
             int r1) {
    switch (type) {
        case GGML_TYPE_Q2_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q2k_dot<NT>((const block_q2_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q3_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q3k_dot<NT>((const block_q3_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q4_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q4k_dot<NT>((const block_q4_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q5_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q5k_dot<NT>((const block_q5_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q6_K: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q6k_dot<NT>((const block_q6_K*) p, nb, a, s); }, w, row_bytes, n / QK_K, act, out, r0, r1); break;
        case GGML_TYPE_Q5_0: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q5_0_dot<NT>((const block_q5_0*) p, nb, a, s); }, w, row_bytes, n / QK5_0, act, out, r0, r1); break;
        case GGML_TYPE_Q5_1: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q5_1_dot<NT>((const block_q5_1*) p, nb, a, s); }, w, row_bytes, n / QK5_1, act, out, r0, r1); break;
        case GGML_TYPE_Q8_0: rows_loop<NT>([](const uint8_t* p, int nb, const void* const* a, float* s) { q8_0_dot<NT>((const block_q8_0*) p, nb, a, s); }, w, row_bytes, n / QK8_0, act, out, r0, r1); break;
        default: break;
    }
}

}  // namespace

bool kq256_supported(int type) noexcept {
    return type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q8_0;
}

void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    if (rows <= 0 || nt <= 0) return;
    // each row is read once per chunk of up to MAXT tokens: the router streams once per prediction
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        for (int r = 0; r < rows; ++r) {
            const uint16_t* wr = w + (size_t) r * (size_t) cols;
            __m256 acc[MAXT];
            for (int t = 0; t < m; ++t) acc[t] = _mm256_setzero_ps();
            int c = 0;
            for (; c + 8 <= cols; c += 8) {
                const __m256 wf = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wr + c))), 16));
                for (int t = 0; t < m; ++t)
                    acc[t] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + (size_t) (t0 + t) * (size_t) cols + c), acc[t]);
            }
            for (int t = 0; t < m; ++t) {
                float s = hsum_float_8(acc[t]);
                for (int cc = c; cc < cols; ++cc) {
                    const uint32_t bits = (uint32_t) wr[cc] << 16;
                    float wf; std::memcpy(&wf, &bits, sizeof wf);
                    s = std::fma(wf, x[(size_t) (t0 + t) * (size_t) cols + cc], s);
                }
                out[(size_t) (t0 + t) * (size_t) rows + r] = s;
            }
        }
    }
}

void kq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    constexpr int kTile = 64;
    float ub[MAXT][kTile];
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        for (int a = r0; a < r1; a += kTile) {
            const int b = a + kTile < r1 ? a + kTile : r1;
            float* up[MAXT];
            for (int t = 0; t < m; ++t) up[t] = ub[t];
            kq256_rows(type, blob, gu_row, n, act + t0, m, ff + t0, a, b);
            kq256_rows(type, blob + up_off + (size_t) a * gu_row, gu_row, n, act + t0, m, up, 0, b - a);
            for (int t = 0; t < m; ++t)
                for (int r = a; r < b; ++r) {
                    const float g = ff[t0 + t][r], u = ub[t][r - a];
                    ff[t0 + t][r] = (g / (1.f + std::exp(-g))) * u;
                }
        }
    }
}

void kq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        switch (m) {
            case 1: rows_nt<1>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 2: rows_nt<2>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 3: rows_nt<3>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 4: rows_nt<4>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 5: rows_nt<5>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 6: rows_nt<6>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 7: rows_nt<7>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 8: rows_nt<8>(type, w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            default: break;
        }
    }
}

}  // namespace basalt::kernels::cpu
