// src/kernels/cpu/fitq_avx512.cpp - FITQ 2.0 AVX-512 (no VBMI required) kernels.
// Isolated compilation unit (listed in tools/check_isa_isolation.py).
// Bit-identical to fitq_cpu.cpp scalar reference on every code (fq0p5..fq6 and plain8).
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/platform/compiler.hpp"

#include <immintrin.h>
#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu::fitq_detail {
namespace {

BASALT_FORCEINLINE void apply_signs_16(__m512& v, uint32_t mask16) noexcept {
    const __mmask16 km = (__mmask16) mask16;
    v = _mm512_mask_sub_ps(v, km, _mm512_setzero_ps(), v);
}

BASALT_FORCEINLINE void fwht128_avx512(__m512 r[8]) noexcept {
    const __m512i neg_odd = _mm512_setr_epi32(
        0, 0x80000000u, 0, 0x80000000u, 0, 0x80000000u, 0, 0x80000000u,
        0, 0x80000000u, 0, 0x80000000u, 0, 0x80000000u, 0, 0x80000000u);
    const __m512i neg_hi2 = _mm512_setr_epi32(
        0, 0, 0x80000000u, 0x80000000u, 0, 0, 0x80000000u, 0x80000000u,
        0, 0, 0x80000000u, 0x80000000u, 0, 0, 0x80000000u, 0x80000000u);
    const __m512i neg_hi4 = _mm512_setr_epi32(
        0, 0, 0, 0, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
        0, 0, 0, 0, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u);
    const __m512i neg_hi8 = _mm512_setr_epi32(
        0, 0, 0, 0, 0, 0, 0, 0,
        0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
        0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u);
    for (int i = 0; i < 8; ++i) {
        __m512 v = r[i];
        v = _mm512_add_ps(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), neg_odd)),
                          _mm512_permute_ps(v, _MM_SHUFFLE(2, 3, 0, 1)));
        v = _mm512_add_ps(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), neg_hi2)),
                          _mm512_permute_ps(v, _MM_SHUFFLE(1, 0, 3, 2)));
        v = _mm512_add_ps(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), neg_hi4)),
                          _mm512_shuffle_f32x4(v, v, _MM_SHUFFLE(2, 3, 0, 1)));
        r[i] = _mm512_add_ps(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), neg_hi8)),
                             _mm512_shuffle_f32x4(v, v, _MM_SHUFFLE(1, 0, 3, 2)));
    }
    for (int len = 1; len < 8; len <<= 1) {
        for (int i = 0; i < 8; i += len << 1) {
            for (int j = i; j < i + len; ++j) {
                const __m512 a = r[j], c = r[j + len];
                r[j] = _mm512_add_ps(a, c);
                r[j + len] = _mm512_sub_ps(a, c);
            }
        }
    }
    const __m512 scale = _mm512_set1_ps(1.0f / std::sqrt((float) kFitqHad));
    for (int i = 0; i < 8; ++i) r[i] = _mm512_mul_ps(r[i], scale);
}

BASALT_FORCEINLINE int32_t dot16_u8_s8(__m128i qu, __m128i as) noexcept {
    const __m128i p = _mm_maddubs_epi16(qu, as);
    const __m128i s = _mm_madd_epi16(p, _mm_set1_epi16(1));
    const __m128i s2 = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i s3 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s3);
}

BASALT_FORCEINLINE int32_t dot16_s8_s8(__m128i qs, __m128i as) noexcept {
    const __m128i p = _mm_maddubs_epi16(_mm_abs_epi8(qs), _mm_sign_epi8(as, qs));
    const __m128i s = _mm_madd_epi16(p, _mm_set1_epi16(1));
    const __m128i s2 = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i s3 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s3);
}

}  // namespace

void prep_blocks_avx512(const float* x, const uint32_t* sign_in, int b0, int b1, FitqAct& a) {
    __m512 r[8];
    const __m512 vmin = _mm512_set1_ps(-127.0f);
    const __m512 vmax = _mm512_set1_ps(127.0f);
    for (int b = b0; b < b1; ++b) {
        const int off = b * kFitqHad;
        if (sign_in) {
            const uint32_t* sp = sign_in + (off >> 5);
            for (int i = 0; i < 8; ++i) {
                r[i] = _mm512_loadu_ps(x + off + i * 16);
                apply_signs_16(r[i], (sp[i >> 1] >> ((i & 1) * 16)) & 0xFFFFu);
            }
            fwht128_avx512(r);
        } else {
            for (int i = 0; i < 8; ++i) r[i] = _mm512_loadu_ps(x + off + i * 16);
        }
        __m512 mx = _mm512_setzero_ps();
        for (int i = 0; i < 8; ++i) mx = _mm512_max_ps(mx, _mm512_abs_ps(r[i]));
        float amax = _mm512_reduce_max_ps(mx);
        if (amax < 1e-8f) amax = 1e-8f;
        const __m512 s_inv = _mm512_set1_ps(127.0f / amax);
        const float sc = amax / 127.0f;
        __m512i sa_v = _mm512_setzero_si512();
        for (int i = 0; i < 8; ++i) {
            __m512 qf = _mm512_roundscale_ps(_mm512_mul_ps(r[i], s_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            qf = _mm512_max_ps(vmin, _mm512_min_ps(vmax, qf));
            const __m512i qi = _mm512_cvtps_epi32(qf);
            sa_v = _mm512_add_epi32(sa_v, qi);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(a.a + off + i * 16), _mm512_cvtepi32_epi8(qi));
        }
        a.scale[b] = sc;
        a.sum_a[b] = _mm512_reduce_add_epi32(sa_v);
    }
}

void rows_avx512(int type, const uint8_t* w, const float* s_row, float unit, int n_in, const FitqAct* const* a, int nt,
                 float* const* out, int r0, int r1) {
    const float c_eff = fitq_c_eff(type);
    const int n_blocks = n_in / kFitqHad;
    const __m512i kOnes = _mm512_set1_epi16(1);
    if (type == kFitqPlain8) {
        const __m512i kXor = _mm512_set1_epi8((char) 0x80u);
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + (size_t) r * (size_t) n_in;
            float acc[kFitqMaxTokens] = {};
            for (int b = 0; b < n_blocks; ++b) {
                const int off = b * kFitqHad;
                __m512i sum[kFitqMaxTokens];
                for (int t = 0; t < nt; ++t) sum[t] = _mm512_setzero_si512();
                for (int k = 0; k < kFitqHad; k += 64) {
                    const __m512i qs = _mm512_xor_si512(
                        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(wr + off + k)), kXor);
                    const __mmask64 neg = _mm512_movepi8_mask(qs);
                    const __m512i qa = _mm512_abs_epi8(qs);
                    for (int t = 0; t < nt; ++t) {
                        const __m512i av = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a[t]->a + off + k));
                        const __m512i sa = _mm512_mask_sub_epi8(av, neg, _mm512_setzero_si512(), av);
                        const __m512i p = _mm512_maddubs_epi16(qa, sa);
                        sum[t] = _mm512_add_epi32(sum[t], _mm512_madd_epi16(p, kOnes));
                    }
                }
                for (int t = 0; t < nt; ++t)
                    acc[t] = std::fmaf((float) _mm512_reduce_add_epi32(sum[t]), a[t]->scale[b], acc[t]);
            }
            const float sc = s_row[r] * unit;
            for (int t = 0; t < nt; ++t) out[t][r] = sc * std::fmaf(-c_eff, a[t]->bias_term, acc[t]);
        }
        return;
    }
    const FitqCodeDesc& c = fitq_code_desc(type);
    const bool xor_s8 = c.xor_s8;
    const int kt_n = n_in / 16;
    alignas(64) int8_t qs[256];
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint32_t* wb = reinterpret_cast<const uint32_t*>(w) + (size_t) band * (size_t) kt_n * (size_t) c.W;
        float acc[kFitqMaxTokens][16] = {};
        for (int b = 0; b < n_blocks; ++b) {
            int32_t sum[kFitqMaxTokens][16] = {};
            for (int tk = 0; tk < 8; ++tk) {
                const int kt = b * 8 + tk;
                fitq_decode_ring_s8_256(type, wb + (size_t) kt * (size_t) c.W, qs);
                const int k0 = kt * 16;
                __m128i av[kFitqMaxTokens];
                for (int t = 0; t < nt; ++t) av[t] = _mm_load_si128(reinterpret_cast<const __m128i*>(a[t]->a + k0));
                if (!xor_s8) {
                    for (int rr = 0; rr < 16; ++rr) {
                        const __m128i qv = _mm_load_si128(reinterpret_cast<const __m128i*>(qs + rr * 16));
                        for (int t = 0; t < nt; ++t) sum[t][rr] += dot16_u8_s8(qv, av[t]);
                    }
                } else {
                    for (int rr = 0; rr < 16; ++rr) {
                        const __m128i qv = _mm_load_si128(reinterpret_cast<const __m128i*>(qs + rr * 16));
                        for (int t = 0; t < nt; ++t) sum[t][rr] += dot16_s8_s8(qv, av[t]);
                    }
                }
            }
            for (int rr = 0; rr < 16; ++rr)
                for (int t = 0; t < nt; ++t) acc[t][rr] = std::fmaf((float) sum[t][rr], a[t]->scale[b], acc[t][rr]);
        }
        for (int rr = 0; rr < 16; ++rr) {
            const int r = band * 16 + rr;
            const float sc = s_row[r] * unit;
            for (int t = 0; t < nt; ++t) out[t][r] = sc * std::fmaf(-c_eff, a[t]->bias_term, acc[t][rr]);
        }
    }
}

void finish_avx512(float* v, const uint32_t* sign_out, int r0, int r1) {
    __m512 r[8];
    for (int off = r0; off < r1; off += kFitqHad) {
        for (int i = 0; i < 8; ++i) r[i] = _mm512_loadu_ps(v + off + i * 16);
        fwht128_avx512(r);
        if (sign_out) {
            const uint32_t* sp = sign_out + (off >> 5);
            for (int i = 0; i < 8; ++i) {
                apply_signs_16(r[i], (sp[i >> 1] >> ((i & 1) * 16)) & 0xFFFFu);
                _mm512_storeu_ps(v + off + i * 16, r[i]);
            }
        } else {
            for (int i = 0; i < 8; ++i) _mm512_storeu_ps(v + off + i * 16, r[i]);
        }
    }
}

}  // namespace basalt::kernels::cpu::fitq_detail
