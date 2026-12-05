// src/kernels/cpu/iq1_avx2_rows.inc - shared body of the AVX-2 (iq1_avx2.cpp) and AVX-VNNI + BMI2 (iq1_avx2_vnni.cpp)
// multi-token dot products for IQ1_S (19) and IQ1_M (29), bit-exact against ggml-cpu's single-token AVX-2 vec_dot.
//
// Each 32-value sub-block looks up four 8-weight rows from iq1s_grid once and computes |q1| and the scale once,
// then sweeps all tokens in the tile while preserving every integer sum and float FMA order.

namespace basalt::kernels::cpu {
namespace {

constexpr int kIq1PrefetchAhead = 2048;

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}

inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// ---- IQ1_S x Q8_K (ggml_vec_dot_iq1_s_q8_K)
template<int NT>
BASALT_NOINLINE void iq1s_dot(const block_iq1_s* x, int nb, const void* const* act, float* res) {
    __m256 accum[NT];
    float accum1[NT];
    for (int t = 0; t < NT; ++t) {
        accum[t] = _mm256_setzero_ps();
        accum1[t] = 0.f;
    }
    for (int i = 0; i < nb; ++i) {
        _mm_prefetch((const char*) (x + i) + kIq1PrefetchAhead, _MM_HINT_T0);
        const float xd = h2f(x[i].d);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
        const uint8_t* qs = x[i].qs;
        const uint16_t* qh = x[i].qh;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const uint16_t h = qh[ib];
#if BASALT_IQ1_BMI2
            uint32_t qs4;
            std::memcpy(&qs4, qs, 4);
            const uint64_t idx = _pdep_u64(qs4, 0x00ff00ff00ff00ffULL) | _pdep_u64(h, 0x0700070007000700ULL);
            const __m256i q1b = _mm256_set_epi64x(
                (int64_t) iq1s_grid[idx >> 48], (int64_t) iq1s_grid[(idx >> 32) & 0xffff],
                (int64_t) iq1s_grid[(idx >> 16) & 0xffff], (int64_t) iq1s_grid[idx & 0xffff]);
#else
            const __m256i q1b = _mm256_set_epi64x(
                (int64_t) iq1s_grid[qs[3] | ((h >> 1) & 0x700)],
                (int64_t) iq1s_grid[qs[2] | ((h << 2) & 0x700)],
                (int64_t) iq1s_grid[qs[1] | ((h << 5) & 0x700)],
                (int64_t) iq1s_grid[qs[0] | ((h << 8) & 0x700)]);
#endif
            qs += 4;
            const int16_t ls = (int16_t) (2 * ((h >> 12) & 7) + 1);
#if BASALT_IQ1_VNNI
            // vpsignb(q8b, q1b) already zeroes lanes where q1b == 0, so ls in {1..15} multiplies directly via vpdpbusd
            const __m256i vls = _mm256_set1_epi8((char) ls);
#else
            const __m256i aq1 = _mm256_sign_epi8(q1b, q1b);
            const __m256i vls = _mm256_set1_epi16(ls);
#endif
            const int q8_off = ib * 32;
            for (int t = 0; t < NT; ++t) {
                const __m256i q8b = _mm256_loadu_si256((const __m256i*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
#if BASALT_IQ1_VNNI
                sumi[t] = _mm256_dpbusd_avx_epi32(sumi[t], vls, _mm256_sign_epi8(q8b, q1b));
#else
                const __m256i dot = _mm256_maddubs_epi16(aq1, _mm256_sign_epi8(q8b, q1b));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_madd_epi16(dot, vls));
#endif
            }
        }
        // Signed sub-block scales dls[ib] = (qh[ib] & 0x8000 ? -1 : +1) * (2 * ((qh[ib] >> 12) & 7) + 1), duplicated
        // across each pair of bsums so one vpmaddwd sums all 16 bsums * dls per token without competing for inner GPRs.
        const __m128i qh16 = _mm_loadu_si128((const __m128i*) x[i].qh);
        const __m128i one16 = _mm_set1_epi16(1);
        const __m128i ls16 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh16, 12), _mm_set1_epi16(7)), 1),
                                          one16);
        const __m128i dls16 = _mm_sign_epi16(ls16, _mm_or_si128(qh16, one16));
        const __m256i dls_pairs = _mm256_set_m128i(_mm_unpackhi_epi16(dls16, dls16), _mm_unpacklo_epi16(dls16, dls16));
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * xd;
            accum[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), accum[t]);
            const __m256i bprod = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*) y->bsums), dls_pairs);
            __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(bprod), _mm256_extracti128_si256(bprod, 1));
            s4 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 1));
            accum1[t] += d * (float) _mm_cvtsi128_si32(s4);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(accum[t]) + IQ1S_DELTA * accum1[t];
}

// ---- IQ1_M x Q8_K (ggml_vec_dot_iq1_m_q8_K)
template<int NT>
BASALT_NOINLINE void iq1m_dot(const block_iq1_m* x, int nb, const void* const* act, float* res) {
#if BASALT_IQ1_VNNI
    const __m256i mone8 = _mm256_set1_epi8(1);
#else
    const __m256i mask = _mm256_set1_epi16(0x7);
    const __m256i mone = _mm256_set1_epi16(1);
    const __m256i mone8 = _mm256_set1_epi8(1);
    const __m256i mtwo8 = _mm256_set1_epi8(2);
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);
#endif

    __m256 accum1[NT];
    __m256 accum2[NT];
    for (int t = 0; t < NT; ++t) {
        accum1[t] = _mm256_setzero_ps();
        accum2[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        _mm_prefetch((const char*) (x + i) + kIq1PrefetchAhead, _MM_HINT_T0);
        uint16_t sc[4];
        std::memcpy(sc, x[i].scales, 8);
        iq1m_scale_t scale;
        scale.u16 = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        const float xd = h2f(scale.f16);

#if !BASALT_IQ1_VNNI
        uint64_t sc64;
        std::memcpy(&sc64, x[i].scales, 8);
        __m256i scales = _mm256_set1_epi64x((int64_t) sc64);
        scales = _mm256_srlv_epi64(scales, scales_shift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);

        __m256i scales_idx1 = _mm256_set1_epi16(0x0100);
        __m256i scales_idx2 = _mm256_add_epi8(scales_idx1, _mm256_set1_epi8(8));
#endif

        __m256i sumi1[NT];
        __m256i sumi2[NT];
        for (int t = 0; t < NT; ++t) {
            sumi1[t] = _mm256_setzero_si256();
            sumi2[t] = _mm256_setzero_si256();
        }

        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
#if BASALT_IQ1_BMI2
            uint32_t qs4;
            uint16_t qh2;
            std::memcpy(&qs4, qs, 4);
            std::memcpy(&qh2, qh, 2);
            const uint64_t idx =
                _pdep_u64(qs4, 0x00ff00ff00ff00ffULL) | _pdep_u64(qh2 & 0x7777u, 0x0f000f000f000f00ULL);
            const __m256i q1b = _mm256_set_epi64x(
                (int64_t) iq1s_grid[idx >> 48], (int64_t) iq1s_grid[(idx >> 32) & 0xffff],
                (int64_t) iq1s_grid[(idx >> 16) & 0xffff], (int64_t) iq1s_grid[idx & 0xffff]);
            const uint32_t dsign = (uint32_t) _pdep_u64(qh2 & 0x8888u, 0xf0f0f0f0ULL);
            const __m256i delta = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_cvtsi32_si128((int) dsign)));
#else
            const __m256i q1b = _mm256_set_epi64x(
                (int64_t) iq1s_grid[qs[3] | (((uint16_t) qh[1] << 4) & 0x700)],
                (int64_t) iq1s_grid[qs[2] | (((uint16_t) qh[1] << 8) & 0x700)],
                (int64_t) iq1s_grid[qs[1] | (((uint16_t) qh[0] << 4) & 0x700)],
                (int64_t) iq1s_grid[qs[0] | (((uint16_t) qh[0] << 8) & 0x700)]);
            const __m256i delta = _mm256_set_epi64x(
                (qh[1] & 0x80) ? -1LL : 0x0101010101010101LL,
                (qh[1] & 0x08) ? -1LL : 0x0101010101010101LL,
                (qh[0] & 0x80) ? -1LL : 0x0101010101010101LL,
                (qh[0] & 0x08) ? -1LL : 0x0101010101010101LL);
#endif
            qs += 4;
            qh += 2;

#if BASALT_IQ1_VNNI
            const int w = sc[ib >> 1];
            const int s0 = (ib & 1) == 0 ? (2 * (w & 7) + 1) : (2 * ((w >> 6) & 7) + 1);
            const int s1 = (ib & 1) == 0 ? (2 * ((w >> 3) & 7) + 1) : (2 * ((w >> 9) & 7) + 1);
            const __m256i vsc8 = _mm256_set_m128i(_mm_set1_epi8((char) s1), _mm_set1_epi8((char) s0));
#else
            const __m256i aq1 = _mm256_sign_epi8(q1b, q1b);
            const __m256i vsc = _mm256_shuffle_epi8(scales, (ib & 1) == 0 ? scales_idx1 : scales_idx2);
            if ((ib & 1) == 1) {
                scales_idx1 = _mm256_add_epi8(scales_idx1, mtwo8);
                scales_idx2 = _mm256_add_epi8(scales_idx2, mtwo8);
            }
#endif

            const int q8_off = ib * 32;
            for (int t = 0; t < NT; ++t) {
                const __m256i q8b = _mm256_loadu_si256((const __m256i*) (((const block_q8_K*) act[t] + i)->qs + q8_off));
#if BASALT_IQ1_VNNI
                sumi1[t] = _mm256_dpbusd_avx_epi32(sumi1[t], vsc8, _mm256_sign_epi8(q8b, q1b));
                sumi2[t] = _mm256_dpbusd_avx_epi32(sumi2[t], vsc8, _mm256_sign_epi8(q8b, delta));
#else
                const __m256i dot1 = _mm256_maddubs_epi16(aq1, _mm256_sign_epi8(q8b, q1b));
                const __m256i dot3 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b, delta));
                sumi1[t] = _mm256_add_epi32(sumi1[t], _mm256_madd_epi16(dot1, vsc));
                sumi2[t] = _mm256_add_epi32(sumi2[t], _mm256_madd_epi16(dot3, vsc));
#endif
            }
        }
        for (int t = 0; t < NT; ++t) {
            const __m256 d = _mm256_set1_ps(((const block_q8_K*) act[t] + i)->d * xd);
            accum1[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi1[t]), accum1[t]);
            accum2[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi2[t]), accum2[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(accum1[t]) + IQ1M_DELTA * hsum_float_8(accum2[t]);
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
BASALT_NOINLINE void iq1s_rows_nt(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out,
                                  int r0, int r1) {
    rows_loop<NT>([](const uint8_t* p, int n, const void* const* a, float* s) {
        iq1s_dot<NT>((const block_iq1_s*) p, n, a, s);
    }, w, row_bytes, nb, act, out, r0, r1);
}

template<int NT>
BASALT_NOINLINE void iq1m_rows_nt(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out,
                                  int r0, int r1) {
    rows_loop<NT>([](const uint8_t* p, int n, const void* const* a, float* s) {
        iq1m_dot<NT>((const block_iq1_m*) p, n, a, s);
    }, w, row_bytes, nb, act, out, r0, r1);
}

}  // namespace

void BASALT_IQ1_EXPORT(iq1_256_rows)(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                                     int nt, float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const int nb = n / QK_K;
    if (type == GGML_TYPE_IQ1_S) {
        for (int t0 = 0; t0 < nt;) {
            const int rem = nt - t0;
            const int m = rem >= 7 ? 4 : rem;
            switch (m) {
                case 1: iq1s_rows_nt<1>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                case 2: iq1s_rows_nt<2>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                case 3: iq1s_rows_nt<3>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                case 4: iq1s_rows_nt<4>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                case 5: iq1s_rows_nt<5>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                case 6: iq1s_rows_nt<6>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                default: break;
            }
            t0 += m;
        }
    } else if (type == GGML_TYPE_IQ1_M) {
        for (int t0 = 0; t0 < nt;) {
            const int rem = nt - t0;
            const int m = rem >= 7 ? 4 : rem;
            switch (m) {
                case 1: iq1m_rows_nt<1>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                case 2: iq1m_rows_nt<2>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                case 3: iq1m_rows_nt<3>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                case 4: iq1m_rows_nt<4>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                case 5: iq1m_rows_nt<5>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                case 6: iq1m_rows_nt<6>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
                default: break;
            }
            t0 += m;
        }
    }
}

}  // namespace basalt::kernels::cpu
