namespace basalt::kernels::cpu {
namespace {

// ---- IQ4_NL (type 20): 32-value blocks of 18 bytes (f16 d + 16 nibble bytes) against Q8_0 activations.
// ggml-cpu's own AVX-2 dot (ggml_vec_dot_iq4_nl_q8_0) is single-token: every token redoes the nibble ->
// kvalues_iq4nl pshufb decode.  Here each block is decoded once for all tokens, and a pass takes several rows at once:
// the rows share the tokens' activation loads and each row sums on its own chain.  The tokens' scales are converted
// once per call.  The madd build multiplies |w| by the activation signed like w; the VNNI build takes w + 128 as the
// unsigned operand and starts each four-wise sum at -128 times the activations' four-wise sum: the same integers for
// every code the Q8_0 quantizer writes (-127..127), without the two sign steps.  The arithmetic is ggml's - only the
// order of the float additions differs, and a row adds its blocks in the same order for any pass width and any number
// of tokens.
constexpr int iq4nl_max_blocks = 64;

#if BASALT_IQ_VNNI && !BASALT_IQ_SIGNED
// kvalues_iq4nl + 128: the weights as the unsigned operand of the VNNI dot
alignas(16) constexpr uint8_t iq4nl_values[16] = {1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241};
#else
const int8_t* const iq4nl_values = kvalues_iq4nl;
#endif

// The signed dot needs neither biased weights nor activation sums. Each affine matrix
// selects four input bits into the low nibble, one matrix per 128-bit shuffle lane.
inline __m256i iq4nl_weights(const uint8_t* blk, __m256i values) {
    const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (blk + 2)));
#if BASALT_IQ_SIGNED
    constexpr long long lo = 0x0102040800000000LL, hi = 0x1020408000000000LL;
    const __m256i idx = _mm256_gf2p8affine_epi64_epi8(bits, _mm256_setr_epi64x(lo, lo, hi, hi), 0);
#else
    const __m256i nibble = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const __m256i idx = _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), _mm256_set1_epi8(15));
#endif
    return _mm256_shuffle_epi8(values, idx);
}

inline __m256 iq4nl_scale(const uint8_t* blk) {
#if BASALT_IQ_SIGNED
    return _mm256_bcstnesh_ps(blk);
#else
    return _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i*) blk)));
#endif
}

#if BASALT_IQ_VNNI
inline __m256i iq4nl_dot(const __m256i* seed, int index, __m256i w, __m256i a) {
#if BASALT_IQ_SIGNED
    (void) seed;
    (void) index;
    return _mm256_dpbssd_epi32(_mm256_setzero_si256(), w, a);
#else
    return _mm256_dpbusd_avx_epi32(seed[index], w, a);
#endif
}
#endif

// R rows from row0 against NT tokens.  `pf` walks the call's bytes `prefetch_ahead` ahead of the reads, one prefetch per
// 64-byte line.
template <int R, int NT>
inline void iq4nl_pass(const uint8_t* row0, size_t row_bytes, int nb, const block_q8_0* const* y, const float* dy,
                       const __m256i* seed, float* const* out, int r, const uint8_t*& pf) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) iq4nl_values));
#if !BASALT_IQ_VNNI || BASALT_IQ_SIGNED
    (void) seed;
#endif
    __m256 acc[R][NT];
    for (int i = 0; i < R; ++i)
        for (int t = 0; t < NT; ++t) acc[i][t] = _mm256_setzero_ps();
    if constexpr (R == 1) {
        (void) row_bytes;
        for (int ib = 0; ib < nb; ++ib) {
            for (const uint8_t* lim = row0 + (size_t) (ib + 1) * sizeof(block_iq4_nl) + prefetch_ahead; pf < lim; pf += 64)
                _mm_prefetch((const char*) pf, _MM_HINT_T0);
            const uint8_t* blk = row0 + (size_t) ib * sizeof(block_iq4_nl);
            const __m256i q4 = iq4nl_weights(blk, values);
            const __m256 dx = iq4nl_scale(blk);
#if BASALT_IQ_VNNI
            for (int t = 0; t < NT; ++t) {
                const __m256i q8_t = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                const __m256 dyv_t = _mm256_broadcast_ss(dy + t * iq4nl_max_blocks + ib);
                const __m256i p = iq4nl_dot(seed, t * iq4nl_max_blocks + ib, q4, q8_t);
                acc[0][t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dyv_t), _mm256_cvtepi32_ps(p), acc[0][t]);
            }
#else
            const __m256i aq = _mm256_sign_epi8(q4, q4);   // |w|: the unsigned operand of maddubs
            for (int t = 0; t < NT; ++t) {
                const __m256i q8_t = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                const __m256 dyv_t = _mm256_broadcast_ss(dy + t * iq4nl_max_blocks + ib);
                const __m256i p = iq_dot4(aq, _mm256_sign_epi8(q8_t, q4));
                acc[0][t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dyv_t), _mm256_cvtepi32_ps(p), acc[0][t]);
            }
#endif
        }
    } else {
        for (int ib = 0; ib < nb; ++ib) {
            for (const uint8_t* lim = row0 + (size_t) (ib + 1) * R * sizeof(block_iq4_nl) + prefetch_ahead; pf < lim; pf += 64)
                _mm_prefetch((const char*) pf, _MM_HINT_T0);
            __m256i q8[NT];
            __m256 dyv[NT];
            for (int t = 0; t < NT; ++t) {
                q8[t] = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                dyv[t] = _mm256_broadcast_ss(dy + t * iq4nl_max_blocks + ib);
            }
            for (int i = 0; i < R; ++i) {
                const uint8_t* blk = row0 + (size_t) i * row_bytes + (size_t) ib * sizeof(block_iq4_nl);
                const __m256i q4 = iq4nl_weights(blk, values);
                const __m256 dx = iq4nl_scale(blk);
#if BASALT_IQ_VNNI
                for (int t = 0; t < NT; ++t) {
                    const __m256i p = iq4nl_dot(seed, t * iq4nl_max_blocks + ib, q4, q8[t]);
                    acc[i][t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dyv[t]), _mm256_cvtepi32_ps(p), acc[i][t]);
                }
#else
                const __m256i aq = _mm256_sign_epi8(q4, q4);   // |w|: the unsigned operand of maddubs
                for (int t = 0; t < NT; ++t) {
                    const __m256i p = iq_dot4(aq, _mm256_sign_epi8(q8[t], q4));
                    acc[i][t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, dyv[t]), _mm256_cvtepi32_ps(p), acc[i][t]);
                }
#endif
            }
        }
    }
    for (int i = 0; i < R; ++i)
        for (int t = 0; t < NT; ++t) out[t][r + i] = hsum8(acc[i][t]);
}

// Rows [r0, r1) in passes of R; n / 32 <= iq4nl_max_blocks (iq4nl256_fits).
template <int R, int NT>
void iq4nl_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out,
                int r0, int r1) {
    const int nb = n / QK4_NL;
    alignas(32) float dy[NT * iq4nl_max_blocks];
#if BASALT_IQ_VNNI && !BASALT_IQ_SIGNED
    __m256i seed[NT * iq4nl_max_blocks];
    const __m256i bias = _mm256_set1_epi8((char) 0x80);
#else
    const __m256i* seed = nullptr;
#endif
    for (int t = 0; t < NT; ++t)
        for (int ib = 0; ib < nb; ++ib) {
            dy[t * iq4nl_max_blocks + ib] = h2f(y[t][ib].d);
#if BASALT_IQ_VNNI && !BASALT_IQ_SIGNED
            const __m256i q8 = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
            seed[t * iq4nl_max_blocks + ib] =
                _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), bias, q8));
#endif
        }
    const uint8_t* pf = (const uint8_t*) ((uintptr_t) (w + (size_t) r0 * row_bytes + prefetch_ahead) & ~(uintptr_t) 63);
    int r = r0;
    for (; r + R <= r1; r += R) iq4nl_pass<R, NT>(w + (size_t) r * row_bytes, row_bytes, nb, y, dy, seed, out, r, pf);
    if constexpr (R > 1) {
        for (; r < r1; ++r) iq4nl_pass<1, NT>(w + (size_t) r * row_bytes, row_bytes, nb, y, dy, seed, out, r, pf);
    }
}

}  // namespace

void BASALT_IQ_EXPORT(iq4nl256_down_rows)(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                        int r0, int r1) {
    if (nt <= 0) return;
    // the tokens' block scales are held on the stack: rows of at most iq4nl_max_blocks blocks (iq4nl256_fits)
    if (n < 0 || n % QK4_NL != 0 || n / QK4_NL > iq4nl_max_blocks) {
        basalt::log::error("basalt", "iq4nl256_down_rows: rows of %d values; at most %d, in blocks of %d", n,
                           iq4nl_max_blocks * QK4_NL, QK4_NL);
        std::exit(1);
    }
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int k = nt - t0 < 8 ? nt - t0 : 8;
        const block_q8_0* y[8];
        // k is at most 8; the second bound lets an LTO build see that y holds the copy
        for (int t = 0; t < k && t < 8; ++t) y[t] = (const block_q8_0*) hq[t0 + t];
        switch (k) {
            case 1: iq4nl_rows<4, 1>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 2: iq4nl_rows<2, 2>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 3: iq4nl_rows<2, 3>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 4: iq4nl_rows<1, 4>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 5: iq4nl_rows<1, 5>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 6: iq4nl_rows<1, 6>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 7: iq4nl_rows<1, 7>(w, row_bytes, n, y, out + t0, r0, r1); break;
            case 8: iq4nl_rows<1, 8>(w, row_bytes, n, y, out + t0, r0, r1); break;
            default: break;
        }
    }
}

}  // namespace basalt::kernels::cpu
