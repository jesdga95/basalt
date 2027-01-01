// src/kernels/cpu/iq_avx2_rows.inc - the i-quant expert rows in 256-bit lanes, several tokens at once.
//
// Included by iq_avx2.cpp (BASALT_IQ_VNNI 0, BASALT_IQ_BMI2 0), iq_avx2_bmi2.cpp (VNNI 0, BMI2 1), and
// iq_avx2_vnni.cpp (VNNI 1, BMI2 1), which name the exported functions through BASALT_IQ_EXPORT. BASALT_IQ_BMI2 1 builds
// the IQ3_S and IQ2_S grid indices with `pdep`; the build without it keeps the scalar index arithmetic, since `pdep` is
// slow on some AVX2 CPUs.
// The AVX-512 kernels' (iq_avx512.cpp) multi-token scheme on the CPUs without AVX-512: each 32-value chunk is decoded once - grid lookups, one sign vector,
// one scale vector - and every token of the verify window applies them with a load, a `sign`, a `maddubs`,
// a `madd` and an `add`.  ggml-cpu's own AVX2 dot products for these formats are single-token: every token
// re-does the codebook lookups and the sign expansion.  The sign vector is ggml's bit_selector pattern
// (ggml-cpu/arch/x86/quants.c): pshufb-broadcast of each sign byte, AND with the bit selector, CMPEQ, OR
// with one, `vpsignb`.  The arithmetic is ggml's (ggml-cpu/quants.c, the `_generic` references) - only the
// order of the float additions differs.
//
// Formats: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23).  IQ1_M stays on ggml-cpu.

namespace basalt::kernels::cpu {
namespace {

#include "iq_avx2_helpers.inc"

// Rows [r0, r1) in passes of R; n / 32 <= iq4nl_max_blocks (iq4nl256_fits).
template <int R, int NT>
void iq4nl_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out,
                int r0, int r1) {
    const int nb = n / QK4_NL;
    alignas(32) float dy[NT * iq4nl_max_blocks];
#if BASALT_IQ_VNNI
    __m256i seed[NT * iq4nl_max_blocks];
    const __m256i bias = _mm256_set1_epi8((char) 0x80);
#else
    const __m256i* seed = nullptr;
#endif
    for (int t = 0; t < NT; ++t)
        for (int ib = 0; ib < nb; ++ib) {
            dy[t * iq4nl_max_blocks + ib] = h2f(y[t][ib].d);
#if BASALT_IQ_VNNI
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

void BASALT_IQ_EXPORT(iq256_gu_rows)(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    BASALT_IQ_EXPORT(iq256_gu_rows_mode)(rows_mode(), type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void BASALT_IQ_EXPORT(iq256_gu_rows_mode)(int mode, int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                                          const void* const* act, int nt, float* const* ff, int r0, int r1) {
    const int m = (type == 18 || type == 21 || type == 22) ? mode : 0;
    switch (type * 4 + m) {
        case 16 * 4: gu_rows_nt<16, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17 * 4: gu_rows_nt<17, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18 * 4: gu_rows_nt<18, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18 * 4 + 1: gu_rows_nt<18, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21 * 4: gu_rows_nt<21, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21 * 4 + 1: gu_rows_nt<21, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22 * 4: gu_rows_nt<22, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22 * 4 + 1: gu_rows_nt<22, 1>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 23 * 4: gu_rows_nt<23, 0>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

void BASALT_IQ_EXPORT(iq256_rows)(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    BASALT_IQ_EXPORT(iq256_rows_mode)(rows_mode(), type, w, row_bytes, n, act, nt, out, r0, r1);
}

void BASALT_IQ_EXPORT(iq256_rows_mode)(int mode, int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                                       int nt, float* const* out, int r0, int r1) {
    const int m = (type == 18 || type == 21 || type == 22) ? mode : 0;
    switch (type * 4 + m) {
        case 16 * 4: dot_rows_nt<16, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17 * 4: dot_rows_nt<17, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18 * 4: dot_rows_nt<18, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18 * 4 + 1: dot_rows_nt<18, 1>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21 * 4: dot_rows_nt<21, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21 * 4 + 1: dot_rows_nt<21, 1>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22 * 4: dot_rows_nt<22, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22 * 4 + 1: dot_rows_nt<22, 1>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 23 * 4: dot_rows_nt<23, 0>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

void BASALT_IQ_EXPORT(iq_exact_256_rows)(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                                         int nt, float* const* out, int r0, int r1) {
    const int m = (type == 18 || type == 21 || type == 22) ? rows_mode() : 0;
    switch (type * 4 + m) {
        case 16 * 4: dot_rows_nt<16, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17 * 4: dot_rows_nt<17, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18 * 4: dot_rows_nt<18, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18 * 4 + 1: dot_rows_nt<18, 1, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21 * 4: dot_rows_nt<21, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21 * 4 + 1: dot_rows_nt<21, 1, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22 * 4: dot_rows_nt<22, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22 * 4 + 1: dot_rows_nt<22, 1, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 23 * 4: dot_rows_nt<23, 0, true>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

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
