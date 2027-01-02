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

}  // namespace basalt::kernels::cpu

#define BASALT_IQ_SIGNED 0
#include "iq4nl_avx2_rows.inc"
