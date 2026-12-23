// src/kernels/cpu/kq_avx512.cpp - Q2_K, Q3_K, Q4_K, Q5_K, Q6_K and IQ4_XS expert rows in 512-bit lanes, several tokens at
// once.
//
// A 256-value block is four 64-value chunks.  A chunk's codes, signs and scales are decoded once and every token applies
// them with one `maddubs` and one `vpdpwssd` (the signed formats after a masked subtract); Q2_K's scale fits its code's
// byte, so a token there is one `vpdpbusd`.  Rows go in pairs: both rows' sums fold into one register, a row a half, so a
// pair shares its float steps.  The integer sums are exact and folded to ggml's eight int32 lanes, and each row and token
// keeps ggml's order of float operations, so every result is bit for bit ggml's single-token dot (ggml_cpu_dots.c),
// whatever the number of rows and tokens in the call.
#include "basalt/kernels/cpu/kq_avx512.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cstring>

namespace basalt::kernels::cpu {
namespace {
#include "kq_avx512_rows.inc"
}  // namespace

bool kq512_supported(int type) noexcept {
    return type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_XS;
}

void kq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    switch (type) {
        case GGML_TYPE_Q2_K: rows_ty<GGML_TYPE_Q2_K>(w, row_bytes, n, act, nt, out, r0, r1); break;
        case GGML_TYPE_Q3_K: rows_ty<GGML_TYPE_Q3_K>(w, row_bytes, n, act, nt, out, r0, r1); break;
        case GGML_TYPE_Q4_K: rows_ty<GGML_TYPE_Q4_K>(w, row_bytes, n, act, nt, out, r0, r1); break;
        case GGML_TYPE_Q5_K: rows_ty<GGML_TYPE_Q5_K>(w, row_bytes, n, act, nt, out, r0, r1); break;
        case GGML_TYPE_Q6_K: rows_ty<GGML_TYPE_Q6_K>(w, row_bytes, n, act, nt, out, r0, r1); break;
        case GGML_TYPE_IQ4_XS: rows_ty<GGML_TYPE_IQ4_XS>(w, row_bytes, n, act, nt, out, r0, r1); break;
        default: break;
    }
}

}  // namespace basalt::kernels::cpu
