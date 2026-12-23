// Existing AVX-512 K-quant and IQ4_XS rows, compiled separately for CPUs without VBMI.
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

void kq512_novbmi_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                       float* const* out, int r0, int r1) {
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
