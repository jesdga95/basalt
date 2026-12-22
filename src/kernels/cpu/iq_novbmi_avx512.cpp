// Existing AVX-512 gate/up rows, compiled separately for CPUs without VBMI.
#include "basalt/kernels/cpu/iq_avx512.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/platform/compiler.hpp"

#include <immintrin.h>
#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {
#include "iq_avx512_rows.inc"
}

void iq512_novbmi_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                          const void* const* act, int nt, float* const* ff, int r0, int r1) {
    switch (type) {
        case 16: gu_rows_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: gu_rows_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_rows_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_rows_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

}  // namespace basalt::kernels::cpu
