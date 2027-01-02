// src/kernels/cpu/iq1_avx2.cpp - AVX-2 multi-token dot products for IQ1_S (19) and IQ1_M (29) expert rows
// (iq1_avx2_rows.inc) and runtime dispatch to the AVX-VNNI + BMI2 build when cpu_avxvnni_ok(), or the AVX2 + BMI2
// build for the single-token exact path when cpu_bmi2_fast_ok().
#include "basalt/kernels/cpu/iq1_avx2.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cstring>

#define BASALT_IQ1_VNNI 0
#define BASALT_IQ1_BMI2 0
#define BASALT_IQ1_EXPORT(name) name##_base
#include "iq1_avx2_rows.inc"

namespace basalt::kernels::cpu {

bool iq1_256_supported(int type) noexcept { return type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M; }

bool iq1_256_fits(int n) noexcept { return n > 0 && n % QK_K == 0; }

void iq1_256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1) {
    static const bool vnni = cpu_avxvnni_ok();
    static const bool vnni_i8 = vnni && cpu_avxvnni_int8_ok();
    const bool bmi2fast = nt == 1 && cpu_bmi2_fast_ok();
    if (vnni_i8) iq1_256_rows_vnni_int8(type, w, row_bytes, n, act, nt, out, r0, r1);
    else if (vnni) iq1_256_rows_vnni(type, w, row_bytes, n, act, nt, out, r0, r1);
    else if (bmi2fast) iq1_256_rows_bmi2(type, w, row_bytes, n, act, nt, out, r0, r1);
    else iq1_256_rows_base(type, w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu
