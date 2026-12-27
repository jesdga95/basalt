// src/kernels/cpu/iq1_avx2_bmi2.cpp - iq1_avx2_rows.inc built for AVX2 + BMI2 (pdep/pext grid and scale indices).
// Only called behind cpu_bmi2_fast_ok().
#include "basalt/kernels/cpu/iq1_avx2.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cstring>

#define BASALT_IQ1_VNNI 0
#define BASALT_IQ1_BMI2 1
#define BASALT_IQ1_EXPORT(name) name##_bmi2
#include "iq1_avx2_rows.inc"
