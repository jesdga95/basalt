// src/kernels/cpu/iq1_avx2_vnni_int8.cpp - iq1_avx2_rows.inc built for AVX-VNNI-INT8 + BMI2 (vpdpbssd + pdep grid index).
// Only called behind cpu_avxvnni_ok() && cpu_avxvnni_int8_ok().
#include "basalt/kernels/cpu/iq1_avx2.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cstring>

#define BASALT_IQ1_VNNI 1
#define BASALT_IQ1_VNNI_INT8 1
#define BASALT_IQ1_BMI2 1
#define BASALT_IQ1_EXPORT(name) name##_vnni_int8
#include "iq1_avx2_rows.inc"
