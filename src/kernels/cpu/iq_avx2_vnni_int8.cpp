// src/kernels/cpu/iq_avx2_vnni_int8.cpp - iq_avx2_rows.inc built for AVX-VNNI + AVX-VNNI-INT8 + BMI2
// (vpdpbssd + vpdpwssd + pdep). Only called behind cpu_avxvnni_ok() && cpu_avxvnni_int8_ok().

#include "basalt/kernels/cpu/iq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

#define BASALT_IQ_VNNI 1
#define BASALT_IQ_VNNI_INT8 1
#define BASALT_IQ_BMI2 1
#define BASALT_IQ_EXPORT(name) name##_vnni_int8
#include "iq_avx2_rows.inc"
