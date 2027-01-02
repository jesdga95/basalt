// src/kernels/cpu/kq_avx2_vnni_int8.cpp - Q3_K, Q5_0, Q6_K and Q8_0 rows built with AVX-VNNI + AVX-VNNI-INT8
// (`vpdpwssd` + `vpdpbssd`). Only called behind cpu_avxvnni_ok() && cpu_avxvnni_int8_ok().
#include "basalt/kernels/cpu/kq_avx2.hpp"

#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>
#include <vector>

#define BASALT_KQ_AVX2_VNNI 1
#define BASALT_KQ_AVX2_VNNI_INT8 1
#define BASALT_KQ_EXPORT(name) name##_vnni_int8
#include "kq_avx2_rows.inc"
