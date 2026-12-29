// IQ4_NL down rows with signed byte dots, GFNI and half broadcasts.
#include "basalt/kernels/cpu/iq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/log.hpp"

#include <immintrin.h>
#include <cstdlib>

#define BASALT_IQ_VNNI 1
#define BASALT_IQ_SIGNED 1
#define BASALT_IQ_EXPORT(name) name##_vnni_int8

namespace basalt::kernels::cpu {
namespace {
#include "iq_avx2_common.inc"
}
}

#include "iq4nl_avx2_rows.inc"
