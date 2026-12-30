// The VNNI rows with GFNI unpacking and direct half broadcasts.
#include "basalt/kernels/cpu/expert.hpp"

#include <immintrin.h>

#define BASALT_Q2_VNNI 1
#define BASALT_Q2_NE 1
#define BASALT_Q2_GFNI 1
#define BASALT_Q2_EXPORT(name) name##_gfni_ne
#include "q2_avx2_rows.inc"
