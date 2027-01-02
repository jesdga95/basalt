// The VNNI rows with a direct half broadcast for each weight block.
#include "basalt/kernels/cpu/expert.hpp"

#include <immintrin.h>

#define BASALT_Q2_VNNI 1
#define BASALT_Q2_NE 1
#define BASALT_Q2_EXPORT(name) name##_ne
#include "q2_avx2_rows.inc"
