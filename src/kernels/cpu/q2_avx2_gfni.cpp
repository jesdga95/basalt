// The VNNI rows with GFNI code unpacking.
#include "basalt/kernels/cpu/expert.hpp"

#include <immintrin.h>
#include <cstring>

#define BASALT_Q2_VNNI 1
#define BASALT_Q2_GFNI 1
#define BASALT_Q2_EXPORT(name) name##_gfni
#include "q2_avx2_rows.inc"
