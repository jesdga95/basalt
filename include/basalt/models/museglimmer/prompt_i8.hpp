// include/basalt/models/museglimmer/prompt_i8.hpp - a prompt chunk's products on int8 tensor cores (W8A8), for cards without FP4 ones.
//
// Compute capability 8.x has no FP4 tensor cores, and the NVFP4 product decodes its weights again for every tile of tokens there.
// A chunk instead decodes each matrix once into int8 rows (a scale a row) in a scratch buffer and runs prefill/i8_gemm.hpp's
// product, its inputs rounded to int8 rows too (a scale a token).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer {

/// Whether the current device takes the int8 path (compute capability 8.x).
bool prompt_i8();

/// The matrix of NVFP4 planes `w` [rows][K] (kernels/nvfp4_planes.hpp), times its tensor scale, as int8 rows: codes [rows][K] =
/// rint(v / s), s = the row's largest |v| / 127 in scales[rows].
void planes_to_i8(const void* w, const float* tensor_scale, int64_t rows, int64_t K, int8_t* codes, float* scales, void* stream);

/// silu(g) u of BF16 rows [n][width] as an int8 plane (prefill::i8::plane_bytes): a scale a row.
void swiglu_i8(const uint16_t* g, const uint16_t* u, void* plane, int64_t n, int64_t width, void* stream);

}  // namespace basalt::models::museglimmer
