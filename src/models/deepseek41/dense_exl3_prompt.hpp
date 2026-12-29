// src/models/deepseek41/dense_exl3_prompt.hpp - the dense EXL3 (mul1) prompt product of a hybrid deepseek41 pack,
// shared by the batched attention and the shared expert: the blob is dequantized once to Q8 planes
// (kernels::dense_mul1_to_q8) and the product runs through the INT8 tensor-core prefill::q8::gemm, the same route
// hy4flash's Session::gemm_exl3 takes for its dense projections.
//
// Row limits read from src/prefill/q8_gemm.cu: q8::quantize (:692) and q8::gemm -> gemm_segmented (:748) take any
// rows > 0 (rows_count is cast to int); the only capacity bound is the activation buffer, sized by q8::act_bytes for
// the rows a call passes and large enough for every smaller call on the same buffer. The callers pass at most
// kAttnBatchRows / kSharedRows rows and size `act` for that maximum, so one gemm per sub-chunk needs no chunk loop.
#pragma once

#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {

/// dst[rows_count][rows] (ld_dst floats apart) = x[rows_count][K] (ld_x floats apart) times the dense EXL3 blob
/// (GGUF shape [K, rows], type 224 + k2; K a multiple of 128, rows of 64). `q8w` holds the Q8-plane scratch
/// (>= kernels::dense_q8_scratch_bytes(rows, K)); `act` the activation planes (>= q8::act_bytes(rows_count, K)).
/// q8::gemm requires rows even, ld_dst even and >= rows, an 8-byte aligned dst and 16-byte aligned codes/scales;
/// quantize requires K a multiple of 64. All are the callers' geometry (checked in AttnBatch::init / PrefillFfnImpl::init).
inline void exl3_prompt_gemm(const void* blob, int64_t K, int64_t rows, int k2, const float* x, int64_t ld_x,
                             int rows_count, float* dst, int64_t ld_dst, void* q8w, size_t q8w_bytes, void* act,
                             void* stream) {
    kernels::dense_mul1_to_q8(blob, q8w, q8w_bytes, (int) K, (int) rows, k2, stream);
    const int8_t* codes = (const int8_t*) q8w;
    const uint16_t* scales = (const uint16_t*) ((const char*) q8w + kernels::dense_q8_scales_offset(rows, K));
    basalt::prefill::q8::quantize(x, rows_count, K, ld_x, act, stream);
    basalt::prefill::q8::gemm(codes, scales, rows, K, act, rows_count, dst, ld_dst, basalt::prefill::q8::Epilogue::Store,
                              stream);
}

}  // namespace basalt::models::deepseek41
