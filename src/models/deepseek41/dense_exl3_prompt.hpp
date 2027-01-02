// src/models/deepseek41/dense_exl3_prompt.hpp - the dense EXL3 (mul1) prompt product of a hybrid deepseek41 pack,
// shared by the batched attention and the shared expert: the blob is dequantized once to Q8 planes
// (kernels::dense_mul1_to_q8) and the product runs through the INT8 tensor-core prefill::q8::gemm, the same route
// hy4flash's Session::gemm_exl3 takes for its dense projections.
//
// Row limits from prefill::q8::quantize and prefill::q8::gemm (which dispatches to gemm_segmented): both take any
// rows > 0 (rows_count is cast to int); the only capacity bound is the activation buffer, sized by q8::act_bytes for
// the rows a call passes and large enough for every smaller call on the same buffer. The callers pass at most
// kAttnBatchRows / kSharedRows rows and size `act` for that maximum, so one gemm per sub-chunk needs no chunk loop.
#pragma once

#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <algorithm>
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

/// Device bytes of the dense EXL3 shared-expert prompt scratch PrefillFfnImpl::init allocates for a pack whose
/// shared experts are dense EXL3 (ffn_gate_shexp / ffn_up_shexp [n_ff x n_embd] and ffn_down_shexp [n_embd x n_ff]):
/// the Q8-plane weight scratch of the larger projection (prefill_ffn.cpp q8w_bytes_ / q8w_), the activation planes
/// of `shared_rows` rows over the wider side (q8_act_) and the FP32 hidden rows between the up and down products
/// (h_, shared_rows x n_ff floats). Counted by DsModel::prompt_dims in Dims::dense_q8_bytes.
inline uint64_t dense_exl3_shared_bytes(int64_t n_embd, int64_t n_ff, int shared_rows) {
    if (n_embd <= 0 || n_ff <= 0 || shared_rows <= 0) return 0;
    const int64_t cols = std::max(n_embd, n_ff);
    const size_t w = std::max(kernels::dense_q8_scratch_bytes(n_ff, n_embd), kernels::dense_q8_scratch_bytes(n_embd, n_ff));
    return (uint64_t) w + (uint64_t) basalt::prefill::q8::act_bytes(shared_rows, cols) +
           (uint64_t) shared_rows * (uint64_t) n_ff * sizeof(float);
}

}  // namespace basalt::models::deepseek41
