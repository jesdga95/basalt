// include/basalt/models/qwen4exp/kernels/qsa_fp8.cuh - the QSA indexer's pooled keys as plain E4M3 codes
// (`--indexer-fp8`, the official engines' indexer cache: vLLM's `--attention-config.indexer_kv_dtype fp8`,
// SGLang's `--qsa-indexer-dtype fp8_e4m3`).  One byte per value and NO scale - the pooled key is a
// post-RMSNorm, post-RoPE value whose magnitude the format's dynamic range covers as it is.  Device inlines
// only; the codec is kv_fp4.cuh's own E4M3, so the stored bits are the official plain-fp8 semantics.
#pragma once

#include "basalt/kernels/kv_fp4.cuh"

#include <cstdint>
#include <vector_types.h>

namespace basalt::kernels {

// Four values of one pooled-key row - dims 4*q4 .. 4*q4 + 3 of row `row` (`dim` wide).  FP8=false is the FP32
// row's own 16-byte load, bit for bit the kernel it was; FP8=true reads the 4-byte code word and decodes it
// first, so everything downstream (the FP32 dot products, their order) is untouched - the cache is smaller,
// the arithmetic is the same shape as before.  The raw tail and the spare `dead` key stay FP32 whatever this
// holds, exactly as the official engines keep their raw ring in bf16.
template <bool FP8>
__device__ __forceinline__ float4 qsa_pooled_row4(const void* pooled, std::size_t row, int q4, int dim) {
    if (FP8) {
        const uint32_t c = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(pooled) + row * (std::size_t) dim)[q4];
        return make_float4(kv4_e4m3_value(c & 255u), kv4_e4m3_value((c >> 8) & 255u), kv4_e4m3_value((c >> 16) & 255u),
                           kv4_e4m3_value(c >> 24));
    }
    return reinterpret_cast<const float4*>(static_cast<const float*>(pooled) + row * (std::size_t) dim)[q4];
}

// One value of one pooled-key row, for the readers that walk a row element by element.
template <bool FP8>
__device__ __forceinline__ float qsa_pooled_val(const void* pooled, std::size_t row, int d, int dim) {
    if (FP8) return kv4_e4m3_value(static_cast<const uint8_t*>(pooled)[row * (std::size_t) dim + d]);
    return static_cast<const float*>(pooled)[row * (std::size_t) dim + d];
}

}  // namespace basalt::kernels
