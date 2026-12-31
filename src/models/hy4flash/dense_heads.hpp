// Native products of head-local GGUF matrices; activations may have token/head padding.
// Scratch: native_q8_1_bytes(k) * heads * tokens bytes for the batched codecs.
#pragma once
#include "basalt/kernels/native_mmvq.hpp"
#include <cstdint>

namespace basalt::models::hy4flash::dense {

inline void heads_mmvq(int type, const void* w, const float* x, int x_head_stride, int x_tok_stride,
                       int heads, int rows, int k, int tokens, float* y, void* xq, void* stream) {
    if (kernels::native_heads_mmvq(type, w, x, x_head_stride, x_tok_stride, heads, rows, k, tokens, y, xq, stream)) return;
    const size_t mat = kernels::native_mmvq_weight_bytes(type, k, rows);
    // One contiguous head row per call: native_mmvq's output has no inter-token head stride.
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < heads; ++h) {
            kernels::native_quantize_q8_1(x + (size_t) t * x_tok_stride + (size_t) h * x_head_stride, xq, k, 1, stream);
            kernels::native_mmvq(type, static_cast<const uint8_t*>(w) + (size_t) h * mat, xq,
                                 y + ((size_t) t * heads + h) * rows, k, rows, 1, stream);
        }
    }
}

}  // namespace basalt::models::hy4flash::dense
