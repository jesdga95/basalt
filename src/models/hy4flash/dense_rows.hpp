// Hy4 host embedding rows: retain the source format and use the shared CPU decoder.
#pragma once
#include "basalt/artifact/dequant.hpp"
#include "basalt/ggml/ggml.h"
#include <cstddef>
#include <cstdint>

namespace basalt::models::hy4flash::dense {

// BF16 heads are quantized once at load; stored Q8_0 heads are copied unchanged.
inline uint64_t output_bytes(int type, uint64_t k, uint64_t rows, uint64_t source_bytes) {
    if ((type != 8 && type != 30) || !k || k % 32 || !rows || k > UINT64_MAX / 2) return 0;
    const uint64_t rb = type == 30 ? k * 2 : k / 32 * 34;
    if (source_bytes % rb || source_bytes / rb != rows) return 0;
    return rows * (k / 32 * 34);
}

inline size_t embedding_row_bytes(int type, int n) {
    if (n <= 0) return 0;
    if (type == 30) return (size_t) n * 2;
    const auto* tr = ggml_get_type_traits((ggml_type) type);
    if (!tr || !tr->to_float || n % tr->blck_size) return 0;
    return (size_t) (n / tr->blck_size) * tr->type_size;
}

inline bool embedding_row(int type, int n, int64_t token, const uint8_t* data, size_t bytes, float* out) {
    const size_t row = embedding_row_bytes(type, n);
    if (!row || token < 0 || (uint64_t) token >= bytes / row || !data || !out) return false;
    const uint8_t* src = data + (size_t) token * row;
    if (type == 30) dequantize_bf16(src, out, n);
    else ggml_get_type_traits((ggml_type) type)->to_float(src, out, n);
    return true;
}

}  // namespace basalt::models::hy4flash::dense
