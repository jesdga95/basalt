// include/basalt/core/mongrelkv_upload.hpp - Contiguous and wrap-split CUDA upload/clear helpers for
// Gemma 4 KV caches (packed cs == 0 and pooled strided cs > row_bytes, linear full layers and circular SWA rings).
#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::core {

/// Uploads `n_tok` packed host KV rows (`row_bytes` bytes each) into device cache `dst_base` starting at logical
/// position `pos0`, using at most 1 CUDA call for linear full layers and at most 2 wrap-split calls for circular
/// SWA rings (including over-capacity `n_tok > cap` where only the surviving final `cap` rows are uploaded).
/// Uses `cudaMemcpyAsync` when packed (`dst_stride == 0 || dst_stride == row_bytes`) and `cudaMemcpy2DAsync` when
/// strided (e.g. `PooledKv::add_cells` interleaved layout).
inline cudaError_t mongrelkv_upload_kv_rows_async(void* dst_base, int64_t dst_stride, int64_t cap, bool is_ring,
                                                  int64_t pos0, const uint8_t* src_rows, int64_t n_tok,
                                                  size_t row_bytes, cudaStream_t stream) {
    if (n_tok <= 0 || row_bytes == 0u) return cudaSuccess;
    if (dst_base == nullptr || src_rows == nullptr || pos0 < 0 || dst_stride < 0) {
        return cudaErrorInvalidValue;
    }
    const size_t stride = dst_stride == 0 ? row_bytes : static_cast<size_t>(dst_stride);
    if (stride < row_bytes) return cudaErrorInvalidValue;

    auto copy_chunk = [&](int64_t cell0, const uint8_t* src, int64_t count) -> cudaError_t {
        if (count <= 0) return cudaSuccess;
        uint8_t* dst = static_cast<uint8_t*>(dst_base) + static_cast<size_t>(cell0) * stride;
        if (stride == row_bytes) {
            return cudaMemcpyAsync(dst, src, static_cast<size_t>(count) * row_bytes,
                                   cudaMemcpyHostToDevice, stream);
        }
        return cudaMemcpy2DAsync(dst, stride, src, row_bytes, row_bytes, static_cast<size_t>(count),
                                 cudaMemcpyHostToDevice, stream);
    };

    if (!is_ring) {
        if (cap > 0 && (pos0 > cap || n_tok > cap - pos0)) return cudaErrorInvalidValue;
        return copy_chunk(pos0, src_rows, n_tok);
    }

    if (cap <= 0) return cudaErrorInvalidValue;
    const int64_t keep = std::min<int64_t>(n_tok, cap);
    const int64_t t_start = n_tok - keep;
    const int64_t start_cell = (pos0 + t_start) % cap;
    const int64_t first = std::min<int64_t>(keep, cap - start_cell);
    const int64_t second = keep - first;

    const cudaError_t e1 = copy_chunk(start_cell, src_rows + static_cast<size_t>(t_start) * row_bytes, first);
    if (e1 != cudaSuccess || second == 0) return e1;
    return copy_chunk(0, src_rows + static_cast<size_t>(t_start + first) * row_bytes, second);
}

/// Zeroes `min(n_tok, cap)` circular ring slots starting at `pos0 % cap` in at most 2 CUDA calls (1 call when
/// `n_tok >= cap` or when the span does not wrap). Uses `cudaMemsetAsync` when packed and `cudaMemset2DAsync` when
/// strided so adjacent pooled layers between cell strides are never modified.
inline cudaError_t mongrelkv_clear_kv_ring_async(void* dst_base, int64_t dst_stride, int64_t cap, int64_t pos0,
                                                 int64_t n_tok, size_t row_bytes, cudaStream_t stream) {
    if (n_tok <= 0 || row_bytes == 0u || dst_base == nullptr) return cudaSuccess;
    if (cap <= 0 || pos0 < 0 || dst_stride < 0) return cudaErrorInvalidValue;
    const size_t stride = dst_stride == 0 ? row_bytes : static_cast<size_t>(dst_stride);
    if (stride < row_bytes) return cudaErrorInvalidValue;

    auto zero_chunk = [&](int64_t cell0, int64_t count) -> cudaError_t {
        if (count <= 0) return cudaSuccess;
        uint8_t* dst = static_cast<uint8_t*>(dst_base) + static_cast<size_t>(cell0) * stride;
        if (stride == row_bytes) {
            return cudaMemsetAsync(dst, 0, static_cast<size_t>(count) * row_bytes, stream);
        }
        return cudaMemset2DAsync(dst, stride, 0, row_bytes, static_cast<size_t>(count), stream);
    };

    const int64_t clear_n = std::min<int64_t>(n_tok, cap);
    if (clear_n == cap) return zero_chunk(0, cap);

    const int64_t start_cell = pos0 % cap;
    const int64_t first = std::min<int64_t>(clear_n, cap - start_cell);
    const int64_t second = clear_n - first;

    const cudaError_t e1 = zero_chunk(start_cell, first);
    if (e1 != cudaSuccess || second == 0) return e1;
    return zero_chunk(0, second);
}

}  // namespace basalt::core
