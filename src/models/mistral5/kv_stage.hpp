// Pack a sparse layer's new prompt rows without queuing behind expert transfers on the copy engine.
#pragma once

#include "basalt/core/region_copy.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {

inline void stage_kv_rows(uint8_t* dst, const std::vector<uint8_t*>& pages, size_t offset, size_t row,
                          int64_t first, int64_t end, cudaStream_t stream) {
    core::SpanCopy spans[64];
    int n = 0;
    while (first < end) {
        const int64_t at = first % kKvPage;
        const int64_t rows = std::min(end - first, kKvPage - at);
        const auto* src = pages.at(first / kKvPage) + offset + at * row;
        spans[n++] = {dst + first * row, src, rows * row};
        first += rows;
        if (n == 64 || first == end) {
            if (core::copy_spans_sm(spans, n, stream) != cudaSuccess)
                throw std::runtime_error("cannot stage the mapped KV rows");
            n = 0;
        }
    }
}

}  // namespace basalt::models::mistral5
