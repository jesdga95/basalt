#pragma once

#include "basalt/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cstddef>

namespace basalt::core::mtp_detail {

constexpr int kHiddenChunk = 8;

// The attention projection takes one wide row per token. The hidden projection takes one row per
// hyper-connection stream, in chunks that can outgrow a short window's attention scratch.
inline std::size_t draft_q8_bytes(int width, int attention, int streams, int tokens) {
    using basalt::kernels::native_q8_1_bytes;
    return std::max(native_q8_1_bytes(std::max(width, attention), tokens),
                    native_q8_1_bytes(width, std::min(kHiddenChunk, tokens * streams)));
}

}  // namespace basalt::core::mtp_detail
