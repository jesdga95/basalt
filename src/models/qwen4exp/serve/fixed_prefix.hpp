// src/models/qwen4exp/serve/fixed_prefix.hpp - safe checkpoint cuts on TP's fixed prompt grid.
#pragma once

#include <cstdint>
#include <optional>

namespace basalt::models::qwen4exp::serve {

/// A cut at a complete native TP chunk keeps both ranks' prompt partition unchanged. `from` is the start of the
/// actual read span after the server's existing stops. The caller separately excludes partial and capped media spans.
inline std::optional<int64_t> fixed_prefix_cut(int64_t from, int64_t before, int64_t rank0_chunk,
                                               int64_t rank1_chunk, int64_t short_read, bool mixed) {
    if (from < 0 || before <= from || rank0_chunk <= 0 || rank0_chunk != rank1_chunk) return std::nullopt;
    const int64_t rows = before - from;
    int64_t complete = rows / rank0_chunk * rank0_chunk;
    // Mixed prefill keeps the suffix on the batched path with its media. Ordinary prefill needs enough text after the
    // cut to avoid changing that suffix from a native prompt chunk into decode windows.
    if (!mixed && rows - complete <= short_read) complete -= rank0_chunk;
    if (complete < 8192 || complete <= short_read) return std::nullopt;
    return from + complete;
}

}  // namespace basalt::models::qwen4exp::serve
