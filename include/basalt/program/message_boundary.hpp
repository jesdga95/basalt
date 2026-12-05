#pragma once
// include/basalt/program/message_boundary.hpp - the checkpoint at the previous turn boundary, so an edit of the last
// (short) user message still finds a reuse point close to the end.
//
// Ported from Strata (engine/include/strata/program/message_boundary.hpp, MESSAGE_BOUNDARY_CACHE.md).  Off by default:
// set BASALT_CACHE_MESSAGE_BOUNDARY=1 (STRATA_CACHE_MESSAGE_BOUNDARY=1 is accepted too, for a drop-in config) before
// starting the engine.  It requires prompt caching and a valid turn token, only selects prefixes of at least
// `min_prefix` tokens with a tail of at most `max_tail`, and can split prefill chunks.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::program {

inline int64_t message_checkpoint_boundary(const std::vector<int64_t>& ids, int64_t resume,
        int64_t turn_at, int64_t turn_token, int64_t min_prefix = 8192, int64_t max_tail = 1024) {
    if (resume < 0 || turn_token < 0 || turn_at <= resume || turn_at >= int64_t(ids.size()) ||
        ids[std::size_t(turn_at)] != turn_token || min_prefix < 0 || max_tail <= 0) return -1;
    for (int64_t i = turn_at - 1; i > resume; --i) {
        if (turn_at - i > max_tail) return -1;
        if (ids[std::size_t(i)] == turn_token) return i >= min_prefix ? i : -1;
    }
    return -1;
}

}  // namespace basalt::program
