// include/basalt/models/qwen4exp/serve/usage_counts.hpp - whether the engine counts expert usage for the adaptive tier (host only).
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp::serve {

/// Usage is counted when the adaptive tier can swap (one card only while an expert is not resident) or when the
/// elastic KV can evict experts from the cache (kv_floor > 0) on any card: a counted table is what the shrink's
/// retention guard (move_routed_below) reads to trade hot experts below the boundary before it unmaps the tail,
/// and what refills evicted hot experts by routing frequency after the fact.
inline bool usage_counts_wanted(int64_t adapt_every, int64_t adapt_swaps, bool all_resident, int64_t kv_floor) {
    return adapt_every > 0 && adapt_swaps > 0 && (!all_resident || kv_floor > 0);
}

}  // namespace basalt::models::qwen4exp::serve
