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

/// Surprisal-style modulation of the routing-count weight from a session's draft-acceptance EMA: low
/// acceptance means the model is surprised by the content, so the experts firing in such windows earn
/// retention credit faster. Clamped so it modulates retention, never dominates it.
inline float surprise_weight(double acceptance_ema, float beta = 1.0f, float lo = 0.5f, float hi = 2.0f) {
    const float x = 1.0f + beta * (float) (1.0 - acceptance_ema);
    return x < lo ? lo : (x > hi ? hi : x);
}

}  // namespace basalt::models::qwen4exp::serve
