#pragma once

#include "basalt/core/expert_tier.hpp"

#include <cstdint>
#include <string>

// Exercise the boundary between the external allocation and the prompt's temporary loan.
inline bool check_nested_loan(basalt::core::ExpertTier& tier, uint64_t segment) {
    const int64_t boundary = tier.mapped_base();
    const int64_t remaining = tier.slots();
    std::string err;
    if (tier.lent_bytes()) {
        // The mapped tail is already in use by a scratch buffer.
        return !tier.lend_bytes(segment) && !tier.reclaim_to(boundary, err) &&
               tier.mapped_base() == boundary && tier.slots() == remaining;
    }
    if (tier.lend_bytes((uint64_t) boundary) || tier.mapped_base() != boundary || tier.slots() != remaining) return false;
    if (!tier.lend_bytes(segment) || tier.mapped_base() >= boundary || tier.slots() >= remaining) return false;
    if (tier.reclaim_to(-1, err)) return false;
    err.clear();
    return tier.reclaim_to(boundary, err) && tier.mapped_base() == boundary && tier.slots() == remaining;
}

inline bool check_loan_release(basalt::core::ExpertTier& tier, int64_t full, std::string& err) {
    tier.lend_all();
    if (tier.lent_bytes() != 0 || tier.lent_data() != nullptr || tier.slots() != 0 || tier.partial_lend()) return false;
    return tier.reclaim(err) && tier.slots() == full && tier.partial_lend();
}

// A follow-up lend for a small remaining miss (the vision encoder retries after WDDM takes part of the freed room
// back): another lend_bytes() gives up more of the mapped arena, and a request past what the arena still maps is
// refused without changing the slots that remain.
inline bool check_retry_lend(basalt::core::ExpertTier& tier, uint64_t segment) {
    const int64_t before = tier.slots();
    if (before <= 0 || !tier.lend_bytes(segment / 8) || tier.slots() >= before) return false;
    const int64_t after = tier.slots();
    return !tier.lend_bytes((uint64_t) tier.mapped_base() + 1) && tier.slots() == after;
}
