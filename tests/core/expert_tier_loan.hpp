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
