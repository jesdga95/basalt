// src/program/serve/idle_yield_policy.hpp - pure ordering of idle conversations for KV pool yields (CPU-testable).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::program::serve {

/// One idle conversation that may leave VRAM when another request needs room.
struct IdleYieldCandidate {
    int slot = -1;            ///< batch slot index, or -1 for the solo session
    double idle_busy = 0.0;   ///< busy-clock timestamp when the conversation went idle
    uint64_t kv_bytes = 0;    ///< approximate device KV footprint (for largest-first preemptive eviction)
    bool expired = false;     ///< past --conversation-idle-seconds
    bool park_refused = false;///< already stayed in VRAM during this idle spell (neither tier kept it)
};

/// Partition of idle candidates into grace-ripe slots (oldest idle first) and unripe preemptible slots
/// (largest KV footprint first, breaking ties oldest idle first). The two lists are disjoint.
struct IdleYieldPlan {
    std::vector<int> ripe;
    std::vector<int> preempt;
};

inline IdleYieldPlan plan_idle_yield(const std::vector<IdleYieldCandidate>& candidates, double now, double grace) {
    IdleYieldPlan plan;
    std::vector<const IdleYieldCandidate*> ripe_ptrs, preempt_ptrs;
    ripe_ptrs.reserve(candidates.size());
    preempt_ptrs.reserve(candidates.size());
    for (const IdleYieldCandidate& c : candidates) {
        if (!c.expired && c.park_refused) continue;
        if (c.expired || now - c.idle_busy >= grace) ripe_ptrs.push_back(&c);
        else preempt_ptrs.push_back(&c);
    }
    std::stable_sort(ripe_ptrs.begin(), ripe_ptrs.end(), [](const IdleYieldCandidate* a, const IdleYieldCandidate* b) {
        return a->idle_busy < b->idle_busy;
    });
    std::stable_sort(preempt_ptrs.begin(), preempt_ptrs.end(), [](const IdleYieldCandidate* a, const IdleYieldCandidate* b) {
        if (a->kv_bytes != b->kv_bytes) return a->kv_bytes > b->kv_bytes;
        return a->idle_busy < b->idle_busy;
    });
    plan.ripe.reserve(ripe_ptrs.size());
    for (const IdleYieldCandidate* c : ripe_ptrs) plan.ripe.push_back(c->slot);
    plan.preempt.reserve(preempt_ptrs.size());
    for (const IdleYieldCandidate* c : preempt_ptrs) plan.preempt.push_back(c->slot);
    return plan;
}

}  // namespace basalt::program::serve
