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
    bool drop_due = false;    ///< permanently unparkable and past sustained-pressure drop grace
};

/// Partition of idle candidates into grace-ripe slots (oldest idle first), permanently unparkable slots due for a
/// sustained-pressure drop (oldest idle first, tried only after lossless `ripe` yields), and unripe preemptible slots
/// (largest KV footprint first, breaking ties oldest idle first). The three lists are disjoint.
struct IdleYieldPlan {
    std::vector<int> ripe;
    std::vector<int> drop;
    std::vector<int> preempt;
};

inline IdleYieldPlan plan_idle_yield(const std::vector<IdleYieldCandidate>& candidates, double now, double grace) {
    IdleYieldPlan plan;
    std::vector<const IdleYieldCandidate*> ripe_ptrs, drop_ptrs, preempt_ptrs;
    ripe_ptrs.reserve(candidates.size());
    drop_ptrs.reserve(candidates.size());
    preempt_ptrs.reserve(candidates.size());
    for (const IdleYieldCandidate& c : candidates) {
        if (!c.expired && c.park_refused) {
            if (c.drop_due) drop_ptrs.push_back(&c);
            continue;
        }
        if (c.expired || now - c.idle_busy >= grace) ripe_ptrs.push_back(&c);
        else preempt_ptrs.push_back(&c);
    }
    auto by_oldest = [](const IdleYieldCandidate* a, const IdleYieldCandidate* b) {
        return a->idle_busy < b->idle_busy;
    };
    std::stable_sort(ripe_ptrs.begin(), ripe_ptrs.end(), by_oldest);
    std::stable_sort(drop_ptrs.begin(), drop_ptrs.end(), by_oldest);
    std::stable_sort(preempt_ptrs.begin(), preempt_ptrs.end(), [](const IdleYieldCandidate* a, const IdleYieldCandidate* b) {
        if (a->kv_bytes != b->kv_bytes) return a->kv_bytes > b->kv_bytes;
        return a->idle_busy < b->idle_busy;
    });
    plan.ripe.reserve(ripe_ptrs.size());
    for (const IdleYieldCandidate* c : ripe_ptrs) plan.ripe.push_back(c->slot);
    plan.drop.reserve(drop_ptrs.size());
    for (const IdleYieldCandidate* c : drop_ptrs) plan.drop.push_back(c->slot);
    plan.preempt.reserve(preempt_ptrs.size());
    for (const IdleYieldCandidate* c : preempt_ptrs) plan.preempt.push_back(c->slot);
    return plan;
}

}  // namespace basalt::program::serve
