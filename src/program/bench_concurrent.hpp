// src/program/bench_concurrent.hpp - metrics derived from a concurrent batch's observed events.
#pragma once

#include "basalt/program/engine_session.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace bench_detail {

struct ConcurrentStats {
    double decode_ts = -1;
    double e2e_ts = 0;
    double prefill_submitted_ts = -1;
    double overlap_s = 0;
    int peak_active = 0;
};

inline ConcurrentStats concurrent_stats(const std::vector<basalt::program::SlotResult>& slots) {
    ConcurrentStats stats;
    if (slots.empty()) return stats;
    double start = slots.front().submitted_s, end = slots.front().completed_s;
    double first = 0, last = 0, prefill_end = slots.front().submitted_s;
    bool have_overlap = true, first_slot = true, have_prefill = true;
    long long generated = 0, prompt = 0;
    std::vector<std::pair<double, int>> events;
    events.reserve(slots.size() * 2);
    for (const auto& slot : slots) {
        start = std::min(start, slot.submitted_s);
        end = std::max(end, slot.completed_s);
        generated += slot.d.generated;
        prompt += slot.d.prompt;
        if (slot.d.first_token_s < 0) have_prefill = false;
        else prefill_end = std::max(prefill_end, slot.submitted_s + slot.d.first_token_s);
        if (slot.bursts.size() > 1 && slot.bursts.back().at_s > slot.bursts.front().at_s) {
            events.emplace_back(slot.bursts.front().at_s, 1);
            events.emplace_back(slot.bursts.back().at_s, -1);
        }
        if (slot.bursts.empty()) {
            have_overlap = false;
        } else if (first_slot) {
            first = slot.bursts.front().at_s;
            last = slot.bursts.back().at_s;
            first_slot = false;
        } else {
            first = std::max(first, slot.bursts.front().at_s);
            last = std::min(last, slot.bursts.back().at_s);
        }
    }
    std::sort(events.begin(), events.end()); // endings precede starts at the same time
    int active = 0;
    for (const auto& event : events) {
        active += event.second;
        stats.peak_active = std::max(stats.peak_active, active);
    }
    if (end > start) stats.e2e_ts = (double) generated / (end - start);
    if (have_prefill && prefill_end > start) stats.prefill_submitted_ts = (double) prompt / (prefill_end - start);
    if (have_overlap && last > first) {
        stats.overlap_s = last - first;
        long long tokens = 0;
        for (const auto& slot : slots)
            for (const auto& burst : slot.bursts)
                if (burst.at_s > first && burst.at_s <= last) tokens += burst.tokens;
        stats.decode_ts = (double) tokens / stats.overlap_s;
    }
    return stats;
}

}  // namespace bench_detail
