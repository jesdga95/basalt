// src/program/serve/preempt_policy.hpp - decides whether a batch admission refused by the KV pool waits for a running
// slot's end or preempts the newest running slots.
#pragma once

#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::program::serve {

// A RAM swap cannot relieve pinned RAM pressure. Untyped refusals retain the device-pool policy.
inline model::KvPressure pool_pressure(const model::Result& r) {
    if (r.status != model::Status::Refused) return model::KvPressure::None;
    return r.kv_pressure == model::KvPressure::Host ? model::KvPressure::Host : model::KvPressure::Device;
}

struct RunningSlotCandidate {
    int slot = -1;
    int64_t positions = 0;
    int64_t started_at = 0;   // monotonic start order (larger = newer)
    int fits_after = -1;      // ModelSession::kv_fits_after: 1 fits, 0 short, -1 unknown
};

/// Returns the running slots to preempt (newest first) for an admission needing `positions`, or empty when the request
/// should wait for a running slot's end. When any candidate reports a pool-budget fit (`fits_after >= 0`), the request
/// waits iff at least one running slot's end makes room (`fits_after > 0`). Otherwise (models without a counted pool or
/// non-pool refusals) it falls back to waiting while `positions <= longest`.
inline std::vector<int> preempt_order(int64_t positions, const std::vector<RunningSlotCandidate>& running) {
    if (running.empty()) return {};
    int64_t longest = 0;
    bool any_checked = false, any_fits = false;
    for (const RunningSlotCandidate& c : running) {
        longest = std::max(longest, c.positions);
        if (c.fits_after >= 0) {
            any_checked = true;
            if (c.fits_after > 0) any_fits = true;
        }
    }
    if (any_checked ? any_fits : positions <= longest) return {};
    std::vector<size_t> idx(running.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return running[a].started_at > running[b].started_at; });
    std::vector<int> out;
    out.reserve(idx.size());
    for (const size_t i : idx) out.push_back(running[i].slot);
    return out;
}

}  // namespace basalt::program::serve
