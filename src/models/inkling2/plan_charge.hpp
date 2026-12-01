// src/models/inkling2/plan_charge.hpp - the load plan's fixed charges, shared by the planner and its test.
//
// Beside the experts and the KV pool the plan keeps room for what a run allocates: each slot's own buffers, what every
// slot shares, and the card's spare. Two parts of the shared charge follow the run. The batch-width scratch (the slab and
// the window buffers) is only as wide as the rows one window can hold, so a lone slot does not pay for 64. The VMM margin
// (tables, maps and the driver's rounding) follows the bytes VMM backs instead of a flat figure. Charging a one-slot run
// the 64-slot figures and a fixed margin is what left an 8 GB card a few dozen MiB short of a context it used to load.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::inkling2 {

constexpr uint64_t kPlanMiB = 1ull << 20;
/// A batched window's rows at 64 slots (kBatchRows), and a lone slot's window (kDecodeRows, kWindowRows).
constexpr int kPlanBatchRows = 320;
constexpr int kPlanSlotRows = 16;
/// What every run shares: the prompt path's carve, MMQ's books and the kernels' modules (the reserve 0.5.7 kept).
constexpr uint64_t kSharedFixedMiB = 768;
/// The batch-width scratch above it at kPlanBatchRows rows (the zero-spill slab and the window buffers, #703).
constexpr uint64_t kSharedBatchSlabMiB = 128;
/// The VMM margin: the tables and maps for what VMM backs, plus the driver's rounding. 2% of the mapped bytes over the
/// base, never above the maximum.
constexpr uint64_t kVmmMarginBaseMiB = 16;
constexpr uint64_t kVmmMarginMaxMiB = 128;
constexpr uint64_t kVmmMarginDivisor = 50;

/// The widest window a run's slots share: a lone slot runs its own window, several pack up to the batch width.
inline int plan_batch_rows(int sessions) {
    return sessions > 1 ? std::min(kPlanBatchRows, sessions * kPlanSlotRows) : kPlanSlotRows;
}

/// The batch-width part of the shared charge: it scales with the rows a window can hold.
inline uint64_t shared_batch_slab(int sessions) {
    return kSharedBatchSlabMiB * kPlanMiB * (uint64_t) plan_batch_rows(sessions) / (uint64_t) kPlanBatchRows;
}

/// The VMM margin for `mapped` bytes of tables, maps and backed caches.
inline uint64_t vmm_margin(uint64_t mapped) {
    const uint64_t scaled = kVmmMarginBaseMiB * kPlanMiB + mapped / kVmmMarginDivisor;
    return std::min(kVmmMarginMaxMiB * kPlanMiB, scaled);
}

/// The largest context at most `want` on `step`'s grid whose pool and VMM margin fit in `room` (0: none does). `pool_at`
/// is monotone in positions, as a pool's bytes are.
template <class PoolAt>
int64_t fit_context(int64_t want, uint64_t room, int64_t step, PoolAt&& pool_at) {
    if (want <= 0 || step <= 0) return 0;
    const auto fits = [&](int64_t positions) {
        const uint64_t pool = pool_at(positions);
        return pool + vmm_margin(pool) <= room;
    };
    if (fits(want)) return want;
    int64_t lo = 0, hi = want;
    while (hi - lo > step) {
        const int64_t mid = (lo + hi) / 2 / step * step;
        if (mid <= lo) break;
        if (fits(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo >= step ? lo : 0;
}

}  // namespace basalt::models::inkling2
