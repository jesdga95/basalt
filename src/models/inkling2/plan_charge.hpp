// src/models/inkling2/plan_charge.hpp - the load plan's fixed charges and the copies' runtime keep, shared with their test.
//
// Beside the experts and the KV pool the plan keeps room for what a run allocates: each slot's own buffers, what every
// slot shares, and the card's spare. Two parts of the shared charge follow the run. The batch-width scratch (the slab and
// the window buffers) is only as wide as the rows one window can hold, so a lone slot does not pay for 64. The VMM margin
// (tables, maps and the driver's rounding) follows the bytes VMM backs instead of a flat figure. Charging a one-slot run
// the 64-slot figures and a fixed margin is what left an 8 GB card a few dozen MiB short of a context it used to load.
#pragma once

#include "basalt/model/batch_rows.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::models::inkling2 {

constexpr uint64_t kPlanMiB = 1ull << 20;
/// A batched window's rows at 64 slots (kBatchRows), and a lone slot's window (kDecodeRows, kWindowRows).
constexpr int kPlanBatchRows = 320;
constexpr int kPlanSlotRows = 16;
/// What every run shares beside prompt_bytes: MMQ's books, kernel modules, fixed scratch and allocator rounding.
constexpr uint64_t kSharedFixedMiB = 160;
/// The row-proportional Shared::alloc_scratch and batch-width slab at kPlanBatchRows rows (summing with
/// kSharedFixedMiB to 896 MiB at full batch width).
constexpr uint64_t kSharedBatchSlabMiB = 736;
/// The VMM margin: the tables and maps for what VMM backs, plus the driver's rounding. 2% of the mapped bytes over the
/// base, never above the maximum.
constexpr uint64_t kVmmMarginBaseMiB = 16;
constexpr uint64_t kVmmMarginMaxMiB = 128;
constexpr uint64_t kVmmMarginDivisor = 50;

/// A slot's window graphs: past kWindowGraphs the least recently run goes (a handle cap for each slot, not a byte cap).
constexpr size_t kWindowGraphs = 16;
/// The graph byte estimate for one window graph, and for one batch window's graph (its kernel nodes).
constexpr uint64_t kWindowGraphMiB = 10;
constexpr uint64_t kBatchGraphMiB = 3;
/// An estimate of the kernels' modules and the buffers the driver sizes at a kernel's first launch, after placement.
constexpr uint64_t kFirstLaunchMiB = 32;
/// The counted room an image lend keeps beside the copies when --vram-reserve-mib is set.
constexpr uint64_t kImageLendKeepMiB = 512;

/// Without --vram-reserve-mib, the counted free VRAM a cache grow and a promote aim to leave: estimates of what loads after
/// placement and placement does not count (each slot's window graphs at their handle cap, `batch_graph_bytes` for a
/// batch's graphs, kernels at their first launch) over `floor`, the free VRAM below which the driver pages GPU memory.
/// A target from estimates, not a bound: other late allocations are not in it.
inline uint64_t elastic_keep(int sessions, uint64_t batch_graph_bytes, uint64_t floor) {
    const uint64_t slots = (uint64_t) std::max(sessions, 1);
    return floor + slots * kWindowGraphs * kWindowGraphMiB * kPlanMiB + batch_graph_bytes + kFirstLaunchMiB * kPlanMiB;
}

/// The counted room an image lend keeps beside the encoder's own bytes: what the step holds (`held`), cut to the room the
/// card had before (`room0`) but never below `clamp`.
inline uint64_t image_lend_keep(uint64_t held, uint64_t room0, uint64_t clamp) { return std::min(held, std::max(room0, clamp)); }
/// The clamp: the fixed image keep beside --vram-reserve-mib, the elastic keep `keep` without it.
inline uint64_t image_lend_clamp(bool reserve_given, uint64_t keep) { return reserve_given ? kImageLendKeepMiB * kPlanMiB : keep; }

/// The widest window a run's slots share (model::batch_window_rows): a lone slot runs its own window, several pack up to
/// the batch width.
constexpr int plan_batch_rows(int sessions) { return model::batch_window_rows(sessions, kPlanSlotRows, kPlanBatchRows); }

/// The batch-width part of the shared charge: it scales with the rows a window can hold.
inline uint64_t shared_batch_slab(int sessions) {
    return kSharedBatchSlabMiB * kPlanMiB * (uint64_t) plan_batch_rows(sessions) / (uint64_t) kPlanBatchRows;
}

/// The VMM margin for `mapped` bytes of tables, maps and backed caches.
inline uint64_t vmm_margin(uint64_t mapped) {
    const uint64_t scaled = kVmmMarginBaseMiB * kPlanMiB + mapped / kVmmMarginDivisor;
    return std::min(kVmmMarginMaxMiB * kPlanMiB, scaled);
}

/// A rejected placement gives back its measured shortfall plus the existing mapping margin, net of shared staging.
inline uint64_t retry_spill_need(uint64_t full, uint64_t device, uint64_t shortfall, uint64_t pool) {
    return full - device + shortfall + vmm_margin(pool);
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
