#pragma once
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::generate {

/// Batch window row count for an auto-sized expert cache: every slot's whole draft window when every expert fits beside
/// it, else the widest step that keeps every expert resident. When experts already spill at the minimum floor, keeps up
/// to the device-planned MoE tail's row cap (bounded by slots x spec and a small share of available VRAM) so partial-
/// resident cards do not throttle 2-8 slot rounds down to one window of solo rows.
template<class WindowBytes>
inline int auto_window_rows(int batch, int spec, int64_t k_routed, bool batch_windows, bool multi_gpu,
                            int64_t avail_bytes, int64_t expert_total_bytes, WindowBytes&& window_b,
                            int64_t peer_expert_bytes = 0) {
    using namespace basalt::kernels;
    const int want = verify_window_rows(batch, spec);
    // A single-sequence window above the fused ceilings (a wide --spec's lookup-filled rows) is opt-in: it is kept only
    // while every expert stays resident beside it (a peer's expert tier counts as resident room); without that room the
    // window keeps the ceilings' width (the default --spec cap), so a card whose experts already spill does not spend its
    // cache on the wider arena.  A layer split budgets each stage's own card (its experts are that stage's layers).
    if (batch <= 1 && !multi_gpu) {
        const int64_t resident = avail_bytes + peer_expert_bytes;
        if (want > kGlueMaxT) {
            if (resident - (int64_t) window_b(want) >= expert_total_bytes) return want;
            // then the glue tile's whole multiples (24 before 16): a window above the fused ceiling need not be a segment
            for (int r = (want - 1) / kGlueMaxT * kGlueMaxT; r > kGlueMaxT; r -= kGlueMaxT)
                if (resident - (int64_t) window_b(r) >= expert_total_bytes) return r;
        }
        return std::min(want, kGlueMaxT);
    }
    const int min_floor = std::min(want, std::max({spec, std::min(batch, kVerifyHostMaxT), 2}));
    // the step is one slot's window (kSegMaxT): the totals tried are whole segments side by side
    for (int r = want; r > min_floor; r -= kSegMaxT)
        if (avail_bytes - (int64_t) window_b(r) >= expert_total_bytes) return r;
    if (avail_bytes - (int64_t) window_b(min_floor) >= expert_total_bytes) return min_floor;
    if (!batch_windows || multi_gpu || spec <= 1) return min_floor;
    const int dm_cap = std::min(kVerifyDmMaxRows, (int) (kDmCap / (std::max)((int64_t) 1, k_routed)));
    const int dm_want = std::min(want, std::max(1, batch) * spec);
    const int target = std::min(dm_want, std::max(min_floor, dm_cap));
    const int64_t base_b = (int64_t) window_b(min_floor);
    const int64_t cache_at_min = avail_bytes - base_b;
    const int64_t budget = cache_at_min > 0 ? cache_at_min / 16 : 0;
    for (int r = target; r > min_floor; r -= kSegMaxT)
        if ((int64_t) window_b(r) - base_b <= budget) return r;
    return min_floor;
}

}  // namespace basalt::models::qwen4exp::generate
