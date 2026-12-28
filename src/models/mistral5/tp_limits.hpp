// Shared budget checks for the tensor planner and the live expert store.
#pragma once

#include "basalt/core/exact_slots.hpp"
#include "basalt/core/ram_load.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace basalt::models::mistral5 {

struct TpSlotSplit {
    std::vector<int64_t> counts[2];
    int64_t mtp_n[2] = {0, 0};
    int64_t short_of[2] = {-1, -1};
};

// Free VRAM staging slots reserved at the head of cache[r] per card for deferred-publication async promotions.
constexpr int kAsyncStageSlots = 16;

inline int64_t tp_async_stage_slots(int64_t avail, int n_moe, int n_expert, bool mtp, int rank, bool dynamic) {
    if (!dynamic || n_moe <= 0) return 0;
    const int64_t mtp_est = mtp ? (rank == 0 ? n_expert / 2 : n_expert - n_expert / 2) : 0;
    const int64_t main_est = avail - mtp_est;
    return main_est >= (int64_t) n_moe + 2 * kAsyncStageSlots ? kAsyncStageSlots : 0;
}

// Reserves head staging slots from `avail[2]` before slot planning when dynamic promotions are enabled.
// Falls back to zero staging slots if an explicit `--expert-cache` count requires the unreserved total.
inline void tp_reserve_stage_slots(const int64_t avail[2], int n_moe, int n_expert, bool mtp, bool dynamic,
                                   int expert_cache, int64_t plan_avail[2], int64_t stage_out[2]) {
    for (int r = 0; r < 2; ++r) {
        stage_out[r] = tp_async_stage_slots(avail[r], n_moe, n_expert, mtp, r, dynamic);
        plan_avail[r] = avail[r] - stage_out[r];
    }
    if (expert_cache > 0 && plan_avail[0] + plan_avail[1] < expert_cache) {
        for (int r = 0; r < 2; ++r) {
            stage_out[r] = 0;
            plan_avail[r] = avail[r];
        }
    }
}

// An explicit count covers both cards and all active layers. Spread each rank's slots in layer
// order, starting the second rank where the first left off so their remainders never stack.
inline bool tp_exact_slots(TpSlotSplit& sp, const int64_t avail[2], int main, int experts, bool mtp, int count,
                           int diagnostic, uint64_t free_bytes, int reserve_mib, std::string& err) {
    const int64_t layers = (int64_t) main + (mtp ? 1 : 0);
    const int64_t fit = std::min(layers * experts, avail[0] + avail[1]);
    if (count > fit) {
        err = core::exact_slots_refusal(count, fit, "", free_bytes, reserve_mib);
        return false;
    }
    if (diagnostic >= 0) {
        err = "use either --expert-cache or --diag-tier-vram in tensor mode";
        return false;
    }
    const int64_t first = std::clamp(((int64_t) count + 1) / 2, std::max<int64_t>(0, count - avail[1]), avail[0]);
    for (int r = 0; r < 2; ++r) {
        const int64_t n = r == 0 ? first : count - first;
        const int64_t start = r == 0 ? 0 : first % layers;
        sp.counts[r].assign((size_t) main, n / layers);
        if (mtp) sp.mtp_n[r] = n / layers;
        for (int64_t i = 0; i < n % layers; ++i) {
            const auto layer = (size_t) ((start + i) % layers);
            if (layer == (size_t) main) ++sp.mtp_n[r];
            else ++sp.counts[r][layer];
        }
    }
    return true;
}

inline bool tp_ram_fits(uint64_t bytes, uint64_t budget, uint64_t available, uint64_t pending,
                        uint64_t reserve, std::string& err) {
    if (budget && bytes > budget) {
        err = "tensor mode needs " + std::to_string(bytes >> 20) + " MiB of expert RAM, above --resident-budget-gib";
        return false;
    }
    // Hold back driver tracking for pending pinned buffers as well as for the store itself.
    const uint64_t remaining = available > pending ? available - pending : 0;
    const uint64_t tracking = core::pin_tracking_bytes(pending);
    if (remaining <= tracking || bytes > core::ram_tier_room(remaining - tracking, core::plan_reserve(reserve), true)) {
        err = "tensor mode cannot pin the full expert store above the RAM reserve";
        return false;
    }
    return true;
}

// Checks whether an active TpPromptPath arena can be reused for `rows` without rebuilding:
// - Reuses on trailing single-chunk slices (want_passes <= 1) while began is active so the tail slice of a
//   multi-pass prompt avoids a useless reclaim + re-lend right before decode calls end().
// - Rebuilds when a multi-pass request arrives on a smaller pass_rows arena, unless the active arena was already
//   memory-capped below want_passes.
inline bool tp_prompt_reuse_ok(bool began, int rows_have, int want, bool same_gen, const std::vector<int>& pass_rows,
                               int rows, int want_passes, bool multi_pass_capped) {
    if (!began || rows_have < want || !same_gen || pass_rows.empty()) return false;
    if (want_passes <= 1) return true;
    if ((int) pass_rows.size() >= want_passes) {
        for (int s = 1; s < want_passes; ++s) {
            const int need_r = std::min(rows_have, rows - s * rows_have);
            if (pass_rows[(size_t) s] < need_r) return false;
        }
        return true;
    }
    return multi_pass_capped;
}

// Minimum borrow pass count before shrinking chunk width: keep at least 2 chunks per cold-expert sweep while chunk
// width can halve, avoiding a cliff from multi-chunk amortization straight to a wide single-pass chunk.
inline int tp_min_want_p(bool has_cold, int rows_chunk, int min_chunk) {
    return has_cold && rows_chunk > min_chunk ? 2 : 1;
}

// Updates an exponential moving average of async promotion copy time per item (ms).
inline double tp_ema_dma_ms(double prev_ms, double elapsed_ms, size_t items) {
    if (items == 0 || elapsed_ms <= 0.0) return prev_ms;
    const double per = elapsed_ms / (double) items;
    return prev_ms > 0.0 ? 0.75 * prev_ms + 0.25 * per : per;
}

// Selects the destination card for a promotion when both cards have a valid victim.
// Empty slots win first, then strictly fewer looks; on equal looks, measured copy-drain time breaks asymmetric
// ties (within a 15% band, older recency stamp and then shorter queue win).
inline int tp_pick_promo_rank(bool em0, bool em1, uint16_t vl0, uint64_t vt0, size_t q0, double ms0,
                              uint16_t vl1, uint64_t vt1, size_t q1, double ms1) {
    if (em0 != em1) return em0 ? 0 : 1;
    if (vl0 != vl1) return vl0 < vl1 ? 0 : 1;
    if (ms0 > 0.0 && ms1 > 0.0) {
        const double e0 = (double) (q0 + 1) * ms0;
        const double e1 = (double) (q1 + 1) * ms1;
        if (e0 < e1 * 0.85) return 0;
        if (e1 < e0 * 0.85) return 1;
    }
    if (vt0 != vt1) return vt0 < vt1 ? 0 : 1;
    return q0 <= q1 ? 0 : 1;
}

// Saturating use counter for bounded async promotion queues: increments up to `admit_u` and leaves the counter
// saturated while eligible so a rejected candidate retries on the next miss instead of restarting from 0.
inline bool tp_note_pending_use(uint16_t& uses, int admit_u) {
    if ((int) uses < admit_u) ++uses;
    return (int) uses >= admit_u;
}

// Clears `uses` only when `promote()` actually enqueued the expert into a promotion batch.
inline void tp_finish_enqueue(uint16_t& uses, bool enqueued) {
    if (enqueued) uses = 0;
}

// Priority ordering for cross-layer promotion candidates: higher looks first, then newer kept-row timestamp (shared
// across all layers of the same row), then lower (layer, expert) index for deterministic ties.
inline bool tp_promo_cand_before(uint16_t looks_a, uint64_t stamp_a, int layer_a, int exp_a,
                                 uint16_t looks_b, uint64_t stamp_b, int layer_b, int exp_b) {
    if (looks_a != looks_b) return looks_a > looks_b;
    if (stamp_a != stamp_b) return stamp_a > stamp_b;
    return layer_a != layer_b ? layer_a < layer_b : exp_a < exp_b;
}

// Splits a layer's `NE - c0 - c1` off-card experts across ranks 0 and 1 for prefill staging.
// On symmetric links (within 10%, or before H2D rates are measured), balances total experts (c0 + k0 ~= c1 + k1);
// on asymmetric PCIe links, shifts cold-expert staging toward the faster H2D card to minimize max(k0 * ms0, k1 * ms1),
// bounded to [25%, 75%] of cold experts and at most 3/4 of NE total experts per card so MoE compute stays balanced.
inline void tp_cold_split(int c0, int c1, int n_expert, double ms0, double ms1, int& k0, int& k1) {
    const int cold = std::max(0, n_expert - c0 - c1);
    if (cold == 0) { k0 = k1 = 0; return; }
    if (ms0 <= 0.0 || ms1 <= 0.0 || std::max(ms0, ms1) <= 1.1 * std::min(ms0, ms1)) {
        const int diff = std::abs(c0 - c1);
        const int st0 = c0 < c1 ? std::min(cold, diff) : 0;
        const int st1 = c1 < c0 ? std::min(cold, diff) : 0;
        const int rem = cold - st0 - st1;
        k0 = st0 + (rem + 1) / 2;
        k1 = st1 + rem / 2;
        return;
    }
    const double frac0 = std::clamp(ms1 / (ms0 + ms1), 0.25, 0.75);
    k0 = std::clamp((int) std::llround((double) cold * frac0), 0, cold);
    const int max_tot = (3 * n_expert + 3) / 4;
    if (c0 + k0 > max_tot) k0 = std::max(0, max_tot - c0);
    k1 = cold - k0;
    if (c1 + k1 > max_tot) {
        k1 = std::max(0, max_tot - c1);
        k0 = cold - k1;
    }
}

// Breakeven prompt rows where TP=2's cold-expert prefill sweep beats reading in decode windows of `k_rows`.
// Scales from measured per-card H2D transfer time (falling back to 320 when unmeasured, 2*k_rows when all experts
// reside in VRAM) so fast PCIe links switch early and slower/asymmetric links fold short follow-ups into windows.
inline int tp_chunk_from(int n_moe, int n_expert, int c0, int c1, double ms0, double ms1, int k_rows) {
    constexpr int kMin = 320, kMax = 1536;
    const int cold = std::max(0, n_expert - c0 - c1);
    if (cold == 0) return 2 * k_rows;
    if (ms0 <= 0.0 || ms1 <= 0.0 || n_moe <= 0) return kMin;
    int k0 = 0, k1 = 0;
    tp_cold_split(c0, c1, n_expert, ms0, ms1, k0, k1);
    const double sweep_ms = (double) n_moe * std::max((double) k0 * ms0, (double) k1 * ms1);
    const double off_frac = (double) cold / (double) std::max(n_expert, 1);
    const double ms_per_row = std::max(0.5, 4.5 * off_frac);
    const int rows = (int) (sweep_ms / ms_per_row);
    const int aligned = ((rows + k_rows - 1) / k_rows) * k_rows;
    return std::clamp(aligned, kMin, kMax);
}

}  // namespace basalt::models::mistral5
