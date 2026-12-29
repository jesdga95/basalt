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
                        uint64_t reserve, std::string& err, bool homes = false) {
    if (budget && bytes > budget) {
        err = "tensor mode needs " + std::to_string(bytes >> 20) + " MiB of expert RAM, above --resident-budget-gib";
        return false;
    }
    // Hold back driver tracking for pending pinned buffers as well as for the store itself.
    const uint64_t remaining = available > pending ? available - pending : 0;
    const uint64_t tracking = core::pin_tracking_bytes(pending);
    if (remaining <= tracking || bytes > core::ram_tier_room(remaining - tracking, core::plan_reserve(reserve), true)) {
        err = homes ? "tensor mode cannot pin the off-card expert store (" + std::to_string(bytes >> 20) +
                          " MiB) above the RAM reserve"
                    : "tensor mode cannot pin the full expert store above the RAM reserve";
        return false;
    }
    return true;
}

// Cap MTP drafter residency on constrained-VRAM TP=2 pairs (< 75% main residency), freeing 204 MiB/card (+128 main
// experts). Validated empirically by B4 (96.0% in-domain / 94.3% cross-validated hit rate with ranked Layer 28).
constexpr int kDefaultTpMtpCap = 384;

inline void tp_mtp_target(const int64_t avail[2], int n_moe, int n_expert, int fixed, int mtp_cap, int64_t out[2]) {
    out[0] = out[1] = 0;
    const int64_t sum = avail[0] + avail[1];
    if (sum <= 0 || n_expert <= 0) return;
    const int64_t NE = n_expert;
    const bool high_vram = sum >= (int64_t) n_moe * NE * 3 / 4 + NE;
    const int64_t cap = (fixed < 0 && !high_vram && mtp_cap > 0) ? std::min<int64_t>(NE, mtp_cap) : NE;
    const int64_t all = std::min<int64_t>(cap, sum), half = all / 2;
    out[0] = avail[0] >= half && avail[1] >= all - half ? half : std::min(avail[0], all * avail[0] / sum);
    out[1] = std::min(avail[1], all - out[0]);
    out[0] = std::min(avail[0], all - out[1]);
}

TpSlotSplit tp_split_slots(const int64_t avail[2], int n_moe, int n_expert, int top_k, bool mtp, int fixed,
                           const std::vector<float>& weights, int mtp_cap = kDefaultTpMtpCap);

// Shared slot planning helper used by both dry-run memory planning and TpExpertStore::open().
inline bool tp_plan_split(TpSlotSplit& sp, const int64_t avail[2], int n_moe, int n_expert, int top_k, bool mtp,
                          int expert_cache, int diag_tier_vram, const std::vector<float>& weights,
                          uint64_t free_bytes, int vram_reserve_mib, std::string& err, int64_t short_out[2] = nullptr,
                          int mtp_cap = kDefaultTpMtpCap) {
    if (short_out) short_out[0] = short_out[1] = -1;
    if (expert_cache > 0)
        return tp_exact_slots(sp, avail, n_moe, n_expert, mtp, expert_cache, diag_tier_vram, free_bytes,
                              vram_reserve_mib, err);
    sp = tp_split_slots(avail, n_moe, n_expert, top_k, mtp, diag_tier_vram, weights, mtp_cap);
    if (short_out) short_out[0] = sp.short_of[0], short_out[1] = sp.short_of[1];
    return true;
}

// Per-layer pinned RAM slot counts and total padded bytes in homes mode: only off-card experts live in RAM, plus two
// swap spares (one per card so promotions never race across cards) when a layer has experts both on-card and in RAM
// and dynamic promotions are enabled.
template <class LayerVec, class PadFn>
inline uint64_t tp_homes_ram_bytes(const LayerVec& layers, int n_expert, const TpSlotSplit& sp, bool dynamic,
                                   PadFn&& pad_fn,
                                   std::vector<int64_t>* ram_used_out = nullptr,
                                   std::vector<int64_t>* ram_cap_out = nullptr,
                                   std::vector<uint8_t>* has_spare_out = nullptr) {
    const size_t nl = layers.size();
    const size_t n_moe = sp.counts[0].size();
    if (ram_used_out) ram_used_out->assign(nl, 0);
    if (ram_cap_out) ram_cap_out->assign(nl, 0);
    if (has_spare_out) has_spare_out->assign(nl, 0);
    uint64_t total = 0;
    for (size_t l = 0; l < nl; ++l) {
        const int64_t on_card = l < n_moe ? (sp.counts[0][l] + sp.counts[1][l]) : (sp.mtp_n[0] + sp.mtp_n[1]);
        const int64_t off_card = std::max<int64_t>(0, (int64_t) n_expert - on_card);
        const bool spare = dynamic && off_card > 0 && on_card > 0;
        const int64_t cap = off_card + (spare ? 2 : 0);
        if (ram_used_out) (*ram_used_out)[l] = off_card;
        if (ram_cap_out) (*ram_cap_out)[l] = cap;
        if (has_spare_out) (*has_spare_out)[l] = spare ? 1 : 0;
        if (cap > 0) total += pad_fn(layers[l].blob_bytes * (uint64_t) cap);
    }
    return total;
}

// Rounded allocation size for a LentStore chunk matching RamAllocation's 2 MiB padding and (when `slack` is true for
// multi-segment chunks >= 256 MiB) 128 MiB VMM segment alignment + 1 segment of reuse headroom.
inline uint64_t tp_lent_alloc_bytes(uint64_t total, bool slack) {
    if (total == 0) return 0;
    constexpr uint64_t kSegAlign = 128ull << 20;
    constexpr uint64_t kRamPad = 2ull << 20;
    const uint64_t aligned = (slack && total >= (256ull << 20)) ? ((total + kSegAlign + kSegAlign - 1) & ~(kSegAlign - 1)) : total;
    return (aligned + kRamPad - 1) / kRamPad * kRamPad;
}

// Compact a live LentStore chunk once dead space dominates (>= 256 MiB reclaimable and < half live) so partial
// reclaim() leaves a right-sized slab instead of stranding a multi-GiB prefill slab through decode and future lends.
inline bool tp_lent_should_compact(uint64_t live_bytes, uint64_t cap) {
    constexpr uint64_t kMinReclaim = 256ull << 20;
    return live_bytes > 0 && cap > live_bytes && (cap - live_bytes) >= kMinReclaim && live_bytes < cap / 2;
}

// Overflow-safe check that `bytes` plus driver pin-tracking overhead fits within `usable_pin`.
inline bool tp_pin_headroom_fits(uint64_t bytes, uint64_t usable_pin) {
    if (bytes == 0) return true;
    const uint64_t track = core::pin_tracking_bytes(bytes);
    return bytes <= usable_pin && track <= usable_pin - bytes;
}

struct TpLentRankPlan {
    bool want_pin = false;
    bool use_slack = false;
    bool allow_alloc = false;
    uint64_t need_pin = 0;       // bytes that will be newly pinned (includes capacity() when re-pinning an idle chunk)
    uint64_t need_pageable = 0;  // bytes of newly allocated unpinned host RAM
};

// Plans pinning, slack rounding, and pageable headroom across both ranks together before LentStore::reserve() runs.
inline void tp_plan_lent_pair(const uint64_t need[2], const uint64_t reuse_pin_cap[2],
                              const uint64_t reuse_unpin_cap[2], bool guard_ok, uint64_t usable_pin,
                              uint64_t usable_pageable, TpLentRankPlan out[2]) {
    auto add_sat = [](uint64_t a, uint64_t b) { return a > ~uint64_t{0} - b ? ~uint64_t{0} : a + b; };
    auto pin_need = [&](int r, bool slack) -> uint64_t {
        if (need[r] == 0 || reuse_pin_cap[r] > 0) return 0;
        if (reuse_unpin_cap[r] > 0) return reuse_unpin_cap[r];
        return tp_lent_alloc_bytes(need[r], slack);
    };
    auto alloc_need = [&](int r, bool slack) -> uint64_t {
        if (need[r] == 0 || reuse_pin_cap[r] > 0 || reuse_unpin_cap[r] > 0) return 0;
        return tp_lent_alloc_bytes(need[r], slack);
    };
    auto set_rank = [&](int r, bool pin, bool slack, bool allow) {
        out[r].want_pin = pin;
        out[r].use_slack = slack;
        out[r].allow_alloc = allow;
        out[r].need_pin = pin ? pin_need(r, slack) : 0;
        out[r].need_pageable = pin ? 0 : alloc_need(r, slack);
    };
    auto pg_fits = [&](uint64_t b) { return b <= usable_pageable; };

    out[0] = out[1] = TpLentRankPlan{};
    if (guard_ok) {
        for (bool slack : {true, false}) {
            if (tp_pin_headroom_fits(add_sat(pin_need(0, slack), pin_need(1, slack)), usable_pin)) {
                for (int r = 0; r < 2; ++r)
                    set_rank(r, need[r] > 0 && (reuse_pin_cap[r] > 0 || pin_need(r, slack) > 0), slack, true);
                return;
            }
        }
        for (int pr = 0; pr < 2; ++pr) {
            const int orank = 1 - pr;
            if (need[pr] == 0 || reuse_pin_cap[pr] > 0) continue;
            for (bool ps : {true, false}) {
                if (!tp_pin_headroom_fits(pin_need(pr, ps), usable_pin)) continue;
                const uint64_t pr_new = add_sat(alloc_need(pr, ps), core::pin_tracking_bytes(pin_need(pr, ps)));
                const uint64_t oa_s = alloc_need(orank, true), oa_e = alloc_need(orank, false);
                if (pg_fits(add_sat(pr_new, oa_s))) {
                    set_rank(pr, true, ps, true);
                    set_rank(orank, reuse_pin_cap[orank] > 0, true, true);
                    return;
                }
                if (pg_fits(add_sat(pr_new, oa_e))) {
                    set_rank(pr, true, ps, true);
                    set_rank(orank, reuse_pin_cap[orank] > 0, false, true);
                    return;
                }
            }
        }
    }
    const bool s_fit = pg_fits(add_sat(alloc_need(0, true), alloc_need(1, true)));
    const bool e_fit = s_fit || pg_fits(add_sat(alloc_need(0, false), alloc_need(1, false)));
    for (int r = 0; r < 2; ++r) {
        const bool keep_pin = need[r] > 0 && reuse_pin_cap[r] > 0;
        const bool is_reuse = reuse_pin_cap[r] > 0 || reuse_unpin_cap[r] > 0;
        const bool allow = (need[r] == 0) || is_reuse || e_fit;
        set_rank(r, keep_pin, s_fit, allow);
    }
}

// Whether idle pinned LentStore slabs stay warm after reclaim(): only while RAM is healthy and remaining usable
// pinned headroom covers both 4 GiB and the idle slabs themselves (preventing idle slabs from hoarding tight RAM).
inline bool tp_lent_keep_idle_pinned(bool guard_ok, uint64_t usable_pin, uint64_t idle_pinned_bytes) {
    return guard_ok && usable_pin >= std::max<uint64_t>(4ull << 30, idle_pinned_bytes);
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

// Per-card async promotion batch limit in homes mode: starts at max_stage/2 until both cards' DMA rates are
// measured, then scales faster-draining links up to max_stage to match the slower link's batch duration (and lets
// symmetric fast links run full max_stage batches).
inline int tp_homes_async_lim(double my_ms, double peer_ms, int max_stage) {
    if (max_stage <= 1) return std::max(0, max_stage);
    const int half = max_stage / 2;
    if (my_ms <= 0.0 || peer_ms <= 0.0) return half;
    const double ref_ms = std::max(std::max(my_ms, peer_ms) * (double) half, 4.0);
    const double ratio = std::min(ref_ms / my_ms + 1e-9, (double) max_stage);
    return std::clamp((int) ratio, half, max_stage);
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
