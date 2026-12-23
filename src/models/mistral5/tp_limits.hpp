// Shared budget checks for the tensor planner and the live expert store.
#pragma once

#include "basalt/core/exact_slots.hpp"
#include "basalt/core/ram_load.hpp"

namespace basalt::models::mistral5 {

struct TpSlotSplit {
    std::vector<int64_t> counts[2];
    int64_t mtp_n[2] = {0, 0};
    int64_t short_of[2] = {-1, -1};
};

// Free VRAM staging slots reserved at the head of cache[r] per card for deferred-publication async promotions.
constexpr int kAsyncStageSlots = 8;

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

TpSlotSplit tp_split_slots(const int64_t avail[2], int n_moe, int n_expert, int top_k, bool mtp, int fixed,
                           const std::vector<float>& weights);

// Shared slot planning helper used by both dry-run memory planning and TpExpertStore::open().
inline bool tp_plan_split(TpSlotSplit& sp, const int64_t avail[2], int n_moe, int n_expert, int top_k, bool mtp,
                          int expert_cache, int diag_tier_vram, const std::vector<float>& weights,
                          uint64_t free_bytes, int vram_reserve_mib, std::string& err, int64_t short_out[2] = nullptr) {
    if (short_out) short_out[0] = short_out[1] = -1;
    if (expert_cache > 0)
        return tp_exact_slots(sp, avail, n_moe, n_expert, mtp, expert_cache, diag_tier_vram, free_bytes,
                              vram_reserve_mib, err);
    sp = tp_split_slots(avail, n_moe, n_expert, top_k, mtp, diag_tier_vram, weights);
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

}  // namespace basalt::models::mistral5
