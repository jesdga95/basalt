// src/core/expert_tier_promote.cpp - victim selection (by heat, discrete uses, or recency) and promotions for ExpertTier.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::core {

int32_t ExpertTier::oldest_slot(int layer, bool homes_too, uint64_t& best, uint64_t need_bytes) const {
    int32_t slot = -1;
    best = ~0ull;
    float best_heat = 0.0f;
    uint16_t best_looks = 0;
    uint64_t best_cap = ~0ull;
    bool best_empty = false;
    const size_t base = (size_t) layer * n_expert_;
    const bool by_heat = !heat_.empty();
    const bool by_looks = !looks_.empty();
    auto scan = [&](int64_t lo, int64_t n) {
        for (int64_t s = lo; s < lo + n; ++s) {
            if (busy_[(size_t) s]) continue;
            const uint64_t cap = slot_cap(layer, (int32_t) s);
            if (need_bytes > 0 && cap < need_bytes) continue;
            const int32_t o = owner_[(size_t) s];
            const bool empty = o < 0;
            const uint64_t st = empty ? 0 : stamp_[base + o];
            if (by_heat) {   // by continuous heat: empty first (tightest fit), and experts used in this lookup stay
                if (!empty && st == tick_) continue;
                const float h = empty ? 0.0f : heat_[base + o];
                bool take = false;
                if (slot < 0) take = true;
                else if (empty != best_empty) take = empty;
                else if (empty) take = cap < best_cap;
                else if (h != best_heat) take = h < best_heat;
                else if (h == 0.0f && cap != best_cap) take = cap < best_cap;
                else if (st != best) take = st < best;
                else take = cap < best_cap;
                if (take) {
                    best = st;
                    best_heat = h;
                    best_cap = cap;
                    best_empty = empty;
                    slot = (int32_t) s;
                }
                continue;
            }
            if (by_looks) {   // by use: an empty slot first (tightest fit), and an expert this very lookup uses stays
                if (!empty && st == tick_) continue;
                const uint16_t lk = empty ? 0 : looks_[base + o];
                bool take = false;
                if (slot < 0) take = true;
                else if (empty != best_empty) take = empty;
                else if (empty) take = cap < best_cap;
                else if (lk != best_looks) take = lk < best_looks;
                else if (lk == 0 && cap != best_cap) take = cap < best_cap;
                else if (st != best) take = st < best;
                else take = cap < best_cap;
                if (take) {
                    best = st;
                    best_looks = lk;
                    best_cap = cap;
                    best_empty = empty;
                    slot = (int32_t) s;
                }
                continue;
            }
            bool take = false;
            if (slot < 0) take = true;
            else if (empty != best_empty) take = empty;
            else if (empty) take = cap < best_cap;
            else if (st != best) take = st < best;
            else take = cap < best_cap;
            if (take) {
                best = st;
                best_cap = cap;
                best_empty = empty;
                slot = (int32_t) s;
            }
        }
    };
    if (homes_.main == 0 || (homes_too && (spare_[(size_t) layer] >= 0 || direct_vram_ssd_)))
        scan(base_lo_[(size_t) layer], live_n(layer));
    if (ext_per_layer_) scan(base_slots() + (int64_t) layer * ext_per_layer_, ext_per_layer_);
    if (slot < 0 && (by_heat || by_looks)) best = tick_;
    return slot;
}

void ExpertTier::promote(int layer, const Lookup& lk) {
    if (s_.diag_tier_frozen) return;
    const size_t base = (size_t) layer * n_expert_;
    if (!heat_.empty()) {
        int order[kMaxK];
        int n_ord = 0;
        for (int i = 0; i < lk.k; ++i) {
            if (lk.dev[i] || lk.fetched[i] || lk.dropped[i] || !pinned(layer, lk.experts[i]) || !cuda_pinned(layer)) continue;
            if (reads_.is_open() && s_.admit_uses == 0 ? !core::policy::count_use(uses_[base + lk.experts[i]]) : !lk.again[i]) continue;
            order[n_ord++] = i;
        }
        if (n_ord > 1) {
            // Admit the hottest misses first so they claim the coldest victims before lukewarm misses in the same window.
            std::stable_sort(order, order + n_ord, [&](int a, int b) {
                return heat_[base + lk.experts[a]] > heat_[base + lk.experts[b]];
            });
        }
        for (int idx = 0; idx < n_ord; ++idx) {
            const int i = order[idx];
            if (move_to_peer(layer, lk.experts[i], lk.host[i])) continue;
            uint64_t best = 0;
            const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
            const int32_t vs = oldest_slot(layer, /*homes_too=*/true, best, need);
            if (vs < 0 || best == tick_) continue;
            const int32_t vo = owner_[(size_t) vs];
            const float lv = vo >= 0 ? heat_[base + vo] : 0.0f;
            // Only protect warm slots (lv > 0): empty or untouched post-forget_use() slots warm immediately.
            if (lv > 0.0f && !core::policy::heat_admits(heat_[base + lk.experts[i]], lv, s_.admit_ratio, s_.admit_floor))
                continue;
            claim(layer, lk.experts[i], lk.host[i], copy_stream_, /*homes_too=*/true, /*whole=*/false, /*later=*/true);
        }
        return;
    }
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.fetched[i] || lk.dropped[i] || !pinned(layer, lk.experts[i]) || !cuda_pinned(layer)) continue;   // pinned sources only
        promote_pinned(layer, lk, i);
    }
}

void ExpertTier::promote_pinned(int layer, const Lookup& lk, int i) {
    const size_t base = (size_t) layer * n_expert_;
    // with the RAM tier caching the file, the experts the CPU keeps computing; else a repeat miss
    if (reads_.is_open() && s_.admit_uses == 0 ? !core::policy::count_use(uses_[base + lk.experts[i]]) : !lk.again[i]) return;
    if (move_to_peer(layer, lk.experts[i], lk.host[i])) return;
    if (!heat_.empty()) {
        uint64_t best = 0;
        const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
        const int32_t vs = oldest_slot(layer, /*homes_too=*/true, best, need);
        if (vs < 0 || best == tick_) return;
        const int32_t vo = owner_[(size_t) vs];
        const float lv = vo >= 0 ? heat_[base + vo] : 0.0f;
        if (lv > 0.0f && !core::policy::heat_admits(heat_[base + lk.experts[i]], lv, s_.admit_ratio, s_.admit_floor))
            return;
    } else if (s_.admit_margin > 0 && !looks_.empty()) {   // only an expert looked up enough more than its main-card victim
        uint64_t best = 0;
        const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
        const int32_t vs = oldest_slot(layer, /*homes_too=*/true, best, need);
        if (vs < 0 || best == tick_) return;
        const int32_t vo = owner_[(size_t) vs];
        const int lv = vo >= 0 ? looks_[base + vo] : 0;
        if ((int) looks_[base + lk.experts[i]] < lv + s_.admit_margin) return;
    }
    claim(layer, lk.experts[i], lk.host[i], copy_stream_, /*homes_too=*/true, /*whole=*/false, /*later=*/true);
}

}  // namespace basalt::core
