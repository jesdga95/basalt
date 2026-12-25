// src/core/expert_tier_ext.cpp - elastic ext_ copy arena: VMM segmentation, partial lending compaction,
// weighted-base rebalancing, plan_ext/replan, and grow.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/exact_slots.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

int64_t ExpertTier::ext_live_total() const {
    if (ext_per_layer_ == 0) return 0;
    if (ext_live_.empty()) return (int64_t) n_layers_ * ext_per_layer_;
    int64_t n = 0;
    for (int64_t v : ext_live_) n += v;
    return n;
}

void ExpertTier::count_ext_live() {
    if (ext_phys_.empty() || ext_per_layer_ == 0) {
        ext_live_.clear();
        return;
    }
    ext_live_.assign((size_t) n_layers_, 0);
    const int64_t mapped = ext_.slots();
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < ext_per_layer_ && ext_phys_[(size_t) ((int64_t) l * ext_per_layer_ + k)] < mapped) ++k;
        ext_live_[(size_t) l] = k;
    }
}

void ExpertTier::keep_hottest_ext(const std::vector<int64_t>& keep_ext) {
    const int64_t nb = base_slots();
    std::vector<int32_t> held, before_e;
    std::vector<uint8_t> hot((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        const int64_t xlo = nb + (int64_t) l * ext_per_layer_, cur = ext_live_n(l);
        const int64_t kept = std::min(keep_ext[(size_t) l], cur);
        held.clear();
        for (int64_t s = xlo; s < xlo + cur; ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        std::stable_sort(held.begin(), held.end(), [&](int32_t a, int32_t b) {
            const int ea = owner_[(size_t) a], eb = owner_[(size_t) b];
            const uint64_t sa = stamp_[base + ea], sb = stamp_[base + eb];
            return sa != sb ? sa > sb : ea < eb;
        });
        before_e.clear();
        before_e.reserve(held.size());
        for (int32_t s : held) before_e.push_back(owner_[(size_t) s]);
        std::fill(hot.begin(), hot.end(), 0);
        auto move_slot = [&](int32_t src, int32_t dst) {
            const int32_t e = owner_[(size_t) src];
            const int32_t old = owner_[(size_t) dst];
            if (old >= 0 && res_[base + old] == dst) res_[base + old] = -1;
            if (const cudaError_t ce = cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(dst)), slot_ptr(src),
                                                       (size_t) blob_bytes_at(l, e), cudaMemcpyDeviceToDevice, copy_stream_);
                ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier ext keep copy: %s", cudaGetErrorString(ce));
                tier_failed_ = true;
            }
            owner_[(size_t) dst] = e;
            res_[base + e] = dst;
            owner_[(size_t) src] = -1;
        };
        if (ext_cap_.empty()) {
            const size_t nh = std::min<size_t>(held.size(), (size_t) kept);
            for (size_t i = 0; i < nh; ++i) hot[(size_t) owner_[(size_t) held[i]]] = 1;
            int64_t d = xlo;
            for (size_t i = 0; i < nh; ++i) {
                const int32_t src = held[i];
                if (src >= xlo && src < xlo + kept) continue;
                while (owner_[(size_t) d] >= 0 && hot[(size_t) owner_[(size_t) d]]) ++d;
                move_slot(src, (int32_t) d);
                ++d;
            }
        } else if (kept > 0) {
            std::vector<uint64_t> kcap;
            std::vector<int64_t> avail;
            for (int64_t s = xlo; s < xlo + kept; ++s) {
                const uint64_t c = slot_cap(l, (int32_t) s);
                auto it = std::lower_bound(kcap.begin(), kcap.end(), c);
                if (it != kcap.end() && *it == c) {
                    ++avail[(size_t) (it - kcap.begin())];
                } else {
                    const size_t pos = (size_t) (it - kcap.begin());
                    kcap.insert(it, c);
                    avail.insert(avail.begin() + (ptrdiff_t) pos, 1);
                }
            }
            std::vector<int32_t> outside_hot;
            for (int32_t src : held) {
                const int e = owner_[(size_t) src];
                const uint64_t sz = blob_bytes_at(l, e);
                size_t pick = kcap.size();
                for (size_t c = 0; c < kcap.size(); ++c) {
                    if (kcap[c] >= sz && avail[c] > 0) { pick = c; break; }
                }
                if (pick == kcap.size()) continue;
                --avail[pick];
                hot[(size_t) e] = 1;
                if (src < xlo || src >= xlo + kept) outside_hot.push_back(src);
            }
            std::stable_sort(outside_hot.begin(), outside_hot.end(), [&](int32_t a, int32_t b) {
                return blob_bytes_at(l, owner_[(size_t) a]) > blob_bytes_at(l, owner_[(size_t) b]);
            });
            auto is_free_kept = [&](int64_t s) {
                const int32_t o = owner_[(size_t) s];
                return o < 0 || !hot[(size_t) o];
            };
            std::vector<int64_t> parent((size_t) kept), q;
            q.reserve((size_t) kept);
            for (int32_t src : outside_hot) {
                const uint64_t sz = blob_bytes_at(l, owner_[(size_t) src]);
                int64_t direct = -1;
                uint64_t direct_cap = ~0ull;
                for (int64_t i = 0; i < kept; ++i) {
                    if (!is_free_kept(xlo + i)) continue;
                    const uint64_t c = slot_cap(l, (int32_t) (xlo + i));
                    if (c >= sz && c < direct_cap) { direct = i; direct_cap = c; }
                }
                if (direct >= 0) { move_slot(src, (int32_t) (xlo + direct)); continue; }
                std::fill(parent.begin(), parent.end(), -2);
                q.clear();
                for (int64_t i = 0; i < kept; ++i) {
                    if (slot_cap(l, (int32_t) (xlo + i)) >= sz) { parent[(size_t) i] = -1; q.push_back(i); }
                }
                int64_t sink = -1;
                for (size_t head = 0; head < q.size() && sink < 0; ++head) {
                    const int64_t u = q[head];
                    const int32_t eu = owner_[(size_t) (xlo + u)];
                    const uint64_t sz_u = blob_bytes_at(l, eu);
                    for (int64_t v = 0; v < kept; ++v) {
                        if (parent[(size_t) v] != -2 || slot_cap(l, (int32_t) (xlo + v)) < sz_u) continue;
                        parent[(size_t) v] = u;
                        if (is_free_kept(xlo + v)) { sink = v; break; }
                        q.push_back(v);
                    }
                }
                if (sink >= 0) {
                    int64_t cur_i = sink;
                    while (parent[(size_t) cur_i] >= 0) {
                        const int64_t prev = parent[(size_t) cur_i];
                        move_slot((int32_t) (xlo + prev), (int32_t) (xlo + cur_i));
                        cur_i = prev;
                    }
                    move_slot(src, (int32_t) (xlo + cur_i));
                }
            }
        }
        if (recall_.empty()) recall_.resize((size_t) n_layers_);
        std::vector<int32_t>& r = recall_[(size_t) l];
        for (int32_t e : before_e)
            if (e >= 0 && !hot[(size_t) e] && std::find(r.begin(), r.end(), e) == r.end()) r.push_back(e);
        std::stable_sort(r.begin(), r.end(), [&](int32_t a, int32_t b) { return stamp_[base + a] > stamp_[base + b]; });
        for (int64_t s = xlo + kept; s < xlo + cur; ++s) {
            const int32_t o = owner_[(size_t) s];
            if (o >= 0 && res_[base + o] == (int32_t) s) res_[base + o] = -1;
            owner_[(size_t) s] = -1;
        }
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier ext keep sync: %s", cudaGetErrorString(ce));
        tier_failed_ = true;
    }
}

// The start's one plan of the slots beside the base arena: read once, after everything else the start allocates, then
// held for good (a prompt's shrink and grow open the same size again). An exact --expert-cache the card cannot hold
// stops the start.
bool ExpertTier::rebalance_weighted_base(uint64_t& free_b, uint64_t room, std::string& err) {
    if (homes_.main != 0 || s_.layer_weights.empty() || ext_n_ <= 0 || per_layer_ <= 0) return true;
    const int64_t new_cap = std::max<int64_t>(per_layer_, n_expert_ - ext_n_);
    bool overflow = false;
    for (int l = 0; l < n_layers_; ++l)
        if (base_n(l) > new_cap) { overflow = true; break; }
    if (!overflow) return true;
    // Moving slots to smaller experts can free room for a larger extension. Rebalance once more if it
    // would overfill a layer, then cap it. Only the final layout needs its experts copied back.
    settle();
    std::fill(res_.begin(), res_.end(), -1);
    for (int pass = 0; pass < 2; ++pass) {
        base_layer_cap_ = std::max<int64_t>(per_layer_, n_expert_ - ext_n_);
        if (!resize_weighted_base(free_b, room, err)) return false;
        if (ext_n_ <= n_expert_ - base_layer_cap_) break;
    }
    ext_n_ = std::min<int64_t>(ext_n_, n_expert_ - base_layer_cap_);
    if (recalled() ? restore(true) : seed_copies(per_layer_, /*base_shares=*/true)) return true;
    err = s_.name + ": failed to refill balanced VRAM expert tier";
    return false;
}

bool ExpertTier::resize_weighted_base(uint64_t& free_b, uint64_t room, std::string& err) {
    owner_.clear();
    busy_.clear();
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    cache_.close();
    if (!reopen_base(per_layer_, err)) return false;
    uint64_t total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const int64_t uniform_ext = core::policy::grow_slots(free_b, room, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
    const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
    const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
    ext_n_ = any_per_expert() ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, room, free_floor_, max_ext)) : uniform_ext;
    return true;
}

bool ExpertTier::plan_ext(std::string& err) {
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const bool no_ext_source = homes_.main > 0 && cover_ == 0 && !direct_vram_ssd_ && exact_per_layer_ <= 0;
    // a lead-copies tier holds every expert its copy slots can take in the base slots (its RAM holds no more), so extra slots
    // beside the prompt workspaces could not be filled; an exact --expert-cache still opens them to honour the count
    const bool no_ext_filler = lead_on_ && exact_per_layer_ <= 0;
    if (per_layer_ >= n_expert_ || !cache_.valid() || no_ext_source || no_ext_filler) {
        ext_n_ = 0;
    } else {
        const int64_t uniform_ext = core::policy::grow_slots(free_b, reserve_ + modules_, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        ext_n_ = any_per_expert()
            ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, reserve_ + modules_, free_floor_, max_ext))
            : uniform_ext;
        if (!rebalance_weighted_base(free_b, reserve_ + modules_, err)) return false;
    }
    if (!core::policy::holds_exact(exact_per_layer_, per_layer_, ext_n_)) {
        err = core::exact_slots_refusal(s_.expert_cache, per_layer_ + ext_n_, " per layer", free_b,
                                        s_.vram_reserve_mib);
        return false;
    }
    grow_start();
    if (!grow_finish()) { err = s_.name + ": failed to grow the VRAM expert tier"; return false; }
    return true;
}

// An explicit new --vram-reserve-mib: the one place the size is planned again after the start.
bool ExpertTier::replan(int64_t mib, std::string& err) {
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    set_free_floor(mib);
    lend_all();
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    base_layer_cap_ = 0;
    if (lent_per_layer_ > 0) {
        const int64_t n = (homes_.main == 0 && any_per_expert())
            ? fit_tiered_slots(free_b, reserve_, free_floor_, lent_per_layer_)
            : core::policy::reclaim_slots(free_b, reserve_, free_floor_, one_each_, lent_per_layer_);
        if (n >= 1 && !reopen_base(n, err)) return false;   // nothing fits above the new reserve: the slots stay lent
        if (n >= 1) planned_per_layer_ = n;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
    }
    const bool no_ext_source = homes_.main > 0 && cover_ == 0 && !direct_vram_ssd_ && exact_per_layer_ <= 0;
    const bool no_ext_filler = lead_on_ && exact_per_layer_ <= 0;   // as in plan_ext
    if (per_layer_ >= n_expert_ || !cache_.valid() || no_ext_source || no_ext_filler) {
        ext_n_ = 0;
    } else {
        const uint64_t room = reserve_ + (token_ > 0 ? 0 : modules_);
        const int64_t uniform_ext = core::policy::grow_slots(free_b, room, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        ext_n_ = any_per_expert() ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, room, free_floor_, max_ext)) : uniform_ext;
        if (!rebalance_weighted_base(free_b, room, err)) return false;
    }
    grow_start();
    if (!grow_finish()) { err = s_.name + ": failed to grow the VRAM expert tier"; return false; }
    open_fetch_scratch(/*after_reclaim=*/token_ > 0);
    open_promo_stage();
    return true;
}

void ExpertTier::grow_start() {
    if (ext_n_ < 1 || per_layer_ >= n_expert_ || !cache_.valid() ||
        cache_.mapped_bytes() < cache_.full_mapped_bytes() || !base_ready()) return;
    if (ext_per_layer_ > 0) {
        const bool can_widen = ext_per_layer_ < ext_n_ && fit_ext_slots(ext_n_) > ext_per_layer_;
        if (!can_widen) {
            if (ext_partial_lend() && ext_.mapped_bytes() < ext_.full_mapped_bytes()) {
                uint64_t free_b = 0, total_b = 0;
                std::string why;
                if (core::device_memory(-1, free_b, total_b, why)) {
                    const int64_t mapped = ext_.mapped_bytes(), lent = ext_.full_mapped_bytes() - mapped;
                    const int64_t prev_slots = ext_.slots();
                    const bool all = free_b >= free_floor_ + (uint64_t) lent;
                    const uint64_t keep = std::max(free_floor_, reserve_);
                    const int64_t room = all ? lent : (free_b > keep ? (int64_t) (free_b - keep) : 0);
                    std::string e;
                    (void) ext_.grow(all ? INT64_MAX : mapped + room, e);
                    count_ext_live();
                    const int64_t now_mapped = ext_.mapped_bytes();
                    const int64_t full_slots = (int64_t) n_layers_ * ext_per_layer_;
                    const int64_t live_slots = ext_.slots();
                    if (now_mapped > mapped) {
                        basalt::log::info(s_.area.c_str(),
                                          "VRAM expert tier regrew %lld of %lld extension slots (%.2f / %.2f GiB mapped)",
                                          (long long) live_slots, (long long) full_slots,
                                          (double) now_mapped / (1024.0 * 1024.0 * 1024.0),
                                          (double) ext_.full_mapped_bytes() / (1024.0 * 1024.0 * 1024.0));
                    } else if (now_mapped < ext_.full_mapped_bytes()) {
                        basalt::log::warn(s_.area.c_str(),
                                          "VRAM expert tier kept %lld of %lld extension slots after regrow (%lld MiB free, floor %lld MiB%s%s)",
                                          (long long) live_slots, (long long) full_slots,
                                          (long long) (free_b >> 20), (long long) (keep >> 20),
                                          e.empty() ? "" : ": ", e.c_str());
                    }
                    bool tail_zeroed = false;
                    if (now_mapped > mapped && ext_.slots() > 0) {
                        uint8_t* p0 = ext_.device_slot(0);
                        const int64_t zero_from = prev_slots > 0 ? mapped : 0;
                        if (p0 && cudaMemsetAsync(p0 + zero_from, 0, (size_t) (now_mapped - zero_from), copy_stream_) != cudaSuccess)
                            bulk_submit_failed_ = true;
                        tail_zeroed = (p0 != nullptr);
                    }
                    if (direct_vram_ssd_) seed_direct_ext();
                    else if (recalled()) restore_enqueue(true);
                    if (tail_zeroed && bulk_pending_.empty() && d2d_pending_.empty() &&
                        cudaStreamSynchronize(copy_stream_) != cudaSuccess)
                        bulk_submit_failed_ = true;
                }
            } else if (ext_partial_lend() && recalled()) {
                if (direct_vram_ssd_) seed_direct_ext();
                else restore_enqueue(true);
            }
            return;
        }
    }
    const int64_t n = fit_ext_slots(ext_n_);
    if (keeping_for_prompt() && ext_.full_slots() != n * n_layers_) shrink_ext(0);   // a new stride needs a new arena
    if (n <= ext_per_layer_) return;
    if (ext_per_layer_ > 0) shrink_ext(0);
    const int64_t ne = (int64_t) n_layers_ * n;
    std::vector<uint64_t> caps;
    bool any_tiered = false;
    if (any_per_expert()) {
        caps.resize((size_t) ne);
        std::vector<SlotClass> cls;
        struct SlotTag { uint64_t cap; int64_t j, m; };
        for (int l = 0; l < n_layers_; ++l) {
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            plan_ext_classes(l, n, cls);
            if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
            std::vector<SlotTag> tags;
            tags.reserve((size_t) n);
            for (const SlotClass& sc : cls)
                for (int64_t j = 0; j < sc.count; ++j) tags.push_back({sc.cap, j, sc.count});
            std::sort(tags.begin(), tags.end(), [](const SlotTag& a, const SlotTag& b) {
                const int64_t lhs = a.j * b.m, rhs = b.j * a.m;
                return lhs != rhs ? lhs < rhs : a.cap > b.cap;
            });
            for (int64_t k = 0; k < n; ++k) caps[(size_t) ((int64_t) l * n + k)] = tags[(size_t) k].cap;
        }
    }
    const bool direct_keep = direct_vram_ssd_ && s_.keep_direct;
    const bool seg = !direct_keep && s_.lend_segment > 0 && core::vmm::supported();
    std::vector<int64_t> slot_bytes;
    slot_bytes.reserve((size_t) ne);
    ext_phys_.clear();
    ext_live_.clear();
    if (seg) {
        ext_phys_.resize((size_t) ne);
        int64_t idx = 0;
        for (int64_t k = 0; k < n; ++k) {
            for (int l = 0; l < n_layers_; ++l) {
                const int64_t es = (int64_t) l * n + k;
                ext_phys_[(size_t) es] = (int32_t) idx++;
                slot_bytes.push_back((int64_t) (any_tiered ? caps[(size_t) es] : s_.layers[(size_t) l].blob_bytes));
            }
        }
    } else {
        for (int l = 0; l < n_layers_; ++l)
            for (int64_t k = 0; k < n; ++k) {
                const int64_t es = (int64_t) l * n + k;
                slot_bytes.push_back((int64_t) (any_tiered ? caps[(size_t) es] : s_.layers[(size_t) l].blob_bytes));
            }
    }
    const int64_t ext_seg = seg ? std::min<int64_t>((int64_t) s_.lend_segment, 64ll << 20) : 0;
    ext_.set_segment_bytes(ext_seg);
    std::string err;
    const bool opened = direct_keep ? open_extension(slot_bytes, err)
                                    : ext_.open_sized(slot_bytes, n_layers_, n_expert_, err, copy_stream_);
    if (!opened) {
        ext_phys_.clear();
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier cannot take back its %lld slots per layer beside the prompt workspaces: %s",
                          (long long) n, err.c_str());
        return;
    }
    ext_zero_pending_ = true;
    ext_per_layer_ = n;
    if (seg) count_ext_live();
    ext_cap_ = any_tiered ? std::move(caps) : std::vector<uint64_t>{};
    owner_.resize((size_t) slot_total(), -1);
    busy_.resize((size_t) slot_total(), 0);
    basalt::log::info(s_.area.c_str(), "VRAM expert tier %lld of %d experts per layer (%lld beside the prompt workspaces)",
                 (long long) (per_layer_ + n), n_expert_, (long long) per_layer_);
    if (direct_vram_ssd_) seed_direct_ext();
    else if (recalled()) restore_enqueue(true);   // what a shrink or lend took off the card goes back first
    else seed_copies_enqueue(n, /*base_shares=*/false);
}

bool ExpertTier::grow_finish() { return finish_bulk(); }

void ExpertTier::grow() {
    grow_start();
    grow_finish();
}


}  // namespace basalt::core
