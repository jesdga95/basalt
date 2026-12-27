// src/core/expert_tier_plan.cpp - the routed-expert tiers' sizing: the base and extra slots, what a prompt borrows and
// gives back, and the regrowth.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/exact_slots.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

void ExpertTier::recall(int layer, int64_t lo, int64_t n) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    std::vector<int32_t>& r = recall_[(size_t) layer];
    for (int64_t s = lo; s < lo + n; ++s) {
        const int32_t o = owner_[(size_t) s];
        if (o >= 0 && std::find(r.begin(), r.end(), o) == r.end()) r.push_back(o);
    }
    const size_t base = (size_t) layer * n_expert_;
    std::stable_sort(r.begin(), r.end(), [&](int32_t a, int32_t b) {
        return core::policy::copy_first(ram_homed(layer, a), stamp_[base + a], ram_homed(layer, b), stamp_[base + b]);
    });
}

bool ExpertTier::recalled() const {
    for (const auto& r : recall_)
        if (!r.empty()) return true;
    return false;
}

bool ExpertTier::bulk_place(int layer, int e, uint64_t stamp) {
    if (bulk_submit_failed_ || !pinned(layer, e)) return false;
    const uint64_t bytes = blob_bytes_at(layer, e);
    const uint64_t at = stamp ? stamp : ++tick_;
    uint64_t best = ~0ull;
    const int32_t slot = oldest_slot(layer, /*homes_too=*/false, best, bytes);
    if (slot < 0 || owner_[(size_t) slot] >= 0) return false;
    bulk_pending_.push_back({layer, e, slot});
    owner_[(size_t) slot] = e;
    busy_[(size_t) slot] = 1;
    stamp_[(size_t) layer * n_expert_ + e] = at;
    uint8_t* dst = const_cast<uint8_t*>(slot_ptr(slot));
    if (const cudaError_t ce = cudaMemcpyAsync(dst, blob_of(layer, e), bytes, cudaMemcpyHostToDevice, copy_stream_);
        ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier bulk copy: %s", cudaGetErrorString(ce));
        bulk_submit_failed_ = true;
        return false;
    }
    return true;
}

bool ExpertTier::base_ready() {
    if (base_zero_pending_) {
        if (const cudaError_t ce = cudaDeviceSynchronize(); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier base zero sync: %s", cudaGetErrorString(ce));
            tier_failed_ = true;
        }
        base_zero_pending_ = false;
    }
    return !tier_failed_;
}

bool ExpertTier::place_with_reloc(int layer, int e, bool allow_base, uint64_t stamp) {
    if (bulk_place(layer, e, stamp)) return true;
    if ((base_cap_.empty() && ext_cap_.empty()) || bulk_submit_failed_ || !pinned(layer, e)) return false;
    const uint64_t need = blob_bytes_at(layer, e);
    const int64_t nb = base_slots();
    std::vector<int32_t> slots;
    if (allow_base) {
        const int64_t lo = base_lo_[(size_t) layer], n = live_n(layer);
        for (int64_t s = lo; s < lo + n; ++s)
            if (!busy_[(size_t) s]) slots.push_back((int32_t) s);
    }
    if (ext_per_layer_ > 0) {
        const int64_t xlo = nb + ext_lo(layer);
        for (int64_t s = xlo; s < xlo + ext_live_n(layer); ++s)
            if (!busy_[(size_t) s]) slots.push_back((int32_t) s);
    }
    bool any_empty = false;
    for (int32_t s : slots)
        if (owner_[(size_t) s] < 0) { any_empty = true; break; }
    if (!any_empty) return false;
    // Order by capacity ascending so BFS picks the tightest-fitting empty sink first (Hall's theorem on 1D capacities).
    std::sort(slots.begin(), slots.end(), [&](int32_t a, int32_t b) {
        const uint64_t ca = slot_cap(layer, a), cb = slot_cap(layer, b);
        return ca != cb ? ca < cb : a < b;
    });
    const size_t ns = slots.size();
    std::vector<int> parent(ns, -2);
    std::vector<size_t> q;
    q.reserve(ns);
    for (size_t i = 0; i < ns; ++i) {
        if (owner_[(size_t) slots[i]] >= 0 && slot_cap(layer, slots[i]) >= need) {
            parent[i] = -1;
            q.push_back(i);
        }
    }
    int sink = -1;
    for (size_t head = 0; head < q.size() && sink < 0; ++head) {
        const size_t u = q[head];
        const int32_t eu = owner_[(size_t) slots[u]];
        const uint64_t sz_u = blob_bytes_at(layer, eu);
        for (size_t v = 0; v < ns; ++v) {
            if (parent[v] != -2 || slot_cap(layer, slots[v]) < sz_u) continue;
            parent[v] = (int) u;
            if (owner_[(size_t) slots[v]] < 0) {
                sink = (int) v;
                break;
            }
            q.push_back(v);
        }
    }
    if (sink < 0) return false;
    int cur = sink;
    while (parent[(size_t) cur] >= 0) {
        const int prev = parent[(size_t) cur];
        const int32_t ps = slots[(size_t) prev], cs = slots[(size_t) cur];
        const int32_t eu = owner_[(size_t) ps];
        const uint64_t sz_u = blob_bytes_at(layer, eu);
        if (const cudaError_t ce = cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(cs)), slot_ptr(ps), (size_t) sz_u,
                                                   cudaMemcpyDeviceToDevice, copy_stream_);
            ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier relocate copy: %s", cudaGetErrorString(ce));
            bulk_submit_failed_ = true;
            return false;
        }
        owner_[(size_t) cs] = eu;
        owner_[(size_t) ps] = -1;
        busy_[(size_t) cs] = 1;
        busy_[(size_t) ps] = 1;
        d2d_pending_.push_back({layer, eu, ps, cs});
        cur = prev;
    }
    const int32_t dst_slot = slots[(size_t) cur];
    const uint64_t at = stamp ? stamp : ++tick_;
    bulk_pending_.push_back({layer, e, dst_slot});
    owner_[(size_t) dst_slot] = e;
    busy_[(size_t) dst_slot] = 1;
    stamp_[(size_t) layer * n_expert_ + e] = at;
    if (const cudaError_t ce = cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(dst_slot)), blob_of(layer, e),
                                               (size_t) need, cudaMemcpyHostToDevice, copy_stream_);
        ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier bulk copy: %s", cudaGetErrorString(ce));
        bulk_submit_failed_ = true;
        return false;
    }
    return true;
}

bool ExpertTier::finish_bulk() {
    if (bulk_late_) std::fill(bulk_src_.begin(), bulk_src_.end(), 0), bulk_late_ = false;
    const bool base_ok = base_ready();
    if (bulk_pending_.empty() && d2d_pending_.empty() && !ext_zero_pending_ && !ext_loan_zero_pending_) return base_ok;
    const cudaError_t ce = cudaStreamSynchronize(copy_stream_);
    if (ce != cudaSuccess)
        basalt::log::error(s_.area.c_str(), "tier restore sync: %s", cudaGetErrorString(ce));
    const bool ok = base_ok && !bulk_submit_failed_ && ce == cudaSuccess;
    if (ok) {
        for (const D2dPending& d : d2d_pending_) {
            res_[(size_t) d.layer * n_expert_ + d.expert] = d.dst_slot;
            busy_[(size_t) d.dst_slot] = 0;
        }
        for (const BulkPending& b : bulk_pending_) {
            res_[(size_t) b.layer * n_expert_ + b.expert] = b.slot;
            busy_[(size_t) b.slot] = 0;
        }
    } else {
        // A submitted copy need not have landed. Keep the host source and recall entry, and retire the reservation.
        const int64_t nb = base_slots();
        auto zero_slot = [&](int layer, int32_t s) {
            if (!ext_zero_pending_ || s < nb) {
                if (const cudaError_t zero = cudaMemsetAsync(const_cast<uint8_t*>(slot_ptr(s)), 0,
                        (size_t) slot_cap(layer, s), copy_stream_); zero != cudaSuccess) {
                    basalt::log::error(s_.area.c_str(), "tier restore rollback zero: %s", cudaGetErrorString(zero));
                    tier_failed_ = true;
                }
            }
        };
        for (const D2dPending& d : d2d_pending_) {
            if (res_[(size_t) d.layer * n_expert_ + d.expert] == d.src_slot)
                res_[(size_t) d.layer * n_expert_ + d.expert] = -1;
            if (recall_.empty()) recall_.resize((size_t) n_layers_);
            auto& r = recall_[(size_t) d.layer];
            if (std::find(r.begin(), r.end(), d.expert) == r.end()) r.push_back(d.expert);
            if (owner_[(size_t) d.dst_slot] == d.expert) owner_[(size_t) d.dst_slot] = -1;
            busy_[(size_t) d.dst_slot] = 0;
            busy_[(size_t) d.src_slot] = 0;
            zero_slot(d.layer, d.dst_slot);
        }
        for (const BulkPending& b : bulk_pending_) {
            recall(b.layer, b.slot, 1);
            owner_[(size_t) b.slot] = -1;
            busy_[(size_t) b.slot] = 0;
            zero_slot(b.layer, b.slot);
        }
        if (const cudaError_t drain = cudaStreamSynchronize(copy_stream_); drain != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier restore rollback sync: %s", cudaGetErrorString(drain));
            tier_failed_ = true;
        }
        if (ext_zero_pending_) {   // its zeroing was part of the failed batch; a later grow opens it again
            ++backing_epoch_;
            ext_.close();
            direct_phys_.clear();
            ext_cap_.clear();
            ext_lo_.clear();
            ext_phys_.clear();
            ext_live_.clear();
            ext_lent_bytes_ = 0;
            ext_per_layer_ = 0;
            owner_.resize((size_t) nb);
            busy_.resize((size_t) nb);
        } else if (ext_loan_zero_pending_) {
            tier_failed_ = true;
        }
    }
    d2d_pending_.clear();
    bulk_pending_.clear();
    bulk_submit_failed_ = false;
    ext_zero_pending_ = false;
    ext_loan_zero_pending_ = false;
    return ok;
}

void ExpertTier::restore_enqueue(bool ranked_too) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    if (!base_ready()) return;   // cache_ may have been zeroed on stream 0, off copy_stream_
    const int64_t nb = base_slots();
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t lo = base_lo_[(size_t) l], xlo = nb + ext_lo(l), xn = ext_live_n(l);
        int64_t empty = 0;
        for (int64_t s = lo; s < lo + live_n(l); ++s) empty += owner_[(size_t) s] < 0;
        for (int64_t s = xlo; s < xlo + xn; ++s) empty += owner_[(size_t) s] < 0;
        // A lead-copies tier places in routing order and stamps the hottest newest, so a lend or partial take-back
        // before any decode keeps and brings back the hottest first. Other tiers keep ascending placement ticks.
        const uint64_t top = lead_on_ ? tick_ + (uint64_t) std::max<int64_t>(empty, 0) : 0;
        if (lead_on_) tick_ = top;
        int64_t put = 0;
        const auto held = [&](int e) {   // resident, or claimed and not landed yet
            if (res_[(size_t) l * n_expert_ + e] >= 0) return true;
            for (int64_t s = lo; s < lo + live_n(l); ++s)
                if (owner_[(size_t) s] == e) return true;
            for (int64_t s = xlo; s < xlo + xn; ++s)
                if (owner_[(size_t) s] == e) return true;
            return false;
        };
        const auto place = [&](int e) {
            if (!pinned(l, e) || held(e)) return true;
            if (!bulk_place(l, e, lead_on_ ? core::policy::seed_stamp(top, put) : 0)) return false;
            if (lead_on_) ++put;
            --empty;
            return true;
        };
        std::vector<int32_t>& r = recall_[(size_t) l];
        if (base_cap_.empty() && ext_cap_.empty()) {
            size_t used = 0;
            for (; used < r.size() && empty > 0; ++used)
                if (!place(r[used])) break;
            r.erase(r.begin(), r.begin() + (ptrdiff_t) used);
            for (int k = 0; ranked_too && k < n_expert_ && empty > 0; ++k)
                if (!place(ranked(l, k))) break;
        } else {
            // Multi-class slots: sort missing candidates largest-first and relocate smaller resident copies via BFS
            // augmenting paths (copy slots only; main-homed slots are never touched) so oversized kept slots never
            // strand larger experts on CPU.
            const bool allow_base = homes_.main == 0;
            std::vector<int32_t> rec_cands, keep_rem;
            for (int32_t e : r) {
                if (!pinned(l, e) || held(e)) continue;
                if ((int64_t) rec_cands.size() < empty) rec_cands.push_back(e);
                else keep_rem.push_back(e);
            }
            std::stable_sort(rec_cands.begin(), rec_cands.end(), [&](int32_t a, int32_t b) {
                return blob_bytes_at(l, a) > blob_bytes_at(l, b);
            });
            for (int32_t e : rec_cands) {
                if (empty > 0 && place_with_reloc(l, e, allow_base)) --empty;
                else keep_rem.push_back(e);
            }
            const size_t base = (size_t) l * n_expert_;
            std::stable_sort(keep_rem.begin(), keep_rem.end(), [&](int32_t a, int32_t b) {
                return core::policy::copy_first(ram_homed(l, a), stamp_[base + a], ram_homed(l, b), stamp_[base + b]);
            });
            r = std::move(keep_rem);
            if (ranked_too && empty > 0) {
                std::vector<int32_t> rk_cands;
                rk_cands.reserve((size_t) std::min<int64_t>(empty, n_expert_));
                for (int k = 0; k < n_expert_ && (int64_t) rk_cands.size() < empty; ++k) {
                    const int e = ranked(l, k);
                    if (pinned(l, e) && !held(e)) rk_cands.push_back(e);
                }
                std::stable_sort(rk_cands.begin(), rk_cands.end(), [&](int32_t a, int32_t b) {
                    return blob_bytes_at(l, a) > blob_bytes_at(l, b);
                });
                for (int32_t e : rk_cands)
                    if (empty > 0 && place_with_reloc(l, e, allow_base)) --empty;
                for (int k = 0; k < n_expert_ && empty > 0; ++k) {
                    const int e = ranked(l, k);
                    if (pinned(l, e) && !held(e) && place_with_reloc(l, e, allow_base)) --empty;
                }
            }
        }
    }
}

bool ExpertTier::restore(bool ranked_too) {
    const auto lab_empty = [&] {   // lab: how many of the card's slots hold no expert
        int64_t n = 0;
        for (int l = 0; l < n_layers_; ++l)
            for (int64_t s = base_lo_[(size_t) l]; s < base_lo_[(size_t) l] + live_n(l); ++s) n += owner_[(size_t) s] < 0;
        return (long long) n;
    };
    const long long lab_before = lab_empty();
    struct Say {
        const ExpertTier& t;
        const decltype(lab_empty)& now;
        long long before;
        ~Say() { basalt::log::info(t.s_.area.c_str(), "lab restore: %lld slots, %lld empty before, %lld after", (long long) t.slots(), before, now()); }
    } say{*this, lab_empty, lab_before};
    if (lab_refill()) {
        restore_enqueue(false);
        refill_enqueue();
        // lab: LAB_BULK_LATE=1: nobody waits for these copies (a slow link takes 0.2 s for a prompt's 200 places). Until they have landed the processor computes these experts from RAM, where
        // their places stay (take_place); begin_token takes them in, settle() waits for them
        static const bool late = [] { const char* v = std::getenv("LAB_BULK_LATE"); return v != nullptr && v[0] == '1'; }();
        if (late && !bulk_pending_.empty() && d2d_pending_.empty() && !ext_zero_pending_ && !ext_loan_zero_pending_ && !bulk_submit_failed_ && base_ready() && token_ > 0 &&
            (bulk_ev_ != nullptr || cudaEventCreateWithFlags(&bulk_ev_, cudaEventDisableTiming) == cudaSuccess) && cudaEventRecord(bulk_ev_, copy_stream_) == cudaSuccess) {
            bulk_src_.resize((size_t) n_layers_ * n_expert_);
            for (const BulkPending& b : bulk_pending_) bulk_src_[(size_t) b.layer * n_expert_ + b.expert] = 1;
            bulk_late_ = true;
            return true;
        }
    } else {
        restore_enqueue(ranked_too);
    }
    return finish_bulk();
}

void ExpertTier::shrink() { shrink_ext(0); }

void ExpertTier::shrink_ext(int64_t keep_bytes) {
    if (!kept_direct_.empty()) {
        kept_direct_.clear();
        ext_.close();
    }
    if (ext_per_layer_ == 0) return;
    if (ext_lent_bytes_ > 0) {
        basalt::log::error(s_.area.c_str(), "tier shrink refused while an ext_ scratch loan is active");
        return;
    }
    settle();
    const int64_t nb = base_slots();
    for (int l = 0; l < n_layers_; ++l) recall(l, nb + ext_lo(l), ext_live_n(l));
    int64_t kept = 0;
    if (keep_bytes > 0 && !tier_failed_) {
        std::string err;
        if (keep_bytes >= ext_.mapped_bytes()) kept = ext_.slots();
        else if (ext_.shrink(keep_bytes, err)) kept = ext_.slots();
        if (kept) kept_direct_.assign(res_.size(), -1);
    }
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t xlo = nb + ext_lo(l), xn = ext_n(l);
        for (int64_t s = xlo; s < xlo + xn; ++s) {
            const int32_t o = owner_[(size_t) s];
            if (o < 0) continue;
            const size_t idx = (size_t) l * n_expert_ + o;
            const int32_t es = (int32_t) (s - nb);
            const auto& ep = !ext_phys_.empty() ? ext_phys_ : direct_phys_;
            const int32_t phys = ep.empty() ? es : ep[(size_t) es];
            if (phys < kept) kept_direct_[idx] = phys;
            res_[idx] = -1;
        }
    }
    owner_.resize((size_t) nb);
    busy_.resize((size_t) nb);
    ++backing_epoch_;
    direct_phys_.clear();
    if (!kept) ext_.close();
    ext_cap_.clear();
    ext_lo_.clear();
    ext_phys_.clear();
    ext_live_.clear();
    ext_lent_bytes_ = 0;
    ext_loan_zero_pending_ = false;
    ext_per_layer_ = 0;
}

void ExpertTier::lend_all() {
    if (ext_lent_bytes_ > 0) {
        basalt::log::error(s_.area.c_str(), "tier lend_all refused while an ext_ scratch loan is active");
        return;
    }
    shrink();
    if (lent_per_layer_ > 0 || !cache_.valid() || homes_.main > 0) return;
    settle();
    for (int l = 0; l < n_layers_; ++l) recall(l, base_lo_[(size_t) l], live_n(l));
    std::fill(res_.begin(), res_.end(), -1);
    owner_.clear();
    busy_.clear();
    lent_per_layer_ = per_layer_;
    planned_per_layer_ = std::max(planned_per_layer_, per_layer_);
    per_layer_ = 0;
    set_base(0);
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    lent_bytes_ = 0;
    ++backing_epoch_;
    cache_.close();
    close_fetch_scratch();
}

bool ExpertTier::reopen_base(int64_t n, std::string& err) {
    std::string e;
    if (!open_base(n, e)) {
        set_base(0);
        phys_.clear();
        live_.clear();
        base_cap_.clear();
        err = s_.name + ": the VRAM expert tier cannot take back its " + std::to_string(n) + " slots per layer: " + e;
        return false;
    }
    per_layer_ = n;
    lent_per_layer_ = 0;
    owner_.assign((size_t) base_slots(), -1);
    busy_.assign((size_t) base_slots(), 0);
    return true;
}

bool ExpertTier::open_base(int64_t per_layer, std::string& err) {
    set_base(per_layer);
    const int64_t nb = base_slots();
    std::vector<int32_t> order((size_t) nb);   // [place in the arena] its slot
    std::vector<int> layer_of((size_t) nb);
    std::vector<int64_t> k_of((size_t) nb);
    for (int l = 0; l < n_layers_; ++l)
        for (int64_t k = 0; k < base_n(l); ++k) {
            layer_of[(size_t) (base_lo_[(size_t) l] + k)] = l;
            k_of[(size_t) (base_lo_[(size_t) l] + k)] = k;
        }
    for (int64_t i = 0; i < nb; ++i) order[(size_t) i] = (int32_t) i;
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    bool any_tiered = false;
    if (nb > 0) {
        std::vector<uint64_t> caps((size_t) nb, 0);
        std::vector<SlotClass> cls;
        struct SlotTag {
            uint64_t cap;
            int64_t j;
            int64_t m;
        };
        std::vector<SlotTag> tags;
        for (int l = 0; l < n_layers_; ++l) {
            const int64_t N = base_n(l);
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            plan_layer_classes(l, N, cls);
            if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
            // Interleave all capacity classes at rational positions j / m (largest cap first on ties, so slot 0 is
            // always max capacity) to preserve every class's ratio proportionally under VMM tail shrinking.
            tags.clear();
            tags.reserve((size_t) N);
            for (const SlotClass& sc : cls)
                for (int64_t j = 0; j < sc.count; ++j) tags.push_back({sc.cap, j, sc.count});
            std::sort(tags.begin(), tags.end(), [](const SlotTag& a, const SlotTag& b) {
                const int64_t lhs = a.j * b.m, rhs = b.j * a.m;
                return lhs != rhs ? lhs < rhs : a.cap > b.cap;
            });
            for (int64_t k = 0; k < N; ++k) caps[(size_t) (base_lo_[(size_t) l] + k)] = tags[(size_t) k].cap;
        }
        if (any_tiered) base_cap_ = std::move(caps);
    }
    const bool seg = s_.lend_segment > 0 && homes_.main == 0 && nb > 0 && core::vmm::supported();
    if (seg) {
        // The arena's tail goes first, so a lend takes the deepest slot of every layer in turn: the layers with the most
        // copies give up the most, down to a common level. The experts off the card then stay as even across the layers
        // as the copies allow, and a prompt's staging (two layers of the most off the card) stays small.
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const int64_t ka = k_of[(size_t) a], kb = k_of[(size_t) b];
            return ka != kb ? ka < kb : layer_of[(size_t) a] < layer_of[(size_t) b];
        });
        phys_.resize((size_t) nb);
        for (int64_t i = 0; i < nb; ++i) phys_[(size_t) order[(size_t) i]] = (int32_t) i;
    }
    std::vector<int64_t> slot_bytes;
    slot_bytes.reserve((size_t) nb);
    for (int32_t s : order)
        slot_bytes.push_back((int64_t) (any_tiered ? base_cap_[(size_t) s] : s_.layers[(size_t) layer_of[(size_t) s]].blob_bytes));
    cache_.set_segment_bytes(seg ? (int64_t) s_.lend_segment : 0);
    if (!open_direct_base(slot_bytes, seg, err)) {
        phys_.clear();
        base_cap_.clear();
        return false;
    }
    base_zero_pending_ = true;
    ++backing_epoch_;
    if (seg) count_live();
    return true;
}

// Each layer's base slots inside the mapped part of the arena: a prefix, since a layer's slots lie deeper the later they are.
void ExpertTier::count_live() {
    live_.assign((size_t) n_layers_, 0);
    const int64_t mapped = cache_.slots();
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < base_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < mapped) ++k;
        live_[(size_t) l] = k;
    }
}

int64_t ExpertTier::live_base() const {
    if (live_.empty()) return base_slots();
    int64_t n = 0;
    for (int64_t v : live_) n += v;
    return n;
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
    ++backing_epoch_;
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
    if (exact_per_layer_ > 0 && !core::policy::holds_exact(exact_per_layer_, per_layer_, ext_per_layer_)) {
        err = core::exact_slots_refusal(s_.expert_cache, per_layer_ + ext_per_layer_, " per layer", free_b,
                                        s_.vram_reserve_mib);
        return false;
    }
    return true;
}

// An explicit new --vram-reserve-mib: the one place the size is planned again after the start.
bool ExpertTier::replan(int64_t mib, std::string& err) {
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    if (ext_lent_bytes_ > 0) { err = s_.name + ": cannot replan while an ext_ scratch loan is active"; return false; }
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
int64_t ExpertTier::ext_n(int layer) const {
    if (ext_per_layer_ == 0) return 0;
    return ext_lo_.empty() ? ext_per_layer_ : ext_lo_[(size_t) layer + 1] - ext_lo_[(size_t) layer];
}

int64_t ExpertTier::ext_lo(int layer) const {
    return ext_lo_.empty() ? (int64_t) layer * ext_per_layer_ : ext_lo_[(size_t) layer];
}

int64_t ExpertTier::ext_slots() const {
    if (ext_per_layer_ == 0) return 0;
    return ext_lo_.empty() ? (int64_t) n_layers_ * ext_per_layer_ : ext_lo_.back();
}

int64_t ExpertTier::ext_live_n(int layer) const {
    return !ext_live_.empty() ? ext_live_[(size_t) layer] : ext_n(layer);
}

int64_t ExpertTier::ext_live_slots() const {
    if (ext_live_.empty()) return ext_slots();
    int64_t n = 0;
    for (int64_t v : ext_live_) n += v;
    return n;
}

uint64_t ExpertTier::ext_alloc_bytes_for(int64_t per) const {
    if (per <= 0) return 0;
    if (any_per_expert()) return tiered_ext_bytes(per);
    const std::vector<int64_t> c = ext_counts_for(per);
    uint64_t sum = 0;
    for (int l = 0; l < n_layers_; ++l)
        sum += (uint64_t) c[(size_t) l] * ((s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256);
    return sum ? core::cuda_malloc_bytes(sum + ExpertCache::kReadPast) : 0ull;
}

int64_t ExpertTier::fit_ext_slots(int64_t cap, bool live_fit) const {
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        if (live_fit)
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier cannot query free memory for regrowth: %s", why.c_str());
        return live_fit ? 0 : cap;
    }
    // A prompt can retain mapped direct-file slots even while ext_per_layer_ is zero.
    const uint64_t open = (uint64_t) ext_.mapped_bytes();
    const uint64_t room = live_fit ? 0 : (reserve_ + (token_ > 0 ? 0 : modules_));
    const uint64_t avail_b = free_b + open;
    int64_t n = std::min(cap, any_per_expert()
        ? fit_tiered_ext_slots(avail_b, room, free_floor_, cap)
        : core::policy::grow_slots(avail_b, room, free_floor_, one_each_, per_layer_, n_expert_, per_layer_ + cap));
    if (live_fit && !any_per_expert()) {
        // Account for per-layer weighted counts, ExpertCache::kReadPast, and CUDA allocation granularity.
        while (n > 0 && (avail_b <= free_floor_ || ext_alloc_bytes_for(n) > avail_b - free_floor_)) --n;
    }
    return n;
}

void ExpertTier::grow_start(bool live_fit) {
    if (tier_failed_ || ext_lent_bytes_ || cache_.mapped_bytes() < cache_.full_mapped_bytes()) return;
    if (ext_partial_lend()) {
        const bool can_widen = ext_per_layer_ < ext_n_ && fit_ext_slots(ext_n_, live_fit) > ext_per_layer_;
        if (!can_widen) {
            if (ext_.mapped_bytes() < ext_.full_mapped_bytes()) {
                uint64_t free_b = 0, total_b = 0;
                std::string why;
                if (core::device_memory(-1, free_b, total_b, why)) {
                    const int64_t mapped = ext_.mapped_bytes(), lent = ext_.full_mapped_bytes() - mapped;
                    const int64_t prev_slots = ext_.slots();
                    const bool all = free_b >= free_floor_ + (uint64_t) lent;
                    const uint64_t keep = std::max(free_floor_, reserve_);
                    const int64_t room = all ? lent : (free_b > keep ? (int64_t) (free_b - keep) : 0);
                    std::string e;
                    ++backing_epoch_;
                    (void) ext_.grow(all ? INT64_MAX : mapped + room, e);
                    count_ext_live();
                    const int64_t now_mapped = ext_.mapped_bytes();
                    const int64_t full_slots = ext_slots();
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
            } else if (recalled()) {
                if (direct_vram_ssd_) seed_direct_ext();
                else restore_enqueue(true);
            }
            return;
        }
    }
    if (ext_per_layer_ >= ext_n_ || ext_n_ < 1 || per_layer_ >= n_expert_ ||
        !cache_.valid() || !base_ready())
        return;
    const int64_t n = fit_ext_slots(ext_n_, live_fit);
    const std::vector<int64_t> counts = ext_counts_for(n);
    std::vector<int64_t> elo((size_t) n_layers_ + 1, 0);
    for (int l = 0; l < n_layers_; ++l) elo[(size_t) l + 1] = elo[(size_t) l] + counts[(size_t) l];
    const int64_t ne = elo.back();
    if (keeping_for_prompt() && ext_.full_slots() != ne) shrink_ext(0);   // a new stride needs a new arena
    if (n <= ext_per_layer_ || ne < 1) return;
    if (ext_per_layer_ > 0) shrink_ext(0);
    if (tier_failed_) return;
    std::vector<int64_t> slot_bytes;
    slot_bytes.reserve((size_t) ne);
    std::vector<uint64_t> caps;
    bool any_tiered = false;
    // Weighted home copies lend mapped scratch. Other eligible extensions release physical segments.
    const bool seg = !(s_.weight_home_copies && homes_.main > 0) && !(direct_vram_ssd_ && s_.keep_direct) &&
                     s_.lend_segment > 0 && core::vmm::supported();
    if (any_per_expert()) {
        std::vector<SlotClass> cls;
        for (int l = 0; l < n_layers_; ++l) {
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            plan_ext_classes(l, counts[(size_t) l], cls);
            if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
            struct SlotTag { uint64_t cap; int64_t j, m; };
            std::vector<SlotTag> tags;
            tags.reserve((size_t) counts[(size_t) l]);
            for (const SlotClass& sc : cls)
                for (int64_t j = 0; j < sc.count; ++j) tags.push_back({sc.cap, j, sc.count});
            if (seg) std::sort(tags.begin(), tags.end(), [](const SlotTag& a, const SlotTag& b) {
                const int64_t lhs = a.j * b.m, rhs = b.j * a.m;
                return lhs != rhs ? lhs < rhs : a.cap > b.cap;
            });
            for (const auto& tag : tags) {
                slot_bytes.push_back((int64_t) tag.cap);
                caps.push_back(tag.cap);
            }
        }
    } else {
        for (int l = 0; l < n_layers_; ++l)
            for (int64_t s = 0; s < counts[(size_t) l]; ++s) slot_bytes.push_back((int64_t) s_.layers[(size_t) l].blob_bytes);
    }
    std::vector<int32_t> ext_phys;
    bool same_blob = true;
    for (int l = 1; l < n_layers_; ++l)
        if (s_.layers[(size_t) l].blob_bytes != s_.layers[0].blob_bytes) { same_blob = false; break; }
    const bool interleave = s_.weight_home_copies && homes_.main > 0 && homes_.file == 0 && peers_.empty() &&
                            !any_per_expert() && !direct_vram_ssd_ && !s_.shared_pool && !s_.diag_tier_frozen &&
                            s_.diag_tier_ram < 0 && s_.diag_tier_vram < 0 && cap_per_layer_ < 0 &&
                            exact_per_layer_ <= 0 && same_blob && ne > 0;
    if (interleave || seg) {
        std::vector<int32_t> order((size_t) ne);
        std::vector<int> layer_of((size_t) ne);
        std::vector<int64_t> k_of((size_t) ne);
        for (int l = 0; l < n_layers_; ++l)
            for (int64_t k = 0; k < counts[(size_t) l]; ++k) {
                const int64_t idx = elo[(size_t) l] + k;
                layer_of[(size_t) idx] = l;
                k_of[(size_t) idx] = k;
            }
        for (int64_t i = 0; i < ne; ++i) order[(size_t) i] = (int32_t) i;
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const int64_t ka = k_of[(size_t) a], kb = k_of[(size_t) b];
            return ka != kb ? ka < kb : layer_of[(size_t) a] < layer_of[(size_t) b];
        });
        ext_phys.resize((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) ext_phys[(size_t) order[(size_t) i]] = (int32_t) i;
        if (seg) {
            const auto logical = slot_bytes;
            for (int64_t i = 0; i < ne; ++i) slot_bytes[(size_t) i] = logical[(size_t) order[(size_t) i]];
        }
    }
    std::string err;
    ext_.set_segment_bytes(seg ? std::min<int64_t>((int64_t) s_.lend_segment, 64ll << 20) : 0);
    if (!(seg ? ext_.open_sized(slot_bytes, n_layers_, n_expert_, err, copy_stream_) : open_extension(slot_bytes, err))) {
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier cannot take back its %lld slots per layer beside the prompt workspaces: %s",
                          (long long) n, err.c_str());
        return;
    }
    ext_zero_pending_ = true;
    ext_loan_zero_pending_ = false;
    ++backing_epoch_;
    ext_per_layer_ = n;
    ext_lo_ = std::move(elo);
    ext_phys_ = std::move(ext_phys);
    ext_live_.clear();
    if (seg) count_ext_live();
    ext_lent_bytes_ = 0;
    ext_cap_ = any_tiered ? std::move(caps) : std::vector<uint64_t>{};
    owner_.resize((size_t) slot_total(), -1);
    busy_.resize((size_t) slot_total(), 0);
    int64_t lo_s = n_expert_, hi_s = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t tot = base_n(l) + ext_n(l);
        lo_s = std::min(lo_s, tot);
        hi_s = std::max(hi_s, tot);
    }
    if (lo_s != hi_s)
        basalt::log::info(s_.area.c_str(),
                          "VRAM expert tier %lld of %d experts per layer [%lld..%lld weighted] (%lld beside the prompt workspaces)",
                          (long long) (per_layer_ + n), n_expert_, (long long) lo_s, (long long) hi_s, (long long) per_layer_);
    else
        basalt::log::info(s_.area.c_str(), "VRAM expert tier %lld of %d experts per layer (%lld beside the prompt workspaces)",
                          (long long) (per_layer_ + n), n_expert_, (long long) per_layer_);
    if (direct_vram_ssd_) seed_direct_ext();
    else if (recalled() && live_fit && s_.refill_beside_windows && !reads_.is_open()) refill_ = true;
    else if (recalled()) restore_enqueue(true);   // what a shrink or lend took off the card goes back first
    else seed_copies_enqueue(n, /*base_shares=*/false);
}
bool ExpertTier::grow_finish() { return bulk_late_ ? true : finish_bulk(); }
bool ExpertTier::grow(bool live_fit) {
    grow_start(live_fit);
    return grow_finish();
}
uint64_t ExpertTier::closed_wanted(uint64_t free_bytes) const {
    uint64_t closed = 0;
    const bool tiered_copies = homes_.main == 0 && any_per_expert();
    if (lent_per_layer_ > 0) {
        const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
        closed += tiered_copies ? tiered_base_bytes(want) : (uint64_t) want * one_each_;
    } else if (partial_lend() && cache_.mapped_bytes() < cache_.full_mapped_bytes()) {
        closed += (uint64_t) (cache_.full_mapped_bytes() - cache_.mapped_bytes());
    } else if (per_layer_ < planned_per_layer_) {
        closed += tiered_copies ? (tiered_base_bytes(planned_per_layer_) - tiered_base_bytes(per_layer_))
                                : (uint64_t) (planned_per_layer_ - per_layer_) * one_each_;
    }
    if (ext_per_layer_ < ext_n_ && ext_n_ > 0) {
        const uint64_t want_ext = ext_alloc_bytes_for(ext_n_);
        const uint64_t have_ext = (ext_per_layer_ > 0 || !kept_direct_.empty()) ? (uint64_t) ext_.mapped_bytes() : 0ull;
        if (want_ext > have_ext) closed += want_ext - have_ext;
    } else if (ext_partial_lend() && ext_.mapped_bytes() < ext_.full_mapped_bytes())
        closed += (uint64_t) (ext_.full_mapped_bytes() - ext_.mapped_bytes());
    if (closed == 0) return 0;
    return closed + free_floor_ > free_bytes ? closed + free_floor_ - free_bytes : 0;
}

void ExpertTier::set_free_floor(int64_t mib) { free_floor_ = mib < 0 ? start_floor_ : (uint64_t) mib << 20; }

}  // namespace basalt::core
