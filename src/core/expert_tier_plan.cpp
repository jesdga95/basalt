// src/core/expert_tier_plan.cpp - the routed-expert tiers' sizing: the base and extra slots, what a prompt borrows and
// gives back, and the regrowth.
#include "basalt/core/expert_tier.hpp"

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
        const int64_t xlo = nb + (int64_t) layer * ext_per_layer_;
        for (int64_t s = xlo; s < xlo + ext_per_layer_; ++s)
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
    if (bulk_pending_.empty() && d2d_pending_.empty() && !ext_zero_pending_) return base_ok;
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
            ext_.close();
            direct_phys_.clear();
            ext_cap_.clear();
            ext_per_layer_ = 0;
            owner_.resize((size_t) nb);
            busy_.resize((size_t) nb);
        }
    }
    d2d_pending_.clear();
    bulk_pending_.clear();
    bulk_submit_failed_ = false;
    ext_zero_pending_ = false;
    return ok;
}

void ExpertTier::restore_enqueue(bool ranked_too) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    if (!base_ready()) return;   // cache_ may have been zeroed on stream 0, off copy_stream_
    const int64_t nb = base_slots();
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t lo = base_lo_[(size_t) l], xlo = nb + (int64_t) l * ext_per_layer_;
        int64_t empty = 0;
        for (int64_t s = lo; s < lo + live_n(l); ++s) empty += owner_[(size_t) s] < 0;
        for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_per_layer_; ++s) empty += owner_[(size_t) s] < 0;
        // A lead-copies tier places in routing order and stamps the hottest newest, so a lend or partial take-back
        // before any decode keeps and brings back the hottest first. Other tiers keep ascending placement ticks.
        const uint64_t top = lead_on_ ? tick_ + (uint64_t) std::max<int64_t>(empty, 0) : 0;
        if (lead_on_) tick_ = top;
        int64_t put = 0;
        const auto held = [&](int e) {   // resident, or claimed and not landed yet
            if (res_[(size_t) l * n_expert_ + e] >= 0) return true;
            for (int64_t s = lo; s < lo + live_n(l); ++s)
                if (owner_[(size_t) s] == e) return true;
            for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_per_layer_; ++s)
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
        if (late && !bulk_pending_.empty() && d2d_pending_.empty() && !ext_zero_pending_ && !bulk_submit_failed_ && base_ready() && token_ > 0 &&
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

void ExpertTier::poll_bulk() {
    if (!bulk_late_ || cudaEventQuery(bulk_ev_) != cudaSuccess) return;
    for (const BulkPending& b : bulk_pending_) {
        const size_t i = (size_t) b.layer * n_expert_ + b.expert;
        res_[i] = b.slot;
        busy_[(size_t) b.slot] = 0;
        bulk_src_[i] = 0;
    }
    bulk_pending_.clear();
    bulk_late_ = false;
}

bool ExpertTier::lab_refill() {
    static const bool on = [] { const char* v = std::getenv("LAB_REFILL"); return v != nullptr && v[0] == '1'; }();
    return on;
}

// lab: LAB_REFILL=1: where the cards and RAM hold different experts, a prompt's scratch leaves slots that no recalled expert fills (its
// only copy was the one overwritten). They take the layer's most recently used RAM experts at once: a copy costs nothing here, and the
// next reads take the RAM places of experts held twice first.
void ExpertTier::refill_enqueue() {
    if (!base_ready() || !base_cap_.empty() || !ext_cap_.empty() || homes_.main > 0 || !peers_.empty()) return;
    std::vector<int32_t> from;
    std::vector<uint8_t> taken((size_t) n_expert_);
    int64_t filled = 0;
    for (int l = 0; l < n_layers_; ++l) {
        if (!cuda_pinned(l)) continue;
        const size_t base = (size_t) l * n_expert_;
        const int64_t lo = base_lo_[(size_t) l], xlo = base_slots() + (int64_t) l * ext_per_layer_;
        std::fill(taken.begin(), taken.end(), 0);
        int64_t empty = 0;
        const auto look = [&](int64_t s) {
            if (const int32_t o = owner_[(size_t) s]; o >= 0) taken[(size_t) o] = 1;
            else ++empty;
        };
        for (int64_t s = lo; s < lo + live_n(l); ++s) look(s);
        for (int64_t s = xlo; ext_per_layer_ && s < xlo + ext_per_layer_; ++s) look(s);
        if (empty == 0) continue;
        from.clear();
        for (int e = 0; e < n_expert_; ++e)
            if (pinned(l, e) && res_[base + e] < 0 && !taken[(size_t) e]) from.push_back(e);
        std::sort(from.begin(), from.end(), [&](int32_t a, int32_t b) {
            return stamp_[base + a] != stamp_[base + b] ? stamp_[base + a] > stamp_[base + b] : a < b;
        });
        for (size_t i = 0; i < from.size() && empty > 0; ++i, --empty, ++filled)
            if (!bulk_place(l, from[i], stamp_[base + from[i]])) break;
    }
    if (filled > 0) basalt::log::info(s_.area.c_str(), "lab refill: %lld empty slots take experts from RAM", (long long) filled);
}

void ExpertTier::shrink() { shrink_ext(0); }

void ExpertTier::shrink_ext(int64_t keep_bytes) {
    if (!kept_direct_.empty()) {
        kept_direct_.clear();
        ext_.close();
    }
    if (ext_per_layer_ == 0) return;
    settle();
    const int64_t nb = base_slots();
    for (int l = 0; l < n_layers_; ++l) recall(l, nb + (int64_t) l * ext_per_layer_, ext_per_layer_);
    int64_t kept = 0;
    if (keep_bytes > 0 && !tier_failed_) {
        std::string err;
        if (keep_bytes >= ext_.mapped_bytes()) kept = ext_.slots();
        else if (ext_.shrink(keep_bytes, err)) kept = ext_.slots_within(ext_.mapped_bytes() - ExpertCache::kReadPast);
        if (kept) kept_direct_.assign(res_.size(), -1);
    }
    for (int64_t s = nb; s < (int64_t) owner_.size(); ++s) {
        const int32_t o = owner_[(size_t) s];
        if (o < 0) continue;
        const size_t idx = (size_t) ((s - nb) / ext_per_layer_) * n_expert_ + o;
        const int32_t phys = direct_phys_.empty() ? (int32_t) (s - nb) : direct_phys_[(size_t) (s - nb)];
        if (phys < kept) kept_direct_[idx] = phys;
        res_[idx] = -1;
    }
    owner_.resize((size_t) nb);
    busy_.resize((size_t) nb);
    direct_phys_.clear();
    if (!kept) ext_.close();
    ext_cap_.clear();
    ext_per_layer_ = 0;
}

void ExpertTier::lend_all() {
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
    if (!cache_.open_sized(slot_bytes, n_layers_, n_expert_, err)) {
        phys_.clear();
        base_cap_.clear();
        return false;
    }
    base_zero_pending_ = true;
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

void ExpertTier::keep_hottest(const std::vector<int64_t>& keep, const uint8_t* save_end, int staged_layers) {
    const bool scratch = save_end != nullptr;
    if (scratch && !lent_bytes_) lent_copies_.assign((size_t) n_layers_ * n_expert_, nullptr);
    const int64_t nb = base_slots();
    std::vector<int32_t> held, before_e;
    std::vector<uint8_t> hot((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        const int64_t lo = base_lo_[(size_t) l], kept = std::min(keep[(size_t) l], live_n(l));
        // the layer's slots holding an expert, base then beside, the most recently used first
        held.clear();
        for (int64_t s = lo; s < lo + live_n(l); ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        for (int64_t s = nb + (int64_t) l * ext_per_layer_; ext_per_layer_ && s < nb + (int64_t) (l + 1) * ext_per_layer_; ++s)
            if (owner_[(size_t) s] >= 0) held.push_back((int32_t) s);
        std::stable_sort(held.begin(), held.end(), [&](int32_t a, int32_t b) {
            const int ea = owner_[(size_t) a], eb = owner_[(size_t) b];
            const uint64_t sa = stamp_[base + ea], sb = stamp_[base + eb];
            const bool ha = ram_homed(l, ea), hb = ram_homed(l, eb);
            if (core::policy::copy_first(ha, sa, hb, sb)) return true;
            if (core::policy::copy_first(hb, sb, ha, sa)) return false;
            return ea < eb;
        });
        // A layer with no kept slots must recall all its experts, even those hot in the previous layer.
        std::fill(hot.begin(), hot.end(), 0);
        before_e.clear();
        before_e.reserve(held.size());
        for (int32_t s : held) before_e.push_back(owner_[(size_t) s]);
        auto copy = [&](uint8_t* dst, const uint8_t* src, uint64_t bytes) {
            if (const cudaError_t ce = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, copy_stream_); ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier keep copy: %s", cudaGetErrorString(ce));
                tier_failed_ = true;
            }
        };
        uint8_t* vacant = nullptr;
        auto move_slot = [&](int32_t src, int32_t dst) {
            const int e = owner_[(size_t) src], old = owner_[(size_t) dst];
            uint8_t* to = const_cast<uint8_t*>(slot_ptr(dst));
            if (old >= 0) {
                // For equal-sized slots the previous move left a slot free on the same stream. Save the
                // displaced copy there without making it resident or changing the order of later refills.
                if (vacant && (vacant < save_end || l < staged_layers)) {
                    copy(vacant, to, blob_bytes_at(l, old));
                    lent_copies_[base + old] = vacant;
                }
                res_[base + old] = -1;
            }
            copy(to, slot_ptr(src), blob_bytes_at(l, e));
            vacant = scratch && base_cap_.empty() && src < nb ? const_cast<uint8_t*>(slot_ptr(src)) : nullptr;
            owner_[(size_t) dst] = e;
            res_[base + e] = dst;
            owner_[(size_t) src] = -1;
        };
        if (base_cap_.empty()) {
            const size_t nh = std::min<size_t>(held.size(), (size_t) kept);
            for (size_t i = 0; i < nh; ++i) hot[(size_t) owner_[(size_t) held[i]]] = 1;
            // the hot ones outside the kept slots move into kept slots that hold none of them
            int64_t d = lo;
            for (size_t i = 0; i < nh; ++i) {
                const int32_t src = held[i];
                if (src >= lo && src < lo + kept) continue;
                while (owner_[(size_t) d] >= 0 && hot[(size_t) owner_[(size_t) d]]) ++d;
                move_slot(src, (int32_t) d);
                ++d;
            }
        } else if (kept > 0) {
            // Multi-class capacity-safe keep:
            // Step 1: pick the hottest feasible subset matching [lo, lo + kept)'s capacity multiset (tightest fit).
            std::vector<uint64_t> kcap;
            std::vector<int64_t> avail;
            for (int64_t s = lo; s < lo + kept; ++s) {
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
                    if (kcap[c] >= sz && avail[c] > 0) {
                        pick = c;
                        break;
                    }
                }
                if (pick == kcap.size()) continue;
                --avail[pick];
                hot[(size_t) e] = 1;
                if (src < lo || src >= lo + kept) outside_hot.push_back(src);
            }
            // Step 2: place outside hot experts (largest first) via tightest free kept slot or exact BFS augmenting
            // chain executed backwards on copy_stream_ (guaranteed feasible by Berge's Lemma).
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
                    if (!is_free_kept(lo + i)) continue;
                    const uint64_t c = slot_cap(l, (int32_t) (lo + i));
                    if (c >= sz && c < direct_cap) {
                        direct = i;
                        direct_cap = c;
                    }
                }
                if (direct >= 0) {
                    move_slot(src, (int32_t) (lo + direct));
                    continue;
                }
                std::fill(parent.begin(), parent.end(), -2);
                q.clear();
                for (int64_t i = 0; i < kept; ++i) {
                    if (slot_cap(l, (int32_t) (lo + i)) >= sz) {
                        parent[(size_t) i] = -1;
                        q.push_back(i);
                    }
                }
                int64_t sink = -1;
                for (size_t head = 0; head < q.size() && sink < 0; ++head) {
                    const int64_t u = q[head];
                    const int32_t eu = owner_[(size_t) (lo + u)];
                    const uint64_t sz_u = blob_bytes_at(l, eu);
                    for (int64_t v = 0; v < kept; ++v) {
                        if (parent[(size_t) v] != -2 || slot_cap(l, (int32_t) (lo + v)) < sz_u) continue;
                        parent[(size_t) v] = u;
                        if (is_free_kept(lo + v)) {
                            sink = v;
                            break;
                        }
                        q.push_back(v);
                    }
                }
                if (sink >= 0) {
                    int64_t cur = sink;
                    while (parent[(size_t) cur] >= 0) {
                        const int64_t prev = parent[(size_t) cur];
                        move_slot((int32_t) (lo + prev), (int32_t) (lo + cur));
                        cur = prev;
                    }
                    move_slot(src, (int32_t) (lo + cur));
                }
            }
        }
        // Record every expert not retained in the kept prefix (both displaced kept-prefix owners and dropped tails).
        if (recall_.empty()) recall_.resize((size_t) n_layers_);
        std::vector<int32_t>& r = recall_[(size_t) l];
        for (int32_t e : before_e)
            if (e >= 0 && !hot[(size_t) e] && std::find(r.begin(), r.end(), e) == r.end()) r.push_back(e);
        std::stable_sort(r.begin(), r.end(), [&](int32_t a, int32_t b) {
            return core::policy::copy_first(ram_homed(l, a), stamp_[base + a], ram_homed(l, b), stamp_[base + b]);
        });
        auto drop = [&](int64_t s) {
            const int32_t o = owner_[(size_t) s];
            if (o >= 0 && res_[base + o] == (int32_t) s) {
                if (scratch && s < nb) lent_copies_[base + o] = slot_ptr((int32_t) s);
                res_[base + o] = -1;
            }
            owner_[(size_t) s] = -1;
        };
        for (int64_t s = lo + kept; s < lo + live_n(l); ++s) drop(s);
        for (int64_t s = nb + (int64_t) l * ext_per_layer_; ext_per_layer_ && s < nb + (int64_t) (l + 1) * ext_per_layer_; ++s) drop(s);
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier keep sync: %s", cudaGetErrorString(ce));
        tier_failed_ = true;
    }
}

const uint8_t* ExpertTier::lent_copy(int layer, int expert, uint64_t untouched) const {
    if (!untouched || untouched > lent_bytes_ || tier_failed_) return nullptr;
    const uint8_t* p = lent_copies_[(size_t) layer * n_expert_ + expert];
    if (!p) return nullptr;
    // A segment boundary can cut a slot. Check both ends against the final loan after all retries.
    const uint8_t* base = cache_.device_slot(0) + (cache_.mapped_bytes() - lent_bytes_);
    return p >= base && p + blob_bytes_at(layer, expert) <= base + untouched ? p : nullptr;
}

bool ExpertTier::lend(uint64_t bytes, bool scratch, uint64_t preserve, int staged_layers) {
    if (tier_failed_ || (!scratch && lent_bytes_) || !partial_lend() || lent_per_layer_ > 0 || !cache_.valid()) return false;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    free_b += lent_bytes_;
    if (free_b >= bytes + free_floor_) return true;
    return lend_bytes(bytes + free_floor_ - free_b, scratch, preserve, staged_layers);
}

bool ExpertTier::lend_bytes(uint64_t miss, bool scratch, uint64_t preserve, int staged_layers) {
    if (tier_failed_ || (!scratch && lent_bytes_) || !partial_lend() || lent_per_layer_ > 0 || !cache_.valid() || miss > INT64_MAX)
        return false;
    if (!miss) return true;
    const uint64_t beside = ext_per_layer_ ? (uint64_t) ext_.bytes() : 0;
    const int64_t mapped = cache_.mapped_bytes() - (int64_t) lent_bytes_;
    int64_t keep_b = mapped;
    if (miss > beside) {   // whole segments of the arena's tail
        const int64_t more = (int64_t) (miss - beside), seg = cache_.segment_bytes();
        if (more >= mapped || seg <= 0) return false;
        keep_b = (mapped - more) / seg * seg;
    }
    std::vector<int64_t> keep((size_t) n_layers_);
    const int64_t kept_slots = cache_.slots_within(keep_b);
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < live_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < kept_slots) ++k;
        keep[(size_t) l] = k;
    }
    settle();
    const int64_t had = slots();
    const bool reuse = scratch && keep_b < mapped && cache_.mapped_bytes() >= cache_.full_bytes();
    const uint8_t* save_end = reuse ? cache_.device_slot(0) + keep_b + std::min<uint64_t>(preserve, mapped - keep_b) : nullptr;
    keep_hottest(keep, save_end, staged_layers);
    if (tier_failed_) return false;
    shrink();
    if (reuse) {
        // The caller can write the very same pages. keep_hottest has removed the owners in the
        // tail and synchronized their copies. The shorter live prefixes exclude it from placement.
        live_ = std::move(keep);
        lent_bytes_ += (uint64_t) (mapped - keep_b);
    } else if (keep_b < mapped) {
        std::string e;
        const bool ok = cache_.shrink(keep_b, e);
        count_live();
        if (!ok) {
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not lend its slots: %s", e.c_str());
            return false;
        }
    }
    const int64_t now = cache_.mapped_bytes() - (int64_t) lent_bytes_;
    basalt::log::info(s_.area.c_str(), "VRAM expert tier lends %.2f GiB: %lld of its %lld slots stay (their most recent experts)",
                      (double) (beside + (uint64_t) (mapped - now)) / 1073741824.0, (long long) slots(), (long long) had);
    return true;
}

bool ExpertTier::reclaim_to(int64_t boundary, std::string& err) {
    if (tier_failed_ || lent_bytes_ || !partial_lend() || boundary < mapped_base()) {
        err = s_.name + ": invalid expert cache boundary";
        return false;
    }
    if (boundary == mapped_base()) return true;
    settle();
    std::string why;
    const bool full = cache_.grow(boundary, why);
    count_live();
    if (!full) basalt::log::warn(s_.area.c_str(), "partial expert cache restore: %s", why.c_str());
    if (restore(false)) return true;
    err = s_.name + ": failed to refill the expert cache";
    return false;
}

// The slots a prompt borrowed come back at the size planned at the start, or as many as the card holds above the tier's
// room and the reserve when what the prompt left (caches that grew) takes some of theirs; a later reclaim opens the
// planned size again once it fits.
bool ExpertTier::reclaim(std::string& err, bool restore_lent, bool* no_room) {
    if (no_room) *no_room = false;
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    if (lent_bytes_) {
        lent_bytes_ = 0;
        count_live();
        if (restore_lent && !restore(false)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
        return true;
    }
    // A copies-only tier (homes_.main == 0) has no fixed homes that prompts must fit beside: prompts borrow/lend from
    // this arena directly, so reclaiming down to modules_ + free_floor_ keeps expert slots alive without starving CUDA
    // graph capture or kernel module loading when vram-reserve-mib is 0. On v8 tiered caches, once decode has started
    // (token_ > 0), modules and graphs are already resident, so 128 MiB of scratch headroom above free_floor_ suffices.
    const bool v8_tier = any_per_expert();
    const uint64_t mod_room = (v8_tier && token_ > 0) ? std::min<uint64_t>(modules_, 128ull << 20) : modules_;
    const uint64_t reclaim_room = homes_.main > 0 ? reserve_ : (mod_room > 0 ? std::min(reserve_, mod_room) : reserve_);
    if (partial_lend() && lent_per_layer_ == 0 && cache_.mapped_bytes() < cache_.full_bytes()) {   // a bounded lend: map the tail again
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
        const int64_t mapped = cache_.mapped_bytes(), lent = cache_.full_bytes() - mapped;
        // lab: LAB_KEEP_FREE=MiB: at least this much stays free behind a prompt. A chat's windows make their graphs when a size first comes up (80 MiB for its first replies), the desktop comes and
        // goes with 50 to 150 MiB, and a chat's caches grow: with the floor alone a card was full after some thirty turns, and the engine ended at the next graph
        static const uint64_t lab_keep = [] { const char* v = std::getenv("LAB_KEEP_FREE"); return v != nullptr ? (uint64_t) std::max(0, std::atoi(v)) << 20 : (uint64_t) 0; }();
        const bool all = free_b >= std::max(free_floor_, lab_keep) + (uint64_t) lent;
        const uint64_t keep = std::max(lab_keep, (v8_tier && token_ > 0) ? std::max(free_floor_, reclaim_room) : (reclaim_room + free_floor_));
        const int64_t room = all ? lent : free_b > keep ? (int64_t) (free_b - keep) : 0;
        std::string e;
        const bool ok = cache_.grow(all ? INT64_MAX : mapped + room, e);
        count_live();
        if (!ok || !all)
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %.2f of its %.2f GiB lent (%lld MiB free)%s%s",
                              (double) (cache_.mapped_bytes() - mapped) / 1073741824.0, (double) lent / 1073741824.0, (long long) (free_b >> 20),
                              ok ? "" : ": ", e.c_str());
        if (restore_lent && !restore(true)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
        return true;
    }
    const bool tiered_copies = homes_.main == 0 && any_per_expert();
    if (lent_per_layer_ == 0 && per_layer_ > 0 && per_layer_ < planned_per_layer_) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (core::device_memory(-1, free_b, total_b, why)) {
            const uint64_t scratch_b = (uint64_t) fetch_scratch_banks_ * fetch_scratch_bank_bytes_;
            const uint64_t avail = free_b + (uint64_t) cache_.mapped_bytes() + scratch_b;
            const int64_t could = tiered_copies
                ? fit_tiered_slots(avail, reclaim_room, free_floor_, planned_per_layer_)
                : core::policy::reclaim_slots(avail, reclaim_room, free_floor_, one_each_, planned_per_layer_);
            if (could > per_layer_) lend_all();
        }
    }
    if (lent_per_layer_ == 0) {
        open_fetch_scratch(/*after_reclaim=*/true);
        return true;
    }
    const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const int64_t n = tiered_copies
        ? fit_tiered_slots(free_b, reclaim_room, free_floor_, want)
        : core::policy::reclaim_slots(free_b, reclaim_room, free_floor_, one_each_, want);
    if (n < 1) {
        if (no_room) *no_room = true;
        err = s_.name + ": the VRAM expert tier cannot take back any of its " + std::to_string(want) + " slots per layer (" +
              std::to_string(free_b >> 20) + " MiB free)";
        return false;
    }
    if (!reopen_base(n, err)) return false;
    open_fetch_scratch(/*after_reclaim=*/true);
    if (restore_lent && !restore(true)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
    if (n < want)
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %lld of its %lld slots per layer (%lld MiB free)", (long long) n,
                          (long long) want, (long long) (free_b >> 20));
    return true;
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
    return true;
}

void ExpertTier::grow_start() {
    if (ext_per_layer_ > 0 || ext_n_ < 1 || per_layer_ >= n_expert_ || !cache_.valid() || !base_ready()) return;
    const int64_t n = ext_n_;
    std::vector<int64_t> slot_bytes;
    std::vector<uint64_t> caps;
    bool any_tiered = false;
    if (any_per_expert()) {
        std::vector<SlotClass> cls;
        for (int l = 0; l < n_layers_; ++l) {
            const uint64_t max_b = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
            plan_ext_classes(l, n, cls);
            if (cls.size() > 1 || (!cls.empty() && cls[0].cap < max_b)) any_tiered = true;
            for (const SlotClass& sc : cls)
                for (int64_t j = 0; j < sc.count; ++j) {
                    slot_bytes.push_back((int64_t) sc.cap);
                    caps.push_back(sc.cap);
                }
        }
    } else {
        for (int l = 0; l < n_layers_; ++l)
            for (int64_t s = 0; s < n; ++s) slot_bytes.push_back((int64_t) s_.layers[(size_t) l].blob_bytes);
    }
    std::string err;
    if (!open_extension(slot_bytes, err)) {
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier cannot take back its %lld slots per layer beside the prompt workspaces: %s",
                          (long long) n, err.c_str());
        return;
    }
    ext_zero_pending_ = true;
    ext_per_layer_ = n;
    ext_cap_ = any_tiered ? std::move(caps) : std::vector<uint64_t>{};
    owner_.resize((size_t) slot_total(), -1);
    busy_.resize((size_t) slot_total(), 0);
    basalt::log::info(s_.area.c_str(), "VRAM expert tier %lld of %d experts per layer (%lld beside the prompt workspaces)",
                 (long long) (per_layer_ + n), n_expert_, (long long) per_layer_);
    if (direct_vram_ssd_) seed_direct_ext();
    else if (recalled()) restore_enqueue(true);   // what a shrink or lend took off the card goes back first
    else seed_copies_enqueue(n, /*base_shares=*/false);
}

bool ExpertTier::grow_finish() { return bulk_late_ ? true : finish_bulk(); }

void ExpertTier::grow() {
    grow_start();
    grow_finish();
}

uint64_t ExpertTier::closed_wanted(uint64_t free_bytes) const {
    uint64_t closed = 0;
    const bool tiered_copies = homes_.main == 0 && any_per_expert();
    if (lent_per_layer_ > 0) {
        const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
        closed += tiered_copies ? tiered_base_bytes(want) : (uint64_t) want * one_each_;
    } else if (partial_lend() && cache_.mapped_bytes() < cache_.full_bytes()) {
        closed += (uint64_t) (cache_.full_bytes() - cache_.mapped_bytes());
    } else if (per_layer_ < planned_per_layer_) {
        closed += tiered_copies ? (tiered_base_bytes(planned_per_layer_) - tiered_base_bytes(per_layer_))
                                : (uint64_t) (planned_per_layer_ - per_layer_) * one_each_;
    }
    if (ext_per_layer_ == 0 && ext_n_ > 0)
        closed += any_per_expert() ? tiered_ext_bytes(ext_n_) : (uint64_t) ext_n_ * one_each_;
    if (!kept_direct_.empty()) closed -= std::min(closed, (uint64_t) ext_.mapped_bytes());
    if (closed == 0) return 0;
    return closed + free_floor_ > free_bytes ? closed + free_floor_ - free_bytes : 0;
}

void ExpertTier::set_free_floor(int64_t mib) { free_floor_ = mib < 0 ? start_floor_ : (uint64_t) mib << 20; }

}  // namespace basalt::core
