// src/core/expert_tier_lend.cpp - what a prompt borrows from the VRAM expert tier and gives back:
// keeping the hottest slots, lending the base or ext_ tail, and reclaiming.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/deferred_restore.hpp"
#include "basalt/core/ram_classes.hpp"
#include "basalt/core/device.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

namespace {

// A bounded loan comes back as far as the free memory reaches, and each later reclaim tries for the rest: expected, so a part
// or nothing coming back is info. Only a grow that fails is a warning.
void log_take_back(const char* area, const char* kind, int64_t gained, int64_t lent, uint64_t free_b, bool ok, const std::string& why) {
    if (ok && gained >= lent) return;
    (ok ? basalt::log::info : basalt::log::warn)(area, "VRAM expert tier takes back %.2f of its %.2f GiB %s (%lld MiB free)%s%s",
                                                 (double) gained / 1073741824.0, (double) lent / 1073741824.0, kind,
                                                 (long long) (free_b >> 20), ok ? "" : ": ", why.c_str());
}

}  // namespace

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
        for (int64_t s = nb + ext_lo(l); s < nb + ext_lo(l) + ext_live_n(l); ++s)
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
        for (int64_t s = nb + ext_lo(l); s < nb + ext_lo(l) + ext_live_n(l); ++s) drop(s);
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

bool ExpertTier::can_lend_ext() const {
    return !tier_failed_ && s_.weight_home_copies && ext_per_layer_ > 0 && ext_lent_bytes_ == 0 && lent_bytes_ == 0 &&
           !ext_phys_.empty() && homes_.main > 0 && homes_.file == 0 && peers_.empty() && !direct_vram_ssd_ &&
           !s_.shared_pool && !s_.diag_tier_frozen && s_.diag_tier_ram < 0 && s_.diag_tier_vram < 0 &&
           cap_per_layer_ < 0 && exact_per_layer_ <= 0 && !any_per_expert() && ext_.valid();
}

int ExpertTier::most_off_without_ext(int main_layers) const {
    const int ml = std::clamp(main_layers, 0, n_layers_);
    int most = 0;
    for (int l = 0; l < ml; ++l) {
        const int64_t blo = base_lo_[(size_t) l], bn = live_n(l);
        int res_base = 0;
        for (int64_t s = blo; s < blo + bn; ++s)
            if (owner_[(size_t) s] >= 0) ++res_base;
        most = std::max(most, std::max(0, n_expert_ - res_base));
    }
    return most;
}

bool ExpertTier::lend_ext(uint64_t base_need, int main_layers, uint64_t slot_bytes, int stage_cap) {
    if (!can_lend_ext() || slot_bytes == 0) return false;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    settle();
    if (tier_failed_) return false;

    const int64_t nb = base_slots();
    const int64_t ne = ext_slots();
    if (ne < 1 || (int64_t) ext_phys_.size() != ne) return false;
    const int ml = std::clamp(main_layers, 1, n_layers_);

    std::vector<int> phys_layer((size_t) ne, 0);
    std::vector<int64_t> keep((size_t) n_layers_, 0), occ((size_t) n_layers_, 0), res_base((size_t) ml, 0);
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t xl = ext_lo(l), xn = ext_n(l);
        keep[(size_t) l] = xn;
        for (int64_t k = 0; k < xn; ++k) {
            phys_layer[(size_t) ext_phys_[(size_t) (xl + k)]] = l;
            if (owner_[(size_t) (nb + xl + k)] >= 0) ++occ[(size_t) l];
        }
        if (l < ml) {
            const int64_t blo = base_lo_[(size_t) l], bn = live_n(l);
            for (int64_t s = blo; s < blo + bn; ++s)
                if (owner_[(size_t) s] >= 0) ++res_base[(size_t) l];
        }
    }

    // Dry-run decreasing physical cut K from ne-1 down to 0 so the deepest depth-interleaved slots
    // (starting with extra weighted tail slots) shed first and no D2D/state mutation runs unless a cut fits.
    constexpr uint64_t kStageRoom = 32ull << 20;
    const uint64_t ext_payload = (uint64_t) ext_.bytes();
    int64_t best_K = -1;
    uint64_t best_loan = 0, best_guard_off = 0;
    std::vector<int64_t> best_keep;
    for (int64_t K = ne - 1; K >= 0; --K) {
        const int pl = phys_layer[(size_t) K];
        --keep[(size_t) pl];
        if (owner_[(size_t) (nb + ext_lo(pl) + keep[(size_t) pl])] >= 0) --occ[(size_t) pl];
        const uint64_t guard_off = (uint64_t) ext_.bytes_of(K);
        const uint64_t guard = K > 0 ? (uint64_t) ExpertCache::kReadPast : 0;
        const uint64_t loan_off = guard_off + guard;
        if (loan_off >= ext_payload) continue;
        const uint64_t loan = ext_payload - loan_off;
        int64_t most_K = 0;
        for (int l = 0; l < ml; ++l) {
            const int64_t off = std::max<int64_t>(0, (int64_t) n_expert_ - res_base[(size_t) l] - occ[(size_t) l]);
            most_K = std::max(most_K, off);
        }
        const int64_t stage_K = stage_cap > 0 ? std::min<int64_t>(most_K, stage_cap) : most_K;
        const uint64_t staging_K = 2ull * (uint64_t) stage_K * slot_bytes;
        const uint64_t total_need_K = base_need + staging_K;
        const uint64_t min_contig_K = stage_K > 0 ? staging_K + kStageRoom : 0;
        const uint64_t avail = free_b + loan > free_floor_ ? free_b + loan - free_floor_ : 0;
        const uint64_t beside = avail > loan ? avail - loan : 0;
        const uint64_t need_K =
            beside + free_floor_ >= min_contig_K ? total_need_K : std::max(total_need_K, beside + min_contig_K);
        if (avail >= need_K) {
            best_K = K;
            best_loan = loan;
            best_guard_off = guard_off;
            best_keep = keep;
            break;
        }
    }
    if (best_K < 0) return false;

    // Build updated recall lists (all heap allocations) BEFORE mutating GPU guard bytes or residency state.
    std::vector<std::vector<int32_t>> next_recall = recall_;
    if (next_recall.empty()) next_recall.resize((size_t) n_layers_);
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t xlo = nb + ext_lo(l), kl = best_keep[(size_t) l], xn = ext_n(l);
        if (kl < xn) {
            std::vector<int32_t>& r = next_recall[(size_t) l];
            for (int64_t s = xlo + kl; s < xlo + xn; ++s) {
                const int32_t o = owner_[(size_t) s];
                if (o >= 0 && std::find(r.begin(), r.end(), o) == r.end()) r.push_back(o);
            }
            const size_t base = (size_t) l * n_expert_;
            std::stable_sort(r.begin(), r.end(), [&](int32_t a, int32_t b) {
                return core::policy::copy_first(ram_homed(l, a), stamp_[base + a], ram_homed(l, b), stamp_[base + b]);
            });
        }
    }

    if (best_K > 0) {
        const cudaError_t me =
            cudaMemsetAsync(ext_.device_slot(0) + best_guard_off, 0, (size_t) ExpertCache::kReadPast, copy_stream_);
        const cudaError_t se = me == cudaSuccess ? cudaStreamSynchronize(copy_stream_) : me;
        if (se != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier ext guard zero: %s", cudaGetErrorString(se));
            tier_failed_ = true;
            return false;
        }
    }
    // No-throw metadata commit after guard zero succeeds.
    recall_ = std::move(next_recall);
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t xlo = nb + ext_lo(l), kl = best_keep[(size_t) l], xn = ext_n(l);
        for (int64_t s = xlo + kl; s < xlo + xn; ++s) {
            const int32_t o = owner_[(size_t) s];
            if (o >= 0) {
                res_[(size_t) l * n_expert_ + o] = -1;
                owner_[(size_t) s] = -1;
            }
        }
    }
    ext_live_ = std::move(best_keep);
    ext_lent_bytes_ = best_loan;
    ++backing_epoch_;
    basalt::log::info(s_.area.c_str(), "VRAM expert tier lends %.2f GiB of copies: %lld of %lld copy slots stay",
                      (double) best_loan / 1073741824.0, (long long) best_K, (long long) ne);
    return true;
}

bool ExpertTier::lend_unique(uint64_t miss) {
    if (tier_failed_ || unique_swap_ <= 0 || homes_.main <= 0 || homes_.file <= 0) return false;
    if (miss == 0) return true;
    // Drain claims, peer moves and reads before touching slots: a lent home must not be the target of an in-flight
    // move or a slot being written when it is copied out.
    settle();
    if (tier_failed_) return false;
    if (!pending_.empty() || !peer_moves_.empty() || !queue_.empty()) {
        basalt::log::error(s_.area.c_str(), "tier unique lend with expert moves still pending");
        tier_failed_ = true;
        return false;
    }
    for (const UniqueLent& u : unique_lent_) {
        const size_t idx = (size_t) u.layer * n_expert_ + (size_t) u.expert;
        if (ram_idx_[idx] != u.place || !unique_leased_[idx]) {
            basalt::log::error(s_.area.c_str(), "tier unique lend invariant lost (layer %d expert %d)", u.layer, u.expert);
            tier_failed_ = true;
            return false;
        }
    }
    const int64_t seg = cache_.segment_bytes();
    if (seg <= 0 || phys_.empty()) return false;
    const int64_t mapped = cache_.mapped_bytes();
    const int64_t mapped_slots = cache_.slots_within(mapped);
    // The keep boundary is a prefix of the arena; its tail is the deepest slot of every layer in turn. Keep the most
    // slots that still free `miss`, but never more per layer than the runway's places hold: a request larger than the
    // runway can lend is lent in part, and the caller plans its chunk from the room that freed.
    int64_t keep_b = (mapped - (int64_t) ((miss + (uint64_t) seg - 1) / (uint64_t) seg) * seg) / seg * seg;
    if (keep_b < seg) keep_b = seg;
    std::vector<int> moved;
    uint64_t freed = 0;
    int64_t kept_slots = 0;
    for (;;) {
        kept_slots = cache_.slots_within(keep_b);
        moved.assign((size_t) n_layers_, 0);
        freed = 0;
        bool fits = true;
        for (int l = 0; l < n_layers_ && fits; ++l) {
            const int64_t lo = base_lo_[(size_t) l];
            for (int64_t s = lo; s < lo + base_n(l); ++s) {
                if ((int64_t) phys_[(size_t) s] < kept_slots) continue;
                const int32_t e = owner_[(size_t) s];
                if (e < 0 || busy_[(size_t) s]) continue;
                if (++moved[(size_t) l] > (int) unique_swap_places_[(size_t) l].size()) {
                    fits = false;
                    break;
                }
                freed += blob_bytes_at(l, e);
            }
        }
        if (fits) break;
        if (keep_b >= mapped) return false;   // not even the deepest slots fit their places: lend nothing
        keep_b += seg;
        if (keep_b > mapped) keep_b = mapped;
    }
    if (freed == 0 || kept_slots >= mapped_slots) return false;
    const size_t old_n = unique_lent_.size();
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t lo = base_lo_[(size_t) l];
        for (int64_t s = lo; s < lo + base_n(l); ++s) {
            if ((int64_t) phys_[(size_t) s] < kept_slots) continue;
            const int32_t e = owner_[(size_t) s];
            if (e < 0 || busy_[(size_t) s]) continue;
            const uint64_t bytes = blob_bytes_at(l, e);
            auto& swap = unique_swap_places_[(size_t) l];
            const size_t pick = core::policy::pick_tightest_place(swap, bytes, [&](int32_t p) { return place_cap(l, p); });
            if (pick >= swap.size()) {
                (void) cudaStreamSynchronize(copy_stream_);
                while (unique_lent_.size() > old_n) {
                    const UniqueLent u = unique_lent_.back();
                    unique_lent_.pop_back();
                    unique_swap_places_[(size_t) u.layer].push_back(u.place);
                }
                return false;
            }
            const int32_t place = swap[pick];
            swap.erase(swap.begin() + (ptrdiff_t) pick);
            if (const cudaError_t ce = cudaMemcpyAsync(place_ptr(l, place, e), slot_ptr((int32_t) s), (size_t) bytes,
                                                       cudaMemcpyDeviceToHost, copy_stream_); ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier unique lend copy: %s", cudaGetErrorString(ce));
                tier_failed_ = true;
                return false;
            }
            unique_lent_.push_back({l, e, (int32_t) s, place});
        }
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier unique lend sync: %s", cudaGetErrorString(ce));
        tier_failed_ = true;
        return false;
    }
    for (const UniqueLent& u : unique_lent_) {
        const size_t idx = (size_t) u.layer * n_expert_ + (size_t) u.expert;
        owner_[(size_t) u.slot] = -1;
        res_[idx] = -1;
        ram_idx_[idx] = u.place;
        unique_leased_[idx] = 1;
    }
    std::string err;
    ++backing_epoch_;
    if (!cache_.shrink(keep_b, err)) {
        basalt::log::error(s_.area.c_str(), "tier unique lend shrink: %s", err.c_str());
        tier_failed_ = true;
        return false;
    }
    count_live();
    const bool complete = freed >= miss;
    basalt::log::info(s_.area.c_str(), "VRAM expert tier lends %.2f GiB of unique homes to RAM; %zu homes stay off-card%s",
                      (double) freed / 1073741824.0, unique_lent_.size(),
                      complete ? "" : " (short of the prompt's ask; the chunk plans from what freed)");
    return !unique_lent_.empty();
}

bool ExpertTier::restore_unique_lent(std::string& err) {
    if (unique_lent_.empty()) return true;
    settle();
    if (tier_failed_) {
        err = s_.name + ": the VRAM expert tier could not be restored safely";
        return false;
    }
    if (!pending_.empty() || !peer_moves_.empty() || !queue_.empty()) {
        tier_failed_ = true;
        err = s_.name + ": cannot restore unique homes while expert moves are pending";
        return false;
    }
    for (const UniqueLent& u : unique_lent_) {
        const size_t idx = (size_t) u.layer * n_expert_ + (size_t) u.expert;
        if (ram_idx_[idx] != u.place || !unique_leased_[idx]) {
            basalt::log::error(s_.area.c_str(), "tier unique restore invariant lost (layer %d expert %d)", u.layer, u.expert);
            tier_failed_ = true;
            err = s_.name + ": lent unique home state is inconsistent";
            return false;
        }
    }
    if (cache_.mapped_bytes() < cache_.full_mapped_bytes()) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
        const bool v8_tier = any_per_expert();
        const uint64_t mod_room = (v8_tier && token_ > 0) ? std::min<uint64_t>(modules_, 128ull << 20) : modules_;
        const uint64_t reclaim_room = homes_.main > 0 ? reserve_ : (mod_room > 0 ? std::min(reserve_, mod_room) : reserve_);
        const uint64_t keep = (v8_tier && token_ > 0) ? std::max(free_floor_, reclaim_room) : (reclaim_room + free_floor_);
        const int64_t mapped = cache_.mapped_bytes(), lent = cache_.full_mapped_bytes() - mapped;
        const bool all = free_b >= keep + (uint64_t) lent;
        const int64_t room = all ? lent : free_b > keep ? (int64_t) (free_b - keep) : 0;
        if (room > 0) {
            std::string e;
            ++backing_epoch_;
            const bool ok = cache_.grow(all ? INT64_MAX : mapped + room, e);
            count_live();
            if (!ok) basalt::log::warn(s_.area.c_str(), "VRAM expert tier partially takes back unique homes: %s", e.c_str());
        }
    }
    const int64_t mapped_slots = cache_.slots_within(cache_.mapped_bytes());
    std::vector<UniqueLent> restoring, pending;
    restoring.reserve(unique_lent_.size());
    for (const UniqueLent& u : unique_lent_) {
        if (phys_[(size_t) u.slot] < mapped_slots) restoring.push_back(u);
        else pending.push_back(u);
    }
    if (restoring.empty()) {
        unique_lent_ = std::move(pending);
        return true;
    }
    for (const UniqueLent& u : restoring) {
        const uint64_t bytes = blob_bytes_at(u.layer, u.expert);
        if (const cudaError_t ce = cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(u.slot)), place_ptr(u.layer, u.place, u.expert),
                                                   (size_t) bytes, cudaMemcpyHostToDevice, copy_stream_); ce != cudaSuccess) {
            err = s_.name + ": failed to restore a lent unique home: " + cudaGetErrorString(ce);
            tier_failed_ = true;
            return false;
        }
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess) {
        err = s_.name + ": failed to synchronize lent unique homes: " + cudaGetErrorString(ce);
        tier_failed_ = true;
        return false;
    }
    for (const UniqueLent& u : restoring) {
        const size_t idx = (size_t) u.layer * n_expert_ + (size_t) u.expert;
        owner_[(size_t) u.slot] = u.expert;
        res_[idx] = u.slot;
        ram_idx_[idx] = -1;
        unique_leased_[idx] = 0;
        unique_swap_places_[(size_t) u.layer].push_back(u.place);
    }
    unique_lent_ = std::move(pending);
    if (!unique_lent_.empty())
        basalt::log::info(s_.area.c_str(), "VRAM expert tier takes back %zu of its lent unique homes; %zu stay in RAM places",
                          restoring.size(), unique_lent_.size());
    return true;
}

bool ExpertTier::lend(uint64_t bytes, bool scratch, uint64_t preserve, int staged_layers) {
    if (tier_failed_ || (!scratch && lent_bytes_) || ext_lent_bytes_ || !partial_lend() || lent_per_layer_ > 0 ||
        !cache_.valid())
        return false;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    free_b += lent_bytes_;
    if (uses_unique_homes()) {
        // Unique homes have no RAM copy: the generic copies lend would drop them off the card with nowhere to go.
        // Only the RAM runway lends them, and without one the prompt keeps its chunk beside the homes instead.
        if (unique_swap_ <= 0 || homes_.file <= 0) return false;
        const uint64_t need = bytes + free_floor_ > free_b ? bytes + free_floor_ - free_b : 0;
        return lend_unique(need);
    }
    return core::lend_with_deferred_cancel(
        has_deferred_restore(), [&] { return finish_deferred_restore(/*cancel_queued=*/true); },
        [&] { return free_b >= bytes + free_floor_; },
        [&] { return lend_bytes(bytes + free_floor_ - free_b, scratch, preserve, staged_layers); });
}

bool ExpertTier::lend_bytes(uint64_t miss, bool scratch, uint64_t preserve, int staged_layers) {
    if (tier_failed_ || (!scratch && lent_bytes_) || ext_lent_bytes_ || !partial_lend() || lent_per_layer_ > 0 ||
        !cache_.valid() || miss > INT64_MAX)
        return false;
    if (has_deferred_restore() && !finish_deferred_restore(/*cancel_queued=*/true)) return false;
    if (!miss) return true;
    const uint64_t beside = ext_per_layer_ ? (uint64_t) ext_.mapped_bytes() : 0;
    // Fast path: when ext_ is VMM-segmented and its mapped bytes cover `miss`, unmap only the exact tail segments
    // needed from ext_ while keeping the hottest ext_ prefix and all base slots untouched.
    if (!lent_bytes_ && ext_partial_lend() && beside > 0 && miss <= beside) {
        const int64_t ext_mapped = ext_.mapped_bytes();
        const int64_t eseg = ext_.segment_bytes();
        const int64_t keep_ext_b = (eseg > 0 && ext_mapped > (int64_t) miss)
            ? (ext_mapped - (int64_t) miss) / eseg * eseg
            : 0;
        std::vector<int64_t> keep_ext((size_t) n_layers_);
        const int64_t kept_ext_slots = ext_.slots_within(keep_ext_b);
        for (int l = 0; l < n_layers_; ++l) {
            int64_t k = 0;
            while (k < ext_live_n(l) && ext_phys_[(size_t) (ext_lo(l) + k)] < kept_ext_slots) ++k;
            keep_ext[(size_t) l] = k;
        }
        settle();
        const int64_t had = slots();
        keep_hottest_ext(keep_ext);
        if (tier_failed_) return false;
        std::string e;
        ++backing_epoch_;
        const bool ok = ext_.shrink(keep_ext_b, e);
        count_ext_live();
        if (!ok) {
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not partially lend ext slots: %s", e.c_str());
            return false;
        }
        basalt::log::info(s_.area.c_str(), "VRAM expert tier partially lends %.2f GiB from elastic ext: %lld of its %lld slots stay",
                          (double) (ext_mapped - ext_.mapped_bytes()) / 1073741824.0, (long long) slots(), (long long) had);
        return true;
    }
    if (live_.empty()) return false;   // base arena is unsegmented (homes_.main > 0) and miss exceeds ext_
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
    const bool reuse = scratch && keep_b < mapped && cache_.mapped_bytes() >= cache_.full_mapped_bytes();
    const uint8_t* save_end = reuse ? cache_.device_slot(0) + keep_b + std::min<uint64_t>(preserve, mapped - keep_b) : nullptr;
    keep_hottest(keep, save_end, staged_layers);
    if (tier_failed_) return false;
    if (ext_partial_lend()) {
        if (ext_.mapped_bytes() > 0) {
            std::string ee;
            ++backing_epoch_;
            const bool ok = ext_.shrink(0, ee);
            count_ext_live();
            if (!ok) {
                basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not lend ext slots: %s", ee.c_str());
                return false;
            }
        }
    } else {
        shrink();
    }
    if (reuse) {
        // The caller can write the very same pages. keep_hottest has removed the owners in the
        // tail and synchronized their copies. The shorter live prefixes exclude it from placement.
        ++backing_epoch_;
        live_ = std::move(keep);
        lent_bytes_ += (uint64_t) (mapped - keep_b);
    } else if (keep_b < mapped) {
        std::string e;
        ++backing_epoch_;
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
    const int64_t base_cap = cache_.full_mapped_bytes();
    const int64_t max_boundary = base_cap + (ext_partial_lend() ? ext_.full_mapped_bytes() : 0);
    if (tier_failed_ || lent_bytes_ || ext_lent_bytes_ || !partial_lend() || boundary < mapped_base() || boundary > max_boundary) {
        err = s_.name + ": invalid expert cache boundary";
        return false;
    }
    if (boundary == mapped_base()) {
        if (has_deferred_restore() && !finish_deferred_restore(/*cancel_queued=*/false)) {
            err = s_.name + ": failed to finish restoring the VRAM expert tier";
            return false;
        }
        return true;
    }
    settle();
    const int64_t want_base = std::min(boundary, base_cap);
    if (!live_.empty() && want_base > cache_.mapped_bytes()) {
        std::string why;
        ++backing_epoch_;
        const bool full = cache_.grow(want_base, why);
        count_live();
        if (!full) basalt::log::warn(s_.area.c_str(), "partial expert cache restore: %s", why.c_str());
    }
    bool ext_tail_zeroed = false;
    bool ext_grew = false;
    if (ext_partial_lend() && boundary > base_cap && cache_.mapped_bytes() >= base_cap) {
        const int64_t want_ext = boundary - base_cap;
        const int64_t prev_ext = ext_.mapped_bytes();
        const int64_t prev_slots = ext_.slots();
        if (want_ext > prev_ext) {
            std::string why;
            ++backing_epoch_;
            const bool full = ext_.grow(want_ext, why);
            count_ext_live();
            const int64_t now_ext = ext_.mapped_bytes();
            ext_grew = now_ext > prev_ext;
            if (ext_grew && ext_.slots() > 0) {
                uint8_t* p0 = ext_.device_slot(0);
                const int64_t zero_from = prev_slots > 0 ? prev_ext : 0;
                if (p0 && cudaMemsetAsync(p0 + zero_from, 0, (size_t) (now_ext - zero_from), copy_stream_) != cudaSuccess) {
                    err = s_.name + ": cannot zero reclaimed ext tail";
                    return false;
                }
                ext_tail_zeroed = (p0 != nullptr);
            }
            if (!full) basalt::log::warn(s_.area.c_str(), "partial expert cache ext restore: %s", why.c_str());
        }
    }
    if (!restore(false)) {
        err = s_.name + ": failed to refill the expert cache";
        return false;
    }
    if (copies_from_file() && ext_grew) seed_direct_ext();
    if (ext_tail_zeroed && cudaStreamSynchronize(copy_stream_) != cudaSuccess) {
        err = s_.name + ": cannot sync reclaimed ext tail zeroing";
        return false;
    }
    return true;
}

// The slots a prompt borrowed come back at the size planned at the start, or as many as the card holds above the tier's
// room and the reserve when what the prompt left (caches that grew) takes some of theirs; a later reclaim opens the
// planned size again once it fits.
bool ExpertTier::reclaim(std::string& err, bool restore_lent, bool* no_room, bool defer_peer) {
    if (no_room) *no_room = false;
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    if (!defer_peer && has_deferred_restore() && !finish_deferred_restore(/*cancel_queued=*/false)) {
        err = s_.name + ": failed to finish restoring the VRAM expert tier";
        return false;
    }
    if (!unique_lent_.empty()) {
        if (!restore_unique_lent(err)) return false;
        return true;
    }
    if (lent_bytes_) {
        ++backing_epoch_;
        lent_bytes_ = 0;
        count_live();
        if (restore_lent && !restore(false, defer_peer)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
        return true;
    }
    if (ext_lent_bytes_) {
        settle();
        if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
        const uint64_t tail_bytes = ext_lent_bytes_;
        uint8_t* tail_ptr = ext_.device_slot(0) + (ext_.bytes() - tail_bytes);
        if (const cudaError_t ce = cudaMemsetAsync(tail_ptr, 0, (size_t) tail_bytes, copy_stream_); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier ext reclaim zero: %s", cudaGetErrorString(ce));
            tier_failed_ = true;
            err = s_.name + ": failed to clear returned VRAM expert slots";
            return false;
        }
        ext_lent_bytes_ = 0;
        ext_live_.clear();
        ext_loan_zero_pending_ = true;
        ++backing_epoch_;
        if (restore_lent && s_.refill_beside_windows && !reads_.is_open()) {
            refill_ = true;
            if (!finish_bulk()) {
                err = s_.name + ": failed to clear returned VRAM expert slots";
                return false;
            }
        } else if (restore_lent) {
            if (!restore(true)) {
                tier_failed_ = true;
                err = s_.name + ": failed to restore the VRAM expert tier";
                return false;
            }
        } else {
            ext_loan_zero_pending_ = false;
            if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier ext reclaim sync: %s", cudaGetErrorString(ce));
                tier_failed_ = true;
                err = s_.name + ": failed to synchronize returned VRAM expert slots";
                return false;
            }
        }
        return true;
    }
    // A copies-only tier (homes_.main == 0) has no fixed homes that prompts must fit beside: prompts borrow/lend from
    // this arena directly, so reclaiming down to modules_ + free_floor_ keeps expert slots alive without starving CUDA
    // graph capture or kernel module loading when vram-reserve-mib is 0. On v8 tiered caches, once decode has started
    // (token_ > 0), modules and graphs are already resident, so 128 MiB of scratch headroom above free_floor_ suffices.
    const bool v8_tier = any_per_expert();
    const uint64_t mod_room = (v8_tier && token_ > 0) ? std::min<uint64_t>(modules_, 128ull << 20) : modules_;
    const uint64_t reclaim_room = homes_.main > 0 ? reserve_ : (mod_room > 0 ? std::min(reserve_, mod_room) : reserve_);
    const bool base_partial = !live_.empty() && lent_per_layer_ == 0 && cache_.mapped_bytes() < cache_.full_mapped_bytes();
    const bool ext_partial = ext_partial_lend() && lent_per_layer_ == 0 && ext_.mapped_bytes() < ext_.full_mapped_bytes();
    if (base_partial || ext_partial) {   // a bounded lend: map the unmapped tail(s) again
        const uint64_t keep = (v8_tier && token_ > 0) ? std::max(free_floor_, reclaim_room) : (reclaim_room + free_floor_);
        if (base_partial) {
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (!core::device_memory(-1, free_b, total_b, why)) {
                err = s_.name + ": cannot query the free device memory: " + why;
                return false;
            }
            const int64_t mapped = cache_.mapped_bytes(), lent = cache_.full_mapped_bytes() - mapped;
            const bool all = free_b >= free_floor_ + (uint64_t) lent;
            const int64_t room = all ? lent : free_b > keep ? (int64_t) (free_b - keep) : 0;
            std::string e;
            ++backing_epoch_;
            const bool ok = cache_.grow(all ? INT64_MAX : mapped + room, e);
            count_live();
            log_take_back(s_.area.c_str(), "lent", cache_.mapped_bytes() - mapped, lent, free_b, ok, e);
        }
        bool ext_tail_zeroed = false;
        if (ext_partial && cache_.mapped_bytes() >= cache_.full_mapped_bytes()) {
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (!core::device_memory(-1, free_b, total_b, why)) {
                err = s_.name + ": cannot query the free device memory: " + why;
                return false;
            }
            const int64_t mapped = ext_.mapped_bytes(), lent = ext_.full_mapped_bytes() - mapped;
            const int64_t prev_slots = ext_.slots();
            const bool all = free_b >= free_floor_ + (uint64_t) lent;
            const int64_t room = all ? lent : free_b > keep ? (int64_t) (free_b - keep) : 0;
            std::string e;
            ++backing_epoch_;
            const bool ok = ext_.grow(all ? INT64_MAX : mapped + room, e);
            count_ext_live();
            const int64_t now_mapped = ext_.mapped_bytes();
            if (now_mapped > mapped && ext_.slots() > 0) {
                uint8_t* p0 = ext_.device_slot(0);
                const int64_t zero_from = prev_slots > 0 ? mapped : 0;
                if (p0 && cudaMemsetAsync(p0 + zero_from, 0, (size_t) (now_mapped - zero_from), copy_stream_) != cudaSuccess) {
                    err = s_.name + ": cannot zero reclaimed ext tail";
                    return false;
                }
                ext_tail_zeroed = (p0 != nullptr);
            }
            log_take_back(s_.area.c_str(), "ext lent", now_mapped - mapped, lent, free_b, ok, e);
        }
        if (restore_lent && fill_reads_.is_open()) {
            seed_direct_ext();   // from recall_, then the profile: no RAM to restore from
        } else if (restore_lent) {
            if (!restore(true)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
        } else if (uses_unique_homes() && homes_.file > 0) {
            if (!restore(false)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
        }
        if (ext_tail_zeroed && cudaStreamSynchronize(copy_stream_) != cudaSuccess) {
            err = s_.name + ": cannot sync reclaimed ext tail zeroing";
            return false;
        }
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
        basalt::log::info(s_.area.c_str(), "VRAM expert tier takes back %lld of its %lld slots per layer (%lld MiB free)", (long long) n,
                          (long long) want, (long long) (free_b >> 20));
    return true;
}

void ExpertTier::refill(int n) {
    if (!refill_ || tier_failed_ || ext_per_layer_ <= 0 || ext_lent_bytes_ > 0 || recall_.empty()) return;
    const int64_t nb = base_slots();
    const auto owned = [&](int l, int e) {   // resident, or on its way to a slot
        if (res_[(size_t) l * n_expert_ + e] >= 0) return true;
        const auto in = [&](int64_t lo, int64_t c) {
            return std::find(owner_.begin() + lo, owner_.begin() + lo + c, e) != owner_.begin() + lo + c;
        };
        return in(base_lo_[(size_t) l], live_n(l)) || in(nb + ext_lo(l), ext_live_n(l));
    };
    n -= (int) queue_.size();
    // One expert a layer and round, so that every layer's most recently used come first. A layer is done when it has no
    // expert or no free slot left; what use brought in meanwhile stays.
    int done = 0;
    for (; n > 0 && done < n_layers_; refill_at_ = (refill_at_ + 1) % n_layers_) {
        std::vector<int32_t>& r = recall_[(size_t) refill_at_];
        size_t i = 0;
        while (i < r.size() && (!pinned(refill_at_, r[i]) || owned(refill_at_, r[i]))) ++i;
        const bool put = i < r.size() && bulk_place(refill_at_, r[i], stamp_[(size_t) refill_at_ * n_expert_ + r[i]]);
        if (i < r.size() && !put) r.clear();
        else r.erase(r.begin(), r.begin() + (ptrdiff_t) std::min(i + 1, r.size()));
        if (put) --n, done = 0;
        else ++done;
    }
    refill_ = done < n_layers_;
}

}  // namespace basalt::core
