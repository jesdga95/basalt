// src/core/expert_tier_lookup.cpp - the routed-expert tiers' work of a token: the landing of the copies in flight, the
// lookup of a layer's picks, the CPU rows, and the claims, fetches and promotions of copies.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/lab_clock.hpp"
#include "basalt/core/ram_classes.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "expert_tier_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

const uint8_t* ExpertTier::blob_of(int layer, int e) const {
    const int32_t r = ram_idx_[(size_t) layer * n_expert_ + e];
    if (r >= 0) return ram_ptr(layer, e);
    return file_.data() + blob_off_at(layer, e);
}

const uint8_t* ExpertTier::slot_ptr(int32_t slot) const {
    const int64_t nb = base_slots();
    if (slot < nb) {
        const auto place = phys_.empty() ? slot : phys_[(size_t) slot];
        auto* p = cache_.device_slot(place);
        return p && !slot_prefix_.empty() ? p + slot_prefix_[place] : p;
    }
    const int32_t es = (int32_t) (slot - nb);
    const auto& ep = !ext_phys_.empty() ? ext_phys_ : direct_phys_;
    return ext_.device_slot(ep.empty() ? es : ep[(size_t) es]);
}

void ExpertTier::apply(const Pending& p) {
    const size_t in = (size_t) p.layer * n_expert_ + p.expert;
    res_[in] = p.slot;
    busy_[(size_t) p.slot] = 0;
    free_events_.push_back(p.event);
    if (p.stage >= 0) free_stage_.push_back(p.stage);
    if (p.kept) {   // lab: LAB_SWAP: what left the card is in RAM now, unless it was read again meanwhile; the one that came keeps its own place until that is needed
        const size_t out = (size_t) p.layer * n_expert_ + p.out;
        if (ram_idx_[out] < 0 && res_[out] < 0) {
            ram_idx_[out] = p.place;
            ++swapped_;
        } else {
            if (vacant_ram_.empty()) vacant_ram_.resize((size_t) n_layers_);
            vacant_ram_[(size_t) p.layer].push_back(p.place);
        }
        return;
    }
    if (p.out >= 0) {   // the home that left has its RAM place, and the one that came gives its own up
        ram_idx_[(size_t) p.layer * n_expert_ + p.out] = p.place;
        if (ram_idx_[in] >= 0) free_places_[(size_t) p.layer].push_back(ram_idx_[in]);
        ram_idx_[in] = -1;
    }
}

void ExpertTier::apply(const PeerMove& m) {
    const size_t base = (size_t) m.layer * n_expert_;
    core::PeerExperts* p = peers_[(size_t) m.card].get();   // m.slot is that card's local slot
    p->admit(m.layer, m.out, -1);
    p->admit(m.layer, m.in, m.slot);
    ram_idx_[base + m.out] = m.place;
    if (m.upgrade_hint) last_miss_[base + m.out] = token_ + 1;
    if (ram_idx_[base + m.in] >= 0) free_places_[(size_t) m.layer].push_back(ram_idx_[base + m.in]);
    ram_idx_[base + m.in] = -1;
    // A rebalanced expert moving from a main-card copy into the peer clears its main copy once resident on the peer.
    const int32_t ms = res_[base + m.in];
    if (ms >= 0) {
        res_[base + m.in] = -1;
        if (!busy_[(size_t) ms] && owner_[(size_t) ms] == m.in) owner_[(size_t) ms] = -1;
    }
}

// A layer's copies were claimed after its last lookup and before anything else reads its places: they land together,
// in the order they were claimed, before its next lookup.
void ExpertTier::land(int layer) {
    finish_bulk();
    if (tier_failed_) return;
    if (lands_late()) return land_arrived(layer);
    issue(layer, 0);
    if (tier_failed_) return;
    // Every copy is waited for before any expert takes its place: after a failed wait, land_all() drops them all.
    for (const Pending& p : pending_) {
        if (p.layer != layer) continue;
        if (const cudaError_t ce = cudaEventSynchronize(events_[(size_t) p.event]); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier land layer %d sync: %s", layer, cudaGetErrorString(ce));
            tier_failed_ = true;
            return;
        }
    }
    for (const PeerMove& m : peer_moves_) {
        std::string err;
        if (m.layer != layer || peers_[(size_t) m.card]->read_until(m.in_mark, err)) continue;
        basalt::log::error(s_.area.c_str(), "tier land layer %d second card %d: %s", layer, m.card, err.c_str());
        tier_failed_ = true;
        return;
    }
    size_t keep = 0;
    for (size_t i = 0; i < pending_.size(); ++i) {
        const Pending p = pending_[i];
        if (p.layer != layer) {
            pending_[keep++] = p;
            continue;
        }
        apply(p);
    }
    pending_.resize(keep);
    if (peer_moves_.empty()) return;
    keep = 0;
    for (size_t i = 0; i < peer_moves_.size(); ++i) {
        const PeerMove m = peer_moves_[i];
        if (m.layer != layer) {
            peer_moves_[keep++] = m;
            continue;
        }
        apply(m);
    }
    peer_moves_.resize(keep);
}

void ExpertTier::land_all() {
    const bool bulk_ok = finish_bulk();
    if (!bulk_ok) tier_failed_ = true;
    if (!tier_failed_) issue(-1, kAllPieces);
    bool sync_ok = bulk_ok && !tier_failed_;
    for (const auto& [name, st] : std::array<std::pair<const char*, cudaStream_t>, 3>{
             {{"copy", copy_stream_}, {"out", out_stream_}, {"fetch", fetch_stream_}}}) {
        if (const cudaError_t ce = cudaStreamSynchronize(st); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier land_all %s sync: %s", name, cudaGetErrorString(ce));
            tier_failed_ = true;
            sync_ok = false;
        }
    }
    if (sync_ok) {
        for (const Pending& p : pending_) apply(p);
    } else {
        for (const Pending& p : pending_) {
            busy_[(size_t) p.slot] = 0;
            free_events_.push_back(p.event);
            if (p.stage >= 0) free_stage_.push_back(p.stage);
            if (p.out >= 0 && p.place >= 0) free_places_[(size_t) p.layer].push_back(p.place);
        }
        for (const Queued& q : queue_) {
            busy_[(size_t) q.p.slot] = 0;
            free_events_.push_back(q.p.event);
            if (q.p.stage >= 0) free_stage_.push_back(q.p.stage);
            if (q.p.out >= 0 && q.p.place >= 0) free_places_[(size_t) q.p.layer].push_back(q.p.place);
        }
        queue_.clear();
    }
    pending_.clear();
    claims_ = 0;
    if (peer_moves_.empty()) return;
    bool peer_ok = true;
    for (const auto& p : peers_) {
        std::string err;
        if (!p->read_wait(err)) {
            basalt::log::error(s_.area.c_str(), "tier land_all peer wait: %s", err.c_str());
            tier_failed_ = true;
            peer_ok = false;
        }
    }
    if (sync_ok && peer_ok) {
        for (const PeerMove& m : peer_moves_) apply(m);
    }
    peer_moves_.clear();
}

void ExpertTier::settle(bool drain_restore) {
    if (bulk_late_) (void) finish_bulk();   // lab
    // Only a peer signaling completion on the primary card can defer its finish.
    // A host worker owns the other shares and must collect their rows itself.
    for (const auto& p : peers_) {
        if (p && p->p2p_signal()) {
            std::string pe;
            (void) p->finish(nullptr, pe);
        }
    }
    drain_direct_pending();
    later_land(true);
    std::string err;
    if (!await_reads(err)) basalt::log::error(s_.area.c_str(), "%s", err.c_str());
    wait_stage_all();
    land_all();
    if (guest_stream_) cudaStreamSynchronize(guest_stream_);   // lab: a prompt may give their sources' places to other experts
    if (drain_restore) finish_deferred_restore(/*cancel_queued=*/false);
}

void ExpertTier::begin_token(int n_tokens) {
    poll_bulk();   // lab
    window_from_ = tick_ + 1;
    if (!uses_.empty() && core::policy::use_half_life(token_, (uint64_t) n_tokens))
        for (uint16_t& u : uses_) u >>= 1;
    const int half_life = core::policy::look_half_life(s_.victim_half_life, homes_, frozen());
    if (!looks_.empty() && core::policy::crosses(token_, (uint64_t) n_tokens, (uint64_t) half_life))
        for (uint16_t& u : looks_) u >>= 1;
    token_ += (uint64_t) n_tokens;
    claims_ = 0;
    claim_cap_ = s_.claims_per_row > 0 ? s_.claims_per_row * std::max(n_tokens, 1) : (int) kMaxPending;
    peer_gate_.next_window();
    window_tokens_.store(std::max(n_tokens, 1), std::memory_order_relaxed);
}

void ExpertTier::forget_use() {
    prompt_hits_.clear();
    prompt_until_.clear();
    std::fill(looks_.begin(), looks_.end(), (uint16_t) 0);
    std::fill(ema_main_.begin(), ema_main_.end(), 0.0f);
    std::fill(ema_peer_.begin(), ema_peer_.end(), 0.0f);
    std::fill(ema_obs_.begin(), ema_obs_.end(), 0u);
    peer_gate_.reset();
}

bool ExpertTier::lookup(int layer, const int32_t* ids, int k, Lookup& lk, std::string& err) {
    drain_direct_pending();
    if (k < 0 || k > kMaxK || (!logical_res_.empty() && k > kStageSlots + overflow_slots_)) {
        err = s_.name + ": lookup exceeds the reserved routing window";
        return false;
    }
    land(layer);
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    const uint64_t now = ++tick_;
    lk.k = k;
    if (reads_.is_open() && !direct_vram_ssd_ && !visit_reads_ && !read_misses(layer, ids, k, lk.reading, err)) return false;
    if (direct_vram_ssd_ || visit_reads_) std::fill(lk.reading, lk.reading + k, false);
    int n_main_hits = 0, n_peer_hits = 0;
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        lk.experts[i] = e;
        lk.again[i] = false;
        lk.fetched[i] = false;
        lk.guest[i] = false;
        lk.dropped[i] = e == -1 && (route_tail_skip_ > 0 || lab::Sens::get().size > 0);
        if (lk.dropped[i]) {
            lk.dev[i] = lk.peer[i] = lk.host[i] = nullptr;
            continue;
        }
        if (e < 0 || e >= n_expert_) {
            err = s_.name + ": router returned a bad expert id";
            return false;
        }
        const size_t idx = (size_t) layer * n_expert_ + e;
        stamp_[idx] = now;
        if (!hot_.empty()) warm(idx, 1.0f);
        map_.note(layer, e);
        if (!profile_looks_.empty()) ++profile_looks_[idx];
        if (!looks_.empty()) core::policy::count_look(looks_[idx]);
        const int32_t s = !published_ ? res_[idx] : held_pub_[idx] == 0 ? slot_pub_[idx] : -1;   // lab: what the card goes by; an expert that landed since then is the processor's once more
        lk.peer[i] = nullptr;
        if (s >= 0) {
            lk.dev[i] = slot_ptr(s);
            lk.host[i] = nullptr;
            ++hits_;
            ++n_main_hits;
        } else if (!peers_.empty() && (lk.peer[i] = peer_blob(layer, e))) {
            lk.dev[i] = nullptr;
            lk.host[i] = nullptr;
            ++peer_hits_;
            ++n_peer_hits;
        } else if (const uint8_t* g = guest_at(layer, e, /*keep=*/true)) {   // lab: copied while an earlier layer waited
            lk.dev[i] = g;
            lk.guest[i] = true;
            lk.host[i] = nullptr;
            ++ram_hits_;
            ++guests_met_;
        } else {
            lk.dev[i] = nullptr;
            lk.host[i] = blob_of(layer, e);
            lk.again[i] = s_.admit_uses > 0 ? core::policy::count_use(uses_[idx], s_.admit_uses)
                                            : core::policy::repeat_miss(last_miss_[idx], token_, core::policy::kPromoteWindow);
            const bool file = visit_reads_ ? std::exchange(from_file_[idx], (uint8_t) 0) != 0
                                           : core::policy::file_lookup(pinned(layer, e), lk.reading[i]);
            ++(file ? file_hits_ : ram_hits_);
            last_miss_[idx] = token_ + 1;
            ++cpu_;
        }
    }
    if (!ema_main_.empty()) {
        const uint32_t obs = ++ema_obs_[(size_t) layer];
        const float alpha = 1.0f / (float) std::min<uint32_t>(obs, 16u);
        ema_main_[(size_t) layer] += alpha * ((float) n_main_hits - ema_main_[(size_t) layer]);
        ema_peer_[(size_t) layer] += alpha * ((float) n_peer_hits - ema_peer_[(size_t) layer]);
        rebalance_peer(layer, ids, k);
        upgrade_peer_to_main(layer, ids, k);
    }
    return true;
}

void ExpertTier::stamps_of(int layer, const int32_t* experts, int n, uint64_t* out) const {
    for (int i = 0; i < n; ++i) out[i] = stamp_[(size_t) layer * n_expert_ + (size_t) experts[i]];
}

void ExpertTier::stamp_rows(int layer, const int32_t* ids, int rows, int k, const uint8_t* keep, const int32_t* seen, int n_seen,
                            const uint64_t* before) {
    const size_t base = (size_t) layer * n_expert_;
    for (int i = 0; i < n_seen; ++i) stamp_[base + (size_t) seen[i]] = before[i];
    uint64_t at = tick_;
    for (int r = 0; r < rows; ++r) {
        if (!keep[r]) continue;
        ++at;
        for (int j = 0; j < k; ++j)
            if (const int e = ids[r * k + j]; e >= 0 && e < n_expert_) stamp_[base + (size_t) e] = at;
    }
    tick_ = at;   // a stamp is never ahead of the tick
}

ExpertTier::Source ExpertTier::locate(int layer, int e) const {
    Source r;
    if (tier_failed_) {
        if (pinned(layer, e)) r.pinned = blob_of(layer, e);
        return r;
    }
    const int32_t s = res_[(size_t) layer * n_expert_ + e];
    if (s >= 0) {
        r.dev = slot_ptr(s);
        return r;
    }
    if (!kept_direct_.empty()) {
        const int32_t kept = kept_direct_[(size_t) layer * n_expert_ + e];
        if (kept >= 0) r.dev = ext_.device_slot(kept);
        return r;
    }
    if (!peers_.empty()) r.peer = peer_blob(layer, e);
    if (!r.peer && pinned(layer, e)) r.pinned = blob_of(layer, e);
    return r;
}

bool ExpertTier::retain_staged(int layer, int e, const uint8_t* staged, const std::vector<int32_t>& offsets, cudaStream_t stream) {
    const size_t base = (size_t) layer * n_expert_;
    if (frozen() || homes_.main || tier_failed_ || !pinned(layer, e) || res_[base + e] >= 0) return true;
    const uint64_t bytes = blob_bytes_at(layer, e);
    const int64_t lo = base_lo_[(size_t) layer];
    for (int64_t s = lo + live_n(layer); s-- > lo;) {
        const int32_t prev = owner_[(size_t) s];
        if (busy_[(size_t) s] || slot_cap(layer, (int32_t) s) < bytes) continue;
        if (prev >= 0 && (offsets[prev] != offsets[prev + 1] || !pinned(layer, prev))) continue;
        auto* dst = const_cast<uint8_t*>(slot_ptr((int32_t) s));
        if (cudaMemcpyAsync(dst, staged, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return false;
        if (prev >= 0) res_[base + prev] = -1;
        owner_[(size_t) s] = e;
        res_[base + e] = (int32_t) s;
        stamp_[base + e] = tick_;
        break;
    }
    return true;
}

int ExpertTier::home_card(int layer, int e) const {
    if (peers_.empty()) return -1;
    if (!split_.on()) {
        const int c = layer_card_[(size_t) layer];
        return peers_[(size_t) c]->has(layer, e) ? c : -1;
    }
    for (size_t c = 0; c < peers_.size(); ++c)
        if (peers_[c]->has(layer, e)) return (int) c;
    return -1;
}

const uint8_t* ExpertTier::peer_blob(int layer, int e) const {
    const int c = home_card(layer, e);
    return c < 0 ? nullptr : peers_[(size_t) c]->slot_ptr(layer, e);
}

bool ExpertTier::all_on_main() const {
    if (tier_failed_ || n_layers_ <= 0 || n_expert_ <= 0 || !pending_.empty() || !queue_.empty() || !bulk_pending_.empty() ||
        ext_zero_pending_ || has_deferred_restore())
        return false;
    const size_t total = (size_t) n_layers_ * (size_t) n_expert_;
    if (slots() < (int64_t) total || res_.size() < total) return false;
    for (size_t i = 0; i < total; ++i)
        if (res_[i] < 0) return false;
    return true;
}

bool ExpertTier::read_misses(int layer, const int32_t* ids, int k, bool* reading, std::string& err) {
    // Shared canonical RAM backing every expert (homes file == 0, so reads_ never opens): a victim picked here
    // would overwrite another expert's canonical slot in the shared region. Unreachable while that holds; refuse
    // the eviction refill rather than corrupt the region if the invariant ever breaks.
    if (shared_held_) {
        err = s_.name + ": shared RAM expert tier invariant broken (file refill reached with complete RAM backing)";
        return false;
    }
    if (!finish_reads(err)) return false;
    const size_t base = (size_t) layer * n_expert_;
    const std::vector<uint64_t>& used = visit_reads_ ? visited_ : stamp_;
    const uint16_t* looks = ram_looks(base);
    const uint64_t recent_span = core::policy::recent_look_span(n_layers_);
    // With size classes: a place that holds the blob, from a failed read, from the free ones past the spare the homes
    // leave to, from a fitting victim, or the spare itself. -1: the CPU reads the blob from the mapped file.
    const auto class_place = [&](int e) -> int32_t {
        const uint64_t need = blob_bytes_at(layer, e);
        const auto cap_of = [&](int32_t s) { return place_cap(layer, s); };
        const auto take = [&](std::vector<int32_t>& places) -> int32_t {
            const size_t i = core::policy::pick_tightest_place(places, need, cap_of);
            if (i == places.size()) return -1;
            const int32_t s = places[i];
            places.erase(places.begin() + (ptrdiff_t) i);
            return s;
        };
        std::vector<int32_t>& free = free_places_[(size_t) layer];
        int32_t s = (size_t) layer < vacant_ram_.size() ? take(vacant_ram_[(size_t) layer]) : -1;
        if (s < 0 && free.size() > 1) s = take(free);
        if (s >= 0) return s;
        const int v = looks
            ? core::policy::pick_fitting_victim_by_use(&ram_idx_[base], &used[base], looks, n_expert_, ids, k,
                                                       tick_, recent_span, need, cap_of)
            : core::policy::pick_fitting_victim(&ram_idx_[base], &used[base], n_expert_, ids, k, need, cap_of);
        return v >= 0 ? std::exchange(ram_idx_[base + v], -1) : take(free);
    };
    read_layer_ = layer;
    if (!looks_ahead())
        for (const auto& b : later_)   // needed now and already on its way: that read is waited for, not a second one
            if (b->layer == layer && std::find(ids, ids + k, b->expert) != ids + k) (void) later_reads_->wait(&b->job);
    later_land(false);
    blobs_.clear();
    n_early_ = 0;
    if (!named_.empty())
        for (int i = 0; i < k; ++i)
            if (ids[i] >= 0 && ids[i] < n_expert_ && named_[base + ids[i]]) named_[base + ids[i]] = 0, ++early_used_;
    for (int i = 0; i < k; ++i) {
        reading[i] = false;
        const int e = ids[i];
        if (e < 0 || e >= n_expert_ || res_[base + e] >= 0 || pinned(layer, e) || guest_at(layer, e, false) || (!peers_.empty() && peer_blob(layer, e))) {
            for (int j = 0; j < i; ++j) {
                if (!reading[j] || ids[j] != e) continue;
                reading[i] = true;
                read_index_[i] = read_index_[j];
                break;
            }
            continue;
        }
        if (looks_ahead()) {   // on its way already: the lookup waits for that read
            Later* on = nullptr;
            for (const auto& b : later_)
                if (b->layer == layer && b->expert == e) on = b.get();
            if (on != nullptr) {
                const int at = kMaxK - 1 - n_early_++;
                on->layer = -2;   // taken: its place is the expert's from here on
                ram_idx_[base + e] = on->slot;
                early_[at] = on;
                read_states_[at].store(FileReads::State::Pending, std::memory_order_relaxed);
                read_index_[i] = at;
                reading[i] = true;
                on->job.first.store(true, std::memory_order_relaxed);
                later_reads_->raise(&on->job, /*now=*/true);
                ++early_met_;
                continue;
            }
        }
        // An expert that a card holds as well leaves its place in RAM first: nothing has to be read again for it. Its
        // copy has landed (res_ is set then), so no transfer still reads the place.
        static const bool keep_twice = std::getenv("LAB_KEEP_TWICE") != nullptr;   // lab: as before, for comparisons
        const int32_t slot = tiered_ram(layer) ? class_place(e) : take_place(layer, ids, k, keep_twice);
        if (slot < 0) continue;   // every place holds one of `ids`: the CPU reads this one from the mapped file
        ram_idx_[base + e] = slot;
        const auto read = (int) blobs_.size();
        read_index_[i] = read;
        read_experts_[read] = e;
        blobs_.push_back({blob_off_at(layer, e), blob_bytes_at(layer, e),
                          place_ptr(layer, slot, e), &read_states_[read], slack_ > 0});
        reading[i] = true;
    }
    if (n_early_ > 0 && core::LabQueueReads::beside() >= 0) core::LabQueueReads::blocking().store(1, std::memory_order_relaxed);
    if (n_early_ > 0 || !blobs_.empty()) core::LabQueueReads::needed().store(1, std::memory_order_relaxed);
    if (blobs_.empty()) return true;
    read_ += (int64_t) blobs_.size();
    static const bool share = std::getenv("LAB_GHOST_SHARE") != nullptr;   // lab: reads ahead go on beside the ones a layer waits for
    if (!later_.empty() && (!share || core::LabQueueReads::beside() >= 0)) core::LabQueueReads::blocking().store(1, std::memory_order_relaxed);
    reads_.start(blobs_);
    return true;
}

bool ExpertTier::visit(int layer, const int32_t* ids, int k, bool* reading, std::string& err) {
    const size_t base = (size_t) layer * n_expert_;
    ++visits_;
    for (int i = 0; i < k; ++i) visited_[base + (size_t) ids[i]] = visits_;
    if (!read_misses(layer, ids, k, reading, err)) return false;
    for (int i = 0; i < k; ++i)
        if (core::policy::file_lookup(pinned(layer, ids[i]), reading[i])) from_file_[base + (size_t) ids[i]] = 1;
    return true;
}

int ExpertTier::next_landed(bool* reading, bool* landed, int k, std::string& err) {
    early_land(reading, k);   // lab
    const int n = reads_.next_landed(read_states_, read_index_, reading, landed, k);
    return (n > 0 || finish_reads(err)) ? n : -1;
}

bool ExpertTier::finish_reads(std::string& err) {
    bool early_ok = true;
    for (int j = 0; j < n_early_; ++j) {   // read early and asked for by the last lookup
        const int at = kMaxK - 1 - j;
        if (early_[at] == nullptr) continue;
        if (!later_reads_->wait(&early_[at]->job)) {
            const int e = early_[at]->expert;
            if (vacant_ram_.empty()) vacant_ram_.resize((size_t) n_layers_);
            vacant_ram_[(size_t) read_layer_].push_back(early_[at]->slot);
            ram_idx_[(size_t) read_layer_ * n_expert_ + e] = -1;
            err = s_.name + ": an expert could not be read";
            early_ok = false;
        }
        early_[at]->layer = -1;
        early_[at] = nullptr;
    }
    n_early_ = 0;
    const bool all = reads_.wait(err) && early_ok;
    if (direct_vram_ssd_ && direct_pending_.empty()) finish_dispatch(all);
    if (!later_.empty()) core::LabQueueReads::blocking().store(0, std::memory_order_relaxed), core::LabQueueReads::needed().store(0, std::memory_order_relaxed);
    if (all) return true;
    if (direct_vram_ssd_) return false;   // staging slots have no RAM-tier mapping to invalidate
    // A failed blob may have partially overwritten its place. Invalidate its mapping after the whole batch settles.
    if (vacant_ram_.empty()) vacant_ram_.resize((size_t) n_layers_);
    for (size_t i = 0; i < blobs_.size(); ++i) {
        if (read_states_[i].load(std::memory_order_acquire) == FileReads::State::Ready) continue;
        int32_t& slot = ram_idx_[(size_t) read_layer_ * n_expert_ + read_experts_[i]];
        vacant_ram_[(size_t) read_layer_].push_back(slot);
        slot = -1;
    }
    return false;
}

bool ExpertTier::run_reading_cpu(int layer, const float* x, const Lookup& lk, const int* start, const int* tok,
                                 const int* row, float* rows, std::string& err) {
    bool left[kMaxK];
    std::copy(lk.reading, lk.reading + lk.k, left);
    Lookup sub = lk;
    auto& lab = lab::Clock::get();
    auto lap = lab::Clock::C::now();
    int n;
    while ((n = next_landed(left, sub.reading, lk.k, err)) > 0) {
        lab.lap(lab::kReadWait, lap);
        if (start) start_cpu_rows(layer, x, sub, start, tok, row, rows, /*reading=*/true);
        else start_cpu(layer, x, sub, rows, /*reading=*/true);
        finish_cpu();
        lab.lap(lab::kReadCpu, lap);
    }
    lab.lap(lab::kReadWait, lap);
    return n == 0;
}

}  // namespace basalt::core
