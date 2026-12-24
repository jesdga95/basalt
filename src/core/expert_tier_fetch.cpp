// src/core/expert_tier_fetch.cpp - victim selection, slot claims, grouped background copy issue,
// per-layer PCIe fetches, and promotions.
#include "basalt/core/expert_tier.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace basalt::core {

int32_t ExpertTier::oldest_slot(int layer, bool homes_too, uint64_t& best, uint64_t need_bytes) const {
    int32_t slot = -1;
    best = ~0ull;
    uint16_t best_looks = 0;
    uint64_t best_cap = ~0ull;
    bool best_empty = false;
    const int64_t nb = base_slots();
    const bool disposable_ties = s_.prefer_copy_on_cold_tie && homes_too && homes_.main > 0 && ext_live_n(layer) > 0 &&
                                 homes_.file == 0 && peers_.empty() && !direct_vram_ssd_ &&
                                 !s_.diag_tier_frozen && s_.diag_tier_ram < 0 && s_.diag_tier_vram < 0 &&
                                 spare_[(size_t) layer] >= 0;
    const size_t base = (size_t) layer * n_expert_;
    auto scan = [&](int64_t lo, int64_t n) {
        for (int64_t s = lo; s < lo + n; ++s) {
            if (busy_[(size_t) s]) continue;
            const uint64_t cap = slot_cap(layer, (int32_t) s);
            if (need_bytes > 0 && cap < need_bytes) continue;
            const int32_t o = owner_[(size_t) s];
            const bool empty = o < 0;
            const uint64_t st = empty ? 0 : stamp_[base + o];
            if (!looks_.empty()) {   // by use: an empty slot first (tightest fit), and an expert this very lookup uses stays
                if (!empty && st == tick_) continue;
                const uint16_t lk = empty ? 0 : looks_[base + o];
                bool take = false;
                if (slot < 0) take = true;
                else if (empty != best_empty) take = empty;
                else if (empty) take = cap < best_cap;
                else if (lk != best_looks) take = lk < best_looks;
                else if (lk == 0 && cap != best_cap) take = cap < best_cap;
                else if (lk == 0 && disposable_ties && ((s >= nb) != (slot >= nb))) take = (s >= nb);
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
    if (ext_per_layer_) scan(base_slots() + ext_lo(layer), ext_live_n(layer));
    if (slot < 0 && !looks_.empty()) best = tick_;
    return slot;
}

void ExpertTier::peer_bandwidths(int layer, double& main_gbps, double& peer_gbps) const {
    main_gbps = peer_gbps = 0.0;
    if (s_.gpus.cards.empty() || peers_.empty()) return;
    main_gbps = s_.gpus.cards[0].info.mem_gbps;
    auto card_gbps = [&](int pdev) -> double {
        for (size_t i = 1; i < s_.gpus.cards.size(); ++i)
            if (s_.gpus.cards[i].device == pdev) return s_.gpus.cards[i].info.mem_gbps;
        return 0.0;
    };
    if (split_.on()) {
        double sum = 0.0;
        for (size_t c = 0; c < peers_.size(); ++c) {
            if (c >= split_.per.size() || split_.per[c] <= 0 || !peers_[c]) continue;
            const double g = card_gbps(peers_[c]->device());
            if (g <= 0.0) return;
            sum += g;
        }
        peer_gbps = sum;
        return;
    }
    const core::PeerExperts* p = peer_for(layer);
    if (p == nullptr) return;
    peer_gbps = card_gbps(p->device());
}

int32_t ExpertTier::oldest_peer_slot(int layer, uint64_t& best_stamp, uint16_t& best_looks) const {
    const size_t base = (size_t) layer * n_expert_;
    int32_t slot = -1;
    best_stamp = ~0ull;
    best_looks = std::numeric_limits<uint16_t>::max();
    for (int64_t s = (int64_t) layer * homes_.peer; s < (int64_t) (layer + 1) * homes_.peer; ++s) {
        const int32_t po = peer_owner_[(size_t) s];
        const uint64_t st = stamp_[base + po];
        if (st == tick_) continue;
        if (!looks_.empty()) {
            const uint16_t lv = looks_[base + po];
            if (slot < 0 || core::policy::yields_before(lv, st, best_looks, best_stamp)) {
                best_looks = lv;
                best_stamp = st;
                slot = (int32_t) s;
            }
        } else if (st < best_stamp) {
            best_stamp = st;
            slot = (int32_t) s;
        }
    }
    return slot;
}

bool ExpertTier::move_to_peer(int layer, int e, const uint8_t* src) {
    if (homes_.peer == 0 || spare_[(size_t) layer] < 0) return false;
    uint64_t oldest = ~0ull;
    uint16_t best_looks = 0;
    const int32_t slot = oldest_peer_slot(layer, oldest, best_looks);
    if (slot < 0) return false;
    uint64_t on_main = ~0ull;
    const uint64_t need = blob_bytes_at(layer, e);
    const int32_t main_slot = oldest_slot(layer, /*homes_too=*/true, on_main, need);
    const bool has_main = main_slot >= 0 && on_main != tick_;
    if (has_main && owner_[(size_t) main_slot] < 0) return false;   // fill a free main slot before evicting a peer home
    double main_gbps = 0.0, peer_gbps = 0.0;
    const bool uniform = !has_per_expert(layer);
    if (uniform) peer_bandwidths(layer, main_gbps, peer_gbps);
    const float em = ema_main_.empty() ? 0.0f : ema_main_[(size_t) layer];
    const float ep = ema_peer_.empty() ? 0.0f : ema_peer_[(size_t) layer];
    if (!core::policy::prefer_peer_promotion(oldest, on_main, has_main, main_gbps, peer_gbps, em, ep, uniform))
        return false;
    const size_t base = (size_t) layer * n_expert_;
    if (s_.admit_margin > 0 && !looks_.empty() && (int) looks_[base + e] < (int) best_looks + s_.admit_margin)
        return false;
    const int32_t place = spare_[(size_t) layer];
    spare_[(size_t) layer] = -1;
    const uint64_t slot_stride = s_.layers[(size_t) layer].blob_bytes;
    const int32_t out_e = peer_owner_[(size_t) slot];
    const uint64_t in_bytes = blob_bytes_at(layer, e);
    const uint64_t out_bytes = out_e >= 0 ? blob_bytes_at(layer, out_e) : slot_stride;
    // `slot` is global (peer_owner_'s); the card is told its own number for it
    const int rank = (int) (slot - (int64_t) layer * homes_.peer);
    const int32_t local = peer_local_of(layer, rank);
    peer_moves_.push_back({layer, e, out_e, local, place, ram_[(size_t) layer] + (size_t) place * slot_stride, src,
                           in_bytes, out_bytes});
    peer_moves_.back().card = peer_card_of(layer, rank);
    peer_owner_[(size_t) slot] = e;
    ++promoted_;
    return true;
}

void ExpertTier::rebalance_peer(int layer, const int32_t* ids, int k) {
    if (s_.diag_tier_frozen || peers_.empty() || homes_.peer == 0 || homes_.main != 0 || homes_.file != 0) return;
    if (lead_on_ || has_per_expert(layer) || !cuda_pinned(layer) || spare_[(size_t) layer] < 0) return;
    const uint32_t obs = ema_obs_[(size_t) layer];
    if (obs < 8u || (obs & 3u) != 0u) return;
    double main_gbps = 0.0, peer_gbps = 0.0;
    peer_bandwidths(layer, main_gbps, peer_gbps);
    const int dir = core::policy::peer_rebalance_dir(main_gbps, peer_gbps, ema_main_[(size_t) layer], ema_peer_[(size_t) layer]);
    if (dir <= 0) return;
    const size_t base = (size_t) layer * n_expert_;
    const uint64_t slot_stride = s_.layers[(size_t) layer].blob_bytes;
    // Main card overloaded: move one hot active main copy onto the peer, evicting the peer's coldest idle home.
    int hot_m = -1;
    uint16_t hot_looks = 0;
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        if (e < 0 || e >= n_expert_) continue;
        const int32_t ms = res_[base + e];
        if (ms < 0 || busy_[(size_t) ms] || !pinned(layer, e)) continue;
        const uint16_t lv = looks_.empty() ? 1 : looks_[base + e];
        if (hot_m < 0 || lv > hot_looks) { hot_m = e; hot_looks = lv; }
    }
    uint64_t oldest = ~0ull;
    uint16_t best_looks = 0;
    const int32_t slot = hot_m >= 0 ? oldest_peer_slot(layer, oldest, best_looks) : -1;
    if (slot < 0 || (!looks_.empty() && best_looks > hot_looks)) return;
    const int32_t out_e = peer_owner_[(size_t) slot];
    const int32_t place = spare_[(size_t) layer];
    spare_[(size_t) layer] = -1;
    const int rank = (int) (slot - (int64_t) layer * homes_.peer);
    const int32_t local = peer_local_of(layer, rank);
    peer_moves_.push_back({layer, hot_m, out_e, local, place, ram_[(size_t) layer] + (size_t) place * slot_stride,
                           ram_ptr(layer, hot_m), slot_stride, slot_stride});
    peer_moves_.back().card = peer_card_of(layer, rank);
    peer_owner_[(size_t) slot] = hot_m;
    ema_main_[(size_t) layer] = std::max(0.0f, ema_main_[(size_t) layer] - 1.0f);
    ema_peer_[(size_t) layer] += 1.0f;
    ++promoted_;
}

int32_t ExpertTier::claim(int layer, int e, const uint8_t* src, cudaStream_t stream, bool homes_too, bool whole, bool later) {
    if (claims_ >= claim_cap_ || free_events_.empty()) {
        ++dropped_;
        return -1;
    }
    uint64_t best = ~0ull;
    const uint64_t bytes = blob_bytes_at(layer, e);
    const int32_t slot = oldest_slot(layer, homes_too, best, bytes);
    if (slot < 0 || best == tick_) return -1;   // every fitting slot is in use by this very lookup
    const bool home = homes_.main > 0 && slot < base_slots();
    if (home && spare_[(size_t) layer] < 0) return -1;   // compact RAM has no swap spare; homes stay pinned
    const int32_t o = owner_[(size_t) slot];
    if (o >= 0) res_[(size_t) layer * n_expert_ + o] = -1;
    owner_[(size_t) slot] = e;
    busy_[(size_t) slot] = 1;
    stamp_[(size_t) layer * n_expert_ + e] = tick_;
    const uint64_t slot_stride = s_.layers[(size_t) layer].blob_bytes;
    const uint64_t home_bytes = o >= 0 ? blob_bytes_at(layer, o) : slot_stride;
    uint8_t* dst = const_cast<uint8_t*>(slot_ptr(slot));
    int32_t place = -1;
    const auto pieces = [&](uint8_t* to, const uint8_t* from, uint64_t len, cudaMemcpyKind kind) {
        const uint64_t piece = whole ? len : core::policy::kPieceBytes;
        for (uint64_t off = 0; off < len; off += piece)
            cudaMemcpyAsync(to + off, from + off, std::min(piece, len - off), kind, stream);
    };
    if (home) {   // the home's bytes first: the stream keeps the order
        place = spare_[(size_t) layer];
        spare_[(size_t) layer] = -1;
    }
    const int ev = free_events_.back();
    free_events_.pop_back();
    ++promoted_;
    if (home) ++promoted_home_;
    ++claims_;
    if (later) {
        Queued q{{layer, e, slot, ev, home ? o : -1, place}, dst, src,
                 home ? ram_[(size_t) layer] + (size_t) place * slot_stride : nullptr, bytes, home_bytes};
        queue_.push_back(q);
        return slot;
    }
    if (home) pieces(ram_[(size_t) layer] + (size_t) place * slot_stride, dst, home_bytes, cudaMemcpyDeviceToHost);
    pieces(dst, src, bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(events_[(size_t) ev], stream);
    pending_.push_back({layer, e, slot, ev, home ? o : -1, place});
    return slot;
}

void ExpertTier::mark_gap(cudaStream_t main) {
    bool left = !queue_.empty();
    for (const PeerMove& m : peer_moves_) left = left || m.in_off < m.in_bytes;
    gap_marked_ = left && cudaEventRecord(gap_ev_, main) == cudaSuccess;
}

void ExpertTier::issue_peer(int layer, int pieces) {
    const uint64_t P = core::policy::kPieceBytes;
    // the slot's bytes out first, then the incoming expert's in: the stream keeps the order
    const auto piece = [&](PeerMove& m) {
        if (m.out_off < m.out_bytes) {
            peers_[(size_t) m.card]->slot_out(m.slot, m.to, m.out_off, std::min(P, m.out_bytes - m.out_off));
            m.out_off += P;
            return;
        }
        peers_[(size_t) m.card]->slot_in(m.slot, m.from, m.in_off, std::min(P, m.in_bytes - m.in_off));
        m.in_off += P;
        if (m.in_off >= m.in_bytes) m.in_mark = peers_[(size_t) m.card]->mark_in();   // that card's own mark
    };
    for (PeerMove& m : peer_moves_)
        if (m.layer == layer)
            while (m.in_off < m.in_bytes) piece(m);
    for (size_t i = 0; i < peer_moves_.size() && pieces > 0; ++i)
        for (PeerMove& m = peer_moves_[i]; m.in_off < m.in_bytes && pieces > 0; --pieces) piece(m);
}

void ExpertTier::issue_range(int layer_lo, int layer_hi, int pieces) {
    const auto fail_cuda = [&](const char* op, cudaError_t ce) {
        if (ce == cudaSuccess) return false;
        basalt::log::error(s_.area.c_str(), "tier issue %s: %s", op, cudaGetErrorString(ce));
        tier_failed_ = true;
        return true;
    };
    if (gap_marked_) {
        if (fail_cuda("gap wait copy", cudaStreamWaitEvent(copy_stream_, gap_ev_, 0)) ||
            fail_cuda("gap wait out", cudaStreamWaitEvent(out_stream_, gap_ev_, 0))) {
            gap_marked_ = false;
            return;
        }
        for (size_t c = 0; c < peers_.size(); ++c)   // every card with work queued waits for the gap (an event of any card is legal)
            for (const PeerMove& m : peer_moves_)
                if (m.card == (int) c) {
                    peers_[c]->copies_after(gap_ev_);
                    break;
                }
    }
    gap_marked_ = false;
    // the second card's own bus: what one head leaves it (the rest at the window's end)
    if (!peer_moves_.empty()) {
        if (layer_lo >= 0 && layer_hi > layer_lo) {
            for (int l = layer_lo; l < layer_hi; ++l) issue_peer(l, 0);
            if (pieces > 0) issue_peer(-1, pieces == kAllPieces ? pieces : std::min(pieces, core::policy::kPeerGapPieces));
        } else {
            issue_peer(layer_lo, pieces == kAllPieces ? pieces : std::min(pieces, core::policy::kPeerGapPieces));
        }
    }
    if (queue_.empty() || tier_failed_) return;
    const uint64_t P = core::policy::kPieceBytes;
    const auto out = [&](Queued& q) {   // the home q replaces, out to RAM, and the event behind it
        if (!q.home_to || q.home_off >= q.home_bytes || tier_failed_) return;
        if (fail_cuda("home D2H", cudaMemcpyAsync(q.home_to + q.home_off, q.dst + q.home_off, q.home_bytes - q.home_off,
                                                  cudaMemcpyDeviceToHost, out_stream_)) ||
            fail_cuda("home D2H mark", cudaMemsetAsync(q.dst + q.home_off, 0, 4, out_stream_)))
            return;
        q.home_off = q.home_bytes;
        (void) fail_cuda("home D2H event", cudaEventRecord(out_events_[(size_t) q.p.event], out_stream_));
    };
    const auto drain = [&](Queued& q, int budget) {
        if (q.off >= q.bytes || budget <= 0 || tier_failed_) return 0;
        if (q.home_to && q.off == 0) {
            out(q);
            if (tier_failed_ || fail_cuda("home wait D2H", cudaStreamWaitEvent(copy_stream_, out_events_[(size_t) q.p.event], 0)))
                return 0;
        }
        const uint64_t left = q.bytes - q.off;
        const int n = (int) std::min<uint64_t>((left + P - 1) / P, (uint64_t) budget);
        const uint64_t len = std::min<uint64_t>((uint64_t) n * P, left);
        if (q.off == 0 && fail_cuda("copy mark", cudaMemsetAsync(q.dst, 0, 4, copy_stream_))) return 0;
        if (fail_cuda("copy H2D", cudaMemcpyAsync(q.dst + q.off, q.src + q.off, len, cudaMemcpyHostToDevice, copy_stream_)))
            return 0;
        const uint64_t next_off = q.off + len;
        if (next_off >= q.bytes) {
            if (fail_cuda("copy event", cudaEventRecord(events_[(size_t) q.p.event], copy_stream_))) return 0;
            q.off = next_off;
            pending_.push_back(q.p);
        } else {
            q.off = next_off;
        }
        return n;
    };
    if (layer_lo >= 0 && layer_hi > layer_lo) {
        // Group pass 1: queue all D2H home evictions on out_stream_ first.
        for (Queued& q : queue_)
            if (q.p.layer >= layer_lo && q.p.layer < layer_hi && q.home_to && q.off == 0) out(q);
        // Group pass 2: submit independent 1-way copy-slot H2Ds on copy_stream_ full-duplex beside pass 1 D2Hs.
        for (Queued& q : queue_)
            if (q.p.layer >= layer_lo && q.p.layer < layer_hi && !q.home_to) drain(q, std::numeric_limits<int>::max());
        // Group pass 3: submit dependent home H2Ds after their out_events_ fence.
        for (Queued& q : queue_)
            if (q.p.layer >= layer_lo && q.p.layer < layer_hi && q.home_to) drain(q, std::numeric_limits<int>::max());
    }
    for (size_t i = 0; i < queue_.size() && pieces > 0 && !tier_failed_; ++i) {
        if (queue_[i].off < queue_[i].bytes)   // the next home goes out while this promotion comes in
            for (size_t j = i + 1; j < queue_.size(); ++j)
                if (queue_[j].home_to && queue_[j].off == 0) {
                    out(queue_[j]);
                    break;
                }
        pieces -= drain(queue_[i], pieces);
    }
    queue_.erase(std::remove_if(queue_.begin(), queue_.end(), [](const Queued& q) { return q.off >= q.bytes; }), queue_.end());
    auto flush_stream = [&](const char* op, cudaStream_t st) {
        const cudaError_t ce = cudaStreamQuery(st);
        if (ce != cudaSuccess && ce != cudaErrorNotReady) (void) fail_cuda(op, ce);
    };
    flush_stream("out query", out_stream_);   // submit the promotions' copies now, not at the next query
    flush_stream("copy query", copy_stream_);
}

void ExpertTier::issue(int layer, int pieces) {
    issue_range(layer, layer >= 0 ? layer + 1 : 0, pieces);
}

void ExpertTier::issue_after(int layer, cudaEvent_t ev) {
    issue_after_layers(layer, layer + 1, ev);
}

void ExpertTier::issue_after_layers(int layer_lo, int layer_hi, cudaEvent_t ev) {
    if (tier_failed_ || layer_lo < 0 || layer_hi <= layer_lo) return;
    bool main = false, far = false;
    for (const Queued& q : queue_) main = main || (q.p.layer >= layer_lo && q.p.layer < layer_hi);
    for (const PeerMove& m : peer_moves_)
        far = far || (m.layer >= layer_lo && m.layer < layer_hi && m.in_off < m.in_bytes);
    if (!main && !far) return;
    if (far) {
        // A peer refill waiting for this merge can block the doorbell's input copy on the same copy engine.
        // Wait on the host so the peer can finish the visits the merge needs.
        if (const cudaError_t ce = cudaEventSynchronize(ev); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier peer merge layers [%d,%d) sync: %s", layer_lo, layer_hi,
                               cudaGetErrorString(ce));
            tier_failed_ = true;
            return;
        }
    } else {
        if (const cudaError_t ce = cudaStreamWaitEvent(copy_stream_, ev, 0); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier merge wait copy [%d,%d): %s", layer_lo, layer_hi, cudaGetErrorString(ce));
            tier_failed_ = true;
            return;
        }
        if (const cudaError_t ce = cudaStreamWaitEvent(out_stream_, ev, 0); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier merge wait out [%d,%d): %s", layer_lo, layer_hi, cudaGetErrorString(ce));
            tier_failed_ = true;
            return;
        }
    }
    gap_marked_ = false;
    if (far) {
        for (int l = layer_lo; l < layer_hi; ++l) issue_peer(l, 0);
    }
    if (!main) return;
    issue_range(layer_lo, layer_hi, 0);
}

void ExpertTier::pump(int layer, int pieces) {
    issue(layer, pieces);
    if (layer >= 0) land(layer);
}

int ExpertTier::fetch(int layer, Lookup& lk, const Use* use) { return fetch_impl(layer, lk, use, nullptr); }

int ExpertTier::fetch_rows(int layer, Lookup& lk, const int* start) { return fetch_impl(layer, lk, nullptr, start); }

int ExpertTier::fetch_impl(int layer, Lookup& lk, const Use* use, const int* start) {
    fetch_active_.store(false, std::memory_order_relaxed);   // an early return leaves no stale fetch for finish_cpu to observe
    fetch_scratch_used_ = false;
    if (s_.diag_tier_frozen) return 0;
    if (direct_vram_ssd_) return fetch_direct_ssd(layer, lk, use, start);
    const bool spilling = reads_.is_open();
    const bool use_scratch = fetch_scratch_ != nullptr && fetch_scratch_banks_ > 0 && fetch_scratch_bank_bytes_ > 0;
    // with the RAM tier caching the file the bus stays with the reads and the promotions unless fetch_spill_hits
    // can stage ready RAM hits into non-evicting fetch scratch without evicting warm VRAM slots
    if (spilling && (!s_.fetch_spill_hits || !use_scratch)) return 0;
    int np = 0, nf = 0;
    // Without scratch, only an expert that earned a permanent slot goes over the bus; with non-evicting fetch scratch,
    // every pinned RAM miss is eligible (hot ones claim a permanent slot, cold ones stage in scratch without thrashing LRU).
    const auto eligible = [&](int i) {
        // read_misses assigns a pinned destination before the read completes. Only the CPU waits for that read.
        return !lk.dropped[i] && !lk.reading[i] && pinned(layer, lk.experts[i]) && cuda_pinned(layer) &&
               (use_scratch || s_.admit_uses == 0 || lk.again[i]);
    };
    for (int i = 0; i < lk.k; ++i)
        if (!lk.dev[i] && !lk.peer[i] && !lk.dropped[i]) ++(eligible(i) ? np : nf);
    // Learn the PCIe-bus vs. CPU split dynamically in both single-link (one/split) and dual-link (peer) modes so the
    // machine's real PCIe bandwidth(s) and CPU memory throughput stay balanced across narrow and wide windows.
    const int win_tok = window_tokens_.load(std::memory_order_relaxed);
    const int regime = core::policy::bus_regime(win_tok);
    // On admit_uses == 0 tiers, narrow/medium windows (T <= 3: conv/prose) warm permanent VRAM slots first and use
    // fetch_scratch only as overflow when claim() returns < 0; wide speculative bursts (T >= 4: struct) gate
    // permanent admission behind earns_slot() so burst misses stream through scratch without thrashing warm LRU.
    const bool protect_lru = s_.admit_uses > 0 || win_tok >= 4;
    // Single-miss PCIe fetches in short windows (m == 1, T <= 3) stream through non-evicting fetch_scratch
    // on cold first misses so they offload the CPU without evicting warm VRAM slots; repeat misses still admit.
    const bool single_miss_scratch = use_scratch && np == 1 && nf == 0 && win_tok < 4;
    int left = core::policy::adaptive_bus_count(np, nf, bus_share_[regime].load(std::memory_order_relaxed));
    // A layer that sends every pinned miss over the bus pairs no CPU batch with it, so finish_cpu learns nothing and the
    // share freezes. Every 32nd such layer keeps its smallest miss on the CPU (near-zero overhead) to re-probe the split.
    if (nf == 0 && np >= 2 && left >= np && (bus_probe_tick_.fetch_add(1, std::memory_order_relaxed) & 31u) == 0) left = np - 1;
    // A second card fetches a link-weighted share of the bus's misses over its own link into a scratch slot and computes
    // them there (half on symmetric links; proportionally less/more on asymmetric PCIe topologies). Their main card slots
    // are claimed all the same (when they earn one), filled behind the window's work as a promotion is.
    core::PeerExperts* pc = peer_for(layer);   // this layer's second card: it computes the experts it fetches
    const double link0 = (size_t) layer < rates_.size() ? rates_[(size_t) layer].link0 : 1.0;
    const double link1 = (size_t) layer < rates_.size() ? rates_[(size_t) layer].link1 : 1.0;
    int far = pc ? std::min(core::policy::adaptive_peer_bus_count(left, link0, link1), pc->scratch_free()) : 0;
    const auto earns_slot = [&](int i) -> bool {
        if (s_.admit_uses > 0 && !lk.again[i]) return false;
        if (s_.admit_margin > 0 && !looks_.empty()) {
            uint64_t best = 0;
            const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
            const int32_t vs = oldest_slot(layer, /*homes_too=*/false, best, need);
            if (vs < 0 || best == tick_) return false;
            const int32_t vo = owner_[(size_t) vs];
            const int lv = vo >= 0 ? looks_[(size_t) layer * n_expert_ + vo] : 0;
            // Only protect warm slots (lv > 0): untouched slots after prompt/clear_looks() must warm immediately.
            if (lv > 0 && (int) looks_[(size_t) layer * n_expert_ + lk.experts[i]] < lv + s_.admit_margin) return false;
        }
        return true;
    };
    // Pick eligible RAM misses to fetch over PCIe. Prioritize experts shared by more tokens (one PCIe transfer serves
    // all of them on the GPU), then misses that earn a permanent VRAM slot; on mixed-rate v8 layers where CPU compute
    // time is nearly bitrate-independent while PCIe transfer scales linearly with blob size, prefer sending smaller
    // cold scratch misses over PCIe and leaving larger cold blobs for the CPU.
    int order[kMaxK];
    int n_ord = 0;
    bool ord_earns[kMaxK] = {};
    uint64_t ord_bytes[kMaxK] = {};
    const bool per_exp = has_per_expert(layer);
    for (int i = lk.k - 1; i >= 0; --i) {
        if (lk.dev[i] || lk.peer[i] || !eligible(i)) continue;   // pinned sources only
        order[n_ord++] = i;
        if (per_exp) {
            ord_earns[i] = use_scratch && protect_lru && earns_slot(i);
            ord_bytes[i] = blob_bytes_at(layer, lk.experts[i]);
        }
    }
    if (n_ord > 1) {
        std::stable_sort(order, order + n_ord, [&](int a, int b) {
            const int na = use ? use[a].nt : start ? start[a + 1] - start[a] : 1;
            const int nb = use ? use[b].nt : start ? start[b + 1] - start[b] : 1;
            if (na != nb) return na > nb;
            if (per_exp) {
                if (ord_earns[a] != ord_earns[b]) return ord_earns[a];
                if (ord_bytes[a] != ord_bytes[b]) return ord_bytes[a] < ord_bytes[b];
            }
            return lk.again[a] && !lk.again[b];
        });
    }
    int started = 0;
    int far_started = 0;
    const int bank = fetch_scratch_bank_;
    uint64_t scratch_off = 0;
    bool waited_scratch = false;
    for (int idx = 0; idx < n_ord && left > 0; ++idx) {
        const int i = order[idx];
        --left;
        const uint64_t e_bytes = blob_bytes_at(layer, lk.experts[i]);
        const bool admit = !use_scratch
                               ? true
                               : (spilling ? false
                                           : (single_miss_scratch ? (lk.again[i] && earns_slot(i))
                                                                  : (!protect_lru || earns_slot(i))));
        if (far > 0 && pc->scratch_fits(e_bytes)) {
            if (admit) {
                const int32_t slot = claim(layer, lk.experts[i], lk.host[i], copy_stream_, false, false, /*later=*/true);
                if (slot < 0 && !use_scratch) continue;
            }
            lk.peer[i] = pc->fetch(lk.experts[i], lk.host[i], e_bytes);
            if (!lk.peer[i]) continue;
            --far;
            ++far_started;
        } else {
            int32_t slot = -1;
            if (admit) slot = claim(layer, lk.experts[i], lk.host[i], fetch_stream_, false, /*whole=*/true);
            if (slot >= 0) {
                lk.dev[i] = slot_ptr(slot);
                lk.host[i] = nullptr;
                ++started;
            } else if (use_scratch) {
                const uint64_t aligned = (e_bytes + 255ull) & ~uint64_t(255u);
                if (scratch_off + aligned > fetch_scratch_bank_bytes_) continue;
                if (!waited_scratch && fetch_scratch_released_[bank]) {
                    cudaStreamWaitEvent(fetch_stream_, fetch_done_ev_[bank], 0);
                    fetch_scratch_released_[bank] = false;
                    waited_scratch = true;
                }
                uint8_t* dst = fetch_scratch_ + (size_t) bank * (size_t) fetch_scratch_bank_bytes_ + (size_t) scratch_off;
                cudaMemcpyAsync(dst, lk.host[i], e_bytes, cudaMemcpyHostToDevice, fetch_stream_);
                // Spill hits stream through scratch without evicting warm slots; count them for the same delayed
                // promotion path (home or copy slot) as a CPU hit before clearing the host source for this window.
                if (spilling) promote_pinned(layer, lk, i);
                scratch_off += aligned;
                lk.dev[i] = dst;
                lk.host[i] = nullptr;
                ++started;
            } else {
                continue;
            }
        }
        lk.fetched[i] = true;
        --cpu_;
        ++fetched_;
    }
    fetch_scratch_used_ = scratch_off > 0;
    if (started) {
        cudaEventRecord(fetch_ev_, fetch_stream_);
        (void) cudaStreamQuery(fetch_stream_);   // submit the copies now: the driver can hold queued work until a query
        cudaStreamWaitEvent(copy_stream_, fetch_ev_, 0);   // keep background promotions behind this layer's critical-path fetch
    }
    if ((!spilling || nf == 0) && (started > 0 || far_started > 0)) {
        fetch_main_ = started > 0;
        fetch_peer_ = far_started > 0 ? pc : nullptr;
        fetch_active_.store(true, std::memory_order_release);   // finish_cpu weighs the fetch event(s) against the CPU share
    }
    return started;
}

bool ExpertTier::await_fetch(cudaStream_t main, std::string& err) {
    if (direct_vram_ssd_) return await_direct_ssd(main, err);
    const cudaError_t ce = cudaStreamWaitEvent(main, fetch_ev_, 0);
    if (ce == cudaSuccess) return true;
    err = std::string("waiting for expert fetch: ") + cudaGetErrorString(ce);
    return false;
}

void ExpertTier::release_fetch(cudaStream_t main) {
    if (!fetch_scratch_used_ || fetch_scratch_banks_ <= 0) return;
    const int bank = fetch_scratch_bank_;
    fetch_scratch_used_ = false;
    if (fetch_done_ev_[bank])
        fetch_scratch_released_[bank] = cudaEventRecord(fetch_done_ev_[bank], main) == cudaSuccess;
    if (fetch_scratch_banks_ > 1) fetch_scratch_bank_ ^= 1;
}

void ExpertTier::promote(int layer, const Lookup& lk) {
    if (s_.diag_tier_frozen) return;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.fetched[i] || lk.dropped[i] || !pinned(layer, lk.experts[i]) || !cuda_pinned(layer)) continue;   // pinned sources only
        promote_pinned(layer, lk, i);
    }
}

void ExpertTier::promote_pinned(int layer, const Lookup& lk, int i) {
    // with the RAM tier caching the file, the experts the CPU keeps computing; else a repeat miss
    if (reads_.is_open() && s_.admit_uses == 0 ? !core::policy::count_use(uses_[(size_t) layer * n_expert_ + lk.experts[i]]) : !lk.again[i]) return;
    if (move_to_peer(layer, lk.experts[i], lk.host[i])) return;
    if (s_.admit_margin > 0 && !looks_.empty()) {   // only an expert looked up enough more than its main-card victim
        uint64_t best = 0;
        const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
        const int32_t vs = oldest_slot(layer, /*homes_too=*/true, best, need);
        if (vs < 0 || best == tick_) return;
        const int32_t vo = owner_[(size_t) vs];
        const int lv = vo >= 0 ? looks_[(size_t) layer * n_expert_ + vo] : 0;
        if ((int) looks_[(size_t) layer * n_expert_ + lk.experts[i]] < lv + s_.admit_margin) return;
    }
    claim(layer, lk.experts[i], lk.host[i], copy_stream_, /*homes_too=*/true, /*whole=*/false, /*later=*/true);
}

}  // namespace basalt::core
