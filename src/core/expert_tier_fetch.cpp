// src/core/expert_tier_fetch.cpp - victim selection, slot claims, grouped background copy issue,
// and per-layer PCIe fetches.
#include "basalt/core/expert_tier.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace basalt::core {

int32_t ExpertTier::oldest_slot(int layer, bool homes_too, uint64_t& best, uint64_t need_bytes, uint64_t recent_span,
                               const int32_t* logical, const uint8_t* prompt_hits) const {
    int32_t slot = -1;
    best = ~0ull;
    uint16_t best_looks = 0;
    uint64_t best_cap = ~0ull;
    bool best_empty = false;
    const int64_t nb = base_slots();
    const bool disposable_ties = s_.prefer_copy_on_cold_tie && homes_too && homes_.main > 0 && ext_live_n(layer) > 0 &&
                                 homes_.file == 0 && peers_.empty() && !direct_vram_ssd_ &&
                                 !s_.diag_tier_frozen && s_.diag_tier_ram < 0 && s_.diag_tier_vram < 0 &&
                                 free_place(layer, need_bytes) >= 0;
    const size_t base = (size_t) layer * n_expert_;
    // beside size-classed RAM places a home of any size gives way that RAM can take
    const bool ram_cls = homes_too && homes_.main > 0 && tiered_ram(layer);
    const uint64_t max_out_cap = ram_cls ? max_home_place_cap(layer) : 0;
    auto scan = [&](int64_t lo, int64_t n, bool same_size) {
        for (int64_t s = lo; s < lo + n; ++s) {
            if (busy_[(size_t) s]) continue;
            const uint64_t cap = slot_cap(layer, (int32_t) s);
            if (need_bytes > 0 && cap < need_bytes) continue;
            const int32_t o = logical ? logical[s] : owner_[(size_t) s];
            if (same_size && (o < 0 || blob_bytes_at(layer, o) != need_bytes)) continue;
            if (ram_cls && s < nb && o >= 0 && blob_bytes_at(layer, o) > max_out_cap) continue;
            const bool empty = o < 0;
            const uint64_t st = empty ? 0 : stamp_[base + o];
            if (vram_by_use()) {   // by use: an empty slot first (tightest fit), and an expert this very lookup uses stays
                if (!empty && st == tick_) continue;
                const uint16_t lk = empty ? 0 : core::policy::look_score(looks_[base + o], st, tick_, recent_span);
                bool take = false;
                if (slot < 0) take = true;
                else if (empty != best_empty) take = empty;
                else if (empty) take = cap < best_cap;
                else if (lk != best_looks) take = lk < best_looks;
                else if (lk == 0 && prompt_hits && prompt_hits[o] != prompt_hits[owner_[(size_t) slot]])
                    take = !prompt_hits[o];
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
    if (homes_.main == 0 ||
        (homes_too && (direct_vram_ssd_ || (tiered_ram(layer) ? max_out_cap > 0 : free_place(layer, need_bytes) >= 0)))) {
        // A small expert may occupy a large slot needed by a lent home. Preserve the size mix until it returns.
        const bool lent = !homes_out_.empty() && !homes_out_[(size_t) layer].empty();
        scan(base_lo_[(size_t) layer], live_n(layer), /*same_size=*/homes_.main > 0 && (exact_places(layer) || lent));
    }
    if (ext_per_layer_) scan(base_slots() + ext_lo(layer), ext_live_n(layer), /*same_size=*/false);
    if (slot < 0 && vram_by_use()) best = tick_;
    return slot;
}

int32_t ExpertTier::claim(int layer, int e, const uint8_t* src, cudaStream_t stream, bool homes_too, bool whole,
                          bool later, uint64_t recent_span) {
    if (tier_failed_ || ram_in_flight(layer, e)) return -1;
    const bool need_stage = !cuda_pinned(layer);
    if (claims_ >= claim_cap_ || free_events_.empty() || (need_stage && free_stage_.empty())) {
        ++dropped_;
        return -1;
    }
    uint64_t best = ~0ull;
    const uint64_t bytes = blob_bytes_at(layer, e);
    if (need_stage && bytes > promo_stage_stride_) {
        ++dropped_;
        return -1;
    }
    const int32_t slot = oldest_slot(layer, homes_too, best, bytes, recent_span);
    if (slot < 0 || best == tick_) return -1;   // every fitting slot is in use by this very lookup
    const bool home = homes_.main > 0 && slot < base_slots();
    if (home && need_stage) return -1;   // pageable RAM has no pinned swap spare; homes stay pinned
    const int32_t o = owner_[(size_t) slot];
    if (home && o < 0) return -1;   // an unfilled home has no outgoing expert to exchange
    const uint64_t home_bytes = o >= 0 ? blob_bytes_at(layer, o) : s_.layers[(size_t) layer].blob_bytes;
    const int32_t place = home ? take_home_place(layer, e, home_bytes) : -1;
    if (home && place < 0) return -1;   // nowhere for the home to go: it stays
    if (o >= 0) res_[(size_t) layer * n_expert_ + o] = -1;
    owner_[(size_t) slot] = e;
    busy_[(size_t) slot] = 1;
    stamp_[(size_t) layer * n_expert_ + e] = tick_;
    uint8_t* dst = const_cast<uint8_t*>(slot_ptr(slot));
    uint8_t* const home_to = home ? place_ptr(layer, place, o) : nullptr;
    cudaError_t ce = cudaSuccess;
    const auto pieces = [&](uint8_t* to, const uint8_t* from, uint64_t len, cudaMemcpyKind kind) {
        const uint64_t piece = whole ? len : core::policy::kPieceBytes;
        for (uint64_t off = 0; off < len && ce == cudaSuccess; off += piece)
            ce = cudaMemcpyAsync(to + off, from + off, std::min(piece, len - off), kind, stream);
    };
    int stage = -1;
    const uint8_t* dma_src = src;
    if (need_stage) {
        stage = free_stage_.back();
        free_stage_.pop_back();
        uint8_t* st = promo_stage_ + (size_t) stage * (size_t) promo_stage_stride_;
        std::memcpy(st, src, (size_t) bytes);
        dma_src = st;
    }
    const int32_t held = need_stage ? -1 : hold_ram(layer, e);
    const int ev = free_events_.back();
    free_events_.pop_back();
    ++promoted_;
    if (home) ++promoted_home_;
    ++claims_;
    if (later) {
        Queued q{{layer, e, slot, ev, home ? o : -1, place, stage, held}, dst, dma_src, home_to, bytes, home_bytes};
        queue_.push_back(q);
        return slot;
    }
    if (home) pieces(home_to, dst, home_bytes, cudaMemcpyDeviceToHost);   // first: the stream keeps the order
    pieces(dst, dma_src, bytes, cudaMemcpyHostToDevice);
    if (ce == cudaSuccess) ce = cudaEventRecord(events_[(size_t) ev], stream);
    pending_.push_back({layer, e, slot, ev, home ? o : -1, place, stage, held});
    if (ce == cudaSuccess) return slot;
    // Refused: the caller keeps the expert on the CPU, and land_all() frees the claim without publishing it.
    basalt::log::error(s_.area.c_str(), "tier claim layer %d expert %d: %s", layer, e, cudaGetErrorString(ce));
    tier_failed_ = true;
    return -1;
}

void ExpertTier::mark_gap(cudaStream_t main) {
    bool left = !queue_.empty();
    for (const PeerMove& m : peer_moves_) left = left || m.in_off < m.in_bytes;
    gap_marked_ = false;
    if (!left) return;
    // Without the mark the copies could overwrite slots the window still reads: fail the tier instead.
    if (const cudaError_t ce = cudaEventRecord(gap_ev_, main); ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier gap mark: %s", cudaGetErrorString(ce));
        tier_failed_ = true;
        return;
    }
    gap_marked_ = true;
}

void ExpertTier::issue_peer(int layer, int pieces) {
    const uint64_t P = core::policy::kPieceBytes;
    // A refused piece fails the tier: land() and land_all() then publish none of the moves.
    const auto fail = [&](const PeerMove& m, const char* op, cudaError_t ce) {
        if (ce == cudaSuccess) return false;
        basalt::log::error(s_.area.c_str(), "tier issue second card %d %s: %s", m.card, op, cudaGetErrorString(ce));
        tier_failed_ = true;
        return true;
    };
    // the slot's bytes out first, then the incoming expert's in: the stream keeps the order
    const auto piece = [&](PeerMove& m) {
        core::PeerExperts& p = *peers_[(size_t) m.card];
        if (m.out_off < m.out_bytes) {
            if (fail(m, "slot out", p.slot_out(m.slot, m.to, m.out_off, std::min(P, m.out_bytes - m.out_off)))) return;
            m.out_off += P;
            return;
        }
        if (fail(m, "slot in", p.slot_in(m.slot, m.from, m.in_off, std::min(P, m.in_bytes - m.in_off)))) return;
        m.in_off += P;
        if (m.in_off >= m.in_bytes) (void) fail(m, "mark", p.mark_in(m.in_mark));   // that card's own mark
    };
    for (PeerMove& m : peer_moves_)
        if (m.layer == layer)
            while (m.in_off < m.in_bytes && !tier_failed_) piece(m);
    for (size_t i = 0; i < peer_moves_.size() && pieces > 0; ++i)
        for (PeerMove& m = peer_moves_[i]; m.in_off < m.in_bytes && pieces > 0 && !tier_failed_; --pieces) piece(m);
}

bool ExpertTier::fail_cuda(const char* op, cudaError_t ce) {
    if (ce == cudaSuccess) return false;
    basalt::log::error(s_.area.c_str(), "tier issue %s: %s", op, cudaGetErrorString(ce));
    tier_failed_ = true;
    return true;
}

void ExpertTier::issue_range(int layer_lo, int layer_hi, int pieces) {
    if (gap_marked_) {
        if (fail_cuda("gap wait copy", cudaStreamWaitEvent(copy_stream_, gap_ev_, 0)) ||
            fail_cuda("gap wait out", cudaStreamWaitEvent(out_stream_, gap_ev_, 0))) {
            gap_marked_ = false;
            return;
        }
        for (size_t c = 0; c < peers_.size(); ++c)   // every card with work queued waits for the gap (an event of any card is legal)
            for (const PeerMove& m : peer_moves_)
                if (m.card == (int) c) {
                    if (fail_cuda("gap wait second card", peers_[c]->copies_after(gap_ev_))) {
                        gap_marked_ = false;
                        return;
                    }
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

int ExpertTier::fetch(int layer, Lookup& lk, const Use* use, const std::vector<int>* warm) {
    return fetch_impl(layer, lk, use, nullptr, warm);
}

int ExpertTier::fetch_rows(int layer, Lookup& lk, const int* start, const std::vector<int>* warm) {
    return fetch_impl(layer, lk, nullptr, start, warm);
}

int ExpertTier::fetch_impl(int layer, Lookup& lk, const Use* use, const int* start, const std::vector<int>* warm) {
    fetch_active_.store(false, std::memory_order_relaxed);   // an early return leaves no stale fetch for finish_cpu to observe
    fetch_scratch_used_ = false;
    if (s_.diag_tier_frozen) return 0;
    if (direct_vram_ssd_) return fetch_direct_ssd(layer, lk, use, start);
    const bool spilling = reads_.is_open();
    const bool use_scratch = fetch_scratch_ != nullptr && fetch_scratch_banks_ > 0 && fetch_scratch_bank_bytes_ > 0;
    // with the RAM tier caching the file the bus stays with the reads and the promotions unless fetch_spill_hits
    // can stage ready RAM hits into fetch scratch or copy slots
    if (spilling && (!s_.fetch_spill_hits || !use_scratch)) return 0;
    int np = 0, nf = 0, n_read = 0;   // of nf, n_read wait for the file
    // Without scratch a fetch needs a permanent slot. The read-ahead path chooses those fetches by use,
    // including first misses. With scratch even a miss that cannot take a slot can cross the bus.
    const auto warmed = [&](int i) {
        return warm && std::find(warm->begin(), warm->end(), lk.experts[i]) != warm->end();
    };
    const auto eligible = [&](int i) {
        // read_misses assigns a pinned destination before the read completes. Only the CPU waits for that read.
        return !lk.dropped[i] && !lk.reading[i] && pinned(layer, lk.experts[i]) && cuda_pinned(layer) &&
               (warm || use_scratch || s_.admit_uses == 0 || lk.again[i]);
    };
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || warmed(i)) continue;
        ++(eligible(i) ? np : nf);
        n_read += lk.reading[i];
    }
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
    const float share = bus_share_[regime].load(std::memory_order_relaxed);
    bool observe = true;
    int left;
    if (warm) {
        const bool probe = np > 0 && np + nf >= 2 && (bus_probe_tick_.fetch_add(1, std::memory_order_relaxed) & 7u) == 0;
        const auto split = core::policy::cold_bus_split(np, nf, share, probe);
        left = split.copies;
        observe = split.observe && (!spilling || nf == 0);
    } else {
        left = core::policy::adaptive_bus_count(np, nf, share);
        // An all-bus layer gives finish_cpu no observation. Occasionally leave one miss on the CPU.
        if (nf == 0 && np >= 2 && left >= np && (bus_probe_tick_.fetch_add(1, std::memory_order_relaxed) & 31u) == 0) left = np - 1;
        // Beside file reads the usual split leaves the CPU's first batch short. Occasionally measure the ready misses alone.
        if (spilling && nf > 0) {
            observe = ram_pool_.on() && np >= 2 && n_read == nf &&
                      (bus_probe_tick_.fetch_add(1, std::memory_order_relaxed) & 7u) == 0;
            if (observe) left = core::policy::ready_bus_count(np, share);
        }
    }
    // A second card fetches a link-weighted share of the bus's misses over its own link into a scratch slot and computes
    // them there (half on symmetric links; proportionally less/more on asymmetric PCIe topologies). Their main card slots
    // are claimed all the same (when they earn one), filled behind the window's work as a promotion is.
    core::PeerExperts* pc = peer_for(layer);   // this layer's second card: it computes the experts it fetches
    const double link0 = (size_t) layer < rates_.size() ? rates_[(size_t) layer].link0 : 1.0;
    const double link1 = (size_t) layer < rates_.size() ? rates_[(size_t) layer].link1 : 1.0;
    int far = (pc && pc->armed()) ? std::min(core::policy::adaptive_peer_bus_count(left, link0, link1), pc->scratch_free()) : 0;
    const auto earns_slot = [&](int i) -> bool {
        if (s_.admit_uses > 0 && !lk.again[i]) return false;
        if (s_.admit_margin > 0 && vram_by_use()) {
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
    // On non-spilling tiers whose main-card homes can swap to RAM, streaming fetch_scratch misses into the
    // delayed promotion path lets hot fetched misses compete for cold main-card (and compact peer) homes instead of
    // thrashing warm ext_ copies or being skipped by promote() once lk.fetched is set.
    const bool defer_home_promo =
        !spilling && use_scratch && !warm && homes_.main > 0 && cuda_pinned(layer) &&
        (peers_.empty() ? (tiered_ram(layer) || !exact_places(layer) || home_swaps_)
                        : (exact_places(layer) && home_swaps_));
    int order[kMaxK];
    int n_ord = 0;
    bool ord_earns[kMaxK] = {};
    uint64_t ord_bytes[kMaxK] = {};
    const bool per_exp = has_per_expert(layer);
    for (int i = lk.k - 1; i >= 0; --i) {
        if (lk.dev[i] || lk.peer[i] || !eligible(i) || warmed(i)) continue;   // pinned sources only
        order[n_ord++] = i;
        if (per_exp) {
            ord_earns[i] = use_scratch && protect_lru && !defer_home_promo && earns_slot(i);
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
            if (warm && vram_by_use()) {
                const size_t offset = (size_t) layer * n_expert_;
                return looks_[offset + lk.experts[a]] > looks_[offset + lk.experts[b]];
            }
            return lk.again[a] && !lk.again[b];
        });
    }
    int started = 0;
    int far_started = 0;
    const int bank = fetch_scratch_bank_;
    uint64_t scratch_off = 0;
    bool waited_scratch = false;
    // After a refused submission the rest of the layer's misses stay on the CPU.
    const auto refused = [&](const char* op, cudaError_t ce) {
        if (ce == cudaSuccess) return false;
        basalt::log::error(s_.area.c_str(), "tier fetch layer %d %s: %s", layer, op, cudaGetErrorString(ce));
        tier_failed_ = true;
        return true;
    };
    for (int idx = 0; idx < n_ord && left > 0 && !tier_failed_; ++idx) {
        const int i = order[idx];
        --left;
        const uint64_t e_bytes = blob_bytes_at(layer, lk.experts[i]);
        const bool admit = !use_scratch
                               ? true
                               : (defer_home_promo
                                      ? false
                                      : (single_miss_scratch ? (lk.again[i] && earns_slot(i))
                                                             : (!protect_lru || earns_slot(i))));
        if (far > 0 && pc->scratch_fits(e_bytes)) {
            // A read-ahead miss can use peer scratch on its first visit. Only pay for a second transfer
            // to the main card after the expert has earned a slot.
            bool claimed = false;
            if (admit && (!warm || earns_slot(i))) {
                const int32_t slot = claim(layer, lk.experts[i], lk.host[i], copy_stream_, false, false, /*later=*/true);
                if (slot < 0 && !use_scratch) continue;
                claimed = slot >= 0;
            }
            lk.peer[i] = pc->fetch(lk.experts[i], lk.host[i], e_bytes);
            if (!lk.peer[i]) continue;
            hold_upload(layer, lk.experts[i], pc, nullptr);
            if (!claimed && (spilling || defer_home_promo)) promote_pinned(layer, lk, i);
            --far;
            ++far_started;
        } else {
            int32_t slot = -1;
            bool direct_ext = false;
            if (defer_home_promo && lk.again[i] && ext_per_layer_ > 0 && !ram_in_flight(layer, lk.experts[i])) {
                // If this repeat miss earned an ext_ copy slot on the faster main card (not a base home),
                // write directly into that ext_ slot on fetch_stream_ in ONE H2D transfer instead of copying
                // through fetch_scratch_ and repeating the H2D on copy_stream_.
                uint64_t best = ~0ull;
                const int32_t vs = oldest_slot(layer, /*homes_too=*/true, best, e_bytes);
                if (vs >= base_slots() && best != tick_) {
                    const size_t base = (size_t) layer * n_expert_;
                    const int32_t vo = owner_[(size_t) vs];
                    const uint16_t lv = (vo >= 0 && vram_by_use()) ? looks_[base + vo] : 0;
                    if (!(s_.admit_margin > 0 && vram_by_use() && (int) looks_[base + lk.experts[i]] < (int) lv + s_.admit_margin)) {
                        slot = claim(layer, lk.experts[i], lk.host[i], fetch_stream_, /*homes_too=*/false, /*whole=*/true, /*later=*/false);
                        direct_ext = slot >= 0;
                    }
                }
            }
            if (!direct_ext && admit) {
                // With one card and read-ahead these copies are also the way new experts enter the cache.
                // Give a burst of hits in the last eight windows a short lead over stale counts.
                const uint64_t recent_span = warm && !pc ? core::policy::recent_look_span(n_layers_) : 0;
                slot = claim(layer, lk.experts[i], lk.host[i], fetch_stream_, false, /*whole=*/true, /*later=*/false, recent_span);
            }
            if (slot >= 0) {
                lk.dev[i] = slot_ptr(slot);
                lk.host[i] = nullptr;
                ++started;
            } else if (use_scratch && !tier_failed_) {
                const uint64_t aligned = (e_bytes + 255ull) & ~uint64_t(255u);
                if (scratch_off + aligned > fetch_scratch_bank_bytes_) continue;
                if (!waited_scratch && fetch_scratch_released_[bank]) {
                    if (refused("scratch wait", cudaStreamWaitEvent(fetch_stream_, fetch_done_ev_[bank], 0))) continue;
                    fetch_scratch_released_[bank] = false;
                    waited_scratch = true;
                }
                uint8_t* dst = fetch_scratch_ + (size_t) bank * (size_t) fetch_scratch_bank_bytes_ + (size_t) scratch_off;
                if (refused("scratch copy", cudaMemcpyAsync(dst, lk.host[i], e_bytes, cudaMemcpyHostToDevice, fetch_stream_)))
                    continue;
                hold_upload(layer, lk.experts[i], nullptr, fetch_ev_);
                // Scratch fetches stream through temporary VRAM without evicting warm copy slots; pass them to the
                // delayed promotion path (home or copy slot) before clearing the host source for this window.
                if (spilling || defer_home_promo) {
                    const size_t before = queue_.size();
                    promote_pinned(layer, lk, i);
                    if (defer_home_promo && peers_.empty() && !split_stage() && queue_.size() > before && queue_.back().home_to) {
                        queue_.back().scratch = dst;
                        queue_.back().scratch_tick = tick_;
                    }
                }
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
        // Without the event nothing marks the end of these copies: wait for them here (await_fetch() then errors).
        if (refused("event", cudaEventRecord(fetch_ev_, fetch_stream_))) (void) cudaStreamSynchronize(fetch_stream_);
        (void) cudaStreamQuery(fetch_stream_);   // submit the copies now: the driver can hold queued work until a query
        cudaStreamWaitEvent(copy_stream_, fetch_ev_, 0);   // keep background promotions behind this layer's critical-path fetch
    }
    if (observe && (started > 0 || far_started > 0)) {
        fetch_main_ = started > 0;
        fetch_peer_ = far_started > 0 ? pc : nullptr;
        fetch_active_.store(true, std::memory_order_release);   // finish_cpu weighs the fetch event(s) against the CPU share
    }
    return started;
}

bool ExpertTier::await_fetch(cudaStream_t main, std::string& err) {
    // A failed tier may have no event behind this window's copies (fetch_impl).
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    if (direct_vram_ssd_) return await_direct_ssd(main, err);
    const cudaError_t ce = cudaStreamWaitEvent(main, fetch_ev_, 0);
    if (ce == cudaSuccess) return true;
    err = std::string("waiting for expert fetch: ") + cudaGetErrorString(ce);
    return false;
}

// A fetched home promotion already has its incoming bytes on the card. Preserve the outgoing home
// first, then fill its slot on the same stream. Leave older or partly issued swaps on the host path.
void ExpertTier::swap_from_scratch(cudaEvent_t done) {
    bool waited = false;
    for (auto it = queue_.begin(); it != queue_.end() && !tier_failed_;) {
        Queued& q = *it;
        if (!q.scratch || q.scratch_tick != tick_ || q.off || q.home_off) {
            ++it;
            continue;
        }
        if (!waited && fail_cuda("scratch wait", cudaStreamWaitEvent(out_stream_, done, 0))) break;
        waited = true;
        if (fail_cuda("home D2H", cudaMemcpyAsync(q.home_to, q.dst, q.home_bytes, cudaMemcpyDeviceToHost, out_stream_)) ||
            fail_cuda("home D2D", cudaMemcpyAsync(q.dst, q.scratch, q.bytes, cudaMemcpyDeviceToDevice, out_stream_)) ||
            fail_cuda("home event", cudaEventRecord(events_[(size_t) q.p.event], out_stream_))) break;
        pending_.push_back(q.p);
        it = queue_.erase(it);
    }
    // The next fetch must wait for the D2D reads too, even if a later submission failed.
    if (waited && fail_cuda("scratch release", cudaEventRecord(done, out_stream_)))
        (void) cudaStreamSynchronize(out_stream_);
}

void ExpertTier::release_fetch(cudaStream_t main) {
    if (overflow_used_) {
        if (cudaEventRecord(overflow_ev_, main) == cudaSuccess) overflow_busy_ = true;
        else if (cudaStreamSynchronize(main) != cudaSuccess) tier_failed_ = true;
        overflow_used_ = false;
    }
    for (int slot : mapped_reads_) {
        if (cudaEventRecord(stage_ev_[slot], main) == cudaSuccess) stage_in_flight_[slot] = true;
        else if (cudaStreamSynchronize(main) != cudaSuccess) tier_failed_ = true;
    }
    mapped_reads_.clear();
    if (!fetch_scratch_used_ || fetch_scratch_banks_ <= 0) return;
    const int bank = fetch_scratch_bank_;
    fetch_scratch_used_ = false;
    // Without the event the next fetch into this bank would not wait for the window: wait for it here instead.
    if (fetch_done_ev_[bank]) {
        fetch_scratch_released_[bank] = cudaEventRecord(fetch_done_ev_[bank], main) == cudaSuccess;
        if (!fetch_scratch_released_[bank] && cudaStreamSynchronize(main) != cudaSuccess) tier_failed_ = true;
        if (fetch_scratch_released_[bank] && !queue_.empty() && !tier_failed_) swap_from_scratch(fetch_done_ev_[bank]);
    }
    if (fetch_scratch_banks_ > 1) fetch_scratch_bank_ ^= 1;
}

}  // namespace basalt::core
