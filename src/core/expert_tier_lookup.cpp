// src/core/expert_tier_lookup.cpp - the routed-expert tiers' work of a token: the landing of the copies in flight, the
// lookup of a layer's picks, the CPU rows, and the claims, fetches and promotions of copies.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/ram_classes.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "expert_tier_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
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
    // Only a peer signaling completion on the primary card can defer its finish.
    // A host worker owns the other shares and must collect their rows itself.
    for (const auto& p : peers_) {
        if (p && p->p2p_signal()) {
            std::string pe;
            (void) p->finish(nullptr, pe);
        }
    }
    drain_direct_pending();
    std::string err;
    if (!await_reads(err)) basalt::log::error(s_.area.c_str(), "%s", err.c_str());
    wait_stage_all();
    land_all();
    if (drain_restore) finish_deferred_restore(/*cancel_queued=*/false);
}

void ExpertTier::begin_token(int n_tokens) {
    if (!uses_.empty() && core::policy::use_half_life(token_, (uint64_t) n_tokens))
        for (uint16_t& u : uses_) u >>= 1;
    const int half_life = core::policy::look_half_life(s_.victim_half_life, homes_, frozen());
    if (!looks_.empty() && core::policy::crosses(token_, (uint64_t) n_tokens, (uint64_t) half_life))
        for (uint16_t& u : looks_) u >>= 1;
    token_ += (uint64_t) n_tokens;
    claims_ = 0;
    claim_cap_ = s_.claims_per_row > 0 ? s_.claims_per_row * std::max(n_tokens, 1) : (int) kMaxPending;
    window_tokens_.store(std::max(n_tokens, 1), std::memory_order_relaxed);
}

void ExpertTier::forget_use() {
    prompt_hits_.clear();
    prompt_until_.clear();
    std::fill(looks_.begin(), looks_.end(), (uint16_t) 0);
    std::fill(ema_main_.begin(), ema_main_.end(), 0.0f);
    std::fill(ema_peer_.begin(), ema_peer_.end(), 0.0f);
    std::fill(ema_obs_.begin(), ema_obs_.end(), 0u);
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
        lk.dropped[i] = e == -1 && route_tail_skip_ > 0;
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
        map_.note(layer, e);
        if (!profile_looks_.empty()) ++profile_looks_[idx];
        if (!looks_.empty()) core::policy::count_look(looks_[idx]);
        const int32_t s = res_[idx];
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

void ExpertTier::start_cpu(int layer, const float* x, const Lookup& lk, float* rows, bool reading) {
    if (!fmt_at_.empty() && has_per_expert(layer)) {
        cpu_start_grouped(layer, x, lk, nullptr, nullptr, nullptr, rows, reading);
        return;
    }
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
    int n = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
        cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
        cpu_jobs_[n].blob = lk.host[i];
        cpu_jobs_[n].nt = 1;
        cpu_jobs_[n].nact[0] = act_;
        cpu_jobs_[n].out[0] = rows + (size_t) i * (size_t) s_.n_embd;
        ++n;
    }
    if (!n) {
        cpu_batch_active_ = false;
        return;
    }
    kernels::cpu::native_quant_act(f, x, act_);
    cpu_batch_active_ = pool_->start_split_multi_native(f, cpu_jobs_, n);
}

void ExpertTier::start_cpu_window(int layer, const float* x, const Lookup& lk, const Use* use, float* rows, bool reading) {
    int start[kMaxK + 1], tok[kMaxK * kMaxWindow], row[kMaxK * kMaxWindow];
    int e = 0;
    for (int i = 0; i < lk.k; ++i) {
        start[i] = e;
        for (int j = 0; j < use[i].nt; ++j, ++e) {
            tok[e] = use[i].tok[j];
            row[e] = use[i].row[j];
        }
    }
    start[lk.k] = e;
    start_cpu_rows(layer, x, lk, start, tok, row, rows, reading);
}

void ExpertTier::start_cpu_rows(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                                float* rows, bool reading) {
    if (!fmt_at_.empty() && has_per_expert(layer)) {
        cpu_start_grouped(layer, x, lk, start, tok, row, rows, reading);
        return;
    }
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
    const size_t n_embd = (size_t) s_.n_embd;
    bool quantized[kMaxRows] = {};
    int n = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
        for (int j = start[i]; j < start[i + 1]; ++j) {
            if ((j - start[i]) % kernels::cpu::MAXT == 0) {   // a job takes MAXT rows: the expert's next rows start another
                if (n == kMaxJobs) break;
                cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                cpu_jobs_[n].blob = lk.host[i];
                ++n;
            }
            kernels::cpu::ExpertJobMulti& jb = cpu_jobs_[n - 1];
            const int t = tok[j];
            if (!quantized[t]) {
                kernels::cpu::native_quant_act(f, x + (size_t) t * n_embd, act_ + (size_t) t * act_stride_);
                quantized[t] = true;
            }
            jb.nact[jb.nt] = act_ + (size_t) t * act_stride_;
            jb.out[jb.nt] = rows + (size_t) row[j] * n_embd;
            ++jb.nt;
        }
    }
    cpu_batch_active_ = n > 0 && pool_->start_split_multi_native(f, cpu_jobs_, n);
}

// v8: a layer whose experts have types of their own.  Experts that share the same activation format and kernel family
// (e.g. all PAIR1 bitrates on an STQ layer) run together in ONE asynchronous pool batch via per-job `ExpertJobMulti::fmt`,
// eliminating synchronous host waits between bitrates so CPU work fully overlaps GPU execution.
void ExpertTier::cpu_start_grouped(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                                   float* rows, bool reading) {
    const size_t n_embd = (size_t) s_.n_embd;
    const size_t base = (size_t) layer * (size_t) n_expert_;
    bool done[kMaxK] = {};
    cpu_batch_active_ = false;
    auto is_exl3_fam = [](int t) { return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t); };
    for (int i0 = 0; i0 < lk.k; ++i0) {
        if (done[i0] || lk.dev[i0] || lk.peer[i0] || lk.dropped[i0] || lk.reading[i0] != reading) continue;
        // Only if a layer genuinely mixes incompatible activation formats (e.g. GGUF + STQ) do we finish the previous batch.
        if (cpu_batch_active_) {
            cpu_batch_active_ = false;
            pool_->finish_split_multi_native();
        }
        const kernels::cpu::NativeFmt& f = fmt_at_[base + (size_t) lk.experts[i0]];
        const bool fam0 = is_exl3_fam(f.gu_type);
        bool quantized[kMaxRows] = {};
        int n = 0;
        for (int i = i0; i < lk.k; ++i) {
            if (done[i] || lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
            const kernels::cpu::NativeFmt& fi = fmt_at_[base + (size_t) lk.experts[i]];
            if (fi.gu_act != f.gu_act || is_exl3_fam(fi.gu_type) != fam0) continue;
            done[i] = true;
            if (start == nullptr) {
                cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                cpu_jobs_[n].blob = lk.host[i];
                cpu_jobs_[n].fmt = &fi;
                cpu_jobs_[n].nt = 1;
                cpu_jobs_[n].nact[0] = act_;
                cpu_jobs_[n].out[0] = rows + (size_t) i * n_embd;
                ++n;
                continue;
            }
            for (int j = start[i]; j < start[i + 1]; ++j) {
                if ((j - start[i]) % kernels::cpu::MAXT == 0) {
                    if (n == kMaxJobs) break;
                    cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                    cpu_jobs_[n].blob = lk.host[i];
                    cpu_jobs_[n].fmt = &fi;
                    ++n;
                }
                kernels::cpu::ExpertJobMulti& jb = cpu_jobs_[n - 1];
                const int t = tok[j];
                if (!quantized[t]) {
                    kernels::cpu::native_quant_act(f, x + (size_t) t * n_embd, act_ + (size_t) t * act_stride_);
                    quantized[t] = true;
                }
                jb.nact[jb.nt] = act_ + (size_t) t * act_stride_;
                jb.out[jb.nt] = rows + (size_t) row[j] * n_embd;
                ++jb.nt;
            }
        }
        if (start == nullptr && n > 0) kernels::cpu::native_quant_act(f, x, act_);
        if (n > 0) cpu_batch_active_ = pool_->start_split_multi_native(f, cpu_jobs_, n);
    }
}

void ExpertTier::finish_cpu() {
    const bool had_cpu = cpu_batch_active_;
    if (cpu_batch_active_) {
        cpu_batch_active_ = false;
        pool_->finish_split_multi_native();
    }
    if (!fetch_active_.exchange(false, std::memory_order_acquire) || !had_cpu) return;
    const cudaError_t q = fetch_main_ ? cudaEventQuery(fetch_ev_) : cudaSuccess;   // never a sync: the bus may still be copying
    const bool peer_busy = fetch_peer_ && fetch_peer_->fetch_busy();
    if (q == cudaSuccess || q == cudaErrorNotReady) {
        // the CPU share just joined: either PCIe link still busy says the bus share was too big, both idle says it was small.
        // Only a layer that ran a CPU batch beside the bus measures anything: with every miss on the bus the query says
        // busy no matter how the split performs.
        const bool bus_busy = (q == cudaErrorNotReady) || peer_busy;
        const int reg = core::policy::bus_regime(window_tokens_.load(std::memory_order_relaxed));
        const float cur = bus_share_[reg].load(std::memory_order_relaxed);
        const uint32_t obs = bus_obs_[reg].fetch_add(1, std::memory_order_relaxed);
        bus_share_[reg].store(core::policy::update_bus_share(cur, bus_busy, obs), std::memory_order_relaxed);
    }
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
    blobs_.clear();
    for (int i = 0; i < k; ++i) {
        reading[i] = false;
        const int e = ids[i];
        if (e < 0 || e >= n_expert_ || res_[base + e] >= 0 || pinned(layer, e) || (!peers_.empty() && peer_blob(layer, e))) {
            for (int j = 0; j < i; ++j) {
                if (!reading[j] || ids[j] != e) continue;
                reading[i] = true;
                read_index_[i] = read_index_[j];
                break;
            }
            continue;
        }
        int32_t slot;
        if (tiered_ram(layer)) {
            slot = class_place(e);
            if (slot < 0) continue;
        } else if (!vacant_ram_.empty() && !vacant_ram_[(size_t) layer].empty()) {
            slot = vacant_ram_[(size_t) layer].back();
            vacant_ram_[(size_t) layer].pop_back();
        } else {
            const int v = looks
                ? core::policy::pick_victim_by_use(&ram_idx_[base], &used[base], looks, n_expert_, ids, k, tick_, recent_span)
                : core::policy::pick_victim(&ram_idx_[base], &used[base], n_expert_, ids, k);
            if (v < 0) continue;   // every place holds one of `ids`: the CPU reads this one from the mapped file
            slot = ram_idx_[base + v];
            ram_idx_[base + v] = -1;
        }
        ram_idx_[base + e] = slot;
        const auto read = (int) blobs_.size();
        read_index_[i] = read;
        read_experts_[read] = e;
        blobs_.push_back({blob_off_at(layer, e), blob_bytes_at(layer, e), place_ptr(layer, slot), &read_states_[read]});
        reading[i] = true;
    }
    if (blobs_.empty()) return true;
    read_ += (int64_t) blobs_.size();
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
    const int n = reads_.next_landed(read_states_, read_index_, reading, landed, k);
    return (n > 0 || finish_reads(err)) ? n : -1;
}

bool ExpertTier::finish_reads(std::string& err) {
    const bool success = reads_.wait(err);
    if (direct_vram_ssd_ && direct_pending_.empty()) finish_dispatch(success);
    if (success) return true;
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
    int n;
    while ((n = next_landed(left, sub.reading, lk.k, err)) > 0) {
        if (start) start_cpu_rows(layer, x, sub, start, tok, row, rows, /*reading=*/true);
        else start_cpu(layer, x, sub, rows, /*reading=*/true);
        finish_cpu();
    }
    return n == 0;
}

bool ExpertTier::can_stage_ssd_reads(int layer) const {
    return !s_.diag_tier_frozen && s_.fetch_spill_hits && peers_.empty() && !direct_vram_ssd_ && !visit_reads_ &&
           fetch_scratch_ != nullptr && fetch_scratch_banks_ > 0 && fetch_scratch_bank_bytes_ > 0 && cuda_pinned(layer);
}

bool ExpertTier::finish_reading_hybrid(int layer, const float* x, Lookup& lk, const int* start, const int* tok, const int* row,
                                       float* rows, cudaStream_t main, const SsdGpuDispatch& dispatch_gpu, std::string& err) {
    const bool can_stage = can_stage_ssd_reads(layer);
    const auto rows_of = [&](int i) { return start ? start[i + 1] - start[i] : 1; };
    const auto bytes_of = [&](int i) { return blob_bytes_at(layer, lk.experts[i]); };
    const auto eligible = [&](int i) { return can_stage && lk.host[i] != nullptr && pinned(layer, lk.experts[i]); };
    const auto cuda_ok = [&](const char* op, cudaError_t ce) {
        if (ce == cudaSuccess) return true;
        err = s_.name + ": staging a landed file read (" + op + "): " + cudaGetErrorString(ce);
        return false;
    };

    // The landed experts the CPU takes wait in `queued` while the pool runs a batch, the caller's share first. A batch
    // holds at most kMaxSplitMulti jobs: the pool runs a larger one whole in start, which would hold up the staging.
    Lookup sub = lk;
    int queued[kMaxK], head = 0, tail = 0;
    const auto progress_cpu = [&](bool drain) {
        for (;;) {
            if (cpu_batch_active_) {
                if (!drain && !pool_->split_multi_done()) return;
                finish_cpu();
            }
            if (head == tail) return;
            std::fill(sub.reading, sub.reading + sub.k, false);
            const int first = head;
            for (int jobs = 0; head < tail; ++head) {
                jobs += (rows_of(queued[head]) + kernels::cpu::MAXT - 1) / kernels::cpu::MAXT;
                if (head > first && jobs > kernels::cpu::ExpertPool::kMaxSplitMulti) break;
                sub.reading[queued[head]] = true;
            }
            if (start) start_cpu_rows(layer, x, sub, start, tok, row, rows, /*reading=*/true);
            else start_cpu(layer, x, sub, rows, /*reading=*/true);
        }
    };

    // The staged blobs of the whole drain share the bank the layer's own fetch did not take (or, with one bank, follow it
    // behind its release), each at its own offset, so an upload never overwrites a blob a queued kernel still reads.
    const int bank = fetch_scratch_bank_;
    uint64_t scratch_off = 0;
    bool waited_scratch = false;
    const auto stage = [&](int i, uint64_t bytes, uint64_t aligned) {
        if (!waited_scratch && fetch_scratch_released_[bank]) {
            if (!cuda_ok("bank wait", cudaStreamWaitEvent(fetch_stream_, fetch_done_ev_[bank], 0))) return false;
            fetch_scratch_released_[bank] = false;
            waited_scratch = true;
        }
        uint8_t* dst = fetch_scratch_ + (size_t) bank * (size_t) fetch_scratch_bank_bytes_ + (size_t) scratch_off;
        if (!cuda_ok("upload", cudaMemcpyAsync(dst, lk.host[i], bytes, cudaMemcpyHostToDevice, fetch_stream_))) return false;
        promote_pinned(layer, lk, i);   // counts toward a slot like a CPU use, while `lk` still has the host source
        scratch_off += aligned;
        lk.dev[i] = dst;
        lk.host[i] = nullptr;
        lk.fetched[i] = true;
        --cpu_;
        ++fetched_;
        return true;
    };

    bool left[kMaxK], landed[kMaxK];
    std::copy(lk.reading, lk.reading + lk.k, left);
    bool ok = true, unread = false;
    while (ok && std::find(left, left + lk.k, true) != left + lk.k) {
        progress_cpu(/*drain=*/false);
        // with the pool busy its end matters as much as the next read's, so neither is waited for alone
        const int n = reads_.next_landed(read_states_, read_index_, left, landed, lk.k, /*wait=*/!cpu_batch_active_);
        if (n < 0) {   // finish_reads reports it
            unread = true;
            break;
        }
        if (n == 0) {
            platform::cpu_relax();
            continue;
        }
        int cand[kMaxK], nc = 0;
        for (int i = 0; i < lk.k; ++i)
            if (landed[i] && !lk.dev[i] && !lk.peer[i] && !lk.dropped[i]) cand[nc++] = i;
        if (nc == 0) continue;
        // One upload serves all of an expert's rows, and its time follows the blob's size where the CPU's hardly does:
        // the experts of the most rows, then the smallest, go first.
        if (nc > 1)
            std::stable_sort(cand, cand + nc, [&](int a, int b) {
                const int na = rows_of(a), nb = rows_of(b);
                return na != nb ? na > nb : bytes_of(a) < bytes_of(b);
            });
        progress_cpu(/*drain=*/false);   // the pool may have gone idle since
        const int n_elig = (int) std::count_if(cand, cand + nc, eligible);
        const bool lone_big = nc == 1 && rows_of(cand[0]) == 1 && bytes_of(cand[0]) > core::policy::kSsdLoneBigBytes;
        const int want_gpu = core::policy::ssd_gpu_want(nc, n_elig, cpu_batch_active_, lone_big);
        int gpu_idx[kMaxK], n_gpu = 0;
        for (int c = 0; ok && c < nc; ++c) {
            const int i = cand[c];
            const uint64_t bytes = bytes_of(i), aligned = (bytes + 255ull) & ~uint64_t(255u);
            if (n_gpu < want_gpu && eligible(i) && scratch_off + aligned <= fetch_scratch_bank_bytes_) {
                ok = stage(i, bytes, aligned);
                if (ok) gpu_idx[n_gpu++] = i;
            } else {
                queued[tail++] = i;
            }
        }
        if (ok && n_gpu > 0) {
            ok = cuda_ok("upload event", cudaEventRecord(fetch_ev_, fetch_stream_));
            (void) cudaStreamQuery(fetch_stream_);   // submit the uploads now
            // background promotions stay behind the uploads this layer waits for
            ok = ok && cuda_ok("promotion fence", cudaStreamWaitEvent(copy_stream_, fetch_ev_, 0)) &&
                 dispatch_gpu(gpu_idx, n_gpu, fetch_ev_, err);
            (void) cudaStreamQuery(main);
        }
        if (ok) progress_cpu(/*drain=*/false);   // the CPU's part of this batch starts beside the uploads
    }

    // Every way out waits for the reads: they write into RAM places, and a failed one gives its place up.
    std::string late;
    const bool reads_ok = finish_reads(ok ? err : late);
    ok = ok && reads_ok && !unread;
    if (ok) progress_cpu(/*drain=*/true);
    if (scratch_off > 0) {
        const cudaError_t ce = cudaEventRecord(fetch_done_ev_[bank], main);
        fetch_scratch_released_[bank] = ce == cudaSuccess;
        if (ok) ok = cuda_ok("bank release", ce);
        if (fetch_scratch_banks_ > 1) fetch_scratch_bank_ ^= 1;
    }
    if (ok) return true;
    finish_cpu();
    // nothing may still read the RAM places, the bank or the caller's rows once the layer has failed
    for (cudaStream_t st : {fetch_stream_, main})
        if (cudaStreamSynchronize(st) != cudaSuccess) tier_failed_ = true;
    return false;
}

}  // namespace basalt::core
