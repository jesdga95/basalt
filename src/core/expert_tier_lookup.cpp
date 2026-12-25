// src/core/expert_tier_lookup.cpp - the routed-expert tiers' work of a token: the landing of the copies in flight, the
// lookup of a layer's picks, the CPU rows, and the claims, fetches and promotions of copies.
#include "basalt/core/lab_clock.hpp"
#include "basalt/core/expert_tier.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "expert_tier_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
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
    if (slot < nb) return cache_.device_slot(phys_.empty() ? slot : phys_[(size_t) slot]);
    const int32_t i = (int32_t) (slot - nb);
    return ext_.device_slot(direct_phys_.empty() ? i : direct_phys_[(size_t) i]);
}

void ExpertTier::apply(const Pending& p) {
    const size_t in = (size_t) p.layer * n_expert_ + p.expert;
    res_[in] = p.slot;
    busy_[(size_t) p.slot] = 0;
    free_events_.push_back(p.event);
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
        spare_[(size_t) p.layer] = ram_idx_[in];
        ram_idx_[in] = -1;
    }
}

void ExpertTier::apply(const PeerMove& m) {
    const size_t base = (size_t) m.layer * n_expert_;
    core::PeerExperts* p = peers_[(size_t) m.card].get();   // m.slot is that card's local slot
    p->admit(m.layer, m.out, -1);
    p->admit(m.layer, m.in, m.slot);
    ram_idx_[base + m.out] = m.place;
    spare_[(size_t) m.layer] = ram_idx_[base + m.in];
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
    if (lands_late()) {
        size_t still = 0;
        for (size_t i = 0; i < pending_.size(); ++i) {
            const Pending p = pending_[i];
            if (p.layer == layer && cudaEventQuery(events_[(size_t) p.event]) == cudaSuccess) apply(p);
            else pending_[still++] = p;
        }
        pending_.resize(still);
        return;
    }
    issue(layer, 0);
    size_t keep = 0;
    for (size_t i = 0; i < pending_.size(); ++i) {
        const Pending p = pending_[i];
        if (p.layer != layer) {
            pending_[keep++] = p;
            continue;
        }
        if (const cudaError_t ce = cudaEventSynchronize(events_[(size_t) p.event]); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier land layer %d sync: %s", layer, cudaGetErrorString(ce));
        apply(p);
    }
    pending_.resize(keep);
    if (peer_moves_.empty()) return;
    std::string err;
    keep = 0;
    for (size_t i = 0; i < peer_moves_.size(); ++i) {
        const PeerMove m = peer_moves_[i];
        if (m.layer != layer) {
            peer_moves_[keep++] = m;
            continue;
        }
        peers_[(size_t) m.card]->read_until(m.in_mark, err);
        apply(m);
    }
    peer_moves_.resize(keep);
}

void ExpertTier::land_all() {
    finish_bulk();
    issue(-1, kAllPieces);
    for (const Pending& p : pending_) {
        if (const cudaError_t ce = cudaEventSynchronize(events_[(size_t) p.event]); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier land_all layer %d sync: %s", p.layer, cudaGetErrorString(ce));
        apply(p);
    }
    pending_.clear();
    claims_ = 0;
    if (peer_moves_.empty()) return;
    std::string err;
    for (const auto& p : peers_) p->read_wait(err);
    for (const PeerMove& m : peer_moves_) apply(m);
    peer_moves_.clear();
}

void ExpertTier::settle() {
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
    for (const auto& [name, st] : std::array<std::pair<const char*, cudaStream_t>, 3>{
             {{"copy", copy_stream_}, {"out", out_stream_}, {"fetch", fetch_stream_}}}) {
        if (const cudaError_t ce = cudaStreamSynchronize(st); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier settle %s sync: %s", name, cudaGetErrorString(ce));
    }
}

void ExpertTier::begin_token(int n_tokens) {
    poll_bulk();   // lab
    window_from_ = tick_ + 1;
    if (!uses_.empty() && core::policy::use_half_life(token_, (uint64_t) n_tokens))
        for (uint16_t& u : uses_) u >>= 1;
    if (!looks_.empty() && core::policy::crosses(token_, (uint64_t) n_tokens, (uint64_t) s_.victim_half_life))
        for (uint16_t& u : looks_) u >>= 1;
    token_ += (uint64_t) n_tokens;
    claims_ = 0;
    claim_cap_ = s_.claims_per_row > 0 ? s_.claims_per_row * std::max(n_tokens, 1) : (int) kMaxPending;
    window_tokens_.store(std::max(n_tokens, 1), std::memory_order_relaxed);
}

void ExpertTier::forget_use() {
    std::fill(looks_.begin(), looks_.end(), (uint16_t) 0);
    std::fill(ema_main_.begin(), ema_main_.end(), 0.0f);
    std::fill(ema_peer_.begin(), ema_peer_.end(), 0.0f);
    std::fill(ema_obs_.begin(), ema_obs_.end(), 0u);
}

std::string ExpertTier::lab_where(int l, int e, const uint8_t* bytes, bool on_card) const {
    const size_t idx = (size_t) l * n_expert_ + (size_t) e;
    const uint64_t n = blob_bytes_at(l, e);
    std::vector<uint8_t> want(n), got(n);
    std::string s = "slot " + std::to_string(res_[idx]) + ", place " + std::to_string(ram_idx_[idx]);
    if (!bytes || !platform::pread_all(s_.fd, want.data(), n, blob_off_at(l, e))) return s + ", not compared";
    if (on_card) (void) cudaMemcpy(got.data(), bytes, n, cudaMemcpyDeviceToHost);
    else std::memcpy(got.data(), bytes, n);
    uint64_t differ = 0, first = n, last = 0;
    for (uint64_t i = 0; i < n; ++i)
        if (got[i] != want[i]) ++differ, first = std::min(first, i), last = i;
    return s + (differ == 0 ? ", bytes as in the file" : ", " + std::to_string(differ) + " of " + std::to_string(n) + " bytes differ, from " + std::to_string(first) + " to " + std::to_string(last));
}

void ExpertTier::check_held(int n) {
    settle();
    static std::mt19937_64 rng(1);
    int card = 0, ram = 0, wrong = 0;
    std::vector<uint8_t> want, got;
    for (int i = 0, tries = 0; i < n && tries < 40000; ++tries) {
        const int l = (int) (rng() % (uint64_t) n_layers_), e = (int) (rng() % (uint64_t) n_expert_);
        const int32_t slot = res_[(size_t) l * n_expert_ + e];
        if (slot < 0 && !pinned(l, e)) continue;
        ++i;
        const uint64_t bytes = blob_bytes_at(l, e);
        want.resize(bytes), got.resize(bytes);
        if (!platform::pread_all(s_.fd, want.data(), bytes, blob_off_at(l, e))) { ++wrong; continue; }
        if (slot >= 0) {
            ++card;
            wrong += cudaMemcpy(got.data(), slot_ptr(slot), bytes, cudaMemcpyDeviceToHost) != cudaSuccess || std::memcmp(got.data(), want.data(), bytes) != 0;
        }
        if (pinned(l, e)) {
            ++ram;
            wrong += std::memcmp(blob_of(l, e), want.data(), bytes) != 0;
        }
    }
    basalt::log::info(s_.area.c_str(), "check: %d experts on the card and %d in RAM compared with the file, %d differ", card, ram, wrong);
    static const char* const path = std::getenv("LAB_LOG");
    if (std::FILE* const f = path != nullptr && *path != 0 ? std::fopen(path, "a") : nullptr; f != nullptr) {
        std::fprintf(f, "check: %d experts on the card and %d in RAM compared with the file, %d differ\n", card, ram, wrong);
        std::fclose(f);
    }
}

bool ExpertTier::lookup(int layer, const int32_t* ids, int k, Lookup& lk, std::string& err) {
    drain_direct_pending();
    land(layer);
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    const uint64_t now = ++tick_;
    lk.k = k;
    if (reads_.is_open() && !direct_vram_ssd_ && !read_misses(layer, ids, k, lk.reading, err)) return false;
    if (direct_vram_ssd_) std::fill(lk.reading, lk.reading + k, false);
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
            ++(core::policy::file_lookup(pinned(layer, e), lk.reading[i]) ? file_hits_ : ram_hits_);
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

std::vector<ExpertTier::CardSlots> ExpertTier::slots_by_card() const {
    int dev = device_;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    std::vector<CardSlots> out{{dev, slots(), (uint64_t) (cache_.mapped_bytes() + ext_.mapped_bytes()) - lent_bytes_}};
    for (const auto& p : peers_)
        if (p) out.push_back({p->device(), p->cache().slots(), (uint64_t) p->cache().mapped_bytes()});
    return out;
}

uint64_t ExpertTier::ram_bytes() const {
    if (ram_.empty() || cover_ <= 0) return 0;
    uint64_t n = 0;
    for (int l = 0; l < n_layers_; ++l)
        n += (!ram_compact_.empty() && ram_compact_[(size_t) l])
                 ? ram_compact_span_[(size_t) l]
                 : (uint64_t) (cover_ + ((!spare_.empty() && spare_[(size_t) l] >= 0) ? 1 : 0)) *
                       s_.layers[(size_t) l].blob_bytes;
    return n;
}

int64_t ExpertTier::gpu_slots() const {
    int64_t n = slots();
    for (const auto& p : peers_)
        if (p) n += p->cache().slots();
    return n;
}

void ExpertTier::expert_pairs(std::vector<uint8_t>& pair_home, std::vector<uint32_t>& lookups) {
    if (!map_.is_open()) map_.open(n_layers_, n_expert_);
    pair_home.clear();
    for (int l = 0; l < n_layers_; ++l)
        for (int e = 0; e < n_expert_; ++e) {
            const Source s = locate(l, e);
            pair_home.push_back((uint8_t) (s.dev ? ExpertHome::Vram : s.peer ? ExpertHome::Peer : s.pinned ? ExpertHome::Ram : ExpertHome::File));
        }
    map_.take(lookups);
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

const uint8_t* ExpertTier::host_blob(int layer, int e) const {
    if (pinned(layer, e) || homes_.file > 0) return blob_of(layer, e);
    return nullptr;
}

const uint8_t* ExpertTier::pinned_blob(int layer, int e) const {
    return pinned(layer, e) && cuda_pinned(layer) ? blob_of(layer, e) : nullptr;
}

bool ExpertTier::all_on_main() const {
    if (tier_failed_ || n_layers_ <= 0 || n_expert_ <= 0 || !pending_.empty() || !queue_.empty() || !bulk_pending_.empty() ||
        ext_zero_pending_)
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
    if (aside_) return aside_start(f, n);   // lab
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

void ExpertTier::aside_start(const kernels::cpu::NativeFmt& f, int n) {
    if (n <= 0) return;
    aside_fmt_ = &f, aside_n_ = n, aside_active_ = true;
    if (!aside_thread_.joinable())
        aside_thread_ = std::thread([this] {
            uint32_t seen = 0;
            for (;;) {
                uint32_t now = seen;
                for (int spin = 0; (now = aside_go_.load(std::memory_order_acquire)) == seen;)   // the next batch comes within a layer as a rule: looked for a while before sleeping
                    if (++spin < 4000) platform::cpu_relax();
                    else aside_go_.wait(seen, std::memory_order_acquire);
                seen = now;
                if (aside_quit_.load(std::memory_order_acquire)) return;
                pool_->run_split_multi_native(*aside_fmt_, cpu_jobs_, aside_n_, /*decode=*/true);
                aside_done_.store(seen, std::memory_order_release);
            }
        });
    aside_go_.fetch_add(1, std::memory_order_release);
    aside_go_.notify_one();
}

void ExpertTier::aside_stop() {
    if (!aside_thread_.joinable()) return;
    if (aside_active_) finish_cpu();
    aside_quit_.store(true, std::memory_order_release);
    aside_go_.fetch_add(1, std::memory_order_release);
    aside_go_.notify_one();
    aside_thread_.join();
}

void ExpertTier::finish_cpu() {
    if (aside_active_) {   // lab
        aside_active_ = false;
        const uint32_t want = aside_go_.load(std::memory_order_relaxed);
        while (aside_done_.load(std::memory_order_acquire) != want) platform::cpu_relax();
        return;
    }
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
    if (!await_reads(err)) return false;
    const size_t base = (size_t) layer * n_expert_;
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
        const int32_t slot = take_place(layer, ids, k, keep_twice);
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

void ExpertTier::pool_open() {
    static const bool on = [] { const char* v = std::getenv("LAB_POOL"); return v != nullptr && v[0] == '1'; }();
    if (!on || span_ > 0 || homes_.file == 0 || homes_.main > 0 || cover_ <= 0 || !peers_.empty() || any_per_expert()) return;
    for (int l = 0; l < n_layers_; ++l)
        if (!cuda_pinned(l) || (!ram_compact_.empty() && ram_compact_[(size_t) l])) return;
    span_ = cover_ + 1;
    for (int l = 0; l < n_layers_; ++l)
        for (int e = 0; e < n_expert_; ++e)
            if (int32_t& p = ram_idx_[(size_t) l * n_expert_ + e]; p >= 0) p += l * span_;
    // the start order gave the layers their stamps one after the other: the same rank counts the same in all of them now
    std::vector<int32_t> by((size_t) n_expert_);
    const uint64_t from = tick_ + 1;
    for (int l = 0; l < n_layers_; ++l) {
        const uint64_t* const st = &stamp_[(size_t) l * n_expert_];
        for (int e = 0; e < n_expert_; ++e) by[(size_t) e] = e;
        std::stable_sort(by.begin(), by.end(), [&](int32_t a, int32_t b) { return st[a] < st[b]; });
        for (int k = 0; k < n_expert_; ++k)
            if (st[by[(size_t) k]] > 0) stamp_[(size_t) l * n_expert_ + by[(size_t) k]] = from + (uint64_t) k;
    }
    tick_ = from + (uint64_t) n_expert_;
    basalt::log::info(s_.area.c_str(), "lab pool: %d layers share %d RAM places", n_layers_, n_layers_ * span_);
}

int32_t ExpertTier::take_place(int layer, const int32_t* busy, int n_busy, bool keep_twice, int busy_layer) {
    if (!vacant_ram_.empty() && !vacant_ram_[(size_t) layer].empty()) {
        const int32_t p = vacant_ram_[(size_t) layer].back();
        vacant_ram_[(size_t) layer].pop_back();
        return p;
    }
    const size_t base = (size_t) layer * n_expert_;
    int64_t v = -1;
    if (span_ == 0 && !guests_.empty()) (void) cudaStreamSynchronize(guest_stream_);   // a copy to a guest place may still read the victim's
    if (span_ == 0) {
        const int e = core::policy::pick_victim(&ram_idx_[base], &stamp_[base], n_expert_, busy, n_busy, keep_twice ? nullptr : &res_[base]);
        if (e >= 0) v = (int64_t) base + e;
    } else {
        size_t held[2 * kMaxPending + kMaxK * kMaxWindow + 64];   // sources of copies on their way to the card, and the experts in use now
        size_t n = 0;
        const auto hold = [&](int l, int e) { if (e >= 0 && n < std::size(held)) held[n++] = (size_t) l * n_expert_ + (size_t) e; };
        for (const Pending& p : pending_) hold(p.layer, p.expert);
        for (const Queued& q : queue_) hold(q.p.layer, q.p.expert);
        for (int i = 0; i < n_busy; ++i) hold(busy_layer < 0 ? layer : busy_layer, busy[i]);
        for (const Guest& g : guests_)
            if (g.layer >= 0 && cudaEventQuery(g.in) != cudaSuccess) hold(g.layer, g.expert);
        const uint64_t need = s_.layers[(size_t) layer].blob_bytes;
        const bool ruled = lab_rule() > 0 && !hot_.empty();
        float best_worth = 0.0f;
        bool best_twice = false;
        // What this window has asked for stays: a layer may still wait for its read, or the processor may be at it, while the layers after it are looked at and take places for
        // theirs. By age it was safe by itself; by worth an expert just read for the first time would be the first to go.
        for (const uint64_t from : {ruled ? window_from_ : ~0ull, ~0ull}) {
        if (v >= 0 || (only_cold_ && from == ~0ull)) break;
        for (int64_t i = 0; i < (int64_t) ram_idx_.size(); ++i) {
            const int32_t p = ram_idx_[(size_t) i];
            if (p < 0) continue;
            const bool twice = res_[(size_t) i] >= 0;
            if (!twice && stamp_[(size_t) i] >= from) continue;
            if (bulk_late_ && bulk_src_[(size_t) i] != 0) continue;   // lab: a copy to the card still reads it
            if (twice && published_ && held_pub_[(size_t) i] != 0) continue;   // lab: the card does not know yet that it has it: this window may still need the copy in RAM
            const float w = ruled && from != ~0ull && !twice ? worth((size_t) i) : 0.0f;
            if (v >= 0 && (twice != best_twice ? best_twice : w != best_worth ? w > best_worth : stamp_[(size_t) i] >= stamp_[(size_t) v])) continue;
            if (s_.layers[(size_t) (p / span_)].blob_bytes < need || std::find(held, held + n, (size_t) i) != held + n) continue;
            v = i;
            best_twice = twice;
            best_worth = from == ~0ull && ruled ? 0.0f : w;   // the second time by age alone
        }
        }
    }
    if (v < 0) return -1;
    if (least_gain_ > 0.0f && res_[(size_t) v] < 0 && worth((size_t) v) >= least_gain_) {   // lab: LAB_LEARN_OVER: the one that would go is worth too much for this read
        ++not_worth_;
        return -1;
    }
    const int32_t p = ram_idx_[(size_t) v];
    ram_idx_[(size_t) v] = -1;
    if (!named_.empty()) named_[(size_t) v] = 0;
    return p;
}

int ExpertTier::lab_early() {
    static const int d = [] { const char* v = std::getenv("LAB_EARLY"); return v != nullptr ? std::atoi(v) : 0; }();
    return d;
}

int ExpertTier::learn_beside() {
    static const int n = [] { const char* v = std::getenv("LAB_LEARN_BESIDE"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}

bool ExpertTier::lab_ghost() {
    static const bool on = [] { const char* v = std::getenv("LAB_GHOST"); return v != nullptr && v[0] == '1'; }();
    return on;
}

void ExpertTier::peek(int layer, const int32_t* ids, int k, Lookup& lk) {
    lk.k = k;
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        lk.experts[i] = e;
        lk.again[i] = lk.fetched[i] = lk.reading[i] = lk.guest[i] = false;
        lk.dev[i] = lk.peer[i] = lk.host[i] = nullptr;
        if (e >= 0 && e < n_expert_) {
            if (const int32_t s = res_[(size_t) layer * n_expert_ + e]; s >= 0) lk.dev[i] = slot_ptr(s);
            else if (const uint8_t* g = guest_at(layer, e, /*keep=*/true)) lk.dev[i] = g, lk.guest[i] = true;
            else if (pinned(layer, e)) lk.host[i] = blob_of(layer, e);
        }
        lk.dropped[i] = lk.dev[i] == nullptr && lk.host[i] == nullptr;
    }
}

int ExpertTier::lab_guests() {
    static const int n = [] { const char* v = std::getenv("LAB_GUESTS"); return v != nullptr ? std::clamp(std::atoi(v), 0, 64) : 0; }();
    return n;
}

void ExpertTier::guests_open() {
    if (std::getenv("LAB_SEE_GUESTS") != nullptr && std::getenv("LAB_SEE_GUESTS0") == nullptr && s_.profile_layer_lo <= 0) return;   // they are the second card's: it is idle while the first one runs
    if (lab_guests() == 0 || !guests_.empty() || !lab_ghost() || homes_.main > 0 || !peers_.empty() || any_per_expert()) return;
    for (const ExpertTierSpec::Layer& l : s_.layers) guest_stride_ = std::max<uint64_t>(guest_stride_, (l.blob_bytes + 255) / 256 * 256);
    guests_.resize((size_t) lab_guests());
    bool ok = cudaMalloc((void**) &guest_mem_, guests_.size() * guest_stride_) == cudaSuccess &&
              cudaStreamCreateWithFlags(&guest_stream_, cudaStreamNonBlocking) == cudaSuccess;
    for (Guest& g : guests_) ok = ok && cudaEventCreateWithFlags(&g.in, cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        guests_close();
    }
    basalt::log::info(s_.area.c_str(), "lab guests: %zu places of %.1f MiB", guests_.size(), (double) guest_stride_ / 1048576.0);
}

void ExpertTier::guests_close() {
    if (guest_stream_) cudaStreamSynchronize(guest_stream_);
    for (Guest& g : guests_)
        if (g.in) cudaEventDestroy(g.in);
    guests_.clear();
    if (guest_mem_) cudaFree(guest_mem_);
    if (guest_stream_) cudaStreamDestroy(guest_stream_);
    guest_mem_ = nullptr, guest_stream_ = nullptr;
}

void ExpertTier::note_wait(double ms) {
    int map = 0;
    for (int j = 0; j < n_early_; ++j)
        if (const Later* b = early_[kMaxK - 1 - j]; b != nullptr) map += b->by_map;
    const int kind = !blobs_.empty() ? 0 : map > 0 ? 1 : 2;   // the slowest of them counts
    ++wait_[kind].n, wait_[kind].ms += ms;
    wait_by_.resize((size_t) n_layers_ * 2);
    wait_by_[(size_t) read_layer_ * 2 + (kind > 0)] += (float) ms;
    wait_[0].experts += (long) blobs_.size(), wait_[1].experts += map, wait_[2].experts += n_early_ - map;
}

int ExpertTier::guests_moving() const {
    int n = 0;
    for (const Guest& g : guests_) n += g.layer >= 0 && cudaEventQuery(g.in) != cudaSuccess;
    return n;
}

const uint8_t* ExpertTier::guest_at(int layer, int e, bool keep) {
    for (size_t i = 0; i < guests_.size(); ++i) {
        Guest& g = guests_[i];
        if (g.layer != layer || g.expert != e) continue;
        if (cudaEventQuery(g.in) != cudaSuccess) return nullptr;
        if (keep) g.token = token_;
        return guest_mem_ + i * guest_stride_;
    }
    return nullptr;
}

// The place taken is one that nothing on the card reads any more: a layer before the last lookup's has been computed when that lookup's
// ids arrived, and a place of an earlier token that was not used again in this one is free as well.
void ExpertTier::invite(int layer, int e) {
    if (guests_.empty() || tier_failed_ || !pinned(layer, e) || !cuda_pinned(layer) || res_[(size_t) layer * n_expert_ + e] >= 0) return;
    for (Guest& g : guests_)
        if (g.layer == layer && g.expert == e) {
            g.token = token_;
            return;
        }
    // LAB_GUEST_QUEUE=N: no more than N copies on their way at once, or they go on beside the true pass and slow the card's small transfers
    static const int most = [] { const char* v = std::getenv("LAB_GUEST_QUEUE"); return v != nullptr ? std::atoi(v) : 64; }();
    int moving = 0;
    for (const Guest& g : guests_) moving += g.layer >= 0 && cudaEventQuery(g.in) != cudaSuccess;
    if (moving >= most) {
        ++guests_late_;
        return;
    }
    for (size_t n = 0; n < guests_.size(); ++n) {
        const size_t i = (guest_next_ + n) % guests_.size();
        Guest& g = guests_[i];
        if (g.layer >= read_layer_ && g.token == token_) continue;
        guest_next_ = i + 1;
        g.layer = layer, g.expert = e, g.token = token_;
        if (cudaMemcpyAsync(guest_mem_ + i * guest_stride_, blob_of(layer, e), blob_bytes_at(layer, e), cudaMemcpyHostToDevice, guest_stream_) != cudaSuccess ||
            cudaEventRecord(g.in, guest_stream_) != cudaSuccess) {
            (void) cudaGetLastError();
            g.layer = g.expert = -1;
            return;
        }
        (void) cudaStreamQuery(guest_stream_);   // submit it now
        ++guests_in_;
        return;
    }
    ++guests_late_;
}

void ExpertTier::invite_landed() {
    if (guests_.empty()) return;
    for (const auto& b : later_) {
        const int l = b->layer, e = b->expert;
        if (l <= read_layer_ || b->job.state.load(std::memory_order_acquire) != 1) continue;
        ram_idx_[(size_t) l * n_expert_ + e] = b->slot;   // as later_land does
        ++learned_;
        b->layer = -1;
        invite(l, e);
    }
}

bool ExpertTier::reads_landed() const {
    for (size_t i = 0; i < blobs_.size(); ++i)
        if (read_states_[i].load(std::memory_order_acquire) == FileReads::State::Pending) return false;
    for (int j = 0; j < n_early_; ++j)
        if (const Later* b = early_[kMaxK - 1 - j]; b != nullptr && b->job.state.load(std::memory_order_acquire) == 0) return false;
    core::LabQueueReads::blocking().store(0, std::memory_order_relaxed);
    return true;
}

bool ExpertTier::at_hand_or_coming(int layer, int e) const {
    if (at_hand(layer, e)) return true;
    for (const auto& b : later_)
        if (b->layer == layer && b->expert == e) return true;
    return false;
}

bool ExpertTier::early(int layer, int e, const int32_t* busy, int n_busy, int patient) {
    const size_t base = (size_t) layer * n_expert_;
    if (later_.empty() || tier_failed_ || at_hand(layer, e)) return false;
    Later* to = nullptr;
    for (const auto& b : later_) {
        if (b->layer == layer && b->expert == e) {
            later_reads_->raise(&b->job, /*now=*/false);
            return false;
        }
        if (to == nullptr && b->layer == -1) to = b.get();
    }
    if (to == nullptr) {
        ++unlearned_;
        return false;
    }
    land(layer);   // a copy to the card may still be read from the place that is given up
    if (at_hand(layer, e)) return false;
    const int32_t slot = take_place(layer, busy, n_busy);
    if (slot < 0) return false;
    to->layer = layer, to->expert = e, to->slot = slot;
    to->job.off = blob_off_at(layer, e), to->job.bytes = blob_bytes_at(layer, e);
    to->job.dst = place_ptr(layer, slot, e);
    to->job.slack = slack_ > 0;
    to->job.low = false;
    to->job.patient = patient > 0, to->job.near = patient > 1, to->by_map = patient > 0;
    named_[base + e] = 1;
    stamp_[base + e] = tick_ + (patient == 1 ? (uint64_t) n_layers_ : 0);   // (LAB_FORESEE: the second card's part of the window begins later, and must still find it there)
    ++early_reads_;
    later_reads_->push(&to->job);
    return true;
}

int64_t ExpertTier::lab_at_hand(int* hottest) const {
    int64_t n = 0, right = 0;
    std::vector<int32_t> by((size_t) n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        int mine = 0;
        for (int e = 0; e < n_expert_; ++e) mine += res_[base + e] >= 0 || pinned(l, e), by[(size_t) e] = e;
        n += mine;
        if (heat_.empty()) continue;
        std::partial_sort(by.begin(), by.begin() + mine, by.end(), [&](int32_t a, int32_t b) { return heat_[base + a] != heat_[base + b] ? heat_[base + a] > heat_[base + b] : a < b; });
        for (int i = 0; i < mine; ++i) right += res_[base + by[(size_t) i]] >= 0 || pinned(l, by[(size_t) i]);
    }
    if (hottest) *hottest = n > 0 ? (int) (100 * right / n) : 0;
    return n;
}

double ExpertTier::prompt_heat() {
    static const double h = [] { const char* v = std::getenv("LAB_PROMPT_HEAT"); return v != nullptr ? std::atof(v) : 0.0; }();
    return h;
}

void ExpertTier::heat_add(int layer, const int32_t* ids, int n_tokens, int k, const uint8_t* marks) {
    if (heat_.empty()) heat_.assign((size_t) n_layers_ * n_expert_, 0.0f);
    float* const h = &heat_[(size_t) layer * n_expert_];
    heat_age(layer);
    const double g = std::exp2(-1.0 / prompt_heat());
    const float old = (float) std::pow(g, n_tokens);
    for (int e = 0; e < n_expert_; ++e) h[e] *= old;
    double w = std::pow(g, n_tokens - 1);
    for (int t = 0; t < n_tokens; ++t, w /= g)
        for (int j = 0; j < k; ++j)
            if (const int e = ids[(size_t) t * k + j]; e >= 0 && e < n_expert_) h[e] += (float) w;
    if (!hot_.empty())   // the reply's count goes on from the prompt's; that one halves every prompt_heat() tokens, so it adds up to more
        for (int e = 0; e < n_expert_; ++e) hot_[(size_t) layer * n_expert_ + e] = h[e] * (float) (128.0 / prompt_heat()), hot_at_[(size_t) layer * n_expert_ + e] = token_;
    // lab: LAB_MARK_HEAT=N: a use by a chat's mark (the user's, the assistant's, the end of a turn) counts N times. Marks may lose nothing, so what is missing for them has to be read, and every turn has the same ones:
    // counted once, their experts were gone again each time (half the reads of a prompt of 150 tokens)
    static const float mark_heat = [] { const char* v = std::getenv("LAB_MARK_HEAT"); return v != nullptr ? (float) std::atof(v) : 1.0f; }();
    if (marks != nullptr && mark_heat > 1.0f)
        for (int t = 0; t < n_tokens; ++t)
            for (int j = 0; j < k && marks[t]; ++j)
                if (const int e = ids[(size_t) t * k + j]; e >= 0 && e < n_expert_) h[e] += mark_heat - 1.0f;
    if (sq_.empty()) return;
    for (int e = 0; e < n_expert_; ++e) {   // the reply's tokens count on from here; the prompt's are older by the tokens behind them
        const size_t id = (size_t) layer * n_expert_ + e;
        for (int g3 = 0; g3 < 3; ++g3) sq_[id][(size_t) g3] *= ExpertTier::old(g3, token_ - sq_at_[id]) * ExpertTier::old(g3, (uint64_t) n_tokens);
        sq_at_[id] = token_;
    }
    static constexpr float kPlace[6] = {0.091f, 0.044f, 0.026f, 0.018f, 0.013f, 0.010f};
    for (int t = std::max(0, n_tokens - 4096); t < n_tokens; ++t)
        for (int j = 0; j < k; ++j)
            if (const int e = ids[(size_t) t * k + j]; e >= 0 && e < n_expert_)
                for (int g3 = 0; g3 < 3; ++g3) sq_[(size_t) layer * n_expert_ + e][(size_t) g3] += kPlace[std::min(j, 5)] * ExpertTier::old(g3, (uint64_t) (n_tokens - 1 - t));
}

// lab: LAB_HEAT_ALL=1: what the replies choose counts toward the heat as well. An agent's turns are short prompts between replies: by the prompts alone each of them moved the cards back to the prompt before.
bool ExpertTier::heat_all() {
    static const bool on = [] { const char* v = std::getenv("LAB_HEAT_ALL"); return v != nullptr && v[0] == '1' && prompt_heat() > 0.0; }();
    return on;
}

void ExpertTier::heat_age(int layer) {   // the layer's heat, older by the reply's tokens since it was last looked at
    if (!heat_all()) return;
    if (heat_at_.empty()) heat_at_.assign((size_t) n_layers_, token_);
    const uint64_t d = token_ - heat_at_[(size_t) layer];
    heat_at_[(size_t) layer] = token_;
    if (d == 0 || heat_.empty()) return;
    const float f = (float) std::exp2(-(double) d / prompt_heat());
    float* const h = &heat_[(size_t) layer * n_expert_];
    for (int e = 0; e < n_expert_; ++e) h[e] *= f;
}

void ExpertTier::heat_plan(int layer, std::vector<int32_t>& in, std::vector<int32_t>& out) const {
    in.clear(), out.clear();
    if (heat_.empty() || !cuda_pinned(layer) || !peers_.empty()) return;
    const size_t base = (size_t) layer * n_expert_;
    const float* const h = &heat_[base];
    const auto worth = [&](int e) { return res_[base + e] >= 0 ? -1.0f : h[e]; };   // held twice: it costs nothing to leave
    for (int e = 0; e < n_expert_; ++e) {
        if (pinned(layer, e)) {
            out.push_back(e);
        } else if (res_[base + e] < 0 && h[e] > 0.0f) {
            in.push_back(e);
        }
    }
    std::sort(in.begin(), in.end(), [&](int32_t a, int32_t b) { return h[a] != h[b] ? h[a] > h[b] : a < b; });
    std::sort(out.begin(), out.end(), [&](int32_t a, int32_t b) { return worth(a) != worth(b) ? worth(a) < worth(b) : a < b; });
    size_t n = 0;
    while (n < in.size() && n < out.size() && h[in[n]] > worth(out[n]) + 0.5f) ++n;
    in.resize(n), out.resize(n);
}

uint8_t* ExpertTier::heat_take(int layer, int in, int out) {
    const size_t base = (size_t) layer * n_expert_;
    const int32_t slot = ram_idx_[base + out];
    ram_idx_[base + out] = -1;
    ram_idx_[base + in] = slot;
    ++heated_;
    return place_ptr(layer, slot, in);
}

void ExpertTier::heat_plan_card(int layer, std::vector<int32_t>& in, std::vector<int32_t>& out) const {
    in.clear(), out.clear();
    if (heat_.empty() || !base_cap_.empty() || !ext_cap_.empty() || homes_.main > 0 || !peers_.empty()) return;
    const size_t base = (size_t) layer * n_expert_;
    const float* const h = &heat_[base];
    for (int e = 0; e < n_expert_; ++e) {
        if (const int32_t s = res_[base + e]; s >= 0) {
            if (!busy_[(size_t) s]) out.push_back(e);
        } else if (h[e] > 0.0f) {
            in.push_back(e);
        }
    }
    std::sort(in.begin(), in.end(), [&](int32_t a, int32_t b) { return h[a] != h[b] ? h[a] > h[b] : a < b; });
    std::sort(out.begin(), out.end(), [&](int32_t a, int32_t b) { return h[a] != h[b] ? h[a] < h[b] : a < b; });
    size_t n = 0;
    while (n < in.size() && n < out.size() && h[in[n]] > h[out[n]] + 0.5f) ++n;
    in.resize(n), out.resize(n);
}

uint8_t* ExpertTier::heat_take_card(int layer, int in, int out) {
    const size_t base = (size_t) layer * n_expert_;
    const int32_t slot = res_[base + out];
    res_[base + out] = -1;
    res_[base + in] = slot;
    owner_[(size_t) slot] = in;
    ++heated_card_;
    return const_cast<uint8_t*>(slot_ptr(slot));
}

ExpertTier::Coldest ExpertTier::heat_coldest(int layer, const std::vector<uint8_t>& free, bool card_only) const {
    Coldest c;
    if (heat_.empty() || !cuda_pinned(layer)) return c;
    const size_t base = (size_t) layer * n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        if (!free[(size_t) e]) continue;
        const int32_t s = res_[base + e];
        const bool ram = !card_only && pinned(layer, e), twice = ram && s >= 0;
        if (!ram && (s < 0 || busy_[(size_t) s])) continue;
        const float h = heat_[base + e];
        if (c.expert >= 0 && (twice != c.twice ? c.twice : h >= c.heat)) continue;
        c = {e, !ram, twice, h};
    }
    return c;
}

bool ExpertTier::heat_swap(int layer, int in, int out, uint8_t*& slot, uint8_t*& place) {
    const size_t base = (size_t) layer * n_expert_;
    const int32_t s = res_[base + out], p = ram_idx_[base + in];
    if (s < 0 || p < 0 || res_[base + in] >= 0 || ram_idx_[base + out] >= 0 || busy_[(size_t) s]) return false;
    res_[base + out] = -1, res_[base + in] = s, owner_[(size_t) s] = in;
    ram_idx_[base + in] = -1, ram_idx_[base + out] = p;
    slot = const_cast<uint8_t*>(slot_ptr(s)), place = place_ptr(layer, p, out);
    ++heated_card_;
    return true;
}

void ExpertTier::heat_stamp(int layer) {
    if (heat_.empty()) return;
    const size_t base = (size_t) layer * n_expert_;
    std::vector<int32_t> held;
    for (int e = 0; e < n_expert_; ++e)
        if (pinned(layer, e) || res_[base + e] >= 0) held.push_back(e);
    std::sort(held.begin(), held.end(), [&](int32_t a, int32_t b) {
        const float x = heat_[base + a], y = heat_[base + b];
        return x != y ? x < y : a < b;
    });
    for (int32_t e : held) stamp_[base + e] = ++tick_;
}

void ExpertTier::later_land(bool wait) {
    for (const auto& b : later_) {
        if (b->layer < 0 || (!wait && b->job.state.load(std::memory_order_acquire) == 0)) continue;
        if (wait && b->job.low) (void) later_reads_->drop(&b->job);   // nobody waits for it: not begun, not read
        if (later_reads_->wait(&b->job)) {
            ram_idx_[(size_t) b->layer * n_expert_ + b->expert] = b->slot;
            ++learned_;
        } else {
            if (vacant_ram_.empty()) vacant_ram_.resize((size_t) n_layers_);
            vacant_ram_[(size_t) b->layer].push_back(b->slot);
        }
        b->layer = -1;
    }
}

int ExpertTier::lab_hot() {
    static const int n = [] { const char* v = std::getenv("LAB_HOT"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}

void ExpertTier::learn_hot(int layer, const int32_t* wants, int n, const int32_t* ids, int k) {
    const auto coming = [&](int l, int e) {
        for (const auto& b : later_)
            if (b->layer == l && b->expert == e) return true;
        return false;
    };
    const auto here = [&](const Wish& w) { return res_[(size_t) w.layer * n_expert_ + w.expert] >= 0 || pinned(w.layer, w.expert) || coming(w.layer, w.expert); };
    const auto id = [&](const Wish& w) { return (size_t) w.layer * n_expert_ + w.expert; };
    for (int i = 0; i < n; ++i) {
        const Wish w{layer, wants[i]};
        if (w.expert < 0 || w.expert >= n_expert_ || std::find(ids, ids + k, w.expert) != ids + k || here(w)) continue;
        stamp_[id(w)] = tick_;
        warm(id(w), 1.0f);
        if (wished_[id(w)]) continue;
        if ((int) wishes_.size() >= lab_hot()) {
            const auto cold = std::min_element(wishes_.begin(), wishes_.end(), [&](const Wish& a, const Wish& b) { return worth(id(a)) < worth(id(b)); });
            ++unlearned_;
            if (worth(id(*cold)) >= worth(id(w))) continue;
            wished_[id(*cold)] = 0;
            wishes_.erase(cold);
        }
        wishes_.push_back(w);
        wished_[id(w)] = 1;
    }
    for (;;) {
        Later* to = nullptr;
        int mine = 0;
        for (const auto& b : later_) {
            if (b->layer == -1) to = b.get();
            else mine += b->job.low;
        }
        if (to == nullptr || mine >= learn_beside()) return;
        std::erase_if(wishes_, [&](const Wish& w) { return here(w) && (wished_[id(w)] = 0, true); });
        if (wishes_.empty()) return;
        const auto best = std::max_element(wishes_.begin(), wishes_.end(), [&](const Wish& a, const Wish& b) { return worth(id(a)) < worth(id(b)); });
        const Wish w = *best;
        if (span_ == 0) land(w.layer);   // a copy to the card may still be read from the place that is given up
        // lab: LAB_LEARN_OVER=x: only for an expert worth x times the one that leaves memory for it. The drive has slow phases after much reading, and every step's small reads wait behind these.
        static const float over = [] { const char* v = std::getenv("LAB_LEARN_OVER"); return v != nullptr ? (float) std::atof(v) : 0.0f; }();
        least_gain_ = over > 0.0f ? worth(id(w)) / over : 0.0f;
        const int32_t slot = take_place(w.layer, ids, k, false, layer);
        least_gain_ = 0.0f;
        if (slot < 0) return;
        wished_[id(w)] = 0;
        wishes_.erase(best);
        to->layer = w.layer, to->expert = w.expert, to->slot = slot;
        to->job.off = blob_off_at(w.layer, w.expert), to->job.bytes = blob_bytes_at(w.layer, w.expert);
        to->job.dst = place_ptr(w.layer, slot, w.expert);
        to->job.slack = slack_ > 0;
        to->job.low = true, to->job.patient = to->job.near = false;
        later_reads_->push(&to->job);
    }
}

void ExpertTier::learn(int layer, const int32_t* wants, int n, const int32_t* ids, int k) {
    const size_t base = (size_t) layer * n_expert_;
    later_land(false);
    static const int uses = [] { const char* v = std::getenv("LAB_USES"); return v ? std::atoi(v) : core::policy::kPromoteUses; }();
    std::vector<int32_t> stay(ids, ids + k);   // their places in RAM are being read
    const bool low = looks_ahead();   // behind the reads the look ahead starts, and never more than its share of the readers
    int mine = 0;
    for (const auto& b : later_) mine += b->layer != -1 && b->job.low;
    for (int i = 0; i < n; ++i) {
        const int e = wants[i];
        if (e < 0 || e >= n_expert_ || res_[base + e] >= 0) continue;
        if (pinned(layer, e)) {   // left out though RAM holds it: a use toward a card all the same (promote counts the computed ones)
            if (std::find(ids, ids + k, e) != ids + k || std::find(stay.begin() + k, stay.end(), e) != stay.end()) continue;
            stamp_[base + e] = tick_;
            if (cuda_pinned(layer) && core::policy::count_use(uses_[base + e], uses) && earns_card(layer, e) &&
                claim(layer, e, blob_of(layer, e), copy_stream_, /*homes_too=*/true, /*whole=*/false, /*later=*/true) >= 0)
                stay.push_back(e);
            continue;
        }
        if (!hot_.empty() && low) continue;   // learn_hot's
        stamp_[base + e] = tick_;
        Later* to = nullptr;
        bool coming = false;
        for (const auto& b : later_) {
            coming = coming || (b->layer == layer && b->expert == e);
            if (to == nullptr && b->layer == -1) to = b.get();
        }
        if (coming) continue;
        if (to == nullptr || (low && mine >= learn_beside())) {
            ++unlearned_;
            continue;
        }
        const int32_t slot = take_place(layer, stay.data(), (int) stay.size());   // the layer's copies landed at its lookup, and the CPU reads only places of `ids`
        if (slot < 0) return;
        to->layer = layer, to->expert = e, to->slot = slot;
        to->job.off = blob_off_at(layer, e), to->job.bytes = blob_bytes_at(layer, e);
        to->job.dst = place_ptr(layer, slot, e);
        to->job.slack = slack_ > 0;
        to->job.low = low, to->job.patient = to->job.near = false;
        ++mine;
        later_reads_->push(&to->job);
    }
    if (!hot_.empty() && low) learn_hot(layer, wants, n, ids, k);
}

bool ExpertTier::await_reads(std::string& err) {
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
    bool dispatched[kMaxK] = {};
    Lookup sub = lk;
    auto& lab = lab::Clock::get();
    auto lap = lab::Clock::C::now();
    for (;;) {
        const FileReads::ReadState* first_pending = nullptr;
        bool any_ready = false;
        for (int i = 0; i < lk.k; ++i) {
            sub.reading[i] = false;
            if (!lk.reading[i] || dispatched[i]) continue;
            const auto& state = read_states_[read_index_[i]];
            switch (state.load(std::memory_order_acquire)) {
                case FileReads::State::Pending:
                    if (!first_pending) first_pending = &state;
                    break;
                case FileReads::State::Ready:
                    sub.reading[i] = true;
                    any_ready = true;
                    break;
                case FileReads::State::Failed:
                    (void) await_reads(err);
                    return false;
            }
        }
        if (!any_ready && first_pending >= &read_states_[kMaxK - n_early_] && n_early_ > 0) {   // only early reads are left
            const auto at = (int) (first_pending - read_states_);
            const bool ok = later_reads_->wait(&early_[at]->job);
            read_states_[at].store(ok ? FileReads::State::Ready : FileReads::State::Failed, std::memory_order_release);
            lab.lap(lab::kReadWait, lap);
            continue;
        }
        if (!any_ready) {
            if (!first_pending) break;
            if (!reads_.wait_one(*first_pending, err)) {
                (void) await_reads(err);
                return false;
            }
            lab.lap(lab::kReadWait, lap);
            continue;
        }
        for (int i = 0; i < lk.k; ++i)
            if (sub.reading[i]) dispatched[i] = true;
        if (start) start_cpu_rows(layer, x, sub, start, tok, row, rows, /*reading=*/true);
        else start_cpu(layer, x, sub, rows, /*reading=*/true);
        finish_cpu();
        lab.lap(lab::kReadCpu, lap);
    }
    const bool all = await_reads(err);
    lab.lap(lab::kReadWait, lap);
    return all;
}

int32_t ExpertTier::oldest_slot(int layer, bool homes_too, uint64_t& best, uint64_t need_bytes) const {
    int32_t slot = -1;
    best = ~0ull;
    uint16_t best_looks = 0;
    uint64_t best_cap = ~0ull;
    bool best_empty = false;
    const size_t base = (size_t) layer * n_expert_;
    const bool ruled = lab_rule() > 0 && !hot_.empty();
    float best_uses = 0.0f;
    auto scan = [&](int64_t lo, int64_t n) {
        for (int64_t s = lo; s < lo + n; ++s) {
            if (busy_[(size_t) s]) continue;
            const uint64_t cap = slot_cap(layer, (int32_t) s);
            if (need_bytes > 0 && cap < need_bytes) continue;
            const int32_t o = owner_[(size_t) s];
            const bool empty = o < 0;
            const uint64_t st = empty ? 0 : stamp_[base + o];
            if (ruled) {   // lab: the least used of late
                if (!empty && st == tick_) continue;
                const float u = empty ? 0.0f : hot_now(base + o);
                if (slot >= 0 && !(empty != best_empty ? empty : empty ? cap < best_cap : u != best_uses ? u < best_uses : st < best)) continue;
                best = st, best_uses = u, best_cap = cap, best_empty = empty, slot = (int32_t) s;
                continue;
            }
            if (!looks_.empty()) {   // by use: an empty slot first (tightest fit), and an expert this very lookup uses stays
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
    if (slot < 0 && !looks_.empty()) best = tick_;
    return slot;
}

int ExpertTier::lab_rule() {
    static const int n = [] { const char* v = std::getenv("LAB_RULE"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}

float ExpertTier::old(int half, uint64_t tokens) {
    constexpr size_t kFar = 4096;
    static const std::vector<float> t = [] {
        std::vector<float> v(3 * kFar);
        for (int h = 0; h < 3; ++h)
            for (size_t d = 0; d < kFar; ++d) v[(size_t) h * kFar + d] = (float) std::exp2(-(double) d / (double) (32 << 2 * h));
        return v;
    }();
    return t[(size_t) half * kFar + std::min<uint64_t>(tokens, kFar - 1)];
}

float ExpertTier::worth(size_t id) const {
    if (sq_.empty()) return hot_now(id);
    const uint64_t d = token_ - sq_at_[id];
    const auto& s = sq_[id];
    return 0.0214f * s[0] * old(0, d) + 0.0054f * s[1] * old(1, d) + 0.00135f * s[2] * old(2, d);
}

void ExpertTier::note_choices(int layer, const int32_t* ids, int n_tokens, int k, const float* reach) {
    if (heat_all() && !heat_.empty()) {
        heat_age(layer);
        for (int t = 0; t < n_tokens; ++t)
            for (int j = 0; j < k; ++j)
                if (const int e = ids[t * k + j]; e >= 0 && e < n_expert_) heat_[(size_t) layer * n_expert_ + e] += reach != nullptr ? reach[t] : 1.0f;
    }
    if (sq_.empty()) return;
    static constexpr float kPlace[6] = {0.091f, 0.044f, 0.026f, 0.018f, 0.013f, 0.010f};   // the mean square of the part of a token's weight its first, second, ... choice has
    for (int t = 0; t < n_tokens; ++t)
        for (int j = 0; j < k; ++j) {
            const int e = ids[t * k + j];
            if (e < 0 || e >= n_expert_) continue;
            const size_t id = (size_t) layer * n_expert_ + e;
            const uint64_t d = token_ - sq_at_[id];
            for (int h = 0; h < 3; ++h) sq_[id][(size_t) h] = sq_[id][(size_t) h] * old(h, d) + (reach != nullptr ? reach[t] : 1.0f) * kPlace[std::min(j, 5)];
            sq_at_[id] = token_;
        }
}

bool ExpertTier::earns_card(int layer, int e) const {
    if (lab_rule() == 0 || hot_.empty()) return true;
    static const float up = [] { const char* v = std::getenv("LAB_RULE_UP"); return v != nullptr ? (float) std::atof(v) : 4.0f; }();
    uint64_t best = 0;
    const int32_t s = oldest_slot(layer, /*homes_too=*/true, best, blob_bytes_at(layer, e));
    if (s < 0) return false;
    const int32_t o = owner_[(size_t) s];
    const size_t base = (size_t) layer * n_expert_;
    return o < 0 || hot_now(base + e) >= up * hot_now(base + o);
}

int32_t ExpertTier::claim(int layer, int e, const uint8_t* src, cudaStream_t stream, bool homes_too, bool whole, bool later) {
    if ((lands_late() || bulk_late_) && on_its_way(layer, e)) return -1;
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
    // lab: LAB_SWAP=1: what leaves the card gets a place in RAM: one whose expert a card holds as well, else the least worthy one's, if that is worth less than it. As it was, it was gone, and it is only the least used of
    // its own layer's places, often worth more than what RAM holds: 2.9 waits for the drive a token instead of 2.4 (research-moe/topic/cards.py)
    static const bool swaps = [] { const char* v = std::getenv("LAB_SWAP"); return v != nullptr && v[0] == '1'; }();
    const size_t base = (size_t) layer * n_expert_;
    bool kept = false;
    if (swaps && later && !home && o >= 0 && span_ > 0 && homes_.main == 0 && peers_.empty() && ram_idx_[base + o] < 0) {
        const int32_t stay[2] = {e, o};
        const float over = std::exchange(least_gain_, std::max(worth(base + o), 1e-9f));
        only_cold_ = true;
        place = take_place(layer, stay, 2);
        only_cold_ = false, least_gain_ = over;
        kept = place >= 0;
        if (!kept) ++not_kept_;
    }
    const int ev = free_events_.back();
    free_events_.pop_back();
    ++promoted_;
    ++claims_;
    if (later) {
        Queued q{{layer, e, slot, ev, home || kept ? o : -1, place, kept}, dst, src,
                 home ? ram_[(size_t) layer] + (size_t) place * slot_stride : kept ? place_ptr(layer, place, o) : nullptr, bytes, home_bytes};
        queue_.push_back(q);
        return slot;
    }
    if (home) pieces(ram_[(size_t) layer] + (size_t) place * slot_stride, dst, home_bytes, cudaMemcpyDeviceToHost);
    pieces(dst, src, bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(events_[(size_t) ev], stream);
    pending_.push_back({layer, e, slot, ev, home ? o : -1, place});
    return slot;
}

void ExpertTier::mark_gap(cudaStream_t main, bool coming) {
    bool left = coming || !queue_.empty();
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

void ExpertTier::issue(int layer, int pieces) {
    if (gap_marked_) {
        cudaStreamWaitEvent(copy_stream_, gap_ev_, 0);
        cudaStreamWaitEvent(out_stream_, gap_ev_, 0);
        for (size_t c = 0; c < peers_.size(); ++c)   // every card with work queued waits for the gap (an event of any card is legal)
            for (const PeerMove& m : peer_moves_)
                if (m.card == (int) c) {
                    peers_[c]->copies_after(gap_ev_);
                    break;
                }
    }
    gap_marked_ = false;
    // the second card's own bus: what one head leaves it (the rest at the window's end)
    if (!peer_moves_.empty()) issue_peer(layer, pieces == kAllPieces ? pieces : std::min(pieces, core::policy::kPeerGapPieces));
    if (queue_.empty()) return;
    const uint64_t P = core::policy::kPieceBytes;
    // A copy engine takes copies in the order they were queued, whatever their stream: a copy queued later (a layer's
    // bus fetch, a window's rows, the drafter's result) would wait for every piece queued before it. A small operation
    // between two pieces lets it go first, after one piece at most. The home's bytes go out on a stream of their own, so
    // the pieces in do not wait for them, nor they for the copies in.
    const auto out = [&](Queued& q) {   // the home q replaces, out to RAM, and the event behind it
        if (!q.home_to || q.home_off >= q.home_bytes) return;
        cudaMemcpyAsync(q.home_to + q.home_off, q.dst + q.home_off, q.home_bytes - q.home_off, cudaMemcpyDeviceToHost, out_stream_);
        cudaMemsetAsync(q.dst + q.home_off, 0, 4, out_stream_);   // out already; the pieces in overwrite it
        q.home_off = q.home_bytes;
        cudaEventRecord(out_events_[(size_t) q.p.event], out_stream_);
    };
    // One copy per run of a promotion's pieces, so the bytes reach the slot in the same order and the same total, in one
    // transfer: a whole 12.58 MB expert goes over the bus faster than thirteen 1 MB pieces, and each piece was a call
    // and a 4-byte memset of its own. `budget` is the pieces this call may issue (the window's gap or all of them).
    const auto drain = [&](Queued& q, int budget) {
        if (q.off >= q.bytes || budget <= 0) return 0;
        if (q.home_to && q.off == 0) {
            out(q);
            cudaStreamWaitEvent(copy_stream_, out_events_[(size_t) q.p.event], 0);
        }
        const uint64_t left = q.bytes - q.off;
        const int n = (int) std::min<uint64_t>((left + P - 1) / P, (uint64_t) budget);
        const uint64_t len = std::min<uint64_t>((uint64_t) n * P, left);
        if (q.off == 0) cudaMemsetAsync(q.dst, 0, 4, copy_stream_);   // the copy overwrites it
        cudaMemcpyAsync(q.dst + q.off, q.src + q.off, len, cudaMemcpyHostToDevice, copy_stream_);
        q.off += len;
        if (q.off >= q.bytes) {
            cudaEventRecord(events_[(size_t) q.p.event], copy_stream_);
            pending_.push_back(q.p);
        }
        return n;
    };
    // the layer's own copies whole: its lookup is next
    for (Queued& q : queue_)
        if (q.p.layer == layer) drain(q, std::numeric_limits<int>::max());
    for (size_t i = 0; i < queue_.size() && pieces > 0; ++i) {
        if (queue_[i].off < queue_[i].bytes)   // the next home goes out while this promotion comes in
            for (size_t j = i + 1; j < queue_.size(); ++j)
                if (queue_[j].home_to && queue_[j].off == 0) {
                    out(queue_[j]);
                    break;
                }
        pieces -= drain(queue_[i], pieces);
    }
    queue_.erase(std::remove_if(queue_.begin(), queue_.end(), [](const Queued& q) { return q.off >= q.bytes; }), queue_.end());
    (void) cudaStreamQuery(out_stream_);   // submit the promotions' copies now, not at the next query
    (void) cudaStreamQuery(copy_stream_);
}

void ExpertTier::issue_after(int layer, cudaEvent_t ev) {
    bool main = false, far = false;
    for (const Queued& q : queue_) main = main || q.p.layer == layer;
    for (const PeerMove& m : peer_moves_) far = far || (m.layer == layer && m.in_off < m.in_bytes);
    if (!main && !far) return;
    if (far) {
        // A peer refill waiting for this merge can block the doorbell's input copy on the same copy engine.
        // Wait on the host so the peer can finish the visits the merge needs.
        if (const cudaError_t ce = cudaEventSynchronize(ev); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier peer merge layer %d sync: %s", layer, cudaGetErrorString(ce));
            tier_failed_ = true;
            return;
        }
    } else {
        cudaStreamWaitEvent(copy_stream_, ev, 0);
        cudaStreamWaitEvent(out_stream_, ev, 0);
    }
    gap_marked_ = false;
    if (far) issue_peer(layer, 0);
    if (!main) return;
    issue(layer, 0);
}

// lab: LAB_LAZY=1: a lookup does not wait for the copies to its layer's card places. Until one has landed the processor goes on computing
// the expert: its place in RAM stays the copy's (take_place). Only where no home has to change places and one card holds the layer.
bool ExpertTier::lands_late() const {
    static const bool on = [] { const char* v = std::getenv("LAB_LAZY"); return v != nullptr && v[0] == '1'; }();
    return on && span_ > 0 && homes_.main == 0 && peers_.empty();
}

bool ExpertTier::on_its_way(int layer, int e) const {
    if (bulk_late_ && bulk_src_[(size_t) layer * n_expert_ + e] != 0) return true;   // lab: with the refill behind a prompt
    for (const Pending& p : pending_)
        if (p.layer == layer && p.expert == e) return true;
    for (const Queued& q : queue_)
        if (q.p.layer == layer && q.p.expert == e) return true;
    return false;
}

void ExpertTier::pump(int layer, int pieces) {
    if (lands_late() && layer >= 0) layer = -1;   // no copy is hurried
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
        if ((lk.dev[i] && !lk.guest[i]) || lk.fetched[i] || lk.dropped[i] || !pinned(layer, lk.experts[i]) || !cuda_pinned(layer)) continue;   // pinned sources only
        promote_pinned(layer, lk, i);
    }
}

void ExpertTier::promote_pinned(int layer, const Lookup& lk, int i) {
    // with the RAM tier caching the file, the experts the CPU keeps computing; else a repeat miss
    // lab: LAB_USES=N, uses by the processor that earn a slot (12)
    static const int uses = [] { const char* v = std::getenv("LAB_USES"); return v ? std::atoi(v) : core::policy::kPromoteUses; }();
    if (reads_.is_open() && s_.admit_uses == 0 ? !core::policy::count_use(uses_[(size_t) layer * n_expert_ + lk.experts[i]], uses) : !lk.again[i]) return;
    if (move_to_peer(layer, lk.experts[i], lk.host[i])) return;
    if (published_ && res_[(size_t) layer * n_expert_ + lk.experts[i]] >= 0) return;   // lab: it has landed, only the card did not know yet
    if (!earns_card(layer, lk.experts[i])) return;
    if (s_.admit_margin > 0 && !looks_.empty()) {   // only an expert looked up enough more than its main-card victim
        uint64_t best = 0;
        const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
        const int32_t vs = oldest_slot(layer, /*homes_too=*/true, best, need);
        if (vs < 0 || best == tick_) return;
        const int32_t vo = owner_[(size_t) vs];
        const int lv = vo >= 0 ? looks_[(size_t) layer * n_expert_ + vo] : 0;
        if ((int) looks_[(size_t) layer * n_expert_ + lk.experts[i]] < lv + s_.admit_margin) return;
    }
    claim(layer, lk.experts[i], lk.guest[i] ? blob_of(layer, lk.experts[i]) : lk.host[i], copy_stream_, /*homes_too=*/true, /*whole=*/false, /*later=*/true);
}

}  // namespace basalt::core
