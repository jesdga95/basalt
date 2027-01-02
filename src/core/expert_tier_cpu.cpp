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

void ExpertTier::start_cpu(int layer, const float* x, const Lookup& lk, float* rows, bool reading,
                           const kernels::cpu::ExpertPool::AfterDown* after) {
    if (!fmt_at_.empty() && has_per_expert(layer)) {
        cpu_start_grouped(layer, x, lk, nullptr, nullptr, nullptr, rows, reading, after);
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
    cpu_batch_active_ = pool_->start_split_multi_native(f, cpu_jobs_, n, after);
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
                                float* rows, bool reading, const kernels::cpu::ExpertPool::AfterDown* after) {
    if (!fmt_at_.empty() && has_per_expert(layer)) {
        cpu_start_grouped(layer, x, lk, start, tok, row, rows, reading, after);
        return;
    }
    const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
    const size_t n_embd = (size_t) s_.n_embd;
    bool quantized[kMaxRows] = {};
    int n = 0;
    if (ready_) ready_->begin(layer);
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
        for (int j = start[i]; j < start[i + 1]; ++j) {
            if ((j - start[i]) % kernels::cpu::MAXT == 0) {   // a job takes MAXT rows: the expert's next rows start another
                if (n == kMaxJobs) break;
                cpu_jobs_[n] = kernels::cpu::ExpertJobMulti{};
                cpu_jobs_[n].blob = lk.host[i];
                if (ready_ && j == start[i]) ready_->use(layer, lk.experts[i], cpu_jobs_[n]);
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
    cpu_batch_active_ = n > 0 && pool_->start_split_multi_native(f, cpu_jobs_, n, after);
}

// v8: a layer whose experts have types of their own.  Experts that share the same activation format and kernel family
// (e.g. all PAIR1 bitrates on an STQ layer) run together in ONE asynchronous pool batch via per-job `ExpertJobMulti::fmt`,
// eliminating synchronous host waits between bitrates so CPU work fully overlaps GPU execution.
void ExpertTier::cpu_start_grouped(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                                   float* rows, bool reading, const kernels::cpu::ExpertPool::AfterDown* after) {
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
        if (n > 0) cpu_batch_active_ = pool_->start_split_multi_native(f, cpu_jobs_, n, after);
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

bool ExpertTier::ensure_ahead_stage() {
    if (ahead_stage_buf_) return true;
    uint64_t max_bytes = 0;
    for (int l = 0; l < n_layers_; ++l) {
        if (!has_file_experts(l)) continue;
        for (int e = 0; e < n_expert_; ++e) max_bytes = std::max(max_bytes, blob_bytes_at(l, e));
    }
    if (max_bytes == 0) return false;
    const size_t align = std::max<size_t>(4096, platform::DirectFile::alignment());
    const size_t stride = ((size_t) max_bytes + align - 1) / align * align;
    ahead_stage_buf_ = (uint8_t*) platform::alloc_aligned((size_t) (2 * kMaxAhead) * stride, align);
    if (!ahead_stage_buf_) return false;
    ahead_stage_stride_ = stride;
    return true;
}

void ExpertTier::cancel_ahead_slot(int& slot_idx) {
    if (slot_idx < 0) return;
    AheadBatch& ab = ahead_[slot_idx];
    for (int a = 0; a < ab.count; ++a) ab.cancel[a].store(true, std::memory_order_release);
    reads_.wait_prefetch(ab.gen);
    for (int a = 0; a < ab.count; ++a) {
        ab.slots[a] = -1;
        ab.defer_ram[a] = false;
        ab.stage_ptr[a] = nullptr;
    }
    ab.layer = -1;
    ab.count = 0;
    ab.gen = 0;
    slot_idx = -1;
}

void ExpertTier::cancel_ahead() {
    if (ahead_cur_ >= 0) cancel_ahead_slot(ahead_cur_);
    if (ahead_promoted_ >= 0) {
        std::string ignored;
        (void) finish_reads(ignored);
    }
}

bool ExpertTier::prefetch_ahead(int next_layer, const int32_t* ahead_ids, int n_tokens, int k_ahead,
                                std::string& err) {
    (void) err;
    if (!has_file_experts(next_layer) || ahead_ids == nullptr || n_tokens <= 0 || k_ahead <= 0) return true;
    if (ahead_adaptive_ok() && ahead_throttled_mode_ && token_ < ahead_next_probe_token_) {
        ++ahead_throttled_;
        return true;
    }
    if (ahead_cur_ >= 0) cancel_ahead_slot(ahead_cur_);
    if (!ensure_ahead_stage()) return true;
    const int b_idx = ahead_promoted_ == 0 ? 1 : 0;
    AheadBatch& ab = ahead_[b_idx];
    const size_t base = (size_t) next_layer * (size_t) n_expert_;
    int32_t cand[kMaxAhead];
    int n_cand = 0;
    // Emit rank-major so highest-confidence ranks across all window tokens enter the NVMe queue first.
    for (int r = 0; r < k_ahead && n_cand < kMaxAhead; ++r) {
        for (int t = 0; t < n_tokens && n_cand < kMaxAhead; ++t) {
            const int e = ahead_ids[(size_t) t * k_ahead + r];
            if (e < 0 || e >= n_expert_ || res_[base + e] >= 0 || pinned(next_layer, e) ||
                (!peers_.empty() && peer_blob(next_layer, e)))
                continue;
            if (std::find(cand, cand + n_cand, e) != cand + n_cand) continue;
            if (ahead_promoted_ >= 0 && ahead_[ahead_promoted_].layer == next_layer) {
                const AheadBatch& pr = ahead_[ahead_promoted_];
                bool dup = false;
                for (int a = 0; a < pr.count; ++a)
                    if (pr.experts[a] == e) dup = true;
                if (dup) continue;
            }
            cand[n_cand++] = e;
        }
    }
    if (n_cand == 0) return true;
    std::vector<FileReads::Blob> pblobs;
    pblobs.reserve((size_t) n_cand);
    ab.count = 0;
    for (int i = 0; i < n_cand; ++i) {
        const int e = cand[i];
        const int a = ab.count++;
        uint8_t* dst = ahead_stage_buf_ + ((size_t) b_idx * kMaxAhead + (size_t) a) * ahead_stage_stride_;
        ab.experts[a] = e;
        ab.slots[a] = -1;
        ab.stage_ptr[a] = dst;
        ab.matched[a] = false;
        ab.defer_ram[a] = false;
        ab.cancel[a].store(false, std::memory_order_relaxed);
        ab.states[a].store(FileReads::State::Pending, std::memory_order_relaxed);
        pblobs.push_back({blob_off_at(next_layer, e), blob_bytes_at(next_layer, e), dst, &ab.states[a], &ab.cancel[a]});
    }
    ab.layer = next_layer;
    ab.gen = reads_.start_prefetch(pblobs);
    ahead_cur_ = b_idx;
    ahead_issued_ += ab.count;
    return true;
}

int32_t ExpertTier::alloc_ram_slot(int layer, int e, const int32_t* protect_ids, int protect_k) {
    const size_t base = (size_t) layer * n_expert_;
    const std::vector<uint64_t>& used = visit_reads_ ? visited_ : stamp_;
    const uint16_t* looks = ram_looks(base);
    const uint64_t recent_span = core::policy::recent_look_span(n_layers_);
    if (tiered_ram(layer)) {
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
            ? core::policy::pick_fitting_victim_by_use(&ram_idx_[base], &used[base], looks, n_expert_, protect_ids, protect_k,
                                                       tick_, recent_span, need, cap_of)
            : core::policy::pick_fitting_victim(&ram_idx_[base], &used[base], n_expert_, protect_ids, protect_k, need, cap_of);
        return v >= 0 ? std::exchange(ram_idx_[base + v], -1) : take(free);
    }
    if (!vacant_ram_.empty() && !vacant_ram_[(size_t) layer].empty()) {
        const int32_t slot = vacant_ram_[(size_t) layer].back();
        vacant_ram_[(size_t) layer].pop_back();
        return slot;
    }
    const int v = looks
        ? core::policy::pick_victim_by_use(&ram_idx_[base], &used[base], looks, n_expert_, protect_ids, protect_k, tick_, recent_span)
        : core::policy::pick_victim(&ram_idx_[base], &used[base], n_expert_, protect_ids, protect_k);
    if (v < 0) return -1;
    return std::exchange(ram_idx_[base + v], -1);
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
    ahead_protect_k_ = std::min(k, kMaxK);
    if (ahead_protect_k_ > 0) std::copy(ids, ids + ahead_protect_k_, ahead_protect_ids_);
    const auto alloc_slot = [&](int e) -> int32_t { return alloc_ram_slot(layer, e, ids, k); };
    std::fill(read_ahead_, read_ahead_ + k, false);
    if (ahead_cur_ >= 0) {
        if (ahead_[ahead_cur_].layer != layer) {
            cancel_ahead_slot(ahead_cur_);
        } else {
            const int cur_idx = std::exchange(ahead_cur_, -1);
            AheadBatch& ab = ahead_[cur_idx];
            bool has_inflight = false, keep_stage = false;
            int batch_matched = 0;
            for (int a = 0; a < ab.count; ++a) {
                const int e = ab.experts[a];
                bool want = false;
                if (e >= 0 && e < n_expert_ && res_[base + e] < 0 && !pinned(layer, e) &&
                    (peers_.empty() || !peer_blob(layer, e))) {
                    for (int i = 0; i < k; ++i)
                        if (ids[i] == e) { want = true; break; }
                }
                if (!want) {
                    ab.matched[a] = false;
                    ab.defer_ram[a] = false;
                    ab.slots[a] = -1;
                    ab.cancel[a].store(true, std::memory_order_release);
                    continue;
                }
                const FileReads::State st = ab.states[a].load(std::memory_order_acquire);
                if (st == FileReads::State::Ready) {
                    const int32_t slot = alloc_slot(e);
                    if (slot >= 0) {
                        std::memcpy(place_ptr(layer, slot, e), ab.stage_ptr[a], blob_bytes_at(layer, e));
                        ram_idx_[base + e] = slot;
                        ++read_;
                    } else {
                        keep_stage = true;
                    }
                    for (int i = 0; i < k; ++i)
                        if (ids[i] == e) read_ahead_[i] = true;
                    ab.slots[a] = -1;
                    ab.defer_ram[a] = false;
                    ab.matched[a] = true;
                    ++ahead_hits_;
                    ++batch_matched;
                } else if (st == FileReads::State::Pending) {
                    // Defer RAM slot eviction until the read finishes landing so baseline RAM victim order stays intact.
                    ab.slots[a] = -1;
                    ab.defer_ram[a] = true;
                    ab.matched[a] = true;
                    has_inflight = true;
                    ++ahead_inflight_hits_;
                    ++batch_matched;
                } else {
                    ab.matched[a] = false;
                    ab.defer_ram[a] = false;
                    ab.slots[a] = -1;
                }
            }
            if (ab.count > 0) {
                const float prec = (float) batch_matched / (float) ab.count;
                ++ahead_ema_obs_;
                const float alpha = std::max(0.0625f, 1.0f / (float) ahead_ema_obs_);
                ahead_ema_hit_ += alpha * (prec - ahead_ema_hit_);
                if (ahead_adaptive_ok() && ahead_ema_obs_ >= 16) {
                    if (!ahead_throttled_mode_ && ahead_ema_hit_ < 0.50f) {
                        ahead_throttled_mode_ = true;
                        ahead_next_probe_token_ = token_ + 16;
                    } else if (ahead_throttled_mode_ && ahead_ema_hit_ >= 0.55f) {
                        ahead_throttled_mode_ = false;
                    }
                }
            }
            if (!has_inflight && !keep_stage && reads_.prefetch_done(ab.gen)) {
                for (int a = 0; a < ab.count; ++a) ab.stage_ptr[a] = nullptr;
                ab.layer = -1;
                ab.count = 0;
                ab.gen = 0;
            } else {
                ahead_promoted_ = cur_idx;
                if (has_inflight) reads_.promote_prefetch(ab.gen);
            }
        }
    }
    read_layer_ = layer;
    blobs_.clear();
    for (int i = 0; i < k; ++i) {
        reading[i] = false;
        read_ptrs_[i] = nullptr;
        const int e = ids[i];
        if (ahead_promoted_ >= 0 && e >= 0 && e < n_expert_) {
            const AheadBatch& ab = ahead_[ahead_promoted_];
            bool attached = false;
            for (int a = 0; a < ab.count; ++a) {
                if (!ab.matched[a] || ab.experts[a] != e) continue;
                const FileReads::State st = ab.states[a].load(std::memory_order_acquire);
                if (ab.defer_ram[a] || st == FileReads::State::Pending || st == FileReads::State::Failed || ab.slots[a] >= 0) {
                    reading[i] = true;
                    read_ptrs_[i] = &ab.states[a];
                    attached = true;
                    break;
                }
                if (st == FileReads::State::Ready && ram_idx_[base + e] < 0) {
                    attached = true;   // Ready in staging buffer (keep_stage); blob_of() serves stage_ptr directly
                    break;
                }
            }
            if (attached) continue;
        }
        if (e < 0 || e >= n_expert_ || res_[base + e] >= 0 || pinned(layer, e) || (!peers_.empty() && peer_blob(layer, e))) {
            for (int j = 0; j < i; ++j) {
                if (!reading[j] || ids[j] != e) continue;
                reading[i] = true;
                read_index_[i] = read_index_[j];
                read_ptrs_[i] = read_ptrs_[j];
                break;
            }
            continue;
        }
        const int32_t slot = alloc_slot(e);
        if (slot < 0) continue;
        ram_idx_[base + e] = slot;
        const auto read = (int) blobs_.size();
        read_index_[i] = read;
        read_ptrs_[i] = &read_states_[read];
        read_experts_[read] = e;
        blobs_.push_back({blob_off_at(layer, e), blob_bytes_at(layer, e), place_ptr(layer, slot, e), &read_states_[read]});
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
    const int n = direct_vram_ssd_ ? reads_.next_landed(read_states_, read_index_, reading, landed, k)
                                   : reads_.next_landed(read_ptrs_, reading, landed, k);
    return (n > 0 || finish_reads(err)) ? n : -1;
}

bool ExpertTier::finish_reads(std::string& err) {
    bool success = reads_.wait(err);
    if (ahead_promoted_ >= 0) {
        AheadBatch& ab = ahead_[ahead_promoted_];
        reads_.wait_prefetch(ab.gen);
        if (vacant_ram_.empty()) vacant_ram_.resize((size_t) n_layers_);
        for (int a = 0; a < ab.count; ++a) {
            if (ab.matched[a]) {
                const int e = ab.experts[a];
                const size_t idx = (size_t) ab.layer * n_expert_ + e;
                if (ab.states[a].load(std::memory_order_acquire) == FileReads::State::Ready) {
                    int32_t dst_slot = ab.slots[a];
                    if (ab.defer_ram[a] && dst_slot < 0 && ram_idx_[idx] < 0)
                        dst_slot = alloc_ram_slot(ab.layer, e, ahead_protect_ids_, ahead_protect_k_);
                    if (dst_slot >= 0 && ab.stage_ptr[a]) {
                        std::memcpy(place_ptr(ab.layer, dst_slot, e), ab.stage_ptr[a], blob_bytes_at(ab.layer, e));
                        ram_idx_[idx] = dst_slot;
                        ++read_;
                    }
                } else {
                    if (ab.slots[a] >= 0) vacant_ram_[(size_t) ab.layer].push_back(ab.slots[a]);
                    if (success) {
                        err = "cannot read an expert from the pack";
                        success = false;
                    }
                }
            }
            ab.slots[a] = -1;
            ab.defer_ram[a] = false;
            ab.stage_ptr[a] = nullptr;
        }
        ab.layer = -1;
        ab.count = 0;
        ab.gen = 0;
        ahead_promoted_ = -1;
    }
    if (direct_vram_ssd_ && direct_pending_.empty()) finish_dispatch(success);
    if (success) {
        blobs_.clear();
        return true;
    }
    if (direct_vram_ssd_) {
        blobs_.clear();
        return false;   // staging slots have no RAM-tier mapping to invalidate
    }
    // A failed blob may have partially overwritten its place. Invalidate its mapping after the whole batch settles.
    if (vacant_ram_.empty()) vacant_ram_.resize((size_t) n_layers_);
    for (size_t i = 0; i < blobs_.size(); ++i) {
        if (read_states_[i].load(std::memory_order_acquire) == FileReads::State::Ready) continue;
        int32_t& slot = ram_idx_[(size_t) read_layer_ * n_expert_ + read_experts_[i]];
        if (slot >= 0) {
            vacant_ram_[(size_t) read_layer_].push_back(slot);
            slot = -1;
        }
    }
    blobs_.clear();
    return false;
}

bool ExpertTier::run_reading_cpu(int layer, const float* x, const Lookup& lk, const int* start, const int* tok,
                                 const int* row, float* rows, std::string& err,
                                 const kernels::cpu::ExpertPool::AfterDown* after) {
    bool left[kMaxK];
    std::copy(lk.reading, lk.reading + lk.k, left);
    Lookup sub = lk;
    int n;
    while ((n = next_landed(left, sub.reading, lk.k, err)) > 0) {
        if (start) start_cpu_rows(layer, x, sub, start, tok, row, rows, /*reading=*/true, after);
        else start_cpu(layer, x, sub, rows, /*reading=*/true, after);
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
        const int n = direct_vram_ssd_
                          ? reads_.next_landed(read_states_, read_index_, left, landed, lk.k, /*wait=*/!cpu_batch_active_)
                          : reads_.next_landed(read_ptrs_, left, landed, lk.k, /*wait=*/!cpu_batch_active_);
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
