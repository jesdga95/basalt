// src/core/expert_tier_cpu.cpp - the processor's share of a lookup: started beside the card's, joined by finish_cpu; and the
// reads of the experts that no card and no place in RAM holds.
#include "basalt/core/lab_clock.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/ram_classes.hpp"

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
