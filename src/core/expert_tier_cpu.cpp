#include "basalt/core/expert_tier.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"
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
    if (!await_reads(err)) return false;
    const ExpertTierSpec::Layer& el = s_.layers[(size_t) layer];
    const size_t base = (size_t) layer * n_expert_;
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
        if (!vacant_ram_.empty() && !vacant_ram_[(size_t) layer].empty()) {
            slot = vacant_ram_[(size_t) layer].back();
            vacant_ram_[(size_t) layer].pop_back();
        } else {
            const int v = core::policy::pick_victim(&ram_idx_[base], &stamp_[base], n_expert_, ids, k);
            if (v < 0) continue;   // every place holds one of `ids`: the CPU reads this one from the mapped file
            slot = ram_idx_[base + v];
            ram_idx_[base + v] = -1;
        }
        ram_idx_[base + e] = slot;
        const auto read = (int) blobs_.size();
        read_index_[i] = read;
        read_experts_[read] = e;
        blobs_.push_back({blob_off_at(layer, e), blob_bytes_at(layer, e),
                          ram_[(size_t) layer] + (size_t) slot * el.blob_bytes, &read_states_[read]});
        reading[i] = true;
    }
    if (blobs_.empty()) return true;
    read_ += (int64_t) blobs_.size();
    reads_.start(blobs_);
    return true;
}

bool ExpertTier::await_reads(std::string& err) {
    if (reads_.wait(err)) return true;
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
        if (!any_ready) {
            if (!first_pending) break;
            if (!reads_.wait_one(*first_pending, err)) {
                (void) await_reads(err);
                return false;
            }
            continue;
        }
        for (int i = 0; i < lk.k; ++i)
            if (sub.reading[i]) dispatched[i] = true;
        if (start) start_cpu_rows(layer, x, sub, start, tok, row, rows, /*reading=*/true);
        else start_cpu(layer, x, sub, rows, /*reading=*/true);
        finish_cpu();
    }
    return await_reads(err);
}

}  // namespace basalt::core
