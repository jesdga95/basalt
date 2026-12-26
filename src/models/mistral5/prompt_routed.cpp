// Routed-only reads of the prompt path (prompt.hpp, kRoutedOnlyRows): a short read copies in only the experts off the card
// its rows route to, and the CPU pool computes those few pairs route to.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>
#include <future>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

// Whether a read of `rows` rows in all, whose buffers are open, is routed-only: one card, MXFP4 experts, one chunk a pass.
bool PromptPath::routed_read(int rows) const {
    return mxfp4_card_ && !no_routed_ && staging_ && rows <= kRoutedOnlyRows && pass_slots() == 1;
}

// The buffers of routed-only reads, at the first one. False: no room for them, and such reads go on staging every expert.
bool PromptPath::routed_buffers() {
    if (!cnt_.empty()) return true;
    const Geometry& g = m_.geo();
    const size_t R = kRoutedOnlyRows;
    if (cudaHostAlloc((void**) &ids_h_, R * g.n_used * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &lat_h_, R * g.n_latent * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &cpu_out_, (size_t) g.n_expert * kCpuRows * g.n_latent * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc((void**) &ids_d_, R * g.n_used * 4) != cudaSuccess ||
        !(acts_ = (uint8_t*) platform::alloc_aligned(R * bk::cpu::kNativeActBytes, 64))) {
        cudaGetLastError();
        no_routed_ = true;   // what did allocate goes with the prompt path
        basalt::log::warn("basalt mistral5", "no room for the buffers of short prompt reads: they copy in every expert off the card");
        return false;
    }
    job_of_.assign((size_t) g.n_expert, -1);
    cpu_dst_.assign(R * g.n_used, 0);
    quant_.assign(R, 0);
    jobs_.reserve((size_t) g.n_expert);
    cnt_.assign((size_t) g.n_expert, 0);
    return true;
}

PromptPath::ReadWorkers::ReadWorkers(PromptPath& p) {
    bk::cpu::ExpertPool* pool = p.routed_only_ ? p.m_.tier()->pool() : nullptr;
    if (!pool || pool->active_workers() <= kReadWorkers) return;
    p_ = &p, before_ = pool->active_workers();
    pool->set_active_workers(kReadWorkers);
}

PromptPath::ReadWorkers::~ReadWorkers() {
    if (!p_) return;
    p_->cpu_wait();   // a failed read may leave a batch
    p_->m_.tier()->pool()->set_active_workers(before_);
}

void PromptPath::routed_end() {
    if (!routed_only_) return;
    cpu_wait();
    routed_only_ = false;
    const double n = (double) std::max<uint64_t>(ro_layers_, 1);
    if (++ro_reads_ <= 5 || ro_reads_ % 100 == 0)
        basalt::log::info("basalt mistral5", "routed read %llu: %.1f experts a layer copied in, %.1f computed by the CPU (%.1f pairs)",
                          (unsigned long long) ro_reads_, (double) ro_copies_ / n, (double) ro_cpu_experts_ / n, (double) ro_cpu_pairs_ / n);
    ro_copies_ = ro_layers_ = ro_cpu_experts_ = ro_cpu_pairs_ = 0;
}

// The layer's choices back to the host, then only the experts off the card they name copied into their slots on the session
// stream, ahead of the products that read them, a unit (a slice of a layer) at a time. The other slots keep what they had: no
// pair reads them.
void PromptPath::routed_experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, n = rows * g.n_used;
    const uint64_t slot = m_.stage_slot();
    core::ExpertTier* tier = m_.tier();
    mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
    cpu_wait();
    if (cudaMemcpyAsync(ids_h_, ids, (size_t) n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(lat_h_, lat, (size_t) rows * LT * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        throw std::runtime_error("cannot read the prompt's expert choices back");
    const std::vector<int32_t>& offk = off_k_[(size_t) l];
    std::vector<Staged>& ram = ram_[(size_t) l];
    std::fill(cnt_.begin(), cnt_.end(), 0);
    for (int i = 0; i < n; ++i)
        if (const int e = ids_h_[i]; e >= 0 && e < NE) ++cnt_[(size_t) e];
    const auto on_cpu = [&](int e) {
        const int k = offk[(size_t) e];
        return k >= 0 && !ram[(size_t) k].ready && cnt_[(size_t) e] > 0 && cnt_[(size_t) e] <= kCpuRows;
    };
    cpu_n_ = 0;
    bool share = false;
    for (int e = 0; e < NE; ++e) share = share || on_cpu(e);
    const int32_t* card_ids = ids;
    if (share) {
        jobs_.clear();
        std::fill(job_of_.begin(), job_of_.end(), -1);
        std::fill(quant_.begin(), quant_.begin() + rows, 0);
        for (int i = 0; i < n; ++i) {
            const int e = ids_h_[i];
            if (e < 0 || e >= NE || !on_cpu(e)) continue;
            int& j = job_of_[(size_t) e];
            if (j < 0) {
                j = (int) jobs_.size();
                jobs_.emplace_back();
                jobs_.back().blob = ram[(size_t) offk[(size_t) e]].host;
            }
            bk::cpu::ExpertJobMulti& job = jobs_[(size_t) j];
            const int r = i / g.n_used;
            job.nact[job.nt] = acts_ + (size_t) r * bk::cpu::kNativeActBytes;
            job.out[job.nt++] = cpu_out_ + (size_t) cpu_n_ * LT;
            cpu_dst_[(size_t) cpu_n_++] = i;
            quant_[(size_t) r] = 1;
            ids_h_[i] = -1;   // the card leaves the pair out
        }
        for (int e = 0; e < NE; ++e)
            if (job_of_[(size_t) e] >= 0) cnt_[(size_t) e] = 0;
        cudaMemcpyAsync(ids_d_, ids_h_, (size_t) n * 4, cudaMemcpyHostToDevice, st);
        card_ids = ids_d_;
        ro_cpu_pairs_ += (uint64_t) cpu_n_;
        ro_cpu_experts_ += (uint64_t) jobs_.size();
        const bk::cpu::NativeFmt* f = &tier->fmt(l);
        bk::cpu::ExpertPool* pool = tier->pool();
        cpu_fut_ = std::async(std::launch::async, [this, f, pool, rows, LT] {
            for (int r = 0; r < rows; ++r)
                if (quant_[(size_t) r])
                    bk::cpu::native_quant_act(*f, lat_h_ + (size_t) r * LT, acts_ + (size_t) r * bk::cpu::kNativeActBytes);
            pool->run_split_multi_native(*f, jobs_.data(), (int) jobs_.size());
        });
        cpu_pending_ = true;
    }
    const auto* up = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
    const auto* dn = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE);
    for (int u = first_unit_[(size_t) l]; u < first_unit_[(size_t) l + 1]; ++u) {
        const Unit& unit = units_[(size_t) u];
        for (int e = unit.e0; e < unit.e1; ++e) {
            const int k = offk[(size_t) e];
            if (k < 0 || cnt_[(size_t) e] == 0 || ram[(size_t) k].ready) continue;   // ready: put there before the read
            const Staged& x = ram[(size_t) k];
            uint8_t* to = staging_ + ((size_t) (u % stage_rings_) * stage_n_ + x.k) * slot;
            ++ro_copies_;
            if (x.batch) {
                batch_dst_.push_back(to);
                batch_src_.push_back(x.host);
                batch_len_.push_back(x.bytes);
            } else {
                cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, st);
            }
        }
        flush_copies(cudaMemcpyHostToDevice, st);
        expert_products(g, eb_, up, dn, route_act_, rows, card_ids, rows, (int64_t) rows * g.n_used, out, st, tier->sparse_down(),
                        tier->fmt(l).down_sectors, nullptr, unit.e0, unit.e1);
    }
    for (Staged& x : ram) x.ready = false;   // the ring's slots are reused by later layers
    ++ro_layers_;
}

void PromptPath::cpu_wait() {
    if (!cpu_pending_) return;
    cpu_pending_ = false;
    try {
        cpu_fut_.get();
    } catch (const std::exception& e) {   // the read this batch belonged to has failed already
        basalt::log::warn("basalt mistral5", "prompt path: the CPU's experts of a failed read: %s", e.what());
    }
}

void PromptPath::cpu_merge(float* out, cudaStream_t st) {
    if (!cpu_pending_) return;
    cpu_pending_ = false;
    cpu_fut_.get();   // what the pool threw fails the read
    const int LT = m_.geo().n_latent;
    for (int j = 0; j < cpu_n_; ++j) {
        batch_dst_.push_back(out + (size_t) cpu_dst_[(size_t) j] * LT);
        batch_src_.push_back(cpu_out_ + (size_t) j * LT);
        batch_len_.push_back((size_t) LT * 4);
    }
    flush_copies(cudaMemcpyHostToDevice, st);
    cpu_n_ = 0;
}

}  // namespace basalt::models::mistral5
