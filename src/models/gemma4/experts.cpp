// src/models/gemma4/experts.cpp - see experts.hpp.
#include "models/gemma4/experts.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/doorbell_nap.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/memory.hpp"
#include "models/gemma4/pack.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::gemma4 {
namespace cpu = kernels::cpu;

struct TierExperts::Impl {
    core::ExpertTier* tier = nullptr;
    int lo = 0;                 // the model layer this tier's layer 0 is (a split card's slice)
    int n_layers = 0, n_expert = 0, k = 0, width = 0, max_rows = kRows, max_pairs = kMoePairs;
    bool off = false;
    // placement, written between windows: the device tables and their pinned staging; the host's view of each expert
    unsigned long long* d_tab = nullptr;
    unsigned long long* h_tab = nullptr;
    std::vector<uint8_t> on_card;        // [layer * n_expert + e]
    std::vector<const uint8_t*> blob;    // [layer * n_expert + e] the host blob of an expert off the card
    bool tables = false;
    // the windows' choices: device [layer][kMoePairs] and pinned host; the rows of the window whose log is pending
    int32_t* d_log = nullptr;
    int32_t* h_log = nullptr;
    int log_rows = 0;
    cudaEvent_t log_ev = nullptr;        // the last window's choice-log read-back to the host
    std::vector<cudaEvent_t> done_ev;    // [layer] behind the layer's merge
    // mapped: the bell, the experts' inputs [kBatchRows][width], the choices [kMoePairs], the host's rows [kMoePairs][width]
    MoeBell* bell = nullptr;
    MoeBell* bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float* x_m = nullptr;
    float* x_dev = nullptr;
    int32_t* ids_m = nullptr;
    int32_t* ids_dev = nullptr;
    float* out_m = nullptr;
    float* out_dev = nullptr;
    uint8_t* acts = nullptr;             // [kBatchRows][kNativeActBytes]
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;
    std::thread server;
    core::DoorbellNap nap;
    mutable std::mutex err_mu;
    std::string error;
#ifdef BASALT_TEST_INJECTION
    bool fail_next_end_window = false;
#endif

    ~Impl() {
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            nap.request_stop();
            server.join();
        }
        for (cudaEvent_t e : done_ev)
            if (e) cudaEventDestroy(e);
        if (log_ev) cudaEventDestroy(log_ev);
        if (seq) cudaFree(seq);
        if (d_tab) cudaFree(d_tab);
        if (d_log) cudaFree(d_log);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) h_tab, (void*) h_log})
            if (p) cudaFreeHost(p);
        if (acts) platform::free_aligned(acts);
    }

    void fail(const std::string& why) {
        {
            std::lock_guard<std::mutex> lk(err_mu);
            if (error.empty()) error = why;
        }
        basalt::log::error("basalt gemma4", "experts off the card: %s", why.c_str());
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }

    // On the doorbell's thread: the pool computes the layer's pairs off the card, each expert's rows in jobs of up to
    // cpu::MAXT, into the mapped rows of their pairs.
    void run(int layer, int rows) {
        const int n = rows * k;
        const size_t base = (size_t) layer * n_expert;
        std::fill(job_of.begin(), job_of.end(), -1);
        bool quant[kBatchRows] = {};
        int nj = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p], r = p / k;
            if (e < 0 || e >= n_expert || on_card[base + e]) continue;
            int& j = job_of[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = blob[base + e];
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) r * cpu::kNativeActBytes;
            job.out[job.nt++] = out_m + (size_t) p * width;
            quant[r] = true;
        }
        const cpu::NativeFmt& f = tier->fmt(layer);
        for (int r = 0; r < rows; ++r)
            if (quant[r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * cpu::kNativeActBytes);
        if (nj == 0) return;
        tier->pool()->start_split_multi_native(f, jobs.data(), nj);
        tier->pool()->finish_split_multi_native();
    }

    void serve() {
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = nap.wakes_relaxed(), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                run((int) (w >> 8 & 0xffu), (int) (w >> 16));
                fin.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (nap.stopped()) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            nap.wait_idle(seen, busy, std::chrono::steady_clock::now(),
                          [&] { return ring.load(std::memory_order_acquire) != 0; });
        }
    }

    // The tier's placement into the tables; false when an expert has no place at all.
    bool place(cudaStream_t stream, std::string& err) {
        bool changed = !tables;
        for (int l = 0; l < n_layers; ++l) {
            const size_t base = (size_t) l * n_expert;
            for (int e = 0; e < n_expert; ++e) {
                const core::ExpertTier::Source s = tier->locate(l, e);
                unsigned long long t = 0;
                const uint8_t* hb = nullptr;
                if (s.dev) t = (unsigned long long) s.dev;
                else if (!(hb = tier->host_blob(l, e))) {
                    err = "gemma4: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place";
                    return false;
                }
                changed = changed || h_tab[base + e] != t;
                h_tab[base + e] = t;
                on_card[base + e] = t != 0;
                blob[base + e] = hb;
            }
        }
        tables = true;
        if (!changed) return true;
        if (const cudaError_t ce = cudaMemcpyAsync(d_tab, h_tab, (size_t) n_layers * n_expert * sizeof(unsigned long long),
                                                   cudaMemcpyHostToDevice, stream);
            ce != cudaSuccess) {
            err = std::string("gemma4: expert tables: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // Where the CPU reads each expert off the card. A lookup of an expert in the pack's file reads it over the RAM place of
    // another one, so the places the tables took before the lookups no longer hold what they name.
    bool place_host(std::string& err) {
        for (size_t i = 0; i < blob.size(); ++i) {
            if (on_card[i]) continue;
            const int l = (int) (i / (size_t) n_expert), e = (int) (i % (size_t) n_expert);
            if (!(blob[i] = tier->host_blob(l, e))) {
                err = "gemma4: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place";
                return false;
            }
        }
        return true;
    }

    // The pending window's choices through the tier's lookups and promotions, after the copies the window before carried
    // landed and the tables took them. With experts in the pack's file (`reads_open`) a lookup reuses a RAM place, so every
    // layer's merge is waited for first, and the last read lands before the CPU's places are taken again.
    bool learn(cudaStream_t stream, std::string& err) {
        tier->settle();
        // A split's second stream can have a choice log pending after the main stream has joined.
        if (log_rows > 0 && log_ev) {
            if (const cudaError_t ce = cudaEventSynchronize(log_ev); ce != cudaSuccess) {
                err = std::string("gemma4: the experts' choice log read-back: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (!place(stream, err)) return false;
        if (log_rows <= 0) return true;
        const bool refill = tier->reads_open();
        if (refill)
            for (cudaEvent_t e : done_ev)
                if (const cudaError_t ce = core::window_sync::host_sync(e); ce != cudaSuccess) {
                    err = std::string("gemma4: the merges' fence: ") + cudaGetErrorString(ce);
                    return false;
                }
        const int n = log_rows * k;
        tier->begin_token(log_rows);
        int32_t uniq[kMoePairs];
        for (int l = 0; l < n_layers; ++l) {
            const int32_t* ids = h_log + (size_t) l * max_pairs;
            int nu = 0;
            for (int i = 0; i < n; ++i) {
                const int32_t e = ids[i];
                if (e < 0) continue;
                bool seen = false;
                for (int j = 0; j < nu && !seen; ++j) seen = uniq[j] == e;
                if (!seen) uniq[nu++] = e;
            }
            if (nu == 0) continue;
            core::ExpertTier::Lookup lk;
            if (!tier->lookup(l, uniq, nu, lk, err)) return false;
            tier->promote(l, lk);
        }
        log_rows = 0;
        return !refill || (tier->await_reads(err) && place_host(err));
    }
};

TierExperts::TierExperts() : impl_(std::make_unique<Impl>()) {}
TierExperts::~TierExperts() = default;

uint64_t TierExperts::device_bytes(int layers, int experts) {
    return core::cuda_malloc_bytes((uint64_t) layers * experts * sizeof(unsigned long long)) +
           core::cuda_malloc_bytes((uint64_t) layers * kMoePairs * sizeof(int32_t)) + core::cuda_malloc_bytes(sizeof(uint32_t));
}

std::unique_ptr<TierExperts> TierExperts::make(const Geometry& g, bool staged, core::ExpertTier& tier, int lo, int n,
                                               float* rows, int max_rows, std::string& err) {
    const int max_pairs = max_rows * g.n_used;
    if (max_rows <= 0 || max_rows > kBatchRows || max_pairs > kMoePairs || n <= 0 || n > 0xff + 1 || lo < 0 ||
        lo + n > g.n_layers) {
        err = "gemma4: the experts off the card do not fit this geometry";
        return nullptr;
    }
    std::unique_ptr<TierExperts> out(new TierExperts());
    Impl& p = *out->impl_;
    p.tier = &tier;
    p.lo = lo;
    p.n_layers = n;
    p.n_expert = g.n_expert;
    p.k = g.n_used;
    p.width = g.n_embd;
    p.max_rows = max_rows;
    p.max_pairs = max_pairs;
    const size_t tab_n = (size_t) p.n_layers * p.n_expert;
    p.on_card.assign(tab_n, 0);
    p.blob.assign(tab_n, nullptr);
    p.jobs.resize((size_t) p.max_pairs);
    p.job_of.assign((size_t) g.n_expert, -1);
    p.acts = (uint8_t*) platform::alloc_aligned((size_t) p.max_rows * cpu::kNativeActBytes, 64);
    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    if (!p.acts || cudaMalloc(&p.d_tab, tab_n * sizeof(unsigned long long)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_tab, tab_n * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&p.d_log, (size_t) p.n_layers * p.max_pairs * sizeof(int32_t)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_log, (size_t) p.n_layers * p.max_pairs * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &p.bell, sizeof(MoeBell), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.bell_dev, p.bell, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.x_m, (size_t) p.max_rows * p.width * sizeof(float), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.x_dev, p.x_m, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.ids_m, (size_t) p.max_pairs * sizeof(int32_t), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.ids_dev, p.ids_m, 0) != cudaSuccess || !(p.out_m = rows) ||
        cudaHostGetDevicePointer((void**) &p.out_dev, p.out_m, 0) != cudaSuccess ||
        cudaMalloc(&p.seq, sizeof(uint32_t)) != cudaSuccess || cudaMemset(p.seq, 0, sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        err = "gemma4: cannot set up the experts' tables and hand-off";
        return nullptr;
    }
    p.done_ev.assign((size_t) p.n_layers, nullptr);
    for (cudaEvent_t& e : p.done_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "gemma4: cannot create the experts' events";
            return nullptr;
        }
    if (lo > 0 && cudaEventCreateWithFlags(&p.log_ev, cudaEventDisableTiming) != cudaSuccess) {
        err = "gemma4: cannot create the experts' events";
        return nullptr;
    }
    std::memset(p.h_tab, 0, tab_n * sizeof(unsigned long long));
    *p.bell = MoeBell{};
    tier.settle();
    if (!p.place(nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = "gemma4: cannot write the expert tables";
        return nullptr;
    }
    // every expert a home on the card (no RAM home and no prompt staging, so nothing ever moves): no hand-off, no lookups
    p.off = staged || std::find(p.on_card.begin(), p.on_card.end(), (uint8_t) 0) != p.on_card.end();
    if (p.off) {
        p.server = std::thread([&p] { p.serve(); });
        basalt::log::info("basalt gemma4", "experts: the card's from its tables, the others through the doorbell (%d pool workers)",
                          tier.pool()->workers());
    }
    return out;
}

bool TierExperts::off_card() const { return impl_->off; }
const unsigned long long* TierExperts::tab(int l) const { return impl_->d_tab + (size_t) (l - impl_->lo) * impl_->n_expert; }

bool TierExperts::begin_window(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    p.nap.wake();
    return p.learn(stream, err);
}

void TierExperts::ring(int l, int rows, const float* xr, const float* w, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    const int i = l - p.lo;
    moe_ring(ids, rows, p.k, tab(l), xr, w, p.width, i, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream);
    if (const cudaError_t ce = cudaMemcpyAsync(p.d_log + (size_t) i * p.max_pairs, ids, (size_t) rows * p.k * sizeof(int32_t),
                                               cudaMemcpyDeviceToDevice, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log copy: ") + cudaGetErrorString(ce));
}

void TierExperts::merge(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    const int i = l - p.lo;
    moe_merge(ids, rows, p.k, tab(l), p.out_dev, out, p.width, p.bell_dev, p.seq, stream);
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cs);   // a captured window records the event as its own node
    if (const cudaError_t ce = cudaEventRecordWithFlags(p.done_ev[(size_t) i], stream,
                                                        cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
        ce != cudaSuccess)
        p.fail(std::string("merge event: ") + cudaGetErrorString(ce));
}

void TierExperts::issue_copies() {
    Impl& p = *impl_;
    if (!p.off) return;
    for (int l = 0; l < p.n_layers; ++l) p.tier->issue_after(l, p.done_ev[(size_t) l]);
}

void TierExperts::end_window(int rows, cudaStream_t stream) {
    Impl& p = *impl_;
#ifdef BASALT_TEST_INJECTION
    if (p.fail_next_end_window) {
        p.fail_next_end_window = false;
        p.fail("injected end-window failure (BASALT_TEST_INJECTION)");
    }
#endif
    if (!p.off) return;
    p.log_rows = rows;
    if (const cudaError_t ce = cudaMemcpyAsync(p.h_log, p.d_log, (size_t) p.n_layers * p.max_pairs * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
    else if (p.log_ev) {
        if (const cudaError_t ce = cudaEventRecord(p.log_ev, stream); ce != cudaSuccess)
            p.fail(std::string("choice log event: ") + cudaGetErrorString(ce));
    }
}

void TierExperts::abort_window() {
    Impl& p = *impl_;
    if (p.off) p.log_rows = 0;   // nothing to learn: the window's choices may be partial
}

bool TierExperts::prompt_begin(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    return p.learn(stream, err);
}

void TierExperts::set_parked(bool parked) {
    if (!impl_->off) return;
    impl_->nap.set_parked(parked);
}

bool TierExperts::failed(std::string& err) const {
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "gemma4: experts off the card: " + impl_->error;
    return true;
}

#ifdef BASALT_TEST_INJECTION
void TierExperts::arm_end_window_failure_for_test() { impl_->fail_next_end_window = true; }
#endif

}  // namespace basalt::models::gemma4
