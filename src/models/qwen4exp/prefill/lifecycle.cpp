#include "basalt/core/device.hpp"
#include "basalt/core/device_copy.hpp"
#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/core/host_plan.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <string>
#include <thread>
#include <vector>
#include <memory>

namespace basalt::prefill {
using namespace detail;

// src/models/qwen4exp/prefill/lifecycle.cpp - see include/basalt/models/qwen4exp/prefill/prefill.hpp.
Prefill::Prefill() : impl_(new Impl) {}
Prefill::~Prefill() { release(); }

void Prefill::reset() {
    release();
    impl_.reset(new Impl);
    stats_ = PrefillStats{};
}

void Prefill::release() {
    if (!impl_) return;
    impl_->warm.stop.store(true, std::memory_order_release);
    if (impl_->warm.fut.valid()) impl_->warm.fut.wait();
    impl_->warm.pending = false;
    const core::OnDevice od(impl_->device);
    if (impl_->cs) cudaStreamSynchronize(impl_->cs);
    if (impl_->copy) cudaStreamSynchronize(impl_->copy);
    if (impl_->history_copy) cudaStreamSynchronize(impl_->history_copy);
    impl_->history_busy = false;
    if (impl_->cpu_s) cudaStreamSynchronize(impl_->cpu_s);
    impl_->peer_stage.release();
    impl_->stager.reset();
    for (int i = 0; i < RING_MAX; ++i) {
        if (impl_->copied[i]) { cudaEventDestroy(impl_->copied[i]); impl_->copied[i] = nullptr; }
        if (impl_->used[i]) { cudaEventDestroy(impl_->used[i]); impl_->used[i] = nullptr; }
    }
    for (int b = 0; b < 2; ++b) {
        if (impl_->hand[b]) { cudaFreeHost(impl_->hand[b]); impl_->hand[b] = nullptr; }
        if (impl_->ple_copied[b]) { cudaEventDestroy(impl_->ple_copied[b]); impl_->ple_copied[b] = nullptr; }
        if (impl_->ple_go) { cudaEventDestroy(impl_->ple_go); impl_->ple_go = nullptr; }
        if (impl_->ple_emb_host[b] && impl_->ple_pageable[b].empty()) cudaFreeHost(impl_->ple_emb_host[b]);
        impl_->ple_emb_host[b] = nullptr;
    }
    if (impl_->copy) { cudaStreamDestroy(impl_->copy); impl_->copy = nullptr; }
    if (impl_->history_copy) { cudaStreamDestroy(impl_->history_copy); impl_->history_copy = nullptr; }
    for (cudaEvent_t* ep : {&impl_->stage_available, &impl_->stage_append_done, &impl_->history_done})
        if (*ep) { cudaEventDestroy(*ep); *ep = nullptr; }
    if (impl_->grp_host) { cudaFreeHost(impl_->grp_host); impl_->grp_host = impl_->grp_dev = nullptr; }
    if (impl_->cpu_rows) { cudaFreeHost(impl_->cpu_rows); impl_->cpu_rows = nullptr; impl_->cpu_rows_n = 0; }
    if (impl_->cpu_s) { cudaStreamDestroy(impl_->cpu_s); impl_->cpu_s = nullptr; }
    if (impl_->ahead_ev) { cudaEventDestroy(impl_->ahead_ev); impl_->ahead_ev = nullptr; }
    if (impl_->guess_host) { cudaFreeHost(impl_->guess_host); impl_->guess_host = impl_->guess_host_dev = nullptr; }
    for (void* p : impl_->owned) cudaFree(p);
    impl_->owned.clear();
    // the dense STQ-Trellis rows live in `owned` above; the fields go with them (init re-scans and re-allocates)
    impl_->has_dense_stq = false;
    impl_->stq_bounds = StqBounds{};
    impl_->stq_scr = basalt::kernels::StqPromptScratch{};
    impl_->stq_out = nullptr;
    impl_->stq_x = nullptr;
    impl_->stq_chunk = 0;
    impl_->yn = nullptr;
    impl_->tok_dev = nullptr;
    impl_->hist = nullptr;
    impl_->ident_table = nullptr;
    impl_->guess_ids = nullptr;
    impl_->guess_w = nullptr;
    impl_->cs = nullptr;
}

void Prefill::set_session(core::SessionState& ss) {
    impl_->warm.stop.store(true, std::memory_order_release);
    if (impl_->warm.fut.valid()) impl_->warm.fut.wait();
    impl_->warm.stop.store(false, std::memory_order_relaxed);
    impl_->warm.pending = false;
    impl_->ss = &ss;
}

void Prefill::set_tp(const kernels::TpSync* sync) {
    impl_->tp_sync = sync;
}

void Prefill::set_tp_ple_share(TpPleShare* share) {
    impl_->tp_ple = share;
}

bool Prefill::init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
                   core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
                   void* stream, std::string& err, void* borrow, uint64_t borrow_bytes) {
    detail::sync_dims(g);
    Impl& m = *impl_;
    m.wt = &wt; m.g = &g; m.ss = &ss; m.src = src; m.cache = cache; m.host_res = host_res;
    m.T = chunk; m.cs = (cudaStream_t) stream; m.stats = &stats_;
    if (g.n_embd != N || g.hc != HC || g.hc_lr != LR || (!g.dense() && g.n_expert < 1) || ss.k != K) {
        err = "prefill: geometry differs from the artifact's"; return false;
    }
    cudaGetDevice(&m.device);
    if (stage_le_ < 0) stage_le_ = g.n_layers;
    if (stage_lb_ < 0 || stage_lb_ >= stage_le_ || stage_le_ > g.n_layers || (stage_le_ < g.n_layers) != (next_ != nullptr)) {
        err = "prefill: the stage's layer range is wrong";
        return false;
    }
    if (next_ != nullptr && m.hand[0] == nullptr) m.hand_row_bytes = (size_t) D * 2;   // a layer split hands its rows on in BF16
    for (int b = 0; next_ != nullptr && b < 2; ++b)
        if (!m.hand[b] && core::host_alloc((void**) &m.hand[b], (size_t) chunk * m.hand_row_bytes, cudaHostAllocPortable) != cudaSuccess) {
            err = "prefill: the layer split's hand-off buffers";
            return false;
        }
    if (next_ != nullptr) m.hand_rows = std::max(m.hand_rows, chunk);
    if (m.tok_dev == nullptr) {
        if (const cudaError_t e = cudaMalloc((void**) &m.tok_dev, (size_t) chunk * sizeof(int32_t)); e != cudaSuccess) {
            err = std::string("prefill: the token id buffer (") + cudaGetErrorString(e) + ")";
            return false;
        }
        m.owned.push_back(m.tok_dev);
        m.tok_host.resize((size_t) chunk);
    }
    if (cudaStreamCreateWithFlags(&m.copy, cudaStreamNonBlocking) != cudaSuccess) { err = "prefill: copy stream"; return false; }
    const size_t T = (size_t) chunk;
    m.T_max = chunk;
    m.borrowed = borrow != nullptr;
    bool ok = true;
    // one-time: events, the stager, the host buffers (for the largest chunk), the identity page table
    for (int i = 0; i < RING_MAX; ++i) {
        if (cudaEventCreateWithFlags(&m.copied[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (cudaEventCreateWithFlags(&m.used[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    if (!m.stager && !g.dense()) {   // (a dense model streams no expert blobs)
        m.stager = std::make_unique<Stager>();
        const int hw = (int) std::thread::hardware_concurrency();
        const int threads = std::max(2, std::min(4, hw / 4));
        if (!m.stager->init((size_t) MAXBLOB(), threads)) ok = false;
    }
    m.steps_host.resize(T * basalt::kernels::kStepCount);
    m.ids_host.resize(T * K); m.slot_host.resize(T * K); m.src_host.resize(T * K); m.cnt.resize(m.g->n_expert); m.off.resize(m.g->n_expert + 1);
    {
        const size_t need = 3 * T * K + (size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2));
        if (m.grp_n < need) {
            if (m.grp_host) cudaFreeHost(m.grp_host);
            m.grp_host = m.grp_dev = nullptr;
            m.grp_n = m.grp_tk = 0;
            void *h = nullptr, *d = nullptr;
            if (cudaHostAlloc(&h, need * 4, cudaHostAllocMapped | (core::peer_portable() ? cudaHostAllocPortable : 0)) == cudaSuccess &&
                cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) {
                m.grp_host = (int32_t*) h;
                m.grp_dev = (int32_t*) d;
                m.grp_n = need;
                m.grp_tk = T * K;
            } else {                              // the copies, as before
                if (h) cudaFreeHost(h);
                cudaGetLastError();
            }
        }
    }
    // the PLE rows' host buffers, for a stage that runs layer 1
    for (int b = 0; stage_lb_ <= 1 && 1 < stage_le_ && b < 2; ++b) {
        if (!m.ple_emb_host[b] &&
            core::host_alloc((void**) &m.ple_emb_host[b], (size_t) T * N * 4, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            m.ple_pageable[b].resize(T * N);          // pageable: the upload is staged before it returns
            m.ple_emb_host[b] = m.ple_pageable[b].data();
        }
        if (!m.ple_copied[b] && cudaEventCreateWithFlags(&m.ple_copied[b], cudaEventDisableTiming) != cudaSuccess)
            ok = false;
        if (!m.ple_go && cudaEventCreateWithFlags(&m.ple_go, cudaEventDisableTiming) != cudaSuccess) ok = false;
        m.ple_rows[b].resize(T * basalt::kernels::PLE_N_HEADS);
    }
    if (m.guess_host == nullptr) {   // the routing guess of a chunk below stream_all_min(), outside the loan
        const int64_t rows = std::min<int64_t>(chunk, stream_all_min() - 1) * K;
        void* hd = nullptr;
        bool got = rows > 0 && cudaMalloc((void**) &m.guess_ids, (size_t) rows * 4) == cudaSuccess;
        if (got) m.owned.push_back(m.guess_ids);
        got = got && cudaMalloc((void**) &m.guess_w, (size_t) rows * 4) == cudaSuccess;
        if (got) m.owned.push_back(m.guess_w);
        got = got && cudaHostAlloc((void**) &m.guess_host, (size_t) rows * 4,
                                   cudaHostAllocMapped | (core::peer_portable() ? cudaHostAllocPortable : 0)) == cudaSuccess &&
              cudaHostGetDevicePointer(&hd, m.guess_host, 0) == cudaSuccess;
        if (got) {
            m.guess_host_dev = (int32_t*) hd;
            m.guess_cap = rows;
        } else {
            cudaGetLastError();   // no guess: no copies ahead
        }
        for (int b = 0; b < 2; ++b) m.ahead_slot[b].assign((size_t) m.g->n_expert, -1);
    }
    if (const auto& qs0 = ss.qsa_states[ss.qsa_primary()]; qs0.kv_mode == 1) {   // KV streaming: staging identity table & async copy stream
        if (!m.history_copy && cudaStreamCreateWithFlags(&m.history_copy, cudaStreamNonBlocking) != cudaSuccess) ok = false;
        for (cudaEvent_t* ep : {&m.stage_available, &m.stage_append_done, &m.history_done})
            if (!*ep && cudaEventCreateWithFlags(ep, cudaEventDisableTiming) != cudaSuccess) ok = false;
        m.history_busy = false;
        const core::DeviceRates rates = core::device_rates(m.device);
        if (m.link_gbps <= 0.0 && rates.link_bytes > 0.0) {
            constexpr double kCopyShare = 0.9;   // host-to-device copy share of the driver's link rate (load/helpers)
            m.link_gbps = rates.link_bytes * kCopyShare / 1e9;
        }
        m.card_bw_gbps = rates.mem_bytes / 1e9;
        const int64_t pages = qs0.n_pages;
        std::vector<int32_t> ident((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (cudaMalloc((void**) &m.ident_table, ident.size() * 4) != cudaSuccess) {
            m.ident_table = nullptr;
            ok = false;
        } else {
            m.owned.push_back(m.ident_table);
            if (basalt::core::device_copy(m.ident_table, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                ok = false;
        }
    }
    if (!ok) { err = "prefill: host buffers or events for a chunk of " + std::to_string(chunk) + " tokens"; return false; }
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    {
        uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
        void* ws = o.take<uint8_t>(GEMM_WS, ok);
        if (!ok) { err = "prefill: GEMM scratch does not fit"; return false; }
        if (!m.gemm.init_external(stream, gs, GEMM_SCRATCH, ws, GEMM_WS, err)) return false;
    }
    if (!carve(T, &o)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    // dense STQ-Trellis (meta.dense_stq): the pack's dense projections in that form run through the prompt STQ
    // kernels.  The scan reads this card's weight table (the loan's bytes_needed cannot - it runs before init,
    // without one), and the scratch, the product rows, the widened input rows and the GDN norm's rows are
    // cudaMalloc'd beside the loan - the region is sized without them - and freed with `owned` in release.
    m.stq_bounds = stq_scan(wt, stage_lb_, stage_le_);
    m.has_dense_stq = m.stq_bounds.any;
    if (m.has_dense_stq) {
        m.stq_chunk = kStqPromptChunk;
        if (m.yn == nullptr) {   // carved above only for a native out projection or an adapter
            if (cudaMalloc((void**) &m.yn, (size_t) m.T_max * ZV * sizeof(uint16_t)) != cudaSuccess) {
                err = "prefill: the dense STQ-Trellis GDN norm rows";
                return false;
            }
            m.owned.push_back(m.yn);
        }
        const size_t out_bytes = (size_t) kStqPromptChunk * m.stq_bounds.max_out * sizeof(float);
        if (cudaMalloc((void**) &m.stq_out, out_bytes) != cudaSuccess) {
            err = "prefill: the dense STQ-Trellis product rows";
            return false;
        }
        m.owned.push_back(m.stq_out);
        const size_t x_bytes = (size_t) kStqPromptChunk * m.stq_bounds.max_in * sizeof(float);
        if (cudaMalloc((void**) &m.stq_x, x_bytes) != cudaSuccess) {
            err = "prefill: the dense STQ-Trellis widened input rows";
            return false;
        }
        m.owned.push_back(m.stq_x);
        const size_t sc_bytes = basalt::kernels::stq_prompt_scratch_bytes((int) kStqPromptChunk, m.stq_bounds.max_in,
                                                                          m.stq_bounds.max_ff);
        void* sc_base = nullptr;
        if (cudaMalloc(&sc_base, sc_bytes) != cudaSuccess) {
            err = "prefill: the dense STQ-Trellis prompt scratch";
            return false;
        }
        m.owned.push_back(sc_base);
        basalt::kernels::stq_prompt_scratch_init(m.stq_scr, sc_base, (int) kStqPromptChunk, m.stq_bounds.max_in,
                                                 m.stq_bounds.max_ff);
        basalt::kernels::stq_dense_prepare_device();
    }
    return true;
}

// Every device buffer of a chunk of T tokens, from the Alloc `alloc` (after the GEMM scratch and workspace): `init`
// once, and `relayout` for a request's own chunk.  The order is `bytes_needed`'s.

}  // namespace basalt::prefill
