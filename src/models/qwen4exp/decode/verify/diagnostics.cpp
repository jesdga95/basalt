#include "common.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include <atomic>
#include <cstdio>
#include <string>
#include <thread>

namespace basalt::core {
using namespace verify_detail;

namespace verify_detail {
std::atomic<Verifier*> g_live[kLiveMax];
std::atomic<const Verifier*> g_diag_verifier{nullptr};
void diag_active_verifier(std::FILE* f) {
    int live = 0;
    for (auto& slot : g_live) live += slot.load() != nullptr ? 1 : 0;
    if (live > 1) {   // a layer split's stages (and a pipelined pair's chains): each one's window
        for (auto& slot : g_live)
            if (const Verifier* v = slot.load()) v->diag(f);
        return;
    }
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
}
// every live verifier (a layer split has one per stage), for the release before the engine ends
void release_live_verifiers(std::FILE* f) {
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const Clock::time_point t0 = Clock::now();
            const cudaError_t status = v->release_gpu_waits(5000);
            if (f == nullptr) continue;
            if (status == cudaSuccess)
                std::fprintf(f, "basalt: released the verify window's GPU waits: the GPU finished in %lld ms\n",
                             (long long) ms_since(t0));
            else if (status == cudaErrorNotReady)
                std::fprintf(f, "basalt: released the verify window's GPU waits: the GPU did not finish within 5 s\n");
            else
                std::fprintf(f, "basalt: released the verify window's GPU waits: stream query failed: %s\n",
                             cudaGetErrorString(status));
        }
    if (f != nullptr) std::fflush(f);
}
std::string released_note(cudaError_t status) {
    if (status == cudaSuccess) return "; its GPU waits were released and the GPU finished";
    if (status == cudaErrorNotReady) return "; its GPU waits were released but the GPU did not finish within 5 s";
    return std::string("; its GPU waits were released but the stream query failed: ") + cudaGetErrorString(status);
}
}

cudaError_t Verifier::release_gpu_waits(int timeout_ms) {
    released_.store(true);
    // the bounded device waits (mid chain, commit finisher, the host's answers) fall through; set before the flags, which let the plan's copy go on
    basalt::kernels::wait_abort_release();
    basalt::platform::store_fence();
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here reaches
    // them with no API call; UINT32_MAX is past every ring.  (The skip words are device memory, but wait_flag_ge_or
    // also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_})
        if (p != nullptr) std::atomic_ref<uint32_t>(*p).store(UINT32_MAX, std::memory_order_release);
    if (h_flag_ != nullptr) {
        std::atomic_ref<uint32_t>(h_flag_[8]).store(UINT32_MAX, std::memory_order_release);
        std::atomic_ref<uint32_t>(h_flag_[12]).store(UINT32_MAX, std::memory_order_release);   // the hand-off a later stage's graph waits for
    }
    if (tp_sync_ != nullptr) basalt::kernels::tp_sync_abort(*tp_sync_);
    if (dm_ != nullptr) {   // the peer window stops at its next ring; CUDA0's waits on it pass
        auto release = [](uint32_t* word) {
            std::atomic_ref<uint32_t>(*word).store(UINT32_MAX, std::memory_order_release);
        };
        for (int offset : {0, 16, 48, 52, 60}) release(dm_->h_w + offset);
        for (DecMoe::XPeer& x : dm_->xp) {
            release(x.h_w);
            release(x.h_w + 16);
        }
        dm_->tag_dirty = true;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    basalt::platform::store_fence();
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    if (cs_ == nullptr) return cudaSuccess;
    for (;;) {
        const cudaError_t status = cudaStreamQuery(cs_);
        if (status != cudaErrorNotReady) return status;
        if (ms_since(t0) > timeout_ms) {
            gpu_left_running().store(true);
            return cudaErrorNotReady;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

std::string Verifier::dm_note() const {
    const DecMoe* d = dm_;
    if (d == nullptr) return "";
    auto rd = [](const uint32_t* p) { return std::atomic_ref<const uint32_t>(*p).load(std::memory_order_acquire); };
    const uint32_t seq = rd(h_seq_);
    std::string s = "; device plan: ring " + std::to_string(seq) + " published";
    if (seq >= 1 && (int64_t) seq <= d->rings) {
        const basalt::kernels::DmRing& r = d->h_ring[seq - 1];
        s += " (entries: VRAM " + std::to_string(r.n_vram) + ", peer " + std::to_string(r.n_peer) + ", CPU " +
             std::to_string(r.n_cpu) + ")";
    }
    s += ", host flag " + std::to_string(rd(h_flag_));
    if (d->pdev >= 0) {
        const uint32_t w = rd(d->h_w + 0), done = rd(d->h_w + 16);
        // The watchdog needs this report before it releases GPU waits. Entering
        // the driver here can block behind the very submission that stalled.
        s += "; peer card: rung for ring " + std::to_string(w & 0xffffu) + ((w >> 28) & 1u ? " (with entries)" : "") +
             ", finished ring " + std::to_string(done);
        const std::string ab = basalt::kernels::dec_moe_peer_diag(d->h_w + 32);
        if (!ab.empty()) s += "; the peer window " + ab;
    }
    for (size_t q = 0; q < d->xp.size(); ++q) {
        const DecMoe::XPeer& x = d->xp[q];
        const uint32_t w = rd(x.h_w + 0), done = rd(x.h_w + 16);
        s += "; peer " + std::to_string(q + 2) + ": rung for ring " + std::to_string(w & 0xffffu) +
             ((w >> 28) & 1u ? " (with entries)" : "") + ", finished ring " + std::to_string(done);
        const std::string ab = basalt::kernels::dec_moe_peer_diag(x.h_w + 32);
        if (!ab.empty()) s += ", its window " + ab;
    }
    return s;
}

// After release_gpu_waits: whether the peer window ended once its doorbell was raised (it waited for CUDA0) or
// still runs (it is stuck inside a ring).
std::string Verifier::peer_released() {
    DecMoe* d = dm_;
    if (d == nullptr || d->pdev < 0 || !d->peer_live) return "";
    const OnDevice on(d->pdev);
    const Clock::time_point t0 = Clock::now();
    cudaError_t q;
    while ((q = cudaStreamQuery(d->ps)) == cudaErrorNotReady && ms_since(t0) < 2000)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (q == cudaErrorNotReady) return "; the peer kernel still runs after the release";
    d->peer_live = false;
    for (DecMoe::XPeer& x : d->xp) {
        if (!x.live) continue;
        const OnDevice onx(x.dev);
        const Clock::time_point tx = Clock::now();
        cudaError_t qx;
        while ((qx = cudaStreamQuery(x.ps)) == cudaErrorNotReady && ms_since(tx) < 2000)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (qx == cudaErrorNotReady) return "; a further peer's kernel still runs after the release";
        x.live = false;
    }
    return q == cudaSuccess ? "; the peer kernel finished once released" : std::string("; the peer kernel: ") + cudaGetErrorString(q);
}

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    // outside a verify stage these are the last window's numbers (it finished), not the stalled work's
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    // Staging clears the ring before the first poll updates cur_layer_. A host
    // step ahead of the GPU's last ring belongs to the previous window.
    const uint32_t rang = rd(h_seq_);
    const uint32_t step = cur_layer_ + 1;
    std::fprintf(f, "  verify window%s (layers %lld-%lld, device %d): %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u, hand-off %u\n", current ? "" : " (last window, not the current stage)",
                 (long long) lb_, (long long) (le_ - 1), device_, last_t_, (long long) last_pos0_, step <= rang ? step : 0, rang, rd(h_flag_),
                 rd(h_flagA_), rd(h_flagB_), rd(h_flag_ + 12));
    if (tail_on()) std::fprintf(f, "  %s\n", dm_note().c_str() + 2);
}

}  // namespace basalt::core
