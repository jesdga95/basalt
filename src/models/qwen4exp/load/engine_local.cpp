// src/models/qwen4exp/load/engine_local.cpp - shared pool adapters and expert-tier ordering.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "engine_local.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>

namespace basalt::models::qwen4exp::engine_local {

using Clock = std::chrono::steady_clock;

void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k,
                float* out) {
    Drive* t = (Drive*) user;
    const Clock::time_point a = Clock::now();
    basalt::core::expert_pool_dispatch(&t->d, x_f, ids, weights, n_embd, k, out);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;
}

/// The pool for a verify window.
void drive_pool_multi(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                      int64_t layer) {
    Drive* t = (Drive*) user;
    t->d.layers = layer;
    const Clock::time_point a = Clock::now();
    basalt::core::expert_pool_dispatch_multi(t->d, x_f, ids, n_tok, k, out);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;
}

void drive_pool_split(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                      int64_t layer) {
    SplitDrive* s = (SplitDrive*) user;
    int st = 0;
    while (st + 1 < s->n && layer >= s->end[st]) ++st;
    Drive& d = *s->base;
    d.d.plan = s->plan[st];
    d.d.cache_base = s->cache_base[st];
    d.d.cache_slot_off = s->cache_slot_off[st];
    d.d.pcie_num = s->pcie_num[st];
    drive_pool_multi(s->base, x_f, ids, n_tok, k, out, layer);
}

// The peer card gets a share `f` of the hot pairs (its gpu-share), so both cards compute routed experts every layer.  Of
// the first `at` ranks, every pair with floor((r+1)f) > floor(rf) moves to just after that point: the primary fills past
// them and the peer, which takes what the primary does not hold, gets them first.  Returns the pairs moved; `at` and
// `fill` get the ranks the log names.
size_t peer_hot_share_order(std::vector<std::pair<int32_t, int32_t>>& profile, double f, size_t& at, size_t& fill) {
    at = std::min(profile.size(), (size_t) 8700);
    fill = at;
    if (at == 0) return 0;
    std::vector<std::pair<int32_t, int32_t>> keep, moved;
    for (size_t r = 0; r < at; ++r) {
        const bool to_peer = (int64_t) ((double) (r + 1) * f) > (int64_t) ((double) r * f);
        (to_peer ? moved : keep).push_back(profile[r]);
    }
    const size_t n_moved = moved.size();
    // the primary's share continues with the ranks after `at` until it is full; then the moved ones
    std::vector<std::pair<int32_t, int32_t>> out;
    out.reserve(profile.size());
    out.insert(out.end(), keep.begin(), keep.end());
    fill = std::min(profile.size(), at + n_moved);   // what the primary still takes
    out.insert(out.end(), profile.begin() + (long) at, profile.begin() + (long) fill);
    out.insert(out.end(), moved.begin(), moved.end());
    out.insert(out.end(), profile.begin() + (long) fill, profile.end());
    profile.swap(out);
    return n_moved;
}

JobRunner::~JobRunner() {
    join();
    if (th_.joinable()) {
        { std::lock_guard<std::mutex> lk(m_); stop_ = true; }
        cv_.notify_one();
        th_.join();
    }
}

void JobRunner::run(std::function<void()> fn) {
    if (!th_.joinable()) th_ = std::thread([this] { loop(); });
    {
        std::lock_guard<std::mutex> lk(m_);
        fn_ = std::move(fn);
        done_.store(false, std::memory_order_relaxed);
        has_ = true;
    }
    busy_ = true;
    cv_.notify_one();
}

void JobRunner::join() {
    if (!busy_) return;
    // the caller has nothing else to do: poll rather than sleep, so the job's end is seen at once
    basalt::core::SpinWait spin;
    while (!done_.load(std::memory_order_acquire)) spin();
    busy_ = false;
}

void JobRunner::loop() {
    std::unique_lock<std::mutex> lk(m_);
    for (;;) {
        cv_.wait(lk, [this] { return has_ || stop_; });
        if (!has_) return;
        std::function<void()> fn = std::move(fn_);
        has_ = false;
        lk.unlock();
        fn();
        done_.store(true, std::memory_order_release);
        lk.lock();
    }
}

TpPeer::~TpPeer() {
    if (sync_ready) {
        basalt::kernels::tp_sync_free(dec_sync);
        basalt::kernels::tp_sync_free(pf_sync);
        sync_ready = false;
    }
    if (head_xfer != nullptr) cudaFreeHost(head_xfer);
}

}  // namespace basalt::models::qwen4exp::engine_local
