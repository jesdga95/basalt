// src/program/serve/sfx_sync_task.hpp - single background suffix-drafter sync overlapped with prompt prefill.
#pragma once

#include <atomic>
#include <cstddef>
#include <thread>
#include <utility>

namespace basalt::program::serve {

/// Owns at most one background suffix-drafter sync thread for the duration of a single prompt read.
/// Joins cleanly on finish(), repeated start(), and destruction; any spawn or callback failure leaves
/// the task marked unsynced so decode falls back to synchronous sync().
class SfxSyncTask {
public:
    SfxSyncTask() = default;
    SfxSyncTask(const SfxSyncTask&) = delete;
    SfxSyncTask& operator=(const SfxSyncTask&) = delete;
    ~SfxSyncTask() {
        if (thr_.joinable()) thr_.join();
    }

    template <class Fn>
    void start(bool eligible, Fn&& fn) {
        if (thr_.joinable()) thr_.join();
        synced_ = false;
        synced_n_ = 0;
        ok_.store(false, std::memory_order_relaxed);
        if (!eligible) return;
        try {
            thr_ = std::thread([this, task = std::forward<Fn>(fn)]() mutable {
                try {
                    task();
                    ok_.store(true, std::memory_order_release);
                } catch (...) {
                    ok_.store(false, std::memory_order_release);
                }
            });
        } catch (...) {
            ok_.store(false, std::memory_order_release);
        }
    }

    bool finish(size_t current_n) {
        if (!thr_.joinable()) return false;
        thr_.join();
        if (ok_.load(std::memory_order_acquire)) {
            synced_ = true;
            synced_n_ = current_n;
            return true;
        }
        synced_ = false;
        synced_n_ = 0;
        return false;
    }

    /// Returns true once if a completed background sync matched `current_n`, clearing the state either way.
    bool consume_synced(size_t current_n) {
        const bool ok = synced_ && synced_n_ == current_n;
        synced_ = false;
        synced_n_ = 0;
        return ok;
    }

    bool joinable() const noexcept { return thr_.joinable(); }

private:
    std::thread thr_{};
    bool synced_ = false;
    size_t synced_n_ = 0;
    std::atomic<bool> ok_{false};
};

}  // namespace basalt::program::serve
