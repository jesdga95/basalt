// include/basalt/core/doorbell_nap.hpp - idle backoff and sleep parking for the off-card expert doorbell thread.
#pragma once

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace basalt::core {

/// Spin window after the last ring or wake before entering condition-variable naps.
inline constexpr std::chrono::milliseconds kDoorbellSpin{20};
/// Minimum nap step while recently idle.
inline constexpr std::chrono::milliseconds kDoorbellNapMin{1};
/// Idle window held at kDoorbellNapMin before exponential backoff begins.
inline constexpr std::chrono::milliseconds kDoorbellNapHold{1000};
/// Maximum steady-state nap step while idle and awake.
inline constexpr std::chrono::milliseconds kDoorbellNapMax{20};

/// Nap duration for a doorbell thread idle `idle_after_busy` past its last activity:
/// holds at 1 ms through 1000 ms, then doubles (2, 4, 8, 16, 20 ms) capped at 20 ms.
constexpr std::chrono::milliseconds doorbell_nap_for(std::chrono::milliseconds idle_after_busy) noexcept {
    using ms = std::chrono::milliseconds;
    if (idle_after_busy <= kDoorbellNapHold) return kDoorbellNapMin;
    const ms over = idle_after_busy - kDoorbellNapHold;
    ms step = kDoorbellNapMin * 2;
    ms span = step;
    while (step < kDoorbellNapMax && over > span) {
        step = std::min(step * 2, kDoorbellNapMax);
        span += step;
    }
    return step;
}

/// Coordinates idle napping, sleep parking, wakeups, and shutdown for a single doorbell server thread.
class DoorbellNap {
public:
    static constexpr std::chrono::milliseconds kSpin = kDoorbellSpin;
    static constexpr std::chrono::milliseconds kNapMin = kDoorbellNapMin;
    static constexpr std::chrono::milliseconds kNapHold = kDoorbellNapHold;
    static constexpr std::chrono::milliseconds kNapMax = kDoorbellNapMax;

    uint32_t wakes_relaxed() const noexcept { return wakes_.load(std::memory_order_relaxed); }
    bool stopped() const noexcept { return stop_.load(std::memory_order_relaxed); }
    bool parked() const noexcept { return parked_.load(std::memory_order_acquire); }
    bool napping() const noexcept { return napping_.load(std::memory_order_acquire); }

    /// Wake the doorbell thread (and clear any parked state) so it resumes spinning immediately.
    void wake() {
        parked_.store(false, std::memory_order_seq_cst);
        wakes_.fetch_add(1, std::memory_order_seq_cst);
        if (napping_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_one();
        }
    }

    /// Park indefinitely while asleep (no periodic wakeups) or unpark on wake.
    void set_parked(bool p) {
        if (!p) {
            wake();
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (!parked_.exchange(true, std::memory_order_seq_cst)) cv_.notify_all();
    }

    /// Request thread shutdown, waking any napping or parked waiter.
    void request_stop() {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_seq_cst);
        parked_.store(false, std::memory_order_seq_cst);
        cv_.notify_all();
    }

    /// Wait when idle past kSpin or parked. Returns true if the call entered the condition wait.
    template <class HasRing>
    bool wait_idle(uint32_t& seen, std::chrono::steady_clock::time_point& busy,
                   std::chrono::steady_clock::time_point now, HasRing&& has_ring) {
        if (const uint32_t wk = wakes_.load(std::memory_order_acquire); wk != seen) {
            seen = wk;
            busy = now;
        }
        if (stop_.load(std::memory_order_acquire)) return false;
        if (!parked_.load(std::memory_order_acquire) && now - busy < kSpin) return false;

        std::unique_lock<std::mutex> lk(mu_);
        napping_.store(true, std::memory_order_seq_cst);
        const auto wake_ready = [&] {
            return wakes_.load(std::memory_order_seq_cst) != seen ||
                   stop_.load(std::memory_order_seq_cst) ||
                   has_ring();
        };
        if (!parked_.load(std::memory_order_seq_cst)) {
            const auto idle = std::chrono::duration_cast<std::chrono::milliseconds>(now - busy);
            cv_.wait_for(lk, doorbell_nap_for(idle), [&] {
                return wake_ready() || parked_.load(std::memory_order_seq_cst);
            });
        }
        if (parked_.load(std::memory_order_seq_cst) && !wake_ready()) {
            cv_.wait(lk, [&] { return wake_ready() || !parked_.load(std::memory_order_seq_cst); });
        }
        napping_.store(false, std::memory_order_relaxed);
        if (const uint32_t wk = wakes_.load(std::memory_order_acquire); wk != seen) {
            seen = wk;
            busy = std::chrono::steady_clock::now();
        }
        return true;
    }

private:
    std::atomic<bool> stop_{false};
    std::atomic<bool> napping_{false};
    std::atomic<bool> parked_{false};
    std::atomic<uint32_t> wakes_{0};
    std::mutex mu_;
    std::condition_variable cv_;
};

}  // namespace basalt::core
