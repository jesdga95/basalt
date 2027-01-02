// include/basalt/core/spin_wait.hpp - one check of a host spin wait that gives its core away after a while.
//
// A thread that spins without ever yielding keeps its core: a thread woken onto that core (the job the spinner waits
// for, or the spinner's own waker) may wait for the scheduler's next tick.  A wait pauses for its first kYieldAfter,
// then yields the core on every check.
#pragma once

#include <cstdint>
#include <thread>

#include "basalt/core/wait_stats.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"

namespace basalt::core {

class SpinWait {
public:
    /// Default yield threshold: how long a wait spins before it yields its core. The shared spin budget (wait_stats)
    /// starts here and only shrinks from here, toward the wake-sliver floor, so this is also the ceiling on CPU burn.
    static constexpr std::chrono::microseconds kYieldAfter{50};

    /// One check: a pause, or a yield once the wait has run past the shared spin budget. The clock starts at the
    /// first check and is read every 64 checks until the wait yields. The budget is read once per wait (at the first
    /// check); stats are off in production, so this is one relaxed atomic load per wait - the same cost as the old
    /// fixed constant, minus the constant.
    void operator()() {
        if (yielding_) {
            std::this_thread::yield();
            return;
        }
        if (n_ == 0) {
            t0_ = std::chrono::steady_clock::now();
            budget_ = std::chrono::nanoseconds(wait_stats::spin_budget_ns());
        }
        basalt::platform::cpu_relax();
        if ((++n_ & 63u) == 0 && std::chrono::steady_clock::now() - t0_ >= budget_) yielding_ = true;
    }

    bool yielding() const { return yielding_; }

private:
    std::chrono::steady_clock::time_point t0_{};
    std::chrono::nanoseconds budget_{std::chrono::nanoseconds(kYieldAfter)};
    bool yielding_ = false;
    uint32_t n_ = 0;
};

}  // namespace basalt::core
