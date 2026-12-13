// include/basalt/core/lazy_wait.hpp - how long a host thread may sleep before it waits for the GPU.
//
// CUDA's default wait spins a core for the whole of every wait. A wait whose length the last ones foretell (a decode
// window of T tokens, a batch round of R rows) can be slept through for most of it and left to CUDA's own wait for the
// end: the core is idle and the GPU's result is picked up as soon as before. One LazyWait holds the estimate of one
// such wait; core/gpu_wait.hpp sleeps and waits with it.
#pragma once

#include <algorithm>

namespace basalt::core {

struct LazyWait {
    double ms = 0.0;   ///< the running estimate of this wait; 0 before the first one

    /// Milliseconds to sleep before CUDA's wait: 85% of the estimate less 1 ms of margin, never past 85% of `max_ms`,
    /// and nothing for a wait too short to be worth a timer (under 2 ms of sleep).
    double sleep_ms(double max_ms = 500.0) const {
        const double s = std::min(ms * 0.85 - 1.0, max_ms * 0.85);
        return s >= 2.0 ? s : 0.0;
    }

    /// Takes one finished wait. `overslept`: the GPU was done when the sleep ended, so `raw_ms` says nothing about the
    /// GPU and the estimate comes down 15%. Else `raw_ms` is the whole wait: a stall (a display change, a first launch)
    /// counts as at most twice the estimate plus 5 ms, a shorter wait is followed at once (half way each time) and a
    /// longer one slowly (15%), so one slow outlier cannot make the next sleeps outlast the GPU.
    void observe(double raw_ms, bool overslept, double max_ms = 500.0) {
        if (overslept) {
            ms *= 0.85;
            return;
        }
        if (ms == 0.0) {
            ms = std::min(raw_ms, max_ms);
            return;
        }
        const double v = std::min(raw_ms, std::min(2.0 * ms + 5.0, max_ms));
        const double alpha = v < ms ? 0.5 : 0.15;
        ms = (1.0 - alpha) * ms + alpha * v;
    }
};

}  // namespace basalt::core
