// include/basalt/core/gpu_wait.hpp - a host thread's wait for a stream, slept through for most of its foretold length.
//
// CUDA's default wait spins a core for the whole of every wait when cores outnumber contexts. A wait whose length the
// last ones foretell (core/lazy_wait.hpp) can be slept through first and left to CUDA's own wait for the end: the core
// is idle and the result is picked up as soon as before.
#pragma once

#include <chrono>
#include <cstdint>

#include <cuda_runtime.h>

#include "basalt/core/lazy_wait.hpp"
#include "basalt/platform/system.hpp"

namespace basalt::core {

/// cudaStreamSynchronize(s). With an estimate `w` it first sleeps through most of the wait `w` foretells, then lets
/// CUDA wait for the rest, and gives `w` what the wait took; without one (nullptr) it is the plain call. `max_ms`
/// bounds what one wait may teach and how long a sleep may be.
inline cudaError_t stream_sync(cudaStream_t s, LazyWait* w, double max_ms = 500.0) {
    if (w == nullptr) return cudaStreamSynchronize(s);
    using Clock = std::chrono::steady_clock;
    const Clock::time_point t0 = Clock::now();
    bool overslept = false;
    const double sleep_ms = w->sleep_ms(max_ms);
    if (sleep_ms > 0.0) {
        basalt::platform::sleep_precise((int64_t) (sleep_ms * 1000.0));
        const cudaError_t q = cudaStreamQuery(s);
        overslept = q == cudaSuccess;
        if (q == cudaErrorNotReady) (void) cudaGetLastError();   // "not ready" is no error to keep
    }
    const cudaError_t e = cudaStreamSynchronize(s);
    w->observe(std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), overslept, max_ms);
    return e;
}

}  // namespace basalt::core
