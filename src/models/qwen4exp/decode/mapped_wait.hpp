#pragma once

#include "basalt/kernels/wait_abort.hpp"
#include "basalt/platform/compiler.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>

namespace basalt::core {

struct MappedWaitResult {
    cudaError_t cuda_err = cudaSuccess;
    bool missing_seq = false;
    uint32_t observed = 0;
};

// Bounded poll for a mapped completion word published with release.sys ordering.
// Flushes queued stream work via an initial cudaStreamQuery, checks wait_abort_code(),
// falls back to cudaStreamSynchronize on abort or timeout, and verifies the published
// sequence word with acquire ordering after stream completion.
inline MappedWaitResult wait_mapped_done(uint32_t* h_done, uint32_t want, cudaStream_t stream,
                                         bool check_abort = true, double query_ms = 5.0, double timeout_ms = 20000.0) {
    MappedWaitResult res;
    const cudaError_t q0 = cudaStreamQuery(stream);
    if (q0 != cudaSuccess && q0 != cudaErrorNotReady) {
        res.cuda_err = q0;
        return res;
    }
    std::atomic_ref<uint32_t> done_ref(*h_done);
    if (q0 == cudaSuccess) {
        basalt::platform::load_fence();
        res.observed = done_ref.load(std::memory_order_acquire);
        res.missing_seq = res.observed != want;
        return res;
    }
    using Clock = std::chrono::steady_clock;
    const Clock::time_point t0 = Clock::now();
    Clock::time_point last_q = t0;
    uint32_t spins = 0;
    while ((res.observed = done_ref.load(std::memory_order_acquire)) != want) {
        basalt::platform::cpu_relax();
        if ((++spins & 1023u) == 0u) {
            const Clock::time_point now = Clock::now();
            if (std::chrono::duration<double, std::milli>(now - last_q).count() >= query_ms) {
                last_q = now;
                const cudaError_t q = cudaStreamQuery(stream);
                if (q != cudaErrorNotReady) {
                    res.cuda_err = q;
                    break;
                }
                if ((check_abort && basalt::kernels::wait_abort_code() != 0) ||
                    std::chrono::duration<double, std::milli>(now - t0).count() >= timeout_ms) {
                    res.cuda_err = cudaStreamSynchronize(stream);
                    break;
                }
            }
        }
    }
    basalt::platform::load_fence();
    if (res.cuda_err == cudaSuccess) {
        res.observed = done_ref.load(std::memory_order_acquire);
        res.missing_seq = res.observed != want;
    }
    return res;
}

}  // namespace basalt::core
