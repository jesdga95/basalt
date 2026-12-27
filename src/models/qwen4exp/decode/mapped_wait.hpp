// src/models/qwen4exp/decode/mapped_wait.hpp - the host's wait for a sequence number a kernel at the end of a stream's queued
// work publishes to mapped memory (release.sys).
#pragma once

#include "basalt/kernels/wait_abort.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace basalt::core {

struct MappedWait {
    cudaError_t error = cudaSuccess;
    bool missing = false;     ///< the stream ended without the number
    uint32_t seen = 0;
};

/// Waits until *done holds `want`.  The stream is queried now (which submits its queued work) and every few milliseconds, so a
/// failed launch or a finished stream without the number ends the wait; a device wait that gave up, or 20 s, falls back to
/// waiting for the stream itself.
inline MappedWait wait_mapped_done(uint32_t* done, uint32_t want, cudaStream_t stream) {
    using Clock = std::chrono::steady_clock;
    constexpr std::chrono::milliseconds kQuery{5};
    constexpr std::chrono::seconds kGiveUp{20};
    MappedWait r;
    std::atomic_ref<uint32_t> word(*done);
    cudaError_t q = cudaStreamQuery(stream);
    const Clock::time_point t0 = Clock::now();
    Clock::time_point last = t0;
    for (uint32_t spins = 1; q == cudaErrorNotReady && (r.seen = word.load(std::memory_order_acquire)) != want; ++spins) {
        basalt::platform::cpu_relax();
        if ((spins & 1023u) != 0) continue;
        const Clock::time_point now = Clock::now();
        if (now - last < kQuery) continue;
        last = now;
        q = basalt::kernels::wait_abort_code() != 0 || now - t0 >= kGiveUp ? cudaStreamSynchronize(stream) : cudaStreamQuery(stream);
    }
    if (q != cudaErrorNotReady) r.error = q;
    basalt::platform::load_fence();   // what the kernels wrote before the number
    r.seen = word.load(std::memory_order_acquire);
    r.missing = r.error == cudaSuccess && r.seen != want;
    return r;
}

}  // namespace basalt::core
