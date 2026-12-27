// include/basalt/core/trace_event.hpp - one trace event, and what a producer of events needs: whether the rings are on, the
// calling thread's lane, the clock and the push. The rings themselves are in trace_ring.hpp, for the flight recorder.
#pragma once

#include "basalt/platform/clock.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace basalt::core::trace {

/// One trace event, 32 bytes.  Times are steady_clock ns since its epoch (CLOCK_MONOTONIC, the clock nsys uses).
struct Event {
    uint64_t t0_ns = 0, t1_ns = 0;   ///< a mark has t1_ns == t0_ns
    int64_t payload = 0;
    uint8_t site = 0;                ///< trace::Site
    uint8_t kind = 0;                ///< 0 range, 1 mark
    uint8_t lane = 0;
    uint8_t pad = 0;
    int32_t slot = -1;
};
static_assert(sizeof(Event) == 32);

constexpr int kLanes = 16;               ///< 0 the command thread; 1..15 reserved (other orchestration threads)
constexpr size_t kRingEntries = 16384;   ///< per lane (512 KiB)

/// set once by enable_rings, which may run while the producers already run: the store is release, so a producer
/// that sees it also sees the rings it allocated (push_event loads it with acquire).  Cleared by disable_rings
/// only after every producer AND the consumer (the flight recorder) are joined, never toggled again (a dump
/// request never flips it).  Scope/mark may read it relaxed for the "read the clock?" decision.
inline std::atomic<bool> ring_on{false};
constexpr uint8_t kUnbound = 0xFF;                    ///< thread_lane before bind_lane (or after an out-of-range bind)
inline thread_local uint8_t thread_lane = kUnbound;   ///< the calling thread's lane (bind_lane)
inline std::atomic<uint64_t> unbound_drops{0};        ///< events dropped because their thread bound no lane

/// allocates every lane's ring, then sets ring_on with release; once, at any time (the recorder may enable the
/// rings while the producers already run)
void enable_rings(size_t entries = kRingEntries);

/// clears ring_on and frees the rings; only after every producer AND the consumer are joined (see ring_on)
void disable_rings();

/// binds the calling thread to a lane; out of [0, kLanes) it unbinds (kUnbound)
inline void bind_lane(int lane) {
    thread_lane = (lane >= 0 && lane < kLanes) ? (uint8_t) lane : kUnbound;
}

/// steady_clock ns since its epoch (CLOCK_MONOTONIC, the clock nsys uses)
inline uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

/// events dropped because their thread bound no lane (or bound one out of range)
inline uint64_t unbound_dropped() { return unbound_drops.load(std::memory_order_relaxed); }

/// builds the event with lane = thread_lane and pushes it to that lane's ring; a no-op with ring_on false;
/// an unbound thread's event is dropped and counted in unbound_dropped()
void push_event(uint8_t kind, uint64_t t0_ns, uint64_t t1_ns, uint8_t site, int64_t payload,
                int32_t slot = -1);

}  // namespace basalt::core::trace
