// include/basalt/core/trace_ring.hpp - the per-lane SPSC event rings trace::Scope and trace::mark feed (the consumer
// is the flight recorder).  One fixed ring per orchestration lane: lane 0 is the command thread, lanes 1..15
// are reserved for the other orchestration threads.  The rings live in one static table, allocated once by
// enable_rings(), which may run while the producer threads already run, and freed by disable_rings() after the
// threads are joined; a ring is never owned by a
// thread_local, only the lane index is per thread.  A producer never blocks and never allocates: a full ring drops
// the new event (drop-newest) and counts it; an unbound thread's event is dropped the same way and counted in
// unbound_dropped().  With ring_on false (the default) a Scope/mark costs one relaxed bool load and
// a branch: no clock read, no store.  No CUDA, no NVTX.
#pragma once

#include "basalt/core/trace_event.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace basalt::core::trace {

/// Single producer, single consumer, fixed power-of-two capacity, drop-newest.
class Ring {
public:
    explicit Ring(size_t entries) {   // entries rounded up to a power of two
        size_t cap = 1;
        while (cap < entries) cap <<= 1;
        buf_ = std::make_unique<Event[]>(cap);
        mask_ = cap - 1;
    }
    Ring(const Ring&) = delete;
    Ring& operator=(const Ring&) = delete;
    /// producer only; false (and ++dropped) when full
    bool push(const Event& e) {
        const uint64_t h = head_.load(std::memory_order_relaxed);   // only the producer writes it
        const uint64_t t = tail_.load(std::memory_order_acquire);   // the consumer's progress
        if (h - t >= mask_ + 1) { dropped_.fetch_add(1, std::memory_order_relaxed); return false; }
        buf_[(size_t) (h & mask_)] = e;
        head_.store(h + 1, std::memory_order_release);              // publishes the event at slot h
        return true;
    }
    /// consumer only; copies up to max oldest-first, frees them
    size_t drain(Event* out, size_t max) {
        const uint64_t h = head_.load(std::memory_order_acquire);   // the producer's progress
        const uint64_t t = tail_.load(std::memory_order_relaxed);   // only the consumer writes it
        uint64_t n = h - t;
        if (n > max) n = max;
        for (uint64_t i = 0; i < n; ++i) out[i] = buf_[(size_t) ((t + i) & mask_)];
        tail_.store(t + n, std::memory_order_release);              // frees the events up to t
        return (size_t) n;
    }
    uint64_t dropped() const { return dropped_.load(std::memory_order_relaxed); }
    size_t capacity() const { return mask_ + 1; }

private:
    std::unique_ptr<Event[]> buf_;
    size_t mask_;
    alignas(64) std::atomic<uint64_t> head_{0};   // written by the producer (release), read by the consumer (acquire)
    alignas(64) std::atomic<uint64_t> tail_{0};   // written by the consumer (release), read by the producer (acquire)
    alignas(64) std::atomic<uint64_t> dropped_{0};
};

/// the table, never destroyed, for the reason given at Recorder::get(): an exit with the recorder on must not free it
/// under the thread that may still be draining it or under a producer that may still push.  disable_rings() still
/// frees the rings themselves on a normal stop.
std::array<std::unique_ptr<Ring>, kLanes>& rings();

/// the lane's ring, or nullptr (no such lane, or the rings are not enabled)
Ring* lane_ring(int lane);

}  // namespace basalt::core::trace
