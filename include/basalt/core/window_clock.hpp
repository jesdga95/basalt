// include/basalt/core/window_clock.hpp - header-only timers that say where a decode window's host time went, for
// every model: a Timer around each span adds its nanoseconds to a process-wide total, and fill() hands those totals
// to the serve code as WindowParts.
// The owner rule: only the window-owner thread (the serve thread, holding an Owner around the window) adds to the
// part totals.  The same kinds of work on any other thread - a pool doorbell thread, a second card's worker thread,
// the drafter - run at the same time as the owner's own work, so they go to the side totals instead; counting them
// into the parts would make the parts add up to more than the window they describe.
// A Timer costs two steady_clock reads and one relaxed atomic add per call: no allocation, locks, strings or
// syscalls (the hot-path rules of trace.hpp).  NVTX sees every span (a trace::Range is always open when
// BASALT_NVTX is on), but the flight recorder gets a ring event only for spans of at least kRingMinNs: one short
// span per layer per window on a MoE model would crowd the recorder's history with events no one looks at.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

#include "basalt/core/trace.hpp"
#include "basalt/core/window_parts.hpp"

namespace basalt::core::window_clock {

enum class Part : uint8_t { gpu_wait, cpu_offload, launch };

// a Timer pushes a ring event only when its span reaches this (200 us): short spans would crowd the flight
// recorder's history - on a MoE model a Timer runs on every layer of every window, one event per layer per window
inline constexpr int64_t kRingMinNs = 200000;

// process-wide running totals in nanoseconds; they only ever grow
inline std::atomic<int64_t> gpu_wait{0};      ///< the owner thread waiting for the GPU
inline std::atomic<int64_t> cpu_offload{0};   ///< the owner thread computing offloaded work
inline std::atomic<int64_t> launch{0};        ///< the owner thread launching graphs/kernels
inline std::atomic<int64_t> side_gpu_wait{0};  ///< waiting for the GPU on another thread
inline std::atomic<int64_t> side_cpu{0};       ///< offload and launch work on another thread

inline thread_local bool t_owner = false;   // this thread owns the window being timed

/// marks the current thread as the window owner for its scope; nesting works (the dtor restores the previous flag)
class Owner {
public:
    explicit Owner() : prev(t_owner) { t_owner = true; }
    Owner(const Owner&) = delete;
    Owner& operator=(const Owner&) = delete;
    ~Owner() { t_owner = prev; }

private:
    bool prev;
};

/// an owner thread adds to its part, any other thread to the side totals: gpu_wait on the side stays gpu_wait,
/// offloaded work and launches on the side are both host work and go to one side_cpu total
inline void add(Part p, int64_t ns) {
    if (t_owner) {
        switch (p) {
            case Part::gpu_wait: gpu_wait.fetch_add(ns, std::memory_order_relaxed); break;
            case Part::cpu_offload: cpu_offload.fetch_add(ns, std::memory_order_relaxed); break;
            case Part::launch: launch.fetch_add(ns, std::memory_order_relaxed); break;
        }
    } else if (p == Part::gpu_wait) {
        side_gpu_wait.fetch_add(ns, std::memory_order_relaxed);
    } else {
        side_cpu.fetch_add(ns, std::memory_order_relaxed);   // offloaded work and launches on another thread
    }
}

/// one span of one part: two clock reads and one relaxed atomic add; the trace::Range keeps NVTX seeing every
/// span, and the flight recorder gets a ring event only when the span reaches kRingMinNs and the rings are on
class Timer {
public:
    explicit Timer(Part p) : part(p), site(site_of(p)), range(site), t0(trace::Clock::now()) {}
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
    ~Timer() {
        const trace::Clock::time_point t1 = trace::Clock::now();
        const int64_t ns = (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        add(part, ns);
        if (ns >= kRingMinNs && trace::ring_on.load(std::memory_order_relaxed))
            trace::push_event(0, trace::ns_of(t0), trace::ns_of(t1), (uint8_t) site, 0, -1);
    }

private:
    static trace::Site site_of(Part p) {
        switch (p) {
            case Part::gpu_wait: return trace::Site::gpu_wait;
            case Part::cpu_offload: return trace::Site::cpu_offload;
            case Part::launch: return trace::Site::launch;
        }
        return trace::Site::gpu_wait;   // unreachable
    }
    Part part;
    trace::Site site;
    trace::Range range;
    trace::Clock::time_point t0;
};

struct Totals { int64_t gpu_wait, cpu_offload, launch, side_gpu_wait, side_cpu; };

inline Totals read() {
    return {gpu_wait.load(std::memory_order_relaxed), cpu_offload.load(std::memory_order_relaxed),
            launch.load(std::memory_order_relaxed), side_gpu_wait.load(std::memory_order_relaxed),
            side_cpu.load(std::memory_order_relaxed)};
}

/// the owner's part totals and the side totals in milliseconds; host_ms is left alone (nothing times it yet)
inline void fill(basalt::core::WindowParts& p) {
    constexpr double kNsPerMs = 1e6;
    p.gpu_wait_ms = (double) gpu_wait.load(std::memory_order_relaxed) / kNsPerMs;
    p.cpu_offload_ms = (double) cpu_offload.load(std::memory_order_relaxed) / kNsPerMs;
    p.launch_ms = (double) launch.load(std::memory_order_relaxed) / kNsPerMs;
    p.side_gpu_wait_ms = (double) side_gpu_wait.load(std::memory_order_relaxed) / kNsPerMs;
    p.side_cpu_ms = (double) side_cpu.load(std::memory_order_relaxed) / kNsPerMs;
}

}  // namespace basalt::core::window_clock
