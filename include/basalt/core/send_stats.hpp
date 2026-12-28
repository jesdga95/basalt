// include/basalt/core/send_stats.hpp - opt-in real-timing record of the window's SEND side.  Where the drain wait
// says "the host sat here", the send side says what the host was doing to make that wait necessary: pushing the
// expert plan and doorbell flags to the graph, and how much expert work each window actually sends.
//
// Three families, one per question the drain left open:
//   feed   - the CPU's per-layer doorbell feed: from the moment the layer's ring is observed to the moment its flag
//            is raised.  This is the host's send latency; if it is large the GPU's spin kernel is idle waiting on the
//            host, i.e. the GPU is stalling on us.  A duration histogram plus mean/min/max.
//   exec   - the window's GPU stream span, event-timed: an event recorded just before the window graph is launched
//            and one just after the last piece of window work is queued, elapsed once the stream has drained.  This
//            is the stream-ordered time between the two events; it can include GPU idle periods and spin-wait
//            activity, so it is NOT exclusive GPU compute time.  It still separates "the GPU was running the window"
//            from "the host waited", which the wall-clock drain cannot do on its own.
//   expert - the expert-cache send volume each window publishes: entries, VRAM-resident groups and PCIe-staged
//            groups summed over the window's layers.  The volume of expert work sent to the GPU (the PCIe groups are
//            the ones staged over the bus).  Elastic-KV/expert-cache churn itself is a serve-side (session-pool)
//            event and is not wired into this window hot path.
//
// Coverage: feed and expert are recorded only for host-planned windows.  When a window plans its experts on the
// device (ar_on, the zero-doorbell graph), the host computes no plan, so there is no feed latency or expert volume to
// record without the GPU-to-host sync this collector deliberately avoids; such windows still contribute their exec
// span and window count.  ar_on is a per-session setting, so a run is uniformly host-planned or device-planned and
// the expert denominators are never mixed across the two.
//
// Hot-path rules follow window_clock.hpp: thread-local plain adds, no locks, no allocations, no per-window syscall.
// The window path pays one bool check per recorded sample while the collector is off; the clock reads, the event
// records and the dump only run when --send-stats is set.  Each owning thread accumulates and dumps its own samples
// (log lines never interleave, so several threads' lines stay readable).
//
// Reporting is interval-based: every kDumpEvery completed windows the accumulators are summed, logged and reset, so
// each line covers the windows since the previous one.  The opening kWarmup windows are dropped once, at the start
// (the warmup counters windows/exec_seen are lifetime and are not reset), so warmup is never reapplied per report.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"

namespace basalt::core::send_stats {

/// Opt-in: --send-stats, applied before any work starts.  Off costs the window path one bool check per sample.
inline bool enabled() {
    return basalt::core::diagnostics().send_stats;
}

/// The opening windows are dropped: first touches and pipeline fill, not steady state.
inline constexpr int64_t kWarmup = 8;

/// Emit a summary every this many completed windows.
inline constexpr int64_t kDumpEvery = 256;

/// Feed-duration buckets in microseconds: [0,25), [25,50), [50,100), [100,250), [250,500), [500,inf).  The CPU's
/// per-layer doorbell feed is host work, so the interesting range is tens to hundreds of microseconds.
inline constexpr int64_t kFeedBuckets[] = {25, 50, 100, 250, 500};
inline constexpr int kFeedNumBuckets = 6;

/// Exec-duration buckets in microseconds: [0,500), [500,1000), [1000,2000), [2000,4000), [4000,8000), [8000,inf).
/// A window's GPU execution is milliseconds, so the buckets are chosen around that range.
inline constexpr int64_t kExecBuckets[] = {500, 1000, 2000, 4000, 8000};
inline constexpr int kExecNumBuckets = 6;

namespace detail {

// feed: the CPU's per-layer doorbell send latency (ring observed -> flag raised).
inline thread_local int64_t feed_recorded = 0;    // layers counted in the current report interval
inline thread_local int64_t feed_sum_ns = 0;
inline thread_local int64_t feed_min_ns = -1;
inline thread_local int64_t feed_max_ns = 0;
inline thread_local int64_t feed_hist[kFeedNumBuckets] = {};

// exec: the window's GPU stream span (event-timed launch -> end of queued work).
inline thread_local int64_t exec_seen = 0;        // windows resolved, warmup included (lifetime: the warmup gate)
inline thread_local int64_t exec_recorded = 0;    // windows counted in the current report interval
inline thread_local int64_t exec_dropped = 0;     // windows whose measurement failed (event record/sync/elapsed)
inline thread_local int64_t exec_sum_ns = 0;
inline thread_local int64_t exec_min_ns = -1;
inline thread_local int64_t exec_max_ns = 0;
inline thread_local int64_t exec_hist[kExecNumBuckets] = {};
inline thread_local cudaEvent_t exec_ev_a = nullptr;   // recorded just before the graph launch
inline thread_local cudaEvent_t exec_ev_b = nullptr;   // recorded after the last queued window work
inline thread_local bool exec_active = false;          // an exec_begin has run and is awaiting exec_resolve
inline thread_local bool exec_a_recorded = false;      // event A was recorded for the current window
inline thread_local bool exec_b_recorded = false;      // event B was recorded for the current window

// expert: the expert-cache send volume published per window.
inline thread_local int64_t expert_entries_sum = 0;   // total expert entries the GPU computes
inline thread_local int64_t expert_vram_sum = 0;      // VRAM-resident groups
inline thread_local int64_t expert_pcie_sum = 0;      // groups staged over PCIe (the bus send)
inline thread_local int64_t expert_layers = 0;       // layers the plan volume was summed over

// window framing: one exec sample and one expert-volume sum per window.
inline thread_local int64_t windows = 0;            // completed windows (lifetime: the warmup gate + dump cadence)
inline thread_local int64_t interval_windows = 0;   // completed windows in the current report interval (reset on dump)

// Monotonic seconds since the steady epoch, stamping the dump lines below.  steady_clock, not system_clock: the
// engine timestamps monotonically, and clock.hpp's lightweight chrono header omits system_clock on MSVC.
inline int64_t mono_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline int feed_bucket(int64_t us) {
    int b = 0;
    while (b < kFeedNumBuckets - 1 && us >= kFeedBuckets[b]) ++b;
    return b;
}

inline int exec_bucket(int64_t us) {
    int b = 0;
    while (b < kExecNumBuckets - 1 && us >= kExecBuckets[b]) ++b;
    return b;
}

}  // namespace detail

/// Record one layer's CPU doorbell feed latency: the host time from observing the layer's ring to raising its flag
/// (nanoseconds).  This is the host's send latency - the GPU's spin kernel idles for exactly this long between the
/// ring and the flag.  Call sites gate it on enabled().
inline void feed_layer(int64_t feed_ns) {
    using namespace detail;
    if (windows < kWarmup) return;   // drop the warmup windows, matching exec/expert (window-based, not per-layer)
    ++feed_recorded;
    feed_sum_ns += feed_ns;
    if (feed_min_ns < 0 || feed_ns < feed_min_ns) feed_min_ns = feed_ns;
    if (feed_ns > feed_max_ns) feed_max_ns = feed_ns;
    ++feed_hist[feed_bucket(feed_ns / 1000)];
}

/// Begin event-timing the window's GPU execution.  Records event A on the stream just before the window graph is
/// launched.  Creates the event pair lazily on first use.  Call sites gate it on enabled().
inline void exec_begin(cudaStream_t s) {
    using namespace detail;
    // a previous window's measurement was left open (exec_end never ran): count it dropped, then start fresh
    if (exec_active && !exec_b_recorded) ++exec_dropped;
    exec_a_recorded = false;
    exec_b_recorded = false;
    exec_active = false;
    if (!exec_ev_a) {
        if (cudaEventCreate(&exec_ev_a) != cudaSuccess) { exec_ev_a = nullptr; return; }
        if (cudaEventCreate(&exec_ev_b) != cudaSuccess) {
            cudaEventDestroy(exec_ev_a);
            exec_ev_a = nullptr;
            exec_ev_b = nullptr;
            return;
        }
    }
    if (cudaEventRecord(exec_ev_a, s) != cudaSuccess) { ++exec_dropped; return; }
    exec_a_recorded = true;
    exec_active = true;
}

/// End event-timing: record event B on the stream after the last piece of window work is queued (the sampling rows,
/// if any).  Call after all window work is queued, before the terminal drain.  Call sites gate it on enabled().
inline void exec_end(cudaStream_t s) {
    using namespace detail;
    if (!exec_active || !exec_ev_b) return;
    if (cudaEventRecord(exec_ev_b, s) != cudaSuccess) {
        exec_active = false;   // B never recorded: invalidate this window's measurement, never leave it active
        ++exec_dropped;
        return;
    }
    exec_b_recorded = true;
}

/// Resolve the window's GPU execution time: elapsed between events A and B.  Call after the terminal drain has
/// returned (the stream is idle, so both events are complete).  Accumulates one exec sample per window.  Call sites
/// gate it on enabled().
inline void exec_resolve() {
    using namespace detail;
    if (!exec_active) return;   // the measurement was invalidated (or never started): nothing to resolve
    exec_active = false;
    if (!exec_a_recorded || !exec_b_recorded) { ++exec_dropped; return; }   // never resolve unrecorded events
    if (cudaEventSynchronize(exec_ev_b) != cudaSuccess) { ++exec_dropped; return; }
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, exec_ev_a, exec_ev_b) != cudaSuccess) { ++exec_dropped; return; }
    const int64_t ns = static_cast<int64_t>(static_cast<double>(ms) * 1e6);
    if (++exec_seen <= kWarmup) return;   // drop the opening windows
    ++exec_recorded;
    exec_sum_ns += ns;
    if (exec_min_ns < 0 || ns < exec_min_ns) exec_min_ns = ns;
    if (ns > exec_max_ns) exec_max_ns = ns;
    ++exec_hist[exec_bucket(ns / 1000)];
}

/// Record one layer's published expert-plan send volume: the VRAM-resident group count, the total expert-entry
/// count, and the PCIe-staged group count (the sink's counts).  Summed over the window and reported as means.  Call
/// sites gate it on enabled() and read sink_.counts after the plan is published.
/// The opening windows are dropped, as in exec/feed: window_end divides by the interval's window count, so
/// accumulating from window 1 would inflate the means by the warmup windows' send volume.
inline void expert_plan(int64_t vram_groups, int64_t entries, int64_t pcie_groups) {
    using namespace detail;
    if (windows < kWarmup) return;   // drop the warmup windows, matching the feed/exec warmup gate
    expert_vram_sum += vram_groups;
    expert_entries_sum += entries;
    expert_pcie_sum += pcie_groups;
    ++expert_layers;
}

/// Close the window: bump the window counter and, every kDumpEvery windows, emit the feed / exec / expert summary
/// lines for that interval through log.hpp, then reset the interval accumulators.  Warmup is applied once, at the
/// start, so it is not reapplied after each report.  Call once per window after the terminal drain.  Call sites gate
/// it on enabled().
inline void window_end() {
    using namespace detail;
    ++windows;
    if (windows <= kWarmup) return;
    ++interval_windows;   // this completed window belongs to the current report interval
    if (windows % kDumpEvery != 0) return;

    if (feed_recorded > 0) {
        const double mean_us = static_cast<double>(feed_sum_ns) / static_cast<double>(feed_recorded) / 1e3;
        log::info("basalt send-feed",
                  "mono_s=%lld recorded=%lld feed_us mean=%.1f min=%.1f max=%.1f hist_us=[%lld,%lld,%lld,%lld,%lld,%lld]",
                  static_cast<long long>(mono_seconds()), static_cast<long long>(feed_recorded), mean_us,
                  feed_min_ns >= 0 ? static_cast<double>(feed_min_ns) / 1e3 : 0.0,
                  static_cast<double>(feed_max_ns) / 1e3,
                  static_cast<long long>(feed_hist[0]), static_cast<long long>(feed_hist[1]),
                  static_cast<long long>(feed_hist[2]), static_cast<long long>(feed_hist[3]),
                  static_cast<long long>(feed_hist[4]), static_cast<long long>(feed_hist[5]));
    }
    if (exec_recorded > 0 || exec_dropped > 0) {
        const double mean_us = exec_recorded > 0
            ? static_cast<double>(exec_sum_ns) / static_cast<double>(exec_recorded) / 1e3 : 0.0;
        log::info("basalt send-exec",
                  "mono_s=%lld recorded=%lld dropped=%lld stream_span_us mean=%.1f min=%.1f max=%.1f hist_us=[%lld,%lld,%lld,%lld,%lld,%lld]",
                  static_cast<long long>(mono_seconds()), static_cast<long long>(exec_recorded),
                  static_cast<long long>(exec_dropped), mean_us,
                  exec_recorded > 0 && exec_min_ns >= 0 ? static_cast<double>(exec_min_ns) / 1e3 : 0.0,
                  static_cast<double>(exec_max_ns) / 1e3,
                  static_cast<long long>(exec_hist[0]), static_cast<long long>(exec_hist[1]),
                  static_cast<long long>(exec_hist[2]), static_cast<long long>(exec_hist[3]),
                  static_cast<long long>(exec_hist[4]), static_cast<long long>(exec_hist[5]));
    }
    if (expert_layers > 0) {
        const double win_count = static_cast<double>(interval_windows);
        log::info("basalt send-expert",
                  "mono_s=%lld windows=%.0f layers=%.0f entries/win=%.1f vram_groups/win=%.1f pcie_groups/win=%.1f",
                  static_cast<long long>(mono_seconds()), win_count,
                  static_cast<double>(expert_layers),
                  static_cast<double>(expert_entries_sum) / win_count,
                  static_cast<double>(expert_vram_sum) / win_count,
                  static_cast<double>(expert_pcie_sum) / win_count);
    }

    // the interval is reported: reset its accumulators.  windows/exec_seen are lifetime counters and are not reset.
    feed_recorded = 0;
    feed_sum_ns = 0;
    feed_min_ns = -1;
    feed_max_ns = 0;
    for (int i = 0; i < kFeedNumBuckets; ++i) feed_hist[i] = 0;
    exec_recorded = 0;
    exec_dropped = 0;
    exec_sum_ns = 0;
    exec_min_ns = -1;
    exec_max_ns = 0;
    for (int i = 0; i < kExecNumBuckets; ++i) exec_hist[i] = 0;
    expert_entries_sum = 0;
    expert_vram_sum = 0;
    expert_pcie_sum = 0;
    expert_layers = 0;
    interval_windows = 0;
}

}  // namespace basalt::core::send_stats