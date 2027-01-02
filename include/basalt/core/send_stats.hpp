// include/basalt/core/send_stats.hpp - opt-in real-timing record of the window's SEND side.  Where the drain wait
// says "the host sat here", the send side says what the host was doing to make that wait necessary: pushing the
// expert plan and doorbell flags to the graph, and how much expert work each window actually sends.
//
// Three families, one per question the drain left open:
//   feed   - the CPU's per-layer doorbell feed: from the moment the layer's ring is observed to the moment its flag
//            is raised.  The span is the host's whole send for the layer - the CPU expert pool computation, plan
//            publication and (solo path) the PLE gather - not just the flag raise.  If it is large the GPU's spin
//            kernel is idle waiting on the host, i.e. the GPU is stalling on us.  A duration histogram plus
//            mean/min/max.
//   exec   - the window's GPU stream span, event-timed: an event recorded just before the window graph is launched
//            and one just after the last piece of window work is queued, elapsed once the stream has drained.  This
//            is the stream-ordered time between the two events; it can include GPU idle periods and spin-wait
//            activity, so it is NOT exclusive GPU compute time.  It still separates "the GPU was running the window"
//            from "the host waited", which the wall-clock drain cannot do on its own.  Each owning verifier resolves
//            its own events, so a tensor-parallel window contributes one sample per peer.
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
// With the collector off, the window path only evaluates the enabled() bools at the call sites - one before the
// graph launch, one per layer around the feed/plan block, one before the terminal drain, and one around the
// post-drain resolve and close - and runs no clock reads, no event creation or synchronization, and no dumps.  Each
// owning thread accumulates and dumps its own samples (log lines never interleave, so several threads' lines stay
// readable).
//
// Reporting is interval-based: every kDumpEvery completed windows the accumulators are summed, logged and reset, so
// each line covers the windows since the previous one.  No window is discarded as warmup - recording starts with the
// first - and a reader who wants steady-state numbers skips the opening windows (first touches and pipeline fill)
// themselves.  A window's feed, exec and expert samples are staged while it runs and committed by its window_end,
// which the call sites run only after every integrity check has passed.  A window that fails - its terminal drain
// never completes, or a check after the drain fails - never reaches window_end, so it contributes nothing: the next
// exec_begin discards its staged samples, and it is not counted among the interval's windows.  A window that
// fails even earlier - its launch, PLE gather, feed loop or serve step fails - invalidates its measurement at the
// failing call site (exec_abort), counted dropped there.  A window is one
// decode window on one host thread.  When tensor-parallel peers share that thread, each peer owns its event pair and
// resolves its own exec sample, but window_end runs once for the pair, so the window counters count logical
// windows, not peers.  A layer-split window runs its stages sequentially on one host thread: each stage resolves its
// own exec sample, but only the stage reaching the final layer calls window_end, so the counters count logical
// windows, not stages.  The pipelined batch path is the exception - it runs a split window's two stages on the
// serving thread and the stage-1 thread, so their per-thread staging cannot be merged; there the window still counts
// once (on the stage-1 thread) and the serving thread's staged samples are not committed.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"

namespace basalt::core::send_stats {

/// Opt-in: --send-stats.  The flag is parsed once at startup (the flag table applied in flags.cpp) and diagnostics()
/// is never written after that, so send_stats is immutable for the run and enabled() is a plain read - no atomic, no
/// synchronization.  The collector functions assume the caller has checked enabled(); the checks live at the call
/// sites (see the hot-path note above).
inline bool enabled() {
    return basalt::core::diagnostics().send_stats;
}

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

/// Per-instance exec event state: one owner's event pair and window-measurement lifecycle.  Each owning Verifier
/// has one, and the pair is created on that verifier's device (the exec call sites run under OnDevice), so
/// tensor-parallel peers sharing a host thread each record and resolve their own events instead of overwriting
/// the other's in-flight measurement.  The sample accumulators they feed stay thread-local; only the event state
/// is per-instance.  Released with the owner via exec_release.
struct ExecEvents {
    cudaEvent_t a = nullptr;     // recorded just before the graph launch
    cudaEvent_t b = nullptr;     // recorded after the last queued window work
    bool active = false;         // an exec_begin has run and is awaiting exec_resolve
    bool a_recorded = false;     // event A was recorded for the current window
    bool b_recorded = false;     // event B was recorded for the current window
};

namespace detail {

// Interval accumulators: the current report interval's feed / exec / expert samples.  Reset on each dump.
// feed: the CPU's per-layer doorbell send latency (ring observed -> flag raised).
inline thread_local int64_t feed_recorded = 0;    // layers counted in the current report interval
inline thread_local int64_t feed_sum_ns = 0;
inline thread_local int64_t feed_min_ns = -1;
inline thread_local int64_t feed_max_ns = 0;
inline thread_local int64_t feed_hist[kFeedNumBuckets] = {};

// exec: the window's GPU stream span (event-timed launch -> end of queued work).  One sample per resolved verifier
// window.  exec_resolve stages a resolved sample into the running window's pending samples and window_end commits
// them only once the window has succeeded, so a window that fails any check - even after a successful drain - never
// contributes a sample.  exec_dropped counts measurements abandoned before a sample could be staged (an event that
// failed to record, a sync or elapsed that failed, or a drain that never completed).
inline thread_local int64_t exec_recorded = 0;    // samples counted in the current report interval
inline thread_local int64_t exec_dropped = 0;     // measurements abandoned before a sample could be staged
inline thread_local int64_t exec_sum_ns = 0;
inline thread_local int64_t exec_min_ns = -1;
inline thread_local int64_t exec_max_ns = 0;
inline thread_local int64_t exec_hist[kExecNumBuckets] = {};

// expert: the expert-cache send volume published per window.
inline thread_local int64_t expert_entries_sum = 0;   // total expert entries the GPU computes
inline thread_local int64_t expert_vram_sum = 0;      // VRAM-resident groups
inline thread_local int64_t expert_pcie_sum = 0;      // groups staged over PCIe (the bus send)
inline thread_local int64_t expert_layers = 0;       // layers the plan volume was summed over

// Per-window staging: the running window's feed, exec and expert samples accumulate here and are committed to the
// interval accumulators above by window_end only once the window has succeeded.  A window that fails - its drain
// never completes, or a check after the drain fails - never reaches window_end, so its staged samples are discarded
// by the next exec_begin instead of being reported: a failed window cannot contaminate a successful window's
// statistics.
inline thread_local int64_t t_feed_recorded = 0;
inline thread_local int64_t t_feed_sum_ns = 0;
inline thread_local int64_t t_feed_min_ns = -1;
inline thread_local int64_t t_feed_max_ns = 0;
inline thread_local int64_t t_feed_hist[kFeedNumBuckets] = {};
inline thread_local int64_t t_expert_entries_sum = 0;
inline thread_local int64_t t_expert_vram_sum = 0;
inline thread_local int64_t t_expert_pcie_sum = 0;
inline thread_local int64_t t_expert_layers = 0;
inline thread_local int64_t t_exec_recorded = 0;
inline thread_local int64_t t_exec_sum_ns = 0;
inline thread_local int64_t t_exec_min_ns = -1;
inline thread_local int64_t t_exec_max_ns = 0;
inline thread_local int64_t t_exec_hist[kExecNumBuckets] = {};

// Whether this thread has a window open: it ran exec_begin with reset_staging (the window's first stage) and has
// not yet closed it with window_end.  A later stage on the same thread keeps the first stage's staging - its
// exec_begin sees reset_staging false and window_open true, so it does not reset.  A thread that never ran a first
// stage - the batch pipeline's stage-1 thread, which runs only lb_ != 0 stages - has window_open false, so its
// exec_begin resets and clears anything a previous failed window left staged on it.
inline thread_local bool window_open = false;

// window framing: one exec sample and one expert-volume sum per window.
inline thread_local int64_t windows = 0;            // completed windows (lifetime: the dump cadence)
inline thread_local int64_t interval_windows = 0;   // completed windows in the current report interval (reset on dump)

// Monotonic seconds since the steady epoch, stamping the dump lines below.  The dump records when things happened,
// so it reads the steady clock, whose stamps never jump the way a wall-clock reading can.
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

// Begin a window's staging, discarding anything a previous window left behind: a window that failed before its
// close never committed or cleared its samples, so they must not leak into the next window.
inline void reset_window_staging() {
    t_feed_recorded = 0;
    t_feed_sum_ns = 0;
    t_feed_min_ns = -1;
    t_feed_max_ns = 0;
    for (int i = 0; i < kFeedNumBuckets; ++i) t_feed_hist[i] = 0;
    t_expert_entries_sum = 0;
    t_expert_vram_sum = 0;
    t_expert_pcie_sum = 0;
    t_expert_layers = 0;
    t_exec_recorded = 0;
    t_exec_sum_ns = 0;
    t_exec_min_ns = -1;
    t_exec_max_ns = 0;
    for (int i = 0; i < kExecNumBuckets; ++i) t_exec_hist[i] = 0;
}

// Merge the window's staged feed, exec and expert samples into the interval accumulators and clear the staging for
// the next window.  Called by window_end once the window has succeeded.
inline void commit_window_staging() {
    if (t_feed_recorded > 0) {
        feed_recorded += t_feed_recorded;
        feed_sum_ns += t_feed_sum_ns;
        if (feed_min_ns < 0 || t_feed_min_ns < feed_min_ns) feed_min_ns = t_feed_min_ns;
        if (t_feed_max_ns > feed_max_ns) feed_max_ns = t_feed_max_ns;
        for (int i = 0; i < kFeedNumBuckets; ++i) feed_hist[i] += t_feed_hist[i];
    }
    if (t_exec_recorded > 0) {
        exec_recorded += t_exec_recorded;
        exec_sum_ns += t_exec_sum_ns;
        if (exec_min_ns < 0 || t_exec_min_ns < exec_min_ns) exec_min_ns = t_exec_min_ns;
        if (t_exec_max_ns > exec_max_ns) exec_max_ns = t_exec_max_ns;
        for (int i = 0; i < kExecNumBuckets; ++i) exec_hist[i] += t_exec_hist[i];
    }
    expert_entries_sum += t_expert_entries_sum;
    expert_vram_sum += t_expert_vram_sum;
    expert_pcie_sum += t_expert_pcie_sum;
    expert_layers += t_expert_layers;
    reset_window_staging();
}

}  // namespace detail

/// Record one layer's CPU doorbell feed latency: the host time from observing the layer's ring to raising its flag
/// (nanoseconds).  The span is the host's whole send for the layer - the CPU expert pool computation, plan
/// publication and (solo path) the PLE gather - not just the flag raise.  The GPU's spin kernel idles for exactly
/// this long between the ring and the flag.  Staged into the running window's pending samples; window_end commits
/// them only if the window succeeds.  Call sites gate it on enabled().
inline void feed_layer(int64_t feed_ns) {
    using namespace detail;
    ++t_feed_recorded;
    t_feed_sum_ns += feed_ns;
    if (t_feed_min_ns < 0 || feed_ns < t_feed_min_ns) t_feed_min_ns = feed_ns;
    if (feed_ns > t_feed_max_ns) t_feed_max_ns = feed_ns;
    ++t_feed_hist[feed_bucket(feed_ns / 1000)];
}

/// Begin event-timing the window's GPU execution on the owner's stream.  Records event A just before the window
/// graph is launched.  Creates the owner's event pair lazily on first use, on the device current at this call
/// (the call sites run under OnDevice).  `st` is the owner's per-instance event state.  Also starts the window's
/// feed/exec/expert staging when the thread has nothing open to keep: when `reset_staging` is set (the window's
/// first stage), or when window_open is false because this thread never ran a first stage - the batch pipeline's
/// stage-1 thread runs only later stages, so a window that failed before its close cannot leave samples behind for
/// the next one.  A layer-split window runs its stages sequentially on one host thread; only its FIRST stage (the
/// one starting at layer 0) resets, so the stages' samples accumulate into the one window the LAST stage closes -
/// later stages on that thread pass `reset_staging = false` and see the open window, keeping what the earlier stages
/// staged.  Call sites gate it on enabled().
inline void exec_begin(ExecEvents& st, cudaStream_t s, bool reset_staging = true) {
    using namespace detail;
    if (reset_staging || !window_open) reset_window_staging();
    if (reset_staging) window_open = true;
    // a previous window's measurement was left open - never resolved and never aborted: count it dropped, then
    // start fresh.  This is the safety net - the call sites invalidate their measurements at every early exit -
    // so a measurement the call site aborted (a failed drain or early exit) is already inactive and this never
    // double-counts it.
    if (st.active) ++exec_dropped;
    st.a_recorded = false;
    st.b_recorded = false;
    st.active = false;
    if (!st.a) {
        if (cudaEventCreate(&st.a) != cudaSuccess) { st.a = nullptr; ++exec_dropped; return; }
        if (cudaEventCreate(&st.b) != cudaSuccess) {
            cudaEventDestroy(st.a);
            st.a = nullptr;
            st.b = nullptr;
            ++exec_dropped;
            return;
        }
    }
    if (cudaEventRecord(st.a, s) != cudaSuccess) { ++exec_dropped; return; }
    st.a_recorded = true;
    st.active = true;
}

/// End event-timing: record event B on the owner's stream after the last piece of window work is queued (the
/// sampling rows, if any).  Call after all window work is queued, before the terminal drain.  Call sites gate it
/// on enabled().
inline void exec_end(ExecEvents& st, cudaStream_t s) {
    using namespace detail;
    if (!st.active || !st.b) return;
    if (cudaEventRecord(st.b, s) != cudaSuccess) {
        st.active = false;   // B never recorded: invalidate this window's measurement, never leave it active
        ++exec_dropped;
        return;
    }
    st.b_recorded = true;
}

/// Resolve the window's GPU execution time: elapsed between the owner's events A and B.  Call after the terminal
/// drain has returned (the stream is idle, so both events are complete).  Stages one exec sample per call into the
/// running window's pending samples; window_end commits them only once the window has succeeded, so a window that
/// fails a check after this point never contributes a sample.  A measurement that cannot be resolved here (an event
/// that never recorded, a failed sync or elapsed) is counted dropped.  Each owning verifier resolves its own
/// events; in tensor-parallel a logical window resolves one sample per peer while window_end runs once for the
/// window.  Call sites gate it on enabled().
inline void exec_resolve(ExecEvents& st) {
    using namespace detail;
    if (!st.active) return;   // the measurement was invalidated (or never started): nothing to resolve
    st.active = false;
    if (!st.a_recorded || !st.b_recorded) { ++exec_dropped; return; }   // never resolve unrecorded events
    if (cudaEventSynchronize(st.b) != cudaSuccess) { ++exec_dropped; return; }
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, st.a, st.b) != cudaSuccess) { ++exec_dropped; return; }
    const int64_t ns = static_cast<int64_t>(static_cast<double>(ms) * 1e6);
    ++t_exec_recorded;
    t_exec_sum_ns += ns;
    if (t_exec_min_ns < 0 || ns < t_exec_min_ns) t_exec_min_ns = ns;
    if (ns > t_exec_max_ns) t_exec_max_ns = ns;
    ++t_exec_hist[exec_bucket(ns / 1000)];
}

/// Abandon a window's exec measurement that can no longer be resolved: the window failed before it could drain -
/// a failed launch, PLE gather, feed-loop spin or serve step - or its terminal drain failed, so the end event may
/// never complete and resolving would block on it (until the stall watchdog) or record a bogus sample.  Counts
/// the measurement dropped and clears its event state so nothing leaks into the next window.  Idempotent - a second
/// call, or a later exec_resolve on the abandoned measurement, is a no-op - so the drop is counted exactly once.
/// The call sites run it at every early exit after exec_begin, so the drop is counted where the window failed; the
/// next exec_begin still checks for an open measurement as a safety net.  Call sites gate it on enabled().
inline void exec_abort(ExecEvents& st) {
    using namespace detail;
    if (!st.active) return;   // already resolved, already aborted, or never started
    st.active = false;
    st.a_recorded = false;
    st.b_recorded = false;
    ++exec_dropped;
}

/// Release the owner's event pair.  Called from the owner's destructor under its device, so repeated verifier
/// init/teardown neither leaks events nor leaves a dead owner's events behind.  Safe when the collector was off
/// or no window ran (the events were never created).  An owner destroyed with a measurement still open - its
/// window failed without any call site's abort reaching it - is abandoned: count it dropped so it is not
/// silently lost.  The call sites' early-exit aborts make this a safety net, like exec_begin's.
inline void exec_release(ExecEvents& st) {
    if (st.active) ++detail::exec_dropped;   // an open measurement at teardown is abandoned, not resolved
    if (st.a) cudaEventDestroy(st.a);
    if (st.b) cudaEventDestroy(st.b);
    st.a = nullptr;
    st.b = nullptr;
    st.active = false;
    st.a_recorded = false;
    st.b_recorded = false;
}

/// Record one layer's published expert-plan send volume: the VRAM-resident group count, the total expert-entry
/// count, and the PCIe-staged group count (the sink's counts).  Summed over the window and reported as means.
/// Staged into the running window's pending samples; window_end commits them only if the window succeeds.  Call
/// sites gate it on enabled() and read sink_.counts after the plan is published.  Every successful window
/// contributes; window_end divides by the interval's logical-window count, so the means cover the interval.
inline void expert_plan(int64_t vram_groups, int64_t entries, int64_t pcie_groups) {
    using namespace detail;
    t_expert_vram_sum += vram_groups;
    t_expert_entries_sum += entries;
    t_expert_pcie_sum += pcie_groups;
    ++t_expert_layers;
}

/// Close the window: commit its staged feed, exec and expert samples, bump the window counter and, every kDumpEvery
/// windows, emit the feed / exec / expert summary lines for that interval through log.hpp, then reset the interval
/// accumulators.  Call once per logical window after every integrity check has passed - in tensor-parallel, once
/// for the peers sharing the host thread, not once per peer.  The call sites run it only on a fully successful
/// window, so a window that fails its drain or any later check is never closed and its staged samples are discarded
/// by the next exec_begin.  Call sites gate it on enabled().
inline void window_end() {
    using namespace detail;
    commit_window_staging();
    window_open = false;   // this thread's window is closed
    ++windows;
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
        // windows= is the interval's logical-window count - the denominator that makes recorded readable: a
        // tensor-parallel window resolves one exec sample per peer, so recorded runs up to two per window.
        log::info("basalt send-exec",
                  "mono_s=%lld windows=%lld recorded=%lld dropped=%lld stream_span_us mean=%.1f min=%.1f max=%.1f hist_us=[%lld,%lld,%lld,%lld,%lld,%lld]",
                  static_cast<long long>(mono_seconds()), static_cast<long long>(interval_windows),
                  static_cast<long long>(exec_recorded),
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

    // the interval is reported: reset its accumulators.  windows is a lifetime counter and is not reset.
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