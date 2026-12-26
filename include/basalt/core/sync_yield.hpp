// include/basalt/core/sync_yield.hpp - the spin-then-sleep query wait for a decode window's terminal drain.
//
// A window ends in a blocking synchronize (a model's run_end, the batch driver's one sync).  Under the runtime's
// default schedule (AUTO: one context here, fewer than the machine's cores) the driver spins for the whole window,
// burning a core beside the GPU; under `block` it parks and frees the core but pays a wake on every drain.  A
// bounded spin that falls back to a blocking synchronize is worse than both: the spin burns wall-time without
// helping on an idle machine, and every long drain then pays the park and the wake.
//
// The wait here is a SpinWait-paced query loop (spin_wait.hpp): a pause-paced spin catches a window that is about
// to finish without any park or wake, and once the wait has run past SpinWait::kYieldAfter the loop sleeps between
// its checks - the core is free for the expert workers and every other runnable thread instead of a loop calling
// the driver beside them.  No budget is
// burned, and no device-wide schedule flag is needed: the device stays on the runtime's default, so every
// synchronize this header does not wrap is unaffected.
//
// The spin phase spaces its driver calls out (kQueryBackoff pauses per query): a query is most of a spin
// iteration's work, and querying every iteration has a core call the driver continuously while watching a wait
// that takes tens to hundreds of microseconds.  Spacing the queries keeps the wait's promptness - the slack the
// spacing adds is far below any drain's finish time - at a fraction of the driver-call rate.  The sleep phase is
// what frees the core: a sleep holds none of it, and the phase only runs on waits longer than kYieldAfter.  A sleep
// is prompt only where the process's timer slack is tight (platform::tighten_timer_slack, asked at startup); where
// short sleeps are not prompt (platform::short_sleeps_are_prompt) the kernel would hold the sleep for its slack
// window, so the phase spends that same interval between its checks in yields and pauses instead: the core is
// yielded on every check, and the check rate matches the sleeping phase's.
//
// Past the spin budget the wait predicts instead of merely sleeping: once a kind's drains have been observed
// enough times (wait_stats.hpp), the predictive sleep wakes at a low-quantile point between the fastest drain and
// the mean and spins the tail, so a millisecond drain costs one wake plus that spin instead of hundreds.  Both
// sides stay adaptive - the drain's duration and this machine's wake delay are each folded into the prediction as
// waits complete - and the wait never parks: a misprediction degrades to the prompt slivers, not to a blocked core.
//
// This wait is the fast path, not an option: every guarded drain is this loop, on every platform.
//
// The guard's scope is the window's own-device terminal drain: the solo path's session drains and the batch
// driver's stage drains - the driver calls the loop directly, its syncs carrying their own window clock instead
// of the window_sync wrappers.  A pick wait whose result the next kernel consumes stays a plain synchronize,
// and a wait on a peer card's stream stays plain too.
//
// The loop never touches the per-layer ring-poll loops - those feed the pipeline and must stay prompt.
#pragma once

#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <thread>

#include "basalt/core/spin_wait.hpp"
#include "basalt/core/wait_stats.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/system.hpp"

namespace basalt::core::sync_yield {

/// Pauses between driver queries during the spin phase.  The query is most of a spin iteration's work; spacing
/// the queries drops the driver-call rate by the backoff factor, for detection slack no drain wait can feel.
static constexpr int kQueryBackoff = 64;

/// How long each sleep-phase check sleeps: short enough that a window finishing mid-sleep is noticed on the next
/// check, long enough that the core is free almost the whole window.  Used only where short sleeps are prompt
/// (platform::short_sleeps_are_prompt); elsewhere the fallback phase spends the same interval between its checks.
static constexpr int kSleepPhaseUs = 5;

namespace detail {

/// One interval of the fallback phase: where a short sleep is not prompt the phase cannot sleep, and a bare yield
/// returns at once on an idle machine - a check every yield would call the driver at the rate the core allows,
/// beside the kernels being waited on.  The interval spends the sleep phase's own kSleepPhaseUs between checks in
/// yields and pauses: the core is yielded on every check, so a busy machine's runnable threads get it, and the
/// check rate matches the sleeping phase's.
inline void fallback_interval() {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(kSleepPhaseUs);
    do {
        std::this_thread::yield();
        for (int k = 0; k < kQueryBackoff; ++k) basalt::platform::cpu_relax();
    } while (std::chrono::steady_clock::now() < deadline);
}

/// One sleep-phase check's prompt sliver: sleep kSleepPhaseUs and hand the platform's excess (timer slack plus the
/// core's idle-exit cost) to the wake-delay monitor, which the predictive wait reads as its wake margin.  Always
/// on - the monitor feeds the predictor - so the check pays two vDSO clock reads and no syscall beyond the sleep.
inline void prompt_sleep() {
    const auto sleep_start = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::microseconds(kSleepPhaseUs));
    const auto slept_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now() - sleep_start).count();
    wait_stats::note_wake_delay(slept_ns - kSleepPhaseUs * 1000);
}

/// The predictive sleep (wait_stats.hpp's kPredictMinSamples): once a kind's drain predictor is ready, sleep until
/// just before a low-quantile wake target between the fastest drain and the mean, then spin - pausing to ramp the core and
/// querying every kQueryBackoff - until the data actually lands, so the completion is caught at full speed the
/// instant it arrives instead of after another wake.  Returns how the wait ended: Caught (the spin saw the drain
/// land), Overshot (the drain had already landed by the wake, faster than the wake target), or Mispredicted
/// (the catch-spin hit kCatchSpinCapNs short - the caller falls back to prompt slivers for the rest of the wait,
/// so the core burn stays bounded and the wait never parks).
enum class PredictResult { Caught, Overshot, Mispredicted };

template <class Query>
PredictResult predictive_sleep(std::chrono::steady_clock::time_point t_start, wait_stats::WaitKind kind, Query query) {
    using namespace std::chrono;
    // Wake a low-quantile proxy between the fastest drain and the running mean (predict_wake_target_ns), then
    // spin until the data actually lands.  Waking above the absolute min cuts the spin a typical drain would
    // otherwise burn; the fastest few drains land during the sleep and are caught on the spin's first probe.
    // The spin is bounded by kCatchSpinCapNs so a runaway drain cannot burn the core without limit.
    const int64_t wake_ns = wait_stats::predict_wake_target_ns(kind);
    const auto target = t_start + nanoseconds(wake_ns - wait_stats::wake_margin_ns());
    const auto now = steady_clock::now();
    if (target > now) std::this_thread::sleep_for(target - now);
    const auto spin_start = steady_clock::now();
    const auto spin_end = spin_start + nanoseconds(wait_stats::kCatchSpinCapNs);
    bool first = true;
    for (;;) {
        // The first probe after the sleep: if the drain already landed, it finished faster than the fastest drain
        // seen so far (an overshoot).  Later probes are the spin catching the drain as it lands.
        if (query() == cudaSuccess) {
            wait_stats::note_predict_spin(duration_cast<nanoseconds>(steady_clock::now() - spin_start).count());
            return first ? PredictResult::Overshot : PredictResult::Caught;
        }
        first = false;
        for (int k = 0; k < kQueryBackoff; ++k) basalt::platform::cpu_relax();
        if (steady_clock::now() >= spin_end) {
            wait_stats::note_predict_spin(duration_cast<nanoseconds>(steady_clock::now() - spin_start).count());
            return PredictResult::Mispredicted;
        }
    }
}

}  // namespace detail

/// Wait for `s` to finish: the spin-then-sleep query loop.  Returns the wait's error (a query error mid-loop is
/// returned as-is so the caller sees it exactly as the synchronize would have).  `kind` tags the drain for the
/// per-kind wait stats (wait_stats.hpp); it costs nothing while the collector is off - it is only consumed inside
/// the record/enabled gate.  With BASALT_WAIT_STATS set, the wait's real duration and its spin/sleep phase counts
/// are recorded for pacing tuning (wait_stats.hpp); the opening waits are dropped there, and with the collector
/// off the loop pays only this one hoisted bool check.
inline cudaError_t stream_sync(cudaStream_t s, wait_stats::WaitKind kind = wait_stats::WaitKind::kGeneric) {
    SpinWait sw;
    const bool stats = wait_stats::enabled();
    const auto t_start = std::chrono::steady_clock::now();   // always read: the drain predictor and the predictive
                                           // wait time from it, not only the opt-in collector
    int64_t spin_queries = 0, sleep_checks = 0;
    bool mispredicted = false;   // one failed predictive tail: the rest of this wait uses prompt slivers
    bool predictive_overshot = false;   // the predictive sleep ran long: correct the estimate down, not up
    cudaError_t queried = cudaErrorNotReady;
    for (;;) {
        queried = cudaStreamQuery(s);
        if (queried == cudaSuccess) break;
        if (queried != cudaErrorNotReady) break;   // a real error: surface it, do not loop on it
        if (!sw.yielding()) {
            ++spin_queries;   // one driver query per spin-phase iteration
            sw();
            for (int k = 1; k < kQueryBackoff && !sw.yielding(); ++k) sw();   // space out the spin phase's driver calls
        } else {
            ++sleep_checks;
            // Predictive wait: once this kind's drain predictor is ready, sleep until just before the predicted
            // completion and spin the tail so the core is at full speed to catch it (detail::predictive_sleep).  A
            // tail that runs short degrades to the prompt slivers below for the rest of the wait - mispredicted
            // bounds the core burn, and the wait never parks.
            if (!mispredicted && wait_stats::predictor_ready(kind)) {
                auto outcome = detail::predictive_sleep(t_start, kind, [s]() { return cudaStreamQuery(s); });
                if (outcome == detail::PredictResult::Overshot) predictive_overshot = true;
                else if (outcome == detail::PredictResult::Caught) wait_stats::note_predict_caught(kind);
                if (outcome != detail::PredictResult::Mispredicted) continue;   // Caught or Overshot: drain landed
                mispredicted = true;
                wait_stats::note_predict_mispredict(kind);
            }
            if (basalt::platform::short_sleeps_are_prompt()) {
                detail::prompt_sleep();   // sleeps kSleepPhaseUs and feeds the wake-delay monitor
            } else {
                detail::fallback_interval();   // short sleeps are not prompt here: paced checks instead of a sleep
            }
        }
    }
    const int64_t dur = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t_start).count();
    // Feed the drain predictor only when the wait actually slept (see observe_drain); always on, while record()
    // below stays stats-gated.  An overshoot corrects the estimate down instead of feeding the sleep target.
    if (sleep_checks > 0) {
        if (predictive_overshot) wait_stats::observe_overshoot(kind);
        else wait_stats::observe_drain(dur, kind);
    }
    if (stats && spin_queries + sleep_checks > 0) {   // an already-done stream ran no check: it is no wait to record
        wait_stats::record(dur, spin_queries, sleep_checks, kind);
    }
    return queried;
}

/// The window-terminal drain: stream_sync with the wait tagged WaitKind::kWindowTerminal, so the long window
/// drains are recorded apart from the rest by the per-kind wait stats (wait_stats.hpp).
inline cudaError_t stream_sync_window(cudaStream_t s) {
    return stream_sync(s, wait_stats::WaitKind::kWindowTerminal);
}

/// Wait for event `e` to complete: the same wait for the per-window boundary waits (the commit and the draft
/// readback).  Same contract as stream_sync, same BASALT_WAIT_STATS recording.
inline cudaError_t event_sync(cudaEvent_t e) {
    SpinWait sw;
    const bool stats = wait_stats::enabled();
    const auto t_start = std::chrono::steady_clock::now();   // always read, as in stream_sync
    int64_t spin_queries = 0, sleep_checks = 0;
    bool mispredicted = false;
    bool predictive_overshot = false;
    cudaError_t queried = cudaErrorNotReady;
    for (;;) {
        queried = cudaEventQuery(e);
        if (queried == cudaSuccess) break;
        if (queried != cudaErrorNotReady) break;   // a real error: surface it, do not loop on it
        if (!sw.yielding()) {
            ++spin_queries;   // one driver query per spin-phase iteration
            sw();
            for (int k = 1; k < kQueryBackoff && !sw.yielding(); ++k) sw();   // space out the spin phase's driver calls
        } else {
            ++sleep_checks;
            // The predictive wait, as in stream_sync; the boundary waits are tagged kGeneric.
            if (!mispredicted && wait_stats::predictor_ready(wait_stats::WaitKind::kGeneric)) {
                auto outcome = detail::predictive_sleep(t_start, wait_stats::WaitKind::kGeneric,
                                                        [e]() { return cudaEventQuery(e); });
                if (outcome == detail::PredictResult::Overshot) predictive_overshot = true;
                else if (outcome == detail::PredictResult::Caught) wait_stats::note_predict_caught(wait_stats::WaitKind::kGeneric);
                if (outcome != detail::PredictResult::Mispredicted) continue;
                mispredicted = true;
                wait_stats::note_predict_mispredict(wait_stats::WaitKind::kGeneric);
            }
            if (basalt::platform::short_sleeps_are_prompt()) {
                detail::prompt_sleep();
            } else {
                detail::fallback_interval();   // short sleeps are not prompt here: paced checks instead of a sleep
            }
        }
    }
    const int64_t dur = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t_start).count();
    if (sleep_checks > 0) {
        if (predictive_overshot) wait_stats::observe_overshoot(wait_stats::WaitKind::kGeneric);
        else wait_stats::observe_drain(dur, wait_stats::WaitKind::kGeneric);
    }
    if (stats && spin_queries + sleep_checks > 0) {   // an already-done event ran no check: it is no wait to record
        wait_stats::record(dur, spin_queries, sleep_checks);
    }
    return queried;
}

}  // namespace basalt::core::sync_yield
