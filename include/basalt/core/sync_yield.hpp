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
// enough times (wait_stats.hpp), the predictive sleep wakes at the quantile its recent drain history points to and
// slivers the tail, so a millisecond drain costs one wake plus that sliver-paced tail instead of hundreds of
// wakes.  The tail holds the core free between its checks like the sleep phase does, so the catch burns a
// fraction of what a pause-paced tail would - watts a power-capped machine's GPU keeps.  The estimator is fully
// live (v3): fixed-size rings of recent drain durations and wake costs, gradient-adapted wake and cap quantiles,
// and a variance regime guard that declines to predict while wake timing is no more precise than drain timing.
// The wait never parks: a miss stretches the catch window instead of collapsing it, and every wait the predictive
// path does not handle degrades to the prompt slivers, not to a blocked core.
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
#include <cstdint>
#include <thread>

#include "basalt/core/spin_wait.hpp"
#include "basalt/core/wait_stats.hpp"
#include "basalt/platform/clock.hpp"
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

/// How much later than the intended wake a predictive sleep may return before its first probe is treated as a LATE
/// wake rather than a genuine overshoot (detail::predictive_sleep).  The sleep aims to wake at t_start + wake_ns (the
/// wake margin compensates the core's idle-exit cost); a first-probe success at or near that point means the drain
/// really was faster than the wake target.  A first-probe success well past it means the wake itself ran late - the
/// drain may have landed during the sleep, not because it was fast - so the estimate is left alone and the lateness
/// feeds the wake-margin monitor instead.  250us sits above timer-slack jitter (tens of us) and below a deep C-state
/// exit (~1 ms on this class of machine), separating the two cases cleanly.
static constexpr int64_t kLateWakeToleranceNs = 250 * 1000;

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

/// One sleep-phase check's prompt sliver: sleep kSleepPhaseUs and return.  The sliver is far too short to enter a
/// deep C-state, so it carries no idle-exit cost worth measuring; the wake-margin monitor is fed by the predictive
/// sleep's long sleeps instead (detail::predictive_sleep), where the deep-idle wake latency actually shows up.
inline void prompt_sleep() {
    std::this_thread::sleep_for(std::chrono::microseconds(kSleepPhaseUs));
}

/// The wait clock a predictive sleep reads, sleeps through, and paces its tail with.  The production binding
/// (the default every caller uses) is the real platform: steady_clock::now, std::this_thread::sleep_for, and
/// platform::short_sleeps_are_prompt.  It is an empty struct with inline methods, so binding it erases to
/// those exact calls and the fast path pays nothing for the indirection.  A test binds a controlled clock
/// instead, so the outcome assertions do not depend on how precisely the host can really sleep and the
/// non-prompt decline can be exercised on any platform (tests/core/sync_yield_test.cpp).
struct SystemWaitClock {
    std::chrono::steady_clock::time_point now() const { return std::chrono::steady_clock::now(); }
    void sleep(std::chrono::steady_clock::duration d) const { std::this_thread::sleep_for(d); }
    bool prompt() const { return basalt::platform::short_sleeps_are_prompt(); }
};

/// The predictive sleep (wait_stats.hpp's kPredictMinSamples): once a kind's drain predictor is ready, sleep until
/// just before the wake target the drain ring's live q_wake quantile points to, then sliver the tail - the sleep
/// phase's own prompt checks, one query per kSleepPhaseUs, the core held free between them - until the data
/// actually lands, so the completion is caught within one sliver of arriving instead of after another wake, at a
/// fraction of the pause-spin's core burn beside the GPU.  Returns how the wait ended: RegimeSkip (the live
/// variance check says wake timing is no more precise than drain timing, or short sleeps are not prompt on this
/// platform so a pending wake would land coarse and late - prediction would not pay; the caller falls back to
/// prompt slivers without treating it as a mispredict), Caught (the tail saw the drain land, or no
/// sleep ran and the drain was already there), Overshot (the wake landed on target and the drain had already
/// beaten it - a genuinely fast drain), LateWake (the sleep woke materially past its intended point, so a drain
/// found at the first probe may have landed during the late wake rather than beaten an on-time one - the estimate
/// is left alone and the lateness feeds the wake-margin monitor), or Mispredicted (the catch-spin hit the live
/// q_cap quantile cap short - the caller falls back to prompt slivers for the rest of the wait, so the core burn
/// stays bounded and the wait never parks). QueryError ends the wait with the error from that probe.
enum class PredictResult { Caught, Overshot, LateWake, RegimeSkip, Mispredicted, QueryError };

template <class Query, class Clock = SystemWaitClock>
PredictResult predictive_sleep(std::chrono::steady_clock::time_point t_start, wait_stats::WaitKind kind, Query query,
                               Clock clock = Clock{}) {
    using namespace std::chrono;
    // Live regime guard (regime_skip): predict only while wake timing is more precise than drain timing - when the
    // wake-cost ring's spread is as wide as the drain ring's, the sleep's own wake jitter swamps the prediction.
    // Declining is not a mispredict: the caller slivers the wait and nothing adapts.
    if (wait_stats::regime_skip(kind)) return PredictResult::RegimeSkip;
    // Wake at the drain ring's live q_wake quantile (predict_wake_target_ns), then sliver the tail until the data
    // actually lands.  The quantile is the ring's own - a bad stretch moves the target with the distribution
    // instead of dragging a lifetime average - and the fastest few drains land during the sleep, caught on the
    // tail's first probe.  The tail is bounded by the live catch cap (catch_spin_cap_ns: the drain ring's q_cap
    // quantile past the tail's own start) so a runaway drain cannot hold the catch open without limit; a miss widens q_cap, so a bad
    // stretch stretches the window instead of collapsing it.
    //
    // The wake margin is this sleep's OWN measured idle-exit cost, fed back below: the target is pulled earlier by
    // the margin so the sleep - which the kernel holds for its duration PLUS the core's idle-exit cost - returns at
    // the intended wake point, t_start + wake_ns, instead of a wake late enough that the drain lands during the
    // sleep and a first-probe success is a wake artifact rather than a fast drain.  The overrun past the target is
    // exactly that idle-exit cost, so it is what the monitor accumulates; the 5us phase slivers never enter deep
    // idle and would dilute the margin toward zero, leaving the wake late.
    const int64_t wake_ns = wait_stats::predict_wake_target_ns(kind);
    const auto intended_wake = t_start + nanoseconds(wake_ns);
    const auto target = intended_wake - nanoseconds(wait_stats::wake_margin_ns());
    const auto now = clock.now();
    const bool slept = target > now;
    // Decline a PENDING sleep where short sleeps are not prompt (Windows): the kernel would hold it to the timer
    // tick, the wake would land late, and a late wake can exhaust the whole catch budget before the tail's first
    // check - so prediction would add latency, not save it.  RegimeSkip is a decline, not a miss: the caller
    // slivers the wait on its paced fallback, which is prompt enough to be correct on any platform.  A wake that
    // is already due (slept false) is not declined - the first probe still gets a free catch.
    if (slept && !clock.prompt()) return PredictResult::RegimeSkip;
    if (slept) clock.sleep(target - now);
    const auto spin_start = clock.now();
    if (slept) {
        // Feed the wake-margin monitor this sleep's idle-exit cost (the overrun past the target).  Always on, like
        // the rest of the predictor: the margin is what keeps the next predictive wake on target.
        wait_stats::note_wake_delay(duration_cast<nanoseconds>(spin_start - target).count());
    }
    // Did the wake land materially past the intended point?  Only then is a first-probe success suspect: the drain
    // may have landed during the late sleep rather than beaten a wake that arrived on time.  With an accurate
    // margin the wake lands on the intended point and a first-probe success is a genuine fast drain.
    const bool woke_late =
        slept && duration_cast<nanoseconds>(spin_start - intended_wake).count() > kLateWakeToleranceNs;
    // The cap is measured from the spin's start: the drain ring's q_cap quantile is a point on the drain's
    // timeline, and the wait has already spent spin_offset of it by the time the spin begins.
    const auto spin_end = spin_start + nanoseconds(wait_stats::catch_spin_cap_ns(
        kind, duration_cast<nanoseconds>(spin_start - t_start).count()));
    bool first = true;
    for (;;) {
        // The first probe after the sleep: if the drain already landed and the wake arrived on target, it finished
        // faster than the wake target (a genuine overshoot); if the wake ran late, it may merely have landed during
        // the sleep (LateWake).  With no sleep at all - the target was already past - the first probe is just the
        // tail meeting a drain that landed before it started, a plain catch.  Later probes are the tail catching
        // the drain as it lands.
        const cudaError_t status = query();
        if (status != cudaErrorNotReady) {
            wait_stats::note_predict_spin(duration_cast<nanoseconds>(clock.now() - spin_start).count());
            if (status != cudaSuccess) return PredictResult::QueryError;
            if (!first || !slept) return PredictResult::Caught;
            return woke_late ? PredictResult::LateWake : PredictResult::Overshot;
        }
        first = false;
        // Sliver-pace the tail with the sleep phase's own checks: one query per kSleepPhaseUs with the core held
        // free between them.  A pause-paced tail burns the core for the whole catch - milliseconds of C0 beside
        // the GPU on every drain - while a sliver costs at most one sliver of promptness: the drain lands within
        // a sliver of a check either way, and on a power-capped machine the watts a pause-paced tail would burn
        // are watts the GPU keeps.  Where short sleeps are not prompt the fallback interval spends the same
        // kSleepPhaseUs between checks in yields and pauses, exactly as the sleep phase does.
        if (clock.prompt()) {
            clock.sleep(microseconds(kSleepPhaseUs));
        } else {
            fallback_interval();
        }
        if (clock.now() >= spin_end) {
            wait_stats::note_predict_spin(duration_cast<nanoseconds>(clock.now() - spin_start).count());
            return PredictResult::Mispredicted;
        }
    }
}

}  // namespace detail

/// Wait for `s` to finish: the spin-then-sleep query loop.  Returns the wait's error (a query error mid-loop is
/// returned as-is so the caller sees it exactly as the synchronize would have).  `kind` tags the drain for the
/// per-kind wait stats (wait_stats.hpp); it costs nothing while the collector is off - it is only consumed inside
/// the record/enabled gate.  With --wait-stats set, the wait's real duration and its spin/sleep phase counts
/// are recorded for pacing tuning (wait_stats.hpp); the opening waits are dropped there, and with the collector
/// off the loop pays only this one hoisted bool check.
inline cudaError_t stream_sync(cudaStream_t s, wait_stats::WaitKind kind = wait_stats::WaitKind::kGeneric) {
    SpinWait sw;
    const bool stats = wait_stats::enabled();
    const auto t_start = std::chrono::steady_clock::now();   // always read: the drain predictor and the predictive
                                           // wait time from it, not only the opt-in collector
    // Exploration (wait_stats.hpp's kExploreDiv): every kExploreDiv-th window-terminal wait is measured by polling
    // its true drain and fed into the ring, de-biasing it (wait_stats.hpp).  The explored wait IS the measurement:
    // it polls to the drain's landing instead of predicting, feeds observe_drain the true duration, and skips the
    // predictive path, the gradient, and the caught/overshoot/mispredict counts.
    if (kind == wait_stats::WaitKind::kWindowTerminal && wait_stats::explore_sample()) {
        cudaError_t q = cudaErrorNotReady;
        for (;;) {
            q = cudaStreamQuery(s);
            if (q == cudaSuccess || q != cudaErrorNotReady) break;
            // Paced like every other sleep in this file: a prompt sliver where short sleeps are prompt, the
            // fallback interval elsewhere - an unpaced requeue (Windows) would stretch the explored drain's
            // measured duration and feed the ring upward-biased samples, against the de-biasing intent.
            if (basalt::platform::short_sleeps_are_prompt()) {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            } else {
                detail::fallback_interval();
            }
        }
        if (q == cudaSuccess) {
            const int64_t true_drain = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - t_start).count();
            wait_stats::observe_drain(true_drain, kind);
        }
        wait_stats::clear_window_hints();
        return q;
    }
    int64_t spin_queries = 0, sleep_checks = 0;
    bool mispredicted = false;   // one failed predictive tail: the rest of this wait uses prompt slivers
    bool predictive_overshot = false;   // the predictive sleep ran long: correct the estimate down, not up
    bool predictive_late_wake = false;   // the predictive sleep woke past its target: a first-probe drain is a wake artifact, not a fast one
    bool predictive_handled = false;   // the predictive sleep decided this wait's length (caught, overshot, or late wake)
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
            // completion and sliver the tail to catch it with the core held free between checks
            // (detail::predictive_sleep).  A tail that runs short degrades to the prompt slivers below for the
            // rest of the wait - mispredicted bounds the core burn, and the wait never parks.
            if (!mispredicted && wait_stats::predictor_ready(kind) && wait_stats::predictor_past_warmup()) {
                auto outcome = detail::predictive_sleep(t_start, kind, [&]() { return queried = cudaStreamQuery(s); });
                if (outcome == detail::PredictResult::RegimeSkip) {
                    // Wake timing is no more precise than drain timing: stop predictive attempts for this wait and
                    // sliver.  Not a mispredict - no counter, no gradient step - and the wait still feeds the drain
                    // ring below when it completes, like any other slivered wait.
                    mispredicted = true;
                } else {
                    if (outcome == detail::PredictResult::Overshot) { predictive_overshot = true; predictive_handled = true; }
                    else if (outcome == detail::PredictResult::Caught) { wait_stats::note_predict_caught(kind); predictive_handled = true; }
                    else if (outcome == detail::PredictResult::LateWake) { wait_stats::note_predict_latewake(kind); predictive_late_wake = true; predictive_handled = true; }
                    if (outcome != detail::PredictResult::Mispredicted) break;   // keep the terminal probe, including any error
                    mispredicted = true;
                    wait_stats::note_predict_mispredict(kind);
                }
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
    // below stays stats-gated.  An overshoot feeds the ring a censored estimate of the drain it could not
    // observe (see observe_overshoot) - dropping it would truncate the ring's fast tail and push the wake late.  A
    // wait that exited on a real query error (queried neither cudaSuccess nor cudaErrorNotReady) is dropped: its
    // duration is not a completed drain, and feeding it would poison the estimate.
    if (sleep_checks > 0 && queried == cudaSuccess) {
        if (predictive_overshot) wait_stats::observe_overshoot(kind, dur);
        else if (!predictive_late_wake) wait_stats::observe_drain(dur, kind);   // a late wake's dur is inflated by the lateness, not a drain observation
    }
    // The predictor's warmup gate is always on (note_wait_observed), unlike record()'s collector-gated count, so the
    // predictor trains whether or not the collector is set.  A window-terminal drain clears its hint handoff after
    // record() has had its chance to consume it, so with the collector off a hint never leaks into the next drain
    // that set no hint of its own.
    wait_stats::note_wait_observed();
    if (stats && spin_queries + sleep_checks > 0) {   // an already-done stream ran no check: it is no wait to record
        wait_stats::record(dur, spin_queries, sleep_checks, kind, predictive_handled);
    }
    if (kind == wait_stats::WaitKind::kWindowTerminal) wait_stats::clear_window_hints();
    return queried;
}

/// The window-terminal drain: stream_sync with the wait tagged WaitKind::kWindowTerminal, so the long window
/// drains are recorded apart from the rest by the per-kind wait stats (wait_stats.hpp).
inline cudaError_t stream_sync_window(cudaStream_t s) {
    return stream_sync(s, wait_stats::WaitKind::kWindowTerminal);
}

/// Wait for event `e` to complete: the same wait for the per-window boundary waits (the commit and the draft
/// readback).  Same contract as stream_sync, same --wait-stats recording.
inline cudaError_t event_sync(cudaEvent_t e) {
    SpinWait sw;
    const bool stats = wait_stats::enabled();
    const auto t_start = std::chrono::steady_clock::now();   // always read, as in stream_sync
    int64_t spin_queries = 0, sleep_checks = 0;
    bool mispredicted = false;
    bool predictive_overshot = false;
    bool predictive_late_wake = false;
    bool predictive_handled = false;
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
            if (!mispredicted && wait_stats::predictor_ready(wait_stats::WaitKind::kGeneric)
                && wait_stats::predictor_past_warmup()) {
                auto outcome = detail::predictive_sleep(t_start, wait_stats::WaitKind::kGeneric,
                                                        [&]() { return queried = cudaEventQuery(e); });
                if (outcome == detail::PredictResult::RegimeSkip) {
                    // Not a mispredict - no counter, no gradient step; sliver the rest of this wait (as in stream_sync).
                    mispredicted = true;
                } else {
                    if (outcome == detail::PredictResult::Overshot) { predictive_overshot = true; predictive_handled = true; }
                    else if (outcome == detail::PredictResult::Caught) { wait_stats::note_predict_caught(wait_stats::WaitKind::kGeneric); predictive_handled = true; }
                    else if (outcome == detail::PredictResult::LateWake) { wait_stats::note_predict_latewake(wait_stats::WaitKind::kGeneric); predictive_late_wake = true; predictive_handled = true; }
                    if (outcome != detail::PredictResult::Mispredicted) break;
                    mispredicted = true;
                    wait_stats::note_predict_mispredict(wait_stats::WaitKind::kGeneric);
                }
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
    // A wait that exited on a real query error is dropped from the predictor, as in stream_sync: its duration is
    // not a completed drain.
    if (sleep_checks > 0 && queried == cudaSuccess) {
        if (predictive_overshot) wait_stats::observe_overshoot(wait_stats::WaitKind::kGeneric, dur);
        else if (!predictive_late_wake) wait_stats::observe_drain(dur, wait_stats::WaitKind::kGeneric);   // a late wake's dur is inflated by the lateness, not a drain observation
    }
    wait_stats::note_wait_observed();   // the predictor's always-on warmup gate, as in stream_sync
    if (stats && spin_queries + sleep_checks > 0) {   // an already-done event ran no check: it is no wait to record
        wait_stats::record(dur, spin_queries, sleep_checks, wait_stats::WaitKind::kGeneric, predictive_handled);
    }
    return queried;
}

}  // namespace basalt::core::sync_yield
