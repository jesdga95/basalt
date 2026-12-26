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
#include <thread>

#include "basalt/core/spin_wait.hpp"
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

}  // namespace detail

/// Wait for `s` to finish: the spin-then-sleep query loop.  Returns the wait's error (a query error mid-loop is
/// returned as-is so the caller sees it exactly as the synchronize would have).
inline cudaError_t stream_sync(cudaStream_t s) {
    SpinWait sw;
    for (;;) {
        const cudaError_t queried = cudaStreamQuery(s);
        if (queried == cudaSuccess) return cudaSuccess;
        if (queried != cudaErrorNotReady) return queried;   // a real error: surface it, do not loop on it
        if (!sw.yielding()) {
            sw();
            for (int k = 1; k < kQueryBackoff && !sw.yielding(); ++k) sw();   // space out the spin phase's driver calls
        } else if (basalt::platform::short_sleeps_are_prompt()) {
            std::this_thread::sleep_for(std::chrono::microseconds(kSleepPhaseUs));
        } else {
            detail::fallback_interval();   // short sleeps are not prompt here: paced checks instead of a sleep
        }
    }
}

/// Wait for event `e` to complete: the same wait for the per-window boundary waits (the commit and the draft
/// readback).  Same contract as stream_sync.
inline cudaError_t event_sync(cudaEvent_t e) {
    SpinWait sw;
    for (;;) {
        const cudaError_t queried = cudaEventQuery(e);
        if (queried == cudaSuccess) return cudaSuccess;
        if (queried != cudaErrorNotReady) return queried;   // a real error: surface it, do not loop on it
        if (!sw.yielding()) {
            sw();
            for (int k = 1; k < kQueryBackoff && !sw.yielding(); ++k) sw();   // space out the spin phase's driver calls
        } else if (basalt::platform::short_sleeps_are_prompt()) {
            std::this_thread::sleep_for(std::chrono::microseconds(kSleepPhaseUs));
        } else {
            detail::fallback_interval();   // short sleeps are not prompt here: paced checks instead of a sleep
        }
    }
}

}  // namespace basalt::core::sync_yield
