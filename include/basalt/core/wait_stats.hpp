// include/basalt/core/wait_stats.hpp - opt-in real-timing record of the spin-then-sleep guarded waits
// (sync_yield.hpp), so the pacing constants (kQueryBackoff, kSleepPhaseUs, kYieldAfter) can be tuned against
// the drain times they actually run on, on the hardware they actually run on.
//
// What it records: for each guarded wait that did at least one check (i.e. the stream was not already done on the
// first query), its whole duration and how many driver queries ran in the spin phase and how many checks ran in the
// sleep phase.  The first kWarmup waits are dropped - the opening waits carry first touches and pipeline fill and
// tell little about steady state (the same reason StageTuner ignores a read of fewer than 4 chunks and the pool
// leaves its warm-up block uncounted).  A summary line goes to stderr through log.hpp - the engine's one logging
// channel - every kDumpEvery recorded waits, carrying wall-clock seconds so the series can be read against the
// temperature and clock drift that come with varying usage.
//
// Hot-path rules follow window_clock.hpp: thread-local plain adds, no locks, no allocations, no per-wait syscall.
// The wait loop pays one bool check per wait while the collector is off; the clock reads and the record only run
// when BASALT_WAIT_STATS is set.  Each owning thread accumulates and dumps its own waits (log lines never
// interleave, so several threads' lines stay readable).
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>

#include "basalt/log.hpp"

namespace basalt::core::wait_stats {

/// Opt-in: set BASALT_WAIT_STATS to any value.  Read once; off costs the wait loop one bool check per wait.
inline bool enabled() {
    static const bool on = std::getenv("BASALT_WAIT_STATS") != nullptr;
    return on;
}

/// What a recorded drain is.  kWindowTerminal: the long window-terminal drain (the ~millisecond window drains),
/// isolated so its durations can be read apart from the rest; kGeneric: every other guarded wait.
enum class WaitKind { kGeneric = 0, kWindowTerminal = 1 };

/// The opening waits are dropped: first touches and pipeline fill, not steady state.
inline constexpr int64_t kWarmup = 8;

/// Emit a summary line every this many recorded waits.
inline constexpr int64_t kDumpEvery = 256;

/// Duration buckets in microseconds: [0,25), [25,50), [50,100), [100,250), [250,500), [500,inf).  kBuckets holds
/// the lower bound of each bucket after the first.  Chosen around the two thresholds that matter: kYieldAfter =
/// 50 us (the spin/sleep boundary) and the "tens to hundreds of microseconds" drain range the spin was reasoned for.
inline constexpr int64_t kBuckets[] = {25, 50, 100, 250, 500};
inline constexpr int kNumBuckets = 6;

/// Window-hint table size (see set_window_hints): hint0 values in [0, kMaxHint) get their own bucket in the
/// window-terminal dump; anything else (no hint set, or a size past the table) lands in bucket kMaxHint.
inline constexpr int kMaxHint = 32;

/// "Don't spin until the budget is no longer impossible" - a shrink-only spin-budget tuner. A guarded wait spins up
/// to a budget, then yields its core. The budget starts at the shared default (== SpinWait::kYieldAfter, the most a
/// wait will ever burn) and shrinks toward a wake-sliver floor: a drain that finishes within the budget leaves it
/// unchanged, but a drain that crosses into the yield phase - proof that spinning could not have caught it anyway -
/// steps the budget down toward the floor, one step at a time. The floor is not zero: a short spin at the start of a
/// wait keeps the core awake instead of letting it sink into a deep idle state (this machine's C3 exit alone is
/// ~1 ms), so the wait's CPU is already up when the data lands. The reported margin is how far the budget sits below
/// the observed drain - with the budget at the floor, that is the size of the drain the spin gave up on.
inline constexpr int64_t kSpinBudgetDefault = 50 * 1000;  // ns - starting budget (the most a wait will ever burn); == SpinWait::kYieldAfter
inline constexpr int64_t kSpinBudgetFloor   = 5 * 1000;   // ns - the wake sliver: the shortest spin a wait keeps, to wake the core out of idle
inline constexpr int64_t kSpinBudgetStep    = 20 * 1000;  // ns - each delayed wait steps the budget down toward the floor by this much

// --- predictive wait: sleep through most of a drain, spin the tail to catch its end ---------------------------
//
// The spin budget above only decides WHEN a wait stops spinning; it does not know when the drain will end, so the
// sleep phase below it wakes every kSleepPhaseUs and re-checks - hundreds of wakes for a millisecond drain, each
// paying the platform's idle-exit cost (see note_wake_delay).  The predictive wait uses the drain's own history to
// sleep past most of it: once a kind has been observed enough times, a wait predicts the drain's duration, wakes
// just before a low-quantile point between the fastest drain and the running mean, then spins the tail so the core
// is at full speed when the data lands.  Both sides stay adaptive: observe_drain folds each finished drain into the
// duration estimate, and note_wake_delay feeds wake_margin_ns() so the sleep accounts for this machine's wake delay.

/// The minimum number of observed drains of a kind before the wait predicts its duration.  Below it the estimate
/// is noise and the wait keeps sleeping in prompt slivers; at it, the predictive sleep takes over.
inline constexpr int64_t kPredictMinSamples = 4;

/// The catch-spin cap (the fastest-drain wake): the predictive wait wakes just before the shortest drain the kind /
/// window size has ever run, then spins until the data actually lands.  The cap bounds that spin so a drain running
/// far past the shortest one cannot burn the core without limit; a wait that hits the cap falls back to prompt
/// slivers (Mispredicted) exactly as a short tail did.
inline constexpr int64_t kCatchSpinCapNs = 5000 * 1000;  // 5 ms

/// The wake point sits this far between the fastest drain and the running mean: wake = min + (mean - min) /
/// kWakeQuantileDiv, a low-quantile proxy.  The absolute min is what one unusually fast drain pins the predictor
/// to forever (it ratchets down only from caught waits, and a caught wait is never faster than the min), so
/// waking at it makes every typical drain spin the whole gap from min to its own duration.  Waking a fixed
/// fraction of the way toward the mean keeps the core hot before most drains land while cutting that spin; the
/// fastest few drains then land during the sleep and overshoot, which the spin catches on its first probe.
inline constexpr int64_t kWakeQuantileDiv = 4;

/// The drain-duration predictor's smoothing divisor: ewma += (sample - ewma) / kPredictEwmaDiv.  Larger is
/// smoother, smaller more responsive; 8 tracks a drain through state changes without chasing every jitter.
inline constexpr int64_t kPredictEwmaDiv = 8;

/// The overshoot correction's pull-down divisor: ewma -= ewma / kPredictOvershootDiv.  Kept separate from the
/// drain-side smoothing because the two serve different goals: kPredictEwmaDiv sets how fast the estimate tracks
/// drain durations, kPredictOvershootDiv sets how hard an overshoot biases it down.  Overshoot is the
/// high-latency outcome - the drain landed during the sleep, so the wait notices it only after waking - while a
/// mispredict is caught within one sliver (<5us) at the cost of extra wakes.  The pull-down stays stronger than
/// the smoothing but gentler than a halving: 4 biases the estimate down per overshoot without collapsing it
/// below the running mean, keeping the wake near typical drains; the min-drain floor in predict_drain_ns caps
/// the worst case.
inline constexpr int64_t kPredictOvershootDiv = 4;

/// How hard an overshoot steps the fastest-drain estimate down: min -= min / kOvershootMinDiv.  An overshoot is
/// proof a drain ran faster than the current min, but observe_drain never sees that drain (it landed during the
/// sleep), so without this the min stays pinned at its first value and every fast drain keeps overshooting it -
/// the fast tail is noticed only after a full wake.  Stepping the min down lets the next wake probe closer to the
/// true fastest drain; as the min falls the overshoot rate falls with it, so this self-stabilizes.
inline constexpr int64_t kOvershootMinDiv = 8;

/// How far below the shortest OBSERVED drain the overshoot min-ratchet may push: the ratchet is floored at
/// shortest_seen / kOvershootMinFloorDiv.  An overshoot proves a drain ran fast, but that drain landed during the
/// sleep and is never observed, so ratcheting the min arbitrarily far below the shortest real span is pointless
/// guessing - the fastest few drains overshoot by design and the spin catches them on its first probe.  The floor
/// lets the min chase a bounded step below the shortest observed drain without decaying toward zero.
inline constexpr int64_t kOvershootMinFloorDiv = 2;

namespace detail {

inline thread_local int64_t waits_seen = 0;       // every completed guarded wait, warmup included
inline thread_local int64_t recorded = 0;         // waits counted after the warmup drop
inline thread_local int64_t spin_only = 0;        // recorded waits that never reached the sleep phase
inline thread_local int64_t sleep_phase = 0;      // recorded waits that ran at least one sleep-phase check
inline thread_local int64_t dur_sum_ns = 0;
inline thread_local int64_t dur_min_ns = -1;
inline thread_local int64_t dur_max_ns = 0;
inline thread_local int64_t spin_queries_sum = 0;   // spin-phase driver queries, summed
inline thread_local int64_t sleep_checks_sum = 0;   // sleep-phase checks, summed
inline thread_local int64_t hist[kNumBuckets] = {};  // duration histogram, us buckets
inline thread_local int64_t win_recorded = 0;      // window-terminal waits counted after the warmup drop
inline thread_local int64_t win_dur_sum_ns = 0;
inline thread_local int64_t win_dur_min_ns = -1;
inline thread_local int64_t win_dur_max_ns = 0;
inline thread_local int64_t win_hist[kNumBuckets] = {};  // window-terminal duration histogram, us buckets

// Window-hint handoff (see set_window_hints): the model side stashes two int64 predictors for the window about to
// be drained (e.g. its token/row count and context length); record() reads them for the kWindowTerminal drain only.
inline thread_local int64_t win_hint0 = -1;
inline thread_local int64_t win_hint1 = -1;
inline thread_local int64_t win_hint_n[kMaxHint + 1] = {};
inline thread_local int64_t win_hint_dur_sum_ns[kMaxHint + 1] = {};
inline thread_local int64_t win_hint_dur_min_ns[kMaxHint + 1] = {};
inline thread_local int64_t win_hint_dur_max_ns[kMaxHint + 1] = {};

/// The hint0 bucket index for the window about to be drained, or -1 when no usable hint is set (unset, or a size
/// past the table).  The call sites set the hints right before the terminal drain and record() consumes them only
/// after it, so a window-terminal wait and its observe_drain / observe_overshoot all see their own window's size.
inline int win_hint_index() {
    return (win_hint0 < 0 || win_hint0 >= kMaxHint) ? -1 : static_cast<int>(win_hint0);
}

inline int64_t wall_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// Shrink-only spin-budget tuner state (see kSpinBudgetDefault). One shared, process-wide value: a plain atomic int64
// with relaxed ordering - the tuner runs only on the stats-on observation path, off the hot wait loop, and a
// slightly stale budget between threads only shifts the spin/sleep boundary by one step.
inline std::atomic<int64_t> spin_budget{kSpinBudgetDefault};
inline thread_local int64_t spin_budget_drain_ns{0};    // longest observed drain of this thread's waits (margin report)

// Wake-delay monitor state (see note_wake_delay): the sleep-phase check intervals, accumulated thread-local.
inline thread_local int64_t wake_delay_sum_ns = 0;
inline thread_local int64_t wake_delay_max_ns = 0;
inline thread_local int64_t wake_delay_count = 0;

// Predictive-wait drain estimate: a per-kind running mean of drain duration and the number of drains folded into
// it (see observe_drain / kPredictMinSamples).  Indexed by static_cast<int>(WaitKind); kNumPredictKinds spans the
// enumerator set.  Thread-local like the rest of the collector state: concurrent waiters adapt independently.
inline constexpr int kNumPredictKinds = static_cast<int>(WaitKind::kWindowTerminal) + 1;
inline thread_local int64_t predict_ewma_ns[kNumPredictKinds] = {};
inline thread_local int64_t predict_samples[kNumPredictKinds] = {};
// Per-window-size win estimate (see observe_drain / observe_overshoot / predict_drain_ns).  Window-terminal drain
// time scales with the window's row count, so one estimate across all sizes is a compromise: it wakes a large
// window far too early and a small window not early enough.  A running mean per hint0 bucket; predict_drain_ns
// uses a bucket only once it holds kPredictMinSamples drains, else the global predict_ewma_ns[kWindowTerminal] is
// the fallback.  Indexed by hint0 in [0, kMaxHint); a drain with no usable hint never reaches these.
inline thread_local int64_t predict_ewma_win_hint[kMaxHint] = {};
inline thread_local int64_t predict_samples_win_hint[kMaxHint] = {};
// The fastest drain each kind / window size has run (see observe_drain / predict_min_drain_ns).  The predictive
// wait wakes just before this shortest drain and spins until the data lands, so the core is hot before the earliest
// possible return.  Indexed by kind / hint0 like the estimates above; a drain with no usable hint feeds only the
// global.  Always on, like the rest of the predictor.
inline thread_local int64_t predict_min_ns[kNumPredictKinds] = {};
inline thread_local int64_t predict_min_win_hint[kMaxHint] = {};

// The shortest drain each kind / window size has actually OBSERVED.  Written only by observe_drain, never ratcheted
// by overshoot (an overshooting drain lands during the sleep and is never seen).  This is the floor the overshoot
// min-ratchet may not drop below (kOvershootMinFloorDiv): ratcheting further guesses at drains with no observation
// behind them.  Indexed by kind / hint0 like the estimates above.
inline thread_local int64_t predict_min_seen_ns[kNumPredictKinds] = {};
inline thread_local int64_t predict_min_seen_win_hint[kMaxHint] = {};

// Predictive-wait outcome counters (see note_predict_caught / note_predict_mispredict / observe_overshoot): how each
// kind's predictive sleeps ended - caught (the spin tail met the drain), overshot (the estimate ran long and was
// corrected down), mispredicted (the tail expired short).  Purely for monitoring: they never feed the predictor or
// change a wait, and the wait-stats-predict dump is their only reader, so they cost one thread-local add per
// predictive outcome.  Indexed like predict_ewma_ns.
inline thread_local int64_t predict_caught[kNumPredictKinds] = {};
inline thread_local int64_t predict_overshoot[kNumPredictKinds] = {};
inline thread_local int64_t predict_mispredict[kNumPredictKinds] = {};
// Catch-spin burn: how long the predictive wait spun after waking before the drain landed (or the cap expired).
// Accumulated across kinds - it measures the core time the wake-before-the-fastest-drain strategy spends spinning.
inline thread_local int64_t predict_spin_sum_ns = 0;
inline thread_local int64_t predict_spin_max_ns = 0;
inline thread_local int64_t predict_spin_count = 0;

}  // namespace detail

/// Stash the two predictor values for the window about to be drained (hint0 = its token/row count, hint1 = e.g.
/// context length).  The call sites set this right before the terminal drain; record() consumes it for that drain
/// (kWindowTerminal) and resets it, so the core never has to know what the hints mean.  Two thread-local stores;
/// callers gate it on enabled() so the collector-off path pays nothing.
inline void set_window_hints(int64_t hint0, int64_t hint1) {
    detail::win_hint0 = hint0;
    detail::win_hint1 = hint1;
}

/// The shared spin budget (ns): how long a guarded wait spins before it yields its core. Shrink-only from
/// kSpinBudgetDefault down to the kSpinBudgetFloor wake sliver; read by every spin-then-sleep wait to choose its
/// yield threshold instead of a fixed constant.
inline int64_t spin_budget_ns() {
    return detail::spin_budget.load(std::memory_order_relaxed);
}

/// Note one sleep-phase check's wake delay: the wall time the check's sleep actually took minus the requested
/// kSleepPhaseUs.  The excess is the platform's timer slack plus the core's idle-exit cost - a deep C-state wake
/// (this machine's C3 exit is ~1 ms) shows up here.  Monitored so the spin-budget floor can be judged per machine:
/// C-state exit latencies and CPU wakeup speed vary, and a floor tuned on one box may be wrong on another.  Stats-
/// gated at the call site (sync_yield.hpp) like the rest of the collector; the value is clamped at zero.
inline void note_wake_delay(int64_t delay_ns) {
    if (delay_ns < 0) delay_ns = 0;
    detail::wake_delay_sum_ns += delay_ns;
    detail::wake_delay_count += 1;
    if (delay_ns > detail::wake_delay_max_ns) detail::wake_delay_max_ns = delay_ns;
}

/// The wake-side margin: the mean excess a sleep-phase check paid over its requested interval (the platform's
/// timer slack plus the core's idle-exit cost), as accumulated by note_wake_delay.  The predictive sleep subtracts
/// it from its target so the wake - not the sleep's overshoot - lands the spin on the predicted completion.  This
/// is the adaptive "both sides" wake side: a machine with slow wakes gets a larger margin, so its predictive sleep
/// still finishes on time.
inline int64_t wake_margin_ns() {
    return detail::wake_delay_count > 0 ? detail::wake_delay_sum_ns / detail::wake_delay_count : 0;
}

/// The drain-side predictor.  observe_drain folds one observed drain duration into a kind's running mean; the
/// caller gates it, feeding only waits that actually slept, so a wait that finished inside the spin phase (bounded
/// by the spin budget, silent about a long drain's duration) does not skew the estimate.  predictor_ready says
/// whether a kind has seen kPredictMinSamples drains; predict_drain_ns is its running-mean estimate.  Always on -
/// the predictor IS the adaptive wait, not the opt-in collector - but it costs a thread-local add per slept wait.
inline void observe_drain(int64_t dur_ns, WaitKind kind) {
    const int k = static_cast<int>(kind);
    if (detail::predict_samples[k] == 0) {
        detail::predict_ewma_ns[k] = dur_ns;   // the first observation seeds the estimate
        detail::predict_min_ns[k] = dur_ns;    // ... and the fastest drain seen so far
        detail::predict_min_seen_ns[k] = dur_ns;
    } else {
        detail::predict_ewma_ns[k] += (dur_ns - detail::predict_ewma_ns[k]) / kPredictEwmaDiv;
        if (dur_ns < detail::predict_min_ns[k]) detail::predict_min_ns[k] = dur_ns;
        if (dur_ns < detail::predict_min_seen_ns[k]) detail::predict_min_seen_ns[k] = dur_ns;
    }
    ++detail::predict_samples[k];
    // A window-terminal drain also folds into its window-size bucket, so predict_drain_ns can wake a wait against
    // the duration its own window size actually takes.  The hint is still set here - record() consumes it after
    // this call - and a drain with no usable hint feeds only the global estimate.
    if (kind == WaitKind::kWindowTerminal) {
        const int h = detail::win_hint_index();
        if (h >= 0) {
            if (detail::predict_samples_win_hint[h] == 0) {
                detail::predict_ewma_win_hint[h] = dur_ns;
                detail::predict_min_win_hint[h] = dur_ns;
                detail::predict_min_seen_win_hint[h] = dur_ns;
            } else {
                detail::predict_ewma_win_hint[h] += (dur_ns - detail::predict_ewma_win_hint[h]) / kPredictEwmaDiv;
                if (dur_ns < detail::predict_min_win_hint[h]) detail::predict_min_win_hint[h] = dur_ns;
                if (dur_ns < detail::predict_min_seen_win_hint[h]) detail::predict_min_seen_win_hint[h] = dur_ns;
            }
            ++detail::predict_samples_win_hint[h];
        }
    }
}

/// The predictive sleep overshot: the drain finished before the wake target, so the true drain was SHORTER than
/// the running estimate.  observe_drain cannot learn this - the wait's own duration is the sleep target (about the
/// estimate), not the drain - so without this the estimate only ever moves up (mispredicts feed the true, longer
/// drain) and ratchets toward the longest drain, overshooting every short one.  Overshoot is also the
/// high-latency outcome: the drain landed during the sleep, so the wait notices only after waking, while a
/// mispredict is caught within one sliver (<5us).  Pull the estimate down harder than the drain-side smoothing
/// (kPredictOvershootDiv), biasing it below the running mean: short drains pull it back and the wait trades
/// mispredict wakes for shorter overshoot latency.
inline void observe_overshoot(WaitKind kind) {
    const int k = static_cast<int>(kind);
    ++detail::predict_overshoot[k];   // count the outcome even when there is no estimate yet to correct
    if (detail::predict_samples[k] == 0) return;   // no estimate yet: nothing to correct
    detail::predict_ewma_ns[k] -= detail::predict_ewma_ns[k] / kPredictOvershootDiv;
    if (detail::predict_ewma_ns[k] < 0) detail::predict_ewma_ns[k] = 0;
    // Step the fastest drain down too: the overshoot proves a drain ran faster than the current min, but
    // observe_drain never sees that drain (it landed during the sleep), so the min would stay pinned at its
    // first value and the fast tail would keep overshooting it.  The step lets the next wake probe closer to
    // the true fastest drain; as the min falls, so does the overshoot rate, so this self-stabilizes.
    if (detail::predict_min_ns[k] > 0) {
        detail::predict_min_ns[k] -= detail::predict_min_ns[k] / kOvershootMinDiv;
        // Floor the ratchet at a bounded step below the shortest OBSERVED drain: the overshooting drain was never
        // seen, so ratcheting the min arbitrarily far below the shortest real span is pointless guessing.
        if (detail::predict_min_seen_ns[k] > 0) {
            const int64_t floor_ns = detail::predict_min_seen_ns[k] / kOvershootMinFloorDiv;
            if (detail::predict_min_ns[k] < floor_ns) detail::predict_min_ns[k] = floor_ns;
        }
    }
    // Correct the window-size bucket's estimate too: an overshoot means this window size finished sooner than its
    // own estimate predicted, so it is the bucket's estimate that ran long.  record() has not consumed the hint.
    if (kind == WaitKind::kWindowTerminal) {
        const int h = detail::win_hint_index();
        if (h >= 0 && detail::predict_samples_win_hint[h] > 0) {
            detail::predict_ewma_win_hint[h] -= detail::predict_ewma_win_hint[h] / kPredictOvershootDiv;
            if (detail::predict_ewma_win_hint[h] < 0) detail::predict_ewma_win_hint[h] = 0;
            if (detail::predict_min_win_hint[h] > 0) {
                detail::predict_min_win_hint[h] -= detail::predict_min_win_hint[h] / kOvershootMinDiv;
                if (detail::predict_min_seen_win_hint[h] > 0) {
                    const int64_t floor_ns = detail::predict_min_seen_win_hint[h] / kOvershootMinFloorDiv;
                    if (detail::predict_min_win_hint[h] < floor_ns) detail::predict_min_win_hint[h] = floor_ns;
                }
            }
        }
    }
}

inline bool predictor_ready(WaitKind kind) {
    return detail::predict_samples[static_cast<int>(kind)] >= kPredictMinSamples;
}

inline int64_t predict_drain_ns(WaitKind kind) {
    // A window-terminal wait wakes against its own window size's estimate once that bucket holds more than noise
    // worth of drains; otherwise it falls back to the global window estimate.  Other kinds have one estimate.
    if (kind == WaitKind::kWindowTerminal) {
        const int h = detail::win_hint_index();
        if (h >= 0 && detail::predict_samples_win_hint[h] >= kPredictMinSamples) {
            // Floor the wake at the shortest drain this size has ever run.  The running mean dips below the
            // shortest observed drain after every overshoot (the deliberate kPredictOvershootDiv pull-down),
            // and an under-floor wake makes the predictor miss a short return and slip into the sliver loop -
            // looping is the latency the predictive path exists to cut.  The floor is a prediction-only guard:
            // the stored estimate still free-runs so a genuinely long stretch of short drains keeps pulling it
            // down.  Floors a real observed drain, never a synthetic one, so it cannot chase an artefact.
            const int64_t floor_ns = detail::win_hint_dur_min_ns[h];
            const int64_t est = detail::predict_ewma_win_hint[h];
            return floor_ns > 0 && est < floor_ns ? floor_ns : est;
        }
    }
    return detail::predict_ewma_ns[static_cast<int>(kind)];
}

/// The fastest drain a kind - or, for a window-terminal wait, its window size - has run.  The predictive wait wakes
/// just before this and spins until the data lands, so the core is hot before the earliest return can arrive.
/// Falls back to the global fastest drain while a window-size bucket has not seen enough drains yet.
inline int64_t predict_min_drain_ns(WaitKind kind) {
    if (kind == WaitKind::kWindowTerminal) {
        const int h = detail::win_hint_index();
        if (h >= 0 && detail::predict_samples_win_hint[h] >= kPredictMinSamples) {
            return detail::predict_min_win_hint[h];
        }
    }
    return detail::predict_min_ns[static_cast<int>(kind)];
}

/// The predictive sleep's wake target: a low-quantile proxy between the fastest drain and the running mean (see
/// kWakeQuantileDiv).  Waking at the absolute min makes every typical drain spin the whole gap from min to its
/// own duration; waking a fixed fraction of the way toward the mean cuts that spin while keeping the core hot
/// before most drains land.  The fastest few drains then land during the sleep and overshoot, caught on the
/// spin's first probe.  Falls back to the min when the mean is at or below it (the estimate was pulled down by
/// overshoots), so the wake is never earlier than the fastest drain seen.
inline int64_t predict_wake_target_ns(WaitKind kind) {
    const int64_t min_ns = predict_min_drain_ns(kind);
    int64_t mean_ns;
    if (kind == WaitKind::kWindowTerminal) {
        const int h = detail::win_hint_index();
        mean_ns = (h >= 0 && detail::predict_samples_win_hint[h] >= kPredictMinSamples)
                      ? detail::predict_ewma_win_hint[h]
                      : detail::predict_ewma_ns[static_cast<int>(kind)];
    } else {
        mean_ns = detail::predict_ewma_ns[static_cast<int>(kind)];
    }
    if (mean_ns <= min_ns) return min_ns;
    return min_ns + (mean_ns - min_ns) / kWakeQuantileDiv;
}

/// Note one predictive catch-spin's burn: how long the wait spun after waking before the drain landed (or the cap
/// expired).  Purely for monitoring - it never feeds the predictor or changes a wait.
inline void note_predict_spin(int64_t spin_ns) {
    if (spin_ns < 0) spin_ns = 0;
    detail::predict_spin_sum_ns += spin_ns;
    detail::predict_spin_count += 1;
    if (spin_ns > detail::predict_spin_max_ns) detail::predict_spin_max_ns = spin_ns;
}

/// Note a predictive sleep's outcome for the monitor (the predict_* outcome counters): Caught means the spin tail
/// met the drain, Mispredicted means the tail expired short.  Overshoot is counted inside observe_overshoot.  These
/// never feed the predictor or change the wait - they only accumulate for the wait-stats-predict dump.
inline void note_predict_caught(WaitKind kind) { ++detail::predict_caught[static_cast<int>(kind)]; }
inline void note_predict_mispredict(WaitKind kind) { ++detail::predict_mispredict[static_cast<int>(kind)]; }

/// One thread's accumulated record, for on-demand reading.
struct Snapshot {
    int64_t waits_seen, recorded, spin_only, sleep_phase;
    int64_t dur_sum_ns, dur_min_ns, dur_max_ns;
    int64_t spin_queries_sum, sleep_checks_sum;
    int64_t hist[kNumBuckets];
    int64_t win_recorded, win_dur_sum_ns, win_dur_min_ns, win_dur_max_ns;
    int64_t win_hist[kNumBuckets];
    int64_t win_hint_n[kMaxHint + 1];
    int64_t win_hint_dur_sum_ns[kMaxHint + 1];
    int64_t win_hint_dur_min_ns[kMaxHint + 1];
    int64_t win_hint_dur_max_ns[kMaxHint + 1];
    int64_t wake_delay_sum_ns, wake_delay_max_ns, wake_delay_count;
    int64_t predict_ewma_ns[detail::kNumPredictKinds], predict_samples[detail::kNumPredictKinds];
    int64_t predict_caught[detail::kNumPredictKinds], predict_overshoot[detail::kNumPredictKinds];
    int64_t predict_mispredict[detail::kNumPredictKinds];
    int64_t wall_s;
};

inline Snapshot read() {
    using namespace detail;
    Snapshot s{};
    s.waits_seen = waits_seen;
    s.recorded = recorded;
    s.spin_only = spin_only;
    s.sleep_phase = sleep_phase;
    s.dur_sum_ns = dur_sum_ns;
    s.dur_min_ns = dur_min_ns;
    s.dur_max_ns = dur_max_ns;
    s.spin_queries_sum = spin_queries_sum;
    s.sleep_checks_sum = sleep_checks_sum;
    for (int i = 0; i < kNumBuckets; ++i) s.hist[i] = hist[i];
    s.win_recorded = win_recorded;
    s.win_dur_sum_ns = win_dur_sum_ns;
    s.win_dur_min_ns = win_dur_min_ns;
    s.win_dur_max_ns = win_dur_max_ns;
    for (int i = 0; i < kNumBuckets; ++i) s.win_hist[i] = win_hist[i];
    for (int i = 0; i <= kMaxHint; ++i) {
        s.win_hint_n[i] = win_hint_n[i];
        s.win_hint_dur_sum_ns[i] = win_hint_dur_sum_ns[i];
        s.win_hint_dur_min_ns[i] = win_hint_dur_min_ns[i];
        s.win_hint_dur_max_ns[i] = win_hint_dur_max_ns[i];
    }
    s.wake_delay_sum_ns = wake_delay_sum_ns;
    s.wake_delay_max_ns = wake_delay_max_ns;
    s.wake_delay_count = wake_delay_count;
    for (int i = 0; i < kNumPredictKinds; ++i) {
        s.predict_ewma_ns[i] = predict_ewma_ns[i];
        s.predict_samples[i] = predict_samples[i];
        s.predict_caught[i] = predict_caught[i];
        s.predict_overshoot[i] = predict_overshoot[i];
        s.predict_mispredict[i] = predict_mispredict[i];
    }
    s.wall_s = wall_seconds();
    return s;
}

/// Accumulate one completed guarded wait.  dur_ns is the whole wait; spin_queries is the count of spin-phase driver
/// queries; sleep_checks is the count of sleep-phase checks (0 when the wait never left the spin phase).  kind tags
/// the drain: the window-terminal waits (WaitKind::kWindowTerminal) accumulate alongside the global ones so the long
/// window drains can be read apart from the rest; everything else stays generic.
inline void record(int64_t dur_ns, int64_t spin_queries, int64_t sleep_checks,
                   WaitKind kind = WaitKind::kGeneric) {
    using namespace detail;
    if (++waits_seen <= kWarmup) return;   // drop the opening waits
    ++recorded;
    if (sleep_checks > 0) {
        ++sleep_phase;
        sleep_checks_sum += sleep_checks;
    } else {
        ++spin_only;
    }
    spin_queries_sum += spin_queries;
    dur_sum_ns += dur_ns;
    if (dur_min_ns < 0 || dur_ns < dur_min_ns) dur_min_ns = dur_ns;
    if (dur_ns > dur_max_ns) dur_max_ns = dur_ns;

    // Adapt the shared spin budget ("don't spin until the budget is no longer impossible", shrink-only). record()
    // only runs when stats are on, so this is the observation path for the tuner. A wait that crossed into the yield
    // phase (sleep_checks > 0) was delayed past the budget: spinning could not have caught that drain, so step the
    // budget down toward the wake-sliver floor, one step at a time. Never below the floor (the wake sliver stays),
    // never above the starting default. A spin-only wait (the drain finished within the budget) leaves it alone.
    if (dur_ns > spin_budget_drain_ns) spin_budget_drain_ns = dur_ns;
    if (sleep_checks > 0) {
        int64_t cur = spin_budget.load(std::memory_order_relaxed);
        int64_t next = cur - kSpinBudgetStep;
        if (next < kSpinBudgetFloor) next = kSpinBudgetFloor;
        if (next < cur) spin_budget.store(next, std::memory_order_relaxed);
    }

    const int64_t us = dur_ns / 1000;
    int b = 0;
    while (b < kNumBuckets - 1 && us >= kBuckets[b]) ++b;
    ++hist[b];

    if (kind == WaitKind::kWindowTerminal) {
        ++win_recorded;
        win_dur_sum_ns += dur_ns;
        if (win_dur_min_ns < 0 || dur_ns < win_dur_min_ns) win_dur_min_ns = dur_ns;
        if (dur_ns > win_dur_max_ns) win_dur_max_ns = dur_ns;
        ++win_hist[b];
        // Bucket this drain by hint0 (the window's token/row count) so the dump can show whether drain time tracks
        // the window size.  A drain with no hint set (win_hint0 < 0) or a size past the table lands in bucket
        // kMaxHint.  Consume the hints here so a later drain without a fresh set cannot reuse them.
        const int hidx = (win_hint0 < 0 || win_hint0 >= kMaxHint) ? kMaxHint : static_cast<int>(win_hint0);
        ++win_hint_n[hidx];
        win_hint_dur_sum_ns[hidx] += dur_ns;
        if (win_hint_n[hidx] == 1) {
            win_hint_dur_min_ns[hidx] = dur_ns;
            win_hint_dur_max_ns[hidx] = dur_ns;
        } else {
            if (dur_ns < win_hint_dur_min_ns[hidx]) win_hint_dur_min_ns[hidx] = dur_ns;
            if (dur_ns > win_hint_dur_max_ns[hidx]) win_hint_dur_max_ns[hidx] = dur_ns;
        }
        win_hint0 = -1;
        win_hint1 = -1;
        if (win_recorded % kDumpEvery == 0) {
            const double win_mean_us = static_cast<double>(win_dur_sum_ns) / static_cast<double>(win_recorded) / 1e3;
            log::info("basalt wait-stats-window",
                      "wall=%lld win_recorded=%lld dur_us mean=%.1f min=%.1f max=%.1f "
                      "hist_us=[%lld,%lld,%lld,%lld,%lld,%lld]",
                      static_cast<long long>(wall_seconds()), static_cast<long long>(win_recorded), win_mean_us,
                      static_cast<double>(win_dur_min_ns) / 1e3, static_cast<double>(win_dur_max_ns) / 1e3,
                      static_cast<long long>(win_hist[0]), static_cast<long long>(win_hist[1]),
                      static_cast<long long>(win_hist[2]), static_cast<long long>(win_hist[3]),
                      static_cast<long long>(win_hist[4]), static_cast<long long>(win_hist[5]));
            std::string by_hint;
            for (int i = 0; i <= kMaxHint; ++i) {
                if (win_hint_n[i] == 0) continue;
                if (!by_hint.empty()) by_hint += ' ';
                by_hint += "h0=" + std::to_string(i)
                         + " n=" + std::to_string(static_cast<long long>(win_hint_n[i]))
                         + " mean_us=" + std::to_string(static_cast<double>(win_hint_dur_sum_ns[i]) / static_cast<double>(win_hint_n[i]) / 1e3)
                         + " min_us=" + std::to_string(static_cast<double>(win_hint_dur_min_ns[i]) / 1e3)
                         + " max_us=" + std::to_string(static_cast<double>(win_hint_dur_max_ns[i]) / 1e3);
                if (i < kMaxHint) {   // the predictor's per-size estimate for this bucket (bucket kMaxHint has none)
                    by_hint += " est_us=" + std::to_string(static_cast<double>(detail::predict_ewma_win_hint[i]) / 1e3);
                }
            }
            log::info("basalt wait-stats-hint", "wall=%lld %s",
                      static_cast<long long>(wall_seconds()), by_hint.c_str());
        }
    }

    if (recorded % kDumpEvery == 0) {
        const double mean_us = static_cast<double>(dur_sum_ns) / static_cast<double>(recorded) / 1e3;
        log::info("basalt wait-stats",
                  "wall=%lld recorded=%lld spin_only=%lld sleep=%lld dur_us mean=%.1f min=%.1f max=%.1f "
                  "spin_q=%.1f sleep_ck=%.1f hist_us=[%lld,%lld,%lld,%lld,%lld,%lld] "
                  "budget_ns=%lld budget_margin_ns=%lld wake_us mean=%.1f max=%.1f n=%lld",
                  static_cast<long long>(wall_seconds()), static_cast<long long>(recorded),
                  static_cast<long long>(spin_only), static_cast<long long>(sleep_phase), mean_us,
                  static_cast<double>(dur_min_ns) / 1e3, static_cast<double>(dur_max_ns) / 1e3,
                  static_cast<double>(spin_queries_sum) / static_cast<double>(recorded),
                  sleep_phase > 0 ? static_cast<double>(sleep_checks_sum) / static_cast<double>(sleep_phase) : 0.0,
                  static_cast<long long>(hist[0]), static_cast<long long>(hist[1]), static_cast<long long>(hist[2]),
                  static_cast<long long>(hist[3]), static_cast<long long>(hist[4]), static_cast<long long>(hist[5]),
                  static_cast<long long>(detail::spin_budget.load(std::memory_order_relaxed)),
                  static_cast<long long>(spin_budget_drain_ns > detail::spin_budget.load(std::memory_order_relaxed)
                                               ? spin_budget_drain_ns - detail::spin_budget.load(std::memory_order_relaxed)
                                               : 0),
                  wake_delay_count > 0 ? static_cast<double>(wake_delay_sum_ns) / static_cast<double>(wake_delay_count) / 1e3 : 0.0,
                  static_cast<double>(wake_delay_max_ns) / 1e3,
                  static_cast<long long>(wake_delay_count));
        // The drain predictor's state, per kind (index 0 = kGeneric, 1 = kWindowTerminal): the running-mean estimate
        // (ewma_us), how many drains folded into it (samples), and how its predictive sleeps ended (caught /
        // overshoot / mispredict).  A healthy predictor holds ewma_us near the mean drain with overshoot and
        // mispredict both modest; an ewma_us that only climbs toward the max drain is the ratchet observe_overshoot
        // exists to correct.
        log::info("basalt wait-stats-predict",
                  "wall=%lld gen_ewma_us=%.1f gen_min_us=%.1f gen_samples=%lld gen_caught=%lld gen_overshoot=%lld gen_mispredict=%lld "
                  "win_ewma_us=%.1f win_min_us=%.1f win_samples=%lld win_caught=%lld win_overshoot=%lld win_mispredict=%lld "
                  "spin_us mean=%.1f max=%.1f n=%lld",
                  static_cast<long long>(wall_seconds()),
                  static_cast<double>(detail::predict_ewma_ns[0]) / 1e3,
                  static_cast<double>(detail::predict_min_ns[0]) / 1e3,
                  static_cast<long long>(detail::predict_samples[0]),
                  static_cast<long long>(detail::predict_caught[0]), static_cast<long long>(detail::predict_overshoot[0]),
                  static_cast<long long>(detail::predict_mispredict[0]),
                  static_cast<double>(detail::predict_ewma_ns[1]) / 1e3,
                  static_cast<double>(detail::predict_min_ns[1]) / 1e3,
                  static_cast<long long>(detail::predict_samples[1]),
                  static_cast<long long>(detail::predict_caught[1]), static_cast<long long>(detail::predict_overshoot[1]),
                  static_cast<long long>(detail::predict_mispredict[1]),
                  detail::predict_spin_count > 0
                      ? static_cast<double>(detail::predict_spin_sum_ns) / static_cast<double>(detail::predict_spin_count) / 1e3
                      : 0.0,
                  static_cast<double>(detail::predict_spin_max_ns) / 1e3,
                  static_cast<long long>(detail::predict_spin_count));
    }
}

}  // namespace basalt::core::wait_stats