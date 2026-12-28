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
// when --wait-stats is set.  Each owning thread accumulates and dumps its own waits (log lines never
// interleave, so several threads' lines stay readable).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"

namespace basalt::core::wait_stats {

/// Opt-in: --wait-stats, applied before any work starts.  Off costs the wait loop one bool check per wait.
inline bool enabled() {
    return basalt::core::diagnostics().wait_stats;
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

// --- predictive wait (v3, fully live): sleep through most of a drain, sliver the tail to catch its end ----------
//
// The spin budget above only decides WHEN a wait stops spinning; it does not know when the drain will end, so the
// sleep phase below it wakes every kSleepPhaseUs and re-checks - hundreds of wakes for a millisecond drain, each
// paying the platform's idle-exit cost (see note_wake_delay).  The predictive wait uses the drain's own recent
// history to sleep past most of it: fixed-size rings of the last kPredictRingN true drain durations (per kind, and
// per window size for window-terminal drains) and of the last wake costs ARE the estimator - there is no lifetime
// EWMA to absorb a regime shift, because a ring's quantiles, spread and mean are recomputed over its live contents
// on every wait.  The wake point is the drain ring's q_wake quantile minus the mean wake margin, and both
// quantiles are gradient-adapted from observed outcomes: an overshoot steps q_wake down (wake earlier), a catch
// nudges q_wake up and trims q_cap, a mispredict steps q_cap up (extend the catch window).  Because the catch cap
// is a live ring quantile that MISSES widen, a bad stretch stretches the window instead of collapsing it - the
// one-way mispredict lock a fixed-divisor cap suffers cannot form.  A variance regime guard (regime_skip) declines
// to predict while wake timing is no more precise than drain timing, and every wait the predictive path does not
// handle degrades to prompt slivers, never to a parked core.

/// The minimum number of observed drains of a kind before the wait predicts its duration.  Below it the estimate
/// is noise and the wait keeps sleeping in prompt slivers; at it, the predictive sleep takes over.
inline constexpr int64_t kPredictMinSamples = 4;

/// The estimator ring depth: fixed-size circular buffers of recent true drain durations (per kind, and per
/// window-size bucket for window-terminal drains) and of recent wake costs.  A ring is a window, not a decision
/// threshold: every quantile, spread and mean is computed over its live contents, so the estimator follows a
/// regime shift within one window and cannot absorb a level change the way a lifetime average does.
/// Depth is set by the catch cap's tail resolution: the cap reads the ring's q_cap ~ 0.995 quantile, and a ring
/// of depth N can only resolve that tail to ~1/N.  At N=32 the 0.995 quantile is effectively the single largest
/// sample (noise); N=512 resolves it to the ~3rd-largest, which is what holds the mispredict rate at <=1% across
/// drain distributions (validated in scratch/predictor_regime_sim.py: ring 256 under-resolves and runs ~1.3-1.5%,
/// ring 512 holds 0.8%).  The quantile read is an O(n) partial selection (ring_quantile), not a full sort, so the
/// deeper ring stays cheap on the hot path.
inline constexpr int kPredictRingN = 512;

/// The minimum samples in both rings before the variance regime check (regime_skip) is trusted: below it the
/// spreads are noise and the wait predicts rather than declines.
inline constexpr int64_t kRegimeMinN = 8;

/// The wake-quantile estimator: its starting point, its bounds, and its gradient.  The wake point is the drain
/// ring's q_wake quantile; an overshoot (the drain beat the wake) steps q_wake DOWN hard - wake earlier next
/// time - while a catch nudges it UP gently (the wake landed a touch early, so it may land a touch later).  The
/// bounds keep the wake inside the observed distribution at every gradient state.
inline constexpr double kWakeQuantileInit = 0.50;
inline constexpr double kWakeQuantileMin  = 0.05;
inline constexpr double kWakeQuantileMax  = 0.95;
inline constexpr double kWakeQuantileDown = 0.05;
inline constexpr double kWakeQuantileUp   = 0.01;

/// The cost-model wake quantile.  The predictive sleep trades two costs: waking too early makes fast drains
/// overshoot (noticed late - the tail this targets), waking too late burns the core spinning.  Minimizing
/// E[overshoot_latency] + lambda * E[caught_burn] over the drain ring has the closed-form optimum: wake at the
/// ring's lambda/(1+lambda) quantile - E[cost] is convex in the spin-start with the cap held fixed, so the
/// optimum is the quantile where F(S)(1+lambda) = lambda.  lambda=0.025 wakes at the ~1/41 quantile.  This
/// replaces the gradient-adapted q_wake as the wake target; the q_wake gradient is bypassed
/// (predict_q_wake is still seeded, adapted and snapshotted - for reversibility and comparison - but no longer
/// steers the wake).  The q_cap gradient (catch_spin_cap_ns) is unchanged.
///
/// 0.025, not 0.05: the burn:latency trade was shifted one more step toward latency on 2026-12-27 (the 0.1 ->
/// 0.05 move halved overshoot; this halves it again).  A faithful port of the shipped rule
/// (scratch/lambda_ship_sweep.py - closed-form unclamped quantile, censored dur/2 feed, exploration, clip) on a
/// live-calibrated workload (the 2026-12-27 slice's 24 window buckets, per-bucket means/mix) puts overshoot at
/// 2.3% vs 4.4% and win lat mean/p99 at 18/619us vs 34/1062us, catching 96.4% vs 94.3%.  The caught burn stays
/// below the main-spin anchor at every sim cell (gpu=1 hinted 5596 vs 6566us, bimodal 8823 vs 10051us), and the
/// wake-target trace is stable first-to-second half - no censored-feed self-reinforcement.  The earlier wake
/// lengthens the sliver-paced tail, whose core duty stays a fraction of wall (the tail sliver-paces with the
/// sleep phase's dispatch).
inline constexpr double kWakeCostLambda   = 0.025;
inline constexpr double kWakeCostQuantile = kWakeCostLambda / (1.0 + kWakeCostLambda);

/// The censored-overshoot feed divisor: an overshooting wait cannot observe the drain it beat (it landed during
/// the sleep), but it bounds the drain at its own detection time - feed the ring dur / kCensoredFeedDiv, the
/// uniform posterior mean of D | D < dur (see observe_overshoot).  2 is derived, not tuned: the overshoot rate
/// is flat across a broad divisor band - what matters is that the fast tail re-enters the ring, not where
/// inside it the censored mass sits.
inline constexpr int64_t kCensoredFeedDiv = 2;

/// The cap-quantile estimator: its starting point, its bounds, and its gradient.  The catch-spin cap is the
/// drain ring's q_cap quantile past the spin's own start.  The target is a hard coverage floor, not a free
/// gradient: q_cap is pinned near 1 so the cap covers ~the slowest drains in the ring, holding the mispredict
/// rate (the drain outran the cap) at <=1% across distributions.  A mispredict steps q_cap UP toward the max,
/// a catch trims it back toward the floor - inside the [0.995, 0.999] band the gradient only wobbles the cap,
/// the floor is what guarantees coverage.  This is the lock-breaker: under the old fixed-divisor cap a bad
/// streak shrank the window toward ~0, no drain could be caught, and the streak could never reset; flooring
/// q_cap near 1 keeps the window wide enough that later drains get caught again.
inline constexpr double kCapQuantileInit = 0.995;
inline constexpr double kCapQuantileMin  = 0.995;  // floor: the cap never covers less than the ~0.995 quantile
inline constexpr double kCapQuantileMax  = 0.999;
inline constexpr double kCapQuantileUp   = 0.03;
inline constexpr double kCapQuantileDown = 0.01;

/// How far past the reference ring's median a drain may run before observe_drain treats it as a stall, not a
/// drain (see observe_drain).  A drain wildly longer than the ring's median is a stalled wait - the stream wedged,
/// a watchdog fired - and folding its wall time in drags the ring's quantiles, and every wake target built on
/// them, toward the stall.  Clip such a sample to this many times the median so one stalled wait cannot move the
/// estimator arbitrarily, while a genuine drain a few times its usual length is not clipped and still adapts.
/// Generous enough that ordinary drain-to-drain growth is never mistaken for a stall.
inline constexpr int64_t kPredictOutlierDiv = 8;

namespace detail {

inline thread_local int64_t waits_seen = 0;       // every completed guarded wait, warmup included
inline thread_local int64_t recorded = 0;         // waits counted after the warmup drop
inline thread_local int64_t waits_observed = 0;   // every completed guarded wait, ALWAYS on (the predictor's warmup gate)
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

/// The outcome-counter bucket a wait of this kind belongs to: the window-size bucket its hint names, or -1 when
/// the kind is not window-terminal or no usable hint is set (see the predict_*_win_hint counters below).
inline int outcome_hint_bucket(WaitKind kind) {
    return kind == WaitKind::kWindowTerminal ? win_hint_index() : -1;
}

inline int64_t wall_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// Shrink-only spin-budget tuner state (see kSpinBudgetDefault). One shared, process-wide value: a plain atomic int64
// with relaxed ordering - the tuner runs only on the stats-on observation path, off the hot wait loop, and a
// slightly stale budget between threads only shifts the spin/sleep boundary by one step.
inline std::atomic<int64_t> spin_budget{kSpinBudgetDefault};
inline thread_local int64_t spin_budget_drain_ns{0};    // longest observed drain of this thread's waits (margin report)

// Wake-delay monitor state (see note_wake_delay): the sleep-phase check intervals, accumulated thread-local.  The
// wake ring (below) is the v3 predictor's view of the same measurements - its mean is the wake margin.
inline thread_local int64_t wake_delay_sum_ns = 0;
inline thread_local int64_t wake_delay_max_ns = 0;
inline thread_local int64_t wake_delay_count = 0;

// --- the v3 estimator rings ------------------------------------------------------------------------
//
// Fixed-size circular buffers, thread-local like the rest of the predictor state (concurrent waiters adapt
// independently).  A push overwrites the oldest sample once the buffer is full; the live contents are the first
// min(count, kPredictRingN) slots (values occupy slots [0, count) until the buffer wraps, after which every slot
// is a live sample).  No allocation: every statistic is computed over a stack copy.

struct PredictRing {
    int64_t vals[kPredictRingN] = {};
    int64_t head = 0;    // next write slot
    int64_t count = 0;   // samples pushed so far, saturating at kPredictRingN
};

/// How many drain kinds there are (index 0 = kGeneric, 1 = kWindowTerminal): the ring/quantile/counter arrays are
/// sized by it.
inline constexpr int kNumPredictKinds = static_cast<int>(WaitKind::kWindowTerminal) + 1;

/// True drain durations: the global ring per kind, plus one ring per window-size bucket for window-terminal
/// drains (a window drain scales with its row count, so one ring across all sizes is a compromise: it wakes a
/// large window far too early and a small window not early enough).  A drain with no usable hint feeds only the
/// global ring.  Indexed by static_cast<int>(WaitKind) / hint0 in [0, kMaxHint); always on, like the predictor.
inline thread_local PredictRing drain_ring[kNumPredictKinds];
inline thread_local PredictRing drain_ring_win_hint[kMaxHint];
/// Recent wake costs (the predictive sleep's measured idle-exit cost, see note_wake_delay): one ring, its mean is
/// the wake margin and its spread is one side of the regime check.
inline thread_local PredictRing wake_ring;

/// How many drains each kind / window size has folded into its ring (the predictor's readiness gate, as in
/// kPredictMinSamples).  Indexed like the rings above.
inline thread_local int64_t predict_samples[kNumPredictKinds] = {};
inline thread_local int64_t predict_samples_win_hint[kMaxHint] = {};

/// The gradient-adapted quantiles, per kind (see kWakeQuantile* / kCapQuantile*).  Seeded lazily on the kind's
/// first predictor interaction (a thread_local array cannot carry kind-dependent starting values without a
/// dynamic-initialization guard on the hot path).
inline thread_local bool predict_q_seeded[kNumPredictKinds] = {};
inline thread_local double predict_q_wake[kNumPredictKinds] = {};
inline thread_local double predict_q_cap[kNumPredictKinds] = {};

inline void ensure_predict_quantiles(int k) {
    if (!predict_q_seeded[k]) {
        predict_q_seeded[k] = true;
        predict_q_wake[k] = kWakeQuantileInit;
        predict_q_cap[k] = kCapQuantileInit;
    }
}

inline void ring_push(PredictRing& r, int64_t val) {
    r.vals[r.head] = val;
    r.head = (r.head + 1 == kPredictRingN) ? 0 : r.head + 1;
    if (r.count < kPredictRingN) ++r.count;
}

/// Linear-interpolation quantile of a non-empty sorted slice (the validated sim's quantile(), faithfully).
inline double quantile_sorted(const int64_t* sorted_vals, int64_t n, double q) {
    if (n <= 0) return 0.0;
    if (n == 1) return static_cast<double>(sorted_vals[0]);
    const double pos = q * static_cast<double>(n - 1);
    const int64_t lo = static_cast<int64_t>(std::floor(pos));
    const int64_t hi = (lo + 1 < n) ? lo + 1 : n - 1;
    const double frac = pos - static_cast<double>(lo);
    return static_cast<double>(sorted_vals[lo]) * (1.0 - frac)
         + static_cast<double>(sorted_vals[hi]) * frac;
}

/// The ring's q quantile, matching quantile_sorted's linear-interpolation result exactly but in O(n) instead of
/// O(n log n): nth_element places the lower order statistic, and the adjacent upper one is the minimum of the
/// upper part (everything past `lo` is >= sorted[lo], so its smallest is the next order statistic).  A stack copy
/// keeps the hot path allocation-free; the deep ring (kPredictRingN=512) makes the full sort it replaces costly.
inline double ring_quantile(const PredictRing& r, double q) {
    const int64_t n = r.count;
    if (n <= 0) return 0.0;
    if (n == 1) return static_cast<double>(r.vals[0]);
    int64_t sorted[kPredictRingN];
    for (int64_t i = 0; i < n; ++i) sorted[i] = r.vals[i];
    const double pos = q * static_cast<double>(n - 1);
    const int64_t lo = static_cast<int64_t>(std::floor(pos));
    const int64_t hi = (lo + 1 < n) ? lo + 1 : n - 1;
    const double frac = pos - static_cast<double>(lo);
    std::nth_element(sorted, sorted + lo, sorted + n);
    const double lo_val = static_cast<double>(sorted[lo]);
    if (hi == lo || frac == 0.0) return lo_val;
    int64_t hi_val = sorted[lo + 1];
    for (int64_t i = lo + 2; i < n; ++i) if (sorted[i] < hi_val) hi_val = sorted[i];
    return lo_val * (1.0 - frac) + static_cast<double>(hi_val) * frac;
}

inline double ring_mean(const PredictRing& r) {
    const int64_t n = r.count;
    if (n <= 0) return 0.0;
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) sum += static_cast<double>(r.vals[i]);
    return sum / static_cast<double>(n);
}

/// The population standard deviation of the ring's live contents (the regime check's spread measure).
inline double ring_pstdev(const PredictRing& r) {
    const int64_t n = r.count;
    if (n <= 0) return 0.0;
    const double mean = ring_mean(r);
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(r.vals[i]) - mean;
        acc += d * d;
    }
    return std::sqrt(acc / static_cast<double>(n));
}

/// The drain ring a prediction is read against: the window-size bucket once it holds kPredictMinSamples drains,
/// else the kind's global ring.
inline const PredictRing& ref_drain_ring(WaitKind kind) {
    if (kind == WaitKind::kWindowTerminal) {
        const int h = win_hint_index();
        if (h >= 0 && predict_samples_win_hint[h] >= kPredictMinSamples) return drain_ring_win_hint[h];
    }
    return drain_ring[static_cast<int>(kind)];
}

// Predictive-wait outcome counters (see note_predict_caught / note_predict_mispredict / observe_overshoot): how each
// kind's predictive sleeps ended - caught (the tail met the drain), overshot (the wake landed after a faster
// drain), mispredicted (the tail expired short).  They monitor the predictor; the gradient state they sit beside
// (predict_q_wake / predict_q_cap) is what they adapt.  Indexed like predict_samples.
inline thread_local int64_t predict_caught[kNumPredictKinds] = {};
inline thread_local int64_t predict_overshoot[kNumPredictKinds] = {};
inline thread_local int64_t predict_mispredict[kNumPredictKinds] = {};
// The same outcomes split by window-size class: a window-terminal wait counts into the bucket its hint names
// (outcome_hint_bucket), so the hint dump can tell whether misses concentrate in one row-count class or spread
// across all of them.  A window wait with no usable hint (none set, or past the table) counts nowhere here -
// the per-kind totals above still carry it.  Generic waits never split.
inline thread_local int64_t predict_caught_win_hint[kMaxHint] = {};
inline thread_local int64_t predict_overshoot_win_hint[kMaxHint] = {};
inline thread_local int64_t predict_mispredict_win_hint[kMaxHint] = {};
// Late wakes: the predictive sleep returned materially past its intended point, so the wait's first probe is not
// evidence about the drain - it may have landed during the late wake.  Counted only: no gradient step (the
// wake-margin monitor is the side that adapts to wake lateness) and no ring feed (a late wake's wait duration is
// inflated by the lateness, so the wait loop excludes it - see sync_yield.hpp).  Split by window-size class like
// the overshoot/mispredict counters above.
inline thread_local int64_t predict_latewake[kNumPredictKinds] = {};
inline thread_local int64_t predict_latewake_win_hint[kMaxHint] = {};
// Catch-spin burn: how long the predictive wait spun after waking before the drain landed (or the cap expired).
// Accumulated across kinds - it measures the core time the wake-before-the-drain strategy spends spinning.
inline thread_local int64_t predict_spin_sum_ns = 0;
inline thread_local int64_t predict_spin_max_ns = 0;
inline thread_local int64_t predict_spin_count = 0;

}  // namespace detail

/// Stash the two predictor values for the window about to be drained (hint0 = its token/row count, hint1 = e.g.
/// context length).  The call sites set this right before the terminal drain; record() consumes it for that drain
/// (kWindowTerminal) and resets it, so the core never has to know what the hints mean.  Two thread-local stores,
/// set unconditionally: the per-size drain predictor (observe_drain / ref_drain_ring) reads them on every
/// window-terminal wait whether or not the collector is on, so gating the set on enabled() would starve the
/// always-on predictor of its window size whenever the collector was off.
inline void set_window_hints(int64_t hint0, int64_t hint1) {
    detail::win_hint0 = hint0;
    detail::win_hint1 = hint1;
}

/// Clear the window-hint handoff without consuming it.  record() resets the hints after it buckets a window drain,
/// but record() only runs when the collector is on; with the collector off - or during the warmup drop, when
/// record() returns early - the hints a call site set would persist, and the NEXT window-terminal wait (one that
/// set no hint of its own, e.g. a stage-1 drain) would inherit them and be bucketed / predicted against the wrong
/// window size.  The wait loop clears them after every window-terminal drain regardless of the collector
/// (sync_yield.hpp), so a hint never leaks into a drain that did not set it.
inline void clear_window_hints() {
    detail::win_hint0 = -1;
    detail::win_hint1 = -1;
}

/// The shared spin budget (ns): how long a guarded wait spins before it yields its core. Shrink-only from
/// kSpinBudgetDefault down to the kSpinBudgetFloor wake sliver; read by every spin-then-sleep wait to choose its
/// yield threshold instead of a fixed constant.
inline int64_t spin_budget_ns() {
    return detail::spin_budget.load(std::memory_order_relaxed);
}

/// Note one sleep's wake overrun: the wall time the sleep actually took past the point it aimed to wake at.  The
/// predictive sleep feeds this with its own idle-exit cost - the excess of an actual wake over the target it slept
/// to - so the margin tracks the deep C-state exit latency (~1 ms on this class of machine) that a long predictive
/// sleep really pays.  The 5us phase slivers are too short to enter a deep C-state and no longer feed it: folded in
/// they would dilute the margin toward zero and leave the predictive wake late.  Monitored so the spin-budget floor
/// can be judged per machine: C-state exit latencies and CPU wakeup speed vary, and a floor tuned on one box may be
/// wrong on another.  Always on, like the rest of the predictor (not stats-gated); the value is clamped at zero
/// and pushed into the wake ring, whose mean is the wake margin (wake_margin_ns) and whose spread is one side of
/// the regime check (regime_skip).
inline void note_wake_delay(int64_t delay_ns) {
    if (delay_ns < 0) delay_ns = 0;
    detail::wake_delay_sum_ns += delay_ns;
    detail::wake_delay_count += 1;
    if (delay_ns > detail::wake_delay_max_ns) detail::wake_delay_max_ns = delay_ns;
    detail::ring_push(detail::wake_ring, delay_ns);
}

/// The wake-side margin: the MEAN idle-exit cost over the wake ring's recent samples (was: an all-time lifetime
/// sum / count).  The predictive sleep subtracts it from its target so the wake - the sleep's duration plus this
/// idle-exit cost - lands at the intended point rather than late, and a first-probe success is a genuine fast
/// drain rather than a wake artifact.  This is the adaptive "both sides" wake side: a machine with slow wakes
/// gets a larger margin, so its predictive sleep still finishes on time, and a machine whose wake cost shifts
/// follows it within one ring window instead of being diluted by a lifetime average.
inline int64_t wake_margin_ns() {
    if (detail::wake_ring.count <= 0) return 0;
    return static_cast<int64_t>(detail::ring_mean(detail::wake_ring));
}

/// Note one completed guarded wait for the predictor's warmup gate.  Always on, unlike record() (which is
/// collector-gated): the predictor trains whether or not the collector is set, so its warmup cannot hang off the
/// collector's waits_seen.  The wait loop calls this once per completed wait.
inline void note_wait_observed() { ++detail::waits_observed; }

/// Whether the predictor's warmup has passed: enough completed waits that the opening ones - first touches and
/// pipeline fill, the same warmup record() drops - are no longer being folded into the drain rings.  Seeding the
/// estimate on a pipeline-fill duration pins it wrong for the kind's first kPredictMinSamples wakes.
inline bool predictor_past_warmup() { return detail::waits_observed > kWarmup; }

/// The drain-side estimator.  observe_drain folds one observed drain duration into the kind's ring (and, for a
/// window-terminal drain with a usable hint, its window-size bucket's ring); the caller gates it, feeding only
/// waits that actually slept, so a wait that finished inside the spin phase (bounded by the spin budget, silent
/// about a long drain's duration) does not skew the estimate.  predictor_ready says whether a kind has seen
/// kPredictMinSamples drains.  Always on - the predictor IS the adaptive wait, not the opt-in collector.
inline void observe_drain(int64_t dur_ns, WaitKind kind) {
    const int k = static_cast<int>(kind);
    // Outlier guard, adapted to the ring (kPredictOutlierDiv): a drain wildly longer than the ring's median is a
    // stalled wait, not a drain duration.  Clip it to a generous multiple of the median so one stall cannot drag
    // the ring - and every wake target built on it - arbitrarily.  The reference is the ring this drain actually
    // folds into: its window-size bucket for a window drain (the global ring mixes window sizes, so clipping a
    // legitimately large window against it would under-state it), else the global ring.  A ring holding fewer
    // than two samples has no distribution to compare against yet - the opening waits seed unclipped, exactly
    // as the old guard left an unseeded estimate alone.
    const int h = (kind == WaitKind::kWindowTerminal) ? detail::win_hint_index() : -1;
    const detail::PredictRing* ref = nullptr;
    if (h >= 0 && detail::drain_ring_win_hint[h].count >= 2) ref = &detail::drain_ring_win_hint[h];
    else if (detail::drain_ring[k].count >= 2) ref = &detail::drain_ring[k];
    if (ref != nullptr) {
        const double med_ns = detail::ring_quantile(*ref, 0.5);
        if (med_ns > 0.0 && static_cast<double>(dur_ns) > med_ns * static_cast<double>(kPredictOutlierDiv)) {
            dur_ns = static_cast<int64_t>(med_ns * static_cast<double>(kPredictOutlierDiv));
        }
    }
    detail::ring_push(detail::drain_ring[k], dur_ns);
    ++detail::predict_samples[k];
    // A window-terminal drain also folds into its window-size bucket, so ref_drain_ring can wake a wait against
    // the duration its own window size actually takes.  The hint is still set here - record() consumes it after
    // this call - and a drain with no usable hint feeds only the global ring.
    if (kind == WaitKind::kWindowTerminal && h >= 0) {
        detail::ring_push(detail::drain_ring_win_hint[h], dur_ns);
        ++detail::predict_samples_win_hint[h];
    }
}

/// The predictive sleep overshot: the drain finished before the wake, so the true drain was SHORTER than the
/// wake target.  The overshooting drain's true duration is unobservable - it landed during the sleep, and the
/// wait's own duration is the wake, not the drain - but the wait still BOUNDS it: the true drain was shorter
/// than dur_ns, the detection time the caller measured.  Dropping the sample (the old call-site behavior, the
/// validated regime sim shares) truncates the ring's fast tail - every drain that beat the wake is missing -
/// and the ring's fixed kWakeCostQuantile read then sits above the true fast quantile: the wake fires late,
/// more drains land before it, and the overshoot feeds itself.  So feed the censored estimate
/// dur_ns / kCensoredFeedDiv - the uniform posterior mean of D | D < dur_ns.  A censored value sits near half
/// the wake - the ring's kWakeCostQuantile read, itself at or below the ring's median - so the outlier clip
/// almost never binds it; a pathological wake delay can push it past, and the clip then does its job.
/// q_wake still steps down hard: the gradient is vestigial (the wake target reads the fixed quantile, not
/// q_wake) but kept for reversibility.  The outcome is counted even when the kind has no ring yet - the
/// gradient and the censored sample seed on first interaction either way.
inline void observe_overshoot(WaitKind kind, int64_t dur_ns) {
    const int k = static_cast<int>(kind);
    ++detail::predict_overshoot[k];
    const int h = detail::outcome_hint_bucket(kind);
    if (h >= 0) ++detail::predict_overshoot_win_hint[h];
    detail::ensure_predict_quantiles(k);
    detail::predict_q_wake[k] = std::max(kWakeQuantileMin, detail::predict_q_wake[k] - kWakeQuantileDown);
    observe_drain(dur_ns / kCensoredFeedDiv, kind);
}

inline bool predictor_ready(WaitKind kind) {
    return detail::predict_samples[static_cast<int>(kind)] >= kPredictMinSamples;
}

/// The predictive sleep's wake target: the reference drain ring's cost-model quantile (see kWakeCostQuantile).
/// The reference ring is the window-size bucket once it holds enough drains, else the kind's global ring.  The
/// wake margin (wake_margin_ns) is subtracted by the caller, so the sleep - which the kernel holds for its
/// duration PLUS the core's idle-exit cost - returns at the intended point rather than late.  The quantile is
/// the fixed burn:latency optimum lambda/(1+lambda), not the gradient-adapted q_wake (bypassed - see
/// kWakeCostQuantile); ensure_predict_quantiles still runs so the q_cap gradient and the monitoring snapshot
/// stay seeded.
inline int64_t predict_wake_target_ns(WaitKind kind) {
    const int k = static_cast<int>(kind);
    detail::ensure_predict_quantiles(k);
    const double target_ns = detail::ring_quantile(detail::ref_drain_ring(kind), kWakeCostQuantile);
    return target_ns > 0.0 ? static_cast<int64_t>(std::llround(target_ns)) : 0;
}

/// Note one predictive catch-spin's burn: how long the wait spun after waking before the drain landed (or the cap
/// expired).  Purely for monitoring - it never feeds the predictor or changes a wait.
inline void note_predict_spin(int64_t spin_ns) {
    if (spin_ns < 0) spin_ns = 0;
    detail::predict_spin_sum_ns += spin_ns;
    detail::predict_spin_count += 1;
    if (spin_ns > detail::predict_spin_max_ns) detail::predict_spin_max_ns = spin_ns;
}

/// Note a predictive sleep's outcome and adapt the gradient (the validated sim's _adapt_q / _adapt_qcap):
/// Caught means the spin tail met the drain - nudge q_wake up (the wake landed a touch early, so it may land a
/// touch later) and trim q_cap back; Mispredicted means the tail expired short - step q_cap up, widening the
/// window that missed.  Overshoot is counted, gradient-stepped and censored-fed inside observe_overshoot.
inline void note_predict_caught(WaitKind kind) {
    const int k = static_cast<int>(kind);
    ++detail::predict_caught[k];
    const int h = detail::outcome_hint_bucket(kind);
    if (h >= 0) ++detail::predict_caught_win_hint[h];
    detail::ensure_predict_quantiles(k);
    detail::predict_q_wake[k] = std::min(kWakeQuantileMax, detail::predict_q_wake[k] + kWakeQuantileUp);
    detail::predict_q_cap[k] = std::max(kCapQuantileMin, detail::predict_q_cap[k] - kCapQuantileDown);
}
inline void note_predict_mispredict(WaitKind kind) {
    const int k = static_cast<int>(kind);
    ++detail::predict_mispredict[k];
    const int h = detail::outcome_hint_bucket(kind);
    if (h >= 0) ++detail::predict_mispredict_win_hint[h];
    detail::ensure_predict_quantiles(k);
    detail::predict_q_cap[k] = std::min(kCapQuantileMax, detail::predict_q_cap[k] + kCapQuantileUp);
}

/// Note one predictive sleep's late wake: the sleep returned materially past its intended point, so the wait's
/// first probe is not evidence about the drain.  Counted only - no gradient step (the wake-margin monitor is the
/// side that adapts to wake lateness) and no ring feed (the wait loop excludes late wakes from observe_drain: a
/// late wake's wait duration is inflated by the lateness, not a drain observation).
inline void note_predict_latewake(WaitKind kind) {
    const int k = static_cast<int>(kind);
    ++detail::predict_latewake[k];
    const int h = detail::outcome_hint_bucket(kind);
    if (h >= 0) ++detail::predict_latewake_win_hint[h];
}

// ==================== Exploration: unbiased win-drain sampling ====================
// The predictive path cannot measure a fast drain's true duration: an overshooting wait returns at the wake, so
// its drain lands during the sleep and observe_overshoot can only feed a censored estimate (dur/2, the uniform
// posterior mean of D | D < dur) - not the true duration.  A ring missing the fast tail puts its low quantile
// above the true fast drains, which keep overshooting and are never measured exactly - a self-reinforcing bias.
// Exploration breaks it with TRUE samples: every kExploreDiv-th window-terminal wait is measured by polling its
// true drain directly (sync_yield.hpp) and fed into the ring via observe_drain, so the ring sees the fast tail
// too and its low quantile tracks the real distribution.  The explored wait IS the measurement: it skips the
// predictive path and the gradient (it must not adapt the quantiles it is sampling) and is left out of the
// caught/overshoot/mispredict counts, which keep describing the predictive path alone.
// Rate: the ring's low quantile only tracks the true fast tail while exploration supplies enough below-wake samples
// (E x overshoot must clear ~q_wake, E = exploration share of ring feed).  1-in-16 (E~9%) left overshoot stuck near
// 40% with q_wake pinned at its floor; 1-in-4 (E~29%) reaches the ~17% gradient equilibrium.  Set from the measured
// win-overshoot re-bias (23% -> 40% at 1-in-16).
inline constexpr int kExploreDiv = 4;
inline thread_local int64_t explore_sample_counter = 0;

inline bool explore_sample() { return (++explore_sample_counter % kExploreDiv) == 0; }
// ==================== end exploration ====================

/// The live regime check (the validated sim's regime_skip): predict only while wake timing is MORE precise than
/// drain timing - when the wake costs spread as wide as or wider than the drain durations, the predictive sleep's
/// own wake jitter swamps the prediction and a sliver is the better wait.  Both spreads come from the live rings
/// (no fixed divisor): too few samples in either ring (< kRegimeMinN) and the check is not trusted - the wait
/// predicts rather than declines.  The caller (detail::predictive_sleep) turns a true into PredictResult::
/// RegimeSkip, which degrades to prompt slivers WITHOUT the mispredict adaptation - declining is not missing.
inline bool regime_skip(WaitKind kind) {
    if (detail::wake_ring.count < kRegimeMinN) return false;
    const detail::PredictRing& dr = detail::ref_drain_ring(kind);
    if (dr.count < kRegimeMinN) return false;
    return detail::ring_pstdev(detail::wake_ring) >= detail::ring_pstdev(dr);
}

/// The predictive wait's catch-spin cap: max(0, the reference drain ring's q_cap quantile - spin_offset_ns),
/// where spin_offset_ns is the time from the wait's start to the spin's start (see sync_yield.hpp's
/// detail::predictive_sleep).  The quantile is a point on the drain's timeline; the wait has already spent the
/// offset by the time the spin begins, so the cap is what is left of it - and a miss widens q_cap, stretching
/// the window instead of collapsing it (see kCapQuantile*).
inline int64_t catch_spin_cap_ns(WaitKind kind, int64_t spin_offset_ns) {
    const int k = static_cast<int>(kind);
    detail::ensure_predict_quantiles(k);
    const double cap_ns = detail::ring_quantile(detail::ref_drain_ring(kind), detail::predict_q_cap[k])
                          - static_cast<double>(spin_offset_ns);
    return cap_ns > 0.0 ? static_cast<int64_t>(std::llround(cap_ns)) : 0;
}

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
    int64_t wake_ring_n;
    // The v3 predictor's per-kind state (index 0 = kGeneric, 1 = kWindowTerminal), read against the kind's
    // GLOBAL drain ring (the per-window-bucket rings are dumped per hint by wait-stats-hint): how full the ring
    // is, its median, the wake target its q_wake quantile gives (0 until the kind has interacted with the
    // predictor), the live gradient state, and the outcome counters.
    int64_t predict_samples[detail::kNumPredictKinds];
    int64_t predict_ring_n[detail::kNumPredictKinds];
    int64_t predict_ring_median_ns[detail::kNumPredictKinds];
    int64_t predict_wake_target_ns[detail::kNumPredictKinds];
    double predict_q_wake[detail::kNumPredictKinds];
    double predict_q_cap[detail::kNumPredictKinds];
    int64_t predict_caught[detail::kNumPredictKinds], predict_overshoot[detail::kNumPredictKinds];
    int64_t predict_mispredict[detail::kNumPredictKinds];
    int64_t predict_latewake[detail::kNumPredictKinds];
    // The window-terminal outcomes split by row-count class (index 0..kMaxHint-1; the catch-all bucket has none).
    int64_t predict_caught_win_hint[kMaxHint], predict_overshoot_win_hint[kMaxHint];
    int64_t predict_mispredict_win_hint[kMaxHint];
    int64_t predict_latewake_win_hint[kMaxHint];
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
    s.wake_ring_n = wake_ring.count;
    for (int i = 0; i < kNumPredictKinds; ++i) {
        s.predict_samples[i] = predict_samples[i];
        s.predict_ring_n[i] = drain_ring[i].count;
        s.predict_ring_median_ns[i] = static_cast<int64_t>(std::llround(ring_quantile(drain_ring[i], 0.5)));
        s.predict_q_wake[i] = predict_q_wake[i];
        s.predict_q_cap[i] = predict_q_cap[i];
        s.predict_wake_target_ns[i] = predict_q_seeded[i]
            ? static_cast<int64_t>(std::llround(ring_quantile(drain_ring[i], kWakeCostQuantile)))
            : 0;
        s.predict_caught[i] = predict_caught[i];
        s.predict_overshoot[i] = predict_overshoot[i];
        s.predict_mispredict[i] = predict_mispredict[i];
        s.predict_latewake[i] = predict_latewake[i];
    }
    for (int i = 0; i < kMaxHint; ++i) {
        s.predict_caught_win_hint[i] = predict_caught_win_hint[i];
        s.predict_overshoot_win_hint[i] = predict_overshoot_win_hint[i];
        s.predict_mispredict_win_hint[i] = predict_mispredict_win_hint[i];
        s.predict_latewake_win_hint[i] = predict_latewake_win_hint[i];
    }
    s.wall_s = wall_seconds();
    return s;
}

// ==================== Ring dump (collector-gated, dump cadence) ====================
// The rings are the wait's inputs: the wake target reads one fixed quantile of the reference ring, the catch cap
// another.  The dump publishes each ring's live contents as a distribution - min/mean/max plus a fixed quantile
// grid - so a consumer can scan candidate wake quantiles (and the targets they would give) against the drain
// durations the predictor actually saw, per size class, instead of reading only the medians the summary lines
// carry.  The censored overshoot feeds (dur / kCensoredFeedDiv) and clipped outliers are part of what the
// predictor saw; the consumer reads the rings as-is.

/// The dump's quantile grid: dense at both ends - the fast tail the wake target's fixed read (kWakeCostQuantile)
/// sits in, and the slow tail the catch cap (q_cap) reads - coarser through the middle.  Fixed, so successive dump
/// lines compare; the consumer interpolates between grid points.
inline constexpr double kRingDumpQuants[] = {
    0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99, 0.995, 0.999,
};
inline constexpr int kRingDumpNQ = static_cast<int>(sizeof(kRingDumpQuants) / sizeof(kRingDumpQuants[0]));

/// One ring's dump summary in microseconds: min/mean/max and the kRingDumpQuants grid's quantiles.  Dump-path
/// only: one stack sort serves every grid read, and the reads go through quantile_sorted's linear interpolation,
/// so the values match the hot path's ring_quantile on the same samples.  An empty ring summarizes to zeros.
inline void ring_dump(const detail::PredictRing& r, double* q_us,
                      double& min_us, double& mean_us, double& max_us) {
    const int64_t n = r.count;
    if (n <= 0) {
        min_us = mean_us = max_us = 0.0;
        for (int i = 0; i < kRingDumpNQ; ++i) q_us[i] = 0.0;
        return;
    }
    int64_t sorted[kPredictRingN];
    for (int64_t i = 0; i < n; ++i) sorted[i] = r.vals[i];
    std::sort(sorted, sorted + n);
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) sum += static_cast<double>(sorted[i]);
    min_us = static_cast<double>(sorted[0]) / 1e3;
    mean_us = sum / static_cast<double>(n) / 1e3;
    max_us = static_cast<double>(sorted[n - 1]) / 1e3;
    for (int i = 0; i < kRingDumpNQ; ++i) q_us[i] = detail::quantile_sorted(sorted, n, kRingDumpQuants[i]) / 1e3;
}

/// Append one ring's dump summary to `out`, named: n, min/mean/max, then the grid's quantiles in us.
inline void append_ring_summary(std::string& out, const char* name, const detail::PredictRing& r) {
    double q[kRingDumpNQ];
    double mn = 0.0, mean = 0.0, mx = 0.0;
    ring_dump(r, q, mn, mean, mx);
    char head[160];
    std::snprintf(head, sizeof(head), "%s n=%lld min_us=%.1f mean_us=%.1f max_us=%.1f q=[",
                  name, static_cast<long long>(r.count), mn, mean, mx);
    if (!out.empty()) out += ' ';
    out += head;
    for (int i = 0; i < kRingDumpNQ; ++i) {
        if (i) out += ',';
        char v[32];
        std::snprintf(v, sizeof(v), "%.1f", q[i]);
        out += v;
    }
    out += ']';
}
// ==================== end ring dump ====================

/// Accumulate one completed guarded wait.  dur_ns is the whole wait; spin_queries is the count of spin-phase driver
/// queries; sleep_checks is the count of sleep-phase checks (0 when the wait never left the spin phase).  kind tags
/// the drain: the window-terminal waits (WaitKind::kWindowTerminal) accumulate alongside the global ones so the long
/// window drains can be read apart from the rest; everything else stays generic.  predictive_handled says the
/// predictive sleep caught or overshot this wait (the sleep phase, not the spin budget, decided its length); it only
/// gates the spin-budget tuner (see below), so a predictive catch is not mistaken for proof the spin budget is too
/// high.
inline void record(int64_t dur_ns, int64_t spin_queries, int64_t sleep_checks,
                   WaitKind kind = WaitKind::kGeneric, bool predictive_handled = false) {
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
    // phase (sleep_checks > 0) AND was not handled by the predictive sleep was delayed past the budget without the
    // predictor saving it: spinning could not have caught that drain, so step the budget down toward the
    // wake-sliver floor, one step at a time. A predictive catch/overshot wait (predictive_handled) is excluded - the
    // sleep phase, not the spin budget, decided its length, so shrinking on it is the circular ratchet where the
    // predictor's own successes drag the budget to the floor. Never below the floor (the wake sliver stays), never
    // above the starting default. A spin-only wait (the drain finished within the budget) leaves it alone.
    if (dur_ns > spin_budget_drain_ns) spin_budget_drain_ns = dur_ns;
    if (sleep_checks > 0 && !predictive_handled) {
        // Compare-exchange so two threads tuning concurrently cannot lose a step to a stale read (M4): reload on
        // failure and retry, so each thread's step is applied to a value another thread has not already changed.
        int64_t cur = spin_budget.load(std::memory_order_relaxed);
        while (true) {
            int64_t next = cur - kSpinBudgetStep;
            if (next < kSpinBudgetFloor) next = kSpinBudgetFloor;
            if (next >= cur) break;   // already at the floor: nothing to shrink
            if (spin_budget.compare_exchange_weak(cur, next, std::memory_order_relaxed)) break;
        }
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
                // The predictor's view of this bucket: its ring, plus its all-time predictive outcomes (ov =
                // overshoots, mp = mispredicts, lw = late wakes - the wake itself ran late, not a miss; the
                // catches stay in the per-kind totals).  A spike in one bucket with a quiet rest is a size-class
                // problem; spikes everywhere are a load problem.
                if (i < kMaxHint) {   // the catch-all bucket kMaxHint has neither ring nor split
                    by_hint += " ring_n=" + std::to_string(static_cast<long long>(drain_ring_win_hint[i].count))
                             + " ring_med_us=" + std::to_string(ring_quantile(drain_ring_win_hint[i], 0.5) / 1e3)
                             + " ov=" + std::to_string(static_cast<long long>(predict_overshoot_win_hint[i]))
                             + " mp=" + std::to_string(static_cast<long long>(predict_mispredict_win_hint[i]))
                             + " lw=" + std::to_string(static_cast<long long>(predict_latewake_win_hint[i]));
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
        // The predictor's state, per kind (index 0 = kGeneric, 1 = kWindowTerminal), read against the kind's
        // global drain ring: how full the ring is (ring_n), its median (ring_med_us - the ring IS the estimate, so
        // this is what the wakes are built from), the wake quantile (q_wake - the fixed cost-model optimum
        // lambda/(1+lambda), the same for both kinds; the gradient-adapted q_wake is bypassed), the catch-window
        // quantile (q_cap - still gradient-adapted, the lock-breaker), how many drains folded in (samples), and how
        // the predictive sleeps ended (caught / overshoot / late wake / mispredict - the late wake is the sleep
        // returning materially past its intended point, a wake-cost artifact rather than a drain miss).  A healthy
        // predictor holds ring_med_us near the mean drain with overshoot and mispredict both modest; a high
        // overshoot count means the wakes keep landing after fast drains, and q_cap pinned at its ceiling with a
        // high mispredict count means the drains keep outrunning the window - which stretches, never collapses
        // (the lock is gone).
        log::info("basalt wait-stats-predict",
                  "wall=%lld gen_ring_n=%lld gen_ring_med_us=%.1f gen_q_wake=%.3f gen_q_cap=%.3f "
                  "gen_samples=%lld gen_caught=%lld gen_overshoot=%lld gen_latewake=%lld gen_mispredict=%lld "
                  "win_ring_n=%lld win_ring_med_us=%.1f win_q_wake=%.3f win_q_cap=%.3f "
                  "win_samples=%lld win_caught=%lld win_overshoot=%lld win_latewake=%lld win_mispredict=%lld "
                  "spin_us mean=%.1f max=%.1f n=%lld",
                  static_cast<long long>(wall_seconds()),
                  static_cast<long long>(drain_ring[0].count),
                  ring_quantile(drain_ring[0], 0.5) / 1e3,
                  kWakeCostQuantile, predict_q_cap[0],
                  static_cast<long long>(predict_samples[0]),
                  static_cast<long long>(predict_caught[0]), static_cast<long long>(predict_overshoot[0]),
                  static_cast<long long>(predict_latewake[0]),
                  static_cast<long long>(predict_mispredict[0]),
                  static_cast<long long>(drain_ring[1].count),
                  ring_quantile(drain_ring[1], 0.5) / 1e3,
                  kWakeCostQuantile, predict_q_cap[1],
                  static_cast<long long>(predict_samples[1]),
                  static_cast<long long>(predict_caught[1]), static_cast<long long>(predict_overshoot[1]),
                  static_cast<long long>(predict_latewake[1]),
                  static_cast<long long>(predict_mispredict[1]),
                  predict_spin_count > 0
                      ? static_cast<double>(predict_spin_sum_ns) / static_cast<double>(predict_spin_count) / 1e3
                      : 0.0,
                  static_cast<double>(predict_spin_max_ns) / 1e3,
                  static_cast<long long>(predict_spin_count));
        // The rings as distributions, not just medians: each ring's live contents at the fixed grid, so the wake
        // targets' inputs read per size class and can be scanned against candidate wake quantiles.  Buckets whose
        // ring is empty are skipped; the wake ring rides along with the two drain rings (its mean is the wake
        // margin, its spread half the regime check).
        {
            std::string rings;
            append_ring_summary(rings, "gen", drain_ring[0]);
            append_ring_summary(rings, "win", drain_ring[1]);
            append_ring_summary(rings, "wake", wake_ring);
            char hname[8];
            for (int i = 0; i < kMaxHint; ++i) {
                if (drain_ring_win_hint[i].count == 0) continue;
                std::snprintf(hname, sizeof(hname), "h%d", i);
                append_ring_summary(rings, hname, drain_ring_win_hint[i]);
            }
            log::info("basalt wait-stats-rings", "wall=%lld %s",
                      static_cast<long long>(wall_seconds()), rings.c_str());
        }
    }
}

}  // namespace basalt::core::wait_stats
