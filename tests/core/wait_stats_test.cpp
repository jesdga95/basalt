// tests/core/wait_stats_test.cpp - the wait collector's accumulator (the warm-up drop, the spin/sleep split,
// duration min/max/sum and the microsecond histogram buckets, the window-terminal kind's isolation, the window-hint
// handoff, the shrink-only spin-budget tuner, the wake-delay monitor) AND the v3 fully-live predictive wait: the
// fixed-size estimator rings and their quantile wake targets, the gradient-adapted q_wake / q_cap, the variance
// regime guard, the live catch-spin cap, and the no-lock scenario (a burst of misses widens the catch window
// instead of collapsing it).  CPU only; record() and the predictor entry points are driven directly (the caller -
// sync_yield - is what gates on enabled(), the accumulator and the predictor themselves are always available).
#include "basalt/core/wait_stats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

static int g_fail = 0;
#define CHECK(c) \
    do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define CHECK_EQ(a, b)                                                              \
    do {                                                                           \
        long long _va = (long long)(a), _vb = (long long)(b);                      \
        if (_va != _vb) {                                                          \
            std::printf("FAIL %s:%d: %s == %s (%lld vs %lld)\n", __FILE__,        \
                        __LINE__, #a, #b, _va, _vb);                               \
            ++g_fail;                                                              \
        }                                                                          \
    } while (0)
// For the gradient-adapted quantiles (doubles): the assertions are on the gradient's direction and bounds, whose
// drift over a few hundred steps stays far below 1e-9.
#define CHECK_NEAR(a, b, eps)                                                       \
    do {                                                                           \
        double _va = (double)(a), _vb = (double)(b);                                \
        if (std::fabs(_va - _vb) > (double)(eps)) {                                 \
            std::printf("FAIL %s:%d: %s ~= %s (%.17g vs %.17g)\n", __FILE__,        \
                        __LINE__, #a, #b, _va, _vb);                                \
            ++g_fail;                                                              \
        }                                                                          \
    } while (0)

namespace ws = basalt::core::wait_stats;

int main() {
    // A fresh process starts empty.
    ws::Snapshot s0 = ws::read();
    CHECK_EQ(s0.waits_seen, 0);
    CHECK_EQ(s0.recorded, 0);
    CHECK_EQ(s0.dur_max_ns, 0);
    CHECK_EQ(s0.dur_min_ns, -1);  // sentinel: nothing recorded yet
    // The predictor's gradient state is unseeded until a kind's first predictor interaction (lazy seeding).
    CHECK_NEAR(s0.predict_q_wake[0], 0.0, 1e-12);
    CHECK_NEAR(s0.predict_q_cap[0], 0.0, 1e-12);
    CHECK_EQ(s0.predict_wake_target_ns[0], 0);
    CHECK_EQ(s0.wake_ring_n, 0);
    // The spin budget starts at the shared default (== SpinWait::kYieldAfter): the most a wait will ever burn.
    CHECK_EQ(ws::spin_budget_ns(), ws::kSpinBudgetDefault);

    // Warm-up: the first kWarmup waits are seen but not recorded, and their durations never touch the stats.
    for (int i = 0; i < ws::kWarmup; ++i) ws::record(999000, 9, 9);
    ws::Snapshot s1 = ws::read();
    CHECK_EQ(s1.waits_seen, ws::kWarmup);
    CHECK_EQ(s1.recorded, 0);
    CHECK_EQ(s1.dur_max_ns, 0);   // the warm-up's 999us did NOT pollute the max
    CHECK_EQ(s1.dur_min_ns, -1);  // and did NOT set the min

    // Six recorded waits, one per histogram bucket, mixing spin-only and sleep-phase.
    ws::record(10000, 1, 0);   // 10us  -> bucket 0, spin-only
    ws::record(30000, 2, 0);   // 30us  -> bucket 1, spin-only
    ws::record(60000, 3, 4);   // 60us  -> bucket 2, sleep, 4 checks
    ws::record(150000, 1, 5);  // 150us -> bucket 3, sleep, 5 checks
    ws::record(300000, 2, 3);  // 300us -> bucket 4, sleep, 3 checks
    ws::record(600000, 1, 2);  // 600us -> bucket 5, sleep, 2 checks

    ws::Snapshot s = ws::read();
    CHECK_EQ(s.recorded, 6);
    CHECK_EQ(s.spin_only, 2);  // the two waits that never left the spin phase
    CHECK_EQ(s.sleep_phase, 4);
    CHECK_EQ(s.spin_queries_sum, 1 + 2 + 3 + 1 + 2 + 1);
    CHECK_EQ(s.sleep_checks_sum, 4 + 5 + 3 + 2);
    CHECK_EQ(s.dur_min_ns, 10000);
    CHECK_EQ(s.dur_max_ns, 600000);
    CHECK_EQ(s.dur_sum_ns, 10000 + 30000 + 60000 + 150000 + 300000 + 600000);
    // Each duration lands in its own bucket.  This is what caught the off-by-one: 30us used to fall in
    // bucket 0 because the loop tested the NEXT bound instead of the current one.
    CHECK_EQ(s.hist[0], 1);
    CHECK_EQ(s.hist[1], 1);
    CHECK_EQ(s.hist[2], 1);
    CHECK_EQ(s.hist[3], 1);
    CHECK_EQ(s.hist[4], 1);
    CHECK_EQ(s.hist[5], 1);

    // The window-terminal kind is isolated: the win_* accumulators track ONLY the kWindowTerminal waits, so the
    // long window drains can be read apart from the generic ones.  Three window waits, all in the last bucket.
    ws::record(1000000, 1, 2, ws::WaitKind::kWindowTerminal);   // 1000us
    ws::record(2000000, 1, 3, ws::WaitKind::kWindowTerminal);   // 2000us
    ws::record(5000000, 1, 4, ws::WaitKind::kWindowTerminal);   // 5000us
    ws::Snapshot w = ws::read();
    CHECK_EQ(w.win_recorded, 3);
    CHECK_EQ(w.win_dur_min_ns, 1000000);
    CHECK_EQ(w.win_dur_max_ns, 5000000);
    CHECK_EQ(w.win_dur_sum_ns, 1000000 + 2000000 + 5000000);
    CHECK_EQ(w.win_hist[0], 0);
    CHECK_EQ(w.win_hist[4], 0);
    CHECK_EQ(w.win_hist[5], 3);   // 1000/2000/5000us all land in the last bucket
    // ... and the two tracks stay independent: the global accumulators keep aggregating EVERY wait (the 3 window
    // waits join the 6 generic ones there), while the win_* fields above hold only the window-terminal waits.
    CHECK_EQ(w.recorded, 9);
    CHECK_EQ(w.spin_only, 2);
    CHECK_EQ(w.sleep_phase, 7);
    CHECK_EQ(w.dur_min_ns, 10000);
    CHECK_EQ(w.dur_max_ns, 5000000);
    CHECK_EQ(w.dur_sum_ns, 10000 + 30000 + 60000 + 150000 + 300000 + 600000 + 1000000 + 2000000 + 5000000);
    CHECK_EQ(w.hist[5], 4);   // the 6 generic waits' one + the 3 window waits'

    // Window-hint handoff: set_window_hints stashes two predictors that record() consumes for the kWindowTerminal
    // drain and buckets by hint0, so the dump can show drain time per window size.  The three window waits above
    // set no hints, so they all landed in the catch-all bucket kMaxHint.
    ws::set_window_hints(5, 1000);
    ws::record(3000000, 1, 1, ws::WaitKind::kWindowTerminal);   // hint0=5, 3000us
    ws::Snapshot h1 = ws::read();
    CHECK_EQ(h1.win_hint_n[5], 1);
    CHECK_EQ(h1.win_hint_dur_sum_ns[5], 3000000);
    CHECK_EQ(h1.win_hint_dur_min_ns[5], 3000000);
    CHECK_EQ(h1.win_hint_dur_max_ns[5], 3000000);
    CHECK_EQ(h1.win_hint_n[ws::kMaxHint], 3);   // the three hintless window waits above still sit in the catch-all

    // A second drain with the same hint0 accumulates into the same bucket; min/max track the range.  hint1 is
    // carried through but never bucketed (the core never interprets it).
    ws::set_window_hints(5, 2000);
    ws::record(1000000, 1, 1, ws::WaitKind::kWindowTerminal);   // hint0=5, 1000us
    ws::Snapshot h2 = ws::read();
    CHECK_EQ(h2.win_hint_n[5], 2);
    CHECK_EQ(h2.win_hint_dur_sum_ns[5], 3000000 + 1000000);
    CHECK_EQ(h2.win_hint_dur_min_ns[5], 1000000);
    CHECK_EQ(h2.win_hint_dur_max_ns[5], 3000000);

    // Hints are consumed by each window drain: a drain with no fresh set_window_hints lands in the catch-all
    // bucket kMaxHint, not in the previous drain's hint bucket.
    ws::record(2000000, 1, 1, ws::WaitKind::kWindowTerminal);   // no hints -> catch-all
    ws::Snapshot h3 = ws::read();
    CHECK_EQ(h3.win_hint_n[ws::kMaxHint], 4);   // the three above + this hintless one
    CHECK_EQ(h3.win_hint_n[5], 2);              // unchanged: the consumed hint did not leak into this drain

    // "Don't spin until the budget is no longer impossible" (shrink-only) tuner.  record() steps the shared budget
    // down toward the wake-sliver floor on every delayed wait (one that crossed into the sleep phase) and leaves it
    // alone on spin-only waits.  The delayed waits above already drove it down; assert the invariants: it sits in
    // [floor, default], that sequence pinned it at the floor, a 50ms delayed drain cannot raise it, and a spin-only
    // wait leaves it alone.
    const int64_t cap = ws::kSpinBudgetDefault;
    const int64_t floor = ws::kSpinBudgetFloor;
    CHECK(ws::spin_budget_ns() <= cap);                 // never above the starting default
    CHECK(ws::spin_budget_ns() >= floor);               // never below the wake-sliver floor
    CHECK_EQ(ws::spin_budget_ns(), floor);              // the delayed waits above drove it to the floor
    const int64_t before = ws::spin_budget_ns();
    // A huge delayed drain: shrink-only never raises the budget, so it stays pinned at the floor.
    ws::record(50000000, 1, 3);   // 50ms, sleep phase -> delayed
    CHECK(ws::spin_budget_ns() <= before);              // shrink-only: never above where it was
    CHECK_EQ(ws::spin_budget_ns(), floor);              // pinned at the floor, not the 50ms drain
    // A later short spin-only wait must not move it.
    ws::record(10000, 1, 0);
    CHECK_EQ(ws::spin_budget_ns(), floor);

    // Wake-delay monitor: note_wake_delay accumulates each sleep-phase check's excess over its requested interval -
    // the platform's timer slack plus idle-exit cost - clamped at zero, independent of the drain accumulators.
    ws::note_wake_delay(3000);
    ws::note_wake_delay(-500);    // clamped: a sleep cannot return early, but the monitor never records a negative
    ws::note_wake_delay(9000);
    ws::Snapshot wk = ws::read();
    CHECK_EQ(wk.wake_delay_count, 3);
    CHECK_EQ(wk.wake_delay_sum_ns, 3000 + 0 + 9000);
    CHECK_EQ(wk.wake_delay_max_ns, 9000);
    // The wake cost also lands in the predictor's wake ring: the v3 wake margin is the ring's MEAN over its recent
    // samples (not the monitor's all-time sum/count, not the max).  While the ring holds every sample the two agree.
    CHECK_EQ(wk.wake_ring_n, 3);
    CHECK_EQ(ws::wake_margin_ns(), 4000);
    ws::note_wake_delay(100000);
    CHECK_EQ(ws::wake_margin_ns(), 28000);   // (3000 + 0 + 9000 + 100000) / 4

    // --- v3 predictor: kGeneric (ring push + quantile wake target, gradient direction, clamps, outlier clip,
    // regime guard).  record() above never touched the predictor state (only observe_drain / observe_overshoot /
    // note_predict_* / note_wake_delay / regime_skip do), so kGeneric starts fresh here.  Index 0 = kGeneric,
    // 1 = kWindowTerminal.

    // A kind the predictor has never touched: empty ring, no samples, no outcomes, unseeded quantiles.
    {
        ws::Snapshot p0 = ws::read();
        CHECK_EQ(p0.predict_ring_n[0], 0);
        CHECK_EQ(p0.predict_samples[0], 0);
        CHECK_EQ(p0.predict_caught[0], 0);
        CHECK_EQ(p0.predict_overshoot[0], 0);
        CHECK_EQ(p0.predict_mispredict[0], 0);
        CHECK(!ws::predictor_ready(ws::WaitKind::kGeneric));
    }

    // Ring push + quantile wake target.  Four drains of 1..4 ms fill the ring; q_wake starts at 0.50, so the wake
    // target is the ring's median-ish point: pos = 0.50*(4-1) = 1.5 -> 2ms + 0.5*(3ms-2ms) = 2.5 ms.  (The ring IS
    // the estimate - there is no running mean to seed; readiness is the sample count.)
    ws::observe_drain(1000000, ws::WaitKind::kGeneric);
    CHECK_EQ(ws::read().predict_ring_n[0], 1);
    CHECK_EQ(ws::read().predict_samples[0], 1);
    CHECK(!ws::predictor_ready(ws::WaitKind::kGeneric));   // 1 < kPredictMinSamples (4)
    ws::observe_drain(2000000, ws::WaitKind::kGeneric);
    CHECK_EQ(ws::read().predict_ring_n[0], 2);
    ws::observe_drain(3000000, ws::WaitKind::kGeneric);
    CHECK_EQ(ws::read().predict_ring_n[0], 3);
    CHECK(!ws::predictor_ready(ws::WaitKind::kGeneric));   // 3 < 4
    ws::observe_drain(4000000, ws::WaitKind::kGeneric);
    CHECK(ws::predictor_ready(ws::WaitKind::kGeneric));    // 4 >= 4: the predictive sleep takes over
    CHECK_EQ(ws::read().predict_ring_n[0], 4);
    CHECK_EQ(ws::predict_wake_target_ns(ws::WaitKind::kGeneric), 2500000);
    {
        ws::Snapshot p = ws::read();
        CHECK_EQ(p.predict_ring_median_ns[0], 2500000);   // the ring's median: the estimate's anchor point
        CHECK_EQ(p.predict_wake_target_ns[0], 2500000);   // q_wake 0.50 over [1,2,3,4]ms
        CHECK_NEAR(p.predict_q_wake[0], ws::kWakeQuantileInit, 1e-12);   // seeded on first interaction
        CHECK_NEAR(p.predict_q_cap[0], ws::kCapQuantileInit, 1e-12);
    }

    // Gradient direction.  Overshoot (the drain beat the wake): q_wake steps DOWN hard (0.50 -> 0.45), the outcome
    // is counted, and the ring is NOT fed - the overshooting drain's true duration is unobservable in C++ (it
    // landed during the sleep), exactly as in the validated sim.
    ws::observe_overshoot(ws::WaitKind::kGeneric);
    CHECK_EQ(ws::read().predict_overshoot[0], 1);
    CHECK_EQ(ws::read().predict_ring_n[0], 4);            // ring untouched: an overshoot is not a sample
    CHECK_NEAR(ws::read().predict_q_wake[0], 0.45, 1e-9);
    // The wake target follows the gradient: q_wake 0.45 over [1,2,3,4]ms -> pos 1.35 -> 2ms + 0.35*(3-2)ms = 2.35 ms.
    CHECK_EQ(ws::predict_wake_target_ns(ws::WaitKind::kGeneric), 2350000);

    // Caught: the spin tail met the drain - nudge q_wake UP gently (0.45 -> 0.46) and trim q_cap (pinned at the
    // 0.995 floor: one Down step is wider than the [0.995, 0.999] band, so a catch at the floor stays there).
    ws::note_predict_caught(ws::WaitKind::kGeneric);
    CHECK_EQ(ws::read().predict_caught[0], 1);
    CHECK_NEAR(ws::read().predict_q_wake[0], 0.46, 1e-9);
    CHECK_NEAR(ws::read().predict_q_cap[0], 0.995, 1e-9);

    // Mispredicted: the drain outran the cap - step q_cap UP (0.995 -> 0.999, the ceiling): a miss WIDENS the
    // window that missed.
    ws::note_predict_mispredict(ws::WaitKind::kGeneric);
    CHECK_EQ(ws::read().predict_mispredict[0], 1);
    CHECK_NEAR(ws::read().predict_q_cap[0], 0.999, 1e-9);

    // Gradient bounds: q_wake floors at 0.05 and ceilings at 0.95; q_cap floors at 0.995 and ceilings at 0.999.
    for (int i = 0; i < 20; ++i) ws::observe_overshoot(ws::WaitKind::kGeneric);        // 0.46 - 1.0 -> 0.05
    CHECK_NEAR(ws::read().predict_q_wake[0], 0.05, 1e-9);
    for (int i = 0; i < 20; ++i) ws::note_predict_mispredict(ws::WaitKind::kGeneric);  // pinned at the 0.999 ceiling
    CHECK_NEAR(ws::read().predict_q_cap[0], 0.999, 1e-9);
    for (int i = 0; i < 200; ++i) ws::note_predict_caught(ws::WaitKind::kGeneric);     // q_wake -> 0.95, q_cap -> floor 0.995
    CHECK_NEAR(ws::read().predict_q_wake[0], 0.95, 1e-9);
    CHECK_NEAR(ws::read().predict_q_cap[0], 0.995, 1e-9);
    CHECK_EQ(ws::read().predict_caught[0], 201);
    CHECK_EQ(ws::read().predict_overshoot[0], 21);
    CHECK_EQ(ws::read().predict_mispredict[0], 21);

    // Outlier clip, adapted to the ring: a drain wildly longer than the ring's median is a stalled wait, not a
    // drain.  The ring holds [1,2,3,4]ms (median 2.5ms), so a 100ms drain is clipped to 8 * 2.5ms = 20ms before
    // insertion - one stall cannot drag the ring (and every wake target built on it) arbitrarily.  With q_wake at
    // 0.95 the target over [1,2,3,4,20]ms is pos 3.8 -> 4ms + 0.8*(20ms-4ms) = 16.8ms; unclipped it would be
    // 4ms + 0.8*(100ms-4ms) = 80.8ms - the clip is what keeps the two apart.
    ws::observe_drain(100000000, ws::WaitKind::kGeneric);
    CHECK_EQ(ws::read().predict_ring_n[0], 5);
    CHECK_EQ(ws::read().predict_ring_median_ns[0], 3000000);   // [1,2,3,4,20]ms: the clipped sample is in the ring
    CHECK_EQ(ws::predict_wake_target_ns(ws::WaitKind::kGeneric), 16800000);

    // Regime guard (regime_skip): predict only while wake timing is MORE precise than drain timing - decline when
    // the wake-cost ring's spread is as wide as or wider than the drain ring's.  Both rings need kRegimeMinN (8)
    // samples before the check is trusted.
    // (a) The wake ring is too young (4 samples): never skip, however wild the drains are.
    for (int i = 0; i < 8; ++i) ws::observe_drain(i % 2 ? 8000000 : 1000000, ws::WaitKind::kGeneric);
    CHECK(!ws::regime_skip(ws::WaitKind::kGeneric));
    // (b) Both rings trusted, but the drains are the wilder side (wake spread 1000ns flat vs drains 1/8ms): no skip.
    for (int i = 0; i < 8; ++i) ws::note_wake_delay(1000);
    CHECK(!ws::regime_skip(ws::WaitKind::kGeneric));
    // (c) The wake ring turns wild (10ms/1us alternating, 32 samples fill it) while the drains turn uniform
    // (32 x 5ms): wake jitter now swamps the prediction -> skip.  (The wake spread must exceed the drain ring's
    // own - at depth 512 the ring keeps the wild 1/8ms drains from (a), so the wake side has to be wilder.)
    for (int i = 0; i < 32; ++i) ws::note_wake_delay(i % 2 ? 10000000 : 1000);
    for (int i = 0; i < 32; ++i) ws::observe_drain(5000000, ws::WaitKind::kGeneric);
    CHECK(ws::regime_skip(ws::WaitKind::kGeneric));

    // --- v3 predictor: kWindowTerminal (ring eviction + quantile, per-window-bucket rings, the live catch cap,
    // the no-lock scenario, ref-ring fallback, gradients).  The hints were consumed by the record() tests above,
    // so the global ring is the reference here until a bucket becomes ready.

    // Ring eviction + quantile.  kPredictRingN + 1 drains of 1..513 ms push the ring (depth kPredictRingN = 512):
    // the oldest sample is evicted, the ring holds [2..513]ms, and q_wake 0.50 over it is pos 255.5 ->
    // 257ms + 0.5*(258ms-257ms) = 257.5 ms.  The outlier guard never binds at these spreads (8 * the running
    // median always exceeds the next drain).
    for (int i = 1; i <= ws::kPredictRingN + 1; ++i) ws::observe_drain(i * 1000000, ws::WaitKind::kWindowTerminal);
    {
        ws::Snapshot p = ws::read();
        CHECK_EQ(p.predict_ring_n[1], ws::kPredictRingN);       // ring depth saturated: the oldest drain was evicted
        CHECK_EQ(p.predict_samples[1], ws::kPredictRingN + 1);  // ... while every drain still counted toward readiness
    }
    CHECK(ws::predictor_ready(ws::WaitKind::kWindowTerminal));
    CHECK_EQ(ws::predict_wake_target_ns(ws::WaitKind::kWindowTerminal), 257500000);

    // Per-window-size ring + reference selection.  A window-terminal bucket predicts against its OWN ring once it
    // holds kPredictMinSamples drains.  Bucket 7 gets 10/20/30/40 ms: ready at 4, and q_wake 0.50 over it is
    // pos 1.5 -> 20ms + 0.5*(30ms-20ms) = 25 ms - the bucket's number, not the global ring's (whose median at
    // this point is 20ms).
    ws::set_window_hints(7, 0);
    ws::observe_drain(10000000, ws::WaitKind::kWindowTerminal);
    ws::observe_drain(20000000, ws::WaitKind::kWindowTerminal);
    ws::observe_drain(30000000, ws::WaitKind::kWindowTerminal);
    ws::observe_drain(40000000, ws::WaitKind::kWindowTerminal);
    CHECK_EQ(ws::predict_wake_target_ns(ws::WaitKind::kWindowTerminal), 25000000);

    // Catch cap: max(0, ring quantile at q_cap - spin offset).  Bucket 7's ring [10,20,30,40]ms at q_cap 0.995:
    // pos = 0.995*3 = 2.985 -> 30ms + 0.985*(40ms-30ms) = 39.85 ms.  The spin starts 5ms into the drain, so
    // 34.85ms of it is left to spin; a spin starting 40ms in finds the cap exhausted (never negative).
    CHECK_EQ(ws::catch_spin_cap_ns(ws::WaitKind::kWindowTerminal, 0), 39850000);
    CHECK_EQ(ws::catch_spin_cap_ns(ws::WaitKind::kWindowTerminal, 5000000), 34850000);
    CHECK_EQ(ws::catch_spin_cap_ns(ws::WaitKind::kWindowTerminal, 40000000), 0);

    // NO-LOCK scenario: the failure mode v3 exists to remove.  Under the old fixed-divisor cap a burst of misses
    // shrank the window toward ~0, no drain could be caught, and the streak could never reset.  Here q_cap is
    // floored near 1 and a miss steps it UP toward the ceiling - the window WIDENS on a miss, never collapses.
    // Bucket 11's ring is eight drains of 1..8 ms; q_cap enters at its 0.995 floor.
    ws::set_window_hints(11, 0);
    for (int i = 1; i <= 8; ++i) ws::observe_drain(i * 1000000, ws::WaitKind::kWindowTerminal);
    CHECK_NEAR(ws::read().predict_q_cap[1], 0.995, 1e-9);
    const int64_t cap_floor = ws::catch_spin_cap_ns(ws::WaitKind::kWindowTerminal, 0);
    CHECK_EQ(cap_floor, 7965000);                   // q_cap 0.995: pos 6.965 -> 7ms + 0.965*(8ms-7ms)
    CHECK(cap_floor >= 7000000);                    // the floor window is wide - never collapsed toward 0
    // A burst of misses steps q_cap UP to its 0.999 ceiling: the window stretches (the lock-breaker - a miss never
    // shrinks the window, so the streak can always recover).
    for (int i = 0; i < 21; ++i) ws::note_predict_mispredict(ws::WaitKind::kWindowTerminal);
    CHECK_NEAR(ws::read().predict_q_cap[1], 0.999, 1e-9);
    const int64_t cap_ceil = ws::catch_spin_cap_ns(ws::WaitKind::kWindowTerminal, 0);
    CHECK_EQ(cap_ceil, 7993000);                    // q_cap 0.999: pos 6.993 -> 7ms + 0.993*(8ms-7ms)
    CHECK(cap_ceil > cap_floor);                    // the miss burst WIDENED the window
    // A catch trims q_cap back toward the floor - recovery without a lock.  One Down step (0.01) is wider than the
    // [0.995, 0.999] band, so a single catch pulls it from the ceiling straight back to the floor: the window
    // narrows but stays wide, never collapsing.
    ws::note_predict_caught(ws::WaitKind::kWindowTerminal);
    CHECK_NEAR(ws::read().predict_q_cap[1], 0.995, 1e-9);
    const int64_t cap_trimmed = ws::catch_spin_cap_ns(ws::WaitKind::kWindowTerminal, 0);
    CHECK_EQ(cap_trimmed, cap_floor);               // narrowed back to the floor window
    CHECK(cap_trimmed < cap_ceil);
    CHECK(cap_trimmed >= 7000000);                  // ... but still wide, never collapsed
    CHECK_EQ(ws::read().predict_mispredict[1], 21);
    CHECK_EQ(ws::read().predict_caught[1], 1);

    // Reference-ring fallback: a window drain with no usable hint, or a bucket below kPredictMinSamples, predicts
    // against the kind's GLOBAL ring.  Bucket 9 holds 2 drains (not ready) and the handoff is then cleared: both
    // reads must agree (both read the global ring).
    ws::set_window_hints(9, 0);
    ws::observe_drain(10000000, ws::WaitKind::kWindowTerminal);
    ws::observe_drain(20000000, ws::WaitKind::kWindowTerminal);
    const int64_t via_global_a = ws::predict_wake_target_ns(ws::WaitKind::kWindowTerminal);
    ws::clear_window_hints();
    const int64_t via_global_b = ws::predict_wake_target_ns(ws::WaitKind::kWindowTerminal);
    CHECK_EQ(via_global_a, via_global_b);

    // Gradient direction on the window kind, LAST: it moves the quantiles the value tests above relied on.
    // q_wake here is 0.51 (0.50 + the scenario catch's nudge), q_cap 0.995 (the floor).
    ws::observe_overshoot(ws::WaitKind::kWindowTerminal);
    CHECK_EQ(ws::read().predict_overshoot[1], 1);
    CHECK_NEAR(ws::read().predict_q_wake[1], 0.46, 1e-9);   // 0.51 - 0.05
    ws::note_predict_caught(ws::WaitKind::kWindowTerminal);
    CHECK_NEAR(ws::read().predict_q_wake[1], 0.47, 1e-9);
    CHECK_NEAR(ws::read().predict_q_cap[1], 0.995, 1e-9);   // 0.995 - 0.01, clamped at the floor
    ws::note_predict_mispredict(ws::WaitKind::kWindowTerminal);
    CHECK_NEAR(ws::read().predict_q_cap[1], 0.999, 1e-9);   // 0.995 + 0.03 -> ceiling 0.999
    // Bounds on the window kind too.
    for (int i = 0; i < 20; ++i) ws::observe_overshoot(ws::WaitKind::kWindowTerminal);        // 0.47 - 1.0 -> 0.05
    CHECK_NEAR(ws::read().predict_q_wake[1], 0.05, 1e-9);
    for (int i = 0; i < 20; ++i) ws::note_predict_mispredict(ws::WaitKind::kWindowTerminal);  // pinned at 0.999
    CHECK_NEAR(ws::read().predict_q_cap[1], 0.999, 1e-9);
    for (int i = 0; i < 200; ++i) ws::note_predict_caught(ws::WaitKind::kWindowTerminal);
    CHECK_NEAR(ws::read().predict_q_wake[1], 0.95, 1e-9);
    CHECK_NEAR(ws::read().predict_q_cap[1], 0.995, 1e-9);
    CHECK_EQ(ws::read().predict_caught[1], 202);
    CHECK_EQ(ws::read().predict_overshoot[1], 21);
    CHECK_EQ(ws::read().predict_mispredict[1], 42);

    // ring_quantile (the O(n) partial-selection read the hot path uses) must match quantile_sorted (the O(n log n)
    // reference) exactly - including on duplicate-heavy fills (production rings repeat values) and at the bounds.
    {
        const double qs[] = {0.0, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.995, 0.999, 1.0};
        const int64_t fills[] = {1, 2, 3, 4, 7, 8, 33, 100, 255, 256, 511, 512};
        for (int64_t n : fills) {
            ws::detail::PredictRing r{};
            int64_t fill[512];
            for (int64_t i = 0; i < n; ++i) fill[i] = ((i * 37) % 23) * 500000;   // duplicate-heavy
            for (int64_t i = 0; i < n; ++i) ws::detail::ring_push(r, fill[i]);
            std::sort(fill, fill + n);
            for (double q : qs) {
                const double a = ws::detail::ring_quantile(r, q);
                const double b = ws::detail::quantile_sorted(fill, n, q);
                if (std::fabs(a - b) > 1e-9) {
                    std::printf("FAIL ring_quantile n=%lld q=%g: %.17g vs %.17g\n",
                                (long long)n, q, a, b);
                    ++g_fail;
                }
            }
        }
    }

    if (g_fail) return 1;
    std::printf("wait_stats_test: all passed\n");
    return 0;
}
