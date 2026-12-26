// tests/core/wait_stats_test.cpp - the wait collector's accumulator: the warm-up drop, the spin/sleep split,
// duration min/max/sum and the microsecond histogram buckets, and the window-terminal kind's isolation from the
// generic accumulators.  CPU only; record() is driven directly (the caller - sync_yield - is what gates on
// enabled(), the accumulator itself is always available).
#include "basalt/core/wait_stats.hpp"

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

namespace ws = basalt::core::wait_stats;

int main() {
    // A fresh process starts empty.
    ws::Snapshot s0 = ws::read();
    CHECK_EQ(s0.waits_seen, 0);
    CHECK_EQ(s0.recorded, 0);
    CHECK_EQ(s0.dur_max_ns, 0);
    CHECK_EQ(s0.dur_min_ns, -1);  // sentinel: nothing recorded yet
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

    // Drain predictor: the per-kind running-mean estimate, its sample count, the predictive-sleep outcome counters,
    // and the overshoot correction.  record() above never touched these (only observe_drain / observe_overshoot /
    // note_predict_* do), so kGeneric starts fresh here.  Index 0 = kGeneric, 1 = kWindowTerminal.
    {
        ws::Snapshot p0 = ws::read();
        CHECK_EQ(p0.predict_ewma_ns[0], 0);
        CHECK_EQ(p0.predict_samples[0], 0);
        CHECK_EQ(p0.predict_caught[0], 0);
        CHECK_EQ(p0.predict_overshoot[0], 0);
        CHECK_EQ(p0.predict_mispredict[0], 0);
        CHECK(!ws::predictor_ready(ws::WaitKind::kGeneric));
    }

    // observe_drain seeds the first observation, then folds each drain into a running mean: ewma += (sample-ewma)/8.
    ws::observe_drain(1000000, ws::WaitKind::kGeneric);   // seed: ewma = 1000000, samples = 1
    CHECK_EQ(ws::read().predict_ewma_ns[0], 1000000);
    CHECK_EQ(ws::read().predict_samples[0], 1);
    CHECK(!ws::predictor_ready(ws::WaitKind::kGeneric));   // 1 < kPredictMinSamples (4)
    ws::observe_drain(1000000, ws::WaitKind::kGeneric);   // ewma += (1000000-1000000)/8 = +0 -> 1000000, samples = 2
    CHECK_EQ(ws::read().predict_ewma_ns[0], 1000000);
    CHECK_EQ(ws::read().predict_samples[0], 2);
    ws::observe_drain(2000000, ws::WaitKind::kGeneric);   // ewma += (2000000-1000000)/8 = +125000 -> 1125000, samples = 3
    CHECK_EQ(ws::read().predict_ewma_ns[0], 1125000);
    CHECK_EQ(ws::read().predict_samples[0], 3);
    CHECK(!ws::predictor_ready(ws::WaitKind::kGeneric));   // 3 < 4
    ws::observe_drain(2000000, ws::WaitKind::kGeneric);   // ewma += (2000000-1125000)/8 = +109375 -> 1234375, samples = 4
    CHECK_EQ(ws::read().predict_ewma_ns[0], 1234375);
    CHECK_EQ(ws::read().predict_samples[0], 4);
    CHECK(ws::predictor_ready(ws::WaitKind::kGeneric));   // 4 >= 4: the predictive sleep takes over
    CHECK_EQ(ws::predict_drain_ns(ws::WaitKind::kGeneric), 1234375);

    // observe_overshoot: the predictive sleep ran long (the true drain was shorter than the estimate).  It counts the
    // outcome and pulls the estimate DOWN by one overshoot step (ewma -= ewma/kPredictOvershootDiv) - the
    // ratchet fix: without this the estimate only ever climbs toward the longest drain.  It is not a true sample,
    // so predict_samples does not move.
    const int64_t ewma_before_overshoot = ws::read().predict_ewma_ns[0];
    const int64_t min_before_overshoot = ws::predict_min_drain_ns(ws::WaitKind::kGeneric);
    ws::observe_overshoot(ws::WaitKind::kGeneric);
    CHECK_EQ(ws::read().predict_overshoot[0], 1);          // outcome counted
    CHECK_EQ(ws::read().predict_samples[0], 4);            // unchanged: an overshoot is not a sample
    CHECK_EQ(ws::read().predict_ewma_ns[0], ewma_before_overshoot - ewma_before_overshoot / ws::kPredictOvershootDiv);
    CHECK(ws::read().predict_ewma_ns[0] < ewma_before_overshoot);   // moved down, not up: the ratchet is broken
    // The overshoot also steps the fastest drain down (the min ratchet): it proves a drain faster than the current
    // min exists, so the min probes toward it instead of staying pinned at the first observed drain forever.
    CHECK_EQ(ws::predict_min_drain_ns(ws::WaitKind::kGeneric),
             min_before_overshoot - min_before_overshoot / ws::kOvershootMinDiv);
    CHECK(ws::predict_min_drain_ns(ws::WaitKind::kGeneric) < min_before_overshoot);   // stepped down

    // note_predict_caught / note_predict_mispredict count the predictive sleep's outcome; they never feed the
    // predictor (ewma / samples are untouched by them).
    const int64_t ewma_at_note = ws::read().predict_ewma_ns[0];
    ws::note_predict_caught(ws::WaitKind::kGeneric);
    ws::note_predict_caught(ws::WaitKind::kGeneric);
    ws::note_predict_mispredict(ws::WaitKind::kGeneric);
    CHECK_EQ(ws::read().predict_caught[0], 2);
    CHECK_EQ(ws::read().predict_mispredict[0], 1);
    CHECK_EQ(ws::read().predict_ewma_ns[0], ewma_at_note);   // noting an outcome does not move the estimate

    // An overshoot before any estimate exists: nothing to correct (ewma stays 0, no sample), but the outcome is
    // still counted.  kWindowTerminal is fresh here.
    ws::observe_overshoot(ws::WaitKind::kWindowTerminal);
    CHECK_EQ(ws::read().predict_overshoot[1], 1);
    CHECK_EQ(ws::read().predict_ewma_ns[1], 0);
    CHECK_EQ(ws::read().predict_samples[1], 0);

    // The ratchet the fix addresses, end to end on kWindowTerminal: a run of long drains (what mispredictions feed)
    // alone only ever climbs the estimate toward the longest drain; an overshoot (a short drain the sleep ran past)
    // must pull it back down.
    ws::observe_drain(5000000, ws::WaitKind::kWindowTerminal);   // seed ewma = 5000000, samples = 1
    ws::observe_drain(5000000, ws::WaitKind::kWindowTerminal);   // ewma += 0 -> 5000000, samples = 2
    CHECK_EQ(ws::read().predict_ewma_ns[1], 5000000);
    const int64_t win_ewma_before = ws::read().predict_ewma_ns[1];
    ws::observe_overshoot(ws::WaitKind::kWindowTerminal);        // a short drain: pull the estimate back down
    CHECK(ws::read().predict_ewma_ns[1] < win_ewma_before);      // 5000000 - 2500000 = 2500000 < 5000000
    CHECK_EQ(ws::read().predict_overshoot[1], 2);                // counted (the no-estimate one above + this)
    ws::note_predict_caught(ws::WaitKind::kWindowTerminal);
    CHECK_EQ(ws::read().predict_caught[1], 1);
    CHECK_EQ(ws::read().predict_mispredict[1], 0);
    CHECK(!ws::predictor_ready(ws::WaitKind::kWindowTerminal));   // samples = 2 < 4

    // The overshoot min-ratchet is FLOORED at a bounded step below the shortest OBSERVED drain: an overshooting
    // drain lands during the sleep and is never observed, so ratcheting the min arbitrarily far below the shortest
    // real span is pointless guessing.  kGeneric's shortest observed drain is 1000000 (the observe_drain calls
    // above), so the floor is 1000000 / kOvershootMinFloorDiv.  A run of overshoots steps the min down until it
    // hits the floor and stays there - it never decays toward zero.
    {
        const int64_t seen_min_ns = 1000000;
        const int64_t floor_ns = seen_min_ns / ws::kOvershootMinFloorDiv;
        for (int i = 0; i < 40; ++i) ws::observe_overshoot(ws::WaitKind::kGeneric);
        CHECK_EQ(ws::predict_min_drain_ns(ws::WaitKind::kGeneric), floor_ns);   // clamped at the floor
        CHECK(ws::predict_min_drain_ns(ws::WaitKind::kGeneric) >= floor_ns);    // and never below it
    }

    if (g_fail) return 1;
    std::printf("wait_stats_test: all passed\n");
    return 0;
}