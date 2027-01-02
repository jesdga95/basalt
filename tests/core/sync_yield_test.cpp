// tests/core/sync_yield_test.cpp - the guarded wait's wait-state machine: the predictive sleep's outcomes
// against the live rings and the fallback phase's pacing.  CPU only: the queries are stand-in lambdas returning
// cuda's status codes - no stream, no device.  The predictive scenarios drive predictive_sleep with a controlled
// clock (FakeClock below), so the outcome assertions are deterministic on every platform.  A real sleep's timing
// is a host property - Windows holds a short sleep to the timer tick, so a predictive wake lands late and the
// overshoot / tail outcomes flip - which is exactly what the controlled clock removes; the non-prompt decline is
// driven by the clock's prompt() flag rather than by being on Windows.
#include "basalt/core/sync_yield.hpp"

#include "basalt/platform/clock.hpp"
#include "basalt/platform/system.hpp"

#include <cstdio>
#include <thread>

static int g_fail = 0;
#define CHECK(c)                                                                          \
    do {                                                                                  \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

namespace ch = std::chrono;

namespace wait_stats = basalt::core::wait_stats;
using basalt::core::sync_yield::detail::predictive_sleep;
using basalt::core::sync_yield::detail::PredictResult;

// A controllable wait clock for the predictive scenarios.  Time advances only when the wait sleeps, so the
// outcome assertions never depend on how precisely the host can really sleep.  `prompt` is what the clock
// reports for short_sleeps_are_prompt - the guard predictive_sleep's non-prompt decline reads.  The state lives
// behind a pointer because predictive_sleep takes the clock by value: the copy it holds shares this state, so
// the scenario can read how far the wait slept (and whether it slept at all) once the call returns.
struct FakeClock {
    struct State {
        ch::steady_clock::time_point t;   // fake "now", starts at the epoch
        int64_t slept_ns = 0;             // total fake time the wait slept
        int64_t delay_ns = 0;             // how late a requested sleep returns
        bool prompt = true;               // what prompt() reports
    };
    State* s;
    explicit FakeClock(State* st) : s(st) {}
    ch::steady_clock::time_point now() const { return s->t; }
    bool prompt() const { return s->prompt; }
    void sleep(ch::steady_clock::duration d) {
        s->t += d + ch::nanoseconds(s->delay_ns);
        if (d.count() > 0) s->slept_ns += ch::duration_cast<ch::nanoseconds>(d).count();
    }
};

// Each predictive scenario runs on its own thread, joined before the next starts: the rings are thread_local,
// so a scenario's samples must not leak into the next one's prediction, and g_fail is only ever touched one
// thread at a time (the join orders them).

// The regime guard: with the wake costs spread as wide as the drain durations, prediction would not pay -
// predictive_sleep declines (RegimeSkip) without ever querying, and the caller slivers instead.
void regime_guard_declines() {
    const auto kind = wait_stats::WaitKind::kGeneric;
    for (int i = 0; i < 8; ++i) wait_stats::observe_drain(1000, kind);                 // 8 identical 1us drains: spread 0
    for (int i = 0; i < 8; ++i) wait_stats::note_wake_delay(i % 2 ? 20000000 : 0);     // 0/20ms alternating: spread 10ms
    CHECK(wait_stats::regime_skip(kind));
    FakeClock::State st;
    FakeClock clock(&st);
    int calls = 0;
    const auto t0 = clock.now();
    const auto outcome = predictive_sleep(t0, kind, [&]() -> cudaError_t { ++calls; return cudaErrorNotReady; }, clock);
    CHECK(outcome == PredictResult::RegimeSkip);
    CHECK(calls == 0);   // the decline happens before any query
}

// The non-prompt decline (what Windows hits): short sleeps are not prompt, so a PENDING predictive wake would
// land coarse and late and could exhaust the catch budget before the tail's first check.  predictive_sleep
// declines (RegimeSkip) before any sleep or query, and the caller slivers on its paced fallback.  Driven by the
// clock's prompt flag, so the decline is exercised on every platform, not only on Windows.  A wake that is
// already due is NOT declined - already_done_catches covers that free catch.
void nonprompt_declines_to_fallback() {
    const auto kind = wait_stats::WaitKind::kGeneric;
    for (int i = 0; i < 4; ++i) wait_stats::observe_drain(100000, kind);   // 4 x 100us: a pending ~100us wake
    FakeClock::State st;
    st.prompt = false;   // short sleeps are not prompt here
    FakeClock clock(&st);
    int calls = 0;
    const auto t0 = clock.now();
    const auto outcome = predictive_sleep(t0, kind, [&]() -> cudaError_t { ++calls; return cudaErrorNotReady; }, clock);
    CHECK(outcome == PredictResult::RegimeSkip);
    CHECK(calls == 0);        // declined before any query
    CHECK(st.slept_ns == 0);   // and before any sleep
}

// The cap expiring: the ring says the drain ends in ~1us, the query never succeeds, and the catch tail ends at
// the cap instead of spinning - Mispredicted after one query and one sliver, not a long spin.
void cap_expiry_mispredicts() {
    const auto kind = wait_stats::WaitKind::kGeneric;
    for (int i = 0; i < 4; ++i) wait_stats::observe_drain(1000, kind);   // 4 x 1us drains: the cap quantile is ~1us
    FakeClock::State st;
    FakeClock clock(&st);
    int calls = 0;
    const auto t0 = clock.now();
    const auto outcome = predictive_sleep(t0, kind, [&]() -> cudaError_t { ++calls; return cudaErrorNotReady; }, clock);
    const double us = ch::duration<double, std::micro>(st.t - t0).count();
    CHECK(outcome == PredictResult::Mispredicted);
    CHECK(calls == 1);
    CHECK(us < 1000.0);   // bounded: one sliver past the cap, not a spin
}

// The drain already there: no sleep runs (the target is past) and the first probe catches it - a plain catch,
// not an overshoot (there was no wake to beat).
void already_done_catches() {
    const auto kind = wait_stats::WaitKind::kGeneric;   // empty rings: wake target 0, no sleep
    FakeClock::State st;
    FakeClock clock(&st);
    int calls = 0;
    const auto t0 = clock.now();
    const auto outcome = predictive_sleep(t0, kind, [&]() -> cudaError_t { ++calls; return cudaSuccess; }, clock);
    CHECK(outcome == PredictResult::Caught);
    CHECK(calls == 1);
}

// The overshoot: the ring says ~100us, the sleep runs, and the query succeeds at the first probe - the drain
// beat the wake.  The wait slept (the lower bound) and woke exactly on target (the controlled clock removes the
// real wake's lateness), so this is a genuine overshoot, not a LateWake.
void fast_drain_overshoots() {
    const auto kind = wait_stats::WaitKind::kGeneric;
    for (int i = 0; i < 4; ++i) wait_stats::observe_drain(100000, kind);   // 4 x 100us drains
    FakeClock::State st;
    FakeClock clock(&st);
    int calls = 0;
    const auto t0 = clock.now();
    const auto outcome = predictive_sleep(t0, kind, [&]() -> cudaError_t { ++calls; return cudaSuccess; }, clock);
    const double us = ch::duration<double, std::micro>(st.t - t0).count();
    CHECK(outcome == PredictResult::Overshot);
    CHECK(calls == 1);
    CHECK(us >= 50.0);    // it really slept toward the ~100us target
    CHECK(us < 5000.0);
}

// A first-probe success at the tolerance still counts as an overshoot. One nanosecond later the
// wake itself is suspect, so it must not teach the predictor that the drain was fast.
void late_wake_boundary(int64_t extra_ns, PredictResult expected) {
    const auto kind = wait_stats::WaitKind::kGeneric;
    for (int i = 0; i < 4; ++i) wait_stats::observe_drain(1000000, kind);
    FakeClock::State st;
    st.delay_ns = wait_stats::wake_margin_ns() + basalt::core::sync_yield::kLateWakeToleranceNs + extra_ns;
    FakeClock clock(&st);
    int calls = 0;
    const auto outcome = predictive_sleep(clock.now(), kind, [&]() -> cudaError_t { ++calls; return cudaSuccess; }, clock);
    CHECK(st.slept_ns > 0 && calls == 1);
    CHECK(outcome == expected);
}

// The tail catch: the wake lands on target but the drain is not there yet - the sliver-paced tail meets it a
// few checks later and returns Caught (the sleep ran, so this is a catch, not an overshoot).  One slow sample
// in the ring keeps the cap quantile wide past the wake, so the tail gets its checks.
void tail_catches() {
    const auto kind = wait_stats::WaitKind::kGeneric;
    for (int i = 0; i < 3; ++i) wait_stats::observe_drain(1000000, kind);   // 3 x 1ms drains
    wait_stats::observe_drain(2000000, kind);   // one 2ms: the cap quantile stays wide past the ~1ms wake
    FakeClock::State st;
    FakeClock clock(&st);
    int calls = 0;
    const auto t0 = clock.now();
    const auto outcome = predictive_sleep(t0, kind, [&]() -> cudaError_t {
        ++calls;
        return calls < 3 ? cudaErrorNotReady : cudaSuccess;   // lands two slivers into the tail
    }, clock);
    const double us = ch::duration<double, std::micro>(st.t - t0).count();
    CHECK(outcome == PredictResult::Caught);
    CHECK(calls == 3);
    CHECK(us >= 500.0);    // it slept toward the ~1ms wake before the tail ran
    CHECK(us < 10000.0);
}

// A query can report an earlier asynchronous failure just once. Never poll past it to a later success.
void tail_reports_error(int error_at) {
    const auto kind = wait_stats::WaitKind::kGeneric;
    for (int i = 0; i < 3; ++i) wait_stats::observe_drain(1000000, kind);
    wait_stats::observe_drain(2000000, kind);
    FakeClock::State st;
    FakeClock clock(&st);
    int calls = 0;
    cudaError_t status = cudaErrorNotReady;
    const auto outcome = predictive_sleep(clock.now(), kind, [&]() {
        ++calls;
        if (calls == error_at) status = cudaErrorInvalidResourceHandle;
        else status = calls < error_at ? cudaErrorNotReady : cudaSuccess;
        return status;
    }, clock);
    CHECK(calls == error_at);
    CHECK(status == cudaErrorInvalidResourceHandle);
    CHECK(outcome == PredictResult::QueryError);
}

// The fallback interval is paced by the sleep phase's own budget: N consecutive intervals take at least N times
// kSleepPhaseUs - a hot loop that checked the stream on every yield would take far less - and not so long that a
// window finishing between checks would go unnoticed for milliseconds.  This paces the real fallback_interval
// (it takes no clock), so it stays a real-time check.
void fallback_is_paced() {
    constexpr int kCalls = 200;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kCalls; ++i) basalt::core::sync_yield::detail::fallback_interval();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    CHECK(us >= kCalls * static_cast<double>(basalt::core::sync_yield::kSleepPhaseUs));
    CHECK(us < kCalls * 1000.0);
}

}  // namespace

int main() {
    // As the engine does at startup (src/program/cli/startup.cpp): ask for the tight timer slack.  The
    // predictive scenarios no longer depend on it (they run on FakeClock), but the fallback-pacing check does.
    basalt::platform::tighten_timer_slack();
    std::thread(regime_guard_declines).join();
    std::thread(nonprompt_declines_to_fallback).join();
    std::thread(cap_expiry_mispredicts).join();
    std::thread(already_done_catches).join();
    std::thread(fast_drain_overshoots).join();
    std::thread(late_wake_boundary, 0, PredictResult::Overshot).join();
    std::thread(late_wake_boundary, 1, PredictResult::LateWake).join();
    std::thread(tail_catches).join();
    std::thread(tail_reports_error, 1).join();
    std::thread(tail_reports_error, 3).join();
    fallback_is_paced();
    if (g_fail) return 1;
    std::printf("sync_yield_test: all passed\n");
    return 0;
}