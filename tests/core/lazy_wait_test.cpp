// tests/core/lazy_wait_test.cpp - LazyWait: how long may a host thread sleep before it waits for the GPU?
//
// A lazy wait (core/gpu_wait.hpp) sleeps through most of a wait whose length the last ones foretell and leaves the end to CUDA's own
// wait. The estimate must
//   1. sleep nothing before it has seen a wait;
//   2. settle on a steady wait and sleep most of it, with a margin;
//   3. never sleep for a wait too short to be worth a timer;
//   4. not be carried away by one stall (a display change, a first launch): the next sleeps stay near the steady wait;
//   5. shrink when a sleep outlasted the GPU;
//   6. follow a wait that got shorter within a few rounds;
//   7. never sleep past the caller's bound.
#include "basalt/core/lazy_wait.hpp"

#include <cmath>
#include <cstdio>

using basalt::core::LazyWait;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-74s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
LazyWait steady(double ms, int rounds = 40) {
    LazyWait w;
    for (int i = 0; i < rounds; ++i) w.observe(ms, false);
    return w;
}
}  // namespace

int main() {
    std::printf("lazy_wait_test\n");
    {
        LazyWait w;
        check(w.sleep_ms() == 0.0, "1. no sleep before the first wait is seen");
    }
    {
        const LazyWait w = steady(20.0);
        check(std::fabs(w.ms - 20.0) < 0.01, "2. a steady 20 ms wait is estimated at 20 ms");
        check(std::fabs(w.sleep_ms() - 16.0) < 0.01, "2. and 16 ms of it are slept (85% less 1 ms)");
    }
    {
        const LazyWait w = steady(3.0);
        check(w.sleep_ms() == 0.0, "3. a 3 ms wait is not worth a timer");
        const LazyWait v = steady(13.5);
        check(v.sleep_ms() > 10.0 && v.sleep_ms() < 11.0, "3. a 13.5 ms wait (an undrafted Qwen4 window) sleeps about 10.5 ms");
    }
    {
        LazyWait w = steady(20.0);
        w.observe(4000.0, false);
        check(w.sleep_ms() < 20.0, "4. one 4 s stall leaves the next sleep under the steady wait");
        for (int i = 0; i < 20; ++i) w.observe(20.0, false);
        check(std::fabs(w.ms - 20.0) < 0.5, "4. and the estimate is back at 20 ms twenty waits later");
    }
    {
        LazyWait w = steady(20.0);
        w.observe(0.0, true);
        check(std::fabs(w.ms - 17.0) < 0.01, "5. a sleep that outlasted the GPU takes 15% off the estimate");
    }
    {
        LazyWait w = steady(40.0);
        for (int i = 0; i < 5; ++i) w.observe(10.0, false);
        check(w.ms < 12.0, "6. a wait that fell from 40 ms to 10 ms is followed within five rounds");
    }
    {
        LazyWait w;
        w.ms = 10000.0;
        check(std::fabs(w.sleep_ms(500.0) - 425.0) < 0.01, "7. never more than 85% of the caller's bound");
        LazyWait first;
        first.observe(9000.0, false, 500.0);
        check(first.ms <= 500.0, "7. a first wait longer than the bound is taken as the bound");
    }
    std::printf(g_fail ? "FAILED: %d\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
