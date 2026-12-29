// tests/program/bench_concurrent_test.cpp - concurrent throughput and overlap from recorded slot timings.
#include "bench_concurrent.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

using basalt::program::SlotResult;

static bool near(double a, double b) { return std::abs(a - b) < 1e-9; }

int main() {
    // The common decode window is (2, 6]: exclude its left edge, include its right edge.
    // Completion order differs from submission order; e2e uses the entire batch span.
    SlotResult a, b;
    a.submitted_s = 0; a.completed_s = 10; a.d.generated = 7;
    a.d.prompt = 100; a.d.first_token_s = 1;
    a.bursts = {{1, 1}, {3, 2}, {5, 3}, {8, 1}};
    b.submitted_s = 1; b.completed_s = 7; b.d.generated = 19;
    b.d.prompt = 200; b.d.first_token_s = 1;
    b.bursts = {{2, 10}, {4, 4}, {6, 5}};
    auto stats = bench_detail::concurrent_stats({a, b});
    CHECK(near(stats.overlap_s, 4));
    CHECK(near(stats.decode_ts, 3.5));
    CHECK(near(stats.e2e_ts, 2.6));
    CHECK(near(stats.prefill_submitted_ts, 150));
    CHECK(stats.peak_active == 2);

    // Submissions overlap, but decode intervals do not.
    a.submitted_s = 0; a.completed_s = 3; a.d.generated = 2;
    a.bursts = {{0.5, 1}, {1.5, 1}};
    b.submitted_s = 1; b.completed_s = 5; b.d.generated = 4;
    b.bursts = {{3, 2}, {4, 2}};
    stats = bench_detail::concurrent_stats({a, b});
    CHECK(near(stats.overlap_s, 0));
    CHECK(stats.decode_ts < 0);
    CHECK(near(stats.e2e_ts, 1.2));
    CHECK(stats.peak_active == 1);

    // A missing burst or a single burst cannot establish a common decode interval.
    b.bursts.clear();
    stats = bench_detail::concurrent_stats({a, b});
    CHECK(near(stats.overlap_s, 0));
    CHECK(stats.decode_ts < 0);
    CHECK(stats.peak_active == 1);
    b.bursts = {{1, 4}};
    stats = bench_detail::concurrent_stats({a, b});
    CHECK(near(stats.overlap_s, 0));
    CHECK(stats.decode_ts < 0);
    CHECK(stats.peak_active == 1);

    // Two slots hand off at the same instant while a third spans both. There is pairwise
    // overlap, but never three active decoders and no common interval for a batch rate.
    SlotResult c;
    c.submitted_s = 0; c.completed_s = 6; c.d.generated = 3;
    c.bursts = {{0.25, 1}, {2, 1}, {5, 1}};
    b.bursts = {{1.5, 2}, {4, 2}};
    for (const auto& order : {std::vector<SlotResult>{a, b, c}, std::vector<SlotResult>{c, b, a}}) {
        stats = bench_detail::concurrent_stats(order);
        CHECK(stats.peak_active == 2);
        CHECK(near(stats.overlap_s, 0) && stats.decode_ts < 0);
        CHECK(near(stats.e2e_ts, 1.5));
        CHECK(stats.prefill_submitted_ts < 0);   // c has no first-token timing
    }

    stats = bench_detail::concurrent_stats({});
    CHECK(stats.decode_ts < 0);
    CHECK(near(stats.e2e_ts, 0));
    CHECK(near(stats.overlap_s, 0));
    CHECK(stats.peak_active == 0);

    if (g_fail == 0) std::printf("bench_concurrent_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
