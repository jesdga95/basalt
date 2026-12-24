// tests/core/prefetch_budget_test.cpp - compute-shadow prefetch budget and breakeven tests (CPU only).
#include "basalt/core/prefetch_budget.hpp"

#include <cmath>
#include <cstdio>

namespace {

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

}  // namespace

int main() {
    using basalt::core::compute_prefetch_budget;
    using basalt::core::prefetch_breakeven_hit_rate;
    using basalt::core::PrefetchBudgetTracker;

    constexpr uint64_t kSlab = 4ull << 20;  // 4 MiB slab
    constexpr double kBw = 8.0e9;           // 8 GB/s -> 8000 bytes / us

    // Shadow smaller than one slab -> budget 0 (never regress)
    CHECK(compute_prefetch_budget(300.0, kBw, kSlab, 8, 8) == 0);
    // Shadow fits exactly 1 slab (524.288 us * 8 GB/s = 4 MiB)
    CHECK(compute_prefetch_budget(600.0, kBw, kSlab, 8, 8) == 1);
    // Shadow fits 3 slabs, capped by max_misses or idle_slots
    CHECK(compute_prefetch_budget(1700.0, kBw, kSlab, 8, 8) == 3);
    CHECK(compute_prefetch_budget(1700.0, kBw, kSlab, 2, 8) == 2);
    CHECK(compute_prefetch_budget(1700.0, kBw, kSlab, 8, 1) == 1);
    // Confidence gate
    CHECK(compute_prefetch_budget(1700.0, kBw, kSlab, 8, 8, 0.70, 0.50) == 0);
    CHECK(compute_prefetch_budget(1700.0, kBw, kSlab, 8, 8, 0.70, 0.75) == 3);
    // Invalid / non-finite inputs safely return 0
    CHECK(compute_prefetch_budget(-10.0, kBw, kSlab, 8, 8) == 0);
    CHECK(compute_prefetch_budget(1000.0, 0.0, kSlab, 8, 8) == 0);
    CHECK(compute_prefetch_budget(1000.0, kBw, 0, 8, 8) == 0);
    CHECK(compute_prefetch_budget(NAN, kBw, kSlab, 8, 8) == 0);
    CHECK(compute_prefetch_budget(1000.0, INFINITY, kSlab, 8, 8) == 0);

    // Breakeven hit rate property:
    // Any k_spec <= k_budget has h* == 0.0 (strict non-regression even at 0% predictor accuracy).
    const int k_budget = compute_prefetch_budget(1700.0, kBw, kSlab, 8, 8);
    CHECK(k_budget == 3);
    CHECK(prefetch_breakeven_hit_rate(k_budget, 1700.0, kBw, kSlab) == 0.0);
    // Naive full-width prefetching (k_spec = 8 > k_budget) requires high accuracy h* > 0.5.
    const double h_naive = prefetch_breakeven_hit_rate(8, 1700.0, kBw, kSlab);
    CHECK(h_naive > 0.55 && h_naive < 0.65);

    // Self-calibrating EMA tracker
    PrefetchBudgetTracker tracker;
    CHECK(tracker.budget(kBw, kSlab, 8, 8) == 0);  // unmeasured compute shadow stays conservative (0)
    for (int i = 0; i < 20; ++i) tracker.observe_compute_us(1200.0);
    CHECK(std::fabs(tracker.compute_us() - 1200.0) < 1e-6);
    CHECK(tracker.budget(kBw, kSlab, 8, 8) == 2);
    // Fallback to internally tracked bw when live_bw_bps == 0
    tracker.observe_bw_bps(kBw);
    CHECK(tracker.budget(0.0, kSlab, 8, 8) == 2);
    // Ignores non-finite / non-positive observations
    tracker.observe_compute_us(-5.0);
    tracker.observe_compute_us(NAN);
    CHECK(std::fabs(tracker.compute_us() - 1200.0) < 1e-6);

    if (g_fail) return 1;
    std::printf("prefetch_budget_test: ok\n");
    return 0;
}
