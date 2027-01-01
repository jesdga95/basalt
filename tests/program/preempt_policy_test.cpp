// tests/program/preempt_policy_test.cpp - admission preemption decision (preempt_policy.hpp, CPU only):
// a request waits when a single running slot's end makes room in the pool (even when longer than every running slot),
// preempts newest-first when no single slot's end makes room, and falls back to positions <= longest when unknown.
#include "preempt_policy.hpp"

#include <cstdio>
#include <vector>

using basalt::program::serve::RunningSlotCandidate;
using basalt::program::serve::preempt_order;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

void test_empty() {
    CHECK(preempt_order(100000, {}).empty());
}

void test_waits_when_longer_but_single_slot_fits() {
    // An incoming request longer than the running slot still waits when pool free plus that slot's backing covers it.
    const std::vector<RunningSlotCandidate> running = {
        {0, 151965, 100, /*fits_after=*/1},
    };
    CHECK(preempt_order(152068, running).empty());
}

void test_waits_if_any_single_running_slot_makes_room() {
    const std::vector<RunningSlotCandidate> running = {
        {0, 151965, 100, /*fits_after=*/1},
        {1, 12000, 200, /*fits_after=*/0},
    };
    CHECK(preempt_order(152068, running).empty());
}

void test_preempts_newest_first_when_no_single_slot_fits() {
    // 250K request beside six short decoders: no single decoder's end makes room.
    const std::vector<RunningSlotCandidate> running = {
        {0, 10000, 100, 0},
        {1, 10000, 300, 0},
        {2, 10000, 200, 0},
        {3, 10000, 500, 0},
        {4, 10000, 400, 0},
        {5, 10000, 400, 0},   // tie with slot 4: stable_sort preserves slot 4 before slot 5
    };
    const std::vector<int> order = preempt_order(250000, running);
    const std::vector<int> want = {3, 4, 5, 1, 2, 0};
    CHECK(order == want);
}

void test_preempts_even_if_shorter_when_pool_fit_says_no() {
    // When a model reports pool fit explicitly and no single slot frees enough, defer to pool fit.
    const std::vector<RunningSlotCandidate> running = {
        {0, 200000, 100, 0},
        {1, 50000, 200, 0},
    };
    const std::vector<int> order = preempt_order(180000, running);
    const std::vector<int> want = {1, 0};
    CHECK(order == want);
}

void test_fallback_when_unknown() {
    const std::vector<RunningSlotCandidate> running = {
        {0, 100000, 100, -1},
        {1, 40000, 250, -1},
        {2, 60000, 150, -1},
    };
    // positions <= longest (100000): waits
    CHECK(preempt_order(100000, running).empty());
    CHECK(preempt_order(99999, running).empty());
    // positions > longest: preempts newest-first
    const std::vector<int> order = preempt_order(100001, running);
    const std::vector<int> want = {1, 2, 0};
    CHECK(order == want);
}

void test_mixed_known_and_unknown() {
    // Mixed -1 and 1: known candidate fits, so wait.
    const std::vector<RunningSlotCandidate> mixed_fit = {
        {0, 100000, 100, -1},
        {1, 80000, 200, 1},
    };
    CHECK(preempt_order(120000, mixed_fit).empty());
    // Mixed -1 and 0: known candidate does not fit (and none fits), so preempt newest-first.
    const std::vector<RunningSlotCandidate> mixed_short = {
        {0, 100000, 100, -1},
        {1, 80000, 200, 0},
    };
    const std::vector<int> want = {1, 0};
    CHECK(preempt_order(90000, mixed_short) == want);
}

}  // namespace

int main() {
    test_empty();
    test_waits_when_longer_but_single_slot_fits();
    test_waits_if_any_single_running_slot_makes_room();
    test_preempts_newest_first_when_no_single_slot_fits();
    test_preempts_even_if_shorter_when_pool_fit_says_no();
    test_fallback_when_unknown();
    test_mixed_known_and_unknown();
    if (g_fail) return 1;
    std::printf("preempt_policy_test: ok\n");
    return 0;
}
