// tests/program/idle_yield_policy_test.cpp - pure idle-conversation ordering for KV pool yields (CPU only).
#include "idle_yield_policy.hpp"

#include <cstdio>
#include <set>
#include <vector>

using basalt::program::serve::IdleYieldCandidate;
using basalt::program::serve::IdleYieldPlan;
using basalt::program::serve::plan_idle_yield;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

void test_empty() {
    const IdleYieldPlan p = plan_idle_yield({}, 100.0, 15.0);
    CHECK(p.ripe.empty());
    CHECK(p.drop.empty());
    CHECK(p.preempt.empty());
}

void test_grace_boundary_and_ordering() {
    // now = 100.0, grace = 15.0 => ripe iff idle_busy <= 85.0 or expired
    const std::vector<IdleYieldCandidate> cands = {
        {0, 85.0, 100, false, false},    // exact grace boundary => ripe
        {1, 80.0, 500, false, false},    // older ripe => before slot 0
        {2, 85.1, 200, false, false},    // just inside grace => preempt
        {3, 95.0, 4000, false, false},   // newest unripe, largest KV => first in preempt
        {4, 90.0, 200, false, false},    // same KV as slot 2, newer => after slot 2
    };
    const IdleYieldPlan p = plan_idle_yield(cands, 100.0, 15.0);
    CHECK((p.ripe == std::vector<int>{1, 0}));
    CHECK((p.preempt == std::vector<int>{3, 2, 4}));
}

void test_park_refused_and_expired() {
    const std::vector<IdleYieldCandidate> cands = {
        {0, 70.0, 1000, false, true},   // ripe but park_refused => skipped
        {1, 95.0, 5000, false, true},   // unripe and park_refused => skipped
        {2, 99.0, 100, true, true},     // expired overrides both grace and park_refused => ripe
        {3, 98.0, 100, true, false},    // expired older => before slot 2 in ripe
        {-1, 96.0, 3000, false, false}, // solo session unripe => preempt
    };
    const IdleYieldPlan p = plan_idle_yield(cands, 100.0, 15.0);
    CHECK((p.ripe == std::vector<int>{3, 2}));
    CHECK((p.preempt == std::vector<int>{-1}));
}

void test_stable_ties_and_disjointness() {
    const std::vector<IdleYieldCandidate> cands = {
        {4, 92.0, 1024, false, false},
        {2, 92.0, 1024, false, false},
        {5, 92.0, 2048, false, false},
        {1, 50.0, 512, false, false},
        {3, 50.0, 4096, false, false},
        {0, 91.0, 1024, false, false},
    };
    const IdleYieldPlan p = plan_idle_yield(cands, 100.0, 15.0);
    CHECK((p.ripe == std::vector<int>{1, 3}));
    CHECK((p.preempt == std::vector<int>{5, 0, 4, 2}));
    std::set<int> seen;
    for (int s : p.ripe) CHECK(seen.insert(s).second);
    for (int s : p.preempt) CHECK(seen.insert(s).second);
    CHECK(seen.size() == cands.size());
}

void test_drop_due_partition_and_ordering() {
    const std::vector<IdleYieldCandidate> cands = {
        {0, 60.0, 8000, false, true, true},   // permanently refused + drop_due, newer => second in drop
        {1, 30.0, 4000, false, true, true},   // permanently refused + drop_due, older => first in drop
        {2, 20.0, 9000, false, true, false},  // refused but not yet drop_due => skipped
        {3, 70.0, 1000, false, false, false}, // normal ripe => ripe (tried before drop)
        {4, 80.0, 2000, true, true, true},    // expired => ripe (not drop)
        {-1, 95.0, 500, false, false, false}, // unripe => preempt
    };
    const IdleYieldPlan p = plan_idle_yield(cands, 100.0, 15.0);
    CHECK((p.ripe == std::vector<int>{3, 4}));
    CHECK((p.drop == std::vector<int>{1, 0}));
    CHECK((p.preempt == std::vector<int>{-1}));
    std::set<int> seen;
    for (int s : p.ripe) CHECK(seen.insert(s).second);
    for (int s : p.drop) CHECK(seen.insert(s).second);
    for (int s : p.preempt) CHECK(seen.insert(s).second);
    CHECK(seen.size() == 5);
}

}  // namespace

int main() {
    test_empty();
    test_grace_boundary_and_ordering();
    test_park_refused_and_expired();
    test_stable_ties_and_disjointness();
    test_drop_due_partition_and_ordering();
    if (g_fail) return 1;
    std::printf("idle_yield_policy_test: ok\n");
    return 0;
}
