// tests/platform/memory_test_fixture.hpp - what the split memory_test translation units share.
#pragma once

#include <cstdint>

namespace memory_test {
inline uint64_t gib(double g) { return (uint64_t) (g * 1073741824.0); }

int cgroup_reserve_cases();
int commit_cases();
int hugepages_hint_cases();
int thp_defrag_cases();
int thp_budget_cases();
int collapse_cases();
int working_set_ledger_cases();
}  // namespace memory_test
