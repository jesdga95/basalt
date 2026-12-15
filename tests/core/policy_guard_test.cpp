#include "basalt/core/policy_guard.hpp"

#include <cstdio>

namespace {

int failures = 0;
void check(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void baseline(basalt::core::PolicyGuard& guard) {
    check(guard.observe(32000000, 32, 100000, 4), "baseline remains active");
}

}  // namespace

int main() {
    basalt::core::PolicyGuard guard;
    check(guard.observe(1, 1, 1, 100), "disabled guard always remains active");
    guard.set_enabled(true);
    baseline(guard);
    baseline(guard);
    check(guard.observe(48000000, 32, 720000, 4), "first degraded window only records a strike");
    check(!guard.observe(48000000, 32, 720000, 4), "second consecutive degraded window falls back");
    check(guard.fallbacks() == 1, "fallback is counted once");
    check(!guard.observe(32000000, 32, 100000, 4), "fallback is sticky");
    guard.reset();
    check(guard.active(), "request reset re-arms the policy");
    baseline(guard);
    baseline(guard);
    check(guard.observe(48000000, 32, 720000, 4), "isolated degradation starts a strike");
    check(guard.observe(32000000, 32, 100000, 4), "recovery clears the strike");
    check(guard.observe(48000000, 32, 720000, 4), "new degradation starts one strike");
    check(guard.active(), "isolated degradation does not fall back");
    guard.set_enabled(true);
    baseline(guard);
    baseline(guard);
    check(guard.observe(60000000, 32, 100000, 8), "read-rate degradation starts a strike");
    check(!guard.observe(60000000, 32, 100000, 8), "persistent read-rate degradation falls back");
    guard.reset();
    for (int i = 0; i < 6; ++i) baseline(guard);
    check(guard.observe(48000000, 32, 720000, 4), "ring history preserves the first strike");
    check(!guard.observe(48000000, 32, 720000, 4), "ring history preserves the second strike");
    if (failures == 0) std::puts("policy_guard_test: OK");
    return failures != 0;
}
