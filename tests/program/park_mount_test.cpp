// tests/program/park_mount_test.cpp - a parked image's mount decision (header-only, CPU).
#include "program/serve/park_mount.hpp"

#include <cstdio>

using basalt::program::serve::parked_state_sized;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int run_park_mount_test() {
    check(parked_state_sized(100, 100), "a matching state size mounts");
    check(parked_state_sized(100, 0), "an unmeasurable size (the pool refused the probe) is not a mismatch");
    check(!parked_state_sized(100, 50), "a smaller runtime state is a mismatch");
    check(!parked_state_sized(50, 100), "a larger runtime state is a mismatch");
    return failures ? 1 : 0;
}
