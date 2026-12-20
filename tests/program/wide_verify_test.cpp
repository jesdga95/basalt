// tests/program/wide_verify_test.cpp - history proposal width under memory pressure.
#include "program/serve/wide_verify.hpp"

#include <cstdio>

int run_wide_verify_test() {
    using basalt::program::serve::WideVerify;
    int failed = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            ++failed;
        }
    };
    WideVerify policy;
    check(policy.rows(0, false) == 32, "full width before measurements");
    check(policy.rows(0, true) == 16 && policy.rows(1, true) == 16, "RAM guard narrows immediately");
    check(policy.rows(2, false) == 32, "RAM guard cleared");
    policy.observe(3, 10, true);
    policy.observe(4, 12, true);
    check(policy.rows(4, false) == 32, "ordinary host lookups keep full width");
    policy.observe(5, 100, false);
    check(policy.rows(5, false) == 32, "no host lookups");
    policy.observe(6, 100, true);
    for (int i = 6; i < 10; ++i) check(policy.rows(i, false) == 16, "bounded backoff");
    check(policy.rows(10, false) == 32 && policy.rows(10, true) == 16, "retry still respects RAM guard");
    policy.observe(11, 20, true);
    check(policy.rows(11, false) == 16, "stalls do not mask the next slow window");
    policy.observe(16, 11, true);
    check(policy.rows(16, false) == 32, "fast retry resumes full width");
    check(WideVerify{}.rows(0, false) == 32, "new request has its own state");
    return failed ? 1 : 0;
}
