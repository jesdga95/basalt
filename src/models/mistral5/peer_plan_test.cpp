#include "peer_plan.hpp"

#include <cstdio>
#include <limits>

using namespace basalt::models::mistral5::asym;

int main() {
    int failures = 0;
    const auto test = [&](bool ok, const char* message) {
        if (!ok) {
            std::printf("FAIL %s\n", message);
            ++failures;
        }
    };
    test(median({1, 200, 2}) == 2 && median({4, 3, 2}) == 3, "one slow sample");
    test(median({1, 0, 2}) == 0 && median({1, std::numeric_limits<float>::quiet_NaN(), 2}) == 0,
         "invalid calibration is unusable");
    Profile p{};
    p.local = 100;
    p.split = {108, 107, 105, 104, 103, 99};
    test(!p.choose(false) && !p.choose(true), "prefer local on a slow link or a marginal win");
    p.split = {92, 82, 77, 80, 90, 99};
    test(p.choose(false) == 3072 && p.choose(true) == 3072, "interior minimum");
    p.split = {91, 87, 83, 82, 81, 80};
    test(p.choose(false) == 4608 && p.choose(true) == 3584, "keep helper headroom on routed blocks");
    p.split = {81, 0, 0, 0, 0, 0};
    test(p.choose(false) == 2048, "one size fits");
    p.local = 0;
    test(p.choose(false) == 0, "missing local reference");
    for (int i = 0; i < cuts; ++i) {
        Profile q{};
        q.local = 100;
        q.split[i] = 50;
        test(q.choose(false) == cut(i) && q.choose(true) == cut(i), "every supported boundary");
        test(cut(i) % 16 == 0 && cut(i) >= 2048 && cut(i) <= 4608, "aligned suffix");
        test(output_width(cut(i)) >= input && output_width(cut(i)) >= cut(i), "shared output fits both operations");
        const auto bytes = helper_bytes(cut(i));
        test(fit(bytes) == cut(i) && fit(bytes - 1) == (i ? cut(i - 1) : 0), "budget boundary");
    }
    for (int mib = -1; mib <= 2048; ++mib) {
        const auto free = helper_bytes(cut(3));
        const int chosen = capacity(mib, free);
        test(chosen <= cut(3) && (chosen == 0 || helper_bytes(chosen) <= (size_t(mib) << 20)),
             "never exceed the configured budget or the available bytes");
    }
    test(!capacity(-1, ~size_t(0)) && !capacity(600, ~size_t(0)) && capacity(1280, ~size_t(0)) == 4608,
         "small and large reservations");
    test(fit(0) == 0 && fit(~size_t(0)) == 4608, "no unsigned wraparound");
    test(!use_helper(0, 10) && !use_helper(10, 0) && use_helper(100, 91), "dense selection");
    if (!failures) std::puts("peer projection plan passed");
    return failures ? 1 : 0;
}
