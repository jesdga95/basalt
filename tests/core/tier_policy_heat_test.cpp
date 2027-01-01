// tests/core/tier_policy_heat_test.cpp - continuous exponential-decay heat and hysteresis policy tests.
#include "basalt/core/tier_policy.hpp"

#include <cmath>
#include <cstdio>

using namespace basalt::core::policy;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

int main() {
    // continuous exponential heat decay, relative+additive hysteresis, and subnormal flush-to-zero
    float h1[3] = {10.0f, 1.0f, 2e-6f};
    decay_heat(h1, 3, 64, 64);
    CHECK(std::abs(h1[0] - 5.0f) < 1e-5f);
    CHECK(std::abs(h1[1] - 0.5f) < 1e-5f);
    CHECK(h1[2] == 1e-6f || h1[2] == 0.0f);   // boundary at kHeatZeroFloor
    decay_heat(h1, 3, 64, 64);
    CHECK(h1[2] == 0.0f);                      // flushed below kHeatZeroFloor, no subnormals

    // window-size invariance: 4 single-token decays match one 4-token window decay
    float a = 12.0f, b = 12.0f;
    for (int i = 0; i < 4; ++i) decay_heat(&a, 1, 1, 64);
    decay_heat(&b, 1, 4, 64);
    CHECK(std::abs(a - b) < 1e-5f);

    // no-op guards and extreme underflow
    float keep = 3.5f;
    decay_heat(nullptr, 4, 4, 64);
    decay_heat(&keep, 1, 0, 64);
    decay_heat(&keep, 1, -2, 64);
    decay_heat(&keep, 1, 4, 0);
    decay_heat(&keep, 1, 4, -8);
    CHECK(keep == 3.5f);
    decay_heat(&keep, 1, 100000, 64);
    CHECK(keep == 0.0f);

    // relative+additive hysteresis (cand >= victim * scale + floor)
    CHECK(!heat_admits(2.2f, 1.0f, 1.25f, 1.0f));    // needs 2.25
    CHECK(heat_admits(2.26f, 1.0f, 1.25f, 1.0f));
    CHECK(!heat_admits(0.99f, 0.0f, 1.25f, 1.0f));   // below admit_floor = 1.0
    CHECK(heat_admits(1.0f, 0.0f, 1.25f, 1.0f));     // meets admit_floor = 1.0
    CHECK(!heat_admits(2.4f, 2.0f, 1.25f, 0.0f));    // ratio-only (floor == 0)
    CHECK(heat_admits(2.5f, 2.0f, 1.25f, 0.0f));
    CHECK(!heat_admits(2.9f, 2.0f, 0.0f, 1.0f));     // floor-only (scale defaults to 1.0)
    CHECK(heat_admits(3.0f, 2.0f, 0.0f, 1.0f));
    CHECK(!heat_admits(2.4f, 2.0f, 1.25f, -5.0f));   // negative floor clamps to 0.0
    CHECK(heat_admits(2.5f, 2.0f, 1.25f, -5.0f));

    if (g_fail) return 1;
    std::printf("tier_policy_heat_test: ok\n");
    return 0;
}
