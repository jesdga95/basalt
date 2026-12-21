// tests/models/mistral5/native_fp4_rules_test.cpp - CPU validation of the native FP4 prompt path's local A/B value
// parsing (unknown values are a hard error, not a silent W4A8 fallback) and its clamp rule (clamp > 0 required).
#include "models/mistral5/native_fp4.hpp"

#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>

using basalt::models::mistral5::native_fp4_plane_scale;
using basalt::models::mistral5::parse_native_fp4_mode;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int main() {
    // off and unset values
    for (const char* v : {static_cast<const char*>(nullptr), "", "0", "off", "false"})
        CHECK(parse_native_fp4_mode(v) == 0);
    // native two-term default (truthy switches, including the historical =1 and explicit =2)
    for (const char* v : {"1", "2", "on", "true", "yes", "two", "two-term", "2term"})
        CHECK(parse_native_fp4_mode(v) == 2);
    // one-term is an explicit opt-in only
    for (const char* v : {"one", "one-term", "1term", "single"})
        CHECK(parse_native_fp4_mode(v) == 1);
    // any other value is invalid and must be rejected at startup instead of silently falling back to W4A8
    for (const char* v : {"3", "-1", "banana", "ONE", " 1", "1 ", "00", "0x1", "yes-no", "enabled"})
        CHECK(parse_native_fp4_mode(v) == -1);

    // clamp > 0 is required; non-positive and non-finite clamps yield 0 so the prompt path refuses them
    const float good = native_fp4_plane_scale(16.0f);
    CHECK(good > 0.0f);
    CHECK(std::fabs(good - (16.0f * 16.0f) / (6.0f * 448.0f)) < 1e-9f);
    CHECK(native_fp4_plane_scale(0.0f) == 0.0f);
    CHECK(native_fp4_plane_scale(-1.0f) == 0.0f);
    CHECK(native_fp4_plane_scale(std::numeric_limits<float>::infinity()) == 0.0f);
    CHECK(native_fp4_plane_scale(std::numeric_limits<float>::quiet_NaN()) == 0.0f);
    CHECK(native_fp4_plane_scale(0.5f) > 0.0f);

    if (g_fail) {
        std::printf("native_fp4_rules_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("native_fp4_rules_test: PASS\n");
    return 0;
}
