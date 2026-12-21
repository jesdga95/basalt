// tests/models/mistral5/native_fp4_rules_test.cpp - CPU validation of the native FP4 prompt path's local A/B value
// parsing: unknown values are a hard error, not a silent W4A8 fallback.
#include "models/mistral5/native_fp4.hpp"

#include <initializer_list>
#include <cstdio>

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

    if (g_fail) {
        std::printf("native_fp4_rules_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("native_fp4_rules_test: PASS\n");
    return 0;
}
