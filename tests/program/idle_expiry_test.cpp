// tests/program/idle_expiry_test.cpp - when an idle conversation expires (idle_expiry.hpp): never with the setting off
// or before the conversation went idle, not before its limit, and from the limit on.
#include "idle_expiry.hpp"

#include "basalt/platform/clock.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

using basalt::program::serve::idle_expired_at;
using basalt::program::serve::idle_wall_seconds;
using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;
using std::chrono::seconds;

int main() {
    const Clock::time_point since = Clock::time_point{} + seconds(1000);

    // the wall seconds since it went idle; a conversation never idle has none
    CHECK(idle_wall_seconds(since, since + seconds(90)) == 90.0);
    CHECK(idle_wall_seconds(Clock::time_point{}, since + seconds(90)) == 0.0);

    // the setting off (0) or negative: never expires
    CHECK(!idle_expired_at(since, since + seconds(1000000), 0));
    CHECK(!idle_expired_at(since, since + seconds(1000000), -5));

    // a conversation that never went idle never expires
    CHECK(!idle_expired_at(Clock::time_point{}, since + seconds(1000000), 60));

    // before the limit it stays; at and past it, it expires
    CHECK(!idle_expired_at(since, since + seconds(59), 60));
    CHECK(!idle_expired_at(since, since + seconds(60) - milliseconds(1), 60));
    CHECK(idle_expired_at(since, since + seconds(60), 60));
    CHECK(idle_expired_at(since, since + seconds(3600), 60));

    // a new turn moves `since`: the same `now` no longer counts as expired
    const Clock::time_point now = since + seconds(120);
    CHECK(idle_expired_at(since, now, 60));
    CHECK(!idle_expired_at(now - seconds(10), now, 60));

    if (g_fail == 0) std::printf("idle_expiry_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
