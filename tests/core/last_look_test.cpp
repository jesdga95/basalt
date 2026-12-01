// tests/core/last_look_test.cpp - the last-look hook of core/progress.hpp: with nothing registered last_look runs
// nothing, a registered function runs exactly once across two calls and across two racing threads, and after that
// take_last_look loses for every caller.  end_engine is not called here: it exits the process.
#include "basalt/core/progress.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>

using namespace basalt::core;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

std::atomic<int> g_calls{0};
char g_why[64] = "";

void look(const char* why) {
    g_calls.fetch_add(1, std::memory_order_relaxed);
    std::snprintf(g_why, sizeof(g_why), "%s", why);
}

}  // namespace

int main() {
    // nothing registered: last_look runs nothing, and with nothing to run it does not spend the once flag
    last_look("stall");
    CHECK(g_calls.load() == 0);

    // a registered function: two calls on one thread run it exactly once, with the first call's reason
    last_look_fn().store(&look);
    last_look("stall");
    last_look("error");
    CHECK(g_calls.load() == 1);
    CHECK(std::strcmp(g_why, "stall") == 0);

    // two threads racing: the loser of the exchange returns at once and the function still runs exactly once,
    // so no second dump starts next to the first
    std::thread a([] { last_look("stall"); });
    std::thread b([] { last_look("error"); });
    a.join();
    b.join();
    CHECK(g_calls.load() == 1);
    CHECK(std::strcmp(g_why, "stall") == 0);
    CHECK(!take_last_look());   // the flag is spent: every later caller, dump or exit, loses

    return g_fail == 0 ? 0 : 1;
}
