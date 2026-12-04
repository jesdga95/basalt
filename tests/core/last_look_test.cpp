// tests/core/last_look_test.cpp - the last-look hook of core/progress.hpp: with nothing registered last_look runs
// nothing and does not spend the once flag, a registered function runs exactly once, on one reason, across threads
// released together and across every later call, and after that take_last_look loses for every caller.  end_engine is
// not called here: it exits the process.
#include "basalt/core/progress.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

using namespace basalt::core;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

std::atomic<int> g_calls{0};
char g_why[64] = "";

/// one distinct reason per racing thread, so the winner's is identifiable in g_why
constexpr int kRacers = 8;
const char* const kRacer_why[kRacers] = {"r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"};

void look(const char* why) {
    g_calls.fetch_add(1, std::memory_order_relaxed);
    std::snprintf(g_why, sizeof(g_why), "%s", why);
}

}  // namespace

int main() {
    // nothing registered: last_look runs nothing, and with nothing to run it does not spend the once flag
    last_look("stall");
    CHECK(g_calls.load() == 0);

    // eight threads held on a start flag and released together, each with its own reason: the losers of the exchange
    // return at once and the function still runs exactly once, on one racer's reason, so no second dump starts next
    // to the first and no other caller's reason is mixed into it
    last_look_fn().store(&look);
    std::atomic<bool> go{false};
    std::vector<std::thread> racers;
    for (int i = 0; i < kRacers; ++i)
        racers.emplace_back([&go, why = kRacer_why[i]] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            last_look(why);
        });
    go.store(true, std::memory_order_release);
    for (std::thread& t : racers) t.join();
    CHECK(g_calls.load() == 1);
    bool winner = false;
    for (const char* why : kRacer_why) winner = winner || std::strcmp(g_why, why) == 0;
    CHECK(winner);   // exactly one racer's reason: the winner's

    // a later call runs it no more: the flag is spent, and take_last_look loses for every caller, dump or exit
    last_look("error");
    CHECK(g_calls.load() == 1);
    CHECK(std::strcmp(g_why, "error") != 0);   // still the winner's reason: the later call never ran the function
    CHECK(!take_last_look());

    return g_fail == 0 ? 0 : 1;
}
