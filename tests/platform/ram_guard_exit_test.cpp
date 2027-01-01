// tests/platform/ram_guard_exit_test.cpp - a process that started the RAM guard ends with its own exit code. The
// guard's thread is detached and still runs while exit() destroys static-duration objects; an object constructed
// before all others, so destroyed after them, gives it time to sample during exit(). "paused": the guard is paused
// before main returns.
#include "basalt/platform/clock.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstring>
#include <thread>

namespace {

constexpr auto kSeveralRounds = std::chrono::milliseconds(500);   // the guard samples ten times a second

struct Last {
    ~Last() { std::this_thread::sleep_for(kSeveralRounds); }
};
#if defined(__GNUC__) || defined(__clang__)
__attribute__((init_priority(101)))
#endif
Last g_last;

}  // namespace

int main(int argc, char** argv) {
    basalt::platform::start_ram_guard(1);
    std::this_thread::sleep_for(kSeveralRounds / 2);
    if (argc > 1 && std::strcmp(argv[1], "paused") == 0) basalt::platform::ram_guard_pause(true);
    std::printf("ram_guard_exit_test: ok\n");
    return 0;
}
