// tests/program/stay_awake_sync_test.cpp - the stay-awake guard's sync decisions (stay_awake_sync.hpp): nothing
// while disabled, release on SLEEP, re-acquire on WAKE, the unchanged-flip no-op that makes a request without a
// WAKE after a refused initial acquire a no-op, and a warn on every refused cycle.
#include "stay_awake_sync.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

using basalt::program::serve::set_asleep;
using basalt::program::serve::sync_stay_awake;

namespace {

// the guard's steps, recording what ran, in order; `grant` is whether the OS grants an acquire
struct Steps {
    bool enabled_flag = true;
    bool asleep_flag = false;
    bool guard_held = false;
    bool grant = true;
    std::vector<std::string> ran;
    bool enabled() const { return enabled_flag; }
    bool asleep() const { return asleep_flag; }
    void write_asleep(bool next) { asleep_flag = next; ran.push_back("write asleep"); }
    bool held() const { return guard_held; }
    void release() { ran.push_back("release"); guard_held = false; }
    bool acquire() {
        ran.push_back("acquire");
        if (!grant) return false;
        guard_held = true;
        return true;
    }
    void granted() { ran.push_back("granted"); }
    void refused() { ran.push_back("refused"); }
};

using Ran = std::vector<std::string>;

}  // namespace

int main() {
    {   // disabled: the state flips, the guard hears nothing -- no release, no acquire, no log
        Steps s;
        s.enabled_flag = false;
        set_asleep(s, true);
        CHECK(s.asleep());
        set_asleep(s, false);
        sync_stay_awake(s);
        CHECK((s.ran == Ran{"write asleep", "write asleep"}));
    }
    {   // a sync while asleep releases even with no guard held (the guard's release is idempotent)
        Steps s;
        s.asleep_flag = true;
        sync_stay_awake(s);
        CHECK((s.ran == Ran{"release"}));
    }
    {   // init: awake without a guard -- the acquire and its info line; a sync while held asks nothing more
        Steps s;
        sync_stay_awake(s);
        CHECK(s.held());
        sync_stay_awake(s);
        CHECK((s.ran == Ran{"acquire", "granted"}));
    }
    {   // a SLEEP releases the guard, a WAKE asks for it again
        Steps s;
        sync_stay_awake(s);
        set_asleep(s, true);
        CHECK(s.asleep() && !s.held());
        set_asleep(s, false);
        CHECK(!s.asleep() && s.held());
        CHECK((s.ran == Ran{"acquire", "granted", "write asleep", "release", "write asleep", "acquire", "granted"}));
    }
    {   // a SLEEP with no guard held still releases: the sync's release branch is unconditional while asleep
        Steps s;
        set_asleep(s, true);
        CHECK((s.ran == Ran{"write asleep", "release"}));
    }
    {   // an unchanged flip is a no-op: a second SLEEP answers nothing
        Steps s;
        sync_stay_awake(s);
        set_asleep(s, true);
        set_asleep(s, true);
        CHECK((s.ran == Ran{"acquire", "granted", "write asleep", "release"}));
    }
    {   // a refused initial acquire: the request without a WAKE re-acquires nothing -- the unchanged flip is a no-op,
        // and the retry waits for a real SLEEP->WAKE cycle, whose acquire warns again (bounded by how often the user
        // sleeps and wakes)
        Steps s;
        s.grant = false;
        sync_stay_awake(s);      // init: refused, warned
        set_asleep(s, false);    // a request without a WAKE: asleep already false -- nothing
        set_asleep(s, true);     // SLEEP: released (nothing was held)
        set_asleep(s, false);    // WAKE: the re-acquire, refused again, warned again
        CHECK(!s.held());
        CHECK((s.ran == Ran{"acquire", "refused", "write asleep", "release", "write asleep", "acquire", "refused"}));
    }
    {   // a later cycle can be granted: the WAKE's acquire succeeds and logs
        Steps s;
        s.grant = false;
        sync_stay_awake(s);
        s.grant = true;
        set_asleep(s, true);
        set_asleep(s, false);
        CHECK(s.held());
        CHECK((s.ran == Ran{"acquire", "refused", "write asleep", "release", "write asleep", "acquire", "granted"}));
    }
    if (g_fail) return 1;
    std::printf("stay_awake_sync_test: ok\n");
    return 0;
}
