// tests/program/first_token_timing_test.cpp - the phase accounting of a request's time to its first token
// (src/program/serve/first_token_timing.hpp): every mark charges the span since the previous one to one phase, the
// phases sum to the total, the first token closes the clock once, and the log text names every phase. CPU only.
#include "first_token_timing.hpp"

#include "basalt/platform/clock.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace {
using basalt::program::serve::FirstTokenTiming;
using Clock = FirstTokenTiming::Clock;

int failures = 0;
void check(bool ok, const std::string& what, const std::string& got = "") {
    std::printf("first_token_timing %-58s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) std::printf("  got: [%s]\n", got.c_str());
    failures |= !ok;
}

Clock::time_point at(const Clock::time_point t0, int ms) { return t0 + std::chrono::milliseconds(ms); }
bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }
}  // namespace

int main() {
    const Clock::time_point t0{};
    {
        // A cold read: match, KV room, the chunks, the tail windows and their commit, then the decode's first window.
        FirstTokenTiming t(t0);
        t.mark(FirstTokenTiming::Match, at(t0, 2));
        t.mark(FirstTokenTiming::Kv, at(t0, 5));
        t.mark(FirstTokenTiming::Other, at(t0, 6));
        t.mark(FirstTokenTiming::Read, at(t0, 806));
        t.mark(FirstTokenTiming::Windows, at(t0, 836));
        ++t.windows;
        t.mark(FirstTokenTiming::Commit, at(t0, 837));
        t.mark(FirstTokenTiming::Setup, at(t0, 840));
        t.first_token(at(t0, 860));
        check(near(t.ms[FirstTokenTiming::Read], 800.0), "a mark charges the span since the last one",
              std::to_string(t.ms[FirstTokenTiming::Read]));
        check(near(t.total_ms(), 860.0), "the phases sum to the time to the first token", std::to_string(t.total_ms()));
        check(t.emitted && near(t.ms[FirstTokenTiming::First], 20.0), "the first token closes the first window",
              std::to_string(t.ms[FirstTokenTiming::First]));
        t.first_token(at(t0, 900));
        check(near(t.total_ms(), 860.0), "a later token changes nothing", std::to_string(t.total_ms()));
        const std::string want =
            "to the first token 860 ms: wait 0.0, match 2.0, ram 0.0, disk 0.0, park 0.0, restore 0.0, kv 3.0, read 800.0, "
            "slots 0.0, windows 30.0 (1), commit 1.0, checkpoint 0.0, prompt end 0.0, other 1.0; decode setup 3.0, "
            "first window 20.0";
        check(t.line() == want, "the log text names every phase", t.line());
    }
    {
        // A restored prefix: a parked conversation mounted, a short tail read, its first token from a batch slot.
        FirstTokenTiming t(t0);
        t.mark(FirstTokenTiming::Wait, at(t0, 1));
        t.mark(FirstTokenTiming::Park, at(t0, 41));
        t.mark(FirstTokenTiming::Restore, at(t0, 161));
        t.mark(FirstTokenTiming::Checkpoint, at(t0, 163));
        t.mark(FirstTokenTiming::Other, at(t0, 170));
        t.first_token(at(t0, 185));
        check(near(t.ms[FirstTokenTiming::Restore], 120.0) && near(t.ms[FirstTokenTiming::Park], 40.0),
              "restore and park are their own phases", t.line());
        check(near(t.total_ms(), 185.0), "a slot's first token closes the total", std::to_string(t.total_ms()));
    }
    {
        // Two marks of one phase add up; no mark before the first token leaves the total open.
        FirstTokenTiming t(t0);
        t.mark(FirstTokenTiming::Read, at(t0, 10));
        t.mark(FirstTokenTiming::Slots, at(t0, 15));
        t.mark(FirstTokenTiming::Read, at(t0, 25));
        check(near(t.ms[FirstTokenTiming::Read], 20.0), "a phase marked twice adds both spans",
              std::to_string(t.ms[FirstTokenTiming::Read]));
        check(!t.emitted, "no token yet: the pass logs nothing");
    }
    std::printf(failures ? "first_token_timing: FAILED\n" : "first_token_timing: all ok\n");
    return failures ? 1 : 0;
}
