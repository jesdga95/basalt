// tests/models/qwen4exp/ring_drain_watch_test.cpp - the detection-only ring-drain tripwire's state machine: the first
// window and a steady launch/drain sequence are silent, a launch before the previous window drained flags once and
// latches, and the latch re-arms once the rings drain (host only, no GPU).
#include "basalt/models/qwen4exp/decode/ring_drain_watch.hpp"

#include <cstdio>

using namespace basalt;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using core::RingDrainWatch;

    {
        RingDrainWatch w;
        check(!w.undrained(), "a fresh watch is not undrained");
        check(!w.note_launch(), "the first window launches silently");
    }
    {
        RingDrainWatch w;
        check(!w.note_launch(), "window 1 launches silently");
        w.note_drain();
        check(!w.note_launch(), "window 2 after window 1 drained launches silently");
        w.note_drain();
        check(!w.note_launch(), "window 3 launches silently");
        check(!w.undrained(), "a steady launch/drain sequence is never undrained");
    }
    {
        RingDrainWatch w;
        check(!w.note_launch(), "window 1 launches silently");
        check(w.note_launch(), "window 2 before window 1 drained flags");
        check(!w.note_launch(), "window 3 latches: one warning per stall episode");
    }
    {
        RingDrainWatch w;
        check(!w.note_launch(), "window 1 launches silently");
        check(w.note_launch(), "window 2 before window 1 drained flags");
        w.note_drain();
        check(!w.note_launch(), "window 3 after the rings drain launches silently");
        check(w.note_launch(), "window 4 before window 3 drained flags again: the latch re-armed");
    }
    {
        RingDrainWatch w;
        check(!w.undrained(), "a fresh watch is not undrained");
        w.note_launch();
        check(!w.undrained(), "the first window alone is not undrained");
        w.note_launch();
        check(w.undrained(), "a second window before the first drained is undrained");
        w.note_drain();
        check(!w.undrained(), "once drained it is no longer undrained");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}