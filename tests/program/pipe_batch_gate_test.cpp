// tests/program/pipe_batch_gate_test.cpp - a layer split's start says why its second chain for batch windows is off (CPU only).
#include "pipe_batch_gate.hpp"

#include <cstdio>
#include <cstring>

using namespace basalt::models::qwen4exp::generate;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

static PipeBatchStart base() {
    PipeBatchStart s;
    s.serve = true; s.multi_gpu = true; s.cards = 2; s.batch = 2; s.drafter = true; s.kv_batch_kernels = true;
    return s;
}

int main() {
    // two cards, two slots, a drafter: the chain is wanted and there is nothing to report
    CHECK(pipe_batch_wanted(base()));
    CHECK(pipe_batch_off_reason(base()) == nullptr);
    // --vision (the server's `vision: dynamic`) keeps it off and the start names the flag
    {
        PipeBatchStart s = base();
        s.vision_in_engine = true;
        CHECK(!pipe_batch_wanted(s));
        const char* why = pipe_batch_off_reason(s);
        CHECK(why != nullptr && std::strstr(why, "--vision") != nullptr);
        // --vision cpu handles pictures outside the engine. Text windows can still use both chains.
        s.vision_in_engine = false;
        CHECK(pipe_batch_wanted(s) && pipe_batch_off_reason(s) == nullptr);
    }
    // every other condition has its own reason
    {
        PipeBatchStart s = base(); s.drafter = false;
        CHECK(!pipe_batch_wanted(s) && pipe_batch_off_reason(s) != nullptr);
        s = base(); s.dmtp = true;
        CHECK(!pipe_batch_wanted(s) && pipe_batch_off_reason(s) != nullptr);
        s = base(); s.reproducible = true;
        CHECK(!pipe_batch_wanted(s) && pipe_batch_off_reason(s) != nullptr);
        s = base(); s.kv_batch_kernels = false;
        CHECK(!pipe_batch_wanted(s) && pipe_batch_off_reason(s) != nullptr);
    }
    // a start with no batch windows to pipeline stays silent: one slot, one card, three cards, no server
    {
        PipeBatchStart s = base(); s.vision_in_engine = true; s.batch = 1;
        CHECK(!pipe_batch_wanted(s) && pipe_batch_off_reason(s) == nullptr);
        s = base(); s.vision_in_engine = true; s.multi_gpu = false;
        CHECK(!pipe_batch_wanted(s) && pipe_batch_off_reason(s) == nullptr);
        s = base(); s.vision_in_engine = true; s.cards = 3;
        CHECK(!pipe_batch_wanted(s) && pipe_batch_off_reason(s) == nullptr);
        s = base(); s.vision_in_engine = true; s.serve = false;
        CHECK(!pipe_batch_wanted(s) && pipe_batch_off_reason(s) == nullptr);
    }
    if (g_fail != 0) return 1;
    std::printf("pipe_batch_gate_test: ok\n");
    return 0;
}
