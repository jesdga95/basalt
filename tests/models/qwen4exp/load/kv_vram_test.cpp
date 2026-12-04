// tests/models/qwen4exp/load/kv_vram_test.cpp - when a peer run may be loaded as a resident layer split.
// The fit itself is the load's split cut; it needs the pack and the cards, so this checks only the gate.
#include "models/qwen4exp/load/kv_vram.hpp"

#include <cstdint>
#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::models::qwen4exp::engine_local::kv_vram_split_candidate;
    const int64_t resident = 32768;
    const int64_t context = 1048576;
    check(kv_vram_split_candidate(true, 3, resident, context, false, true, true, false), "a streamed peer run with a profile");
    check(!kv_vram_split_candidate(false, 3, resident, context, false, true, true, false), "already a split, or one card's mode");
    check(!kv_vram_split_candidate(true, 1, resident, context, false, true, true, false), "one card has nowhere to put the rest");
    check(!kv_vram_split_candidate(true, 3, 0, context, false, true, true, false), "a resident cache is already in VRAM");
    check(!kv_vram_split_candidate(true, 3, context, context, false, true, true, false), "the resident cap already covers the context");
    check(!kv_vram_split_candidate(true, 3, resident, context, true, true, true, false), "a dense model has no layer split");
    check(!kv_vram_split_candidate(true, 3, resident, context, false, false, true, false), "a split across GPUs needs a profile");
    check(!kv_vram_split_candidate(true, 3, resident, context, false, true, false, false), "a layer split runs with the server");
    check(!kv_vram_split_candidate(true, 3, resident, context, false, true, true, true), "DFlash 2 reads the whole stack on one card");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
