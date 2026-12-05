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
    check(kv_vram_split_candidate(true, 3, resident, context, false, true, true), "a streamed peer run with a profile");
    check(!kv_vram_split_candidate(false, 3, resident, context, false, true, true), "already a split, or one card's mode");
    check(!kv_vram_split_candidate(true, 1, resident, context, false, true, true), "one card has nowhere to put the rest");
    check(!kv_vram_split_candidate(true, 3, 0, context, false, true, true), "a resident cache is already in VRAM");
    check(!kv_vram_split_candidate(true, 3, context, context, false, true, true), "the resident cap already covers the context");
    check(!kv_vram_split_candidate(true, 3, resident, context, true, true, true), "a dense model has no layer split");
    check(!kv_vram_split_candidate(true, 3, resident, context, false, false, true), "a split across GPUs needs a profile");
    check(!kv_vram_split_candidate(true, 3, resident, context, false, true, false), "a layer split runs with the server");
    using basalt::models::qwen4exp::engine_local::kv_vram_stage_link;
    check(!kv_vram_stage_link(1.8), "a layer stage needs a full link");
    check(kv_vram_stage_link(20.0), "20 GB/s is a full link");
    check(kv_vram_stage_link(28.7), "a faster link is a stage");
    check(kv_vram_stage_link(0.0) && kv_vram_stage_link(-1.0), "a failed probe keeps the card");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
