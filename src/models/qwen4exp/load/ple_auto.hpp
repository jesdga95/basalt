#pragma once

#include "basalt/model/memory_plan.hpp"

namespace basalt::models::qwen4exp {

// Use the same pack reads and memory snapshot for each candidate. A RAM table also
// costs device mapping space, so ask for its own plan before committing to it.
template <class Plan>
model::MemoryPlan plan_auto_ple(const model::MemoryAsk& ask, uint64_t reserve, bool unified, Plan plan) {
    auto trial = ask;
    auto run = [&](const char* mode) {
        trial.req.ple_io = mode;
        model::MemoryPlan p;
        plan(trial, p);
        return p;
    };
    if (unified) return run("direct");
    const auto fits = [&](const model::MemoryPlan& p) {
        return p.reason.empty() && p.why.empty() && reserve <= ask.host_available &&
               p.host.total() <= ask.host_available - reserve;
    };
    if (ask.cards.size() == 1) {
        auto gpu = run("vram");
        if (fits(gpu) && gpu.cards.size() == 1 && gpu.cards.front().ple) {
            model::settle(gpu);
            if (gpu.verdict == "fits") return gpu;
        }
    }
    auto ram = run("ram");
    if (ram.host.ple && fits(ram) && reserve <= ask.optional_pin_room &&
        ram.host.total() <= ask.optional_pin_room - reserve) return ram;
    return run("direct");
}

}  // namespace basalt::models::qwen4exp
