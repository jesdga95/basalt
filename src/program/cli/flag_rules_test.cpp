// src/program/cli/flag_rules_test.cpp - the shared flag rules (no GPU).
#include "basalt/program/flag_rules.hpp"

#include <cstdio>

using namespace basalt::program;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%-60s %s\n", what, ok ? "ok" : "FAIL");
        failures += !ok;
    };
    for (bool serve : {false, true})
        for (bool pooled : {false, true})
            check(resolve_batch_slots(1, serve, pooled) == resolve_batch_slots(0, serve, pooled),
                  "--max-running 1 resolves as unset");
    check(resolve_batch_slots(0, true, true) == 1, "unset, served, pooled: one slot");
    check(resolve_batch_slots(0, true, false) == 0, "unset, served, not pooled: the solo session");
    check(resolve_batch_slots(0, false, true) == 0, "unset, not served: no slots");
    check(resolve_batch_slots(2, true, false) == 2 && resolve_batch_slots(64, true, true) == 64, "2 or more are that many slots");
    // --vram-reserve-mib: one rule, a model's default and floor
    using How = VramReserve::How;
    {
        const VramReserve r = resolve_vram_reserve(false, 700, 1024, 0);
        check(r.mib == 1024 && r.how == How::Default, "unset: the model's default spare, whatever the option's value");
    }
    check(resolve_vram_reserve(true, 500, 1024, 0).mib == 500 && resolve_vram_reserve(true, 500, 1536, 0).mib == 500,
          "given 500: kept on models with a larger default");
    check(resolve_vram_reserve(true, 0, 1024, 0).mib == 0 && resolve_vram_reserve(true, 0, 1024, 0).how == How::Given,
          "given 0 without a floor: kept");
    check(resolve_vram_reserve(true, 4096, 1024, 128).mib == 4096, "given above the default: kept");
    {
        const VramReserve r = resolve_vram_reserve(true, 0, 1024, 128);
        check(r.mib == 128 && r.how == How::Raised && r.asked == 0 && r.floor == 128, "given 0 under a floor of 128: raised to it");
    }
    check(resolve_vram_reserve(true, 128, 1024, 128).how == How::Given, "given at the floor: kept as given");
    check(resolve_vram_reserve(true, -5, 1024, 0).mib == 0, "given negative: 0");
    check(resolve_vram_reserve(false, 0, 0, 512).mib == 512, "a default under the floor: raised");
    check(resolve_vram_reserve(true, 500, 1024, 256).mib == 500, "Jay's 500 clears a 256 floor");
    check(vram_reserve_line(resolve_vram_reserve(true, 500, 1024, 0)) == "500 MiB (--vram-reserve-mib)", "log line, given");
    check(vram_reserve_line(resolve_vram_reserve(false, 0, 1024, 0)) == "1024 MiB (the model's default)", "log line, default");
    check(vram_reserve_line(resolve_vram_reserve(true, 0, 1024, 128)).find("raised to it") != std::string::npos, "log line, raised");
    const std::string reserve = "With --expert-cache auto, try raising --vram-reserve-mib";
    check(low_vram_advice(0) == reserve && low_vram_advice(1) == reserve, "solo and pooled single slot: reserve advice only");
    check(low_vram_advice(2) == "With 2 slots loaded, try --max-running 1 first. " + reserve, "two slots: suggest one first");
    check(low_vram_advice(3) == "With 3 slots loaded, try --max-running 2 first. " + reserve, "three slots: suggest two first");
    return failures != 0;
}
