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
    return failures != 0;
}
