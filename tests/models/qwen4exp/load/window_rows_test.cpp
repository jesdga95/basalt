// tests/models/qwen4exp/load/window_rows_test.cpp - auto-sized batch window row bounds (full-resident vs partial-resident)
#include "models/qwen4exp/load/window_rows.hpp"

#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::models::qwen4exp::generate::auto_window_rows;
    constexpr int64_t GiB = 1ll << 30;
    constexpr int64_t MiB = 1ll << 20;
    const auto wb = [](int rows) -> int64_t {
        return (int64_t) std::max(0, rows - basalt::kernels::kVerifySegMaxT) * (6ll << 20);
    };

    // Solo: never expands past solo spec rows
    check(auto_window_rows(0, 8, 8, false, false, false, 11 * GiB, 18 * GiB, wb) == 8, "solo (batch=0) stays at spec");
    check(auto_window_rows(1, 8, 8, false, false, false, 11 * GiB, 18 * GiB, wb) == 8, "solo (batch=1) stays at spec");

    // Full-resident card: takes full want when it fits
    check(auto_window_rows(32, 8, 8, true, false, false, 25 * GiB, 19 * GiB, wb) == 256,
          "full-resident card takes 256 rows");
    // Borderline full-resident card: never displaces experts to grow past min_floor
    check(auto_window_rows(4, 8, 8, true, false, false, 19 * GiB + 20 * MiB, 19 * GiB, wb) == 8,
          "borderline full-resident keeps min_floor (8) so every expert stays in VRAM");
    check(auto_window_rows(4, 8, 8, true, false, false, 19 * GiB + 60 * MiB, 19 * GiB, wb) == 16,
          "full-resident steps up to widest multiple fitting every expert (16)");

    // Partial-resident single card (k=8): uses device-planned tail cap for 2..8 slots
    const int cap8 = std::min(basalt::kernels::kVerifyDmMaxRows, (int) (basalt::kernels::kDmCap / 8));
    check(auto_window_rows(2, 8, 8, true, false, false, 11 * GiB, 18 * GiB, wb) == std::min(16, cap8),
          "partial-resident 2 slots (k=8) unlocks 16 rows");
    check(auto_window_rows(3, 8, 8, true, false, false, 11 * GiB, 18 * GiB, wb) == std::min(24, cap8),
          "partial-resident 3 slots (k=8) unlocks dm_cap");
    check(auto_window_rows(4, 8, 8, true, false, false, 11 * GiB, 18 * GiB, wb) == std::min(32, cap8),
          "partial-resident 4 slots (k=8) unlocks dm_cap");
    check(auto_window_rows(8, 8, 8, true, false, false, 11 * GiB, 18 * GiB, wb) == cap8,
          "partial-resident 8 slots (k=8) unlocks dm_cap");
    check(auto_window_rows(64, 8, 8, true, false, false, 11 * GiB, 18 * GiB, wb) == 64,
          "partial-resident 64 slots keeps host floor 64");

    // Partial-resident single card (k=10, Flash-Next)
    const int cap10 = std::min(basalt::kernels::kVerifyDmMaxRows, (int) (basalt::kernels::kDmCap / 10));
    check(auto_window_rows(8, 8, 10, true, false, false, 20 * GiB, 74 * GiB, wb) == cap10,
          "partial-resident 8 slots (k=10) unlocks kDmCap/10");

    // Peer card keeps peer kernel's kVerifyDmMaxT limit
    check(auto_window_rows(4, 8, 8, true, false, true, 11 * GiB, 18 * GiB, wb) == basalt::kernels::kVerifyDmMaxT,
          "peer card keeps kVerifyDmMaxT (12)");

    // Layer split stays at min_floor
    check(auto_window_rows(4, 8, 8, true, true, false, 11 * GiB, 18 * GiB, wb) == 8, "layer split stays at min_floor");

    // Drafting off or short spec: never allocates rows beyond slots * spec
    check(auto_window_rows(4, 0, 8, true, false, false, 11 * GiB, 18 * GiB, wb) == 4, "spec=0 keeps 1 row/slot");
    check(auto_window_rows(4, 1, 8, true, false, false, 11 * GiB, 18 * GiB, wb) == 4, "spec=1 keeps 1 row/slot");
    check(auto_window_rows(3, 4, 8, true, false, false, 11 * GiB, 18 * GiB, wb) == 12, "3 slots x spec=4 caps at 12 rows");

    // Tight VRAM guard: counts extra arena bytes against remaining expert-cache VRAM at min_floor
    check(auto_window_rows(4, 8, 8, true, false, false, 500 * MiB, 18 * GiB, wb) == 8,
          "tiny available VRAM stays at min_floor");
    const auto wb_full = [](int rows) -> int64_t {
        return 100 * MiB + (int64_t) std::max(0, rows - basalt::kernels::kVerifySegMaxT) * (6ll << 20);
    };
    check(auto_window_rows(4, 8, 8, true, false, false, 800 * MiB, 18 * GiB, wb_full) == 8,
          "non-zero base arena subtracted before applying tiny-VRAM budget");
    check(auto_window_rows(4, 8, 8, true, false, false, 1024 * MiB, 18 * GiB, wb_full) == 16,
          "partial-resident steps down to highest affordable row count");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
