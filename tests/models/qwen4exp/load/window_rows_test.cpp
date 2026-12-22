// tests/models/qwen4exp/load/window_rows_test.cpp - auto-sized batch window row bounds (full-resident vs partial-resident)
#include "models/qwen4exp/load/window_rows.hpp"
#include "basalt/models/qwen4exp/decode/series.hpp"

#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::models::qwen4exp::generate::auto_window_rows;
    namespace series = basalt::models::qwen4exp::series;
    check(series::rows(0, 8) == 0 && series::rows(15, 8) == 0, "no extra graph without another whole tile");
    check(series::rows(16, 8) == 16 && series::rows(25, 8) == 24 && series::rows(64, 8) == 32,
          "a lone series takes whole tiles within both the expert tail and the solo bound");
    check(!series::ready(0, 9000, 9000), "a shared round resets the solo warmup even with many accepted drafts");
    check(!series::ready(63, 400, 400) && !series::ready(64, 1, 1) && !series::ready(64, 400, 359) &&
          series::ready(64, 400, 360), "only sustained high acceptance enables a series");
    check(!series::cache_ready(50, 401, 8) && series::cache_ready(51, 401, 8),
          "the adaptive tier gets enough rounds to cover the last partial swap group");
    check(series::cache_ready(0, 0, 8) && series::cache_ready(0, 401, 0),
          "resident and pinned tiers need no placement warmup");
    check(!series::cache_ready(0, 8, 8) && series::cache_ready(1, 8, 8),
          "a cold tier must have ranked even a single full swap group");
    for (int kept = 1; kept <= 32; ++kept) {
        const int prefix = series::prefix(kept - 1, 8);
        check(prefix % 8 == 0 && kept - prefix >= 1 && kept - prefix <= 8,
              "the final MTP chunk holds the anchor after any partial acceptance");
    }
    constexpr int64_t GiB = 1ll << 30;
    constexpr int64_t MiB = 1ll << 20;
    const auto wb = [](int rows) -> int64_t {
        return (int64_t) std::max(0, rows - basalt::kernels::kSegMaxT) * (6ll << 20);   // a segment is the free base
    };

    // Solo: never expands past solo spec rows
    check(auto_window_rows(0, 8, 8, false, false, 11 * GiB, 18 * GiB, wb) == 8, "solo (batch=0) stays at spec");
    check(auto_window_rows(1, 8, 8, false, false, 11 * GiB, 18 * GiB, wb) == 8, "solo (batch=1) stays at spec");
    // A wide solo --spec keeps its rows only while every expert stays resident beside the wider arena
    check(auto_window_rows(0, 32, 8, false, false, 11 * GiB, 18 * GiB, wb) == 8,
          "solo wide spec falls back to the fused ceilings' width when experts spill");
    check(auto_window_rows(1, 32, 8, false, false, 11 * GiB, 18 * GiB, wb) == 8,
          "single-slot wide spec falls back to the fused ceilings' width when experts spill");
    check(auto_window_rows(0, 32, 8, false, false, 25 * GiB, 19 * GiB, wb) == 32, "full-resident card keeps the wide spec");
    check(auto_window_rows(0, 32, 8, false, false, 19 * GiB + 20 * MiB, 19 * GiB, wb) == 16,
          "wide solo spec steps down to the widest rows that keep every expert resident");
    check(auto_window_rows(0, 32, 8, false, false, 19 * GiB + 50 * MiB, 19 * GiB, wb) == 24,
          "wide solo spec steps by the glue tile's rows (24 between 32 and 16)");
    check(auto_window_rows(0, 32, 8, false, false, 11 * GiB, 18 * GiB, wb, 8 * GiB) == 32,
          "a peer's expert tier counts as resident room for the wide solo spec");
    check(auto_window_rows(0, 32, 8, false, false, 11 * GiB, 18 * GiB, wb, 7 * GiB) == 16,
          "a peer's expert tier shrinks the solo wide spec only as far as every expert still fits");
    check(auto_window_rows(1, 32, 8, false, true, 11 * GiB, 18 * GiB, wb) == 32,
          "a layer split keeps the wide solo spec (its per-stage cache is budgeted separately)");

    // Full-resident card: takes full want when it fits
    check(auto_window_rows(32, 8, 8, true, false, 25 * GiB, 19 * GiB, wb) == 256,
          "full-resident card takes 256 rows");
    // Borderline full-resident card: never displaces experts to grow past min_floor
    check(auto_window_rows(4, 8, 8, true, false, 19 * GiB + 20 * MiB, 19 * GiB, wb) == 16,
          "borderline full-resident keeps one segment so every expert stays in VRAM");
    check(auto_window_rows(4, 8, 8, true, false, 19 * GiB + 60 * MiB, 19 * GiB, wb) == 16,
          "full-resident steps up to widest multiple fitting every expert (16)");

    // Partial-resident single card (k=8): uses device-planned tail cap for 2..8 slots
    const int cap8 = std::min(basalt::kernels::kVerifyDmMaxRows, (int) (basalt::kernels::kDmCap / 8));
    check(auto_window_rows(2, 8, 8, true, false, 11 * GiB, 18 * GiB, wb) == std::min(16, cap8),
          "partial-resident 2 slots (k=8) unlocks 16 rows");
    check(auto_window_rows(3, 8, 8, true, false, 11 * GiB, 18 * GiB, wb) == std::min(24, cap8),
          "partial-resident 3 slots (k=8) unlocks dm_cap");
    check(auto_window_rows(4, 8, 8, true, false, 11 * GiB, 18 * GiB, wb) == std::min(32, cap8),
          "partial-resident 4 slots (k=8) unlocks dm_cap");
    check(auto_window_rows(8, 8, 8, true, false, 11 * GiB, 18 * GiB, wb) == cap8,
          "partial-resident 8 slots (k=8) unlocks dm_cap");
    check(auto_window_rows(64, 8, 8, true, false, 11 * GiB, 18 * GiB, wb) == 64,
          "partial-resident 64 slots keeps host floor 64");

    // Partial-resident single card (k=10, Flash-Next)
    const int cap10 = std::min(basalt::kernels::kVerifyDmMaxRows, (int) (basalt::kernels::kDmCap / 10));
    check(auto_window_rows(8, 8, 10, true, false, 20 * GiB, 74 * GiB, wb) == cap10,
          "partial-resident 8 slots (k=10) unlocks kDmCap/10");

    // Layer split stays at min_floor
    check(auto_window_rows(4, 8, 8, true, true, 11 * GiB, 18 * GiB, wb) == 8, "layer split stays at min_floor");

    // Drafting off or short spec: never allocates rows beyond slots * spec
    check(auto_window_rows(4, 0, 8, true, false, 11 * GiB, 18 * GiB, wb) == 4, "spec=0 keeps 1 row/slot");
    check(auto_window_rows(4, 1, 8, true, false, 11 * GiB, 18 * GiB, wb) == 4, "spec=1 keeps 1 row/slot");
    check(auto_window_rows(3, 4, 8, true, false, 11 * GiB, 18 * GiB, wb) == 12, "3 slots x spec=4 caps at 12 rows");

    // Tight VRAM guard: counts extra arena bytes against remaining expert-cache VRAM at min_floor
    check(auto_window_rows(4, 8, 8, true, false, 500 * MiB, 18 * GiB, wb) == 16,
          "tiny available VRAM stays at min_floor");
    const auto wb_full = [](int rows) -> int64_t {
        return 100 * MiB + (int64_t) std::max(0, rows - basalt::kernels::kSegMaxT) * (6ll << 20);   // the step is one segment
    };
    check(auto_window_rows(4, 8, 8, true, false, 800 * MiB, 18 * GiB, wb_full) == 16,
          "non-zero base arena subtracted before applying tiny-VRAM budget");
    check(auto_window_rows(4, 8, 8, true, false, 1024 * MiB, 18 * GiB, wb_full) == 16,
          "partial-resident steps down to highest affordable row count");

    // The splits' and streamed KV's bound: one window's rows, not the batch window's total
    using basalt::kernels::solo_window_rows;
    check(solo_window_rows(0, 8) == 8, "solo at spec 8: the whole width");
    check(solo_window_rows(1, 16) == 16, "one slot at spec 16: the whole width");
    check(solo_window_rows(0, 32) == 32, "wide solo spec keeps its rows");
    check(solo_window_rows(1, 100) == 32, "solo clamps to the window's 32 rows");
    check(solo_window_rows(4, 8) == 8, "a slot run resolves 8-row segments at spec 8");
    check(solo_window_rows(4, 18) == 16, "a slot run resolves 16-row segments, not the 18-row bonus");
    check(solo_window_rows(64, 32) == 16, "a batch run never exceeds kSegMaxT rows per resolve");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
