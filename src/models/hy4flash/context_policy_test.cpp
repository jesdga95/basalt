// src/models/hy4flash/context_policy_test.cpp - the context sizes and the refusal rule.
#include "models/hy4flash/context_policy.hpp"

#include <cstdio>

using namespace basalt::models::hy4flash::ctxp;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%-52s %s\n", what, ok ? "ok" : "FAIL");
        failures += !ok;
    };
    // 12 sparse layers: 13,824 B of rows per position (design: 14.5 GB at 1M, BF16)
    check(cache_bytes(1 << 20, 12) >= 12ull * (1 << 20) * 1152 && cache_bytes(1 << 20, 12) < 16ull << 30, "1M positions: BF16 rows plus fp16 pooled keys");
    check(ring_bytes(512, 30) == 30ull * 512 * 1152, "window rings");
    check(cache_bytes(1 << 20, 12, true) < 10ull << 30 && cache_bytes(1 << 20, 12, true) > 8ull << 30, "1M positions: FP8 rows (656 B) and fp16 pooled keys");
    const uint64_t gib = 1ull << 30;
    check(plan_context(8192, 1 << 20, 20 * gib, 12).context == 8192, "8K fits");
    check(plan_context(1 << 20, 1 << 20, 20 * gib, 12).context == (1 << 20), "1M accepted: only the first 32,768 positions are backed");
    check(!plan_context(1 << 20, 1 << 20, gib / 2, 12).error.empty(), "refused when the first positions do not fit");
    // A layer split: each card only backs the sparse layers it runs, so the caller passes each card's own count.
    {
        const int total = 12, on_card0 = 5, on_card1 = total - on_card0;
        const uint64_t room = 3 * gib;
        check(plan_context(1 << 19, 1 << 20, room, on_card0).context == (1 << 19) &&
              plan_context(1 << 19, 1 << 20, room, on_card1).context == (1 << 19),
              "split: each card counts only its own sparse layers");
        check(!plan_context(1 << 19, 1 << 20, 1024 * 1024, total).error.empty(),
              "split: the per-card plan refuses when that card's layers do not fit");
    }
    check(!plan_context(512, 1 << 20, 40 * gib, 12).error.empty(), "below the least refused");
    check(!plan_context(2 << 20, 1 << 20, 40 * gib, 12).error.empty(), "past the native maximum refused");
    // VRAM reserve policy (#1165 follow-up): honour explicit --vram-reserve-mib; keep 1536 MiB single-card default
    // and 512 MiB/card split default when the flag is omitted.
    check(tier_vram_reserve_mib(0, false, 1) == kDefaultSingleCardReserveMib,
          "reserve omitted, single card: 1536 MiB default");
    check(tier_vram_reserve_mib(0, false, 2) == kDefaultSplitCardReserveMib,
          "reserve omitted, split: 512 MiB/card default");
    check(tier_vram_reserve_mib(256, true, 1) == 256 && tier_vram_reserve_mib(256, true, 2) == 256,
          "reserve explicit 256 MiB: honoured on single and split");
    check(tier_vram_reserve_mib(0, true, 1) == 0 && tier_vram_reserve_mib(0, true, 2) == 0,
          "reserve explicit 0 MiB: honoured on single and split");
    check(tier_vram_reserve_mib(2048, true, 1) == 2048 && tier_vram_reserve_mib(2048, true, 2) == 2048,
          "reserve explicit > default: honoured");
    check(tier_vram_reserve_mib(-64, true, 1) == 0 && tier_vram_reserve_mib(-64, true, 2) == 0,
          "reserve explicit negative: clamped to 0");
    check(tier_vram_reserve_mib(2048, false, 1) == 2048 && tier_vram_reserve_mib(2048, false, 2) == 2048,
          "reserve omitted with higher caller floor: kept");
    return failures ? 1 : 0;
}
