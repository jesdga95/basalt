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
    check(plan_context(262144, 1 << 20, gib / 2, 12, true, 2).context == 262144, "batched sessions back 4,096 base positions");
    // A layer split: each card only backs the sparse layers it runs. A plan that counted all layers on each card
    // would refuse a context the two cards can hold together, so the caller passes each card's own count.
    {
        const int total = 12, on_card0 = 5, on_card1 = total - on_card0;
        const uint64_t room = (uint64_t) (1.5 * (double) gib);
        check(plan_context(1 << 19, 1 << 20, room, on_card0, false, 2).context == (1 << 19) &&
              plan_context(1 << 19, 1 << 20, room, on_card1, false, 2).context == (1 << 19),
              "split: 2 sessions fit when each card counts only its own sparse layers");
        // The plan still refuses when the card's own layers do not fit in half of what is free.
        check(!plan_context(1 << 19, 1 << 20, 1024 * 1024, total, false, 2).error.empty(),
              "split: the per-card plan refuses when that card's layers do not fit");
        check(cache_bytes(basalt::core::kElasticKvBaseBatch, on_card0) + cache_bytes(basalt::core::kElasticKvBaseBatch, on_card1) ==
              cache_bytes(basalt::core::kElasticKvBaseBatch, total),
              "split: the two cards' base caches sum to the whole model's");
    }
    // The split ceiling is the MINIMUM of the cards, each measured in its own sparse-layer cell size. Dormant secondary
    // slots take rings on both cards and a drafter copy on the head card, and never add KV rows.
    {
        const double gib = (double) (1ull << 30), cell = 1152.0;
        double spare[2] = {40 * gib, 24 * gib}, cells[2] = {cell, cell}, dormant[2] = {0.0, 0.0};
        const int64_t c0 = (int64_t) (40 * gib / cell), c1 = (int64_t) (24 * gib / cell);
        const int64_t full = 1000000000;   // above every card's room, so the minimum is the room
        check(split_ceiling(0, full, 2, spare, cells, dormant) == c1 && c1 < c0,
              "split ceiling: the smaller card decides, in that card's cells");
        cells[1] = 656.0;   // fp8 on card 1: 24 GiB there holds more positions than card 0's 40 GiB
        check(split_ceiling(0, full, 2, spare, cells, dormant) == c0,
              "split ceiling: the tighter card still decides when the other becomes larger");
        spare[1] = 4 * gib;
        check(split_ceiling(0, full, 2, spare, cells, dormant) == (int64_t) (4 * gib / 656.0),
              "split ceiling: a card's own cell size, not the model's, sizes its room");
        cells[1] = cell; spare[1] = 24 * gib;
        // The head card carries each secondary's drafter copy on top of its rings; the other card has rings only.
        dormant[0] = 2 * 400e6; dormant[1] = 2 * (400e6 + (double) (128ull << 20));
        const int64_t with_dormant = split_ceiling(0, full, 2, spare, cells, dormant);
        check(with_dormant < c1, "split ceiling: dormant slots take room, not KV positions");
        check(dormant[1] > dormant[0], "split ceiling: the head card also pays for each dormant slot's drafter");
        check(with_dormant > 0 && split_ceiling(1024, full, 2, spare, cells, dormant) == with_dormant + 1024,
              "split ceiling: backed positions carry over");
        check(split_ceiling(0, 1000, 2, spare, cells, dormant) == 1000, "split ceiling: capped at the full context");
        check(split_ceiling(0, full, 1, spare, cells, dormant) == (int64_t) ((40 * gib - dormant[0]) / cell),
              "solo ceiling: one card, no minimum");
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
