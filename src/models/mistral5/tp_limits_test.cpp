// CPU checks for tensor expert placement and the shared pinned-memory limit.
#include "models/mistral5/tp_limits.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <vector>

using namespace basalt::models::mistral5;

#define CHECK(c) do { if (!(c)) { std::printf("FAIL %d: %s\n", __LINE__, #c); return 1; } } while (0)

int main() {
    std::string err;
    for (bool draft : {false, true}) {
        constexpr int main_layers = 27, experts = 128;
        const int layers = main_layers + int(draft);
        for (int left : {0, 1, 73, 2048, 4096}) {
            for (int right : {0, 1, 95, 2048, 4096}) {
                const int64_t avail[] = {left, right};
                const int fit = std::min(left + right, layers * experts);
                for (int n : {1, 27, 28, 111, 112, 1024, fit, fit + 1}) {
                    if (!n) continue;
                    TpSlotSplit sp;
                    const bool ok = tp_exact_slots(sp, avail, main_layers, experts, draft, n, -1, 0, 0, err);
                    CHECK(ok == (n <= fit));
                    if (!ok) continue;
                    int64_t sum = 0;
                    for (int r = 0; r < 2; ++r) {
                        const auto& v = sp.counts[r];
                        CHECK(v.size() == main_layers);
                        CHECK(draft || !sp.mtp_n[r]);
                        const int64_t total = std::accumulate(v.begin(), v.end(), sp.mtp_n[r]);
                        CHECK(total >= 0 && total <= avail[r]);
                        sum += total;
                    }
                    CHECK(sum == n);
                    for (int i = 0; i < layers; ++i) {
                        const auto held = i == main_layers ? sp.mtp_n[0] + sp.mtp_n[1] : sp.counts[0][i] + sp.counts[1][i];
                        CHECK(held == n / layers + int(i < n % layers));
                    }
                }
            }
        }
    }
    TpSlotSplit sp;
    const int64_t avail[] = {64, 64};
    CHECK(!tp_exact_slots(sp, avail, 27, 128, true, 112, 4, 0, 0, err));
    constexpr uint64_t mib = 1ULL << 20, reserve = 1024 * mib, staging = 768 * mib;
    const uint64_t exact = basalt::core::plan_reserve(reserve) + staging + 37 * mib +
                           basalt::core::pin_tracking_bytes(staging);
    CHECK(tp_ram_fits(36 * mib, 0, exact, staging, reserve, err));
    CHECK(tp_ram_fits(36 * mib, 36 * mib, exact, staging, reserve, err));
    CHECK(!tp_ram_fits(36 * mib, 36 * mib - 1, exact, staging, reserve, err));
    CHECK(!tp_ram_fits(36 * mib, 0, exact - 1, staging, reserve, err));
    CHECK(!tp_ram_fits(36 * mib, 0, staging - 1, staging, reserve, err));
    CHECK(!tp_ram_fits(36 * mib, 0, staging + 1, staging, reserve, err));
    CHECK(tp_ram_fits(36 * mib, 0, basalt::core::plan_reserve(reserve) + 37 * mib, 0, reserve, err));
    CHECK(!tp_ram_fits(36 * mib, 0, exact - 1, staging, reserve, err, true));
    CHECK(err.find("off-card") != std::string::npos);

    // Homes mode: only off-card experts (+2 swap spares per dynamic shared layer, 0 for fully resident MTP) count.
    {
        struct FakeLayer { uint64_t blob_bytes; };
        std::vector<FakeLayer> layers(29, FakeLayer{3 * mib});
        TpSlotSplit hs;
        hs.counts[0].assign(28, 100);
        hs.counts[1].assign(28, 120);
        hs.mtp_n[0] = 256;
        hs.mtp_n[1] = 256;
        std::vector<int64_t> ram_used, ram_cap;
        std::vector<uint8_t> has_spare;
        auto pad2m = [](uint64_t b) { return (b + (2ull << 20) - 1) / (2ull << 20) * (2ull << 20); };
        const uint64_t dyn_bytes = tp_homes_ram_bytes(layers, 512, hs, true, pad2m, &ram_used, &ram_cap, &has_spare);
        CHECK(ram_used.size() == 29 && ram_used[0] == 292 && ram_cap[0] == 294 && has_spare[0] == 1);
        CHECK(ram_used[28] == 0 && ram_cap[28] == 0 && has_spare[28] == 0);
        const uint64_t expect_dyn = 28ull * pad2m(294ull * 3 * mib);
        CHECK(dyn_bytes == expect_dyn);

        const uint64_t frz_bytes = tp_homes_ram_bytes(layers, 512, hs, false, pad2m, &ram_used, &ram_cap, &has_spare);
        CHECK(ram_cap[0] == 292 && has_spare[0] == 0);
        CHECK(frz_bytes == 28ull * pad2m(292ull * 3 * mib));

        hs.counts[0][0] = 0;
        hs.counts[1][0] = 0;
        (void) tp_homes_ram_bytes(layers, 512, hs, true, pad2m, &ram_used, &ram_cap, &has_spare);
        CHECK(ram_used[0] == 512 && ram_cap[0] == 512 && has_spare[0] == 0);
    }

    // LentStore rounded allocation, cross-rank pin/pageable planning, compaction, and idle retention.
    {
        CHECK(tp_lent_alloc_bytes(0, true) == 0);
        CHECK(tp_lent_alloc_bytes(100 * mib + 1, false) == 102 * mib);
        CHECK(tp_lent_alloc_bytes(100 * mib, true) == 100 * mib);
        CHECK(tp_lent_alloc_bytes(300 * mib, true) == 512 * mib);
        CHECK(tp_lent_alloc_bytes(300 * mib, false) == 300 * mib);
        CHECK(tp_pin_headroom_fits(0, 0));
        CHECK(tp_pin_headroom_fits(100 * mib, 100 * mib + basalt::core::pin_tracking_bytes(100 * mib)));
        CHECK(!tp_pin_headroom_fits(100 * mib, 100 * mib));
        CHECK(!tp_pin_headroom_fits(~uint64_t{0} - 10, ~uint64_t{0}));

        const uint64_t need[2] = {300 * mib, 300 * mib};
        const uint64_t zero[2] = {0, 0};
        const uint64_t exact_both = 600 * mib + basalt::core::pin_tracking_bytes(600 * mib);
        TpLentRankPlan pl[2];
        tp_plan_lent_pair(need, zero, zero, true, exact_both, 2048 * mib, pl);
        CHECK(pl[0].want_pin && !pl[0].use_slack && pl[0].allow_alloc && pl[0].need_pin == 300 * mib);
        CHECK(pl[1].want_pin && !pl[1].use_slack && pl[1].allow_alloc && pl[1].need_pin == 300 * mib);

        const uint64_t slack_both = 1024 * mib + basalt::core::pin_tracking_bytes(1024 * mib);
        tp_plan_lent_pair(need, zero, zero, true, slack_both, 2048 * mib, pl);
        CHECK(pl[0].want_pin && pl[0].use_slack && pl[0].need_pin == 512 * mib);
        CHECK(pl[1].want_pin && pl[1].use_slack && pl[1].need_pin == 512 * mib);

        const uint64_t one_pin = 300 * mib + basalt::core::pin_tracking_bytes(300 * mib);
        tp_plan_lent_pair(need, zero, zero, true, one_pin, one_pin + 300 * mib, pl);
        CHECK(pl[0].want_pin && !pl[0].use_slack && pl[0].allow_alloc);
        CHECK(!pl[1].want_pin && !pl[1].use_slack && pl[1].allow_alloc && pl[1].need_pageable == 300 * mib);

        const uint64_t r0_pin[2] = {512 * mib, 0};
        tp_plan_lent_pair(need, r0_pin, zero, true, one_pin, 0, pl);
        CHECK(pl[0].want_pin && pl[0].need_pin == 0 && pl[0].allow_alloc);
        CHECK(pl[1].want_pin && pl[1].need_pin == 300 * mib && pl[1].allow_alloc);

        const uint64_t r0_unpin[2] = {0, 0};
        const uint64_t r0_ucap[2] = {512 * mib, 0};
        const uint64_t n0_only[2] = {300 * mib, 0};
        tp_plan_lent_pair(n0_only, r0_unpin, r0_ucap, true, one_pin, 0, pl);
        CHECK(!pl[0].want_pin && pl[0].allow_alloc && pl[0].need_pageable == 0);
        const uint64_t full_cap_pin = 512 * mib + basalt::core::pin_tracking_bytes(512 * mib);
        tp_plan_lent_pair(n0_only, r0_unpin, r0_ucap, true, full_cap_pin, 0, pl);
        CHECK(pl[0].want_pin && pl[0].need_pin == 512 * mib && pl[0].allow_alloc);

        tp_plan_lent_pair(need, zero, zero, false, 0, 299 * mib, pl);
        CHECK(!pl[0].allow_alloc && !pl[1].allow_alloc);

        CHECK(!tp_lent_should_compact(0, 5120 * mib));
        CHECK(!tp_lent_should_compact(160 * mib, 300 * mib));
        CHECK(!tp_lent_should_compact(2560 * mib, 5120 * mib));
        CHECK(!tp_lent_should_compact(100 * mib, 355 * mib));
        CHECK(tp_lent_should_compact(160 * mib, 5120 * mib));
        CHECK(tp_lent_should_compact(1024 * mib, 2049 * mib));
        CHECK(!tp_lent_should_compact(UINT64_MAX / 2, UINT64_MAX));

        constexpr uint64_t gib = 1ull << 30;
        CHECK(!tp_lent_keep_idle_pinned(false, 32 * gib, 2 * gib));
        CHECK(!tp_lent_keep_idle_pinned(true, 3 * gib, 1 * gib));
        CHECK(tp_lent_keep_idle_pinned(true, 4 * gib, 4 * gib));
        CHECK(!tp_lent_keep_idle_pinned(true, 7 * gib, 9 * gib));
        CHECK(tp_lent_keep_idle_pinned(true, 9 * gib, 9 * gib));
    }
    // TpPromptPath arena reuse: upgrades 1-pass -> multi-pass, reuses trailing 1-pass slices, avoids capped thrashing.
    {
        const std::vector<int> empty;
        const std::vector<int> p1{16384};
        const std::vector<int> p2_short{16384, 8192};
        const std::vector<int> p2_full{16384, 16384};
        const std::vector<int> p3_short{16384, 16384, 8192};
        const std::vector<int> p4{16384, 16384, 16384, 16384};
        CHECK(!tp_prompt_reuse_ok(false, 16384, 16384, true, p4, 65536, 4, false));
        CHECK(!tp_prompt_reuse_ok(false, 16384, 16384, true, p1, 16384, 1, true));
        CHECK(!tp_prompt_reuse_ok(true, 8192, 16384, true, p1, 16384, 1, false));
        CHECK(!tp_prompt_reuse_ok(true, 16384, 16384, false, p4, 65536, 4, false));
        CHECK(!tp_prompt_reuse_ok(true, 16384, 16384, true, empty, 16384, 1, false));
        CHECK(!tp_prompt_reuse_ok(true, 16384, 16384, true, empty, 65536, 4, true));
        CHECK(tp_prompt_reuse_ok(true, 16384, 16384, true, p1, 16384, 1, false));
        CHECK(tp_prompt_reuse_ok(true, 16384, 16384, true, p1, 128, 0, false));
        CHECK(!tp_prompt_reuse_ok(true, 16384, 16384, true, p1, 65536, 4, false));
        CHECK(!tp_prompt_reuse_ok(true, 16384, 16384, true, p1, 32768, 2, false));
        CHECK(tp_prompt_reuse_ok(true, 16384, 16384, true, p4, 65536, 4, false));
        CHECK(tp_prompt_reuse_ok(true, 16384, 8192, true, p4, 8192, 1, false));
        CHECK(tp_prompt_reuse_ok(true, 16384, 8192, true, p4, 8192, 1, true));
        CHECK(tp_prompt_reuse_ok(true, 16384, 16384, true, p2_short, 24576, 2, false));
        CHECK(!tp_prompt_reuse_ok(true, 16384, 16384, true, p2_short, 32768, 2, false));
        CHECK(!tp_prompt_reuse_ok(true, 16384, 16384, true, p2_short, 32768, 2, true));
        CHECK(tp_prompt_reuse_ok(true, 16384, 16384, true, p2_full, 32768, 2, false));
        CHECK(tp_prompt_reuse_ok(true, 16384, 16384, true, p3_short, 40960, 3, false));
        CHECK(!tp_prompt_reuse_ok(true, 16384, 16384, true, p3_short, 49152, 3, false));
        CHECK(!tp_prompt_reuse_ok(true, 16384, 16384, true, p2_full, 65536, 4, false));
        CHECK(tp_prompt_reuse_ok(true, 16384, 16384, true, p2_full, 65536, 4, true));
        CHECK(tp_prompt_reuse_ok(true, 16384, 16384, true, p1, 65536, 4, true));
    }

    // Multi-chunk borrow floor before shrinking chunk width when cold experts are staged.
    {
        CHECK(tp_min_want_p(true, 16384, 512) == 2);
        CHECK(tp_min_want_p(true, 8192, 512) == 2);
        CHECK(tp_min_want_p(true, 513, 512) == 2);
        CHECK(tp_min_want_p(true, 512, 512) == 1);
        CHECK(tp_min_want_p(true, 256, 512) == 1);
        CHECK(tp_min_want_p(false, 16384, 512) == 1);
        CHECK(tp_min_want_p(false, 513, 512) == 1);
        CHECK(tp_min_want_p(false, 512, 512) == 1);
    }

    // Async staging slot reservation: dynamic mode reserves kAsyncStageSlots when main room permits; frozen, tiny,
    // or full-capacity exact --expert-cache counts reserve zero.
    {
        const int64_t roomy[2] = {1000, 1000};
        int64_t plan_av[2] = {0, 0}, st[2] = {0, 0};
        tp_reserve_stage_slots(roomy, 28, 512, true, true, 0, plan_av, st);
        CHECK(st[0] == kAsyncStageSlots && st[1] == kAsyncStageSlots);
        CHECK(plan_av[0] == 1000 - kAsyncStageSlots && plan_av[1] == 1000 - kAsyncStageSlots);
        tp_reserve_stage_slots(roomy, 28, 512, true, false, 0, plan_av, st);
        CHECK(st[0] == 0 && st[1] == 0 && plan_av[0] == 1000 && plan_av[1] == 1000);
        const int64_t tiny[2] = {256 + 28 + 2 * kAsyncStageSlots - 1, 256 + 28 + 2 * kAsyncStageSlots};
        tp_reserve_stage_slots(tiny, 28, 512, true, true, 0, plan_av, st);
        CHECK(st[0] == 0 && st[1] == kAsyncStageSlots);
        const int64_t exact_av[2] = {64, 64};
        tp_reserve_stage_slots(exact_av, 28, 512, false, true, 128 - 2 * kAsyncStageSlots + 1, plan_av, st);
        CHECK(st[0] == 0 && st[1] == 0 && plan_av[0] == 64 && plan_av[1] == 64);
        tp_reserve_stage_slots(exact_av, 28, 512, false, true, 128 - 2 * kAsyncStageSlots, plan_av, st);
        CHECK(st[0] == kAsyncStageSlots && st[1] == kAsyncStageSlots);
    }
    // Promotion EMA and bandwidth-aware rank tie-breaking.
    {
        const double m0 = tp_ema_dma_ms(0.0, 4.0, 4);
        CHECK(m0 > 0.99 && m0 < 1.01);
        CHECK(tp_ema_dma_ms(m0, 0.0, 4) == m0 && tp_ema_dma_ms(m0, 4.0, 0) == m0);
        const double m1 = tp_ema_dma_ms(m0, 8.0, 4);
        CHECK(m1 > 1.24 && m1 < 1.26);
        CHECK(tp_pick_promo_rank(true, false, 5, 1, 3, 2.0, 0, 0, 0, 0.5) == 0);
        CHECK(tp_pick_promo_rank(false, true, 0, 0, 0, 0.5, 5, 1, 3, 2.0) == 1);
        CHECK(tp_pick_promo_rank(false, false, 1, 99, 3, 5.0, 2, 1, 0, 0.5) == 0);
        CHECK(tp_pick_promo_rank(false, false, 2, 1, 0, 0.5, 1, 99, 3, 5.0) == 1);
        // Equal looks: faster link breaks ties when drain estimate beats the 15% band, else older stamp / shorter queue.
        CHECK(tp_pick_promo_rank(false, false, 2, 200, 0, 0.6, 2, 10, 0, 1.2) == 0);
        CHECK(tp_pick_promo_rank(false, false, 2, 10, 2, 0.6, 2, 200, 0, 1.2) == 1);
        CHECK(tp_pick_promo_rank(false, false, 2, 200, 0, 1.0, 2, 10, 0, 1.0) == 1);
        CHECK(tp_pick_promo_rank(false, false, 2, 10, 1, 1.0, 2, 10, 0, 1.0) == 1);
        CHECK(tp_pick_promo_rank(false, false, 2, 10, 0, 0.0, 2, 5, 0, 0.0) == 1);
        // Homes-mode per-card async batch limit: starts at half until measured, scales faster links up to max_stage.
        CHECK(tp_homes_async_lim(0.0, 0.0, 8) == 4);
        CHECK(tp_homes_async_lim(0.6, 0.0, 8) == 4);
        CHECK(tp_homes_async_lim(0.0, 1.2, 8) == 4);
        CHECK(tp_homes_async_lim(0.6, 1.2, 8) == 8);
        CHECK(tp_homes_async_lim(1.2, 0.6, 8) == 4);
        CHECK(tp_homes_async_lim(0.2, 0.2, 8) == 8);
        CHECK(tp_homes_async_lim(1.2, 1.2, 8) == 4);
        CHECK(tp_homes_async_lim(0.7, 0.7, 8) == 5);
        CHECK(tp_homes_async_lim(1e-9, 1.0, 8) == 8);
        CHECK(tp_homes_async_lim(0.5, 0.5, 1) == 1);
        CHECK(tp_homes_async_lim(0.5, 0.5, 0) == 0);
    }
    // Deferred promotion retry: filling all staging slots holds `uses` saturated at admit_u (never resets to 0 or
    // increments past admit_u); once a slot frees, the expert is retried and enqueued exactly once.
    {
        for (int admit_u : {2, 3}) {
            const int stage_cap = admit_u == 3 ? (kAsyncStageSlots / 2) : kAsyncStageSlots;
            int staged = stage_cap;
            int enqueued = 0;
            uint16_t uses = 0;
            auto try_window = [&]() {
                if (!tp_note_pending_use(uses, admit_u)) return;
                const bool ok = staged < stage_cap;
                if (ok) { ++staged; ++enqueued; }
                tp_finish_enqueue(uses, ok);
            };
            for (int w = 0; w < admit_u + 2; ++w) {
                try_window();
                CHECK(enqueued == 0);
                CHECK((int) uses == std::min(w + 1, admit_u));
            }
            --staged;
            try_window();
            CHECK(enqueued == 1);
            CHECK(uses == 0);
            --staged;
            try_window();
            CHECK(enqueued == 1);
            CHECK(uses == 1);
        }
    }
    // Cross-layer priority tie-break with shared per-row timestamps: in a 2-row window at equal looks, newer row 1
    // experts in layers 0..13 must outrank older row 0 experts in layers 20..27 (top 8 all come from row 1, layers 0..7).
    {
        struct Cand { int l; int e; uint16_t looks; uint64_t stamp; };
        constexpr uint64_t pass0 = 100;
        std::vector<Cand> cands;
        for (int l = 20; l <= 27; ++l) cands.push_back({l, 1, 5, pass0 + 0});
        for (int l = 0; l <= 13; ++l) cands.push_back({l, 2, 5, pass0 + 1});
        cands.push_back({27, 9, 6, pass0 + 0});
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return tp_promo_cand_before(a.looks, a.stamp, a.l, a.e, b.looks, b.stamp, b.l, b.e);
        });
        CHECK(cands[0].l == 27 && cands[0].e == 9 && cands[0].looks == 6);
        for (int i = 0; i < 8; ++i) {
            CHECK(cands[(size_t) (i + 1)].stamp == pass0 + 1);
            CHECK(cands[(size_t) (i + 1)].l == i);
        }
        CHECK(tp_promo_cand_before(5, pass0 + 1, 2, 9, 5, pass0 + 1, 3, 1));
        CHECK(tp_promo_cand_before(5, pass0 + 1, 2, 1, 5, pass0 + 1, 2, 9));
        CHECK(!tp_promo_cand_before(5, pass0 + 1, 2, 9, 5, pass0 + 1, 2, 1));
    }
    // Bandwidth-proportional prefill cold-expert split.
    {
        int k0 = 0, k1 = 0;
        tp_cold_split(85, 101, 512, 0.0, 0.0, k0, k1);
        CHECK(k0 == 171 && k1 == 155 && 85 + k0 == 256 && 101 + k1 == 256);
        tp_cold_split(85, 101, 512, 0.50, 0.54, k0, k1);
        CHECK(k0 == 171 && k1 == 155);
        tp_cold_split(85, 101, 512, 0.50, 1.00, k0, k1);
        CHECK(k0 == 217 && k1 == 109 && k0 + k1 == 326);
        tp_cold_split(85, 101, 512, 1.00, 0.50, k0, k1);
        CHECK(k0 == 109 && k1 == 217 && k0 + k1 == 326);
        tp_cold_split(100, 100, 512, 0.10, 1.00, k0, k1);
        CHECK(k0 == 234 && k1 == 78 && 100 + k0 <= 384 && k0 + k1 == 312);
        tp_cold_split(200, 50, 512, 0.10, 1.00, k0, k1);
        CHECK(200 + k0 == 384 && k0 == 184 && k1 == 78 && k0 + k1 == 262);
        tp_cold_split(256, 256, 512, 0.50, 1.00, k0, k1);
        CHECK(k0 == 0 && k1 == 0);
    }

    // DMA-derived TP=2 chunk threshold.
    {
        CHECK(tp_chunk_from(28, 512, 256, 256, 0.50, 1.00, 16) == 32);
        CHECK(tp_chunk_from(28, 512, 85, 101, 0.0, 0.0, 16) == 320);
        CHECK(tp_chunk_from(28, 512, 85, 101, 0.08, 0.08, 16) == 320);
        const int asym = tp_chunk_from(28, 512, 85, 101, 0.50, 1.00, 16);
        CHECK(asym >= 960 && asym <= 1280 && (asym % 16) == 0);
        CHECK(tp_chunk_from(28, 512, 85, 101, 2.50, 2.50, 16) == 1536);
    }

    // B4 adaptive MTP cap: 384 under constrained VRAM (< 75% main), full 512 on high VRAM or explicit fixed.
    {
        int64_t mn[2] = {0, 0};
        const int64_t tight[2] = {3000, 3000};
        tp_mtp_target(tight, 28, 512, -1, kDefaultTpMtpCap, mn);
        CHECK(mn[0] == 192 && mn[1] == 192);

        const int64_t asym[2] = {2000, 4000};
        tp_mtp_target(asym, 28, 512, -1, kDefaultTpMtpCap, mn);
        CHECK(mn[0] + mn[1] == 384);

        const int64_t rich[2] = {6000, 6000};
        tp_mtp_target(rich, 28, 512, -1, kDefaultTpMtpCap, mn);
        CHECK(mn[0] == 256 && mn[1] == 256);

        tp_mtp_target(tight, 28, 512, 160, kDefaultTpMtpCap, mn);
        CHECK(mn[0] == 256 && mn[1] == 256);

        const int64_t tiny[2] = {100, 150};
        tp_mtp_target(tiny, 28, 512, -1, kDefaultTpMtpCap, mn);
        CHECK(mn[0] + mn[1] == 250 && mn[0] <= 100 && mn[1] <= 150);
    }
    std::puts("tensor expert limits OK");
}
