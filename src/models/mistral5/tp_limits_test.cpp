// CPU checks for tensor expert placement and the shared pinned-memory limit.
#include "models/mistral5/tp_limits.hpp"

#include <cstdio>
#include <numeric>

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

    // A layer with zero VRAM slots needs no swap spares even in dynamic mode.
    hs.counts[0][0] = 0;
    hs.counts[1][0] = 0;
    (void) tp_homes_ram_bytes(layers, 512, hs, true, pad2m, &ram_used, &ram_cap, &has_spare);
    CHECK(ram_used[0] == 512 && ram_cap[0] == 512 && has_spare[0] == 0);

    // LentStore rounded allocation and cross-rank pin/pageable planning.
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

        // Combined slack rounding pushes past usable_pin -> drops slack to exact padded pinned instead of pageable.
        const uint64_t need[2] = {300 * mib, 300 * mib};
        const uint64_t zero[2] = {0, 0};
        const uint64_t exact_both = 600 * mib + basalt::core::pin_tracking_bytes(600 * mib);
        TpLentRankPlan pl[2];
        tp_plan_lent_pair(need, zero, zero, true, exact_both, 2048 * mib, pl);
        CHECK(pl[0].want_pin && !pl[0].use_slack && pl[0].allow_alloc && pl[0].need_pin == 300 * mib);
        CHECK(pl[1].want_pin && !pl[1].use_slack && pl[1].allow_alloc && pl[1].need_pin == 300 * mib);

        // Slack fits when headroom covers rounded bytes + tracking across both ranks.
        const uint64_t slack_both = 1024 * mib + basalt::core::pin_tracking_bytes(1024 * mib);
        tp_plan_lent_pair(need, zero, zero, true, slack_both, 2048 * mib, pl);
        CHECK(pl[0].want_pin && pl[0].use_slack && pl[0].need_pin == 512 * mib);
        CHECK(pl[1].want_pin && pl[1].use_slack && pl[1].need_pin == 512 * mib);

        // Only one rank fits pinned -> rank 0 pins, rank 1 uses exact pageable (both ranks' RAM + pin tracking fit).
        const uint64_t one_pin = 300 * mib + basalt::core::pin_tracking_bytes(300 * mib);
        tp_plan_lent_pair(need, zero, zero, true, one_pin, one_pin + 300 * mib, pl);
        CHECK(pl[0].want_pin && !pl[0].use_slack && pl[0].allow_alloc);
        CHECK(!pl[1].want_pin && !pl[1].use_slack && pl[1].allow_alloc && pl[1].need_pageable == 300 * mib);

        // Warm reusable pinned chunk on rank 0 charges 0 new bytes so rank 1 can still pin.
        const uint64_t r0_pin[2] = {512 * mib, 0};
        tp_plan_lent_pair(need, r0_pin, zero, true, one_pin, 0, pl);
        CHECK(pl[0].want_pin && pl[0].need_pin == 0 && pl[0].allow_alloc);
        CHECK(pl[1].want_pin && pl[1].need_pin == 300 * mib && pl[1].allow_alloc);

        // Re-pinning an idle unpinned chunk charges full chunk capacity (512 MiB), not unrounded need (300 MiB).
        const uint64_t r0_unpin[2] = {0, 0};
        const uint64_t r0_ucap[2] = {512 * mib, 0};
        const uint64_t n0_only[2] = {300 * mib, 0};
        tp_plan_lent_pair(n0_only, r0_unpin, r0_ucap, true, one_pin, 0, pl);
        CHECK(!pl[0].want_pin && pl[0].allow_alloc && pl[0].need_pageable == 0);
        const uint64_t full_cap_pin = 512 * mib + basalt::core::pin_tracking_bytes(512 * mib);
        tp_plan_lent_pair(n0_only, r0_unpin, r0_ucap, true, full_cap_pin, 0, pl);
        CHECK(pl[0].want_pin && pl[0].need_pin == 512 * mib && pl[0].allow_alloc);

        // Insufficient pageable headroom refuses fresh allocation (never blindly overruns reserve).
        tp_plan_lent_pair(need, zero, zero, false, 0, 299 * mib, pl);
        CHECK(!pl[0].allow_alloc && !pl[1].allow_alloc);
    }

    // Sparse live LentStore compaction policy (avoid stranding multi-GiB prefill slabs after partial reclaim).
    {
        constexpr uint64_t mib = 1ull << 20;
        CHECK(!tp_lent_should_compact(0, 5120 * mib));
        CHECK(!tp_lent_should_compact(160 * mib, 300 * mib));
        CHECK(!tp_lent_should_compact(2560 * mib, 5120 * mib));
        CHECK(!tp_lent_should_compact(100 * mib, 355 * mib));
        CHECK(tp_lent_should_compact(160 * mib, 5120 * mib));
        CHECK(tp_lent_should_compact(1024 * mib, 2049 * mib));
        CHECK(!tp_lent_should_compact(UINT64_MAX / 2, UINT64_MAX));
    }

    // Idle pinned LentStore retention policy.
    {
        constexpr uint64_t gib = 1ull << 30;
        CHECK(!tp_lent_keep_idle_pinned(false, 32 * gib, 2 * gib));
        CHECK(!tp_lent_keep_idle_pinned(true, 3 * gib, 1 * gib));
        CHECK(tp_lent_keep_idle_pinned(true, 4 * gib, 4 * gib));
        CHECK(!tp_lent_keep_idle_pinned(true, 7 * gib, 9 * gib));
        CHECK(tp_lent_keep_idle_pinned(true, 9 * gib, 9 * gib));
    }
    std::puts("tensor expert limits OK");
}
