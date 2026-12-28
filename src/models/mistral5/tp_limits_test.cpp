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
    std::puts("tensor expert limits OK");
}
