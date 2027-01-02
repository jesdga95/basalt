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
    {
        const std::vector<uint8_t> all_gpu = {0, 1, 1, 0, 0, 1};
        CHECK(tp_all_main_on_card(all_gpu, 2, 3));
        std::vector<uint8_t> one_cpu = all_gpu;
        one_cpu[4] = 2;
        CHECK(!tp_all_main_on_card(one_cpu, 2, 3));
        // An off-card MTP drafter expert past the main layers does not disqualify prompt residency.
        std::vector<uint8_t> mtp_cpu = all_gpu;
        mtp_cpu.insert(mtp_cpu.end(), {2, 2, 2});
        CHECK(tp_all_main_on_card(mtp_cpu, 2, 3));
        CHECK(!tp_all_main_on_card(all_gpu, 3, 3));
        CHECK(!tp_all_main_on_card({}, 0, 3));
    }
    // Async staging slot reservation: dynamic mode reserves kAsyncStageSlots when main room permits (falling back to
    // kAsyncStageMinSlots on tighter cards); frozen/reproducible, tiny, or full-capacity --expert-cache reserve zero.
    {
        const int64_t roomy[2] = {1000, 1000};
        int64_t plan_av[2] = {0, 0}, st[2] = {0, 0};
        tp_reserve_stage_slots(roomy, 28, 512, true, true, 0, plan_av, st);
        CHECK(st[0] == kAsyncStageSlots && st[1] == kAsyncStageSlots);
        CHECK(plan_av[0] == 1000 - kAsyncStageSlots && plan_av[1] == 1000 - kAsyncStageSlots);
        tp_reserve_stage_slots(roomy, 28, 512, true, false, 0, plan_av, st);
        CHECK(st[0] == 0 && st[1] == 0 && plan_av[0] == 1000 && plan_av[1] == 1000);
        const int64_t tiny[2] = {256 + 28 + 2 * kAsyncStageMinSlots - 1, 256 + 28 + 2 * kAsyncStageMinSlots};
        tp_reserve_stage_slots(tiny, 28, 512, true, true, 0, plan_av, st);
        CHECK(st[0] == 0 && st[1] == kAsyncStageMinSlots);
        const int64_t exact_av[2] = {64, 64};
        tp_reserve_stage_slots(exact_av, 28, 512, false, true, 120, plan_av, st);
        CHECK(st[0] == 0 && st[1] == 0 && plan_av[0] == 64 && plan_av[1] == 64);
        tp_reserve_stage_slots(exact_av, 28, 512, false, true, 90, plan_av, st);
        CHECK(st[0] == kAsyncStageSlots && st[1] == kAsyncStageSlots);
    }
    // With one full copy ring, use a free destination immediately. Wait only to protect a hotter slot.
    CHECK(!tp_wait_for_victim(true, 0, 0, true, 0, 0));
    CHECK(!tp_wait_for_victim(true, 0, 0, false, 0, 0));
    CHECK(tp_wait_for_victim(false, 0, 0, true, 0, 0));
    CHECK(tp_wait_for_victim(false, 1, 20, false, 1, 10));
    CHECK(!tp_wait_for_victim(false, 1, 10, false, 1, 20));
    CHECK(!tp_wait_for_victim(false, 1, 10, false, 1, 10));
    // Promotion EMA and LRU-preserving bandwidth-aware rank tie-breaking.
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
        // Untouched profile seed (vt == 0) always yields before a live-used expert (vt > 0).
        CHECK(tp_pick_promo_rank(false, false, 0, 0, 6, 2.0, 0, 10, 0, 0.2) == 0);
        CHECK(tp_pick_promo_rank(false, false, 0, 10, 0, 0.2, 0, 0, 6, 2.0) == 1);
        // Equal stamps (e.g. both untouched at vt == 0): faster/less-loaded drain time breaks ties (15% band).
        CHECK(tp_pick_promo_rank(false, false, 0, 0, 0, 0.6, 0, 0, 0, 1.2) == 0);
        CHECK(tp_pick_promo_rank(false, false, 0, 0, 2, 0.6, 0, 0, 0, 1.2) == 1);
        CHECK(tp_pick_promo_rank(false, false, 2, 10, 1, 1.0, 2, 10, 0, 1.0) == 1);
        // Distinct live stamps: always preserve strict LRU recency even under asymmetric DMA latency/backlog.
        CHECK(tp_pick_promo_rank(false, false, 2, 10, 2, 0.25, 2, 200, 0, 0.25) == 0);
        CHECK(tp_pick_promo_rank(false, false, 2, 200, 0, 0.25, 2, 10, 2, 0.25) == 1);
        CHECK(tp_pick_promo_rank(false, false, 2, 200, 0, 0.5, 2, 10, 4, 1.0) == 1);
        CHECK(tp_pick_promo_rank(false, false, 2, 10, 4, 1.0, 2, 200, 0, 0.5) == 0);
        CHECK(tp_pick_promo_rank(false, false, 2, 10, 8, 2.0, 2, 11, 0, 0.2) == 0);
        CHECK(tp_pick_promo_rank(false, false, 2, 11, 0, 0.2, 2, 10, 8, 2.0) == 1);
        // Unmeasured DMA rates (including --reproducible) always break ties by older stamp then shorter queue.
        CHECK(tp_pick_promo_rank(false, false, 2, 10, 0, 0.0, 2, 5, 0, 0.0) == 1);
        CHECK(tp_pick_promo_rank(false, false, 2, 10, 1, 0.0, 2, 10, 0, 0.0) == 1);
    }
    std::puts("tensor expert limits OK");
}
