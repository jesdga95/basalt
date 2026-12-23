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
    std::puts("tensor expert limits OK");
}
