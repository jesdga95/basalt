// CPU checks for tensor expert placement and the shared pinned-memory limit.
#include "models/mistral5/tp_limits.hpp"
#include "models/mistral5/pack.hpp"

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
    Pack pack;
    pack.geo.blocks = {{0, 0, Kind::Mlp, -1}, {1, 0, Kind::Gdp, 0}, {2, 1, Kind::Sdsa, 1}};
    const auto add = [&](const char* name, uint64_t bytes) {
        TensorRef t;
        t.bytes = bytes;
        pack.tensors[name] = t;
    };
    add("blk.0.ffn_down", 10);
    add("blk.1.gdp_out", 20);
    add("blk.1.moe_lat_up", 30);
    add("blk.1.shexp_down", 40);
    add("blk.2.attn_out", 50);
    add("blk.2.moe_lat_up", 60);
    add("blk.2.shexp_down", 70);
    add("mtp.attn_out", 80);
    add("mtp.moe_lat_up", 90);
    add("mtp.shexp_down", 100);
    CHECK(ksplit_staging_bytes(pack, false) == 280);
    CHECK(ksplit_staging_bytes(pack, true) == 550);

    std::puts("tensor expert limits OK");
}
