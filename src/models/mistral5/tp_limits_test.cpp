// CPU checks for tensor expert placement and the shared pinned-memory limit.
#include "models/mistral5/tp_limits.hpp"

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
    std::puts("tensor expert limits OK");
}
