// tests/core/expert_tier_heat_test.cpp - continuous exponential-decay heat_ mode and legacy looks_ preservation:
// cold-slot warming after forget_use(), uses_ saturation across hysteresis-rejected misses + reset on promotion,
// hot-first promotion sorting under contention, and legacy additive looks_ 2-miss behavior.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 1, kExperts = 16, kSlots = 2, kDim = 256, kQ4K = 12;

bool open_tier(core::ExpertTier& tier, float* h_rows, std::string& err) {
    core::LoadPlan plan;
    core::ExpertTier::Reserve res;
    if (!tier.open(res, h_rows, plan, err)) {
        std::fprintf(stderr, "open_tier failed: %s\n", err.c_str());
        return false;
    }
    core::Loader loader;
    if (!loader.run(plan, err) || !tier.attach(err)) {
        std::fprintf(stderr, "open_tier load/attach failed: %s\n", err.c_str());
        return false;
    }
    return true;
}

bool step(core::ExpertTier& tier, const std::vector<int32_t>& ids, std::string& err) {
    tier.begin_token(1);
    core::ExpertTier::Lookup lk;
    if (!tier.lookup(0, ids.data(), (int) ids.size(), lk, err)) return false;
    tier.promote(0, lk);
    tier.settle();
    return true;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) return 77;

    const kernels::NativeExpertLayout layout = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_heat.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * layout.bytes, 0x3cu);
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
        CHECK(f.good());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 16 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);

    auto make_spec = [&](const char* name) {
        core::ExpertTierSpec s;
        s.area = "basalt test";
        s.name = name;
        s.n_layers = kLayers;
        s.n_expert = kExperts;
        s.top_k = kSlots;
        s.n_embd = kDim;
        s.n_ff = kDim;
        s.layers.push_back({kQ4K, kQ4K, 0, layout.bytes, 0.f});
        s.path = path;
        s.fd = fd;
        s.range = core::FileRange(path, 0, data.size());
        s.diag_tier_ram = kExperts;
        s.diag_tier_vram = kSlots;   // initially holds experts 0 and 1
        s.admit_uses = 2;
        s.claims_per_row = 128;
        return s;
    };

    // 1. Smooth heat_ mode: uses_ saturation across hysteresis rejection, reset on claim, and cold-slot warming.
    {
        core::ExpertTierSpec s = make_spec("heat-test");
        s.victim_half_life = 64;
        s.admit_ratio = 1.25f;
        s.admit_floor = 1.0f;
        core::ExpertTier tier(s);
        std::string err;
        CHECK(open_tier(tier, h_rows, err));
        CHECK(tier.locate(0, 0).dev != nullptr && tier.locate(0, 1).dev != nullptr);

        // Warm residents 0 and 1 once to heat 1.0 each (threshold to evict: ~1.0 * 1.25 + 1.0 = ~2.25).
        CHECK(step(tier, {0, 1}, err));

        // Miss expert 2 twice: uses_ reaches 2, heat ~1.99 < ~2.22 -> rejected by hysteresis, stays in RAM.
        CHECK(step(tier, {2}, err));
        CHECK(step(tier, {2}, err));
        CHECK(tier.locate(0, 2).dev == nullptr);

        // Miss expert 2 a 3rd (odd) time: heat ~2.97 >= ~2.20. Because uses_ stayed saturated instead of
        // resetting to 0 on rejection, expert 2 promotes immediately on miss #3.
        CHECK(step(tier, {2}, err));
        CHECK(tier.locate(0, 2).dev != nullptr);

        // Cold-slot warming (lv == 0.0f post-forget_use()): 2nd miss of experts 3 and 4 promotes immediately.
        tier.forget_use();
        CHECK(step(tier, {3, 4}, err));
        CHECK(tier.locate(0, 3).dev == nullptr && tier.locate(0, 4).dev == nullptr);
        CHECK(step(tier, {3, 4}, err));
        CHECK(tier.locate(0, 3).dev != nullptr && tier.locate(0, 4).dev != nullptr);
        CHECK(tier.locate(0, 2).dev == nullptr);

        // uses_ was reset when expert 2 promoted earlier, so after eviction it requires 2 misses again.
        tier.forget_use();
        CHECK(step(tier, {2}, err));
        CHECK(tier.locate(0, 2).dev == nullptr);
        CHECK(step(tier, {2}, err));
        CHECK(tier.locate(0, 2).dev != nullptr);
    }

    // 2. Smooth heat_ mode: hot-first promotion sorting under single-slot contention.
    {
        core::ExpertTierSpec s = make_spec("heat-sort");
        s.victim_half_life = 64;
        s.admit_ratio = 1.0f;
        s.admit_floor = 0.001f;
        core::ExpertTier tier(s);
        std::string err;
        CHECK(open_tier(tier, h_rows, err));
        CHECK(tier.locate(0, 0).dev != nullptr && tier.locate(0, 1).dev != nullptr);

        // Both residents 0 and 1 are in lookups 1-2 (protected from eviction while building heats):
        // After step 2: heat[0]~1.99, heat[1]~1.99, heat[5]=1.0 (uses=1), heat[6]~1.99 (uses=2).
        CHECK(step(tier, {0, 1, 6}, err));
        CHECK(step(tier, {0, 1, 5, 6}, err));
        CHECK(tier.locate(0, 5).dev == nullptr && tier.locate(0, 6).dev == nullptr);

        // Step 3: resident 0 stays protected, resident 1 is the sole evictable victim (heat ~1.968).
        // Both expert 5 (heat ~1.989, uses=2) and expert 6 (heat ~2.968, uses=2) qualify against victim 1;
        // expert 5 appears first in ids[], but hot-first sorting must promote expert 6 instead.
        CHECK(step(tier, {0, 5, 6}, err));
        CHECK(tier.locate(0, 0).dev != nullptr);
        CHECK(tier.locate(0, 6).dev != nullptr);
        CHECK(tier.locate(0, 5).dev == nullptr);
        CHECK(tier.locate(0, 1).dev == nullptr);
    }

    // 3. Legacy integer looks_ mode (admit_ratio == 0, admit_floor == 0): 2-miss promotion after forget_use() stays intact.
    {
        core::ExpertTierSpec s = make_spec("legacy-looks");
        s.victim_half_life = 256;
        s.admit_margin = 2;
        core::ExpertTier tier(s);
        std::string err;
        CHECK(open_tier(tier, h_rows, err));
        CHECK(step(tier, {0, 1}, err));
        CHECK(step(tier, {0, 1}, err));
        tier.forget_use();
        // Post-forget_use(): expert 2 hits looks=1 on miss 1, looks=2 on miss 2 -> >= 0 + 2 -> promotes on miss 2.
        CHECK(step(tier, {2}, err));
        CHECK(tier.locate(0, 2).dev == nullptr);
        CHECK(step(tier, {2}, err));
        CHECK(tier.locate(0, 2).dev != nullptr);
    }

    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::printf("expert_tier_heat_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
