// tests/core/expert_tier_unique_test.cpp - unique expert homes with a RAM prompt runway: explicit diagnostic tier caps
// force a spilling tier; its main homes lend into the runway and reclaim restores every borrowed expert's bytes.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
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

constexpr int kLayers = 6, kExperts = 48, kDim = 256, kQ8_0 = 8, kQ4K = 12, kQ6K = 14;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) return 77;

    const kernels::NativeExpertLayout l_xl = kernels::native_expert_layout(kQ8_0, kQ8_0, kDim, kDim);
    const kernels::NativeExpertLayout l_md = kernels::native_expert_layout(kQ6K, kQ6K, kDim, kDim);
    const kernels::NativeExpertLayout l_sm = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    CHECK(l_xl.bytes > l_md.bytes && l_md.bytes > l_sm.bytes);

    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_unique_test.bin";
    std::vector<uint8_t> data;
    std::vector<core::ExpertTierSpec::Layer> layers(kLayers);
    Lcg rng{67890};
    for (int l = 0; l < kLayers; ++l) {
        auto& ly = layers[(size_t) l];
        ly.gu_type = kQ8_0;
        ly.d_type = kQ8_0;
        ly.offset = data.size();
        ly.blob_bytes = l_xl.bytes;
        ly.expert_gu_type.resize(kExperts);
        ly.expert_up_type.resize(kExperts);
        ly.expert_d_type.resize(kExperts);
        ly.expert_offset.resize(kExperts);
        ly.expert_bytes.resize(kExperts);
        uint64_t rel = 0;
        for (int e = 0; e < kExperts; ++e) {
            const int k = e % 8;
            const int ty = k == 0 ? kQ8_0 : (k == 3 || k == 5 ? kQ6K : kQ4K);
            const uint64_t sz = k == 0 ? l_xl.bytes : (k == 3 || k == 5 ? l_md.bytes : l_sm.bytes);
            ly.expert_gu_type[(size_t) e] = ty;
            ly.expert_up_type[(size_t) e] = ty;
            ly.expert_d_type[(size_t) e] = ty;
            ly.expert_offset[(size_t) e] = rel;
            ly.expert_bytes[(size_t) e] = sz;
            const size_t base = data.size();
            data.resize(base + (size_t) sz);
            for (size_t i = 0; i < (size_t) sz; ++i) data[base + i] = (uint8_t) rng.next();
            rel += sz;
        }
    }
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) ==
          cudaSuccess);

    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "test-unique-homes-runway";
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.top_k = 4;
    spec.n_embd = kDim;
    spec.n_ff = kDim;
    spec.layers = layers;
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, data.size());
    spec.unique_homes = true;
    spec.diag_tier_vram = 8;
    spec.diag_tier_ram = 24;
    spec.lend_segment = 2ull << 20;
    spec.admit_uses = 1;
    auto tier_p = std::make_unique<core::ExpertTier>(spec);
    auto& tier = *tier_p;
    core::LoadPlan plan;
    core::ExpertTier::Reserve reserve;
    std::string err;
    bool ok = tier.open(reserve, h_rows, plan, err);
    if (ok) {
        core::Loader loader;
        ok = loader.run(plan, err) && tier.attach(err);
    }
    if (!ok) std::fprintf(stderr, "%s: %s\n", spec.name.c_str(), err.c_str());
    CHECK(ok);
    if (ok) {
        CHECK(tier.main_card_homes() == 8);
        CHECK(tier.spill().experts > 0);
        CHECK(tier.partial_lend());
        auto check_bytes = [&] {
            std::vector<uint8_t> buf(l_xl.bytes);
            for (int l = 0; l < kLayers; ++l) {
                const auto& ly = layers[(size_t) l];
                for (int e = 0; e < kExperts; ++e) {
                    const auto src = tier.locate(l, e);
                    const uint64_t sz = ly.expert_bytes[(size_t) e];
                    const uint8_t* want = data.data() + ly.offset + ly.expert_offset[(size_t) e];
                    if (src.dev) {
                        CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                        CHECK(std::memcmp(buf.data(), want, sz) == 0);
                    } else if (src.pinned) {
                        CHECK(std::memcmp(src.pinned, want, sz) == 0);
                    }
                }
            }
        };
        auto on_card = [&] {
            int n = 0;
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) n += tier.locate(l, e).dev != nullptr;
            return n;
        };
        check_bytes();
        const int64_t before_slots = tier.slots();
        const int before_card = on_card();
        const uint64_t arena = (uint64_t) tier.mapped_base();
        CHECK(before_slots > 0 && before_card > 0 && arena > 0);
        size_t free_b = 0, total_b = 0;
        CHECK(cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
        const uint64_t need = free_b > tier.free_floor()
                                  ? (uint64_t) free_b - tier.free_floor() + arena / 16
                                  : arena / 16;
        CHECK(tier.lend(need));
        CHECK(tier.slots() < before_slots);
        CHECK(on_card() < before_card);
        const int64_t lent_slots = tier.slots();
        const int lent_card = on_card();
        check_bytes();
        // A second loan while the first is outstanding uses the remaining runway places.
        size_t free_b_second = 0, total_b_second = 0;
        CHECK(cudaMemGetInfo(&free_b_second, &total_b_second) == cudaSuccess);
        const uint64_t need_second = free_b_second > tier.free_floor()
                                         ? (uint64_t) free_b_second - tier.free_floor() + arena / 16
                                         : arena / 16;
        CHECK(tier.lend(need_second));
        CHECK(tier.slots() < lent_slots);
        CHECK(on_card() < lent_card);
        const int64_t lent_slots2 = tier.slots();
        const int lent_card2 = on_card();
        check_bytes();
        // Simulate the caches keeping the freed room: reclaim leaves lent homes in their RAM places without failing.
        tier.set_free_floor((int64_t) (free_b >> 20) + 16);
        CHECK(tier.reclaim(err));
        CHECK(!tier.tier_failed());
        CHECK(tier.slots() == lent_slots2);
        CHECK(on_card() == lent_card2);
        check_bytes();
        // Once the room is free again, reclaim restores every home and slot.
        tier.set_free_floor(-1);
        CHECK(tier.reclaim(err));
        CHECK(tier.slots() == before_slots);
        CHECK(on_card() == before_card);
        check_bytes();
        // Asking for more than the arena can free still reports the homes that moved (true) and stays reclaimable.
        size_t free_b2 = 0, total_b2 = 0;
        CHECK(cudaMemGetInfo(&free_b2, &total_b2) == cudaSuccess);
        const uint64_t need2 = free_b2 > tier.free_floor()
                                   ? (uint64_t) free_b2 - tier.free_floor() + arena * 2
                                   : arena * 2;
        CHECK(tier.lend(need2));
        CHECK(tier.slots() < before_slots);
        CHECK(on_card() < before_card);
        check_bytes();
        CHECK(tier.reclaim(err));
        CHECK(tier.slots() == before_slots);
        CHECK(on_card() == before_card);
        check_bytes();
        std::printf("expert_tier_unique_test: %s ok (main=%d, spill=%lld, lent_card=%d/%d)\n",
                    spec.name.c_str(), tier.main_card_homes(), (long long) tier.spill().experts,
                    lent_card, before_card);
    }

    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::printf("expert_tier_unique_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
