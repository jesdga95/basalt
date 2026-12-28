// tests/core/expert_tier_split_test.cpp - coordinated RAM-tier and resident-budget sharing across split stages.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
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

constexpr int kLayers = 3, kExperts = 48, kDim = 256, kQ4K = 12;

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
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_split_test: no GPU, skipped\n");
        return 77;
    }
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const uint64_t blob = L.bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_split_test.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * blob);
    {
        Lcg r{7};
        for (uint8_t& b : data) b = (uint8_t) r.next();
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) ==
          cudaSuccess);
    if (h_rows) {
        // Coordinated split RAM sharing (1 GPU, device = 0): balanced tight budget + asymmetric 0-demand.
        // Experts stay in the file, so every RAM place has its slack.
        const uint64_t one_ram = (uint64_t) kLayers * (blob + core::policy::kPlaceSlack), tight = 22 * one_ram;
        auto make_sp = [&](int vram, uint64_t budget) {
            core::ExpertTierSpec sp;
            sp.area = "basalt test"; sp.name = "split-ram-test";
            sp.n_layers = kLayers; sp.n_expert = kExperts; sp.top_k = 1; sp.n_embd = kDim; sp.n_ff = kDim;
            for (int l = 0; l < kLayers; ++l)
                sp.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
            sp.path = path; sp.fd = fd; sp.range = core::FileRange(path, 0, data.size());
            sp.diag_tier_vram = vram; sp.resident_budget = budget; sp.profile_layers = 2 * kLayers;
            return sp;
        };
        core::ExpertTier::Reserve res_b;
        auto b0 = std::make_unique<core::ExpertTier>(make_sp(8, tight));
        auto b1 = std::make_unique<core::ExpertTier>(make_sp(8, tight));
        core::LoadPlan pl_b; std::string eb;
        bool ok_b = core::ExpertTier::open_split({{b0.get(), res_b, h_rows, 0}, {b1.get(), res_b, h_rows, 0}}, pl_b, eb);
        if (ok_b) { core::Loader ld; ok_b = ld.run(pl_b, eb) && b0->attach(eb) && b1->attach(eb); }
        if (!ok_b) std::fprintf(stderr, "split balanced: %s\n", eb.c_str());
        CHECK(ok_b && b0->ram_bytes() == 11 * one_ram && b1->ram_bytes() == 11 * one_ram);
        CHECK(b0->ram_bytes() + b1->ram_bytes() <= tight && b0->spill().experts == b1->spill().experts);
        auto a0 = std::make_unique<core::ExpertTier>(make_sp(kExperts, tight));
        auto a1 = std::make_unique<core::ExpertTier>(make_sp(8, tight));
        core::LoadPlan pl_a; std::string ea;
        bool ok_a = core::ExpertTier::open_split({{a0.get(), res_b, h_rows, 0}, {a1.get(), res_b, h_rows, 0}}, pl_a, ea);
        if (ok_a) { core::Loader ld; ok_a = ld.run(pl_a, ea) && a0->attach(ea) && a1->attach(ea); }
        if (!ok_a) std::fprintf(stderr, "split asymmetric: %s\n", ea.c_str());
        CHECK(ok_a && a0->ram_bytes() == 0 && a0->spill().experts == 0 && a1->ram_bytes() == tight);
        cudaFreeHost(h_rows);
    }
    platform::close_fd(fd);
    std::printf("expert_tier_split_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
