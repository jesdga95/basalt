// tests/core/expert_tier_peerless_test.cpp - a layer no second card takes (ExpertTierSpec::peer_layers) beside a second
// card: its experts never land on the second card while the other layers swap with it, its RAM places are counted in
// ram_bytes() also when the other layers need no RAM, and the experts the cards hold carry the pack's bytes (needs two GPUs).
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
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

constexpr int kLayers = 3, kExperts = 48, kSlots = 8, kDim = 256, kQ4K = 12, kTopK = 6;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

// a skewed draw over the layer: the low ids are hot, so the RAM head and the swaps keep moving
int draw(Lcg& r) {
    const uint32_t u = r.next() % 1000u;
    return u < 700u ? (int) (r.next() % 12u) : (int) (r.next() % (uint32_t) kExperts);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        std::printf("expert_tier_peerless_test: needs two GPUs, skipped\n");
        return 77;
    }
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const uint64_t blob = L.bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_peerless_test.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * blob);
    {
        Lcg r{11};
        for (uint8_t& b : data) b = (uint8_t) r.next();
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    // (a) the second card has room for a few homes a layer and the RAM tier for some: the rest spills to the file and the
    //     layers swap with the second card; (b) main and second card hold every expert of the other layers (no RAM
    //     cover), the excluded layer its share in RAM
    struct Case { int ram; uint64_t keep_mib; };
    for (const Case cs : {Case{16, 4}, Case{kExperts, 20}}) {
        const int ram = cs.ram;
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test-peerless";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = kTopK;
        spec.n_embd = spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = ram;
        spec.diag_tier_vram = kSlots;
        spec.admit_uses = 2;
        spec.peer_layers = kLayers - 1;   // the last layer stays off the second card
        spec.gpus.mode = basalt::program::GpuMode::Peer;
        spec.gpus.cards.resize(2);
        spec.gpus.cards[1].device = 1;
        size_t free1 = 0, total1 = 0;
        cudaSetDevice(1);
        core::gpu_mem_info(&free1, &total1);
        cudaSetDevice(0);
        spec.peer_reserve_mib = (int) ((free1 - (cs.keep_mib << 20)) >> 20);
        auto tier_p = std::make_unique<core::ExpertTier>(spec);
        auto& tier = *tier_p;
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        core::Loader loader;
        if (ok) ok = loader.run(plan, err) && tier.attach(err);
        if (!ok) std::fprintf(stderr, "peerless (ram %d): %s\n", ram, err.c_str());
        CHECK(ok);
        if (ok) {
            CHECK(tier.peer_homes() > 0);
            Lcg r{(uint64_t) 31 + (uint64_t) ram};
            for (int t = 0; t < 600; ++t) {
                tier.begin_token(1);
                for (int l = 0; l < kLayers; ++l) {
                    int32_t ids[kTopK];
                    int n = 0;
                    while (n < kTopK) {
                        const int e = draw(r);
                        bool dup = false;
                        for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                        if (!dup) ids[n++] = e;
                    }
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(l, ids, kTopK, lk, err));
                    tier.fetch(l, lk);
                    CHECK(tier.await_fetch(nullptr, err));
                    tier.promote(l, lk);
                    tier.mark_gap(nullptr);
                    tier.pump(l, 3);
                }
            }
            tier.settle();
            // the excluded layer has no second-card expert; every located expert holds the pack's bytes
            int on_peer_excluded = 0, on_peer = 0, pinned_excluded = 0, pinned_all = 0, bad = 0;
            std::vector<uint8_t> back(blob);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source src = tier.locate(l, e);
                    if (src.peer) (l == kLayers - 1 ? on_peer_excluded : on_peer) += 1;
                    if (l == kLayers - 1 && src.pinned) ++pinned_excluded;
                    if (src.pinned) ++pinned_all;
                    const uint8_t* where = src.dev ? src.dev : src.peer;
                    if (!where || cs.ram < kExperts) continue;   // the bytes are compared without a file spill only
                    if (cudaMemcpy(back.data(), where, blob, cudaMemcpyDefault) != cudaSuccess ||
                        std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) != 0) {
                        ++bad;
                        std::fprintf(stderr, "layer %d expert %d: %s bytes differ\n", l, e, src.dev ? "card" : "second-card");
                    }
                }
            CHECK(on_peer_excluded == 0);
            CHECK(on_peer > 0);
            CHECK(bad == 0);
            // ram_bytes() counts every layer's places, the excluded layer's own too: a blob for every expert held in RAM
            CHECK(tier.ram_bytes() >= (uint64_t) pinned_all * blob);
            std::printf("expert_tier_peerless_test: ram %d, %d second-card homes a layer: %d second-card experts, %d on the excluded layer, %d of its experts "
                        "in RAM, %d in all, ram_bytes %llu\n", ram, tier.peer_homes(), on_peer, on_peer_excluded, pinned_excluded, pinned_all,
                        (unsigned long long) tier.ram_bytes());
        }
        cudaFreeHost(h_rows);
    }
    platform::close_fd(fd);
    std::printf("expert_tier_peerless_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
