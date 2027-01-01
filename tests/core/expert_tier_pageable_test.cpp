// tests/core/expert_tier_pageable_test.cpp - pinned host staging ring for VRAM promotions from pageable RAM layers:
// verifies that layers left pageable (e.g. beyond a host pin budget) promote into VRAM copy slots identically to
// CUDA-pinned layers, preserve byte-exact weights across piece-wise pumps and event-gated issue_after(), recycle
// staging slots without leaking across bursts, and never evict permanent main-card homes to pageable RAM.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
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

constexpr int kLayers = 3, kExperts = 48, kSlots = 8, kDim = 256, kQ4K = 12;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

int draw(Lcg& r) {
    const uint32_t a = r.next() % kExperts, b = r.next() % kExperts;
    return (int) std::min(a, b);
}

struct Model {
    int k;
    uint64_t token = 0, tick = 0;
    std::vector<std::vector<std::pair<int, uint64_t>>> res;
    std::vector<uint16_t> uses;
    int64_t hits = 0, misses = 0;
    explicit Model(int k_) : k(k_), res(kLayers), uses((size_t) kLayers * kExperts, 0) {
        for (auto& l : res)
            for (int e = 0; e < kSlots; ++e) l.push_back({e, (uint64_t) e});
        tick = (uint64_t) kLayers * kSlots;
    }
    void begin() {
        if (token / 128 != (token + 1) / 128)
            for (uint16_t& u : uses) u >>= 1;
        ++token;
    }
    void look(int layer, int e) {
        const uint64_t now = ++tick;
        for (auto& [ex, st] : res[(size_t) layer])
            if (ex == e) {
                st = now;
                ++hits;
                return;
            }
        ++misses;
        uint16_t& u = uses[(size_t) layer * kExperts + e];
        if (++u < (uint16_t) k) return;
        u = 0;
        auto victim = res[(size_t) layer].begin();
        for (auto it = res[(size_t) layer].begin(); it != res[(size_t) layer].end(); ++it)
            if (it->second < victim->second) victim = it;
        *victim = {e, now};
    }
};

bool verify_resident_bytes(const core::ExpertTier& tier, const std::vector<uint8_t>& data, uint64_t blob, int& checked) {
    checked = 0;
    std::vector<uint8_t> back(blob);
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) {
            const core::ExpertTier::Source src = tier.locate(l, e);
            if (!src.dev) continue;
            if (cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            if (std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) != 0) return false;
            ++checked;
        }
    return true;
}

core::ExpertTierSpec make_spec(const std::string& path, int fd, size_t data_bytes, uint64_t blob) {
    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "test";
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.top_k = 1;
    spec.n_embd = kDim;
    spec.n_ff = kDim;
    for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, data_bytes);
    spec.diag_tier_ram = kExperts;
    spec.diag_tier_vram = kSlots;
    spec.diag_tier_pin_layers = 1;   // layer 0 CUDA-pinned, layers 1..2 pageable
    return spec;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_pageable_test: no GPU, skipped\n");
        return 77;
    }
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const uint64_t blob = L.bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_pageable_test.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * blob);
    {
        Lcg r{19};
        for (uint8_t& b : data) b = (uint8_t) r.next();
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);

    // 1. Copies-only tier with 2 of 3 layers pageable: promotions follow the exact LRU rule token-by-token
    // and every promoted slot lands byte-exact in VRAM.
    {
        core::ExpertTierSpec spec = make_spec(path, fd, data.size(), blob);
        spec.admit_uses = 2;
        core::ExpertTier tier(spec);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "copies-only pageable open: %s\n", err.c_str());
        CHECK(ok);
        if (!ok) return 1;

        Model model(2);
        Lcg r{1234};
        constexpr int kTokens = 3000;
        for (int t = 0; t < kTokens; ++t) {
            tier.begin_token(1);
            model.begin();
            for (int l = 0; l < kLayers; ++l) {
                const int32_t id = draw(r);
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(l, &id, 1, lk, err));
                tier.promote(l, lk);
                tier.pump(-1, core::ExpertTier::kAllPieces);
                model.look(l, id);
            }
            if (tier.hits() != model.hits) {
                std::fprintf(stderr, "token %d: tier %lld hits, model %lld hits\n", t, (long long) tier.hits(),
                             (long long) model.hits);
                CHECK(false);
                break;
            }
        }
        tier.settle();
        int checked = 0;
        CHECK(verify_resident_bytes(tier, data, blob, checked));
        CHECK(checked == kLayers * kSlots);

        // Verify that pageable layers actually promoted beyond initial 0..kSlots-1 seed.
        bool moved_pageable = false;
        for (int l = 1; l < kLayers; ++l)
            for (int e = kSlots; e < kExperts; ++e)
                moved_pageable = moved_pageable || tier.locate(l, e).dev != nullptr;
        CHECK(moved_pageable);

        // 2. Burst windows with piece-wise pump() + event-gated issue_after() recycle staging slots cleanly
        // and keep fetch() pinned-only on pageable layers.
        cudaStream_t st = nullptr;
        cudaEvent_t ev = nullptr;
        CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
        CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess);
        for (int t = 0; t < 400; ++t) {
            tier.begin_token(4);
            for (int l = 0; l < kLayers; ++l) {
                int32_t ids[12];
                int n = 0;
                while (n < 12) {
                    const int e = draw(r);
                    bool dup = false;
                    for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                    if (!dup) ids[n++] = e;
                }
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(l, ids, 12, lk, err));
                const int nf = tier.fetch(l, lk);
                if (l >= 1) CHECK(nf == 0);   // pageable layers do not synchronous-fetch over PCIe
                if (nf > 0) CHECK(tier.await_fetch(st, err));
                tier.promote(l, lk);
                if (t % 2 == 0) {
                    CHECK(cudaEventRecord(ev, st) == cudaSuccess);
                    tier.issue_after(l, ev);
                } else {
                    tier.mark_gap(st);
                    tier.pump(l, 2);
                }
            }
            if (t % 8 == 7) tier.settle();
        }
        tier.settle();
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        CHECK(verify_resident_bytes(tier, data, blob, checked));
        CHECK(checked == kLayers * kSlots);
        cudaEventDestroy(ev);
        cudaStreamDestroy(st);
    }

    // 3. Permanent main-card homes (keep_homes = true) on pageable layers must never be evicted to pageable RAM.
    {
        core::ExpertTierSpec spec = make_spec(path, fd, data.size(), blob);
        spec.keep_homes = true;
        spec.admit_uses = 1;
        spec.diag_tier_ram = kExperts - kSlots;
        core::ExpertTier tier(spec);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "keep_homes pageable open: %s\n", err.c_str());
        CHECK(ok);
        if (ok) {
            CHECK(tier.main_card_homes() == kSlots);
            // Record initial resident experts on pageable layers (homes 0..kSlots-1).
            for (int t = 0; t < 200; ++t) {
                tier.begin_token(1);
                for (int l = 1; l < kLayers; ++l) {
                    const int32_t id = kSlots + (t % (kExperts - kSlots));
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(l, &id, 1, lk, err));
                    tier.promote(l, lk);
                    tier.pump(-1, core::ExpertTier::kAllPieces);
                }
            }
            tier.settle();
            for (int l = 1; l < kLayers; ++l) {
                for (int e = 0; e < kSlots; ++e) CHECK(tier.locate(l, e).dev != nullptr);
            }
            int checked = 0;
            CHECK(verify_resident_bytes(tier, data, blob, checked));
            CHECK(checked >= kLayers * kSlots);
        }
    }

    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::remove(path.c_str());
    std::printf("expert_tier_pageable_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
