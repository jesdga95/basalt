// tests/core/expert_tier_refill_test.cpp - experts of a layer mostly left in the file: whatever way one reaches a window (a RAM
// place, the bus, ahead of its lookup, or the card as its read lands) it has the pack's bytes. Needs a GPU.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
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

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_refill_test: no GPU, skipped\n");
        return 77;
    }
    constexpr int kExperts = 48, kSlots = 8, kDim = 256, kQ4K = 12;
    const uint64_t blob = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim).bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_refill_test.bin";
    std::vector<uint8_t> data((size_t) kExperts * (blob + 2048));
    {
        uint64_t s = 7;
        for (uint8_t& x : data) x = (uint8_t) ((s = s * 6364136223846793005ull + 1442695040888963407ull) >> 33);
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;
    // Alternating page offsets in a copies-only layer. Both the
    // initial load and repeated evictions must preserve the entire blob, including its first and last bytes. With
    // low_ram the refills land in padded places, the file's experts cross to the card as they land, and a forecast (right
    // or wrong) goes over the bus before the lookup.
    for (const bool low_ram : {false, true}) {
        const uint64_t bytes = blob + 2048;
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "refill";
        spec.n_layers = 1;
        spec.n_expert = kExperts;
        spec.top_k = 4;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        spec.layers.push_back({kQ4K, kQ4K, 0, bytes, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, kExperts * bytes);
        spec.diag_tier_ram = 12;
        spec.diag_tier_vram = kSlots;
        spec.fetch_scratch = 4;
        spec.low_ram = low_ram;
        core::ExpertTier tier(spec);
        core::ExpertTier::Reserve reserve;
        reserve.homes = 1ull << 40;   // leave room for copies only
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        core::Loader loader;
        std::string err;
        if (!tier.open(reserve, h_rows, plan, err) || !loader.run(plan, err) || !tier.attach(err)) {
            std::fprintf(stderr, "refill: %s\n", err.c_str());
            return 1;
        }
        CHECK(tier.spill().experts == kExperts - spec.diag_tier_ram);
        std::vector<uint8_t> back((size_t) bytes);
        int reads = 0, fetched = 0, late = 0;
        for (int t = 0; t < 2 * kExperts; ++t) {
            tier.begin_token(1);
            int32_t ids[4];
            for (int i = 0; i < 4; ++i) ids[i] = (2 * t + i) % kExperts;
            core::ExpertTier::Lookup lk;
            if (!tier.lookup(0, ids, 4, lk, err)) {
                std::fprintf(stderr, "refill lookup: %s\n", err.c_str());
                return 1;
            }
            fetched += tier.fetch(0, lk);
            const int n_late = tier.reserve_late(0, lk);
            late += n_late;
            CHECK(tier.await_fetch(nullptr, err));
            if (n_late > 0 && !tier.send_late(lk, nullptr, err)) {
                std::fprintf(stderr, "refill to the card: %s\n", err.c_str());
                return 1;
            }
            if (!tier.await_reads(err)) {
                std::fprintf(stderr, "refill wait: %s\n", err.c_str());
                return 1;
            }
            for (int i = 0; i < 4; ++i) {
                CHECK(!lk.reading[i] || !lk.fetched[i]);
                CHECK(lk.late[i] == (low_ram && lk.reading[i] && lk.dev[i] != nullptr));
                reads += lk.reading[i];
                const uint8_t* got = lk.host[i];
                if (lk.reading[i] && low_ram) {
                    constexpr uint64_t page = platform::DirectFile::alignment();
                    CHECK((uintptr_t) got % page == ids[i] * bytes % page);
                }
                if (lk.dev[i]) {
                    CHECK(cudaMemcpy(back.data(), lk.dev[i], bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                    got = back.data();
                }
                CHECK(got && std::memcmp(got, data.data() + ids[i] * bytes, bytes) == 0);
            }
            tier.release_fetch(nullptr);
            int32_t next[4];
            for (int i = 0; i < 4; ++i) next[i] = (2 * t + 2 + i + (t % 3 == 0)) % kExperts;
            tier.push_ahead(0, next, 4, nullptr);
            tier.read_ahead(0, next, 4);
        }
        tier.settle();
        CHECK(low_ram ? late > 0 && fetched > 0 : late == 0);
        CHECK(reads > kExperts);
        std::printf("expert_tier_refill_test: low_ram %d: %d refills, %d fetched, %d to the card\n", (int) low_ram, reads, fetched, late);
        cudaFreeHost(h_rows);
    }
    if (g_fail == 0) std::printf("expert_tier_refill_test: ok\n");
    return g_fail ? 1 : 0;
}
