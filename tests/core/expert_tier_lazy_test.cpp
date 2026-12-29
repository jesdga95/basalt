// The expert admission threshold under a topic change, with and without scratch fetches.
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

namespace {

int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                       \
        }                                                                     \
    } while (0)

constexpr int kLayers = 3, kExperts = 48, kSlots = 8, kDim = 256, kQ4K = 12;

struct Fixture {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_lazy_test.bin";
    const size_t blob = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim).bytes;
    std::vector<uint8_t> data = std::vector<uint8_t>((size_t) kLayers * kExperts * blob);
    std::vector<uint8_t> back = std::vector<uint8_t>(blob);
    float* rows = nullptr;
    int fd = -1;
    std::unique_ptr<core::ExpertTier> tier;

    ~Fixture() {
        tier.reset();
        if (rows) cudaFreeHost(rows);
        if (fd >= 0) platform::close_fd(fd);
    }

    bool open(bool adaptive, bool scratch = false) {
        uint64_t x = 98765;
        for (uint8_t& b : data) b = (uint8_t) ((x = x * 6364136223846793005ull + 1442695040888963407ull) >> 33);
        {
            std::ofstream file(path, std::ios::binary | std::ios::trunc);
            if (!file.write((const char*) data.data(), (std::streamsize) data.size())) return false;
        }
        fd = platform::open_fd_utf8(path);
        if (fd < 0 || cudaHostAlloc((void**) &rows, 128 * kDim * sizeof(float),
                                     cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
            return false;
        core::ExpertTierSpec s;
        s.area = "basalt test";
        s.name = "adaptive admission";
        s.n_layers = kLayers;
        s.n_expert = kExperts;
        s.top_k = 2;
        s.n_embd = s.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) s.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        s.path = path;
        s.fd = fd;
        s.range = core::FileRange(path, 0, data.size());
        s.diag_tier_ram = kExperts;
        s.diag_tier_vram = kSlots;
        s.pool_workers = 1;
        s.admit_uses = 2;
        s.admit_margin = 2;
        s.victim_half_life = 256;
        s.adaptive_admission = adaptive;
        s.fetch_scratch = scratch ? 4 : 0;
        s.gpus.mode = program::GpuMode::One;
        s.gpus.cards.push_back({});
        tier = std::make_unique<core::ExpertTier>(s);
        core::ExpertTier::Reserve reserve;
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return false;
        reserve.homes = total_b;
        core::LoadPlan plan;
        core::Loader loader;
        std::string err;
        if (tier->open(reserve, rows, plan, err) && loader.run(plan, err) && tier->attach(err)) return true;
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return false;
    }

    bool token(const int32_t (&ids)[2], bool fetch = false, bool expect_repeat = false) {
        std::string err;
        bool fetched = false;
        tier->begin_token(1);
        for (int l = 0; l < kLayers; ++l) {
            core::ExpertTier::Lookup lk;
            if (!tier->lookup(l, ids, 2, lk, err)) { CHECK(false); return false; }
            if (expect_repeat) CHECK(lk.again[0] && lk.again[1]);
            if (fetch && tier->fetch(l, lk) > 0) {
                if (!tier->await_fetch(nullptr, err)) { CHECK(false); return false; }
                fetched = true;
            }
            for (int i = 0; i < 2; ++i) {
                const uint8_t* actual = lk.host[i];
                if (lk.dev[i]) {
                    CHECK(cudaMemcpy(back.data(), lk.dev[i], blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                    actual = back.data();
                }
                const uint8_t* want = data.data() + ((size_t) l * kExperts + (size_t) ids[i]) * blob;
                CHECK(actual && std::memcmp(actual, want, blob) == 0);
            }
            if (fetch) tier->release_fetch(nullptr);
            tier->promote(l, lk);
        }
        tier->settle();
        return fetched;
    }

    bool warm() {
        CHECK(tier->slots() == kLayers * kSlots);
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e)
                if ((tier->locate(l, e).dev != nullptr) != (e < kSlots)) return false;
        for (int round = 0; round < 5; ++round)
            for (int e = 0; e < kSlots; e += 2) token({e, e + 1});
        return true;
    }
};

int tokens_to_admit(bool adaptive, bool soften, bool fetch) {
    Fixture f;
    if (!f.open(adaptive, fetch) || !f.warm()) { CHECK(false); return -1; }
    if (soften) f.tier->soften_use();
    for (int t = 1; t <= 12; ++t) {
        const bool copied = f.token({kSlots, fetch ? kSlots + 1 : 0}, fetch, adaptive && fetch && t == 3);
        if (fetch && t == 2) {
            CHECK(copied && f.tier->promoted() == 0);   // enough uses, but only scratch fits the policy
        }
        if (f.tier->locate(0, kSlots).dev || (fetch && f.tier->locate(0, kSlots + 1).dev)) {
            CHECK(f.tier->slots() == kLayers * kSlots);
            if (!fetch) CHECK(f.tier->promoted() == kLayers);
            return t;
        }
    }
    return -1;
}

void adaptive_admission() {
    CHECK(tokens_to_admit(false, false, false) == 8);
    CHECK(tokens_to_admit(true, false, false) == 7);
    CHECK(tokens_to_admit(true, true, false) == 4);
    CHECK(tokens_to_admit(false, false, true) == 8);
    CHECK(tokens_to_admit(true, false, true) == 7);
}

void adaptive_churn() {
    Fixture f;
    if (!f.open(true)) { CHECK(false); return; }
    uint64_t x = 7;
    for (int t = 0; t < 1500; ++t) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        const int topic = t / 300 * 9, a = (topic + (int) (x >> 40) % 20) % kExperts;
        f.token({a, (a + 1 + (int) (x >> 50) % 5) % kExperts});
        if (t % 300 == 299) {
            f.tier->soften_use();
            CHECK(f.tier->slots() == kLayers * kSlots);
        }
    }
    CHECK(f.tier->promoted() > 20 * kLayers && !f.tier->tier_failed());
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) return 77;
    adaptive_admission();
    adaptive_churn();
    return failures ? 1 : 0;
}
