// tests/core/expert_tier_grow_test.cpp - async ExpertCache zeroing, whole-expert bulk restore/seed above kMaxPending,
// reclaim(restore=false)+grow_start ordering, and two-card overlapped grow_start/grow_finish.
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
// Report a failed completion after the real sync drains the work, without poisoning the CUDA context for the retry.
static std::atomic_bool fail_bulk_sync = false;
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t stream);
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    const cudaError_t result = __real_cudaStreamSynchronize(stream);
    if (result == cudaSuccess && fail_bulk_sync.exchange(false)) return cudaErrorUnknown;
    return result;
}
#endif

#if defined(BASALT_TEST_EXT_REOPEN_PRESSURE) && defined(BASALT_TEST_BULK_SYNC_FAILURE)
// Limit only the reported free VRAM, leaving actual allocation and copies on the card.
static std::atomic<size_t> reported_free = 0;
extern "C" cudaError_t __real_cudaMemGetInfo(size_t* free_b, size_t* total_b);
extern "C" cudaError_t __wrap_cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    const cudaError_t result = __real_cudaMemGetInfo(free_b, total_b);
    const size_t cap = reported_free.load();
    if (result == cudaSuccess && cap) *free_b = std::min(*free_b, cap);
    return result;
}

struct ReportedFree {
    explicit ReportedFree(size_t cap) { reported_free = cap; }
    ~ReportedFree() { reported_free = 0; }
};
#endif

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 4, kExperts = 48, kDim = 256, kQ4K = 12;
constexpr int kBaseTarget = 4, kTotalTarget = 40;   // 4 * 36 = 144 ext slots > kMaxPending (128)

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

bool verify_all_resident(core::ExpertTier& tier, int dev, const std::vector<uint8_t>& data, uint64_t blob,
                         int& out_resident) {
    CHECK(cudaSetDevice(dev) == cudaSuccess);
    std::vector<uint8_t> got((size_t) blob);
    out_resident = 0;
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts; ++e) {
            const core::ExpertTier::Source src = tier.locate(l, e);
            if (!src.dev) continue;
            ++out_resident;
            if (cudaMemcpy(got.data(), src.dev, (size_t) blob, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            const uint8_t* want = data.data() + ((size_t) l * kExperts + (size_t) e) * (size_t) blob;
            if (std::memcmp(got.data(), want, (size_t) blob) != 0) return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_grow_test: no GPU, skipped\n");
        return 77;
    }

    // 1. ExpertCache::open_sized with an explicit non-blocking zero_stream orders subsequent copies on that stream.
    {
        cudaStream_t st = nullptr;
        CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
        core::ExpertCache cache;
        std::string err;
        const std::vector<int64_t> sizes(8, 4096);
        CHECK(cache.open_sized(sizes, 2, 4, err, st));
        std::vector<uint8_t> pat(4096);
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = (uint8_t) ((i * 131 + 17) & 0xff);
        CHECK(cudaMemcpyAsync(cache.device_slot(0), pat.data(), pat.size(), cudaMemcpyHostToDevice, st) == cudaSuccess);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        std::vector<uint8_t> got0(4096, 0), got1(4096, 0xff);
        CHECK(cudaMemcpy(got0.data(), cache.device_slot(0), got0.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(got1.data(), cache.device_slot(1), got1.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(std::memcmp(got0.data(), pat.data(), pat.size()) == 0);
        bool slot1_zero = true;
        for (uint8_t b : got1) slot1_zero = slot1_zero && (b == 0);
        CHECK(slot1_zero);
        cache.close();
        cudaStreamDestroy(st);
    }

    const uint64_t blob = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim).bytes;
    const uint64_t aligned = (blob + 255) / 256 * 256;
    const uint64_t one_each = (uint64_t) kLayers * aligned;

    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_grow_test.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * (size_t) blob);
    Lcg rng{98765};
    for (uint8_t& b : data) b = (uint8_t) rng.next();
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    std::string err;
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    float* h_rows = nullptr;
    CHECK(cudaMallocHost((void**) &h_rows, (size_t) kDim * sizeof(float)) == cudaSuccess);

    auto make_spec = [&](int dev, bool keep_homes, const char* name) {
        core::ExpertTierSpec sp;
        sp.area = "basalt test";
        sp.name = name;
        sp.n_layers = kLayers;
        sp.n_expert = kExperts;
        sp.top_k = 2;
        sp.n_embd = kDim;
        sp.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l)
            sp.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        sp.path = path;
        sp.fd = fd;
        sp.range = core::FileRange(path, 0, data.size());
        sp.diag_tier_ram = kExperts;
        sp.diag_tier_vram = kTotalTarget;
        sp.keep_homes = keep_homes;
        sp.claims_per_row = 4;   // small claim_cap_ verifies bulk restore ignores per-token claim caps
        sp.gpus.mode = program::GpuMode::One;
        sp.gpus.cards.push_back({});
        sp.gpus.cards.back().device = dev;
        return sp;
    };

    auto open_with_ext = [&](core::ExpertTier& tier, int dev, bool keep_homes, uint64_t modules = 0) -> bool {
        CHECK(cudaSetDevice(dev) == cudaSuccess);
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) return false;
        const uint64_t base_room = (uint64_t) kBaseTarget * one_each + one_each / 2;
        if (free_b <= base_room + (uint64_t) kTotalTarget * one_each) return false;
        core::ExpertTier::Reserve res;
        if (keep_homes) res.homes = free_b - base_room;
        else res.copies = free_b - base_room;
        res.beside_homes = 0;
        res.modules = modules;
        core::LoadPlan plan;
        std::string oerr;
        if (!tier.open(res, h_rows, plan, oerr)) {
            std::fprintf(stderr, "open dev %d failed: %s\n", dev, oerr.c_str());
            return false;
        }
        core::Loader ld;
        if (!ld.run(plan, oerr) || !tier.attach(oerr)) {
            std::fprintf(stderr, "attach dev %d failed: %s\n", dev, oerr.c_str());
            return false;
        }
        return true;
    };

    // 2. Single-card homes + ext (> 128 ext slots): shrink -> grow_start -> grow_finish restores exact bytes.
    {
        core::ExpertTier tier(make_spec(0, /*keep_homes=*/true, "grow-homes"));
        CHECK(open_with_ext(tier, 0, /*keep_homes=*/true));
        const int64_t full_slots = tier.slots();
        CHECK(full_slots == kLayers * kTotalTarget);
        // Set a small claim_cap_ via begin_token(1) before shrink/grow to verify bulk restore does not hit claim_cap_.
        tier.begin_token(1);
        int32_t warm[2] = {kBaseTarget, kBaseTarget + 1};
        core::ExpertTier::Lookup lk;
        for (int l = 0; l < kLayers; ++l) CHECK(tier.lookup(l, warm, 2, lk, err));
#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
        // Put a non-profile expert in an ext slot so the retry must preserve the recall, not just reseed the profile.
        int32_t bases[kBaseTarget] = {0, 1, 2, 3};
        int32_t extra = kExperts - 1;
        CHECK(tier.lookup(0, bases, kBaseTarget, lk, err));
        for (int i = 0; i < 2; ++i) {
            tier.begin_token(1);
            CHECK(tier.lookup(0, &extra, 1, lk, err));
            tier.promote(0, lk);
            tier.settle();
        }
        CHECK(tier.locate(0, extra).dev != nullptr);
#endif
        tier.shrink();
        const int64_t base_slots = tier.slots();
        CHECK(base_slots > 0 && full_slots - base_slots > 128);
#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
        CHECK(tier.locate(0, extra).dev == nullptr && tier.locate(0, extra).pinned != nullptr);
        tier.grow_start();
        fail_bulk_sync = true;
        CHECK(!tier.grow_finish());
        CHECK(!fail_bulk_sync && tier.slots() == base_slots);
        int base_resident = 0;
        CHECK(verify_all_resident(tier, 0, data, blob, base_resident));
        CHECK(base_resident == base_slots);
        CHECK(tier.lookup(0, &extra, 1, lk, err) && lk.dev[0] == nullptr && lk.host[0] != nullptr);
        CHECK(lk.host[0] && std::memcmp(lk.host[0], data.data() + (size_t) extra * blob, (size_t) blob) == 0);
#endif
        tier.grow_start();
        CHECK(tier.grow_finish());
        CHECK(tier.slots() == full_slots);
        int n_res = 0;
        CHECK(verify_all_resident(tier, 0, data, blob, n_res));
        CHECK(n_res == full_slots);
#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
        CHECK(tier.locate(0, extra).dev != nullptr);
#endif
        for (int l = 0; l < kLayers; ++l) {
            CHECK(tier.lookup(l, warm, 2, lk, err));
            CHECK(lk.dev[0] != nullptr && lk.dev[1] != nullptr);
        }
    }

#if defined(BASALT_TEST_EXT_REOPEN_PRESSURE) && defined(BASALT_TEST_BULK_SYNC_FAILURE)
    CHECK(cudaSetDevice(0) == cudaSuccess);
    if (!core::current_device_integrated()) {
        // Automatic tiers keep a full raw fit, retry the old plan after a failed partial copy, and commit a successful
        // partial reopen. Exact-cache tiers still refuse the partial count.
        for (bool exact : {false, true}) {
            auto spec = make_spec(0, /*keep_homes=*/true, "grow-pressure");
            if (exact) spec.expert_cache = kLayers * kTotalTarget;
            core::ExpertTier tier(spec);
            CHECK(open_with_ext(tier, 0, /*keep_homes=*/true, 2 * one_each));
            const int64_t full_slots = tier.slots();
            CHECK(full_slots == kLayers * kTotalTarget);
            tier.shrink();
            const int64_t base_slots = tier.slots();
            const size_t full_bytes = (size_t) ((full_slots - base_slots) / kLayers * one_each + core::ExpertCache::kReadPast);
            {
                ReportedFree cap(full_bytes);
                tier.grow_start();
                CHECK(tier.grow_finish());
                CHECK(tier.slots() == full_slots);  // full fit even before module reserve is released
            }
            tier.shrink();
            {
                ReportedFree cap(full_bytes - 1);
                tier.grow_start();
                CHECK(tier.slots() == (exact ? base_slots : full_slots - 3 * kLayers));
                if (!exact) {
                    fail_bulk_sync = true;
                    CHECK(!tier.grow_finish());
                    CHECK(!fail_bulk_sync);
                } else {
                    CHECK(tier.grow_finish());
                }
            }
            CHECK(tier.slots() == base_slots);
            {
                ReportedFree cap(full_bytes);
                tier.grow_start();
                CHECK(tier.grow_finish());
                CHECK(tier.slots() == full_slots);
            }
            tier.shrink();
            tier.begin_token(1);  // modules are no longer reserved during decode
            {
                ReportedFree cap(full_bytes - 1);
                tier.grow_start();
                CHECK(tier.grow_finish());
            }
            const int64_t want = exact ? base_slots : full_slots - kLayers;
            CHECK(tier.slots() == want);
            int n_res = 0;
            CHECK(verify_all_resident(tier, 0, data, blob, n_res));
            CHECK(n_res == want);
            tier.shrink();
            {
                ReportedFree cap(full_bytes);
                tier.grow_start();
                CHECK(tier.grow_finish());
                CHECK(tier.slots() == full_slots);
            }
            CHECK(verify_all_resident(tier, 0, data, blob, n_res));
            CHECK(n_res == full_slots);
        }
    }
#endif

    // 3. Copies-only tier: lend_all -> reclaim(restore=false) -> grow_start -> grow_finish syncs stream-0 base zeroing.
    {
        core::ExpertTier tier(make_spec(0, /*keep_homes=*/false, "grow-copies"));
        CHECK(open_with_ext(tier, 0, /*keep_homes=*/false));
        const int64_t full_slots = tier.slots();
        CHECK(full_slots == kLayers * kTotalTarget);
        tier.shrink();
        CHECK(full_slots - tier.slots() > 128);
        tier.grow();
        tier.lend_all();
        CHECK(tier.slots() == 0);
        // Simulate a full card without allocating the remaining VRAM. The lend must survive until a later retry.
        tier.set_free_floor(1LL << 20);
        bool no_room = false;
        CHECK(!tier.reclaim(err, /*restore=*/true, &no_room));
        CHECK(no_room && !err.empty() && !tier.tier_failed() && tier.slots() == 0);
        CHECK(tier.closed_wanted(0) > tier.free_floor());
        CHECK(tier.locate(0, 0).dev == nullptr && tier.locate(0, 0).pinned != nullptr);
        tier.set_free_floor(-1);
        err.clear();
        CHECK(tier.reclaim(err, /*restore=*/false, &no_room));
        CHECK(!no_room);
        tier.grow_start();
        tier.grow_finish();
        CHECK(tier.slots() == full_slots);
        int n_res = 0;
        CHECK(verify_all_resident(tier, 0, data, blob, n_res));
        CHECK(n_res == full_slots);
#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
        // A failed restore with enough room must never be reported as a capacity shortfall.
        tier.lend_all();
        no_room = true;
        fail_bulk_sync = true;
        CHECK(!tier.reclaim(err, /*restore=*/true, &no_room));
        CHECK(!fail_bulk_sync && !no_room && !err.empty());
#endif
    }

    // 4. Two-card overlapped grow_start/grow_finish.
    if (n_dev >= 2) {
        auto t0 = std::make_unique<core::ExpertTier>(make_spec(0, /*keep_homes=*/true, "grow-card0"));
        auto t1 = std::make_unique<core::ExpertTier>(make_spec(1, /*keep_homes=*/true, "grow-card1"));
        const bool ok0 = open_with_ext(*t0, 0, /*keep_homes=*/true);
        const bool ok1 = open_with_ext(*t1, 1, /*keep_homes=*/true);
        CHECK(ok0 && ok1);
        if (ok0 && ok1) {
            const int64_t s0 = t0->slots(), s1 = t1->slots();
            CHECK(cudaSetDevice(0) == cudaSuccess);
            t0->shrink();
            CHECK(s0 - t0->slots() > 128);
            CHECK(cudaSetDevice(1) == cudaSuccess);
            t1->shrink();
            CHECK(s1 - t1->slots() > 128);
            CHECK(cudaSetDevice(0) == cudaSuccess);
            t0->grow_start();
            CHECK(cudaSetDevice(1) == cudaSuccess);
            t1->grow_start();
            CHECK(cudaSetDevice(0) == cudaSuccess);
            t0->grow_finish();
            CHECK(cudaSetDevice(1) == cudaSuccess);
            t1->grow_finish();
            CHECK(t0->slots() == s0 && t1->slots() == s1);
            int n0 = 0, n1 = 0;
            CHECK(verify_all_resident(*t0, 0, data, blob, n0));
            CHECK(verify_all_resident(*t1, 1, data, blob, n1));
            CHECK(n0 == s0 && n1 == s1);
        }
        CHECK(cudaSetDevice(1) == cudaSuccess);
        t1.reset();
        CHECK(cudaSetDevice(0) == cudaSuccess);
        t0.reset();
    }

    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::printf("expert_tier_grow_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
