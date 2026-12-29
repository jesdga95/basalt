// tests/core/expert_tier_grow_test.cpp - async ExpertCache zeroing, visits beside the lookups of the window before,
// whole-expert bulk restore/seed above kMaxPending, reclaim(restore=false)+grow_start ordering, and two-card overlapped
// grow_start/grow_finish.
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "expert_tier_loan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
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
static std::atomic_int fail_event_sync = 0;   // the nth wait from now reports a failure
extern "C" cudaError_t __real_cudaEventSynchronize(cudaEvent_t event);
extern "C" cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t event) {
    const cudaError_t result = __real_cudaEventSynchronize(event);
    if (result == cudaSuccess && fail_event_sync > 0 && --fail_event_sync == 0) return cudaErrorUnknown;
    return result;
}
static std::atomic_int fail_h2d = 0;   // the nth host-to-device copy from now is refused at submission
static std::atomic_int fail_peer = 0;  // the nth copy of fail_peer_kind from now with GPU 1 current is refused
static cudaMemcpyKind fail_peer_kind = cudaMemcpyHostToDevice;
extern "C" cudaError_t __real_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind, cudaStream_t st);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind, cudaStream_t st) {
    if (kind == cudaMemcpyHostToDevice && fail_h2d > 0 && --fail_h2d == 0) return cudaErrorInvalidValue;
    int dev = -1;
    if (kind == fail_peer_kind && fail_peer > 0 && cudaGetDevice(&dev) == cudaSuccess && dev == 1 && --fail_peer == 0)
        return cudaErrorInvalidValue;
    return __real_cudaMemcpyAsync(dst, src, n, kind, st);
}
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

#include "expert_tier_visits.hpp"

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
    CHECK(cudaMallocHost((void**) &h_rows, 2 * (size_t) kDim * sizeof(float)) == cudaSuccess);
    if (!h_rows) return 1;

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

    // A synthetic tier whose last file expert lies beyond EOF: a failed read must never become a resident blob.
    {
        auto spec = make_spec(0, false, "test-failed-demand-read");
        spec.n_layers = 1;
        spec.layers.resize(1);
        const uint64_t offset = data.size() - (kExperts - 1) * blob;
        spec.layers.front().offset = offset;
        spec.diag_tier_ram = 4;
        spec.diag_tier_vram = 2;
        spec.diag_tier_frozen = true;
        core::ExpertTier tier(spec);
        core::LoadPlan plan;
        core::Loader loader;
        const bool open = tier.open({}, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
        CHECK(open);
        if (!open) return 1;
        const auto resident = [&] {
            int count = 0;
            for (int e = 0; e < kExperts; ++e) count += tier.pinned_blob(0, e) != nullptr;
            return count;
        };
        const int before = resident(), bad = kExperts - 1, good = kExperts - 2;
        core::ExpertTier::Lookup lk;
        CHECK(before > 0 && tier.lookup(0, &bad, 1, lk, err) && lk.reading[0]);
        float x[kDim] = {};
        std::fill_n(h_rows, kDim, -123.f);
        CHECK(!tier.run_reading_cpu(0, x, lk, nullptr, nullptr, nullptr, h_rows, err));
        CHECK(std::all_of(h_rows, h_rows + kDim, [](float v) { return v == -123.f; }));
        CHECK(tier.pinned_blob(0, bad) == nullptr && resident() == before - 1);
        const int ids[] = {good, good};
        CHECK(tier.lookup(0, ids, 2, lk, err) && lk.reading[0] && lk.reading[1]);
        CHECK(tier.await_reads(err) && resident() == before);
        CHECK(lk.host[0] && lk.host[0] == lk.host[1] && std::memcmp(lk.host[0], data.data() + offset + good * blob, blob) == 0);

        // A visit reports the failed read itself, and the next one reads into the place it left vacant.
        spec.visit_reads = true;
        core::ExpertTier visits(spec);
        core::LoadPlan plan2;
        const bool ready = visits.open({}, h_rows, plan2, err) && loader.run(plan2, err) && visits.attach(err);
        CHECK(ready);
        if (!ready) return 1;
        CHECK(visits.visit_reads() == !core::current_device_unified_memory());
        if (visits.visit_reads()) {
            const auto places = [&] {
                int count = 0;
                for (const int32_t place : visits.ram_table()) count += place >= 0;
                return count;
            };
            const int held = places();
            bool reading[1], landed[1];
            CHECK(visits.visit(0, &bad, 1, reading, err) && reading[0]);
            CHECK(visits.next_landed(reading, landed, 1, err) == -1 && places() == held - 1);
            CHECK(visits.visit(0, &good, 1, reading, err) && reading[0]);
            CHECK(visits.next_landed(reading, landed, 1, err) == 1 && landed[0] && places() == held);
            CHECK(visits.next_landed(reading, landed, 1, err) == 0);
            CHECK(std::memcmp(visits.host_blob(0, good), data.data() + offset + good * blob, blob) == 0);
        }
    }

#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
    // Two promotions land in one lookup and the wait for the second fails: neither may be served, then or after a settle.
    {
        auto spec = make_spec(0, false, "test-failed-landing");
        spec.n_layers = 1;
        spec.layers.resize(1);
        spec.diag_tier_vram = kBaseTarget;
        spec.admit_uses = 1;
        core::ExpertTier tier(spec);
        core::LoadPlan plan;
        core::Loader loader;
        const bool open = tier.open({}, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
        CHECK(open);
        if (!open) return 1;
        const int ids[2] = {kExperts - 2, kExperts - 1};
        core::ExpertTier::Lookup lk;
        tier.begin_token();
        CHECK(tier.lookup(0, ids, 2, lk, err) && !lk.dev[0] && !lk.dev[1] && lk.host[0] && lk.host[1]);
        tier.promote(0, lk);
        tier.pump(-1, core::ExpertTier::kAllPieces);
        const auto served = [&] { return tier.residency_table()[(size_t) ids[0]] >= 0 || tier.residency_table()[(size_t) ids[1]] >= 0; };
        CHECK(!served());
        fail_event_sync = 2;
        CHECK(!tier.lookup(0, ids, 2, lk, err));
        CHECK(fail_event_sync == 0 && tier.tier_failed() && !served());
        tier.settle();
        CHECK(!served());
        fail_event_sync = 0;
        err.clear();
    }
    // A fetch whose copy is refused at submission keeps the expert on the CPU, and the slot is never served.
    {
        auto spec = make_spec(0, false, "test-refused-fetch");
        spec.n_layers = 1;
        spec.layers.resize(1);
        spec.diag_tier_vram = kBaseTarget;
        core::ExpertTier tier(spec);
        core::LoadPlan plan;
        core::Loader loader;
        const bool open = tier.open({}, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
        CHECK(open);
        if (!open) return 1;
        const int ids[2] = {kExperts - 2, kExperts - 1};
        core::ExpertTier::Lookup lk;
        tier.begin_token();
        CHECK(tier.lookup(0, ids, 2, lk, err) && !lk.dev[0] && !lk.dev[1] && lk.host[0] && lk.host[1]);
        fail_h2d = 1;
        tier.fetch(0, lk);
        CHECK(fail_h2d == 0 && tier.tier_failed());
        CHECK(!lk.dev[0] && !lk.dev[1] && lk.host[0] && lk.host[1] && !lk.fetched[0] && !lk.fetched[1]);
        const auto served = [&] { return tier.residency_table()[(size_t) ids[0]] >= 0 || tier.residency_table()[(size_t) ids[1]] >= 0; };
        CHECK(!tier.lookup(0, ids, 2, lk, err) && !served());
        tier.settle();
        CHECK(!served());
        fail_h2d = 0;
        err.clear();
    }
    // A second-card exchange piece refused at submission, the slot's bytes out or the incoming expert's in, fails the
    // tier: neither land() nor land_all() publishes any of the moves.
    if (n_dev >= 2) {
        uint64_t free1 = 0, total1 = 0;
        std::string why1;
        CHECK(cudaSetDevice(1) == cudaSuccess);
        const bool mem1_ok = core::device_memory(-1, free1, total1, why1);
        CHECK(cudaSetDevice(0) == cudaSuccess);
        const uint64_t keep1 = (uint64_t) 24 * one_each + (12ull << 20);   // room for some of the homes
        CHECK(mem1_ok && free1 > keep1);
        for (const cudaMemcpyKind kind : {cudaMemcpyDeviceToHost, cudaMemcpyHostToDevice}) {
            if (!mem1_ok || free1 <= keep1) break;
            core::ExpertTierSpec sp = make_spec(0, /*keep_homes=*/false, "test-refused-peer-piece");
            sp.top_k = 6;
            sp.diag_tier_vram = 8;   // at least top_k: each routed expert needs a card copy of its own
            sp.admit_uses = 2;
            sp.share_stride = blob;
            sp.share_max_tokens = 16;
            sp.peer_reserve_mib = (int) ((free1 - keep1) >> 20);
            sp.gpus.mode = program::GpuMode::Peer;
            sp.gpus.cards.resize(2);
            sp.gpus.cards[1].device = 1;
            auto tier_p = std::make_unique<core::ExpertTier>(sp); auto& tier = *tier_p;
            core::LoadPlan plan;
            core::ExpertTier::Reserve res;
            bool ok = tier.open(res, h_rows, plan, err);
            if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
            if (!ok) std::fprintf(stderr, "refused peer piece: %s\n", err.c_str());
            CHECK(ok && tier.peer_homes() > 0);
            if (!ok) break;
            const auto published = [&] {   // the RAM places and every second card's slots
                std::vector<int32_t> v = tier.ram_table();
                for (const auto& p : tier.peers()) v.insert(v.end(), p->residency().begin(), p->residency().end());
                return v;
            };
            // Route only to experts in RAM: the second card's homes go cold, so after kPeerMoveAge lookups a repeat
            // miss takes one of their slots (move_to_peer) instead of a main-card copy.
            std::vector<std::vector<int32_t>> cold(kLayers);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e)
                    if (tier.home_card(l, e) < 0 && !tier.locate(l, e).dev) cold[(size_t) l].push_back(e);
            Lcg r{99};
            bool refused = false;
            for (int t = 0; t < 1000 && !refused; ++t) {
                tier.begin_token(1);
                for (int l = 0; l < kLayers && !refused; ++l) {
                    const std::vector<int32_t>& c = cold[(size_t) l];
                    CHECK(c.size() >= 6);
                    if (c.size() < 6) break;
                    int32_t ids[6];
                    for (int n = 0; n < 6;) {
                        const int32_t e = c[r.next() % c.size()];
                        if (std::find(ids, ids + n, e) == ids + n) ids[n++] = e;
                    }
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(l, ids, 6, lk, err));
                    tier.promote(l, lk);
                    tier.mark_gap(nullptr);
                    const std::vector<int32_t> before = published();
                    fail_peer_kind = kind;
                    fail_peer = 1;   // only issue_peer() copies to or from GPU 1 inside pump()
                    tier.pump(l, 3);
                    refused = fail_peer == 0;
                    fail_peer = 0;
                    if (!refused) continue;
                    CHECK(tier.tier_failed());
                    CHECK(published() == before);   // land(l) published nothing
                    tier.settle();
                    CHECK(published() == before);   // nor did land_all()
                }
            }
            CHECK(refused);   // a second-card exchange piece was issued and refused
            std::printf("expert_tier_grow_test: refused second-card %s piece %s\n",
                        kind == cudaMemcpyDeviceToHost ? "slot out" : "slot in", refused ? "seen" : "never issued");
            err.clear();
        }
    }
#endif

    // The tiny tiers below reserve all but their target base from device_memory(). On a shared
    // pool the default RAM floor would be charged on top, leaving no room even for one slot.
    platform::set_ram_reserve(0);
    auto open_with_ext = [&](core::ExpertTier& tier, int dev, bool keep_homes) -> bool {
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
        res.modules = 0;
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
        auto tier_p = std::make_unique<core::ExpertTier>(make_spec(0, /*keep_homes=*/true, "grow-homes")); auto& tier = *tier_p;
        if (!open_with_ext(tier, 0, /*keep_homes=*/true)) return 1;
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

    // 2b. A shift in free VRAM leaves a partial extension, closed_wanted reports the remainder, and room returning regrows it.
    {
        auto tier_p = std::make_unique<core::ExpertTier>(make_spec(0, /*keep_homes=*/true, "grow-partial"));
        auto& tier = *tier_p;
        if (!open_with_ext(tier, 0, /*keep_homes=*/true)) return 1;
        const int64_t full_slots = tier.slots();
        tier.shrink();
        const int64_t base_slots = tier.slots();
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        CHECK(core::device_memory(-1, free_b, total_b, why));
        const uint64_t full_ext_bytes = (uint64_t) (kTotalTarget - kBaseTarget) * one_each;
        const uint64_t half_room = full_ext_bytes / 2;
        if (free_b > half_room + (1ull << 20)) {
            tier.set_free_floor((int64_t) ((free_b - half_room) >> 20));
            tier.grow_start();
            CHECK(tier.grow_finish());
            const int64_t partial_slots = tier.slots();
            CHECK(partial_slots > base_slots && partial_slots < full_slots);
            CHECK(tier.closed_wanted(0) > 0);
            tier.set_free_floor(-1);
            tier.grow_start();
            CHECK(tier.grow_finish());
            CHECK(tier.slots() == full_slots);
            CHECK(tier.closed_wanted(0) == 0);
            int n_res = 0;
            CHECK(verify_all_resident(tier, 0, data, blob, n_res));
            CHECK(n_res == full_slots);
        }
    }

    // 3. Copies-only tier: lend_all -> reclaim(restore=false) -> grow_start -> grow_finish syncs stream-0 base zeroing.
    {
        auto tier_p = std::make_unique<core::ExpertTier>(make_spec(0, /*keep_homes=*/false, "grow-copies")); auto& tier = *tier_p;
        if (!open_with_ext(tier, 0, /*keep_homes=*/false)) return 1;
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

    // 3b. Windows whose computing thread reads their misses (visit) while this one learns the window before, each layer behind
    // its merge, with the ext slots closed and opened again between some: every expert computed, every card slot and every
    // RAM place has the file's bytes.
    {
        auto spec = make_spec(0, /*keep_homes=*/true, "test-visit-reads");
        spec.visit_reads = true;
        spec.diag_tier_ram = 12;
        spec.diag_tier_vram = 2 * kBaseTarget;
        auto tier_p = std::make_unique<core::ExpertTier>(spec); auto& tier = *tier_p;
        if (!open_with_ext(tier, 0, /*keep_homes=*/true)) return 1;
        CHECK(tier.visit_reads() == !core::current_device_unified_memory());
        if (tier.visit_reads()) {
            CHECK(tier.slots() == kLayers * 2 * kBaseTarget);
            check_visits(tier, data, blob);
        }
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

    // 4b. lead_copies=true beside a peer card: descending seed_stamp and copy_first across lend/reclaim.
    if (n_dev >= 2) {
        uint64_t free1 = 0, total1 = 0;
        std::string why1;
        CHECK(cudaSetDevice(1) == cudaSuccess);
        const bool mem1_ok = core::device_memory(-1, free1, total1, why1);
        CHECK(cudaSetDevice(0) == cudaSuccess);
        // The peer allocates its worker buffers before measuring expert room.
        const uint64_t keep1 = (uint64_t) 24 * one_each + (12ull << 20);
        if (mem1_ok && free1 > keep1) {
            core::ExpertTierSpec sp = make_spec(0, /*keep_homes=*/false, "lead-copies");
            sp.lead_copies = true;
            sp.diag_tier_ram = -1;
            sp.diag_tier_vram = kExperts;
            sp.share_stride = blob;
            sp.share_max_tokens = 16;
            sp.lend_segment = core::vmm::granularity();
            sp.peer_reserve_mib = (int) ((free1 - keep1) >> 20);
            sp.gpus.mode = program::GpuMode::Peer;
            sp.gpus.cards.resize(2);
            sp.gpus.cards[0].device = 0;
            sp.gpus.cards[1].device = 1;
            auto tier_p = std::make_unique<core::ExpertTier>(sp); auto& tier = *tier_p;
            core::LoadPlan plan;
            core::ExpertTier::Reserve res;
            bool ok = tier.open(res, h_rows, plan, err);
            if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
            if (!ok) std::fprintf(stderr, "lead copies: %s\n", err.c_str());
            CHECK(ok);
            if (ok) {
                std::vector<int> ram_only, both;
                // locate returns the main copy first. Query peer residency independently for duplicates.
                const auto* peer = tier.peer_for(0);
                for (int e = 0; e < kExperts; ++e) {
                    if (!tier.locate(0, e).dev) continue;
                    if (peer && peer->has(0, e)) both.push_back(e);
                    else ram_only.push_back(e);
                }
                CHECK(!ram_only.empty() && !both.empty());
                if (ram_only.size() >= 2) {
                    const int32_t pair[] = {ram_only[0], ram_only[1]};
                    uint64_t rec[2]{};
                    tier.stamps_of(0, pair, 2, rec);
                    CHECK(rec[0] > rec[1]);
                }
                for (int e : both) {
                    const int32_t id = e;
                    tier.begin_token();
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(0, &id, 1, lk, err));
                }
                tier.settle();
                uint64_t free_b = 0, total_b = 0;
                std::string why;
                CHECK(core::device_memory(-1, free_b, total_b, why));
                const int64_t before = tier.slots();
                const uint64_t want = (free_b > tier.free_floor() ? free_b - tier.free_floor() : 0) + sp.lend_segment;
                CHECK(tier.lend(want));
                CHECK(tier.slots() < before);
                int kept0 = 0, ram_kept = 0;
                for (int e = 0; e < kExperts; ++e) kept0 += tier.locate(0, e).dev != nullptr;
                for (int e : ram_only) ram_kept += tier.locate(0, e).dev != nullptr;
                CHECK(ram_kept == std::min<int>((int) ram_only.size(), kept0));
                CHECK(tier.reclaim(err, /*restore=*/true));
                CHECK(tier.slots() == before);
            }
        }
    }

    // 4c. ExpertTier::tune_share preserves explicit asymmetric per-card peer_reserves_mib (both tight and loose).
    if (n_dev >= 2) {
        uint64_t free1 = 0, total1 = 0;
        std::string why1;
        CHECK(cudaSetDevice(1) == cudaSuccess);
        const bool mem1_ok = core::device_memory(-1, free1, total1, why1);
        CHECK(cudaSetDevice(0) == cudaSuccess);
        constexpr uint64_t kShareStride = 4ull << 20;
        constexpr int kShareTokens = 4096;
        prefill::PeerShare::Dims ref_base;
        ref_base.n_embd = kDim;
        ref_base.n_ff = kDim;
        ref_base.group_bytes = (size_t) kShareStride * (size_t) ref_base.launch_experts;
        ref_base.act_bytes = prefill::mmq::q8_bytes(kShareTokens, kDim);
        ref_base.max_tokens = kShareTokens;
        ref_base.max_rows = (int64_t) kShareTokens * 4;
        ref_base.n_expert = kExperts;
        const uint64_t base_peer = prefill::PeerShare::peer_bytes(ref_base);
        // Leave enough room for open_plain + base PeerShare + peer slots, with < acc_keep (84 MiB) above tight_mib.
        const uint64_t headroom = base_peer + (64ull << 20) + (uint64_t) kExperts * one_each;
        if (mem1_ok && free1 > headroom + (256ull << 20)) {
            const int tight_mib = (int) ((free1 - headroom) >> 20);

            int tight_cap = 0, loose_cap = 0;
            // Tight per-card reserve {tight_mib, 64} with small scalar default 64: must not grow above base_peer.
            {
                core::ExpertTierSpec sp = make_spec(0, /*keep_homes=*/false, "peer-reserve-tight");
                sp.diag_tier_ram = kExperts;
                sp.diag_tier_vram = 4;
                sp.share_stride = kShareStride;
                sp.share_max_tokens = kShareTokens;
                sp.peer_reserve_mib = 64;
                sp.peer_reserves_mib = {tight_mib, 64};
                sp.gpus.mode = program::GpuMode::Peer;
                sp.gpus.cards.resize(2);
                sp.gpus.cards[0].device = 0;
                sp.gpus.cards[1].device = 1;
                auto tier_p = std::make_unique<core::ExpertTier>(sp); auto& tier = *tier_p;
                core::LoadPlan plan;
                core::ExpertTier::Reserve res;
                bool ok = tier.open(res, h_rows, plan, err);
                if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
                if (!ok) std::fprintf(stderr, "peer-reserve-tight: %s\n", err.c_str());
                CHECK(ok);
                if (ok && tier.peer_share()) {
                    const prefill::PeerShare::Dims& td = tier.peer_share()->dims();
                    const uint64_t tight_bytes = (uint64_t) tight_mib << 20;
                    CHECK(td.peer_reserve_bytes == tight_bytes);
                    CHECK(prefill::PeerShare::peer_bytes(td) <= base_peer);
                    uint64_t f_after = 0, t_after = 0;
                    CHECK(cudaSetDevice(1) == cudaSuccess);
                    CHECK(core::device_memory(-1, f_after, t_after, why1));
                    CHECK(cudaSetDevice(0) == cudaSuccess);
                    CHECK(f_after >= tight_bytes);
                    // Any dynamic staging estimated by stage_capacity must fit strictly above tight_bytes.
                    tight_cap = tier.peer_share()->stage_capacity(kShareTokens);
                    const int rpb = td.stage_experts > 0 ? td.stage_experts : td.launch_experts;
                    const int extra_bufs = std::max(0, tight_cap / rpb - td.stage_bufs);
                    CHECK((uint64_t) extra_bufs * (uint64_t) td.group_bytes <= f_after - tight_bytes);
                }
            }
            // Flipped asymmetric list {64, tight_mib} with high scalar default tight_mib: peer 0 uses 64 MiB and grows.
            {
                core::ExpertTierSpec sp = make_spec(0, /*keep_homes=*/false, "peer-reserve-loose");
                sp.diag_tier_ram = kExperts;
                sp.diag_tier_vram = 4;
                sp.share_stride = kShareStride;
                sp.share_max_tokens = kShareTokens;
                sp.peer_reserve_mib = tight_mib;
                sp.peer_reserves_mib = {64, tight_mib};
                sp.gpus.mode = program::GpuMode::Peer;
                sp.gpus.cards.resize(2);
                sp.gpus.cards[0].device = 0;
                sp.gpus.cards[1].device = 1;
                auto tier_p = std::make_unique<core::ExpertTier>(sp); auto& tier = *tier_p;
                core::LoadPlan plan;
                core::ExpertTier::Reserve res;
                bool ok = tier.open(res, h_rows, plan, err);
                if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
                if (!ok) std::fprintf(stderr, "peer-reserve-loose: %s\n", err.c_str());
                CHECK(ok);
                if (ok && tier.peer_share()) {
                    const prefill::PeerShare::Dims& td = tier.peer_share()->dims();
                    CHECK(td.peer_reserve_bytes == (64ull << 20));
                    CHECK(prefill::PeerShare::peer_bytes(td) > base_peer);
                    CHECK(td.stage_bufs == 4 && td.launch_rows == 4096);
                    uint64_t f_after = 0, t_after = 0;
                    CHECK(cudaSetDevice(1) == cudaSuccess);
                    CHECK(core::device_memory(-1, f_after, t_after, why1));
                    CHECK(cudaSetDevice(0) == cudaSuccess);
                    CHECK(f_after >= (64ull << 20));
                    loose_cap = tier.peer_share()->stage_capacity(kShareTokens);
                    CHECK(tight_cap < loose_cap);
                }
            }
        }
    }

    // 5-7. Multi-class bin-packing (D2D BFS relocation), homes-mode isolation, plan_ext_classes rank_off,
    //      and full-card weighted-base rebalancing.
    {
        constexpr int kQ8_0 = 8;
        const kernels::NativeExpertLayout L_big = kernels::native_expert_layout(kQ8_0, kQ8_0, kDim, kDim);
        const kernels::NativeExpertLayout L_sm = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
        CHECK(L_big.bytes > L_sm.bytes);

        auto build_mixed_file = [&](const std::string& mpath, auto is_big_fn,
                                    std::vector<uint8_t>& mdata, std::vector<core::ExpertTierSpec::Layer>& mlayers) -> int {
            mdata.clear();
            mlayers.clear();
            Lcg mrng{0x123456789abcdef0ull};
            uint64_t foff = 0;
            for (int l = 0; l < kLayers; ++l) {
                core::ExpertTierSpec::Layer ly;
                ly.gu_type = kQ8_0;
                ly.d_type = kQ8_0;
                ly.offset = foff;
                ly.blob_bytes = L_big.bytes;
                ly.expert_gu_type.resize(kExperts);
                ly.expert_d_type.resize(kExperts);
                ly.expert_offset.resize(kExperts);
                ly.expert_bytes.resize(kExperts);
                uint64_t loff = 0;
                for (int e = 0; e < kExperts; ++e) {
                    const bool big = is_big_fn(l, e);
                    const uint64_t sz = big ? L_big.bytes : L_sm.bytes;
                    ly.expert_gu_type[(size_t) e] = big ? kQ8_0 : kQ4K;
                    ly.expert_d_type[(size_t) e] = big ? kQ8_0 : kQ4K;
                    ly.expert_offset[(size_t) e] = loff;
                    ly.expert_bytes[(size_t) e] = sz;
                    const size_t base = mdata.size();
                    mdata.resize(base + (size_t) sz);
                    for (size_t i = 0; i < (size_t) sz; ++i)
                        mdata[base + i] = (uint8_t) ((mrng.next() ^ (uint32_t) (l * 97 + e * 13 + i)) & 0xff);
                    loff += sz;
                }
                mlayers.push_back(std::move(ly));
                foff += loff;
            }
            {
                std::ofstream f(mpath, std::ios::binary | std::ios::trunc);
                f.write(reinterpret_cast<const char*>(mdata.data()), (std::streamsize) mdata.size());
            }
            return platform::open_fd_utf8(mpath);
        };

        auto verify_mixed = [&](core::ExpertTier& tier, const std::vector<uint8_t>& mdata,
                                const std::vector<core::ExpertTierSpec::Layer>& mlayers, int& out_res) -> bool {
            std::vector<uint8_t> got((size_t) L_big.bytes);
            out_res = 0;
            for (int l = 0; l < kLayers; ++l) {
                const auto& ly = mlayers[(size_t) l];
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source src = tier.locate(l, e);
                    if (!src.dev) continue;
                    ++out_res;
                    const uint64_t sz = ly.expert_bytes[(size_t) e];
                    if (cudaMemcpy(got.data(), src.dev, (size_t) sz, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
                    const uint8_t* want = mdata.data() + ly.offset + ly.expert_offset[(size_t) e];
                    if (std::memcmp(got.data(), want, (size_t) sz) != 0) return false;
                }
            }
            return true;
        };

        // Case 5: Multi-class bin-packing deadlock rescue via D2D BFS relocation in restore_enqueue().
        // Experts 0..31 are small (Q4_K), 32..47 are large (Q8_0); all 48 fit on card.
        // Touch only small experts so lend() packs them into ALL kept slots (including kept Q8_0 slots) and evicts
        // large experts 32..47; reclaim(restore=true) must relocate small experts into reopened Q4_K slots and restore
        // 100% (192/192) residency with exact bytes.
        {
            const std::string mp = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_mc_bfs.bin";
            std::vector<uint8_t> mdata;
            std::vector<core::ExpertTierSpec::Layer> mlayers;
            const int mfd = build_mixed_file(mp, [](int, int e) { return e >= 32; }, mdata, mlayers);
            CHECK(mfd >= 0);
            core::ExpertTierSpec sp;
            sp.area = "basalt test";
            sp.name = "mc-bfs";
            sp.n_layers = kLayers;
            sp.n_expert = kExperts;
            sp.top_k = 4;
            sp.n_embd = kDim;
            sp.n_ff = kDim;
            sp.layers = mlayers;
            sp.path = mp;
            sp.fd = mfd;
            sp.range = core::FileRange(mp, 0, mdata.size());
            sp.diag_tier_ram = kExperts;
            sp.diag_tier_vram = kExperts;
            sp.keep_homes = false;
            sp.lend_segment = core::vmm::granularity();
            auto tier_p = std::make_unique<core::ExpertTier>(sp); auto& tier = *tier_p;
            core::LoadPlan plan;
            std::string err;
            core::ExpertTier::Reserve res;
            bool ok = tier.open(res, h_rows, plan, err);
            if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
            CHECK(ok);
            if (ok) {
                int n_init = 0;
                CHECK(verify_mixed(tier, mdata, mlayers, n_init));
                CHECK(n_init == kLayers * kExperts);
                // Seeding stamps in profile order even when a larger expert follows a smaller one.
                const int32_t boundary[] = {31, 32};
                uint64_t recency[2]{};
                tier.stamps_of(0, boundary, 2, recency);
                CHECK(recency[0] < recency[1]);
                // Stamp ONLY small experts (0..31) so keep_hottest packs small experts into kept big slots
                for (int round = 0; round < 2; ++round) {
                    for (int l = 0; l < kLayers; ++l) {
                        for (int e = 0; e < 32; e += 4) {
                            const int32_t ids[4] = {e, e + 1, e + 2, e + 3};
                            tier.begin_token();
                            core::ExpertTier::Lookup lk; CHECK(tier.lookup(l, ids, 4, lk, err));
                        }
                    }
                }
                tier.settle();
                uint64_t free_b = 0, total_b = 0;
                std::string why;
                CHECK(core::device_memory(-1, free_b, total_b, why));
                const uint64_t half = tier.slots_by_card()[0].bytes / 2;
                const uint64_t want_free = (free_b > tier.free_floor() ? free_b - tier.free_floor() : 0) + half;
                CHECK(tier.lend(want_free));
                CHECK(tier.slots() < kLayers * kExperts);
                CHECK(tier.reclaim(err, /*restore=*/true));
                CHECK(tier.slots() == kLayers * kExperts);
                int n_after = 0;
                CHECK(verify_mixed(tier, mdata, mlayers, n_after));
                CHECK(n_after == kLayers * kExperts);
                for (int l = 0; l < kLayers; ++l)
                    for (int e = 32; e < kExperts; ++e)
                        CHECK(tier.locate(l, e).dev != nullptr);
            }
            // Leave just the first segment. Slots are interleaved across layers, so the
            // first empty layer must recall even the expert retained by the preceding layer.
            // A scratch loan restores from recall alone, without the ranked refill fallback.
            const uint64_t seg = sp.lend_segment;
            const int first_empty = (int) (seg / ((L_big.bytes + 255) / 256 * 256));
            if (first_empty > 0 && first_empty < 32) {
                sp.n_layers = first_empty + 1;
                sp.layers.assign((size_t) sp.n_layers, mlayers.front());
                auto loan_p = std::make_unique<core::ExpertTier>(sp); auto& loan = *loan_p;
                core::LoadPlan load;
                core::Loader loader;
                if (loan.open(res, h_rows, load, err) && loader.run(load, err) && loan.attach(err)) {
                    uint64_t avail = 0, total = 0;
                    CHECK(core::device_memory(-1, avail, total, err));
                    const uint64_t mapped = loan.slots_by_card()[0].bytes;
                    CHECK(loan.lend(avail - loan.free_floor() + mapped - seg, /*scratch=*/true));
                    CHECK(loan.slots() == first_empty);
                    int retained = 0;
                    for (int e = 0; e < kExperts; ++e) {
                        if (loan.locate(first_empty - 1, e).dev) ++retained;
                        CHECK(loan.locate(first_empty, e).dev == nullptr);
                    }
                    CHECK(retained == 1);
                    CHECK(loan.locate(first_empty - 1, kExperts - 1).dev != nullptr);
                    CHECK(loan.reclaim(err, /*restore=*/true));
                    for (int e = 0; e < kExperts; ++e)
                        CHECK(loan.locate(first_empty, e).dev != nullptr);
                } else {
                    CHECK(false);
                }
            }
            platform::close_fd(mfd);
        }

        // Case 6: Multi-class homes mode (keep_homes=true) never moves main-homed experts into ext_.
        {
            const std::string mp = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_mc_homes.bin";
            std::vector<uint8_t> mdata;
            std::vector<core::ExpertTierSpec::Layer> mlayers;
            const int mfd = build_mixed_file(mp, [](int, int e) { return e >= 12 && e < 24; }, mdata, mlayers);
            CHECK(mfd >= 0);
            core::ExpertTierSpec sp;
            sp.area = "basalt test";
            sp.name = "mc-homes";
            sp.n_layers = kLayers;
            sp.n_expert = kExperts;
            sp.top_k = 4;
            sp.n_embd = kDim;
            sp.n_ff = kDim;
            sp.layers = mlayers;
            sp.path = mp;
            sp.fd = mfd;
            sp.range = core::FileRange(mp, 0, mdata.size());
            sp.diag_tier_ram = kExperts;
            sp.keep_homes = true;
            sp.expert_cache = kLayers * kExperts;
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            CHECK(core::device_memory(-1, free_b, total_b, why));
            const uint64_t sm_layer = (uint64_t) kLayers * ((L_sm.bytes + 255) / 256 * 256);
            core::ExpertTier::Reserve res;
            res.homes = free_b - (12 * sm_layer + sm_layer / 2);
            res.beside_homes = 0;
            res.modules = 0;
            auto tier_p = std::make_unique<core::ExpertTier>(sp); auto& tier = *tier_p;
            core::LoadPlan plan;
            std::string err;
            bool ok = tier.open(res, h_rows, plan, err);
            if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
            CHECK(ok);
            if (ok) {
                CHECK(tier.main_card_homes() > 0 && tier.main_card_homes() < kExperts);
                const int nh = (int) tier.main_card_homes();
                std::vector<const uint8_t*> home_ptrs((size_t) kLayers * nh);
                for (int l = 0; l < kLayers; ++l)
                    for (int e = 0; e < nh; ++e) {
                        home_ptrs[(size_t) l * nh + e] = tier.locate(l, e).dev;
                        CHECK(home_ptrs[(size_t) l * nh + e] != nullptr);
                    }
                int n_init = 0;
                CHECK(verify_mixed(tier, mdata, mlayers, n_init));
                CHECK(n_init == kLayers * kExperts);
                tier.shrink();
                tier.grow_start();
                CHECK(tier.grow_finish());
                int n_after = 0;
                CHECK(verify_mixed(tier, mdata, mlayers, n_after));
                CHECK(n_after == kLayers * kExperts);
                for (int l = 0; l < kLayers; ++l)
                    for (int e = 0; e < nh; ++e)
                        CHECK(tier.locate(l, e).dev == home_ptrs[(size_t) l * nh + e]);
            }
            platform::close_fd(mfd);
        }

        // Case 7: plan_ext_classes() rank_off in copies mode + unequal layer_weights full-card rebalance.
        // Ranks 0..23 are small (Q4_K), ranks 24..47 are large (Q8_0); layer_weights are skewed {1.5, 1.25, 0.75, 0.5};
        // base opens 24/layer and ext_ opens 24/layer (total 48/48). Every layer must achieve 48/48 residency.
        {
            const std::string mp = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_mc_rebal.bin";
            std::vector<uint8_t> mdata;
            std::vector<core::ExpertTierSpec::Layer> mlayers;
            const int mfd = build_mixed_file(mp, [](int, int e) { return e >= 24; }, mdata, mlayers);
            CHECK(mfd >= 0);
            core::ExpertTierSpec sp;
            sp.area = "basalt test";
            sp.name = "mc-rebal";
            sp.n_layers = kLayers;
            sp.n_expert = kExperts;
            sp.top_k = 4;
            sp.n_embd = kDim;
            sp.n_ff = kDim;
            sp.layers = mlayers;
            sp.path = mp;
            sp.fd = mfd;
            sp.range = core::FileRange(mp, 0, mdata.size());
            sp.diag_tier_ram = kExperts;
            sp.keep_homes = false;
            sp.layer_weights = {1.5f, 1.25f, 0.75f, 0.5f};
            sp.expert_cache = kLayers * kExperts;
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            CHECK(core::device_memory(-1, free_b, total_b, why));
            // Reserve enough during open() so base gets ~24/layer (skewed by layer_weights), then plan_ext() opens the rest.
            const uint64_t sm_layer = (uint64_t) kLayers * ((L_sm.bytes + 255) / 256 * 256);
            core::ExpertTier::Reserve res;
            res.copies = free_b - (24 * sm_layer + sm_layer / 2);
            res.beside_homes = 0;
            res.modules = 0;
            auto tier_p = std::make_unique<core::ExpertTier>(sp); auto& tier = *tier_p;
            core::LoadPlan plan;
            std::string err;
            bool ok = tier.open(res, h_rows, plan, err);
            if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
            CHECK(ok);
            if (ok) {
                CHECK(tier.slots() == kLayers * kExperts);
                int n_res = 0;
                CHECK(verify_mixed(tier, mdata, mlayers, n_res));
                CHECK(n_res == kLayers * kExperts);
                // Verify ext_ actually opened and shrinks/grows cleanly back to 100% residency
                tier.shrink();
                CHECK(tier.slots() < kLayers * kExperts);
                tier.grow_start();
                CHECK(tier.grow_finish());
                CHECK(tier.slots() == kLayers * kExperts);
                int n_after = 0;
                CHECK(verify_mixed(tier, mdata, mlayers, n_after));
                CHECK(n_after == kLayers * kExperts);
            }
            platform::close_fd(mfd);
        }

        // Case 8: The weighted base puts most slots on the two Q8_0 layers. Rebalancing moves some to the
        // smaller Q4_K layers, freeing memory. A larger uniform extension would overfill the heavy layers.
        {
            const std::string mp = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_mc_partial.bin";
            std::vector<uint8_t> mdata;
            core::ExpertTierSpec sp;
            const int mfd = build_mixed_file(mp, [](int l, int) { return l < 2; }, mdata, sp.layers);
            CHECK(mfd >= 0);
            sp.area = "basalt test";
            sp.name = "mc-partial";
            sp.n_layers = kLayers;
            sp.n_expert = kExperts;
            sp.top_k = 4;
            sp.n_embd = sp.n_ff = kDim;
            sp.path = mp;
            sp.fd = mfd;
            sp.range = core::FileRange(mp, 0, mdata.size());
            sp.diag_tier_ram = kExperts;
            sp.keep_homes = false;
            sp.layer_weights = {1.9f, 1.9f, 0.1f, 0.1f};
            uint64_t free_b = 0, total_b = 0;
            std::string err;
            CHECK(core::device_memory(-1, free_b, total_b, err));
            core::ExpertTier::Reserve res;
            // Leave about 23 base slots per layer and room for a partial extension, not a full card.
            res.copies = free_b - (19ull << 20);
            res.beside_homes = free_b - (28ull << 20);
            res.modules = 0;
            auto tier_p = std::make_unique<core::ExpertTier>(sp); auto& tier = *tier_p;
            core::LoadPlan plan;
            bool ok = tier.open(res, h_rows, plan, err);
            if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
            CHECK(ok);
            if (ok) {
                int resident = 0;
                CHECK(verify_mixed(tier, mdata, sp.layers, resident));
                CHECK(resident == tier.slots());
                CHECK(tier.replan(0, err));
                CHECK(verify_mixed(tier, mdata, sp.layers, resident));
                CHECK(resident == tier.slots());
            }
            platform::close_fd(mfd);
        }
    }

#include "expert_tier_grow_test_segmented.inc"

    // 9. Mixed-home weighted elastic ext_, explicit cap uniformity, backing_epoch monotonicity, and cold-tie copy preference.
    {
        auto count_layer = [&](core::ExpertTier& tier, int l) {
            int c = 0;
            for (int e = 0; e < kExperts; ++e) c += (tier.locate(l, e).dev != nullptr);
            return c;
        };
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        CHECK(core::device_memory(-1, free_b, total_b, why));
        const uint64_t home_room = 8 * one_each + one_each / 2;
        const uint64_t total_room = 24 * one_each + one_each / 2;
        if (free_b > total_room + (64ull << 20)) {
#include "expert_tier_grow_test_ext.inc"
        } else {
            std::printf("expert_tier_grow_test: skipped case 9 (insufficient free VRAM)\n");
        }
    }

    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::printf("expert_tier_grow_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
