// tests/core/expert_tier_shared_test.cpp - the shared canonical RAM region on a synthetic pack: the owner
// populates every expert; a second tier in this process attaches to the same region and resolves the same
// bytes; lookup/promotion churn never writes into the region; with no share token the tier stays private;
// keep_homes placement (not complete copies-only) falls back to a working private tier. On a unified-memory
// device the shared cases cannot run (sharing is bypassed there), so same-token tiers are instead checked
// to stay private.
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/shared_ram.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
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

constexpr int kLayers = 3, kExperts = 32, kDim = 256, kQ4K = 12;
// 32 experts x 64 KiB = exactly 2 MiB per layer (the shared probe requires 2 MiB-multiple layer spans).
constexpr uint64_t kBlob = 64ull << 10;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

core::ExpertTier::Reserve copies_only(bool limit_copies = false) {
    core::ExpertTier::Reserve reserve;
    size_t free_b = 0, total_b = 0;
    CHECK(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
    reserve.homes = total_b;
    // Leave room beside the copies for only ~8 experts a layer, so lookup churn really promotes and evicts
    // instead of hitting a tier where every expert is already resident in VRAM.
    if (limit_copies)
        reserve.copies = free_b > 16 * kBlob ? free_b - 8 * kBlob : 0;
    return reserve;
}

bool load_tier(core::ExpertTier& tier, core::LoadPlan& plan, std::string& err) {
    core::Loader loader;
    return loader.run(plan, err) && tier.attach(err);
}

uint64_t fnv(const uint8_t* p, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_shared_test: no GPU, skipped\n");
        return 77;
    }
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_shared_test.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * kBlob);
    {
        Lcg r{11};
        for (uint8_t& b : data) b = (uint8_t) r.next();
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    if (core::current_device_unified_memory()) {
        // Sharing is bypassed on unified-memory devices (ExpertTier::shared_probe probes only when
        // !unified), so the shared-backing cases below cannot hold here and a unified-memory run validates none of
        // that. What must hold instead: two tiers opened with the same share token stay private - correct
        // bytes via ram_blob (RAM-resident), and a write through one tier's host mapping invisible to the
        // other in every layer. diag_tier_ram pins every expert in RAM so both checks are unconditional.
        const std::string utoken = "basalt-tier-shared-test-uma-" + std::to_string((long long) platform::process_id());
        if (setenv("BASALT_RAM_TABLE_SHARE", utoken.c_str(), 1) != 0) {
            std::fprintf(stderr, "unified private check: setenv BASALT_RAM_TABLE_SHARE failed\n");
            platform::close_fd(fd);
            std::remove(path.c_str());
            return 1;
        }
        auto uma_spec = [&] {
            core::ExpertTierSpec spec;
            spec.area = "basalt test";
            spec.name = "test";
            spec.n_layers = kLayers;
            spec.n_expert = kExperts;
            spec.top_k = 1;
            spec.n_embd = spec.n_ff = kDim;
            for (int l = 0; l < kLayers; ++l)
                spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * kBlob, kBlob, 0.f});
            spec.path = path;
            spec.fd = fd;
            spec.range = core::FileRange(path, 0, data.size());
            spec.shared_ram_ok = true;
            spec.diag_tier_ram = kExperts;
            spec.admit_uses = 1;
            return spec;
        };
        float* h_rows_a = nullptr;
        float* h_rows_b = nullptr;
        if (cudaHostAlloc((void**) &h_rows_a, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) !=
            cudaSuccess) {
            std::fprintf(stderr, "unified private check: cudaHostAlloc for tier a failed\n");
            unsetenv("BASALT_RAM_TABLE_SHARE");
            platform::close_fd(fd);
            std::remove(path.c_str());
            return 1;
        }
        if (cudaHostAlloc((void**) &h_rows_b, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) !=
            cudaSuccess) {
            std::fprintf(stderr, "unified private check: cudaHostAlloc for tier b failed\n");
            cudaFreeHost(h_rows_a);
            unsetenv("BASALT_RAM_TABLE_SHARE");
            platform::close_fd(fd);
            std::remove(path.c_str());
            return 1;
        }
        core::ExpertTier a(uma_spec());
        core::ExpertTier b(uma_spec());
        core::LoadPlan plan_a, plan_b;
        std::string err_a, err_b;
        const bool open_a = a.open(copies_only(), h_rows_a, plan_a, err_a) && load_tier(a, plan_a, err_a);
        const bool open_b = b.open(copies_only(), h_rows_b, plan_b, err_b) && load_tier(b, plan_b, err_b);
        if (!open_a) std::fprintf(stderr, "unified private tier a: %s\n", err_a.c_str());
        if (!open_b) std::fprintf(stderr, "unified private tier b: %s\n", err_b.c_str());
        CHECK(open_a && open_b);
        if (open_a && open_b) {
            for (core::ExpertTier* t : {&a, &b}) {
                int checked = 0;
                for (int l = 0; l < kLayers; ++l) {
                    for (int e = 0; e < kExperts; ++e) {
                        const uint8_t* p = t->ram_blob(l, e);
                        CHECK(p != nullptr);
                        if (p) {
                            CHECK(std::memcmp(p, data.data() + ((size_t) l * kExperts + (size_t) e) * kBlob, kBlob) == 0);
                            ++checked;
                        }
                        if (g_fail > 4) break;
                    }
                    if (g_fail > 4) break;
                }
                CHECK(checked == kLayers * kExperts);
            }
            for (int l = 0; l < kLayers; ++l) {
                bool wrote = false;
                for (int e = 0; e < kExperts && !wrote; ++e) {
                    uint8_t* pa = const_cast<uint8_t*>(a.ram_blob(l, e));
                    const uint8_t* pb = b.ram_blob(l, e);
                    if (!pa || !pb) continue;
                    const uint8_t saved_a = pa[100], saved_b = pb[100];
                    pa[100] = (uint8_t) (saved_a ^ 0xFF);
                    CHECK(std::memcmp(pa, pb, kBlob) != 0);
                    CHECK(pb[100] == saved_b);
                    pa[100] = saved_a;
                    wrote = true;
                }
                CHECK(wrote);
            }
        }
        CHECK(unsetenv("BASALT_RAM_TABLE_SHARE") == 0);
        if (h_rows_a) cudaFreeHost(h_rows_a);
        if (h_rows_b) cudaFreeHost(h_rows_b);
        platform::close_fd(fd);
        std::remove(path.c_str());
        if (g_fail) {
            std::fprintf(stderr, "expert_tier_shared_test: unified private check: %d failures\n", g_fail);
            return 1;
        }
        std::printf("expert_tier_shared_test: unified memory private ok\n");
        return 0;
    }

    {   // Role admission at the rendezvous (H1/H2): a refused owner publishes nothing attachable, an attacher
        // is charged only by its own predicate, and admitted owner/attacher still rendezvous on one region.
        const std::string akey = core::SharedRamRegion::make_key("tier-share-admit-test", "exp-admit", 0xad1717ull);
        auto admit_owner_only = [](bool owner, uint64_t) { return !owner; };   // refuse creation, allow attach
        auto admit_none = [](bool, uint64_t) { return false; };
        auto admit_all = [](bool, uint64_t) { return true; };
        core::SharedRamRegion refused_owner;
        CHECK(!refused_owner.open(akey, 4096, "admit test", true, admit_owner_only));
        CHECK(!refused_owner.valid());
        core::SharedRamRegion owner;
        CHECK(owner.open(akey, 4096, "admit test", true, admit_all));
        CHECK(owner.is_owner());
        owner.mark_ready();
        core::SharedRamRegion refused_attacher;
        CHECK(!refused_attacher.open(akey, 4096, "admit test", true, admit_none));
        CHECK(!refused_attacher.valid());
        core::SharedRamRegion attacher;
        CHECK(attacher.open(akey, 4096, "admit test", true, admit_all));
        CHECK(!attacher.is_owner());
        CHECK(attacher.await_ready("admit test"));
        attacher.close();
        owner.close();
        // Asymmetric policy (the tier's real predicate shape): with room holding only the registration
        // tracking (pin_tracking_bytes(cap) <= room < cap), creation is refused but attachment to an
        // existing region is admitted, and the predicate receives the padded capacity.
        {
            const uint64_t room = 1000;
            const uint64_t cap = core::pin_tracking_bytes(36000) == room ? 36000 : 0;
            CHECK(cap == 36000);
            uint64_t seen_cap = 0;
            bool seen_owner = true;
            auto asymmetric = [&](bool is_owner, uint64_t c) {
                seen_cap = c;
                seen_owner = is_owner;
                return is_owner ? c <= room : core::pin_tracking_bytes(c) <= room;
            };
            const std::string bkey = core::SharedRamRegion::make_key("tier-share-admit-test", "exp-admit2", 0xad1718ull);
            core::SharedRamRegion refused;
            CHECK(!refused.open(bkey, cap, "admit test", true, asymmetric));
            CHECK(seen_owner && seen_cap == cap);
            core::SharedRamRegion own2;
            CHECK(own2.open(bkey, cap, "admit test", true, admit_all));
            CHECK(own2.is_owner());
            own2.mark_ready();
            core::SharedRamRegion att2;
            CHECK(att2.open(bkey, cap, "admit test", true, asymmetric));
            CHECK(!att2.is_owner());
            CHECK(!seen_owner && seen_cap == cap);
            CHECK(att2.await_ready("admit test"));
            att2.close();
            own2.close();
        }
        // Racing attacher vs refused owner: the owner's admission callback is held open while an attacher
        // opens the same key and reaches its own admission callback; only then is the owner released to
        // refuse (publishing the failed state). The attacher, released only after the refusal, must fail
        // its open (private fallback) and the owner's open must fail without ever becoming attachable.
        // The assertions check the fallback outcome; distinguishing the failed-state wakeup from the
        // generic header timeout would need a state peek the region API does not expose.
        {
            const std::string ckey = core::SharedRamRegion::make_key("tier-share-admit-test", "exp-admit3", 0xad1719ull);
            std::atomic<bool> entered{false}, release{false}, att_entered{false}, att_release{false};
            bool owner_opened = true, att_opened = true, owner_valid = true, att_valid = true;
            std::thread owner_t([&] {
                core::SharedRamRegion racer;
                owner_opened = racer.open(ckey, 4096, "admit race", true, [&](bool, uint64_t) {
                    entered.store(true, std::memory_order_release);
                    while (!release.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    return false;   // refuse creation, but only once released
                });
                owner_valid = racer.valid();
            });
            for (int i = 0; i < 10000 && !entered.load(std::memory_order_acquire); ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            CHECK(entered.load(std::memory_order_acquire));
            if (!entered.load(std::memory_order_acquire)) release.store(true, std::memory_order_release);
            std::thread att_t([&] {
                core::SharedRamRegion racer_att;
                att_opened = racer_att.open(ckey, 4096, "admit race", true, [&](bool, uint64_t) {
                    att_entered.store(true, std::memory_order_release);
                    while (!att_release.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    return true;   // admit attachment, but only once released (after the owner refused)
                });
                att_valid = racer_att.valid();
            });
            for (int i = 0; i < 10000 && !att_entered.load(std::memory_order_acquire); ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            CHECK(att_entered.load(std::memory_order_acquire));
            if (!att_entered.load(std::memory_order_acquire)) att_release.store(true, std::memory_order_release);
            release.store(true, std::memory_order_release);   // owner refuses now and publishes failed
            owner_t.join();
            att_release.store(true, std::memory_order_release);   // attacher proceeds into the failed state
            att_t.join();
            // Asserted here, on the main thread: failure accounting (g_fail) is not thread-safe.
            CHECK(!owner_opened);
            CHECK(!owner_valid);
            CHECK(!att_opened);
            CHECK(!att_valid);
        }
    }

    auto make_spec = [&] {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 1;
        spec.n_embd = spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l)
            spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * kBlob, kBlob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.shared_ram_ok = true;  // no diag tiers / budgets: the probe's only gates left are env + placement
        spec.admit_uses = 1;
        return spec;
    };
    std::vector<float*> host_rows;
    auto open_tier = [&](core::ExpertTier& tier, bool keep_homes, bool limit_copies = false) {
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) ==
              cudaSuccess);
        host_rows.push_back(h_rows);
        core::LoadPlan plan;
        std::string err;
        bool ok = tier.open(copies_only(limit_copies), h_rows, plan, err);
        // At plan time the limited copies budget is visible (attach may later grow the tier into free VRAM).
        if (ok && limit_copies) CHECK(tier.slots() < kLayers * kExperts);
        ok = ok && load_tier(tier, plan, err);
        if (!ok) std::fprintf(stderr, "open%s: %s\n", keep_homes ? " (keep_homes)" : "", err.c_str());
        CHECK(ok);
        return ok;
    };
    auto all_host_bytes_right = [&](core::ExpertTier& tier) {
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const uint8_t* p = tier.host_blob(l, e);
                CHECK(p != nullptr);
                if (p) CHECK(std::memcmp(p, data.data() + ((size_t) l * kExperts + (size_t) e) * kBlob, kBlob) == 0);
                if (g_fail > 4) return;
            }
    };
    auto region_hash = [&](core::ExpertTier& tier) {
        uint64_t h = 1469598103934665603ull;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const uint8_t* p = tier.host_blob(l, e);
                CHECK(p != nullptr);
                if (p) h = fnv(p, (size_t) kBlob, h);
            }
        return h;
    };
    auto dev_bytes_right = [&](core::ExpertTier& tier) {
        std::vector<uint8_t> back(kBlob);
        int checked = 0;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const core::ExpertTier::Source src = tier.locate(l, e);
                if (!src.dev) continue;
                CHECK(cudaMemcpy(back.data(), src.dev, kBlob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * kBlob, kBlob) == 0);
                ++checked;
            }
        CHECK(checked > 0);
    };

    const std::string token = "basalt-tier-shared-test-" + std::to_string((long long) platform::process_id());
    uint64_t owner_hash = 0;
    auto churn = [&](core::ExpertTier& tier, uint64_t seed) {
        Lcg r{seed};
        std::string err;
        for (int t = 0; t < 300; ++t) {
            tier.begin_token(1);
            for (int l = 0; l < kLayers; ++l) {
                const int32_t id = (int32_t) (r.next() % kExperts);
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(l, &id, 1, lk, err));
                tier.promote(l, lk);
                tier.pump(-1, core::ExpertTier::kAllPieces);
            }
        }
        tier.settle();
    };
    {   // owner populates the region once; the attacher (opened while the owner lives, as a pool replica
        // would be) maps the same region. Churn from either side must never write into it.
        CHECK(setenv("BASALT_RAM_TABLE_SHARE", token.c_str(), 1) == 0);
        core::ExpertTier owner(make_spec());
        if (!open_tier(owner, false, true)) return 1;
        all_host_bytes_right(owner);
        owner_hash = region_hash(owner);
        churn(owner, 99);
        CHECK(region_hash(owner) == owner_hash);  // immutable: promotions copy RAM->VRAM and update indexes; the region stays unchanged
        all_host_bytes_right(owner);
        dev_bytes_right(owner);
        {
            core::ExpertTier attacher(make_spec());
            if (!open_tier(attacher, false, true)) return 1;
            // Sharing proof, not just equal bytes (two private tiers read from the same file would match
            // those too, and separate mappings of one memfd have different addresses): a byte changed
            // through the owner's mapping must be visible through the attacher's. Test-only write, restored
            // at once; production code never writes the published region.
            {
                uint8_t* ob = const_cast<uint8_t*>(owner.host_blob(1, 5));
                const uint8_t* ab = attacher.host_blob(1, 5);
                CHECK(ob != nullptr && ab != nullptr);
                if (ob && ab) {
                    const uint8_t saved = ob[100];
                    ob[100] = (uint8_t) (saved ^ 0xFF);
                    CHECK(ab[100] == ob[100]);
                    ob[100] = saved;
                    CHECK(ab[100] == saved);
                }
            }
            all_host_bytes_right(attacher);
            CHECK(region_hash(attacher) == owner_hash);
            dev_bytes_right(attacher);
            churn(attacher, 7);
            CHECK(region_hash(attacher) == owner_hash);
            CHECK(region_hash(owner) == owner_hash);  // attacher churn did not touch the owner's region
        }
        CHECK(region_hash(owner) == owner_hash);
    }
    {   // Diag-capped shared tiers (complete RAM + copies cap): sharing engages under the pinned-placement
        // controls, a cold expert really promotes into VRAM, eviction churn follows, and the shared region
        // stays byte-identical throughout - promotions against shared backing copy RAM->VRAM and update indexes; shared RAM bytes stay unchanged.
        CHECK(setenv("BASALT_RAM_TABLE_SHARE", (token + "-promo").c_str(), 1) == 0);
        auto promo_spec = [&] {
            auto spec = make_spec();
            spec.diag_tier_ram = kExperts;   // complete RAM backing (the shared requirement), pinned
            spec.diag_tier_vram = 8;         // copies capped at 8/layer so colder experts stay RAM-only
            return spec;
        };
        auto on_device = [&](core::ExpertTier& tier, int layer, int32_t id) {
            std::string err;
            tier.begin_token(1);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(layer, &id, 1, lk, err));
            return lk.dev[0] != nullptr;
        };
        core::ExpertTier owner(promo_spec());
        if (!open_tier(owner, false)) return 1;
        CHECK(owner.slots() <= (int64_t) kLayers * 8);
        const uint64_t promo_hash = region_hash(owner);
        {
            core::ExpertTier attacher(promo_spec());
            if (!open_tier(attacher, false)) return 1;
            CHECK(attacher.slots() <= (int64_t) kLayers * 8);
            // Sharing proof, not just equal bytes: a byte changed through the owner's mapping must be visible
            // through the attacher's (two private diag-capped tiers would also hash equally and promote fine).
            {
                uint8_t* ob = const_cast<uint8_t*>(owner.host_blob(1, 3));
                const uint8_t* ab = attacher.host_blob(1, 3);
                CHECK(ob != nullptr && ab != nullptr);
                if (ob && ab) {
                    const uint8_t saved = ob[200];
                    ob[200] = (uint8_t) (saved ^ 0xFF);
                    CHECK(ab[200] == ob[200]);
                    ob[200] = saved;
                    CHECK(ab[200] == saved);
                }
            }
            CHECK(region_hash(attacher) == promo_hash);   // same region contents (attacher mapped it)
            for (core::ExpertTier* tier : {&owner, &attacher}) {
                // Find a cold expert in layer 0, look it up twice (admission needs the repeat), promote, settle.
                int32_t cold = -1;
                for (int32_t e = 0; e < kExperts; ++e) {
                    if (!on_device(*tier, 0, e)) { cold = e; break; }
                }
                CHECK(cold >= 0);
                if (cold < 0) continue;
                std::string err;
                for (int t = 0; t < 2; ++t) {
                    tier->begin_token(1);
                    core::ExpertTier::Lookup lk;
                    CHECK(tier->lookup(0, &cold, 1, lk, err));
                    tier->promote(0, lk);
                }
                tier->pump(-1, core::ExpertTier::kAllPieces);
                tier->settle();
                CHECK(on_device(*tier, 0, cold));   // promotion really happened against shared backing
                churn(*tier, 1234);                  // eviction churn across all experts/layers
                CHECK(region_hash(*tier) == promo_hash);
                CHECK(region_hash(owner) == promo_hash);
                dev_bytes_right(*tier);
            }
        }
        CHECK(region_hash(owner) == promo_hash);
    }
    {   // MXFP4 sparse-down sequencing (the mistral5 transform): the owner permutes every down matrix in
        // the region exactly once before publishing; the attacher adopts the metadata and must not
        // re-permute. A tier whose spec disagrees on sparse_down binds a different fingerprint and does not
        // attach to the transformed region (it may key its own region; what matters is it never adopts the
        // owner's transformed bytes). Geometry: 256x256 experts, [up|down] MXFP4 planes of 136 B/row, 69632 B/blob;
        // 512 experts keep each layer span a 2 MiB multiple (the shared probe's requirement).
        namespace kc = kernels::cpu;
        if (!kc::mxfp4_sparse_down_fits(256, 256) || !(kc::cpu_avx512_novbmi_ok() || kc::cpu_avx2_ok())) {
            std::printf("expert_tier_shared_test: MXFP4 sparse-down unavailable on this host, block skipped\n");
        } else {
            constexpr int kMxExperts = 512, kMxLayers = 3;
            constexpr uint64_t kMxBlob = 69632;
            const std::string mxpath = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_shared_mxfp4.bin";
            std::vector<uint8_t> mxdata((size_t) kMxLayers * kMxExperts * kMxBlob);
            {
                Lcg r{23};
                for (uint8_t& b : mxdata) b = (uint8_t) r.next();
                std::ofstream f(mxpath, std::ios::binary | std::ios::trunc);
                f.write((const char*) mxdata.data(), (std::streamsize) mxdata.size());
            }
            const int mxfd = platform::open_fd_utf8(mxpath);
            CHECK(mxfd >= 0);
            if (mxfd >= 0) {
                auto mx_spec = [&](bool sparse) {
                    core::ExpertTierSpec spec;
                    spec.area = "basalt test";
                    spec.name = "test-mxfp4";
                    spec.n_layers = kMxLayers;
                    spec.n_expert = kMxExperts;
                    spec.top_k = 1;
                    spec.n_embd = spec.n_ff = 256;
                    for (int l = 0; l < kMxLayers; ++l) {
                        core::ExpertTierSpec::Layer lay;
                        lay.gu_type = lay.d_type = GGML_TYPE_MXFP4;
                        lay.offset = (uint64_t) l * kMxExperts * kMxBlob;
                        lay.blob_bytes = kMxBlob;
                        lay.relu2 = 16.f;   // gateless [up|down], as mistral5 wires it
                        spec.layers.push_back(lay);
                    }
                    spec.path = mxpath;
                    spec.fd = mxfd;
                    spec.range = core::FileRange(mxpath, 0, mxdata.size());
                    spec.sparse_down = sparse;
                    spec.shared_ram_ok = true;
                    spec.admit_uses = 1;
                    return spec;
                };
                auto mx_hash = [&](core::ExpertTier& tier) {
                    uint64_t h = 1469598103934665603ull;
                    for (int l = 0; l < kMxLayers; ++l)
                        for (int e = 0; e < kMxExperts; ++e) {
                            const uint8_t* p = tier.host_blob(l, e);
                            CHECK(p != nullptr);
                            if (p) h = fnv(p, (size_t) kMxBlob, h);
                        }
                    return h;
                };
                CHECK(setenv("BASALT_RAM_TABLE_SHARE", (token + "-mxfp4").c_str(), 1) == 0);
                core::ExpertTier mxowner(mx_spec(true));
                if (!open_tier(mxowner, false)) return 1;
                CHECK(mxowner.sparse_down());
                CHECK(mxowner.fmt(0).sparse_down);
                const uint64_t mx_down_off = mxowner.fmt(0).down_off;
                CHECK(mx_down_off > 0 && mx_down_off < kMxBlob);
                const uint64_t mx_hash0 = mx_hash(mxowner);
                {   // the transform really ran, exactly once: down planes equal one application of the permute
                    // to the raw pack bytes (not zero applications, and not two), up planes untouched
                    const uint8_t* p = mxowner.host_blob(1, 7);
                    const uint8_t* raw = mxdata.data() + ((size_t) 1 * kMxExperts + 7) * kMxBlob;
                    CHECK(p != nullptr);
                    if (p) {
                        CHECK(std::memcmp(p, raw, (size_t) mx_down_off) == 0);
                        CHECK(std::memcmp(p + mx_down_off, raw + mx_down_off, (size_t) (kMxBlob - mx_down_off)) != 0);
                        std::vector<uint8_t> once(raw + mx_down_off, raw + kMxBlob);
                        kc::mxfp4_permute_down_colmajor(once.data(), 256, 256);
                        CHECK(std::memcmp(p + mx_down_off, once.data(), once.size()) == 0);
                    }
                }
                {
                    core::ExpertTier mxattacher(mx_spec(true));
                    if (!open_tier(mxattacher, false)) return 1;
                    CHECK(mxattacher.sparse_down());   // metadata adopted, not re-derived by permuting
                    // Sharing proof, not just equal bytes: a byte changed through the owner's mapping must be
                    // visible through the attacher's (two private tiers would each permute once and hash equal).
                    {
                        uint8_t* ob = const_cast<uint8_t*>(mxowner.host_blob(1, 7));
                        const uint8_t* ab = mxattacher.host_blob(1, 7);
                        CHECK(ob != nullptr && ab != nullptr);
                        if (ob && ab) {
                            const uint8_t saved = ob[100];
                            ob[100] = (uint8_t) (saved ^ 0xFF);
                            CHECK(ab[100] == ob[100]);
                            ob[100] = saved;
                            CHECK(ab[100] == saved);
                        }
                    }
                    CHECK(mx_hash(mxattacher) == mx_hash0);   // same transformed bytes: no second permute
                    // device copies were seeded from the transformed region, byte for byte
                    std::vector<uint8_t> back(kMxBlob);
                    int mx_checked = 0;
                    for (int l = 0; l < kMxLayers && mx_checked < 8; ++l)
                        for (int e = 0; e < kMxExperts && mx_checked < 8; ++e) {
                            const core::ExpertTier::Source src = mxattacher.locate(l, e);
                            if (!src.dev) continue;
                            CHECK(cudaMemcpy(back.data(), src.dev, kMxBlob, cudaMemcpyDeviceToHost) == cudaSuccess);
                            CHECK(std::memcmp(back.data(), mxattacher.host_blob(l, e), (size_t) kMxBlob) == 0);
                            ++mx_checked;
                        }
                    CHECK(mx_checked > 0);
                    // churn on both tiers: promotions copy payload bytes from shared RAM into VRAM, never writing the region
                    for (core::ExpertTier* tier : {&mxowner, &mxattacher}) {
                        Lcg r{77};
                        std::string err;
                        for (int t = 0; t < 100; ++t) {
                            tier->begin_token(1);
                            for (int l = 0; l < kMxLayers; ++l) {
                                const int32_t id = (int32_t) (r.next() % kMxExperts);
                                core::ExpertTier::Lookup lk;
                                CHECK(tier->lookup(l, &id, 1, lk, err));
                                tier->promote(l, lk);
                                tier->pump(-1, core::ExpertTier::kAllPieces);
                            }
                        }
                        tier->settle();
                        CHECK(mx_hash(*tier) == mx_hash0);
                    }
                }
                {   // fingerprint gate: sparse_down disagreement must not attach to the transformed region
                    core::ExpertTier mxprivate(mx_spec(false));
                    if (!open_tier(mxprivate, false)) return 1;
                    CHECK(!mxprivate.sparse_down());
                    const uint8_t* p = mxprivate.host_blob(1, 7);
                    const uint8_t* raw = mxdata.data() + ((size_t) 1 * kMxExperts + 7) * kMxBlob;
                    CHECK(p != nullptr);
                    if (p) CHECK(std::memcmp(p, raw, (size_t) kMxBlob) == 0);   // did not adopt transformed bytes; untransformed
                }
                CHECK(mx_hash(mxowner) == mx_hash0);
                platform::close_fd(mxfd);
                std::remove(mxpath.c_str());
            }
        }
    }
    {   // no share token: private tier, unchanged behavior
        CHECK(unsetenv("BASALT_RAM_TABLE_SHARE") == 0);
        core::ExpertTier tier(make_spec());
        if (!open_tier(tier, false)) return 1;
        dev_bytes_right(tier);
        int host_ok = 0;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const uint8_t* p = tier.host_blob(l, e);
                if (p && std::memcmp(p, data.data() + ((size_t) l * kExperts + (size_t) e) * kBlob, kBlob) == 0) ++host_ok;
            }
        CHECK(host_ok > 0);
    }
    {   // share token set but the spec refuses sharing (partial diag RAM cap - experts would spill to the
        // file, which shared canonical backing cannot serve): two tiers stay private, distinct mappings.
        // (A complete diag RAM tier, by contrast, may share - see the promo block above.)
        CHECK(setenv("BASALT_RAM_TABLE_SHARE", (token + "-diag").c_str(), 1) == 0);
        auto spec_a = make_spec();
        spec_a.diag_tier_ram = kExperts / 2;
        core::ExpertTier a(spec_a);
        if (!open_tier(a, false)) return 1;
        auto spec_b = make_spec();
        spec_b.diag_tier_ram = kExperts / 2;
        core::ExpertTier b(spec_b);
        if (!open_tier(b, false)) return 1;
        CHECK(a.host_blob(0, 0) != nullptr && b.host_blob(0, 0) != nullptr);
        {   // private allocations: a write through one tier's mapping is invisible to the other's
            uint8_t* pa = const_cast<uint8_t*>(a.host_blob(0, 0));
            const uint8_t* pb = b.host_blob(0, 0);
            CHECK(pa != nullptr && pb != nullptr);
            if (pa && pb) {
                const uint8_t saved_a = pa[100], saved_b = pb[100];
                pa[100] = (uint8_t) (saved_a ^ 0xFF);
                CHECK(memcmp(pa, pb, kBlob) != 0);
                CHECK(pb[100] == saved_b);
                pa[100] = saved_a;
            }
        }
        dev_bytes_right(a);
    }
    {   // keep_homes tier serves correctly through whatever placement it plans (no assertion here on homes vs shared path)
        CHECK(setenv("BASALT_RAM_TABLE_SHARE", (token + "-kh").c_str(), 1) == 0);
        auto spec = make_spec();
        spec.keep_homes = true;
        core::ExpertTier tier(spec);
        if (!open_tier(tier, true)) return 1;
        dev_bytes_right(tier);
    }
    {   // Per-expert layers (an expert's bytes differ from its neighbours', and a layer span need not be a
        // multiple of 2 MiB) share the same region: the canonical packing puts each layer on a 2 MiB boundary and
        // its experts at their exact cumulative sizes, so every replica maps the same offsets; a byte written
        // through the owner's mapping is seen through the attacher's.
        CHECK(setenv("BASALT_RAM_TABLE_SHARE", (token + "-perexpert").c_str(), 1) == 0);
        const std::string ppath = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_shared_per_expert.bin";
        std::vector<std::vector<uint64_t>> sizes((size_t) kLayers, std::vector<uint64_t>((size_t) kExperts));
        std::vector<uint64_t> layer_off((size_t) kLayers, 0);
        uint64_t ptotal = 0;
        {
            Lcg r{23};
            for (int l = 0; l < kLayers; ++l) {
                layer_off[(size_t) l] = ptotal;
                for (int e = 0; e < kExperts; ++e) {
                    const uint64_t sz = kBlob - (uint64_t) (r.next() % 6) * 4096;
                    sizes[(size_t) l][(size_t) e] = sz;
                    ptotal += sz;
                }
            }
        }
        std::vector<uint8_t> pdata((size_t) ptotal);
        {
            Lcg rb{91};
            for (uint8_t& b : pdata) b = (uint8_t) rb.next();
        }
        {
            std::ofstream f(ppath, std::ios::binary | std::ios::trunc);
            f.write((const char*) pdata.data(), (std::streamsize) pdata.size());
        }
        const int pfd = platform::open_fd_utf8(ppath);
        CHECK(pfd >= 0);
        if (pfd < 0) return 1;
        auto pe_spec = [&] {
            core::ExpertTierSpec spec;
            spec.area = "basalt test";
            spec.name = "test";
            spec.n_layers = kLayers;
            spec.n_expert = kExperts;
            spec.top_k = 1;
            spec.n_embd = spec.n_ff = kDim;
            for (int l = 0; l < kLayers; ++l) {
                core::ExpertTierSpec::Layer tl;
                tl.gu_type = kQ4K;
                tl.d_type = kQ4K;
                tl.offset = layer_off[(size_t) l];
                uint64_t mx = 0, cum = 0;
                for (int e = 0; e < kExperts; ++e) {
                    tl.expert_offset.push_back(cum);
                    tl.expert_bytes.push_back(sizes[(size_t) l][(size_t) e]);
                    cum += sizes[(size_t) l][(size_t) e];
                    if (sizes[(size_t) l][(size_t) e] > mx) mx = sizes[(size_t) l][(size_t) e];
                }
                tl.blob_bytes = mx;
                tl.expert_gu_type.assign((size_t) kExperts, kQ4K);
                tl.expert_up_type.assign((size_t) kExperts, kQ4K);
                tl.expert_d_type.assign((size_t) kExperts, kQ4K);
                spec.layers.push_back(std::move(tl));
            }
            spec.path = ppath;
            spec.fd = pfd;
            spec.range = core::FileRange(ppath, 0, pdata.size());
            spec.shared_ram_ok = true;
            spec.admit_uses = 1;
            return spec;
        };
        auto pe_src = [&](int l, int e) -> const uint8_t* {
            uint64_t off = layer_off[(size_t) l];
            for (int k = 0; k < e; ++k) off += sizes[(size_t) l][(size_t) k];
            return pdata.data() + off;
        };
        {
            core::ExpertTier pe_owner(pe_spec());
            if (!open_tier(pe_owner, false)) return 1;
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const uint8_t* p = pe_owner.host_blob(l, e);
                    CHECK(p != nullptr);
                    if (p) CHECK(std::memcmp(p, pe_src(l, e), (size_t) sizes[(size_t) l][(size_t) e]) == 0);
                    if (g_fail > 4) return 1;
                }
            core::ExpertTier pe_att(pe_spec());
            if (!open_tier(pe_att, false)) return 1;
            {   // one mapping behind both replicas: a byte changed through the owner is visible through the attacher
                uint8_t* ob = const_cast<uint8_t*>(pe_owner.host_blob(1, 3));
                const uint8_t* ab = pe_att.host_blob(1, 3);
                CHECK(ob != nullptr && ab != nullptr);
                if (ob && ab) {
                    const uint8_t saved = ob[7];
                    ob[7] = (uint8_t) (saved ^ 0xFF);
                    CHECK(ab[7] == ob[7]);
                    ob[7] = saved;
                    CHECK(ab[7] == saved);
                }
            }
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const uint8_t* p = pe_att.host_blob(l, e);
                    CHECK(p != nullptr);
                    if (p) CHECK(std::memcmp(p, pe_src(l, e), (size_t) sizes[(size_t) l][(size_t) e]) == 0);
                    if (g_fail > 4) return 1;
                }
        }
        platform::close_fd(pfd);
        std::remove(ppath.c_str());
    }
    CHECK(unsetenv("BASALT_RAM_TABLE_SHARE") == 0);
    for (float* h : host_rows) cudaFreeHost(h);
    platform::close_fd(fd);
    std::remove(path.c_str());
    if (g_fail) {
        std::fprintf(stderr, "expert_tier_shared_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("expert_tier_shared_test: ok\n");
    return 0;
}
