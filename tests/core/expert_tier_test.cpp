// tests/core/expert_tier_test.cpp - the shared expert tier on a synthetic pack: its per-layer LRU slots follow a routing
// stream with an admission threshold exactly as a host model of the rule does, and every resident slot holds the pack's bytes.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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

namespace {

constexpr int kLayers = 3, kExperts = 48, kSlots = 8, kDim = 256, kQ4K = 12;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

// a skewed draw: the low ids are hot
int draw(Lcg& r) {
    const uint32_t a = r.next() % kExperts, b = r.next() % kExperts;
    return (int) std::min(a, b);
}

// the rule on the host: per layer an LRU of kSlots experts seeded 0..kSlots-1 (0 the oldest), a miss counted per expert,
// the k-th use admitting it in place of the least recently used, the counts halving at every 128-token boundary
struct Model {
    int k;
    uint64_t token = 0, tick = 0;
    std::vector<std::vector<std::pair<int, uint64_t>>> res;   // [layer] (expert, stamp)
    std::vector<uint16_t> uses;
    int64_t hits = 0, misses = 0;
    explicit Model(int k_) : k(k_), res(kLayers), uses((size_t) kLayers * kExperts, 0) {
        for (auto& l : res)
            for (int e = 0; e < kSlots; ++e) l.push_back({e, (uint64_t) e});
        tick = (uint64_t) kLayers * kSlots;   // the seeding's own ticks: only their order matters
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

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_test: no GPU, skipped\n");
        return 77;
    }
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const uint64_t blob = L.bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_test.bin";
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

    for (int k : {1, 2, 3}) {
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
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = kExperts;   // every expert in RAM: the slots are copies the stream moves
        spec.diag_tier_vram = kSlots;
        spec.admit_uses = k;
        core::ExpertTier tier(spec);
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "k=%d: %s\n", k, err.c_str());
        CHECK(ok);
        if (!ok) return 1;
        CHECK(tier.slots() == (int64_t) kLayers * kSlots);

        // single-expert lookups: the tier's hits equal the rule's, token by token
        Model model(k);
        Lcg r{1234};
        const int kTokens = 3000;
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
                std::fprintf(stderr, "k=%d: token %d: tier %lld hits, rule %lld\n", k, t, (long long) tier.hits(), (long long) model.hits);
                CHECK(false);
                break;
            }
        }
        tier.settle();
        CHECK(tier.lookups() == (int64_t) kTokens * kLayers);
        std::printf("expert_tier_test: k=%d hit rate %.3f (%lld of %d)\n", k, (double) tier.hits() / (double) tier.lookups(),
                    (long long) tier.hits(), kTokens * kLayers);

        // every expert the tier says a slot holds is the pack's bytes
        int checked = 0;
        std::vector<uint8_t> back(blob);
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const core::ExpertTier::Source src = tier.locate(l, e);
                if (!src.dev) continue;
                CHECK(cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0);
                ++checked;
            }
        CHECK(checked == kLayers * kSlots);

        // windows of several experts at once keep the slots full and the bytes right
        for (int t = 0; t < 500; ++t) {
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
                tier.fetch(l, lk);
                tier.await_fetch(nullptr);
                tier.promote(l, lk);
                tier.mark_gap(nullptr);
                tier.pump(l, 3);
            }
        }
        tier.settle();
        checked = 0;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const core::ExpertTier::Source src = tier.locate(l, e);
                if (!src.dev) continue;
                CHECK(cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0);
                ++checked;
            }
        CHECK(checked == kLayers * kSlots);
        cudaFreeHost(h_rows);
    }
    // a bounded lend (ExpertTierSpec::lend_segment) with copies weighted by layer: half the arena goes, every layer keeps a
    // prefix of its slots in proportion to its share and its most recently used experts, every slot it says it holds has
    // the pack's bytes, and reclaim maps the slots again
    {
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
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = kExperts;
        spec.diag_tier_vram = 24;
        spec.admit_uses = 1;
        spec.layer_weights = {1.5f, 1.f, 0.5f};
        spec.lend_segment = 2ull << 20;
        core::ExpertTier tier(spec);
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "bounded lend: %s\n", err.c_str());
        CHECK(ok);
        CHECK(tier.partial_lend());
        auto held = [&](int l) {
            int n = 0;
            for (int e = 0; e < kExperts; ++e) n += tier.locate(l, e).dev != nullptr;
            return n;
        };
        auto bytes_right = [&] {
            std::vector<uint8_t> back(blob);
            bool good = true;
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source src = tier.locate(l, e);
                    if (!src.dev) continue;
                    good = good && cudaMemcpy(back.data(), src.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess &&
                           std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0;
                }
            return good;
        };
        Lcg r{4321};
        int32_t last[kLayers][4] = {};
        auto run = [&](int tokens) {
            for (int t = 0; t < tokens; ++t) {
                tier.begin_token(1);
                for (int l = 0; l < kLayers; ++l) {
                    const int32_t id = (int32_t) (r.next() % kExperts);   // uniform: the slots churn
                    last[l][t % 4] = id;
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(l, &id, 1, lk, err));
                    tier.promote(l, lk);
                    tier.pump(-1, core::ExpertTier::kAllPieces);
                }
            }
            tier.settle();
        };
        if (ok) {
            run(400);
            const int64_t full = tier.slots();
            int before[kLayers];
            for (int l = 0; l < kLayers; ++l) before[l] = held(l);
            size_t free_b = 0, total_b = 0;
            core::gpu_mem_info(&free_b, &total_b);
            const uint64_t arena = (uint64_t) full * blob;
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + arena / 2));
            const int64_t kept = tier.slots();
            std::printf("expert_tier_test: bounded lend keeps %lld of %lld slots (by layer %d/%d, %d/%d, %d/%d)\n", (long long) kept,
                        (long long) full, held(0), before[0], held(1), before[1], held(2), before[2]);
            CHECK(kept < full && kept > 0);
            for (int l = 0; l < kLayers; ++l) {
                CHECK(held(l) > 0 && held(l) < before[l]);
                // a layer keeps about its share of what stays (the arena's tail holds every layer's last slots)
                const double share = (double) held(l) / before[l], all = (double) kept / full;
                CHECK(share > all - 0.2 && share < all + 0.2);
                // its last expert stays (the most recently used)
                CHECK(tier.locate(l, last[l][3]).dev != nullptr);
            }
            CHECK(bytes_right());
            run(200);   // the kept slots keep working
            CHECK(bytes_right());
            CHECK(tier.slots() == kept);
            // A retry can borrow another segment while preserving the newest experts in the smaller arena.
            CHECK(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + spec.lend_segment));
            CHECK(tier.slots() > 0 && tier.slots() < kept);
            for (int l = 0; l < kLayers; ++l) CHECK(tier.locate(l, last[l][3]).dev != nullptr);
            CHECK(bytes_right());
            CHECK(tier.reclaim(err));
            CHECK(tier.slots() == full);
            run(400);
            CHECK(bytes_right());
            for (int l = 0; l < kLayers; ++l) CHECK(held(l) == before[l]);
            // a lend that the arena cannot cover gives nothing up
            core::gpu_mem_info(&free_b, &total_b);
            CHECK(!tier.lend((uint64_t) free_b - tier.free_floor() + 4 * arena));
            CHECK(tier.slots() == full);
            // a part lent, then all of it (a prompt that needs more): reclaim opens the whole arena, which lends in parts again
            core::gpu_mem_info(&free_b, &total_b);
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + arena / 2));
            tier.lend_all();
            CHECK(tier.slots() == 0 && !tier.partial_lend());
            CHECK(tier.reclaim(err));
            CHECK(tier.slots() == full && tier.partial_lend());
            run(400);
            CHECK(bytes_right());
            core::gpu_mem_info(&free_b, &total_b);
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + arena / 2));
            CHECK(tier.slots() > 0 && tier.slots() < full);
            CHECK(bytes_right());
            // a reclaim that restores: the slots come back holding the experts the lend took off, with the pack's bytes
            CHECK(tier.reclaim(err, /*restore=*/true));
            CHECK(tier.slots() == full);
            for (int l = 0; l < kLayers; ++l) CHECK(held(l) == before[l]);
            CHECK(bytes_right());
            // and after lend_all (a sleep, a picture's encoder): every expert the arena held is back in it
            run(100);
            std::vector<uint8_t> had((size_t) kLayers * kExperts);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) had[(size_t) l * kExperts + e] = tier.locate(l, e).dev != nullptr;
            tier.lend_all();
            CHECK(tier.slots() == 0);
            CHECK(tier.reclaim(err, /*restore=*/true));
            CHECK(tier.slots() == full);
            bool same = true;
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) same = same && had[(size_t) l * kExperts + e] == (tier.locate(l, e).dev != nullptr);
            CHECK(same);
            CHECK(bytes_right());
            run(200);   // and the restored tier keeps working
            CHECK(bytes_right());
        }
        cudaFreeHost(h_rows);
    }
    // a second card holding homes of its own: a lookup of one of them is a second card hit, and its slots hold the pack's bytes
    if (n_dev >= 2) {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 6;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = kExperts;
        spec.diag_tier_vram = kSlots;
        spec.admit_uses = 2;
        spec.share_stride = blob;
        spec.share_max_tokens = 64;
        spec.gpus.mode = basalt::program::GpuMode::Peer;   // GPU 0 main, GPU 1 its peer
        spec.gpus.cards.resize(2);
        spec.gpus.cards[1].device = 1;
        // the card is left room for only some of the homes
        size_t free1 = 0, total1 = 0;
        cudaSetDevice(1);
        core::gpu_mem_info(&free1, &total1);
        cudaSetDevice(0);
        const uint64_t keep = (uint64_t) 20 << 20;   // what the card leaves for homes above its own buffers: a few of the 48
        spec.peer_reserve_mib = (int) ((free1 - keep) >> 20);
        core::ExpertTier tier(spec);
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "two cards: %s\n", err.c_str());
        CHECK(ok);
        if (ok) {
            Lcg r{99};
            for (int t = 0; t < 400; ++t) {
                tier.begin_token(1);
                for (int l = 0; l < kLayers; ++l) {
                    int32_t ids[6];
                    int n = 0;
                    while (n < 6) {
                        const int e = (int) (r.next() % kExperts);
                        bool dup = false;
                        for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                        if (!dup) ids[n++] = e;
                    }
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(l, ids, 6, lk, err));
                    tier.fetch(l, lk);
                    tier.await_fetch(nullptr);
                    tier.promote(l, lk);
                    tier.mark_gap(nullptr);
                    tier.pump(l, 3);
                }
            }
            tier.settle();
            CHECK(tier.offloaded() > 0);
            int peer_seen = 0;
            std::vector<uint8_t> back(blob);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source src = tier.locate(l, e);
                    const uint8_t* where = src.dev ? src.dev : src.peer;
                    if (!where) continue;
                    CHECK(cudaMemcpy(back.data(), where, blob, cudaMemcpyDefault) == cudaSuccess);
                    CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0);
                    peer_seen += src.peer != nullptr;
                }
            CHECK(peer_seen > 0);
            std::printf("expert_tier_test: two cards, %lld second-card or bus-fetched lookups, %d experts held by the second card\n",
                        (long long) tier.offloaded(), peer_seen);
        }
        cudaFreeHost(h_rows);
    }
    // v8 per-expert compact RAM packing beside GPU homes (homes_.main > 0, homes_.file == 0: e.g. 128 GiB workstation + 64 GiB VRAM)
    {
        constexpr int kQ6K = 14, kV8Layers = 8, kV8Homes = 12;
        const kernels::NativeExpertLayout L_hi = kernels::native_expert_layout(kQ6K, kQ6K, kDim, kDim);
        const kernels::NativeExpertLayout L_lo = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
        CHECK(L_hi.bytes > L_lo.bytes);
        const std::string v8_path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_v8_compact.bin";
        std::vector<uint8_t> v8_data;
        std::vector<core::ExpertTierSpec::Layer> v8_layers(kV8Layers);
        uint64_t expected_cold_bytes = 0;
        Lcg rng{12345};
        for (int l = 0; l < kV8Layers; ++l) {
            auto& ly = v8_layers[(size_t) l];
            ly.gu_type = kQ6K;
            ly.d_type = kQ6K;
            ly.offset = v8_data.size();
            ly.blob_bytes = L_hi.bytes;
            ly.expert_gu_type.resize(kExperts);
            ly.expert_up_type.resize(kExperts);
            ly.expert_d_type.resize(kExperts);
            ly.expert_offset.resize(kExperts);
            ly.expert_bytes.resize(kExperts);
            uint64_t rel = 0;
            for (int e = 0; e < kExperts; ++e) {
                const bool hot = e < 16;
                const int ty = hot ? kQ6K : kQ4K;
                const uint64_t sz = hot ? L_hi.bytes : L_lo.bytes;
                ly.expert_gu_type[(size_t) e] = ty;
                ly.expert_up_type[(size_t) e] = ty;
                ly.expert_d_type[(size_t) e] = ty;
                ly.expert_offset[(size_t) e] = rel;
                ly.expert_bytes[(size_t) e] = sz;
                if (e >= kV8Homes) expected_cold_bytes += sz;
                const size_t base = v8_data.size();
                v8_data.resize(base + (size_t) sz);
                for (size_t i = 0; i < (size_t) sz; ++i) v8_data[base + i] = (uint8_t) rng.next();
                rel += sz;
            }
        }
        {
            std::ofstream f(v8_path, std::ios::binary | std::ios::trunc);
            f.write((const char*) v8_data.data(), (std::streamsize) v8_data.size());
        }
        const int v8_fd = platform::open_fd_utf8(v8_path);
        CHECK(v8_fd >= 0);
        if (v8_fd >= 0) {
            core::ExpertTierSpec spec;
            spec.area = "basalt test";
            spec.name = "test-v8-compact";
            spec.n_layers = kV8Layers;
            spec.n_expert = kExperts;
            spec.top_k = 4;
            spec.n_embd = kDim;
            spec.n_ff = kDim;
            spec.layers = v8_layers;
            spec.path = v8_path;
            spec.fd = v8_fd;
            spec.range = core::FileRange(v8_path, 0, v8_data.size());
            spec.diag_tier_vram = kV8Homes;
            spec.keep_homes = true;   // force homes_.main = kV8Homes, homes_.ram = kExperts - kV8Homes, homes_.file = 0
            spec.resident_budget = expected_cold_bytes;   // exact compact budget (< (36+1)*L_hi.bytes*2)
            spec.fetch_scratch = 4;
            spec.admit_margin = 2;
            spec.victim_half_life = 64;
            core::ExpertTier tier(spec);
            float* h_rows = nullptr;
            CHECK(cudaHostAlloc((void**) &h_rows, 32 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
            core::LoadPlan plan;
            std::string err;
            core::ExpertTier::Reserve reserve;
            bool ok = tier.open(reserve, h_rows, plan, err);
            if (ok) {
                core::Loader loader;
                ok = loader.run(plan, err) && tier.attach(err);
            }
            if (!ok) std::fprintf(stderr, "v8 compact homes: %s\n", err.c_str());
            CHECK(ok);
            if (ok) {
                CHECK(tier.spill().experts == 0);
                CHECK(tier.ram_bytes() == expected_cold_bytes);
                CHECK(tier.ram_bytes() < (uint64_t) kV8Layers * (uint64_t) (kExperts - kV8Homes + 1) * L_hi.bytes);
                for (int t = 0; t < 50; ++t) {
                    tier.begin_token(1);
                    for (int l = 0; l < kV8Layers; ++l) {
                        int32_t ids[4] = {(t * 3 + 0) % kExperts, (t * 3 + 11) % kExperts,
                                          (t * 3 + 23) % kExperts, (t * 3 + 37) % kExperts};
                        core::ExpertTier::Lookup lk;
                        CHECK(tier.lookup(l, ids, 4, lk, err));
                        if (tier.fetch(l, lk) > 0) {
                            tier.await_fetch(nullptr);
                            tier.release_fetch(nullptr);
                        }
                        tier.promote(l, lk);
                        tier.mark_gap(nullptr);
                        tier.pump(l, 4);
                    }
                }
                tier.settle();
                std::vector<uint8_t> back(L_hi.bytes);
                for (int l = 0; l < kV8Layers; ++l) {
                    const auto& ly = v8_layers[(size_t) l];
                    for (int e = 0; e < kExperts; ++e) {
                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                        const uint8_t* want = v8_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                        const core::ExpertTier::Source src = tier.locate(l, e);
                        if (e < kV8Homes) {
                            CHECK(src.dev != nullptr);
                            if (src.dev) {
                                CHECK(cudaMemcpy(back.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                                CHECK(std::memcmp(back.data(), want, sz) == 0);
                            }
                        } else {
                            CHECK(src.pinned != nullptr);
                            if (src.pinned) CHECK(std::memcmp(src.pinned, want, sz) == 0);
                        }
                    }
                }
                std::printf("expert_tier_test: v8 compact RAM beside GPU homes ok (ram_bytes=%llu == expected=%llu)\n",
                            (unsigned long long) tier.ram_bytes(), (unsigned long long) expected_cold_bytes);
            }
            // v8 copies-only 2-class VRAM cache (small + big slots), byte-aware fetch_impl, and capacity-safe lend/reclaim
            {
                core::ExpertTierSpec s2;
                s2.area = "basalt test";
                s2.name = "test-v8-tiered";
                s2.n_layers = kV8Layers;
                s2.n_expert = kExperts;
                s2.top_k = 4;
                s2.n_embd = kDim;
                s2.n_ff = kDim;
                s2.layers = v8_layers;
                s2.path = v8_path;
                s2.fd = v8_fd;
                s2.range = core::FileRange(v8_path, 0, v8_data.size());
                s2.diag_tier_ram = kExperts;   // all experts pinned in RAM -> copies-only (homes_.main == 0)
                s2.diag_tier_vram = 24;
                s2.fetch_scratch = 4;
                s2.admit_margin = 2;
                s2.victim_half_life = 64;
                s2.lend_segment = 2ull << 20;
                core::ExpertTier tier2(s2);
                core::LoadPlan plan2;
                core::ExpertTier::Reserve res2;
                bool ok2 = tier2.open(res2, h_rows, plan2, err);
                if (ok2) {
                    core::Loader loader2;
                    ok2 = loader2.run(plan2, err) && tier2.attach(err);
                }
                if (!ok2) std::fprintf(stderr, "v8 tiered copies: %s\n", err.c_str());
                CHECK(ok2);
                if (ok2) {
                    const uint64_t uniform_vram = (uint64_t) kV8Layers * 24ull * ((L_hi.bytes + 255) / 256 * 256);
                    const uint64_t actual_vram = tier2.slots_by_card()[0].bytes;
                    // Multi-class sizing saves VRAM compared to uniform max_blob slots (17 big + 7 small per layer)
                    CHECK(actual_vram < uniform_vram);
                    auto check_all_vram_bytes = [&]() {
                        std::vector<uint8_t> buf(L_hi.bytes);
                        for (int l = 0; l < kV8Layers; ++l) {
                            const auto& ly = v8_layers[(size_t) l];
                            for (int e = 0; e < kExperts; ++e) {
                                const core::ExpertTier::Source src = tier2.locate(l, e);
                                if (!src.dev) continue;
                                const uint64_t sz = ly.expert_bytes[(size_t) e];
                                const uint8_t* want = v8_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                                CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                                CHECK(std::memcmp(buf.data(), want, sz) == 0);
                            }
                        }
                    };
                    check_all_vram_bytes();
                    // Verify byte-aware PCIe fetch prefers smaller cold scratch misses over bigger ones at equal nt:
                    // first evict/heat slots so cold misses do not earn permanent slots, then mix 2 big + 2 small misses.
                    for (int t = 0; t < 120; ++t) {
                        tier2.begin_token(1);
                        for (int l = 0; l < kV8Layers; ++l) {
                            int32_t ids[4] = {(t * 5 + 0) % kExperts, (t * 5 + 13) % kExperts,
                                              (t * 5 + 27) % kExperts, (t * 5 + 41) % kExperts};
                            core::ExpertTier::Lookup lk;
                            CHECK(tier2.lookup(l, ids, 4, lk, err));
                            if (tier2.fetch(l, lk) > 0) {
                                tier2.await_fetch(nullptr);
                                tier2.release_fetch(nullptr);
                            }
                            tier2.promote(l, lk);
                            tier2.mark_gap(nullptr);
                            tier2.pump(l, 4);
                        }
                    }
                    tier2.settle();
                    check_all_vram_bytes();
                    // Check byte-aware fetch ordering on layer 0: pick 2 resident-free big (<16) and 2 small (>=16) if available
                    {
                        std::vector<int32_t> big_miss, small_miss;
                        for (int e = 0; e < kExperts; ++e) {
                            if (tier2.locate(0, e).dev) continue;
                            if (e < 16 && big_miss.size() < 2) big_miss.push_back(e);
                            else if (e >= 16 && small_miss.size() < 2) small_miss.push_back(e);
                        }
                        if (big_miss.size() == 2 && small_miss.size() == 2) {
                            tier2.begin_token(1);
                            int32_t ids[4] = {big_miss[0], small_miss[0], big_miss[1], small_miss[1]};
                            core::ExpertTier::Lookup lk;
                            CHECK(tier2.lookup(0, ids, 4, lk, err));
                            const int n_f = tier2.fetch(0, lk);
                            if (n_f > 0 && n_f < 4) {
                                // Every fetched cold scratch miss should come from smaller blobs before bigger ones
                                // unless a big expert earned a permanent VRAM slot.
                                int small_fetched = (int) lk.fetched[1] + (int) lk.fetched[3];
                                CHECK(small_fetched > 0);
                            }
                            if (n_f > 0) {
                                tier2.await_fetch(nullptr);
                                tier2.release_fetch(nullptr);
                            }
                            tier2.settle();
                        }
                    }
                    // Verify capacity-safe lend() / keep_hottest() + reclaim(), and full lend_all() + tiered reclaim()
                    if (core::vmm::supported()) {
                        size_t fb = 0, tb = 0;
                        core::gpu_mem_info(&fb, &tb);
                        if (tier2.lend(fb + (actual_vram / 3))) {
                            check_all_vram_bytes();
                            CHECK(tier2.reclaim(err, /*restore_lent=*/true));
                            tier2.settle();
                            check_all_vram_bytes();
                        }
                    }
                    const int64_t slots_before = tier2.slots();
                    tier2.lend_all();
                    CHECK(tier2.slots() == 0);
                    CHECK(tier2.reclaim(err, /*restore_lent=*/true));
                    tier2.settle();
                    CHECK(tier2.slots() == slots_before);
                    check_all_vram_bytes();
                    std::printf("expert_tier_test: v8 2-class VRAM cache ok (vram=%llu < uniform=%llu)\n",
                                (unsigned long long) actual_vram, (unsigned long long) uniform_vram);
                }
            }
            // v8 3-class VRAM cache (Q8_0 > Q6_K > Q4_K) with layer_weights, multi-hop keep_hottest() augmenting
            // chains across partial lends, and byte-exact data integrity
            {
                constexpr int kQ8_0 = 8, k3Layers = 6;
                const kernels::NativeExpertLayout L_xl = kernels::native_expert_layout(kQ8_0, kQ8_0, kDim, kDim);
                const kernels::NativeExpertLayout L_md = kernels::native_expert_layout(kQ6K, kQ6K, kDim, kDim);
                const kernels::NativeExpertLayout L_sm = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
                CHECK(L_xl.bytes > L_md.bytes && L_md.bytes > L_sm.bytes);
                const uint64_t a_xl = (L_xl.bytes + 255) / 256 * 256;
                const uint64_t a_md = (L_md.bytes + 255) / 256 * 256;
                const uint64_t a_sm = (L_sm.bytes + 255) / 256 * 256;
                const std::string v3_path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_v8_3class.bin";
                std::vector<uint8_t> v3_data;
                std::vector<core::ExpertTierSpec::Layer> v3_layers(k3Layers);
                Lcg rng3{67890};
                for (int l = 0; l < k3Layers; ++l) {
                    auto& ly = v3_layers[(size_t) l];
                    ly.gu_type = kQ8_0;
                    ly.d_type = kQ8_0;
                    ly.offset = v3_data.size();
                    ly.blob_bytes = L_xl.bytes;
                    ly.expert_gu_type.resize(kExperts);
                    ly.expert_up_type.resize(kExperts);
                    ly.expert_d_type.resize(kExperts);
                    ly.expert_offset.resize(kExperts);
                    ly.expert_bytes.resize(kExperts);
                    uint64_t rel = 0;
                    for (int e = 0; e < kExperts; ++e) {
                        // 6 XL (e=0..5), 10 MD (e=6..15), 32 SM (e=16..47)
                        const int ty = e < 6 ? kQ8_0 : (e < 16 ? kQ6K : kQ4K);
                        const uint64_t sz = e < 6 ? L_xl.bytes : (e < 16 ? L_md.bytes : L_sm.bytes);
                        ly.expert_gu_type[(size_t) e] = ty;
                        ly.expert_up_type[(size_t) e] = ty;
                        ly.expert_d_type[(size_t) e] = ty;
                        ly.expert_offset[(size_t) e] = rel;
                        ly.expert_bytes[(size_t) e] = sz;
                        const size_t base = v3_data.size();
                        v3_data.resize(base + (size_t) sz);
                        for (size_t i = 0; i < (size_t) sz; ++i) v3_data[base + i] = (uint8_t) rng3.next();
                        rel += sz;
                    }
                }
                {
                    std::ofstream f(v3_path, std::ios::binary | std::ios::trunc);
                    f.write((const char*) v3_data.data(), (std::streamsize) v3_data.size());
                }
                const int v3_fd = platform::open_fd_utf8(v3_path);
                CHECK(v3_fd >= 0);
                if (v3_fd >= 0) {
                    core::ExpertTierSpec s3;
                    s3.area = "basalt test";
                    s3.name = "test-v8-3class";
                    s3.n_layers = k3Layers;
                    s3.n_expert = kExperts;
                    s3.top_k = 4;
                    s3.n_embd = kDim;
                    s3.n_ff = kDim;
                    s3.layers = v3_layers;
                    s3.path = v3_path;
                    s3.fd = v3_fd;
                    s3.range = core::FileRange(v3_path, 0, v3_data.size());
                    s3.diag_tier_ram = kExperts;
                    s3.diag_tier_vram = 24;
                    s3.layer_weights = {1.25f, 1.25f, 1.0f, 1.0f, 0.75f, 0.75f};
                    s3.victim_half_life = 64;
                    s3.lend_segment = 2ull << 20;
                    core::ExpertTier tier3(s3);
                    core::LoadPlan plan3;
                    core::ExpertTier::Reserve res3;
                    bool ok3 = tier3.open(res3, h_rows, plan3, err);
                    if (ok3) {
                        core::Loader loader3;
                        ok3 = loader3.run(plan3, err) && tier3.attach(err);
                    }
                    if (!ok3) std::fprintf(stderr, "v8 3-class: %s\n", err.c_str());
                    CHECK(ok3);
                    if (ok3) {
                        const uint64_t uniform_3 = (uint64_t) k3Layers * 24ull * a_xl;
                        // Best possible 2-class packing for N=24 (16 > SM + 3 slack = 19 XL + 5 SM, or 9 XL + 15 MD)
                        const uint64_t best_2class_per_layer = std::min(19ull * a_xl + 5ull * a_sm, 9ull * a_xl + 15ull * a_md);
                        const uint64_t two_class_3 = (uint64_t) k3Layers * best_2class_per_layer;
                        const uint64_t actual_3 = tier3.slots_by_card()[0].bytes;
                        CHECK(actual_3 < two_class_3 && two_class_3 < uniform_3);
                        auto check_3class_bytes = [&]() {
                            std::vector<uint8_t> buf(L_xl.bytes);
                            for (int l = 0; l < k3Layers; ++l) {
                                const auto& ly = v3_layers[(size_t) l];
                                for (int e = 0; e < kExperts; ++e) {
                                    const core::ExpertTier::Source src = tier3.locate(l, e);
                                    if (!src.dev) continue;
                                    const uint64_t sz = ly.expert_bytes[(size_t) e];
                                    const uint8_t* want = v3_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                                    CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                                    CHECK(std::memcmp(buf.data(), want, sz) == 0);
                                }
                            }
                        };
                        check_3class_bytes();
                        // Churn all 3 size classes (putting small/mid experts into larger slots too) to stress
                        // multi-hop augmenting chains during partial lend() / keep_hottest().
                        Lcg r3{54321};
                        for (int t = 0; t < 200; ++t) {
                            tier3.begin_token(1);
                            for (int l = 0; l < k3Layers; ++l) {
                                int32_t ids[4];
                                int n = 0;
                                while (n < 4) {
                                    const int32_t e = (int32_t) (r3.next() % kExperts);
                                    bool dup = false;
                                    for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                                    if (!dup) ids[n++] = e;
                                }
                                core::ExpertTier::Lookup lk;
                                CHECK(tier3.lookup(l, ids, 4, lk, err));
                                if (tier3.fetch(l, lk) > 0) tier3.await_fetch(nullptr);
                                tier3.promote(l, lk);
                                tier3.mark_gap(nullptr);
                                tier3.pump(l, 4);
                            }
                        }
                        tier3.settle();
                        check_3class_bytes();
                        if (core::vmm::supported()) {
                            size_t fb = 0, tb = 0;
                            core::gpu_mem_info(&fb, &tb);
                            if (tier3.lend(fb + (actual_3 / 3))) {
                                check_3class_bytes();
                                // Second shrink on top of first shrink to exercise tighter prefix classes
                                core::gpu_mem_info(&fb, &tb);
                                if (tier3.lend(fb + s3.lend_segment)) check_3class_bytes();
                                CHECK(tier3.reclaim(err, /*restore_lent=*/true));
                                tier3.settle();
                                check_3class_bytes();
                            }
                        }
                        const int64_t slots_3 = tier3.slots();
                        tier3.lend_all();
                        CHECK(tier3.slots() == 0);
                        CHECK(tier3.reclaim(err, /*restore_lent=*/true));
                        tier3.settle();
                        CHECK(tier3.slots() == slots_3);
                        check_3class_bytes();
                        std::printf("expert_tier_test: v8 3-class VRAM cache ok (vram=%llu < 2class=%llu < uniform=%llu)\n",
                                    (unsigned long long) actual_3, (unsigned long long) two_class_3, (unsigned long long) uniform_3);
                    }
                    // v8 3-class main-card homes (homes_.main > 0): capacity-matched placement, VRAM savings vs uniform
                    // max_b, and capacity-safe home swaps when experts spill to the file (spare_ >= 0).
                    {
                        core::ExpertTierSpec s4;
                        s4.area = "basalt test";
                        s4.name = "test-v8-homes-tiered";
                        s4.n_layers = k3Layers;
                        s4.n_expert = kExperts;
                        s4.top_k = 4;
                        s4.n_embd = kDim;
                        s4.n_ff = kDim;
                        s4.layers = v3_layers;
                        s4.path = v3_path;
                        s4.fd = v3_fd;
                        s4.range = core::FileRange(v3_path, 0, v3_data.size());
                        s4.diag_tier_vram = 24;
                        s4.diag_tier_ram = 12;
                        s4.keep_homes = true;   // homes_.main = 24, homes_.ram = 12, homes_.file = 12
                        s4.victim_half_life = 64;
                        core::ExpertTier tier4(s4);
                        core::LoadPlan plan4;
                        core::ExpertTier::Reserve res4;
                        bool ok4 = tier4.open(res4, h_rows, plan4, err);
                        if (ok4) {
                            core::Loader loader4;
                            ok4 = loader4.run(plan4, err) && tier4.attach(err);
                        }
                        if (!ok4) std::fprintf(stderr, "v8 tiered homes: %s\n", err.c_str());
                        CHECK(ok4);
                        if (ok4) {
                            const uint64_t uniform_h = (uint64_t) k3Layers * 24ull * a_xl;
                            const uint64_t actual_h = tier4.slots_by_card()[0].bytes;
                            CHECK(actual_h < uniform_h);
                            auto check_homes_bytes = [&]() {
                                std::vector<uint8_t> buf(L_xl.bytes);
                                for (int l = 0; l < k3Layers; ++l) {
                                    const auto& ly = v3_layers[(size_t) l];
                                    for (int e = 0; e < kExperts; ++e) {
                                        const core::ExpertTier::Source src = tier4.locate(l, e);
                                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                                        const uint8_t* want = v3_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                                        if (src.dev) {
                                            CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                                            CHECK(std::memcmp(buf.data(), want, sz) == 0);
                                        } else if (src.pinned) {
                                            CHECK(std::memcmp(src.pinned, want, sz) == 0);
                                        }
                                    }
                                }
                            };
                            check_homes_bytes();
                            Lcg r4{13579};
                            for (int t = 0; t < 100; ++t) {
                                tier4.begin_token(1);
                                for (int l = 0; l < k3Layers; ++l) {
                                    int32_t ids[4];
                                    int n = 0;
                                    while (n < 4) {
                                        const int32_t e = (int32_t) (r4.next() % kExperts);
                                        bool dup = false;
                                        for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                                        if (!dup) ids[n++] = e;
                                    }
                                    core::ExpertTier::Lookup lk;
                                    CHECK(tier4.lookup(l, ids, 4, lk, err));
                                    CHECK(tier4.await_reads(err));
                                    tier4.promote(l, lk);
                                    tier4.mark_gap(nullptr);
                                    tier4.pump(l, 4);
                                }
                            }
                            tier4.settle();
                            check_homes_bytes();
                            std::printf("expert_tier_test: v8 3-class main homes ok (vram=%llu < uniform=%llu)\n",
                                        (unsigned long long) actual_h, (unsigned long long) uniform_h);
                        }
                    }
                    // v8 3-class full-resident main homes (homes_.main == kExperts): exact zero-slack multi-class sizing
                    {
                        core::ExpertTierSpec s5;
                        s5.area = "basalt test";
                        s5.name = "test-v8-homes-all";
                        s5.n_layers = k3Layers;
                        s5.n_expert = kExperts;
                        s5.top_k = 4;
                        s5.n_embd = kDim;
                        s5.n_ff = kDim;
                        s5.layers = v3_layers;
                        s5.path = v3_path;
                        s5.fd = v3_fd;
                        s5.range = core::FileRange(v3_path, 0, v3_data.size());
                        s5.diag_tier_vram = kExperts;
                        s5.diag_tier_ram = 0;
                        s5.keep_homes = true;   // homes_.main = kExperts, homes_.ram = 0, homes_.file = 0
                        core::ExpertTier tier5(s5);
                        core::LoadPlan plan5;
                        core::ExpertTier::Reserve res5;
                        bool ok5 = tier5.open(res5, h_rows, plan5, err);
                        if (ok5) {
                            core::Loader loader5;
                            ok5 = loader5.run(plan5, err) && tier5.attach(err);
                        }
                        if (!ok5) std::fprintf(stderr, "v8 tiered all-homes: %s\n", err.c_str());
                        CHECK(ok5);
                        if (ok5) {
                            const uint64_t exact_all = (uint64_t) k3Layers * (6ull * a_xl + 10ull * a_md + 32ull * a_sm);
                            const uint64_t uniform_all = (uint64_t) k3Layers * (uint64_t) kExperts * a_xl;
                            const uint64_t actual_all = tier5.slots_by_card()[0].bytes;
                            CHECK(actual_all == exact_all && actual_all < uniform_all);
                            std::vector<uint8_t> buf(L_xl.bytes);
                            for (int l = 0; l < k3Layers; ++l) {
                                const auto& ly = v3_layers[(size_t) l];
                                for (int e = 0; e < kExperts; ++e) {
                                    const core::ExpertTier::Source src = tier5.locate(l, e);
                                    CHECK(src.dev != nullptr);
                                    if (src.dev) {
                                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                                        const uint8_t* want = v3_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                                        CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                                        CHECK(std::memcmp(buf.data(), want, sz) == 0);
                                    }
                                }
                            }
                            std::printf("expert_tier_test: v8 full-resident main homes ok (vram=%llu == exact=%llu < uniform=%llu)\n",
                                        (unsigned long long) actual_all, (unsigned long long) exact_all,
                                        (unsigned long long) uniform_all);
                        }
                    }
                    platform::close_fd(v3_fd);
                }
            }
            cudaFreeHost(h_rows);
            platform::close_fd(v8_fd);
        }
    }
    platform::close_fd(fd);
    std::printf("expert_tier_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
