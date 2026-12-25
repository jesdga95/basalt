// tests/core/expert_tier_test.cpp - the shared expert tier on a synthetic pack: its per-layer LRU slots follow a routing
// stream with an admission threshold exactly as a host model of the rule does, and every resident slot holds the pack's bytes.
#include "basalt/core/expert_tier.hpp"
#include "expert_tier_loan.hpp"
#include "expert_tier_peer.hpp"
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

constexpr int kLayers = 3, kExperts = 48, kSlots = 8, kDim = 256, kQ4K = 12;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

bool load_tier(core::ExpertTier& tier, core::LoadPlan& plan, std::string& err) {
    core::Loader loader;
    return loader.run(plan, err) && tier.attach(err);
}

// Lending needs replaceable copies. UMA normally keeps permanent homes even when the RAM cap covers every expert.
core::ExpertTier::Reserve copies_only() {
    core::ExpertTier::Reserve reserve;
    size_t free_b = 0, total_b = 0;
    CHECK(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
    reserve.homes = total_b;
    return reserve;
}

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
    {
        core::ExpertTierSpec spec;
        spec.peer_reserve_mib = 450;
        CHECK(std::make_unique<core::ExpertTier>(spec)->peer_reserve_bytes(1) == (450ULL << 20));
        spec.peer_reserves_mib = {450, 2600, 0};
        auto tier_p = std::make_unique<core::ExpertTier>(spec); auto& tier = *tier_p;
        CHECK(tier.peer_reserve_bytes(0) == (450ULL << 20));
        CHECK(tier.peer_reserve_bytes(1) == (2600ULL << 20));
        CHECK(tier.peer_reserve_bytes(2) == 0);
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
        spec.n_embd = spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = kExperts;   // RAM can hold all experts. UMA keeps the first kSlots on device.
        spec.diag_tier_vram = kSlots;
        spec.admit_uses = k;
        auto tier_p = std::make_unique<core::ExpertTier>(spec); auto& tier = *tier_p;
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            CHECK(tier.host_blob(0, kSlots) && !tier.pinned_blob(0, kSlots));  // The loader can pin each completed layer.
            ok = loader.run(plan, err);
            if (ok) ok = tier.attach(err);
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
                CHECK(tier.await_fetch(nullptr, err));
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
        auto tier_p = std::make_unique<core::ExpertTier>(spec); auto& tier = *tier_p;
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        const auto reserve = copies_only();
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) ok = load_tier(tier, plan, err);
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
            // the arena's tail goes first, deepest slot of every layer in turn: the layers that lose slots end at a common
            // level (within one), and a layer that loses none was no deeper than that level
            int level = 0;
            for (int l = 0; l < kLayers; ++l)
                if (held(l) < before[l]) level = std::max(level, held(l));
            for (int l = 0; l < kLayers; ++l) {
                CHECK(held(l) > 0 && held(l) <= before[l]);
                CHECK(held(l) < before[l] ? held(l) >= level - 1 : before[l] <= level + 1);
                // its last expert stays (the most recently used)
                CHECK(tier.locate(l, last[l][3]).dev != nullptr);
            }
            CHECK(bytes_right());
            run(200);   // the kept slots keep working
            CHECK(bytes_right());
            CHECK(tier.slots() == kept);
            // Request half a segment so small changes in available UMA memory still round to one more segment.
            CHECK(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + spec.lend_segment / 2));
            CHECK(tier.slots() > 0 && tier.slots() < kept);
            for (int l = 0; l < kLayers; ++l) CHECK(tier.locate(l, last[l][3]).dev != nullptr);
            CHECK(bytes_right());
            CHECK(tier.reclaim(err));
            CHECK(tier.slots() == full);
            run(400);
            CHECK(bytes_right());
            for (int l = 0; l < kLayers; ++l) CHECK(held(l) == before[l]);
            // A scratch loan keeps the same prefix, even across a retry. Writing the entire
            // borrowed range must leave every retained expert intact.
            CHECK(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
            const uint64_t need = (uint64_t) free_b - tier.free_floor() + arena / 2;
            // The first two layers can fill staging before scratch overwrites even a fully used loan.
            CHECK(tier.lend(need, true, 0, 2));
            CHECK(tier.slots() == kept);
            CHECK(!tier.lend(need));   // the same pages cannot be lent to an allocation and scratch together
            const uint64_t lent = tier.lent_bytes();
            CHECK(lent >= arena / 2 && tier.lent_data() != nullptr);
            CHECK(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + lent + spec.lend_segment / 2, true, arena));
            CHECK(tier.slots() > 0 && tier.slots() < kept && tier.lent_bytes() > lent);
            int first_layer = 0;
            std::vector<uint8_t> back(blob);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const uint8_t* p = tier.lent_copy(l, e, tier.lent_bytes());
                    if (!p) continue;
                    if (l == 0) ++first_layer;
                    const size_t end = (size_t) (p - tier.lent_data()) + blob;
                    CHECK(!tier.locate(l, e).dev && tier.lent_copy(l, e, end) == p && !tier.lent_copy(l, e, end - 1));
                    CHECK(cudaMemcpy(back.data(), p, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                    CHECK(!std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + e) * blob, blob));
                }
            // Each lend can lose its first displacement before a vacated slot is available.
            CHECK(first_layer > 0 && held(0) + first_layer >= before[0] - 2);
            CHECK(cudaMemset(tier.lent_data(), 0x5a, tier.lent_bytes()) == cudaSuccess);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            CHECK(bytes_right());
            CHECK(tier.reclaim(err, true));
            CHECK(tier.lent_bytes() == 0 && tier.lent_data() == nullptr && tier.slots() == full);
            CHECK(bytes_right());
            run(200);
            CHECK(bytes_right());
            // a lend that the arena cannot cover gives nothing up
            core::gpu_mem_info(&free_b, &total_b);
            CHECK(!tier.lend((uint64_t) free_b - tier.free_floor() + 4 * arena));
            CHECK(tier.slots() == full);
            // Even a mapped loan ends when a prompt gives up the entire arena.
            for (bool scratch : {false, true}) {
                CHECK(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
                CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + arena / 2, scratch));
                CHECK((tier.lent_data() != nullptr) == scratch);
                CHECK(check_nested_loan(tier, spec.lend_segment));
                CHECK(bytes_right());
                CHECK(check_loan_release(tier, full, err));
                run(400);
                CHECK(bytes_right());
            }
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
        auto tier_p = std::make_unique<core::ExpertTier>(spec); auto& tier = *tier_p;
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) ok = load_tier(tier, plan, err);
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
                    CHECK(tier.await_fetch(nullptr, err));
                    tier.promote(l, lk);
                    tier.mark_gap(nullptr);
                    tier.pump(l, 3);
                }
            }
            tier.settle();
            CHECK(tier.offloaded() > 0 && tier.peer_lookups() >= 0 && tier.peer_lookups() <= tier.offloaded());   // the rest crossed a bus
            int peer_seen = 0;
            std::vector<uint8_t> back(blob);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source src = tier.locate(l, e);
                    const uint8_t* where = src.dev ? src.dev : src.peer;
                    if (!where) continue;
                    CHECK(cudaMemcpy(back.data(), where, blob, cudaMemcpyDefault) == cudaSuccess);
                    CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + (size_t) e) * blob, blob) == 0);
                    if (src.peer && peer_seen == 0) CHECK(check_worker_finish(tier, L, l, h_rows));
                    peer_seen += src.peer != nullptr;
                }
            CHECK(peer_seen > 0);
            std::printf("expert_tier_test: two cards, %lld second-card (%lld) or bus-fetched lookups, %d experts held by the second card\n",
                        (long long) tier.offloaded(), (long long) tier.peer_lookups(), peer_seen);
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
            auto tier_p = std::make_unique<core::ExpertTier>(spec); auto& tier = *tier_p;
            float* h_rows = nullptr;
            CHECK(cudaHostAlloc((void**) &h_rows, 32 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
            core::LoadPlan plan;
            std::string err;
            core::ExpertTier::Reserve reserve;
            bool ok = tier.open(reserve, h_rows, plan, err);
            if (ok) ok = load_tier(tier, plan, err);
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
                            CHECK(tier.await_fetch(nullptr, err));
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
                auto tier2_p = std::make_unique<core::ExpertTier>(s2); auto& tier2 = *tier2_p;
                core::LoadPlan plan2;
                const auto res2 = copies_only();
                bool ok2 = tier2.open(res2, h_rows, plan2, err);
                if (ok2) ok2 = load_tier(tier2, plan2, err);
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
                                CHECK(tier2.await_fetch(nullptr, err));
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
                                CHECK(tier2.await_fetch(nullptr, err));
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
                    auto tier3_p = std::make_unique<core::ExpertTier>(s3); auto& tier3 = *tier3_p;
                    core::LoadPlan plan3;
                    const auto res3 = copies_only();
                    bool ok3 = tier3.open(res3, h_rows, plan3, err);
                    if (ok3) ok3 = load_tier(tier3, plan3, err);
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
                                if (tier3.fetch(l, lk) > 0) CHECK(tier3.await_fetch(nullptr, err));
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
                    // v8 compact peer slots (homes_.file == 0) and spill fallback (homes_.file > 0) on 2+ GPUs
                    if (n_dev >= 2) {
                        size_t f1 = 0, t1 = 0;
                        cudaSetDevice(1);
                        const bool mem1_ok = core::gpu_mem_info(&f1, &t1) == cudaSuccess;
                        cudaSetDevice(0);
                        const int64_t f1_mib = (int64_t) (f1 >> 20);
                        // Leave ~24 MiB above reserve on GPU 1 (after open_plain's ~16 MiB scratch): enough for
                        // a handful of uniform slots (1.2 MiB/slot) and strictly more compact slots (0.65 MiB/slot).
                        if (mem1_ok && f1_mib > 64) {
                            const int tight_reserve = (int) (f1_mib - 24);
                            auto run_peer_case = [&](int diag_ram, bool expect_compact, int& out_homes) {
                                core::ExpertTierSpec sp = s3;
                                sp.name = expect_compact ? "test-v8-peer-compact" : "test-v8-peer-spill";
                                sp.diag_tier_ram = diag_ram;
                                sp.diag_tier_vram = 8;
                                sp.layer_weights.clear();
                                sp.lend_segment = 0;
                                sp.peer_reserve_mib = tight_reserve;
                                sp.gpus.mode = program::GpuMode::Peer;
                                sp.gpus.cards.resize(2);
                                sp.gpus.cards[0].device = 0;
                                sp.gpus.cards[1].device = 1;
                                auto tp_p = std::make_unique<core::ExpertTier>(sp); auto& tp = *tp_p;
                                core::LoadPlan pl;
                                core::ExpertTier::Reserve rp;
                                std::string perr;
                                bool okp = tp.open(rp, h_rows, pl, perr);
                                if (okp) {
                                    core::Loader ld;
                                    okp = ld.run(pl, perr) && tp.attach(perr);
                                }
                                if (!okp) std::fprintf(stderr, "%s: %s\n", sp.name.c_str(), perr.c_str());
                                CHECK(okp);
                                if (!okp) return;
                                out_homes = tp.peer_homes();
                                CHECK(tp.peer_compact() == expect_compact);
                                CHECK(out_homes > 0 && out_homes <= kExperts);
                                // Verify every peer-homed expert's bytes on GPU 1 are bit-exact against v3_data.
                                std::vector<uint8_t> buf(L_xl.bytes);
                                int checked_peer = 0;
                                for (int l = 0; l < k3Layers; ++l) {
                                    const auto& ly = v3_layers[(size_t) l];
                                    for (int e = 0; e < kExperts; ++e) {
                                        const core::ExpertTier::Source src = tp.locate(l, e);
                                        if (!src.peer) continue;
                                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                                        const uint8_t* want = v3_data.data() + ly.offset + ly.expert_offset[(size_t) e];
                                        cudaSetDevice(1);
                                        CHECK(cudaMemcpy(buf.data(), src.peer, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                                        cudaSetDevice(0);
                                        CHECK(std::memcmp(buf.data(), want, sz) == 0);
                                        ++checked_peer;
                                    }
                                }
                                CHECK(checked_peer == k3Layers * out_homes);
                            };
                            int compact_h = 0, spill_h = 0;
                            run_peer_case(kExperts, /*expect_compact=*/true, compact_h);
                            run_peer_case(2, /*expect_compact=*/false, spill_h);
                            CHECK(compact_h > spill_h);
                            std::printf("expert_tier_test: v8 peer compact ok (compact=%d > spill_uniform=%d homes/layer)\n",
                                        compact_h, spill_h);
                        }
                    }
                    platform::close_fd(v3_fd);
                }
            }
            // Split-mode card attribution (issue #2632): each tier opened on its own GPU must report that device
            // from slots_by_card() regardless of which CUDA device is current when the metrics are polled.
            if (n_dev >= 2) {
                auto make_split_spec = [&](int dev) {
                    core::ExpertTierSpec sp;
                    sp.area = "basalt test";
                    sp.name = "split-card-test";
                    sp.n_layers = kLayers;
                    sp.n_expert = kExperts;
                    sp.top_k = 1;
                    sp.n_embd = kDim;
                    sp.n_ff = kDim;
                    for (int l = 0; l < kLayers; ++l)
                        sp.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
                    sp.path = path;
                    sp.fd = fd;
                    sp.range = core::FileRange(path, 0, data.size());
                    sp.diag_tier_ram = kExperts;
                    sp.diag_tier_vram = kSlots;
                    sp.diag_tier_frozen = true;
                    sp.gpus.mode = program::GpuMode::One;
                    sp.gpus.cards.push_back({});
                    sp.gpus.cards.back().device = dev;
                    return sp;
                };
                auto t0 = std::make_unique<core::ExpertTier>(make_split_spec(0)), t1 = std::make_unique<core::ExpertTier>(make_split_spec(1));
                core::LoadPlan pl0, pl1;
                core::ExpertTier::Reserve r0, r1;
                std::string e0, e1;
                CHECK(cudaSetDevice(0) == cudaSuccess);
                bool ok0 = t0->open(r0, h_rows, pl0, e0);
                if (ok0) { core::Loader ld; ok0 = ld.run(pl0, e0) && t0->attach(e0); }
                CHECK(cudaSetDevice(1) == cudaSuccess);
                bool ok1 = t1->open(r1, h_rows, pl1, e1);
                if (ok1) { core::Loader ld; ok1 = ld.run(pl1, e1) && t1->attach(e1); }
                CHECK(ok0 && ok1);
                if (ok0 && ok1) {
                    for (int active : {0, 1}) {
                        CHECK(cudaSetDevice(active) == cudaSuccess);
                        const auto c0 = t0->slots_by_card();
                        const auto c1 = t1->slots_by_card();
                        CHECK(c0.size() == 1 && c0[0].device == 0 && c0[0].slots > 0 && c0[0].bytes > 0);
                        CHECK(c1.size() == 1 && c1[0].device == 1 && c1[0].slots > 0 && c1[0].bytes > 0);
                    }
                }
                CHECK(cudaSetDevice(0) == cudaSuccess);
            }
            cudaFreeHost(h_rows);
            platform::close_fd(v8_fd);
        }
    }
    for (bool no_file : {false, true}) {
        core::ExpertTierSpec spec;
        spec.area = "basalt test"; spec.name = no_file ? "startup placement no file" : "startup placement";
        spec.n_layers = kLayers; spec.n_expert = kExperts; spec.top_k = 1;
        spec.n_embd = spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path; spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = no_file ? kExperts - kSlots : kSlots;
        spec.diag_tier_vram = kSlots;
        spec.keep_homes = no_file; spec.admit_uses = no_file ? 1 : 0;
        core::ExpertTier tier(spec);
        core::LoadPlan plan; core::ExpertTier::Reserve reserve;
        std::string err;
        bool ok = tier.open(reserve, nullptr, plan, err);
        if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
        CHECK(ok);
        if (!ok) std::fprintf(stderr, "%s: %s\n", spec.name.c_str(), err.c_str());
        std::vector<uint8_t> startup((size_t) kLayers * kExperts);
        for (size_t i = 0; i < startup.size(); ++i) {
            const int l = (int) i / kExperts, e = (int) i % kExperts;
            startup[i] = tier.startup_pinned(l, e);
            CHECK(startup[i] == (tier.locate(l, e).pinned != nullptr));
        }
        const uint64_t ram_before = tier.ram_bytes();
        for (int t = 0; ok && t < 2 * kExperts; ++t) {
            tier.begin_token();
            for (int l = 0; l < kLayers; ++l) {
                const int32_t e = no_file ? kSlots + t % (kExperts - kSlots) : t % kExperts;
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(l, &e, 1, lk, err));
                CHECK(tier.await_reads(err));
                if (no_file) { tier.promote(l, lk); tier.pump(-1, core::ExpertTier::kAllPieces); }
            }
            if (no_file) tier.settle();
        }
        tier.settle();
        bool moved = false, stable = true, bytes_ok = true; int staged = 0;
        for (size_t i = 0; i < startup.size(); ++i) {
            const int l = (int) i / kExperts, e = (int) i % kExperts;
            stable = stable && tier.startup_pinned(l, e) == startup[i];
            moved = moved || ((tier.locate(l, e).pinned != nullptr) != (startup[i] != 0));
            if (!startup[i]) continue;
            staged += no_file && tier.host_blob(l, e) == nullptr;
            const uint8_t* host = no_file ? tier.startup_host_blob(l, e, err) : tier.host_blob(l, e);
            CHECK(host != nullptr);
            bytes_ok = bytes_ok && host && std::memcmp(host, data.data() + i * blob, blob) == 0;
        }
        CHECK(stable && moved && bytes_ok);
        if (no_file) CHECK(tier.spill().experts == 0 && staged > 0 && tier.ram_bytes() == ram_before);
    }
    platform::close_fd(fd);
    std::printf("expert_tier_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
