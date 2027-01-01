// tests/core/expert_tier_v8_homes_test.cpp - tiered multi-class VRAM slots for v8 main-card homes (homes_.main > 0):
// capacity-matched placement, VRAM savings vs uniform max_b, byte-exact home swaps with and without file spill, homes
// of every size that keep moving through exact-size RAM places, homes that stay when the RAM budget is a byte short of a
// free place of each size or the tier is frozen, lookups that return each expert's own bytes with swaps outstanding and
// across requests, exact zero-slack sizing when all experts reside as main-card homes, the planned RAM of a pack
// with a uniform layer, and a RAM tier in size classes that spills within a budget while large homes give way to small
// experts.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/ram_classes.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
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

constexpr int kLayers = 6, kExperts = 48, kDim = 256, kQ8_0 = 8, kQ4K = 12, kQ6K = 14;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

/// Host VMM commits the RAM as the tier opens, which takes it out of the plan.
bool plan_counts(const core::LoadPlan& plan, uint64_t bytes) {
    return platform::kPreferHostVmm ? plan.planned_ram_bytes <= bytes : plan.planned_ram_bytes == bytes;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) return 77;

    const kernels::NativeExpertLayout l_xl = kernels::native_expert_layout(kQ8_0, kQ8_0, kDim, kDim);
    const kernels::NativeExpertLayout l_md = kernels::native_expert_layout(kQ6K, kQ6K, kDim, kDim);
    const kernels::NativeExpertLayout l_sm = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    CHECK(l_xl.bytes > l_md.bytes && l_md.bytes > l_sm.bytes);
    const uint64_t a_xl = (l_xl.bytes + 255) / 256 * 256;
    const uint64_t a_md = (l_md.bytes + 255) / 256 * 256;
    const uint64_t a_sm = (l_sm.bytes + 255) / 256 * 256;

    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_v8_homes.bin";
    std::vector<uint8_t> data;
    std::vector<core::ExpertTierSpec::Layer> layers(kLayers);
    Lcg rng{67890};
    for (int l = 0; l < kLayers; ++l) {
        auto& ly = layers[(size_t) l];
        ly.gu_type = kQ8_0;
        ly.d_type = kQ8_0;
        ly.offset = data.size();
        ly.blob_bytes = l_xl.bytes;
        ly.expert_gu_type.resize(kExperts);
        ly.expert_up_type.resize(kExperts);
        ly.expert_d_type.resize(kExperts);
        ly.expert_offset.resize(kExperts);
        ly.expert_bytes.resize(kExperts);
        uint64_t rel = 0;
        for (int e = 0; e < kExperts; ++e) {
            // 6 XL, 12 MD, 30 SM, half of each among the start's homes (e < 24) and half in RAM
            const int k = e % 8;
            const int ty = k == 0 ? kQ8_0 : (k == 3 || k == 5 ? kQ6K : kQ4K);
            const uint64_t sz = k == 0 ? l_xl.bytes : (k == 3 || k == 5 ? l_md.bytes : l_sm.bytes);
            ly.expert_gu_type[(size_t) e] = ty;
            ly.expert_up_type[(size_t) e] = ty;
            ly.expert_d_type[(size_t) e] = ty;
            ly.expert_offset[(size_t) e] = rel;
            ly.expert_bytes[(size_t) e] = sz;
            const size_t base = data.size();
            data.resize(base + (size_t) sz);
            for (size_t i = 0; i < (size_t) sz; ++i) data[base + i] = (uint8_t) rng.next();
            rel += sz;
        }
    }
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);

    // 1. v8 3-class main-card homes (homes_.main > 0): capacity-matched placement, VRAM savings vs uniform max_b, and
    //    home swaps wherever RAM has a place for the expert that leaves.
    uint64_t exact_ram = 0;   // the RAM experts at their exact sizes: ranks 24 to 47
    for (const auto& ly : layers)
        for (int e = 24; e < kExperts; ++e) exact_ram += ly.expert_bytes[(size_t) e];
    const uint64_t swap_ram = exact_ram + (uint64_t) kLayers * (l_xl.bytes + l_md.bytes + l_sm.bytes);   // a free place of each size a layer
    // with experts in the file: the places in size classes of ranks 24 to 24 + n - 1 in every layer, and a free one
    const auto class_ram = [&](int n) {
        uint64_t sum = 0;
        for (const auto& ly : layers) {
            const std::vector<uint64_t>& all = ly.expert_bytes;
            std::vector<std::pair<uint64_t, uint64_t>> sizes;
            for (const uint64_t b : all) sizes.push_back({b, 1});
            const std::vector<uint64_t> caps = core::policy::least_waste_classes(sizes, core::policy::kSpillRamClasses);
            CHECK(caps.size() == 3);
            const std::vector<uint64_t> off(all.begin() + 24, all.end()), held(all.begin() + 24, all.begin() + 24 + n);
            const core::policy::RamClassPlan plan = core::policy::plan_ram_class_slots(caps, all, off, held, true);
            CHECK(plan.total_bytes == core::policy::tiered_class_span_bytes(caps, all, off, held, true));
            sum += plan.total_bytes;
        }
        return sum;
    };
    const uint64_t spill_ram = class_ram(12);
    CHECK(spill_ram < (uint64_t) kLayers * (12 + 1) * l_xl.bytes);
    struct Case {
        const char* name;
        int ram, file;
        uint64_t budget;
        bool frozen, homes_move;
        uint64_t ram_bytes;
    };
    const Case cases[] = {
        {"test-v8-homes-spill", 12, 12, 0, false, true, spill_ram},
        {"test-v8-homes-ram", 24, 0, 0, false, true, swap_ram},
        {"test-v8-homes-budget", 24, 0, swap_ram, false, true, swap_ram},
        {"test-v8-homes-tight-budget", 24, 0, swap_ram - 1, false, false, exact_ram},
        {"test-v8-homes-exact-budget", 24, 0, exact_ram, false, false, exact_ram},
        {"test-v8-homes-frozen", 24, 0, 0, true, false, exact_ram},
    };
    for (const Case& c : cases) {
        core::ExpertTierSpec s4;
        s4.area = "basalt test";
        s4.name = c.name;
        s4.n_layers = kLayers;
        s4.n_expert = kExperts;
        s4.top_k = 4;
        s4.n_embd = kDim;
        s4.n_ff = kDim;
        s4.layers = layers;
        s4.path = path;
        s4.fd = fd;
        s4.range = core::FileRange(path, 0, data.size());
        s4.diag_tier_vram = 24;
        s4.diag_tier_ram = c.ram;
        s4.resident_budget = c.budget;
        s4.diag_tier_frozen = c.frozen;
        s4.keep_homes = true;   // homes_.main = 24
        s4.victim_half_life = 64;
        auto tier4_p = std::make_unique<core::ExpertTier>(s4); auto& tier4 = *tier4_p;
        core::LoadPlan plan4;
        core::ExpertTier::Reserve res4;
        std::string err;
        bool ok4 = tier4.open(res4, h_rows, plan4, err);
        if (ok4) {
            core::Loader loader4;
            ok4 = loader4.run(plan4, err) && tier4.attach(err);
        }
        if (!ok4) std::fprintf(stderr, "%s: %s\n", c.name, err.c_str());
        CHECK(ok4);
        if (ok4) {
            CHECK(tier4.spill().experts == (int64_t) kLayers * c.file);
            uint64_t file_bytes = 0;
            for (const auto& ly : layers)
                for (int e = kExperts - c.file; e < kExperts; ++e) file_bytes += ly.expert_bytes[(size_t) e];
            CHECK(tier4.spill().bytes == file_bytes);
            CHECK(tier4.ram_bytes() == c.ram_bytes);
            CHECK(plan_counts(plan4, c.ram_bytes));
            const uint64_t uniform_h = (uint64_t) kLayers * 24ull * a_xl;
            const uint64_t actual_h = tier4.slots_by_card()[0].bytes;
            CHECK(actual_h < uniform_h);
            auto check_homes_bytes = [&]() {
                std::vector<uint8_t> buf(l_xl.bytes);
                for (int l = 0; l < kLayers; ++l) {
                    const auto& ly = layers[(size_t) l];
                    for (int e = 0; e < kExperts; ++e) {
                        const core::ExpertTier::Source src = tier4.locate(l, e);
                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                        const uint8_t* want = data.data() + ly.offset + ly.expert_offset[(size_t) e];
                        if (src.dev) {
                            CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                            CHECK(std::memcmp(buf.data(), want, sz) == 0);
                        } else if (src.pinned) {
                            CHECK(std::memcmp(src.pinned, want, sz) == 0);
                        } else {
                            CHECK(c.file > 0);
                        }
                    }
                }
            };
            check_homes_bytes();
            // the start's homes of each size (XL, MD, SM) off the card, and since the last call the experts that came or went
            std::vector<uint8_t> on_card((size_t) kLayers * kExperts, 0);
            auto moved_by_size = [&](int (&gone)[3], int (&moved)[3]) {
                for (int i = 0; i < 3; ++i) gone[i] = moved[i] = 0;
                for (int l = 0; l < kLayers; ++l)
                    for (int e = 0; e < kExperts; ++e) {
                        const uint64_t b = layers[(size_t) l].expert_bytes[(size_t) e];
                        const int size = b == l_xl.bytes ? 0 : (b == l_md.bytes ? 1 : 2);
                        const uint8_t dev = tier4.locate(l, e).dev != nullptr;
                        uint8_t& was = on_card[(size_t) (l * kExperts + e)];
                        gone[size] += e < 24 && !dev;
                        moved[size] += was != dev;
                        was = dev;
                    }
            };
            int gone[3], moved[3];
            moved_by_size(gone, moved);
            Lcg r4{13579};
            // what a lookup hands the CPU and the card; its layer's swaps have landed, the other layers' have not
            std::vector<uint8_t> got(l_xl.bytes);
            auto check_lookup_bytes = [&](int l, const core::ExpertTier::Lookup& lk) {
                const auto& ly = layers[(size_t) l];
                for (int i = 0; i < 4; ++i) {
                    const size_t e = (size_t) lk.experts[i];
                    const uint8_t* want = data.data() + ly.offset + ly.expert_offset[e];
                    if (lk.dev[i]) CHECK(cudaMemcpy(got.data(), lk.dev[i], ly.expert_bytes[e], cudaMemcpyDeviceToHost) == cudaSuccess);
                    CHECK(std::memcmp(lk.dev[i] ? got.data() : lk.host[i], want, ly.expert_bytes[e]) == 0);
                }
            };
            int outstanding = 0;   // experts whose swap a request's end had still to land
            bool ok = true;
            for (int t = 0; t < 600 && ok; ++t) {
                if (t % 150 == 100) {   // the next request starts: the tier settles and forgets its use, the experts stay
                    moved_by_size(gone, moved);
                    tier4.settle();
                    moved_by_size(gone, moved);
                    outstanding += moved[0] + moved[1] + moved[2];
                    tier4.forget_use();
                    check_homes_bytes();
                }
                if (t == 500) {
                    tier4.settle();
                    moved_by_size(gone, moved);
                }
                tier4.begin_token(1);
                for (int l = 0; l < kLayers && ok; ++l) {
                    int32_t ids[4];
                    int n = 0;
                    while (n < 4) {
                        const int32_t e = (int32_t) (r4.next() % kExperts);
                        bool dup = false;
                        for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                        if (!dup) ids[n++] = e;
                    }
                    core::ExpertTier::Lookup lk;
                    tier4.pump(l, 0);
                    ok = tier4.lookup(l, ids, 4, lk, err) && tier4.await_reads(err);
                    CHECK(ok);
                    if (!ok) break;
                    check_lookup_bytes(l, lk);
                    tier4.promote(l, lk);
                    tier4.mark_gap(nullptr);
                    tier4.pump(-1, 3);
                }
            }
            tier4.settle();
            check_homes_bytes();
            moved_by_size(gone, moved);   // the last 100 tokens: homes of every size still move after many swaps
            CHECK(c.homes_move == (outstanding > 0));
            for (int i = 0; i < 3; ++i) CHECK(c.homes_move ? gone[i] > 0 && moved[i] > 0 : gone[i] == 0);
            std::printf("expert_tier_v8_homes_test: %s ok (vram=%llu < uniform=%llu, homes off the card XL %d, MD %d, SM %d; moved last %d, %d, %d)\n",
                        c.name, (unsigned long long) actual_h, (unsigned long long) uniform_h, gone[0], gone[1], gone[2],
                        moved[0], moved[1], moved[2]);
        }
    }

    // 2. v8 3-class full-resident main homes (homes_.main == kExperts): exact zero-slack multi-class sizing.
    {
        core::ExpertTierSpec s5;
        s5.area = "basalt test";
        s5.name = "test-v8-homes-all";
        s5.n_layers = kLayers;
        s5.n_expert = kExperts;
        s5.top_k = 4;
        s5.n_embd = kDim;
        s5.n_ff = kDim;
        s5.layers = layers;
        s5.path = path;
        s5.fd = fd;
        s5.range = core::FileRange(path, 0, data.size());
        s5.diag_tier_vram = kExperts;
        s5.diag_tier_ram = 0;
        s5.keep_homes = true;   // homes_.main = kExperts, homes_.ram = 0, homes_.file = 0
        auto tier5_p = std::make_unique<core::ExpertTier>(s5); auto& tier5 = *tier5_p;
        core::LoadPlan plan5;
        core::ExpertTier::Reserve res5;
        std::string err;
        bool ok5 = tier5.open(res5, h_rows, plan5, err);
        if (ok5) {
            core::Loader loader5;
            ok5 = loader5.run(plan5, err) && tier5.attach(err);
        }
        if (!ok5) std::fprintf(stderr, "v8 tiered all-homes: %s\n", err.c_str());
        CHECK(ok5);
        if (ok5) {
            const uint64_t exact_all = (uint64_t) kLayers * (6ull * a_xl + 12ull * a_md + 30ull * a_sm);
            const uint64_t uniform_all = (uint64_t) kLayers * (uint64_t) kExperts * a_xl;
            const uint64_t actual_all = tier5.slots_by_card()[0].bytes;
            CHECK(actual_all == exact_all && actual_all < uniform_all);
            CHECK(tier5.ram_bytes() == 0 && plan5.planned_ram_bytes == 0);
            std::vector<uint8_t> buf(l_xl.bytes);
            for (int l = 0; l < kLayers; ++l) {
                const auto& ly = layers[(size_t) l];
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source src = tier5.locate(l, e);
                    CHECK(src.dev != nullptr);
                    if (src.dev) {
                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                        const uint8_t* want = data.data() + ly.offset + ly.expert_offset[(size_t) e];
                        CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                        CHECK(std::memcmp(buf.data(), want, sz) == 0);
                    }
                }
            }
            std::printf("expert_tier_v8_homes_test: v8 full-resident main homes ok (vram=%llu == exact=%llu < uniform=%llu)\n",
                        (unsigned long long) actual_all, (unsigned long long) exact_all,
                        (unsigned long long) uniform_all);
        }
    }

    // 3. A v8 pack with a uniform layer, which has a free RAM place beside homes whether or not the v8 layers do, and none
    //    when the card holds only copies: the plan counts what is allocated.
    for (const bool homes : {true, false}) {
        core::ExpertTierSpec s6;
        s6.area = "basalt test";
        s6.name = homes ? "test-v8-homes-mixed" : "test-v8-copies-mixed";
        s6.n_layers = kLayers;
        s6.n_expert = kExperts;
        s6.top_k = 4;
        s6.n_embd = kDim;
        s6.n_ff = kDim;
        s6.layers = layers;
        core::ExpertTierSpec::Layer uniform;
        uniform.gu_type = kQ8_0;
        uniform.d_type = kQ8_0;
        uniform.blob_bytes = l_xl.bytes;
        s6.layers[0] = uniform;
        s6.path = path;
        s6.fd = fd;
        s6.range = core::FileRange(path, 0, data.size());
        s6.diag_tier_vram = 24;
        s6.diag_tier_ram = homes ? 24 : kExperts;
        s6.diag_tier_frozen = true;
        s6.keep_homes = homes;
        uint64_t want = (uint64_t) (homes ? 24 + 1 : kExperts) * l_xl.bytes;
        for (int l = 1; l < kLayers; ++l)
            for (int e = homes ? 24 : 0; e < kExperts; ++e) want += layers[(size_t) l].expert_bytes[(size_t) e];
        auto tier6 = std::make_unique<core::ExpertTier>(s6);
        core::LoadPlan plan6;
        core::ExpertTier::Reserve res6;
        std::string err;
        const bool ok6 = tier6->open(res6, h_rows, plan6, err);
        if (!ok6) std::fprintf(stderr, "%s: %s\n", s6.name.c_str(), err.c_str());
        CHECK(ok6 && tier6->ram_bytes() == want && plan_counts(plan6, want));
    }

    // 4. Dual-GPU peer with v8 3-class main-card homes: main-card homes of every size follow use through exact-size
    //    RAM places while compact peer-card homes remain fixed and untouched, and swap-place sizing skips peer ranks.
    if (n_dev >= 2) {
        CHECK(cudaSetDevice(1) == cudaSuccess);
        (void) cudaFree(0);
        uint64_t free1 = 0, total1 = 0;
        std::string why1;
        const bool mem1_ok = core::device_memory(-1, free1, total1, why1);
        CHECK(cudaSetDevice(0) == cudaSuccess);

        constexpr int kPeerMain = 16;
        const uint64_t keep1 =
            (uint64_t) kLayers * 12ull * a_md + (uint64_t) core::policy::kPeerFetchSlots * a_xl + (4ull << 20);
        if (mem1_ok && free1 > keep1 + (32ull << 20)) {
            auto fresh_peer_res_mib = [&]() -> int {
                uint64_t f1 = 0, t1 = 0;
                std::string why;
                CHECK(cudaSetDevice(1) == cudaSuccess);
                const bool ok1 = core::device_memory(-1, f1, t1, why);
                CHECK(cudaSetDevice(0) == cudaSuccess);
                return (ok1 && f1 > keep1) ? (int) ((f1 - keep1) >> 20) : -1;
            };
            auto ram_for_peer = [&](int peer_n, uint64_t& exact_ram_out, uint64_t& swap_ram_out) {
                exact_ram_out = swap_ram_out = 0;
                const core::policy::Homes hp{kPeerMain, peer_n, kExperts - kPeerMain - peer_n, 0};
                for (int l = 0; l < kLayers; ++l) {
                    const auto& ly = layers[(size_t) l];
                    for (int e = kPeerMain + peer_n; e < kExperts; ++e) exact_ram_out += ly.expert_bytes[(size_t) e];
                    for (const uint64_t b : core::policy::swap_sizes_of_ranks(
                             hp, kExperts, [&](int r) { return ly.expert_bytes[(size_t) r]; }))
                        swap_ram_out += b;
                }
                swap_ram_out += exact_ram_out;
            };
            auto make_peer_spec = [&](const char* name, uint64_t budget, bool frozen, int res_mib) {
                core::ExpertTierSpec sp;
                sp.area = "basalt test";
                sp.name = name;
                sp.n_layers = kLayers;
                sp.n_expert = kExperts;
                sp.top_k = 4;
                sp.n_embd = kDim;
                sp.n_ff = kDim;
                sp.layers = layers;
                sp.path = path;
                sp.fd = fd;
                sp.range = core::FileRange(path, 0, data.size());
                sp.diag_tier_vram = kPeerMain;
                sp.diag_tier_ram = -1;
                sp.resident_budget = budget;
                sp.diag_tier_frozen = frozen;
                sp.keep_homes = true;
                sp.victim_half_life = 64;
                sp.peer_reserve_mib = res_mib;
                sp.gpus.mode = program::GpuMode::Peer;
                sp.gpus.cards.resize(2);
                sp.gpus.cards[0].device = 0;
                sp.gpus.cards[1].device = 1;
                return sp;
            };
            auto copy_peer_bytes = [&](uint8_t* dst, const uint8_t* src, uint64_t sz) {
                CHECK(cudaSetDevice(1) == cudaSuccess);
                CHECK(cudaMemcpy(dst, src, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(cudaSetDevice(0) == cudaSuccess);
            };

            enum class BudgetMode { Unbounded, ExactSwap, TightSwap };
            struct PeerCase {
                const char* name;
                BudgetMode budget_mode;
                bool frozen, homes_move;
            };
            const PeerCase pcases[] = {
                {"test-v8-peer-homes-ram", BudgetMode::Unbounded, false, true},
                {"test-v8-peer-homes-budget", BudgetMode::ExactSwap, false, true},
                {"test-v8-peer-homes-tight-budget", BudgetMode::TightSwap, false, false},
                {"test-v8-peer-homes-frozen", BudgetMode::Unbounded, true, false},
            };
            for (const PeerCase& pc : pcases) {
                std::unique_ptr<core::ExpertTier> tier_p;
                core::LoadPlan plan;
                std::string err;
                int peer_n = 0;
                uint64_t exact_peer_ram = 0, swap_peer_ram = 0;
                bool ok = false;
                if (pc.budget_mode == BudgetMode::Unbounded) {
                    const int rm = fresh_peer_res_mib();
                    tier_p = std::make_unique<core::ExpertTier>(make_peer_spec(pc.name, 0, pc.frozen, rm));
                    core::ExpertTier::Reserve res;
                    ok = tier_p->open(res, h_rows, plan, err);
                    if (ok && tier_p->slots_by_card().size() == 2) {
                        peer_n = (int) (tier_p->slots_by_card()[1].slots / kLayers);
                        if (peer_n > 0 && kPeerMain + peer_n < kExperts)
                            ram_for_peer(peer_n, exact_peer_ram, swap_peer_ram);
                    }
                } else {
                    // Match the exact swap-RAM budget to this open's own peer count so free-VRAM drift on a desktop
                    // peer GPU between opens never pairs one open's budget with a previous open's peer count.
                    int target_peer = 0;
                    for (int attempt = 0; attempt < 16; ++attempt) {
                        uint64_t budget = 0;
                        if (target_peer > 0) {
                            ram_for_peer(target_peer, exact_peer_ram, swap_peer_ram);
                            budget = pc.budget_mode == BudgetMode::ExactSwap ? swap_peer_ram : swap_peer_ram - 1;
                        }
                        const int rm = fresh_peer_res_mib();
                        core::LoadPlan cand_plan;
                        core::ExpertTier::Reserve res;
                        auto cand = std::make_unique<core::ExpertTier>(make_peer_spec(pc.name, budget, pc.frozen, rm));
                        ok = cand->open(res, h_rows, cand_plan, err);
                        if (!ok) break;
                        const int got_peer = cand->slots_by_card().size() == 2
                                                 ? (int) (cand->slots_by_card()[1].slots / kLayers)
                                                 : 0;
                        if (target_peer > 0 && got_peer == target_peer && cand->spill().experts == 0) {
                            tier_p = std::move(cand);
                            plan = std::move(cand_plan);
                            peer_n = got_peer;
                            break;
                        }
                        target_peer = (cand->spill().experts == 0 && got_peer > 0 && kPeerMain + got_peer < kExperts)
                                          ? got_peer
                                          : 0;
                    }
                    if (ok && !tier_p) {
                        err = "peer count did not stabilize across exact-budget attempts";
                        ok = false;
                    }
                }
                if (ok) {
                    core::Loader loader;
                    ok = loader.run(plan, err) && tier_p->attach(err);
                }
                if (!ok) std::fprintf(stderr, "%s: %s\n", pc.name, err.c_str());
                CHECK(ok);
                if (!ok) continue;
                auto& tier = *tier_p;
                const uint64_t want_ram = pc.homes_move ? swap_peer_ram : exact_peer_ram;
                CHECK(peer_n > 0 && kPeerMain + peer_n + 8 <= kExperts);
                CHECK(swap_peer_ram > exact_peer_ram);
                CHECK(tier.spill().experts == 0);
                CHECK(tier.slots_by_card().size() == 2);
                CHECK(tier.slots_by_card()[1].slots == (int64_t) kLayers * peer_n);
                CHECK(tier.ram_bytes() == want_ram);
                CHECK(plan_counts(plan, want_ram));

                // Verify every expert's bytes across GPU 0, GPU 1 (peer), and RAM, exact home exclusivity,
                // and that peer homes stay fixed when !pc.homes_move (and preserve exact peer_n count when swapping).
                auto check_all_bytes = [&]() {
                    std::vector<uint8_t> buf(l_xl.bytes);
                    for (int l = 0; l < kLayers; ++l) {
                        const auto& ly = layers[(size_t) l];
                        int n_peer_l = 0;
                        for (int e = 0; e < kExperts; ++e) {
                            const core::ExpertTier::Source src = tier.locate(l, e);
                            const uint64_t sz = ly.expert_bytes[(size_t) e];
                            const uint8_t* want = data.data() + ly.offset + ly.expert_offset[(size_t) e];
                            const int places = (src.dev != nullptr) + (src.peer != nullptr) + (src.pinned != nullptr);
                            CHECK(places == 1);
                            if (!pc.homes_move) {
                                const bool expect_peer = e >= kPeerMain && e < kPeerMain + peer_n;
                                CHECK((src.peer != nullptr) == expect_peer);
                            }
                            if (src.dev) {
                                CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                                CHECK(std::memcmp(buf.data(), want, sz) == 0);
                            } else if (src.peer) {
                                ++n_peer_l;
                                copy_peer_bytes(buf.data(), src.peer, sz);
                                CHECK(std::memcmp(buf.data(), want, sz) == 0);
                            } else {
                                CHECK(src.pinned != nullptr);
                                if (src.pinned) CHECK(std::memcmp(src.pinned, want, sz) == 0);
                            }
                        }
                        CHECK(n_peer_l == peer_n);
                    }
                };
                check_all_bytes();

                std::vector<uint8_t> on_main((size_t) kLayers * kExperts, 0);
                auto moved_by_size = [&](int (&gone)[3], int (&moved)[3]) {
                    for (int i = 0; i < 3; ++i) gone[i] = moved[i] = 0;
                    for (int l = 0; l < kLayers; ++l)
                        for (int e = 0; e < kExperts; ++e) {
                            const uint64_t b = layers[(size_t) l].expert_bytes[(size_t) e];
                            const int size = b == l_xl.bytes ? 0 : (b == l_md.bytes ? 1 : 2);
                            const uint8_t dev = tier.locate(l, e).dev != nullptr;
                            uint8_t& was = on_main[(size_t) (l * kExperts + e)];
                            gone[size] += e < kPeerMain && !dev;
                            moved[size] += was != dev;
                            was = dev;
                        }
                };
                int gone[3], moved[3];
                moved_by_size(gone, moved);
                Lcg rng_p{24680};
                std::vector<uint8_t> got(l_xl.bytes);
                auto check_lookup = [&](int l, const core::ExpertTier::Lookup& lk) {
                    const auto& ly = layers[(size_t) l];
                    for (int i = 0; i < 4; ++i) {
                        const size_t e = (size_t) lk.experts[i];
                        const uint64_t sz = ly.expert_bytes[e];
                        const uint8_t* want = data.data() + ly.offset + ly.expert_offset[e];
                        if (lk.dev[i]) {
                            CHECK(cudaMemcpy(got.data(), lk.dev[i], sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                            CHECK(std::memcmp(got.data(), want, sz) == 0);
                        } else if (lk.peer[i]) {
                            copy_peer_bytes(got.data(), lk.peer[i], sz);
                            CHECK(std::memcmp(got.data(), want, sz) == 0);
                        } else {
                            CHECK(lk.host[i] != nullptr);
                            if (lk.host[i]) CHECK(std::memcmp(lk.host[i], want, sz) == 0);
                        }
                    }
                };

                int outstanding = 0;
                for (int t = 0; t < 600 && ok; ++t) {
                    if (t % 150 == 100) {
                        moved_by_size(gone, moved);
                        tier.settle();
                        moved_by_size(gone, moved);
                        outstanding += moved[0] + moved[1] + moved[2];
                        tier.forget_use();
                        check_all_bytes();
                    }
                    if (t == 500) {
                        tier.settle();
                        moved_by_size(gone, moved);
                    }
                    tier.begin_token(1);
                    for (int l = 0; l < kLayers && ok; ++l) {
                        int32_t ids[4];
                        int n = 0;
                        while (n < 4) {
                            const int32_t e = (int32_t) (rng_p.next() % kExperts);
                            bool dup = false;
                            for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                            if (!dup) ids[n++] = e;
                        }
                        core::ExpertTier::Lookup lk;
                        tier.pump(l, 0);
                        ok = tier.lookup(l, ids, 4, lk, err) && tier.await_reads(err);
                        CHECK(ok);
                        if (!ok) break;
                        check_lookup(l, lk);
                        tier.promote(l, lk);
                        tier.mark_gap(nullptr);
                        tier.pump(-1, 3);
                    }
                }
                tier.settle();
                check_all_bytes();
                moved_by_size(gone, moved);
                CHECK(pc.homes_move == (outstanding > 0));
                for (int i = 0; i < 3; ++i) CHECK(pc.homes_move ? gone[i] > 0 && moved[i] > 0 : gone[i] == 0);
                std::printf("expert_tier_v8_homes_test: %s ok (peer=%d/layer, main homes off card XL %d, MD %d, SM %d; moved last %d, %d, %d)\n",
                            pc.name, peer_n, gone[0], gone[1], gone[2], moved[0], moved[1], moved[2]);
            }
        }
    }

    // 5. A RAM budget the experts off the card do not fit: size classes hold more of them than places of the largest size
    //    would, within the budget, and small RAM experts in use take the slots of idle large homes, which move to RAM.
    {
        constexpr int kUniform = 10;   // places of the largest size a layer in the budget
        core::ExpertTierSpec s7;
        s7.area = "basalt test";
        s7.name = "test-v8-homes-spill-budget";
        s7.n_layers = kLayers;
        s7.n_expert = kExperts;
        s7.top_k = 4;
        s7.n_embd = kDim;
        s7.n_ff = kDim;
        s7.layers = layers;
        s7.path = path;
        s7.fd = fd;
        s7.range = core::FileRange(path, 0, data.size());
        s7.diag_tier_vram = 24;
        s7.resident_budget = (uint64_t) kLayers * kUniform * l_xl.bytes;
        s7.keep_homes = true;   // homes_.main = 24, and the slot used longest ago gives way
        auto tier7 = std::make_unique<core::ExpertTier>(s7);
        core::LoadPlan plan7;
        core::ExpertTier::Reserve res7;
        std::string err;
        bool ok = tier7->open(res7, h_rows, plan7, err);
        if (ok) {
            core::Loader loader7;
            ok = loader7.run(plan7, err) && tier7->attach(err);
        }
        if (!ok) std::fprintf(stderr, "%s: %s\n", s7.name.c_str(), err.c_str());
        CHECK(ok);
        if (ok) {
            const int in_ram = 24 - (int) (tier7->spill().experts / kLayers);
            CHECK(in_ram > kUniform && in_ram < 24);
            CHECK(tier7->spill().experts < (int64_t) kLayers * (kExperts - 24 - kUniform));
            CHECK(tier7->ram_bytes() <= s7.resident_budget && tier7->ram_bytes() == class_ram(in_ram));
            CHECK(plan_counts(plan7, tier7->ram_bytes()));
            CHECK(class_ram(in_ram + 1) > s7.resident_budget);   // one more a layer would not have fit

            std::vector<uint8_t> buf(l_xl.bytes);
            const auto same = [&](int l, int e, const uint8_t* dev, const uint8_t* host) {
                const auto& ly = layers[(size_t) l];
                const uint64_t sz = ly.expert_bytes[(size_t) e];
                if (dev && cudaMemcpy(buf.data(), dev, sz, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
                const uint8_t* got = dev ? buf.data() : host;
                return got && std::memcmp(got, data.data() + ly.offset + ly.expert_offset[(size_t) e], sz) == 0;
            };
            // every expert's own bytes on the card, in RAM or in the file, and no RAM place with two experts
            const auto check_all = [&] {
                int from_card = 0, from_ram = 0, from_file = 0;
                for (int l = 0; l < kLayers; ++l) {
                    std::vector<int32_t> places;
                    for (int e = 0; e < kExperts; ++e) {
                        const core::ExpertTier::Source src = tier7->locate(l, e);
                        CHECK(same(l, e, src.dev, src.pinned ? src.pinned : tier7->host_blob(l, e)));
                        ++(src.dev ? from_card : src.pinned ? from_ram : from_file);
                        if (const int32_t p = tier7->ram_table()[(size_t) (l * kExperts + e)]; p >= 0) places.push_back(p);
                    }
                    std::sort(places.begin(), places.end());
                    CHECK(!places.empty() && places.front() >= 0 && places.back() <= in_ram);
                    CHECK(std::adjacent_find(places.begin(), places.end()) == places.end());
                }
                CHECK(from_card == kLayers * 24 && from_ram > 0 && from_file > 0);
            };
            check_all();
            const auto step = [&](int l, const int32_t* ids, int n) {
                core::ExpertTier::Lookup lk;
                tier7->pump(l, 0);
                if (!tier7->lookup(l, ids, n, lk, err) || !tier7->await_reads(err)) return false;
                for (int i = 0; i < n; ++i) CHECK(same(l, lk.experts[i], lk.dev[i], lk.host[i]));
                tier7->promote(l, lk);
                tier7->mark_gap(nullptr);
                tier7->pump(-1, 3);
                return true;
            };

            // The start's homes but the XL ones (0, 8, 16) are used once, then three SM experts of the RAM tier in every
            // token: each earns a slot at the same lookup, and the XL homes are the ones used longest ago. The first goes to
            // the free place, the others to the places of the idle XL experts in RAM.
            const int32_t sm_ids[] = {25, 26, 28}, xl_ids[] = {0, 8, 16};
            for (const int32_t e : sm_ids) CHECK(layers[0].expert_bytes[(size_t) e] == l_sm.bytes);
            for (const int32_t e : xl_ids) CHECK(layers[0].expert_bytes[(size_t) e] == l_xl.bytes);
            std::vector<int32_t> others;
            for (int32_t e = 0; e < 24; ++e)
                if (e % 8 != 0) others.push_back(e);
            tier7->begin_token(1);
            for (int l = 0; l < kLayers && ok; ++l) ok = step(l, others.data(), (int) others.size());
            for (int t = 0; t < core::policy::kPromoteUses + 4 && ok; ++t) {
                tier7->begin_token(1);
                for (int l = 0; l < kLayers && ok; ++l) ok = step(l, sm_ids, 3);
            }
            CHECK(ok);
            tier7->settle();
            for (int l = 0; l < kLayers; ++l) {
                for (const int32_t e : sm_ids) CHECK(tier7->locate(l, e).dev != nullptr);
                for (const int32_t e : xl_ids) CHECK(tier7->locate(l, e).dev == nullptr);
                int xl_in_ram = 0;
                for (const int32_t e : xl_ids) xl_in_ram += tier7->locate(l, e).pinned != nullptr;
                CHECK(xl_in_ram > 0);
            }
            check_all();

            // then any experts: the reads take the places the swaps left free
            Lcg r7{97531};
            for (int t = 0; t < 400 && ok; ++t) {
                tier7->begin_token(1);
                for (int l = 0; l < kLayers && ok; ++l) {
                    int32_t ids[4];
                    for (int n = 0; n < 4;) {
                        ids[n] = (int32_t) (r7.next() % kExperts);
                        if (std::find(ids, ids + n, ids[n]) == ids + n) ++n;
                    }
                    ok = step(l, ids, 4);
                }
                if (t % 100 == 50) {
                    tier7->settle();
                    check_all();
                }
            }
            if (!ok) std::fprintf(stderr, "%s: %s\n", s7.name.c_str(), err.c_str());
            CHECK(ok);
            tier7->settle();
            check_all();
            CHECK(tier7->ram_bytes() == class_ram(in_ram));
            std::printf("expert_tier_v8_homes_test: %s ok (%d experts a layer in %llu bytes of RAM, %d in places of one size)\n",
                        s7.name.c_str(), in_ram, (unsigned long long) tier7->ram_bytes(), kUniform);
        }
    }

    // 6. Non-spilling main-card homes with fetch_scratch: repeated RAM misses served through scratch still reach
    //    promote_pinned() and claim cold main-card homes instead of staying permanently evicted once lk.fetched is set.
    {
        core::ExpertTierSpec s8;
        s8.area = "basalt test";
        s8.name = "test-v8-homes-scratch-promote";
        s8.n_layers = kLayers;
        s8.n_expert = kExperts;
        s8.top_k = 4;
        s8.n_embd = kDim;
        s8.n_ff = kDim;
        s8.layers = layers;
        s8.path = path;
        s8.fd = fd;
        s8.range = core::FileRange(path, 0, data.size());
        s8.diag_tier_vram = 24;
        s8.diag_tier_ram = 24;
        s8.keep_homes = true;   // homes_.main = 24, homes_.ram = 24, homes_.file = 0, home_swaps_ = true
        s8.fetch_scratch = 4;
        s8.admit_uses = 2;
        s8.admit_margin = 2;
        s8.victim_half_life = 64;
        auto tier8 = std::make_unique<core::ExpertTier>(s8);
        core::LoadPlan plan8;
        core::ExpertTier::Reserve res8;
        std::string err;
        bool ok = tier8->open(res8, h_rows, plan8, err);
        if (ok) {
            core::Loader loader8;
            ok = loader8.run(plan8, err) && tier8->attach(err);
        }
        if (!ok) std::fprintf(stderr, "%s: %s\n", s8.name.c_str(), err.c_str());
        CHECK(ok);
        if (ok) {
            CHECK(tier8->spill().experts == 0);
            // Route two RAM misses (expert 25 SM and expert 24 XL) beside two resident homes so adaptive_bus_count
            // fetches 1 of 2 misses per layer; mixed-rate ordering picks the smaller SM miss (25) for fetch_scratch
            // on both tokens while leaving XL (24) on the CPU. Without home promotion on scratch fetches, expert 25
            // stays off the card because promote() skips lk.fetched entries.
            const int32_t ids[4] = {1, 2, 25, 24};
            int fetched_25 = 0;
            for (int t = 0; t < 2 && ok; ++t) {
                tier8->begin_token(1);
                for (int l = 0; l < kLayers && ok; ++l) {
                    core::ExpertTier::Lookup lk;
                    tier8->pump(l, 0);
                    ok = tier8->lookup(l, ids, 4, lk, err);
                    CHECK(ok);
                    if (!ok) break;
                    const int nf = tier8->fetch(l, lk);
                    if (lk.fetched[2]) ++fetched_25;
                    if (nf > 0) {
                        ok = tier8->await_fetch(nullptr, err);
                        CHECK(ok);
                        tier8->release_fetch(nullptr);
                    }
                    tier8->promote(l, lk);
                    tier8->mark_gap(nullptr);
                    tier8->pump(-1, 3);
                }
            }
            tier8->settle();
            CHECK(ok && fetched_25 == 2 * kLayers);
            std::vector<uint8_t> buf(l_xl.bytes);
            for (int l = 0; l < kLayers; ++l) {
                // Both sides of each swap must survive reuse of the scratch banks by the next layers.
                const auto& ly = layers[(size_t) l];
                for (int e = 0; e < kExperts; ++e) {
                    const auto src = tier8->locate(l, e);
                    if (e == 25) CHECK(src.dev != nullptr);
                    CHECK((src.dev != nullptr) + (src.pinned != nullptr) == 1);
                    const uint64_t sz = ly.expert_bytes[(size_t) e];
                    const uint8_t* want = data.data() + ly.offset + ly.expert_offset[(size_t) e];
                    if (src.dev) {
                        CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                        CHECK(std::memcmp(buf.data(), want, sz) == 0);
                    } else if (src.pinned) {
                        CHECK(std::memcmp(src.pinned, want, sz) == 0);
                    }
                }
            }
            std::printf("expert_tier_v8_homes_test: %s ok (fetched_25=%d, promoted expert 25 into main-card homes)\n",
                        s8.name.c_str(), fetched_25);
        }
    }

    // 7. fetch_rows(layer, lk, start, warm): CSR token-multiplicity ordering takes priority over per-expert blob size
    //    on wide decode windows, while read-ahead warm experts stay on the CPU pool.
    {
        core::ExpertTierSpec s9;
        s9.area = "basalt test";
        s9.name = "v8-fetch-rows-multiplicity";
        s9.n_layers = kLayers;
        s9.n_expert = kExperts;
        s9.top_k = 4;
        s9.n_embd = kDim;
        s9.n_ff = kDim;
        s9.layers = layers;
        s9.path = path;
        s9.fd = fd;
        s9.range = core::FileRange(path, 0, data.size());
        s9.diag_tier_vram = 24;
        s9.diag_tier_ram = 24;
        s9.keep_homes = true;
        s9.fetch_scratch = 8;
        auto tier9 = std::make_unique<core::ExpertTier>(s9);
        core::LoadPlan plan9;
        core::ExpertTier::Reserve res9;
        std::string err;
        bool ok9 = tier9->open(res9, h_rows, plan9, err);
        if (ok9) {
            core::Loader loader9;
            ok9 = loader9.run(plan9, err) && tier9->attach(err);
        }
        if (!ok9) std::fprintf(stderr, "%s: %s\n", s9.name.c_str(), err.c_str());
        CHECK(ok9);
        if (ok9) {
            // 24 and 32 are XL RAM experts; 25 and 26 are SM RAM experts.
            CHECK(layers[0].expert_bytes[24] == l_xl.bytes && layers[0].expert_bytes[32] == l_xl.bytes);
            CHECK(layers[0].expert_bytes[25] == l_sm.bytes && layers[0].expert_bytes[26] == l_sm.bytes);
            const int32_t ids[4] = {24, 25, 26, 32};

            // (a) Without warm: nt = {4, 1, 1, 3} -> the two multi-token XL experts beat the smaller 1-token SM ones.
            tier9->begin_token(4);
            core::ExpertTier::Lookup lk1;
            CHECK(tier9->lookup(0, ids, 4, lk1, err));
            const int start1[5] = {0, 4, 5, 6, 9};
            const int nf1 = tier9->fetch_rows(0, lk1, start1);
            CHECK(nf1 == 2);
            CHECK(lk1.fetched[0] && !lk1.fetched[1] && !lk1.fetched[2] && lk1.fetched[3]);
            CHECK(lk1.dev[0] != nullptr && lk1.host[1] != nullptr && lk1.host[2] != nullptr && lk1.dev[3] != nullptr);
            CHECK(tier9->await_fetch(nullptr, err));
            tier9->release_fetch(nullptr);
            tier9->settle();

            // (b) With warm = {24}: warmed expert 24 stays on the CPU pool; next-highest nt (25, nt=3) is fetched.
            tier9->begin_token(4);
            core::ExpertTier::Lookup lk2;
            CHECK(tier9->lookup(0, ids, 4, lk2, err));
            const int start2[5] = {0, 4, 7, 8, 9};
            const std::vector<int> warm = {24};
            const int nf2 = tier9->fetch_rows(0, lk2, start2, &warm);
            CHECK(nf2 >= 1 && nf2 <= 2);
            CHECK(!lk2.fetched[0] && lk2.host[0] != nullptr);
            CHECK(lk2.fetched[1] && lk2.dev[1] != nullptr);
            CHECK(tier9->await_fetch(nullptr, err));
            tier9->release_fetch(nullptr);
            tier9->settle();
            std::printf("expert_tier_v8_homes_test: fetch_rows multiplicity & warm exclusion ok (nf1=%d nf2=%d)\n",
                        nf1, nf2);
        }
    }

    // 8. Dual-GPU compact v8 peer home swaps: repeated RAM misses across all 3 size classes swap into GPU 1
    //    while preserving home exclusivity and bit-exact payloads for every expert in every layer.
    if (n_dev >= 2) {
        size_t f1 = 0, t1 = 0; cudaSetDevice(1); const bool mem1_ok = cudaMemGetInfo(&f1, &t1) == cudaSuccess; cudaSetDevice(0);
        const int64_t f1_mib = (int64_t) (f1 >> 20);
        if (mem1_ok && f1_mib > 64) {
            core::ExpertTierSpec s10;
            s10.area = "basalt test"; s10.name = "test-v8-peer-compact-swaps";
            s10.n_layers = kLayers; s10.n_expert = kExperts; s10.top_k = 4; s10.n_embd = kDim; s10.n_ff = kDim;
            s10.layers = layers; s10.path = path; s10.fd = fd; s10.range = core::FileRange(path, 0, data.size());
            s10.diag_tier_vram = 12; s10.diag_tier_ram = kExperts; s10.keep_homes = true; s10.fetch_scratch = 4;
            s10.admit_margin = 2; s10.victim_half_life = 64; s10.peer_reserve_mib = (int) (f1_mib - 20);
            s10.gpus.mode = program::GpuMode::Peer; s10.gpus.cards.resize(2);
            s10.gpus.cards[0].device = 0; s10.gpus.cards[1].device = 1;
            auto tier10 = std::make_unique<core::ExpertTier>(s10);
            core::LoadPlan plan10; core::ExpertTier::Reserve res10; std::string err;
            bool ok10 = tier10->open(res10, h_rows, plan10, err);
            if (ok10) { core::Loader loader10; ok10 = loader10.run(plan10, err) && tier10->attach(err); }
            if (!ok10) std::fprintf(stderr, "%s: %s\n", s10.name.c_str(), err.c_str());
            CHECK(ok10);
            if (ok10 && tier10->peer_homes() > 0 && tier10->peer_homes() < kExperts - tier10->main_card_homes()) {
                CHECK(tier10->peer_compact() && tier10->spill().experts == 0);
                std::vector<int> init_peer, ram_by_sz[3];
                for (int e = 0; e < kExperts; ++e) {
                    const auto src = tier10->locate(0, e);
                    if (src.peer) init_peer.push_back(e);
                    else if (src.pinned && !src.dev) {
                        const uint64_t sz = layers[0].expert_bytes[(size_t) e];
                        ram_by_sz[sz == l_xl.bytes ? 0 : (sz == l_md.bytes ? 1 : 2)].push_back(e);
                    }
                }
                CHECK(!init_peer.empty() && !ram_by_sz[0].empty() && !ram_by_sz[1].empty() && !ram_by_sz[2].empty());
                for (int t = 0; t < 40 && ok10; ++t) {
                    tier10->begin_token(1);
                    for (int l = 0; l < kLayers && ok10; ++l) {
                        int32_t ids[4];
                        if (t < 12) { for (int k = 0; k < 4; ++k) ids[k] = ((t % 3) * 4 + k) % tier10->main_card_homes(); }
                        else {
                            ids[0] = t % tier10->main_card_homes();
                            for (int s = 0; s < 3; ++s) ids[s + 1] = ram_by_sz[s][(size_t) ((t / 4) % ram_by_sz[s].size())];
                        }
                        core::ExpertTier::Lookup lk; tier10->pump(l, 0);
                        ok10 = tier10->lookup(l, ids, 4, lk, err);
                        if (!ok10) break;
                        if (tier10->fetch(l, lk) > 0) { ok10 = tier10->await_fetch(nullptr, err); tier10->release_fetch(nullptr); }
                        tier10->promote(l, lk); tier10->mark_gap(nullptr); tier10->pump(-1, 6);
                    }
                }
                tier10->settle(); CHECK(ok10 && !tier10->tier_failed());
                int moved_in = 0, moved_out = 0;
                for (int s = 0; s < 3; ++s) for (int e : ram_by_sz[s]) if (tier10->locate(0, e).peer) ++moved_in;
                for (int e : init_peer) if (!tier10->locate(0, e).peer) ++moved_out;
                CHECK(moved_in > 0 && moved_out > 0);
                std::vector<uint8_t> buf(l_xl.bytes);
                for (int l = 0; l < kLayers; ++l) {
                    const auto& ly = layers[(size_t) l]; int n_peer_now = 0;
                    for (int e = 0; e < kExperts; ++e) {
                        const auto src = tier10->locate(l, e);
                        CHECK((src.dev != nullptr) + (src.peer != nullptr) + (src.pinned != nullptr) == 1);
                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                        const uint8_t* want = data.data() + ly.offset + ly.expert_offset[(size_t) e];
                        if (src.dev) { CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess && std::memcmp(buf.data(), want, sz) == 0); }
                        else if (src.peer) { ++n_peer_now; cudaSetDevice(1); CHECK(cudaMemcpy(buf.data(), src.peer, sz, cudaMemcpyDeviceToHost) == cudaSuccess); cudaSetDevice(0); CHECK(std::memcmp(buf.data(), want, sz) == 0); }
                        else if (src.pinned) { CHECK(std::memcmp(src.pinned, want, sz) == 0); }
                    }
                    CHECK(n_peer_now == tier10->peer_homes());
                }
                std::printf("expert_tier_v8_homes_test: %s ok (peer_homes=%d, moved_in=%d, moved_out=%d)\n", s10.name.c_str(), tier10->peer_homes(), moved_in, moved_out);
            }
        }
    }

    // 9. Unique expert homes with a RAM prompt runway: explicit diagnostic tier caps force a spilling tier;
    //    its main homes lend into the runway and reclaim restores every borrowed expert's bytes.
    {
        core::ExpertTierSpec s11;
        s11.area = "basalt test"; s11.name = "test-unique-homes-runway";
        s11.n_layers = kLayers; s11.n_expert = kExperts; s11.top_k = 4; s11.n_embd = kDim; s11.n_ff = kDim;
        s11.layers = layers; s11.path = path; s11.fd = fd; s11.range = core::FileRange(path, 0, data.size());
        s11.unique_homes = true;
        s11.diag_tier_vram = 8;
        s11.diag_tier_ram = 24;
        s11.lend_segment = 2ull << 20;
        s11.admit_uses = 1;
        auto tier11_p = std::make_unique<core::ExpertTier>(s11); auto& tier11 = *tier11_p;
        core::LoadPlan plan11; core::ExpertTier::Reserve res11; std::string err;
        bool ok11 = tier11.open(res11, h_rows, plan11, err);
        if (ok11) { core::Loader loader11; ok11 = loader11.run(plan11, err) && tier11.attach(err); }
        if (!ok11) std::fprintf(stderr, "%s: %s\n", s11.name.c_str(), err.c_str());
        CHECK(ok11);
        if (ok11) {
            CHECK(tier11.main_card_homes() == 8);
            CHECK(tier11.spill().experts > 0);
            CHECK(tier11.partial_lend());
            auto check_bytes = [&] {
                std::vector<uint8_t> buf(l_xl.bytes);
                for (int l = 0; l < kLayers; ++l) {
                    const auto& ly = layers[(size_t) l];
                    for (int e = 0; e < kExperts; ++e) {
                        const auto src = tier11.locate(l, e);
                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                        const uint8_t* want = data.data() + ly.offset + ly.expert_offset[(size_t) e];
                        if (src.dev) {
                            CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                            CHECK(std::memcmp(buf.data(), want, sz) == 0);
                        } else if (src.pinned) {
                            CHECK(std::memcmp(src.pinned, want, sz) == 0);
                        }
                    }
                }
            };
            auto on_card = [&] {
                int n = 0;
                for (int l = 0; l < kLayers; ++l)
                    for (int e = 0; e < kExperts; ++e) n += tier11.locate(l, e).dev != nullptr;
                return n;
            };
            check_bytes();
            const int64_t before_slots = tier11.slots();
            const int before_card = on_card();
            const uint64_t arena = (uint64_t) tier11.mapped_base();
            CHECK(before_slots > 0 && before_card > 0 && arena > 0);
            size_t free_b = 0, total_b = 0;
            CHECK(cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
            const uint64_t need = free_b > tier11.free_floor()
                                      ? (uint64_t) free_b - tier11.free_floor() + arena / 8
                                      : arena / 8;
            CHECK(tier11.lend(need));
            CHECK(tier11.slots() < before_slots);
            CHECK(on_card() < before_card);
            check_bytes();
            CHECK(tier11.reclaim(err));
            CHECK(tier11.slots() == before_slots);
            CHECK(on_card() == before_card);
            check_bytes();
            std::printf("expert_tier_v8_homes_test: %s ok (main=%d, spill=%lld, lent_card=%d/%d)\n",
                        s11.name.c_str(), tier11.main_card_homes(), (long long) tier11.spill().experts,
                        on_card(), before_card);
        }
    }

    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::printf("expert_tier_v8_homes_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
