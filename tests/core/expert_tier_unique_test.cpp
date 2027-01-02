// tests/core/expert_tier_unique_test.cpp - unique expert homes with a RAM prompt runway: explicit diagnostic tier caps
// force a spilling tier; its main homes lend into the runway and reclaim restores every borrowed expert's bytes.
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
#include <memory>
#include <set>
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

constexpr int kLayers = 6, kExperts = 48, kDim = 256, kQ8_0 = 8, kQ4K = 12, kQ6K = 14;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) return 77;

    const kernels::NativeExpertLayout l_xl = kernels::native_expert_layout(kQ8_0, kQ8_0, kDim, kDim);
    const kernels::NativeExpertLayout l_md = kernels::native_expert_layout(kQ6K, kQ6K, kDim, kDim);
    const kernels::NativeExpertLayout l_sm = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    CHECK(l_xl.bytes > l_md.bytes && l_md.bytes > l_sm.bytes);

    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_unique_test.bin";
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
    CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) ==
          cudaSuccess);

    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "test-unique-homes-runway";
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.top_k = 4;
    spec.n_embd = kDim;
    spec.n_ff = kDim;
    spec.layers = layers;
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, data.size());
    spec.unique_homes = true;
    spec.diag_tier_vram = 8;
    spec.diag_tier_ram = 24;
    spec.lend_segment = 2ull << 20;
    spec.admit_uses = 1;
    auto tier_p = std::make_unique<core::ExpertTier>(spec);
    auto& tier = *tier_p;
    core::LoadPlan plan;
    core::ExpertTier::Reserve reserve;
    std::string err;
    bool ok = tier.open(reserve, h_rows, plan, err);
    if (ok) {
        core::Loader loader;
        ok = loader.run(plan, err) && tier.attach(err);
    }
    if (!ok) std::fprintf(stderr, "%s: %s\n", spec.name.c_str(), err.c_str());
    CHECK(ok);
    if (ok) {
        CHECK(tier.main_card_homes() == 8);
        CHECK(tier.spill().experts > 0);
        CHECK(tier.partial_lend());
        // A mixed-size spill's refreshed plan must include the runway places (their post-open slot capacities and page
        // slack), not just the ordinary tiered RAM places.
        const uint64_t allocated_ram = tier.ram_bytes();
        CHECK(plan.planned_ram_bytes == allocated_ram);
        auto check_bytes = [&] {
            std::vector<uint8_t> buf(l_xl.bytes);
            for (int l = 0; l < kLayers; ++l) {
                const auto& ly = layers[(size_t) l];
                for (int e = 0; e < kExperts; ++e) {
                    const auto src = tier.locate(l, e);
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
                for (int e = 0; e < kExperts; ++e) n += tier.locate(l, e).dev != nullptr;
            return n;
        };
        auto dev_flags = [&] {
            std::vector<uint8_t> v((size_t) kLayers * kExperts);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e)
                    v[(size_t) l * kExperts + (size_t) e] = tier.locate(l, e).dev != nullptr;
            return v;
        };
        std::set<int> loaned;
        auto note_lent = [&](const std::vector<uint8_t>& before) {
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const int idx = l * kExperts + e;
                    const auto src = tier.locate(l, e);
                    if (before[(size_t) idx] && src.dev == nullptr && src.pinned != nullptr) loaned.insert(idx);
                }
        };
        auto pending_loaned = [&] {
            std::vector<int> out;
            for (int idx : loaned) {
                const int l = idx / kExperts, e = idx % kExperts;
                const auto src = tier.locate(l, e);
                if (tier.ram_table()[(size_t) idx] >= 0 && src.dev == nullptr && src.pinned != nullptr) out.push_back(idx);
            }
            return out;
        };
        auto prune_restored = [&] {
            std::set<int> still;
            for (int idx : loaned) {
                const int l = idx / kExperts, e = idx % kExperts;
                const auto src = tier.locate(l, e);
                if (tier.ram_table()[(size_t) idx] >= 0 && src.dev == nullptr && src.pinned != nullptr) still.insert(idx);
            }
            loaned.swap(still);
        };
        auto check_pending_loaned = [&] {
            CHECK(!tier.tier_failed());
            for (int idx : loaned) {
                const int l = idx / kExperts, e = idx % kExperts;
                const auto src = tier.locate(l, e);
                CHECK(tier.ram_table()[(size_t) idx] >= 0);
                CHECK(tier.residency_table()[(size_t) idx] == -1);
                CHECK(src.dev == nullptr && src.pinned != nullptr);
                if (src.pinned) {
                    const uint64_t sz = layers[(size_t) l].expert_bytes[(size_t) e];
                    const uint8_t* want =
                        data.data() + layers[(size_t) l].offset + layers[(size_t) l].expert_offset[(size_t) e];
                    CHECK(std::memcmp(src.pinned, want, sz) == 0);
                }
            }
        };
        check_bytes();
        const int64_t before_slots = tier.slots();
        const int before_card = on_card();
        const uint64_t arena = (uint64_t) tier.mapped_base();
        CHECK(before_slots > 0 && before_card > 0 && arena > 0);
        size_t free_b = 0, total_b = 0;
        CHECK(cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
        const uint64_t need = free_b > tier.free_floor()
                                  ? (uint64_t) free_b - tier.free_floor() + arena / 16
                                  : arena / 16;
        const auto before_dev_1 = dev_flags();
        CHECK(tier.lend(need));
        note_lent(before_dev_1);
        CHECK(tier.slots() < before_slots);
        CHECK(on_card() < before_card);
        const int64_t lent_slots = tier.slots();
        const int lent_card = on_card();
        check_bytes();
        // A second loan while the first is outstanding uses the remaining runway places.
        size_t free_b_second = 0, total_b_second = 0;
        CHECK(cudaMemGetInfo(&free_b_second, &total_b_second) == cudaSuccess);
        const uint64_t need_second = free_b_second > tier.free_floor()
                                         ? (uint64_t) free_b_second - tier.free_floor() + arena / 16
                                         : arena / 16;
        const auto before_dev_2 = dev_flags();
        CHECK(tier.lend(need_second));
        note_lent(before_dev_2);
        CHECK(tier.slots() < lent_slots);
        CHECK(on_card() < lent_card);
        const int64_t lent_slots2 = tier.slots();
        const int lent_card2 = on_card();
        check_bytes();
        // Simulate the caches keeping the freed room: reclaim leaves lent homes in their RAM places without failing.
        tier.set_free_floor((int64_t) (free_b >> 20) + 16);
        CHECK(tier.reclaim(err));
        prune_restored();
        CHECK(!tier.tier_failed());
        CHECK(tier.slots() == lent_slots2);
        CHECK(on_card() == lent_card2);
        check_bytes();

        // Force a true partial restore by landing the free floor just below the current free-byte boundary. Try a
        // few 1-MiB steps; if a step restores everything, re-lend and tighten the floor.
        size_t free_b_part = 0, total_b_part = 0;
        CHECK(cudaMemGetInfo(&free_b_part, &total_b_part) == cudaSuccess);
        int64_t part_floor = (int64_t) (free_b_part >> 20);
        int64_t lent_slots_before_part = tier.slots();
        int lent_card_before_part = on_card();
        bool partial = false;
        for (int attempt = 0; attempt < 8 && !partial; ++attempt) {
            tier.set_free_floor(part_floor);
            CHECK(tier.reclaim(err));
            prune_restored();
            CHECK(!tier.tier_failed());
            const int64_t s_now = tier.slots();
            if (s_now > lent_slots_before_part && s_now < before_slots) {
                partial = true;
                break;
            }
            if (s_now == before_slots) {
                loaned.clear();
                tier.set_free_floor(-1);
                size_t fb_rel = 0, tb_rel = 0;
                CHECK(cudaMemGetInfo(&fb_rel, &tb_rel) == cudaSuccess);
                const uint64_t need_rel = fb_rel > tier.free_floor()
                                              ? (uint64_t) fb_rel - tier.free_floor() + arena / 16
                                              : arena / 16;
                const auto before_dev_rel = dev_flags();
                CHECK(tier.lend(need_rel));
                note_lent(before_dev_rel);
                lent_slots_before_part = tier.slots();
                lent_card_before_part = on_card();
                ++part_floor;
            } else {
                --part_floor;
            }
        }
        CHECK(partial);
        if (partial) {
            CHECK(tier.slots() > lent_slots_before_part && tier.slots() < before_slots);
            CHECK(on_card() > lent_card_before_part && on_card() < before_card);
            check_pending_loaned();
            check_bytes();
        }
        const auto pending_after_partial = pending_loaned();
        CHECK(!pending_after_partial.empty());

        // Lookup, fetch, promote and settle on a home still parked in the runway must not claim or corrupt it.
        for (size_t i = 0; i < pending_after_partial.size() && i < 4; ++i) {
            const int idx = pending_after_partial[i];
            const int l = idx / kExperts, e = idx % kExperts;
            const int64_t place = tier.ram_table()[(size_t) idx];
            core::ExpertTier::Lookup lk;
            tier.begin_token(1);
            CHECK(tier.lookup(l, &e, 1, lk, err));
            CHECK(lk.dev[0] == nullptr && lk.peer[0] == nullptr && lk.host[0] != nullptr);
            if (lk.host[0]) {
                const uint64_t sz = layers[(size_t) l].expert_bytes[(size_t) e];
                const uint8_t* want =
                    data.data() + layers[(size_t) l].offset + layers[(size_t) l].expert_offset[(size_t) e];
                CHECK(std::memcmp(lk.host[0], want, sz) == 0);
            }
            lk.again[0] = true;
            const int nf = tier.fetch(l, lk);
            CHECK(nf >= 0);
            tier.promote(l, lk);
            tier.settle();
            CHECK(!tier.tier_failed());
            CHECK(tier.ram_table()[(size_t) idx] == place);
            CHECK(tier.residency_table()[(size_t) idx] == -1);
            CHECK(tier.locate(l, e).dev == nullptr && tier.locate(l, e).pinned != nullptr);
            check_pending_loaned();
            check_bytes();
        }

        // replan() must refuse while the tier still has homes parked in the runway; it must not fail the tier.
        std::string rep_err;
        CHECK(!tier.replan(0, rep_err));
        CHECK(!tier.tier_failed());
        if (!pending_after_partial.empty()) CHECK(tier.ram_table()[(size_t) pending_after_partial[0]] >= 0);

        // Queue an admitted pinned promotion without settling, then call lend(): lend_unique must drain it first.
        int queued_before_lend = 0;
        for (int l = 0; l < kLayers && !queued_before_lend; ++l) {
            int ids[2];
            int n = 0;
            for (int e = 0; e < kExperts && n < 2; ++e) {
                const int idx = l * kExperts + e;
                if (loaned.count(idx)) continue;
                const auto src = tier.locate(l, e);
                if (src.dev == nullptr && src.pinned != nullptr) ids[n++] = e;
            }
            if (n < 2) continue;
            core::ExpertTier::Lookup lk;
            tier.begin_token(1);
            CHECK(tier.lookup(l, ids, 2, lk, err));
            lk.again[0] = true;
            lk.again[1] = true;
            tier.promote(l, lk);
            if (tier.pending_moves() > 0) {
                size_t free_b_pending = 0, total_b_pending = 0;
                CHECK(cudaMemGetInfo(&free_b_pending, &total_b_pending) == cudaSuccess);
                const uint64_t need_pending = free_b_pending > tier.free_floor()
                                                  ? (uint64_t) free_b_pending - tier.free_floor() + arena / 16
                                                  : arena / 16;
                const auto before_dev_pending = dev_flags();
                CHECK(tier.lend(need_pending));
                CHECK(tier.pending_moves() == 0);
                tier.settle();
                CHECK(!tier.tier_failed());
                note_lent(before_dev_pending);
                check_pending_loaned();
                check_bytes();
                queued_before_lend = 1;
            } else {
                tier.settle();
            }
        }

        std::printf("expert_tier_unique_test: pending claim before lend queued=%d\n", queued_before_lend);
        CHECK(queued_before_lend > 0);
        // A second lend after a partial restore must still be safe and reclaimable.
        size_t free_b_after_partial = 0, total_b_after_partial = 0;
        CHECK(cudaMemGetInfo(&free_b_after_partial, &total_b_after_partial) == cudaSuccess);
        const uint64_t need_after_partial = free_b_after_partial > tier.free_floor()
                                               ? (uint64_t) free_b_after_partial - tier.free_floor() + arena / 16
                                               : arena / 16;
        const auto before_dev_after_partial = dev_flags();
        CHECK(tier.lend(need_after_partial));
        note_lent(before_dev_after_partial);
        check_pending_loaned();
        check_bytes();

        // Queue an admitted promotion and call reclaim() before settle(): restore_unique_lent must drain it first.
        int queued_before_reclaim = 0;
        for (int l = 0; l < kLayers && !queued_before_reclaim; ++l) {
            int ids[2];
            int n = 0;
            for (int e = 0; e < kExperts && n < 2; ++e) {
                const int idx = l * kExperts + e;
                if (loaned.count(idx)) continue;
                const auto src = tier.locate(l, e);
                if (src.dev == nullptr && src.pinned != nullptr) ids[n++] = e;
            }
            if (n < 2) continue;
            core::ExpertTier::Lookup lk;
            tier.begin_token(1);
            CHECK(tier.lookup(l, ids, 2, lk, err));
            lk.again[0] = true;
            lk.again[1] = true;
            tier.promote(l, lk);
            if (tier.pending_moves() > 0) {
                CHECK(tier.reclaim(err));
                CHECK(tier.pending_moves() == 0);
                CHECK(!tier.tier_failed());
                prune_restored();
                check_pending_loaned();
                check_bytes();
                queued_before_reclaim = 1;
            } else {
                tier.settle();
            }
        }
        std::printf("expert_tier_unique_test: pending claim before reclaim queued=%d\n", queued_before_reclaim);
        CHECK(queued_before_reclaim > 0);

        // Once the room is free again, reclaim restores every home and slot.
        tier.set_free_floor(-1);
        CHECK(tier.reclaim(err));
        prune_restored();
        CHECK(tier.slots() == before_slots);
        CHECK(on_card() == before_card);
        check_bytes();
        CHECK(pending_loaned().empty());
        loaned.clear();
        // Asking for more than the arena can free still reports the homes that moved (true) and stays reclaimable.
        size_t free_b2 = 0, total_b2 = 0;
        CHECK(cudaMemGetInfo(&free_b2, &total_b2) == cudaSuccess);
        const uint64_t need2 = free_b2 > tier.free_floor()
                                   ? (uint64_t) free_b2 - tier.free_floor() + arena * 2
                                   : arena * 2;
        const auto before_dev_3 = dev_flags();
        CHECK(tier.lend(need2));
        note_lent(before_dev_3);
        CHECK(tier.slots() < before_slots);
        CHECK(on_card() < before_card);
        check_bytes();
        CHECK(tier.reclaim(err));
        prune_restored();
        CHECK(tier.slots() == before_slots);
        CHECK(on_card() == before_card);
        check_bytes();
        loaned.clear();

        // Seeded lifecycle state machine: random lookups, lends, partial/full reclaims and guarded lookups on
        // parked homes. Every step verifies the pending-loan invariant and every testable expert's bytes.
        int fuzz_ops = 0, fuzz_lookups = 0, fuzz_lends = 0, fuzz_reclaims = 0, fuzz_parked_lookups = 0;
        for (int seed = 1; seed <= 6; ++seed) {
            Lcg fr{0x9e3779b97f4a7c15ull ^ (uint64_t) seed};
            for (int step = 0; step < 40; ++step) {
                ++fuzz_ops;
                const uint32_t op = fr.next() % 6;
                if (op == 0 || op == 5) {
                    const int l = (int) (fr.next() % (uint32_t) kLayers);
                    const int k = 1 + (int) (fr.next() % (uint32_t) 6);
                    int ids[6];
                    int n = 0;
                    while (n < k) {
                        const int e = (int) (fr.next() % (uint32_t) kExperts);
                        bool dup = false;
                        for (int j = 0; j < n; ++j) dup = dup || ids[j] == e;
                        if (!dup) ids[n++] = e;
                    }
                    core::ExpertTier::Lookup lk;
                    tier.begin_token(1);
                    CHECK(tier.lookup(l, ids, k, lk, err));
                    const int nf = tier.fetch(l, lk);
                    CHECK(nf >= 0);
                    if (nf > 0) CHECK(tier.await_fetch(nullptr, err));
                    tier.promote(l, lk);
                    tier.settle();
                    ++fuzz_lookups;
                } else if (op == 1) {
                    if (tier.partial_lend()) {
                        size_t fb = 0, tb = 0;
                        CHECK(cudaMemGetInfo(&fb, &tb) == cudaSuccess);
                        const uint64_t live = fb > tier.free_floor() ? (uint64_t) fb - tier.free_floor() : 0;
                        const uint64_t need = live + arena / 16;
                        const auto before = dev_flags();
                        if (tier.lend(need)) {
                            note_lent(before);
                            ++fuzz_lends;
                        }
                    }
                } else if (op == 2) {
                    size_t fb = 0, tb = 0;
                    CHECK(cudaMemGetInfo(&fb, &tb) == cudaSuccess);
                    const uint64_t room = std::max<uint64_t>(arena / 8, 1ull << 20) * (1 + fr.next() % 4);
                    const int64_t floor = fb > room ? (int64_t) ((fb - room) >> 20) : 0;
                    tier.set_free_floor(floor);
                    CHECK(tier.reclaim(err));
                    prune_restored();
                    ++fuzz_reclaims;
                    if ((fr.next() & 3u) == 0) tier.set_free_floor(-1);
                } else if (op == 3) {
                    tier.settle();
                } else {
                    const auto parked = pending_loaned();
                    if (!parked.empty()) {
                        const int idx = parked[fr.next() % parked.size()];
                        const int l = idx / kExperts, e = idx % kExperts;
                        const int64_t place = tier.ram_table()[(size_t) idx];
                        core::ExpertTier::Lookup lk;
                        tier.begin_token(1);
                        CHECK(tier.lookup(l, &e, 1, lk, err));
                        lk.again[0] = true;
                        const int nf = tier.fetch(l, lk);
                        CHECK(nf >= 0);
                        tier.promote(l, lk);
                        tier.settle();
                        if (tier.ram_table()[(size_t) idx] != place ||
                            tier.residency_table()[(size_t) idx] != -1) {
                            std::printf("DEBUG parked mismatch seed=%d step=%d op=%u idx=%d l=%d e=%d place=%lld "
                                        "now_place=%d res=%d dev=%d pinned=%d active=%zu pending=%zu\n",
                                        seed, step, op, idx, l, e, (long long) place,
                                        tier.ram_table()[(size_t) idx], tier.residency_table()[(size_t) idx],
                                        tier.locate(l, e).dev != nullptr, tier.locate(l, e).pinned != nullptr,
                                        loaned.size(), parked.size());
                        }
                        CHECK(tier.ram_table()[(size_t) idx] == place);
                        CHECK(tier.residency_table()[(size_t) idx] == -1);
                        ++fuzz_parked_lookups;
                    }
                }
                CHECK(!tier.tier_failed());
                check_pending_loaned();
                check_bytes();
            }
            tier.set_free_floor(-1);
            CHECK(tier.reclaim(err));
            prune_restored();
            CHECK(!tier.tier_failed());
            check_bytes();
            if (!pending_loaned().empty()) {
                std::printf("DEBUG end seed=%d pending=%zu active=%zu\n", seed, pending_loaned().size(), loaned.size());
                for (int idx : pending_loaned()) {
                    const int l = idx / kExperts, e = idx % kExperts;
                    std::printf("DEBUG pending idx=%d l=%d e=%d ram=%d res=%d dev=%d pinned=%d\n", idx, l, e,
                                tier.ram_table()[(size_t) idx], tier.residency_table()[(size_t) idx],
                                tier.locate(l, e).dev != nullptr, tier.locate(l, e).pinned != nullptr);
                }
            }
            CHECK(pending_loaned().empty());
        }
        std::printf("expert_tier_unique_test: state machine %d ops, %d lookups, %d lends, %d reclaims, %d parked lookups\n",
                    fuzz_ops, fuzz_lookups, fuzz_lends, fuzz_reclaims, fuzz_parked_lookups);
        std::printf("expert_tier_unique_test: %s ok (main=%d, spill=%lld, lent_card=%d/%d)\n",
                    spec.name.c_str(), tier.main_card_homes(), (long long) tier.spill().experts,
                    lent_card, before_card);
    }

    // Boundary: with zero to two RAM homes the swap count is zero, but unique mode may have promoted copy slots into
    // permanent main homes. The prompt cannot borrow through lend_all (main homes present), so the promoted homes
    // must not spend the prompt's reserve beside homes.
    {
        size_t fb = 0, tb = 0;
        CHECK(cudaMemGetInfo(&fb, &tb) == cudaSuccess);
        uint64_t one_each = 0;
        for (const auto& ly : layers) one_each += (ly.blob_bytes + 255) / 256 * 256;
        if (fb > 48 * one_each) {
            for (int ram_homes : {0, 1, 2}) {
                core::ExpertTierSpec s = spec;
                s.name = "test-unique-small-ram-reserve";
                s.diag_tier_vram = -1;
                s.diag_tier_ram = ram_homes;
                core::ExpertTier::Reserve r;
                r.copies = fb - 30 * one_each;   // room for 30 baseline copy slots
                r.homes = fb - 10 * one_each;    // room for 10 main homes with the prompt reserve held free
                r.beside_homes = 10 * one_each;
                core::LoadPlan pl;
                std::string e;
                auto t = std::make_unique<core::ExpertTier>(s);
                bool ok2 = t->open(r, h_rows, pl, e);
                if (ok2) {
                    core::Loader loader;
                    ok2 = loader.run(pl, e) && t->attach(e);
                }
                CHECK(ok2);
                if (ok2) {
                    CHECK(!t->partial_lend());
                    CHECK(t->main_card_homes() < kExperts);
                    CHECK(t->spill().experts > 0);
                    // Check the tier's own mappings. Device-wide free memory also counts unrelated CUDA allocations.
                    CHECK(t->mapped_base() > 0);
                    CHECK((uint64_t) t->mapped_base() + (uint64_t) t->mapped_ext() <= fb - r.homes);
                }
            }
        }
    }

    // Boundary: the initial plan fits every expert, then the unique runway moves RAM homes to the file. The file-read
    // ring setup must still run after that move.
    {
        core::ExpertTierSpec s = spec;
        s.name = "test-unique-runway-forces-file-ring";
        s.diag_tier_ram = kExperts;   // every expert fits before the runway pushes 21 homes off-card
        int ring_calls = 0;
        s.host.set_ring = [&](int, std::string&) {
            ++ring_calls;
            return true;
        };
        s.ring_pieces = 1;
        core::ExpertTier::Reserve r;
        core::LoadPlan pl;
        std::string e;
        auto t = std::make_unique<core::ExpertTier>(s);
        bool ok2 = t->open(r, h_rows, pl, e);
        if (ok2) {
            core::Loader loader;
            ok2 = loader.run(pl, e) && t->attach(e);
        }
        CHECK(ok2);
        if (ok2) {
            CHECK(ring_calls > 0);
            CHECK(t->spill().experts > 0);
            CHECK(t->partial_lend());
        }
    }

    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::printf("expert_tier_unique_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
