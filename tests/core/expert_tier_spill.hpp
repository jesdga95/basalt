// Mixed card, RAM and file lookup coverage using the synthetic pack in expert_tier_test.cpp.
#pragma once

#include "basalt/core/ram_classes.hpp"

#include <utility>

// RAM places that file reads fill, of one size and in size classes: every expert lies at its page offset in the file, so
// unbuffered reads land in place, and inside its own place, whichever expert the place held before. The pack starts off a
// page and its experts are no whole pages. With nothing in the file the experts are packed without slack.
static int check_ram_places(const std::string& path) {
    constexpr uint64_t page = core::policy::kPlaceSlack, lead = 784;
    constexpr int kQ6K = 14, kRam = 12;
    const uint64_t wide = kernels::native_expert_layout(kQ6K, kQ6K, kDim, kDim).bytes;
    const uint64_t narrow = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim).bytes;
    CHECK(wide % page != 0 && narrow < wide);
    for (const bool mixed : {false, true}) {
        const auto bytes_of = [&](int e) { return mixed && e % 2 != 0 ? narrow : wide; };
        std::vector<uint8_t> data(lead);
        std::vector<core::ExpertTierSpec::Layer> layers((size_t) kLayers);
        Lcg rng{2468};
        for (auto& ly : layers) {
            ly.gu_type = kQ6K;
            ly.d_type = kQ6K;
            ly.offset = data.size() - lead;   // in the pack's expert range, which starts at `lead`
            ly.blob_bytes = wide;
            for (int e = 0; e < kExperts; ++e) {
                const size_t at = data.size();
                if (mixed) {
                    const int type = e % 2 != 0 ? kQ4K : kQ6K;
                    ly.expert_gu_type.push_back(type);
                    ly.expert_up_type.push_back(type);
                    ly.expert_d_type.push_back(type);
                    ly.expert_offset.push_back(at - lead - ly.offset);
                    ly.expert_bytes.push_back(bytes_of(e));
                }
                data.resize(at + (size_t) bytes_of(e));
                for (size_t i = at; i < data.size(); ++i) data[i] = (uint8_t) rng.next();
            }
        }
        const auto off_of = [&](int l, int e) {
            const auto& ly = layers[(size_t) l];
            return lead + ly.offset + (mixed ? ly.expert_offset[(size_t) e] : (uint64_t) e * wide);
        };
        {
            std::ofstream f(path, std::ios::binary | std::ios::trunc);
            f.write((const char*) data.data(), (std::streamsize) data.size());
        }
        const int fd = platform::open_fd_utf8(path);
        CHECK(fd >= 0);
        if (fd < 0) return 1;
        const auto spec_of = [&](int ram) {
            core::ExpertTierSpec spec;
            spec.area = "basalt test";
            spec.name = mixed ? "test-places-classes" : "test-places";
            spec.n_layers = kLayers;
            spec.n_expert = kExperts;
            spec.top_k = 4;
            spec.n_embd = kDim;
            spec.n_ff = kDim;
            spec.layers = layers;
            spec.path = path;
            spec.fd = fd;
            spec.range = core::FileRange(path, lead, data.size() - lead);
            spec.diag_tier_ram = ram;
            spec.diag_tier_vram = kSlots;
            spec.diag_tier_frozen = ram != kRam;
            spec.keep_homes = true;   // experts [0, kSlots) on the card, the next `ram` in RAM
            return spec;
        };
        std::string err;
        {
            auto tier_p = std::make_unique<core::ExpertTier>(spec_of(kRam));
            auto& tier = *tier_p;
            core::LoadPlan plan;
            if (!tier.open({}, nullptr, plan, err) || !load_tier(tier, plan, err)) {
                std::fprintf(stderr, "RAM places setup: %s\n", err.c_str());
                return 1;
            }
            CHECK(tier.spill().experts == kLayers * (kExperts - kSlots - kRam));
            std::vector<uint64_t> all, off_card, in_ram;
            for (int e = 0; e < kExperts; ++e) {
                all.push_back(bytes_of(e));
                if (e >= kSlots) off_card.push_back(bytes_of(e));
                if (e >= kSlots && e < kSlots + kRam) in_ram.push_back(bytes_of(e));
            }
            const uint64_t experts = mixed ? core::policy::tiered_class_span_bytes({narrow, wide}, all, off_card, in_ram, true)
                                           : (kRam + 1) * wide;
            const uint64_t span = experts + (kRam + 1) * page;   // of a layer: the places, the free one with them
            CHECK(tier.ram_bytes() == kLayers * span);
            CHECK(platform::kPreferHostVmm ? plan.planned_ram_bytes <= kLayers * span : plan.planned_ram_bytes == kLayers * span);

            std::vector<const uint8_t*> base((size_t) kLayers, nullptr);
            const auto check_places = [&] {
                for (int l = 0; l < kLayers; ++l) {
                    std::vector<std::pair<const uint8_t*, const uint8_t*>> held;
                    for (int e = 0; e < kExperts; ++e) {
                        const uint8_t* const p = tier.ram_blob(l, e);
                        if (p == nullptr) continue;
                        CHECK((off_of(l, e) - reinterpret_cast<uintptr_t>(p)) % page == 0);
                        CHECK(std::memcmp(p, data.data() + off_of(l, e), (size_t) bytes_of(e)) == 0);
                        held.push_back({p, p + bytes_of(e)});
                    }
                    std::sort(held.begin(), held.end());
                    CHECK(!held.empty());
                    if (held.empty()) continue;
                    // at the start the first place is taken: its page is where the layer's places begin
                    const uint8_t*& from = base[(size_t) l];
                    if (from == nullptr) from = held.front().first - reinterpret_cast<uintptr_t>(held.front().first) % page;
                    CHECK(held.front().first >= from && held.back().second <= from + span);
                    for (size_t i = 1; i < held.size(); ++i) CHECK(held[i - 1].second <= held[i].first);
                }
            };
            check_places();

            std::vector<uint64_t> last((size_t) kLayers * (kRam + 1), page);   // [layer, place] its last expert's page offset
            int changed = 0, homes_in_ram = 0;
            for (int t = 0; t < core::policy::kPromoteUses + 28; ++t) {
                tier.begin_token(1);
                for (int l = 0; l < kLayers; ++l) {
                    // two experts that earn a card slot, whose homes move to RAM, and two that mostly come from the file
                    const int32_t ids[] = {kExperts - 2, kExperts - 1, (int32_t) (kSlots + rng.next() % 16),
                                           (int32_t) (kSlots + 16 + rng.next() % 16)};
                    core::ExpertTier::Lookup lk;
                    tier.pump(l, 0);
                    const bool ok = tier.lookup(l, ids, 4, lk, err) && tier.await_reads(err);
                    CHECK(ok);
                    if (!ok) return 1;
                    for (int i = 0; i < 4; ++i)
                        if (lk.reading[i]) CHECK(lk.host[i] != nullptr && lk.host[i] == tier.ram_blob(l, ids[i]));
                    tier.promote(l, lk);
                    tier.mark_gap(nullptr);
                    tier.pump(-1, 3);
                }
                tier.settle();
                check_places();
                for (int l = 0; l < kLayers; ++l)
                    for (int e = 0; e < kExperts; ++e) {
                        const int32_t place = tier.ram_table()[(size_t) (l * kExperts + e)];
                        if (place < 0) continue;
                        uint64_t& was = last[(size_t) (l * (kRam + 1) + place)];
                        const uint64_t now = off_of(l, e) % page;
                        changed += was != page && was != now;
                        was = now;
                        homes_in_ram += e < kSlots;
                    }
            }
            CHECK(changed > 0 && homes_in_ram > 0);
        }
        {
            auto tier_p = std::make_unique<core::ExpertTier>(spec_of(kExperts - kSlots));
            auto& tier = *tier_p;
            core::LoadPlan plan;
            if (!tier.open({}, nullptr, plan, err) || !load_tier(tier, plan, err)) {
                std::fprintf(stderr, "packed RAM places setup: %s\n", err.c_str());
                return 1;
            }
            uint64_t packed = mixed ? 0 : wide;   // a layer of one size keeps a free place beside its homes
            for (int e = kSlots; e < kExperts; ++e) packed += bytes_of(e);
            CHECK(tier.spill().experts == 0 && tier.ram_bytes() == kLayers * packed);
            for (int l = 0; l < kLayers; ++l)
                for (int e = kSlots; e + 1 < kExperts; ++e) CHECK(tier.ram_blob(l, e + 1) == tier.ram_blob(l, e) + bytes_of(e));
        }
        {
            // Layers that share their places: the first visits more experts than it has places, the others stay on a few.
            // Places move to it down to the others' floor, and no copy reads a place that changed its expert. The cycles are
            // enough for its experts to earn card slots, whose homes take shared places too.
            constexpr int kPool = 24, kCycle = (kExperts - kSlots) / 4, kCycles = core::policy::kPromoteUses + 2;
            auto spec = spec_of(kPool);
            spec.diag_tier_frozen = false;
            spec.pool_ram = true;
            spec.victim_half_life = 64;
            spec.fetch_scratch = 4;
            spec.fetch_spill_hits = true;
            auto tier_p = std::make_unique<core::ExpertTier>(spec);
            auto& tier = *tier_p;
            core::LoadPlan plan;
            if (!tier.open({}, nullptr, plan, err) || !load_tier(tier, plan, err)) {
                std::fprintf(stderr, "shared RAM places setup: %s\n", err.c_str());
                return 1;
            }
            CHECK(tier.spill().experts == kLayers * (kExperts - kSlots - kPool));
            CHECK(tier.ram_table()[(size_t) (kExperts + kSlots)] > kPool);   // numbered across the layers
            int held[kLayers] = {}, homes_in_ram = 0;
            const auto check_shared = [&] {
                std::vector<std::pair<const uint8_t*, const uint8_t*>> spans;
                std::vector<int32_t> places;
                for (int l = 0; l < kLayers; ++l) {
                    held[l] = 0;
                    for (int e = 0; e < kExperts; ++e) {
                        const int32_t place = tier.ram_table()[(size_t) (l * kExperts + e)];
                        if (place < 0) continue;
                        const uint8_t* const p = tier.ram_blob(l, e);
                        CHECK((off_of(l, e) - reinterpret_cast<uintptr_t>(p)) % page == 0);
                        CHECK(std::memcmp(p, data.data() + off_of(l, e), (size_t) bytes_of(e)) == 0);
                        spans.push_back({p, p + bytes_of(e)});
                        places.push_back(place);
                        homes_in_ram += e < kSlots;
                        ++held[l];
                    }
                    CHECK(held[l] >= core::policy::kPoolFloor);
                }
                std::sort(spans.begin(), spans.end());
                for (size_t i = 1; i < spans.size(); ++i) CHECK(spans[i - 1].second <= spans[i].first);
                std::sort(places.begin(), places.end());
                CHECK(std::adjacent_find(places.begin(), places.end()) == places.end());
                CHECK(places.back() < kLayers * (kPool + 1));
            };
            check_shared();

            std::vector<uint8_t> back((size_t) wide);
            int reads[kCycles] = {};
            for (int t = 0; t < kCycles * kCycle; ++t) {
                if (t > 0 && t % kCycle == 0) {
                    tier.settle();
                    tier.forget_use(true);   // a continuation retains the pooled tier's victim counts
                }
                tier.begin_token(1);
                for (int l = 0; l < kLayers; ++l) {
                    int32_t ids[4];
                    for (int i = 0; i < 4; ++i) ids[i] = kSlots + (l == 0 ? (kPool + 4 * t + i) % (kExperts - kSlots) : i);
                    core::ExpertTier::Lookup lk;
                    tier.pump(l, 0);
                    bool ok = tier.lookup(l, ids, 4, lk, err);
                    if (ok && l == 0 && tier.fetch(l, lk) > 0) {
                        ok = tier.await_fetch(nullptr, err);
                        for (int i = 0; i < 4; ++i) {
                            if (!lk.fetched[i]) continue;
                            const size_t n = (size_t) bytes_of(ids[i]);
                            CHECK(cudaMemcpy(back.data(), lk.dev[i], n, cudaMemcpyDeviceToHost) == cudaSuccess);
                            CHECK(std::memcmp(back.data(), data.data() + off_of(l, ids[i]), n) == 0);
                        }
                        tier.release_fetch(nullptr);
                    }
                    ok = tier.await_reads(err) && ok;
                    CHECK(ok);
                    if (!ok) return 1;
                    if (l != 0) continue;
                    reads[t / kCycle] += (int) std::count(lk.reading, lk.reading + 4, true);
                    tier.promote(l, lk);
                    tier.mark_gap(nullptr);
                    tier.pump(-1, 3);
                }
                check_shared();
            }
            tier.settle();
            check_shared();
            CHECK(held[0] > kPool && held[0] + held[1] + held[2] <= kLayers * (kPool + 1));
            CHECK(homes_in_ram > 0 && reads[0] > 0 && reads[kCycles - 1] < reads[0]);
        }
        platform::close_fd(fd);
        std::remove(path.c_str());
    }
    return 0;
}

static int check_spill(const std::string& path, int fd, const std::vector<uint8_t>& data, uint64_t blob) {
    // A card hit, a ready RAM hit and a file read in the same layer. Only the ready hit can be fetched.
    // Cover scalar and row-aware windows, the default policy and the frozen placement.
    for (int mode : {0, 1, 2}) {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 3;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = 16;
        spec.diag_tier_vram = kSlots;
        spec.fetch_scratch = 4;
        spec.fetch_spill_hits = mode != 0;
        spec.diag_tier_frozen = mode == 2;
        auto tier_p = std::make_unique<core::ExpertTier>(spec);
        auto& tier = *tier_p;
        core::LoadPlan plan;
        std::string err;
        core::Loader loader;
        if (!tier.open({}, nullptr, plan, err) || !loader.run(plan, err) || !tier.attach(err)) {
            std::fprintf(stderr, "spill test setup: %s\n", err.c_str());
            return 1;
        }
        CHECK(tier.spill().experts == kLayers * (kExperts - kSlots - 16));
        std::vector<uint8_t> back(blob);
        for (int l = 0; l < kLayers; ++l) {
            const int32_t ids[] = {0, kSlots, kExperts - 1};
            const int start[] = {0, 1, 2, 4};
            tier.begin_token(l == 0 ? 1 : 2);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(l, ids, 3, lk, err));
            CHECK(lk.dev[0] && !lk.reading[1] && lk.reading[2]);
            const int n = l == 0 ? tier.fetch(l, lk) : tier.fetch_rows(l, lk, start);
            CHECK(n == (mode == 1 ? 1 : 0));
            CHECK(!lk.fetched[0] && lk.fetched[1] == (mode == 1) && !lk.fetched[2]);
            CHECK(lk.host[2] && !lk.dev[2] && !lk.peer[2]);
            if (n && lk.dev[1]) {
                CHECK(tier.await_fetch(nullptr, err));
                CHECK(cudaMemcpy(back.data(), lk.dev[1], blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + ((size_t) l * kExperts + ids[1]) * blob, blob) == 0);
                tier.release_fetch(nullptr);
            }
            CHECK(tier.await_reads(err));
            CHECK(lk.host[2] && std::memcmp(lk.host[2], data.data() + ((size_t) l * kExperts + ids[2]) * blob, blob) == 0);
        }
        tier.settle();
        if (mode == 1) {
            // Without copy slots, spill hits stream through scratch without evicting permanent homes on cold misses,
            // and still graduate into permanent VRAM homes after kPromoteUses hits under the adaptive PCIe/CPU split.
            int32_t e = kSlots + 1;
            while (e < kExperts && !tier.locate(0, e).pinned) ++e;
            int32_t e2 = e + 1;
            while (e2 < kExperts && !tier.locate(0, e2).pinned) ++e2;
            if (e >= kExperts || e2 >= kExperts) return 1;
            const int32_t pair[] = {e, e2};
            const int start[] = {0, 2, 3};
            for (int use = 0; use < core::policy::kPromoteUses; ++use) {
                tier.begin_token(1);
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(0, pair, 2, lk, err));
                CHECK(tier.fetch_rows(0, lk, start) == 1);
                CHECK(lk.fetched[0] && !lk.fetched[1]);
                CHECK(tier.await_fetch(nullptr, err));
                tier.release_fetch(nullptr);
                tier.pump(-1, core::ExpertTier::kAllPieces);
                tier.settle();
                if (use == 0) CHECK(!tier.locate(0, e).dev);
            }
            const auto hot = tier.locate(0, e);
            CHECK(hot.dev);
            if (hot.dev) {
                CHECK(cudaMemcpy(back.data(), hot.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + (size_t) e * blob, blob) == 0);
            }
        }
    }
    // Spilling tier with replaceable copy slots (homes_.main == 0, admit_uses == 0):
    // 1) A short window (T <= 3) with >= 2 RAM misses claims a copy slot directly in one PCIe transfer on the first miss.
    // 2) Once the learned bus share allows lone fetches, a single RAM miss (np == 1, nf == 0, T <= 3) still streams
    //    through fetch_scratch on its first miss and claims a copy slot directly on a repeat miss.
    // 3) A wide window (T >= 4) respects admit_margin and streams cold misses through fetch_scratch without evicting
    //    warm copy slots.
    {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test-spill-copies";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 3;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = 16;
        spec.diag_tier_vram = kSlots;
        spec.fetch_scratch = 4;
        spec.fetch_spill_hits = true;
        spec.admit_margin = 2;
        spec.victim_half_life = 64;
        auto tier_p = std::make_unique<core::ExpertTier>(spec);
        auto& tier = *tier_p;
        core::LoadPlan plan;
        std::string err;
        core::Loader loader;
        if (!tier.open(copies_only(), nullptr, plan, err) || !loader.run(plan, err) || !tier.attach(err)) {
            std::fprintf(stderr, "spill copy-slot test setup: %s\n", err.c_str());
            return 1;
        }
        CHECK(tier.main_card_homes() == 0 && tier.slots() == kLayers * kSlots);
        CHECK(tier.spill().experts == kLayers * (kExperts - 16));
        std::vector<uint8_t> back(blob);
        auto pick_ram_misses = [&](int layer, int want, const std::vector<int32_t>& exclude) {
            std::vector<int32_t> out;
            for (int32_t e = 0; e < kExperts && (int) out.size() < want; ++e) {
                if (std::find(exclude.begin(), exclude.end(), e) != exclude.end()) continue;
                const auto loc = tier.locate(layer, e);
                if (!loc.dev && loc.pinned) out.push_back(e);
            }
            return out;
        };

        // 1) Two ready RAM misses in a short window (T == 1): first miss claims a copy slot directly.
        const std::vector<int32_t> pair = pick_ram_misses(0, 2, {});
        CHECK(pair.size() == 2);
        if (pair.size() == 2) {
            const int start[] = {0, 2, 3};
            tier.begin_token(1);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(0, pair.data(), 2, lk, err));
            CHECK(tier.fetch_rows(0, lk, start) == 1);
            CHECK(lk.fetched[0] && !lk.fetched[1] && lk.dev[0]);
            CHECK(tier.await_fetch(nullptr, err));
            tier.release_fetch(nullptr);
            tier.settle();
            const auto hot = tier.locate(0, pair[0]);
            CHECK(hot.dev && hot.dev == lk.dev[0]);
            if (hot.dev) {
                CHECK(cudaMemcpy(back.data(), hot.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + (size_t) pair[0] * blob, blob) == 0);
            }
            CHECK(!tier.locate(0, pair[1]).dev);
        }

        // 2) Ramp the small-window bus share above kBusShareSingle on layer 1 so a lone miss is fetched,
        //    then verify single_miss_scratch on layer 0 (first miss -> scratch, repeat miss -> copy slot).
        std::vector<float> x((size_t) kDim, 0.f);
        std::vector<float> cpu_rows((size_t) 3 * kDim, 0.f);
        for (int step = 0; step < 13; ++step) {
            const std::vector<int32_t> tri = pick_ram_misses(1, 3, {});
            CHECK(tri.size() == 3);
            if (tri.size() != 3) break;
            tier.begin_token(1);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(1, tri.data(), 3, lk, err));
            const int fetched = tier.fetch(1, lk);
            CHECK(fetched >= 1 && fetched < 3);
            tier.start_cpu(1, x.data(), lk, cpu_rows.data());
            CHECK(tier.await_fetch(nullptr, err));
            CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
            tier.finish_cpu();
            tier.release_fetch(nullptr);
            tier.settle();
        }
        const std::vector<int32_t> lone = pick_ram_misses(0, 1, pair);
        CHECK(lone.size() == 1);
        if (lone.size() == 1) {
            const int32_t e = lone[0];
            tier.begin_token(1);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(0, &e, 1, lk, err));
            CHECK(!lk.again[0]);
            CHECK(tier.fetch(0, lk) == 1 && lk.fetched[0] && lk.dev[0]);
            CHECK(tier.await_fetch(nullptr, err));
            CHECK(cudaMemcpy(back.data(), lk.dev[0], blob, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(back.data(), data.data() + (size_t) e * blob, blob) == 0);
            tier.release_fetch(nullptr);
            tier.settle();
            CHECK(!tier.locate(0, e).dev);

            tier.begin_token(1);
            core::ExpertTier::Lookup lk2;
            CHECK(tier.lookup(0, &e, 1, lk2, err));
            CHECK(lk2.again[0]);
            CHECK(tier.fetch(0, lk2) == 1 && lk2.fetched[0] && lk2.dev[0]);
            CHECK(tier.await_fetch(nullptr, err));
            tier.release_fetch(nullptr);
            tier.settle();
            const auto admitted = tier.locate(0, e);
            CHECK(admitted.dev && admitted.dev == lk2.dev[0]);
            if (admitted.dev) {
                CHECK(cudaMemcpy(back.data(), admitted.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), data.data() + (size_t) e * blob, blob) == 0);
            }
        }

        // 3) Wide window (T == 4) with all copy slots warmed: cold misses stay in scratch via earns_slot().
        std::vector<int32_t> resident;
        for (int32_t e = 0; e < kExperts; ++e)
            if (tier.locate(0, e).dev) resident.push_back(e);
        CHECK((int) resident.size() == kSlots);
        tier.begin_token(1);
        for (int32_t e : resident) {
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(0, &e, 1, lk, err));
            CHECK(lk.dev[0] != nullptr);
        }
        std::vector<int32_t> used = pair;
        used.insert(used.end(), lone.begin(), lone.end());
        const std::vector<int32_t> wide = pick_ram_misses(0, 2, used);
        CHECK(wide.size() == 2);
        if (wide.size() == 2) {
            const int start[] = {0, 2, 3};
            tier.begin_token(4);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(0, wide.data(), 2, lk, err));
            CHECK(tier.fetch_rows(0, lk, start) >= 1 && lk.fetched[0] && lk.dev[0]);
            CHECK(tier.await_fetch(nullptr, err));
            CHECK(cudaMemcpy(back.data(), lk.dev[0], blob, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(back.data(), data.data() + (size_t) wide[0] * blob, blob) == 0);
            tier.release_fetch(nullptr);
            tier.settle();
            CHECK(!tier.locate(0, wide[0]).dev);
        }
    }
    // Mixed per-expert blob sizes (as in STQ v8 packs): ready pinned RAM hit stages its exact blob size through
    // fetch_scratch while a cold file miss stays on the CPU read path.
    {
        constexpr int kMixQ6K = 14;
        const kernels::NativeExpertLayout l_hi = kernels::native_expert_layout(kMixQ6K, kMixQ6K, kDim, kDim);
        const kernels::NativeExpertLayout l_lo = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
        const std::string mpath = path + ".mix";
        std::vector<uint8_t> mdata;
        std::vector<core::ExpertTierSpec::Layer> mlayers(kLayers);
        Lcg mrng{54321};
        for (int l = 0; l < kLayers; ++l) {
            auto& ly = mlayers[(size_t) l];
            ly.gu_type = kMixQ6K;
            ly.d_type = kMixQ6K;
            ly.offset = mdata.size();
            ly.blob_bytes = l_hi.bytes;
            ly.expert_gu_type.resize(kExperts);
            ly.expert_up_type.resize(kExperts);
            ly.expert_d_type.resize(kExperts);
            ly.expert_offset.resize(kExperts);
            ly.expert_bytes.resize(kExperts);
            uint64_t rel = 0;
            for (int e = 0; e < kExperts; ++e) {
                const bool big = (e & 1) == 0;
                const int ty = big ? kMixQ6K : kQ4K;
                const uint64_t sz = big ? l_hi.bytes : l_lo.bytes;
                ly.expert_gu_type[(size_t) e] = ly.expert_up_type[(size_t) e] = ly.expert_d_type[(size_t) e] = ty;
                ly.expert_offset[(size_t) e] = rel;
                ly.expert_bytes[(size_t) e] = sz;
                const size_t base = mdata.size();
                mdata.resize(base + (size_t) sz);
                for (size_t i = 0; i < (size_t) sz; ++i) mdata[base + i] = (uint8_t) mrng.next();
                rel += sz;
            }
        }
        {
            std::ofstream mf(mpath, std::ios::binary | std::ios::trunc);
            mf.write((const char*) mdata.data(), (std::streamsize) mdata.size());
        }
        const int mfd = platform::open_fd_utf8(mpath);
        CHECK(mfd >= 0);
        if (mfd >= 0) {
            core::ExpertTierSpec spec;
            spec.area = "basalt test";
            spec.name = "test-mix-spill";
            spec.n_layers = kLayers;
            spec.n_expert = kExperts;
            spec.top_k = 3;
            spec.n_embd = kDim;
            spec.n_ff = kDim;
            spec.layers = mlayers;
            spec.path = mpath;
            spec.fd = mfd;
            spec.range = core::FileRange(mpath, 0, mdata.size());
            spec.diag_tier_ram = 16;
            spec.diag_tier_vram = kSlots;
            spec.fetch_scratch = 4;
            spec.fetch_spill_hits = true;
            auto tier_p = std::make_unique<core::ExpertTier>(spec);
            auto& tier = *tier_p;
            core::LoadPlan plan;
            std::string err;
            core::Loader loader;
            if (!tier.open({}, nullptr, plan, err) || !loader.run(plan, err) || !tier.attach(err)) {
                std::fprintf(stderr, "mixed spill test setup: %s\n", err.c_str());
                platform::close_fd(mfd);
                std::remove(mpath.c_str());
                return 1;
            }
            CHECK(tier.spill().experts == kLayers * (kExperts - kSlots - 16));
            std::vector<uint8_t> mback(l_hi.bytes);
            for (int l = 0; l < kLayers; ++l) {
                const int32_t e_ram = kSlots + (l & 1);   // tests both big (even) and small (odd) mixed RAM blobs
                const int32_t ids[] = {0, e_ram, kExperts - 1};
                const int start[] = {0, 1, 2, 4};
                tier.begin_token(l == 0 ? 1 : 2);
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(l, ids, 3, lk, err));
                CHECK(lk.dev[0] && !lk.reading[1] && lk.reading[2]);
                const int n = l == 0 ? tier.fetch(l, lk) : tier.fetch_rows(l, lk, start);
                CHECK(n == 1 && !lk.fetched[0] && lk.fetched[1] && !lk.fetched[2]);
                CHECK(lk.dev[1] && lk.host[2] && !lk.dev[2]);
                const uint64_t r_sz = mlayers[(size_t) l].expert_bytes[(size_t) e_ram];
                const uint64_t r_off = mlayers[(size_t) l].offset + mlayers[(size_t) l].expert_offset[(size_t) e_ram];
                if (n && lk.dev[1]) {
                    CHECK(tier.await_fetch(nullptr, err));
                    CHECK(cudaMemcpy(mback.data(), lk.dev[1], r_sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                    CHECK(std::memcmp(mback.data(), mdata.data() + r_off, r_sz) == 0);
                    tier.release_fetch(nullptr);
                }
                CHECK(tier.await_reads(err));
                const uint64_t f_sz = mlayers[(size_t) l].expert_bytes[(size_t) (kExperts - 1)];
                const uint64_t f_off = mlayers[(size_t) l].offset + mlayers[(size_t) l].expert_offset[(size_t) (kExperts - 1)];
                CHECK(lk.host[2] && std::memcmp(lk.host[2], mdata.data() + f_off, f_sz) == 0);
            }
            tier.settle();
            platform::close_fd(mfd);
        }
        std::remove(mpath.c_str());
    }
    // A spilling layer-split stage with use-based eviction and admit_margin (admit_uses == 0) promotes on repeat
    // misses gated by admit_margin rather than waiting kPromoteUses CPU uses, while preserving admit_margin on
    // post-forget_use() boundary misses (one miss before forget_use + one miss after has looks == 1 < 0 + 2)
    // and leaving single-card spilling tiers (split_stage == false) on kPromoteUses.
    {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test-spill-by-use-split";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 3;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = 16;
        spec.diag_tier_vram = kSlots;
        spec.profile_layers = kLayers * 2;
        spec.profile_layer_lo = 0;
        spec.victim_half_life = 256;
        spec.admit_margin = 2;
        spec.fetch_scratch = 4;
        spec.fetch_spill_hits = true;
        auto tier_p = std::make_unique<core::ExpertTier>(spec);
        auto& tier = *tier_p;
        core::LoadPlan plan;
        std::string err;
        core::Loader loader;
        if (!tier.open({}, nullptr, plan, err) || !loader.run(plan, err) || !tier.attach(err)) {
            std::fprintf(stderr, "spill-by-use test setup: %s\n", err.c_str());
            return 1;
        }
        CHECK(tier.spill().experts == kLayers * (kExperts - kSlots - 16));
        std::vector<int32_t> ram_ids;
        for (int32_t e = kSlots; e < kExperts && ram_ids.size() < 4; ++e)
            if (tier.locate(0, e).pinned) ram_ids.push_back(e);
        if (ram_ids.size() < 4) return 1;
        std::vector<int32_t> residents;
        for (int32_t r = 0; r < kExperts; ++r)
            if (tier.locate(0, r).dev) residents.push_back(r);
        CHECK((int) residents.size() == kSlots);
        // Warm every resident slot to lv == 2: a repeat miss with looks == 2 (< 2 + 2) must not evict them.
        for (int round = 0; round < 2; ++round) {
            for (int32_t r : residents) {
                tier.begin_token(1);
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(0, &r, 1, lk, err));
                CHECK(lk.dev[0]);
            }
        }
        const int32_t warm_pair[] = {ram_ids[0], ram_ids[1]};
        const int start[] = {0, 2, 3};
        for (int use = 0; use < 2; ++use) {
            tier.begin_token(1);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(0, warm_pair, 2, lk, err));
            CHECK(tier.fetch_rows(0, lk, start) == 1 && lk.fetched[0] && !lk.fetched[1]);
            CHECK(tier.await_fetch(nullptr, err));
            tier.release_fetch(nullptr);
            tier.pump(-1, core::ExpertTier::kAllPieces);
            tier.settle();
        }
        CHECK(!tier.locate(0, ram_ids[0]).dev);

        // Boundary case across forget_use(): ram_ids[0] missed immediately before forget_use(), which clears looks_
        // while keeping last_miss_. The first post-reset miss has lk.again == true but looks == 1 (< 0 + 2), so it
        // must stay off VRAM; the second post-reset miss reaches looks == 2 and promotes.
        tier.forget_use();
        for (int use = 0; use < 2; ++use) {
            tier.begin_token(1);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(0, warm_pair, 2, lk, err));
            CHECK(tier.fetch_rows(0, lk, start) == 1 && lk.fetched[0] && !lk.fetched[1]);
            CHECK(tier.await_fetch(nullptr, err));
            tier.release_fetch(nullptr);
            tier.pump(-1, core::ExpertTier::kAllPieces);
            tier.settle();
            if (use == 0) CHECK(!tier.locate(0, ram_ids[0]).dev);
        }
        CHECK(tier.locate(0, ram_ids[0]).dev);

        // Fresh experts after forget_use() stay off VRAM on their first miss and promote on their second miss
        // via both the scratch-fetch path and the CPU promote path.
        const int32_t fetch_pair[] = {ram_ids[2], ram_ids[1]};
        for (int use = 0; use < 2; ++use) {
            tier.begin_token(1);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(0, fetch_pair, 2, lk, err));
            CHECK(tier.fetch_rows(0, lk, start) == 1 && lk.fetched[0] && !lk.fetched[1]);
            CHECK(tier.await_fetch(nullptr, err));
            tier.release_fetch(nullptr);
            tier.pump(-1, core::ExpertTier::kAllPieces);
            tier.settle();
            if (use == 0) CHECK(!tier.locate(0, ram_ids[2]).dev);
        }
        const auto hot_fetch = tier.locate(0, ram_ids[2]);
        CHECK(hot_fetch.dev);
        if (hot_fetch.dev) {
            std::vector<uint8_t> back(blob);
            CHECK(cudaMemcpy(back.data(), hot_fetch.dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(back.data(), data.data() + (size_t) ram_ids[2] * blob, blob) == 0);
        }
        for (int use = 0; use < 2; ++use) {
            tier.begin_token(1);
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(0, &ram_ids[3], 1, lk, err));
            tier.promote(0, lk);
            tier.pump(-1, core::ExpertTier::kAllPieces);
            tier.settle();
            if (use == 0) CHECK(!tier.locate(0, ram_ids[3]).dev);
        }
        CHECK(tier.locate(0, ram_ids[3]).dev);

        // Single-card spilling tier (profile_layers == 0) keeps kPromoteUses even with victim_half_life + admit_margin.
        spec.name = "test-spill-by-use-single";
        spec.profile_layers = 0;
        auto single_p = std::make_unique<core::ExpertTier>(spec);
        auto& single = *single_p;
        core::LoadPlan splan;
        core::Loader sloader;
        if (!single.open({}, nullptr, splan, err) || !sloader.run(splan, err) || !single.attach(err)) {
            std::fprintf(stderr, "spill-by-use single setup: %s\n", err.c_str());
            return 1;
        }
        int32_t se = kSlots;
        while (se < kExperts && !single.locate(0, se).pinned) ++se;
        if (se >= kExperts) return 1;
        for (int use = 0; use < 2; ++use) {
            single.begin_token(1);
            core::ExpertTier::Lookup lk;
            CHECK(single.lookup(0, &se, 1, lk, err));
            single.promote(0, lk);
            single.pump(-1, core::ExpertTier::kAllPieces);
            single.settle();
        }
        CHECK(!single.locate(0, se).dev);
    }
    return 0;
}
