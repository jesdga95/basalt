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
    // Speculative 1-layer-ahead prefetch: zero-overhead when file_frac == 0, Ready hit, in-flight promotion without
    // duplicate read, stale-layer cancellation, and safe teardown.
    {
        // 1. file_frac == 0 (all experts in VRAM + RAM): has_file_experts() is false and prefetch_ahead is a no-op.
        core::ExpertTierSpec full_spec;
        full_spec.area = "basalt test";
        full_spec.name = "test";
        full_spec.n_layers = kLayers;
        full_spec.n_expert = kExperts;
        full_spec.top_k = 2;
        full_spec.n_embd = kDim;
        full_spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l)
            full_spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        full_spec.path = path;
        full_spec.fd = fd;
        full_spec.range = core::FileRange(path, 0, data.size());
        full_spec.diag_tier_ram = kExperts;
        full_spec.diag_tier_vram = kSlots;
        auto full_p = std::make_unique<core::ExpertTier>(full_spec);
        core::LoadPlan plan;
        std::string err;
        core::Loader loader;
        CHECK(full_p->open({}, nullptr, plan, err) && loader.run(plan, err) && full_p->attach(err));
        CHECK(!full_p->has_file_reads());
        CHECK(!full_p->has_file_experts(0));
        const int32_t dummy_ids[] = {kSlots, kSlots + 1};
        CHECK(full_p->prefetch_ahead(1, dummy_ids, 1, 2, err));
        CHECK(full_p->ahead_issued() == 0);
    }
    {
        // 2. file_frac > 0: prefetch hit, in-flight promotion, zero-eviction on miss, rank auto-pruning, and teardown.
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 3;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l)
            spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = 16;
        spec.diag_tier_vram = kSlots;
        auto tier_p = std::make_unique<core::ExpertTier>(spec);
        auto& tier = *tier_p;
        core::LoadPlan plan;
        std::string err;
        core::Loader loader;
        CHECK(tier.open({}, nullptr, plan, err) && loader.run(plan, err) && tier.attach(err));
        CHECK(tier.has_file_reads() && tier.has_file_experts(1));

        // 2a. Prefetch layer 1 disk expert and let it land before lookup -> instant hit, accurately counted in file_lookups().
        const int32_t e_ready = kExperts - 1;
        const int64_t files_before = tier.file_lookups();
        CHECK(tier.prefetch_ahead(1, &e_ready, 1, 1, err));
        CHECK(tier.ahead_issued() == 1);
        for (int spin = 0; spin < 200; ++spin) std::this_thread::yield();
        tier.begin_token(1);
        core::ExpertTier::Lookup lk;
        CHECK(tier.lookup(1, &e_ready, 1, lk, err));
        CHECK(tier.ahead_hits() + tier.ahead_inflight_hits() == 1);
        CHECK(tier.file_lookups() == files_before + 1);
        CHECK(tier.await_reads(err));
        CHECK(lk.host[0] && std::memcmp(lk.host[0], data.data() + ((size_t) 1 * kExperts + e_ready) * blob, blob) == 0);

        // 2a-dup. Duplicate expert id in lookup matches a single prefetched blob cleanly without double-issuing.
        const int32_t e_dup = kExperts - 10;
        CHECK(tier.prefetch_ahead(1, &e_dup, 1, 1, err));
        tier.begin_token(1);
        const int32_t dup_ids[] = {e_dup, e_dup};
        CHECK(tier.lookup(1, dup_ids, 2, lk, err));
        CHECK(tier.await_reads(err));
        CHECK(lk.host[0] && lk.host[1] &&
              std::memcmp(lk.host[0], data.data() + ((size_t) 1 * kExperts + e_dup) * blob, blob) == 0 &&
              std::memcmp(lk.host[1], data.data() + ((size_t) 1 * kExperts + e_dup) * blob, blob) == 0);

        // 2b. Immediate lookup after prefetch_ahead with 1 matched + 1 unmatched -> promoted or hit, unmatched canceled.
        const int32_t pair_ahead[] = {kExperts - 2, kExperts - 3};
        const int64_t hits_2b = tier.ahead_hits() + tier.ahead_inflight_hits();
        CHECK(tier.prefetch_ahead(1, pair_ahead, 1, 2, err));
        tier.begin_token(1);
        const int32_t want_one = kExperts - 2;
        CHECK(tier.lookup(1, &want_one, 1, lk, err));
        CHECK(tier.ahead_hits() + tier.ahead_inflight_hits() == hits_2b + 1);
        CHECK(tier.await_reads(err));
        CHECK(lk.host[0] && std::memcmp(lk.host[0], data.data() + ((size_t) 1 * kExperts + want_one) * blob, blob) == 0);

        // 2c. Zero speculative RAM eviction: a mispredicted prefetch never evicts resident RAM experts.
        int pinned_before = 0;
        for (int e = 0; e < kExperts; ++e)
            if (tier.locate(2, e).pinned) ++pinned_before;
        const int32_t miss_ahead[] = {kExperts - 1, kExperts - 2, kExperts - 3, kExperts - 4};
        CHECK(tier.prefetch_ahead(2, miss_ahead, 1, 4, err));
        tier.begin_token(1);
        const int32_t l2_hit = 0;
        CHECK(tier.lookup(2, &l2_hit, 1, lk, err));
        CHECK(tier.await_reads(err));
        int pinned_after = 0;
        for (int e = 0; e < kExperts; ++e)
            if (tier.locate(2, e).pinned) ++pinned_after;
        CHECK(pinned_after == pinned_before);

        // 2d. Stale cancellation: prefetch layer 2, then lookup layer 1 -> layer 2 prefetch cleanly canceled.
        const int32_t e_stale = kExperts - 4;
        CHECK(tier.prefetch_ahead(2, &e_stale, 1, 1, err));
        tier.begin_token(1);
        const int32_t l1_hit = 0;
        CHECK(tier.lookup(1, &l1_hit, 1, lk, err));
        CHECK(lk.dev[0] != nullptr);
        tier.settle();

        // 2e. Rank-major ordering across multi-token windows (T=2, k_ahead=2): rank 0 of both tokens issued & matched.
        const int32_t win_ahead[] = {kExperts - 6, kExperts - 7, kExperts - 8, kExperts - 9};
        const int64_t hits_before = tier.ahead_hits() + tier.ahead_inflight_hits();
        CHECK(tier.prefetch_ahead(2, win_ahead, 2, 2, err));
        tier.begin_token(2);
        const int32_t want_r0[] = {kExperts - 6, kExperts - 8};
        CHECK(tier.lookup(2, want_r0, 2, lk, err));
        CHECK(tier.ahead_hits() + tier.ahead_inflight_hits() == hits_before + 2);
        CHECK(tier.await_reads(err));
        CHECK(lk.host[0] && std::memcmp(lk.host[0], data.data() + ((size_t) 2 * kExperts + want_r0[0]) * blob, blob) == 0);
        CHECK(lk.host[1] && std::memcmp(lk.host[1], data.data() + ((size_t) 2 * kExperts + want_r0[1]) * blob, blob) == 0);

        // 2f. forget_use() drains any active prefetch cleanly, and destructor drains an active prefetch without race/crash.
        const int32_t e_forget = kExperts - 11;
        CHECK(tier.prefetch_ahead(2, &e_forget, 1, 1, err));
        tier.forget_use();
        const int32_t e_dtor = kExperts - 5;
        CHECK(tier.prefetch_ahead(2, &e_dtor, 1, 1, err));
    }
    {
        // 3. Deferred alloc_ram_slot(e) for matched Pending prefetches: preserves clean victim order, avoids evicting
        //    victims before landing, and commits to RAM on finish_reads() (via await_reads()).
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test-ahead-defer-ram";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 3;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l)
            spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = 16;
        spec.diag_tier_vram = kSlots;
        auto tier_p = std::make_unique<core::ExpertTier>(spec);
        auto& tier = *tier_p;
        core::LoadPlan plan;
        std::string err;
        core::Loader loader;
        CHECK(tier.open({}, nullptr, plan, err) && loader.run(plan, err) && tier.attach(err));

        std::vector<int32_t> ram_experts, disk_experts;
        for (int32_t e = 0; e < kExperts; ++e) {
            const auto loc = tier.locate(0, e);
            if (!loc.dev && loc.pinned) ram_experts.push_back(e);
            else if (!loc.dev && !loc.pinned) disk_experts.push_back(e);
        }
        CHECK(ram_experts.size() == 16 && disk_experts.size() >= 10);
        if (ram_experts.size() == 16 && disk_experts.size() >= 10) {
            const int32_t cold_1 = ram_experts[0];
            const int32_t cold_2 = ram_experts[1];
            core::ExpertTier::Lookup lk;
            // Establish strict recency/use order: cold_1 (0 uses) < cold_2 (1 use) < ram_experts[2..15] (2 uses).
            tier.begin_token(1);
            CHECK(tier.lookup(0, &cold_2, 1, lk, err));
            for (int rep = 0; rep < 2; ++rep) {
                for (size_t i = 2; i < ram_experts.size(); ++i) {
                    tier.begin_token(1);
                    CHECK(tier.lookup(0, &ram_experts[i], 1, lk, err));
                }
            }
            const int32_t e_def = disk_experts[7];
            const int32_t e_demand = disk_experts[8];
            const int64_t hits_before = tier.ahead_hits() + tier.ahead_inflight_hits();
            const int64_t inflight_before = tier.ahead_inflight_hits();
            CHECK(tier.prefetch_ahead(0, disk_experts.data(), 1, 8, err));
            tier.begin_token(1);
            const int32_t want[] = {e_def, e_demand};
            CHECK(tier.lookup(0, want, 2, lk, err));
            CHECK(tier.ahead_hits() + tier.ahead_inflight_hits() == hits_before + 1);
            if (tier.ahead_inflight_hits() > inflight_before) {
                // Pending match deferred RAM slot allocation until finish_reads(): e_def is not pinned yet,
                // cold_2 is not evicted yet, and all 14 hot RAM experts remain pinned.
                CHECK(lk.reading[0] && !tier.locate(0, e_def).pinned);
                CHECK(tier.locate(0, cold_2).pinned);
                for (size_t i = 2; i < ram_experts.size(); ++i) CHECK(tier.locate(0, ram_experts[i]).pinned);
            }
            CHECK(tier.await_reads(err));
            CHECK(tier.locate(0, e_def).pinned && tier.locate(0, e_demand).pinned);
            CHECK(tier.ram_blob(0, e_def) &&
                  std::memcmp(tier.ram_blob(0, e_def), data.data() + (size_t) e_def * blob, blob) == 0);
            CHECK(tier.ram_blob(0, e_demand) &&
                  std::memcmp(tier.ram_blob(0, e_demand), data.data() + (size_t) e_demand * blob, blob) == 0);
            CHECK(!tier.locate(0, cold_1).pinned && !tier.locate(0, cold_2).pinned);
            for (size_t i = 2; i < ram_experts.size(); ++i) CHECK(tier.locate(0, ram_experts[i]).pinned);
        }
    }
    {
        // 4. Per-tier EWMA precision circuit-breaker: throttles after >= 16 low-precision batches (< 0.50),
        //    probes once every 16 tokens, recovers when precision >= 0.55, and is bypassed when
        //    diag_tier_frozen == true or reproducible == true.
        auto make_cb_spec = [&](bool frozen, bool reproducible) {
            core::ExpertTierSpec spec;
            spec.area = "basalt test";
            spec.name = "test-ahead-cb";
            spec.n_layers = kLayers;
            spec.n_expert = kExperts;
            spec.top_k = 2;
            spec.n_embd = kDim;
            spec.n_ff = kDim;
            for (int l = 0; l < kLayers; ++l)
                spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
            spec.path = path;
            spec.fd = fd;
            spec.range = core::FileRange(path, 0, data.size());
            spec.diag_tier_ram = 16;
            spec.diag_tier_vram = kSlots;
            spec.diag_tier_frozen = frozen;
            spec.reproducible = reproducible;
            return spec;
        };
        auto pick_disk = [](const core::ExpertTier& tier, int layer) -> int32_t {
            for (int32_t e = kExperts - 1; e >= 0; --e) {
                const auto loc = tier.locate(layer, e);
                if (!loc.dev && !loc.pinned) return e;
            }
            return -1;
        };

        // 4a. Adaptive tier: trip, throttle, periodic 1-in-16 probe, and recover.
        {
            auto tier_p = std::make_unique<core::ExpertTier>(make_cb_spec(/*frozen=*/false, /*reproducible=*/false));
            auto& tier = *tier_p;
            core::LoadPlan plan;
            std::string err;
            core::Loader loader;
            CHECK(tier.open({}, nullptr, plan, err) && loader.run(plan, err) && tier.attach(err));

            const int32_t e_card = 0;
            core::ExpertTier::Lookup lk;
            for (int i = 0; i < 16; ++i) {
                const int32_t e_disk = pick_disk(tier, 1);
                CHECK(e_disk >= 0);
                tier.begin_token(1);
                CHECK(tier.prefetch_ahead(1, &e_disk, 1, 1, err));
                CHECK(tier.lookup(1, &e_card, 1, lk, err));
                CHECK(tier.await_reads(err));
            }
            CHECK(tier.ahead_issued() == 16 && tier.ahead_throttled() == 0);

            // 13 high-precision probes (1 per 16 tokens) raise EWMA from 0.0 to 1 - (15/16)^13 (~0.568 >= 0.55).
            for (int probe = 0; probe < 13; ++probe) {
                const int n_skips = probe == 0 ? 15 : 16;
                const int64_t issued_before = tier.ahead_issued();
                const int64_t throttled_before = tier.ahead_throttled();
                const int32_t e_skip = pick_disk(tier, 1);
                CHECK(e_skip >= 0);
                for (int skip = 0; skip < n_skips; ++skip) {
                    tier.begin_token(1);
                    CHECK(tier.prefetch_ahead(1, &e_skip, 1, 1, err));
                }
                CHECK(tier.ahead_throttled() == throttled_before + n_skips);
                CHECK(tier.ahead_issued() == issued_before);

                // Periodic probe token fires and matches (precision == 1.0).
                const int32_t e_probe = pick_disk(tier, 1);
                CHECK(e_probe >= 0);
                tier.begin_token(1);
                CHECK(tier.prefetch_ahead(1, &e_probe, 1, 1, err));
                CHECK(tier.ahead_issued() == issued_before + 1);
                CHECK(tier.ahead_throttled() == throttled_before + n_skips);
                CHECK(tier.lookup(1, &e_probe, 1, lk, err));
                CHECK(tier.await_reads(err));
            }
            // Recovered: the immediately following token is no longer throttled.
            const int64_t issued_rec = tier.ahead_issued();
            const int64_t throttled_rec = tier.ahead_throttled();
            const int32_t e_after = pick_disk(tier, 1);
            CHECK(e_after >= 0);
            tier.begin_token(1);
            CHECK(tier.prefetch_ahead(1, &e_after, 1, 1, err));
            CHECK(tier.ahead_issued() == issued_rec + 1);
            CHECK(tier.ahead_throttled() == throttled_rec);
            CHECK(tier.lookup(1, &e_after, 1, lk, err));
            CHECK(tier.await_reads(err));
        }

        // 4b. Bypass when diag_tier_frozen == true OR reproducible == true.
        for (int bypass_mode : {0, 1}) {
            auto tier_p = std::make_unique<core::ExpertTier>(
                make_cb_spec(/*frozen=*/bypass_mode == 0, /*reproducible=*/bypass_mode == 1));
            auto& tier = *tier_p;
            core::LoadPlan plan;
            std::string err;
            core::Loader loader;
            CHECK(tier.open({}, nullptr, plan, err) && loader.run(plan, err) && tier.attach(err));

            const int32_t e_card = 0;
            core::ExpertTier::Lookup lk;
            for (int i = 0; i < 20; ++i) {
                const int32_t e_disk = pick_disk(tier, 1);
                CHECK(e_disk >= 0);
                tier.begin_token(1);
                CHECK(tier.prefetch_ahead(1, &e_disk, 1, 1, err));
                CHECK(tier.lookup(1, &e_card, 1, lk, err));
                CHECK(tier.await_reads(err));
            }
            CHECK(tier.ahead_throttled() == 0);
            CHECK(tier.ahead_issued() == 20);
        }
    }
    return 0;
}
