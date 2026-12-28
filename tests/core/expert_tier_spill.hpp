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
            // Spill hits stream through scratch without evicting permanent slots on cold misses, and still graduate
            // into permanent VRAM slots after kPromoteUses hits under the adaptive PCIe/CPU split.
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
    return 0;
}
