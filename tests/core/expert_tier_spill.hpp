// Mixed card, RAM and file lookup coverage using the synthetic pack in expert_tier_test.cpp.
#pragma once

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
    return 0;
}
