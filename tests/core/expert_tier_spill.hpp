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
