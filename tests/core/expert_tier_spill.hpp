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
    return 0;
}
