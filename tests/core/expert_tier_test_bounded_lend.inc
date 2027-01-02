static void check_bounded_lend(const std::string& path, int fd, const std::vector<uint8_t>& data, uint64_t blob) {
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
            CHECK(bytes_right() && check_retry_lend(tier, spec.lend_segment));
        }
        cudaFreeHost(h_rows);
    }
}
