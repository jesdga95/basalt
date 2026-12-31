// tests/core/expert_tier_transfer_cases.inc - failed and refused transfers: a failed landing wait, a fetch refused
// at submission, and a refused second-card exchange piece. Included inside BASALT_TEST_BULK_SYNC_FAILURE in
// expert_tier_grow_test.cpp.
    // Two promotions land in one lookup and the wait for the second fails: neither may be served, then or after a settle.
    {
        auto spec = make_spec(0, false, "test-failed-landing");
        spec.n_layers = 1;
        spec.layers.resize(1);
        spec.diag_tier_vram = kBaseTarget;
        spec.admit_uses = 1;
        core::ExpertTier tier(spec);
        core::LoadPlan plan;
        core::Loader loader;
        const bool open = tier.open({}, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
        CHECK(open);
        if (!open) return 1;
        const int ids[2] = {kExperts - 2, kExperts - 1};
        core::ExpertTier::Lookup lk;
        tier.begin_token();
        CHECK(tier.lookup(0, ids, 2, lk, err) && !lk.dev[0] && !lk.dev[1] && lk.host[0] && lk.host[1]);
        tier.promote(0, lk);
        tier.pump(-1, core::ExpertTier::kAllPieces);
        const auto served = [&] { return tier.residency_table()[(size_t) ids[0]] >= 0 || tier.residency_table()[(size_t) ids[1]] >= 0; };
        CHECK(!served());
        fail_event_sync = 2;
        CHECK(!tier.lookup(0, ids, 2, lk, err));
        CHECK(fail_event_sync == 0 && tier.tier_failed() && !served());
        tier.settle();
        CHECK(!served());
        fail_event_sync = 0;
        err.clear();
    }
    // A fetch whose copy is refused at submission keeps the expert on the CPU, and the slot is never served.
    {
        auto spec = make_spec(0, false, "test-refused-fetch");
        spec.n_layers = 1;
        spec.layers.resize(1);
        spec.diag_tier_vram = kBaseTarget;
        core::ExpertTier tier(spec);
        core::LoadPlan plan;
        core::Loader loader;
        const bool open = tier.open({}, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
        CHECK(open);
        if (!open) return 1;
        const int ids[2] = {kExperts - 2, kExperts - 1};
        core::ExpertTier::Lookup lk;
        tier.begin_token();
        CHECK(tier.lookup(0, ids, 2, lk, err) && !lk.dev[0] && !lk.dev[1] && lk.host[0] && lk.host[1]);
        fail_h2d = 1;
        tier.fetch(0, lk);
        CHECK(fail_h2d == 0 && tier.tier_failed());
        CHECK(!lk.dev[0] && !lk.dev[1] && lk.host[0] && lk.host[1] && !lk.fetched[0] && !lk.fetched[1]);
        const auto served = [&] { return tier.residency_table()[(size_t) ids[0]] >= 0 || tier.residency_table()[(size_t) ids[1]] >= 0; };
        CHECK(!tier.lookup(0, ids, 2, lk, err) && !served());
        tier.settle();
        CHECK(!served());
        fail_h2d = 0;
        err.clear();
    }
    // A second-card exchange piece refused at submission, the slot's bytes out or the incoming expert's in, fails the
    // tier: neither land() nor land_all() publishes any of the moves.
    if (n_dev >= 2) {
        uint64_t free1 = 0, total1 = 0;
        std::string why1;
        CHECK(cudaSetDevice(1) == cudaSuccess);
        const bool mem1_ok = core::device_memory(-1, free1, total1, why1);
        CHECK(cudaSetDevice(0) == cudaSuccess);
        const uint64_t keep1 = (uint64_t) 24 * one_each + (12ull << 20);   // room for some of the homes
        CHECK(mem1_ok && free1 > keep1);
        for (const cudaMemcpyKind kind : {cudaMemcpyDeviceToHost, cudaMemcpyHostToDevice}) {
            if (!mem1_ok || free1 <= keep1) break;
            core::ExpertTierSpec sp = make_spec(0, /*keep_homes=*/false, "test-refused-peer-piece");
            sp.top_k = 6;
            sp.diag_tier_vram = 8;   // at least top_k: each routed expert needs a card copy of its own
            sp.admit_uses = 2;
            sp.share_stride = blob;
            sp.share_max_tokens = 16;
            sp.peer_reserve_mib = (int) ((free1 - keep1) >> 20);
            sp.gpus.mode = program::GpuMode::Peer;
            sp.gpus.cards.resize(2);
            sp.gpus.cards[1].device = 1;
            auto tier_p = std::make_unique<core::ExpertTier>(sp); auto& tier = *tier_p;
            core::LoadPlan plan;
            core::ExpertTier::Reserve res;
            bool ok = tier.open(res, h_rows, plan, err);
            if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
            if (!ok) std::fprintf(stderr, "refused peer piece: %s\n", err.c_str());
            CHECK(ok && tier.peer_homes() > 0);
            if (!ok) break;
            const auto published = [&] {   // the RAM places and every second card's slots
                std::vector<int32_t> v = tier.ram_table();
                for (const auto& p : tier.peers()) v.insert(v.end(), p->residency().begin(), p->residency().end());
                return v;
            };
            // Route only to experts in RAM: the second card's homes go cold, so after kPeerMoveAge lookups a repeat
            // miss takes one of their slots (move_to_peer) instead of a main-card copy.
            std::vector<std::vector<int32_t>> cold(kLayers);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e)
                    if (tier.home_card(l, e) < 0 && !tier.locate(l, e).dev) cold[(size_t) l].push_back(e);
            Lcg r{99};
            bool refused = false;
            for (int t = 0; t < 1000 && !refused; ++t) {
                tier.begin_token(1);
                for (int l = 0; l < kLayers && !refused; ++l) {
                    const std::vector<int32_t>& c = cold[(size_t) l];
                    CHECK(c.size() >= 6);
                    if (c.size() < 6) break;
                    int32_t ids[6];
                    for (int n = 0; n < 6;) {
                        const int32_t e = c[r.next() % c.size()];
                        if (std::find(ids, ids + n, e) == ids + n) ids[n++] = e;
                    }
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(l, ids, 6, lk, err));
                    tier.promote(l, lk);
                    tier.mark_gap(nullptr);
                    const std::vector<int32_t> before = published();
                    fail_peer_kind = kind;
                    fail_peer = 1;   // only issue_peer() copies to or from GPU 1 inside pump()
                    tier.pump(l, 3);
                    refused = fail_peer == 0;
                    fail_peer = 0;
                    if (!refused) continue;
                    CHECK(tier.tier_failed());
                    CHECK(published() == before);   // land(l) published nothing
                    tier.settle();
                    CHECK(published() == before);   // nor did land_all()
                }
            }
            CHECK(refused);   // a second-card exchange piece was issued and refused
            std::printf("expert_tier_grow_test: refused second-card %s piece %s\n",
                        kind == cudaMemcpyDeviceToHost ? "slot out" : "slot in", refused ? "seen" : "never issued");
            err.clear();
        }
    }
