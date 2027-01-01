// tests/core/expert_tier_late_cases.inc - lab: copies that land late (LAB_LAZY with LAB_POOL, LAB_NO_HOMES and LAB_PLAN):
// what the card is told of them. After a refused copy or a failed query no copy lands any more, the experts whose slots
// were claimed still leave the card's table, and the next lookup ends with the tier's error. Included in
// expert_tier_grow_test.cpp, run as expert_tier_late_landing_test.
    {
        constexpr int kRam = 30;   // the other experts are on the file only, so the RAM places are pooled
        cudaStream_t st = nullptr;
        CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
        enum class Late { lands, refused, query_in_lookup, query_in_publish };
        for (const Late how : {Late::lands, Late::refused, Late::query_in_lookup, Late::query_in_publish}) {
            auto spec = make_spec(0, false, "test-late-landing");
            spec.n_layers = 1;
            spec.layers.resize(1);
            spec.diag_tier_ram = kRam;
            spec.diag_tier_vram = kBaseTarget;
            spec.admit_uses = 1;
            spec.route_tail_skip = 1;
            auto tier_p = std::make_unique<core::ExpertTier>(spec), other = std::make_unique<core::ExpertTier>(spec);
            auto& tier = *tier_p;
            core::LoadPlan plan;
            core::Loader loader;
            err.clear();
            // two stages, as a split has them: only there the card's places are all copies (LAB_NO_HOMES)
            const bool open = core::ExpertTier::open_split({{&tier, {}, h_rows, 0}, {other.get(), {}, h_rows, 0}}, plan, err) &&
                              loader.run(plan, err) && tier.attach(err) && other->attach(err);
            if (!open) std::fprintf(stderr, "late landing: %s\n", err.c_str());
            CHECK(open && tier.card_addrs(0) != nullptr);
            if (!open || tier.card_addrs(0) == nullptr) break;
            const auto told = [&] {   // the experts' addresses as the card has them
                std::vector<unsigned long long> v(kExperts, ~0ull);
                tier.publish_held(st);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess);
                CHECK(cudaMemcpy(v.data(), tier.card_addrs(0), v.size() * 8, cudaMemcpyDeviceToHost) == cudaSuccess);
                return v;
            };
            const auto served = [&](int e) { return tier.residency_table()[(size_t) e] >= 0; };
            const std::vector<unsigned long long> before = told();
            int ids[2] = {-1, -1}, n = 0, held = 0;
            for (int e = 0; e < kExperts; ++e) {
                held += before[(size_t) e] != 0;
                CHECK((before[(size_t) e] != 0) == served(e));
                if (n < 2 && !served(e) && tier.pinned_blob(0, e) != nullptr) ids[n++] = e;
            }
            CHECK(held > 0 && n == 2);
            if (held == 0 || n < 2) break;
            core::ExpertTier::Lookup lk;
            tier.begin_token();
            CHECK(tier.lookup(0, ids, 2, lk, err) && !lk.dev[0] && !lk.dev[1] && lk.host[0] && lk.host[1]);
            tier.promote(0, lk);
            if (how == Late::refused) fail_h2d = 2;   // the first expert's copy goes out, the second one's is refused
            tier.pump(-1, core::ExpertTier::kAllPieces);
            CHECK(fail_h2d == 0 && tier.tier_failed() == (how == Late::refused));
            fail_h2d = 0;
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            CHECK(!served(ids[0]) && !served(ids[1]));   // there, but nobody has asked yet
            std::vector<int> left;   // the experts whose slots were claimed
            for (int e = 0; e < kExperts; ++e)
                if (before[(size_t) e] != 0 && !served(e)) left.push_back(e);
            CHECK(!left.empty());
            if (how == Late::query_in_lookup) {   // the second copy's query fails: the first one does not land either
                fail_event_query = 2;
                CHECK(!tier.lookup(0, ids, 2, lk, err));
                CHECK(fail_event_query == 0 && tier.tier_failed());
            } else if (how == Late::query_in_publish) {
                fail_event_query = 2;
            }
            const std::vector<unsigned long long> after = told();
            CHECK(fail_event_query == 0);
            fail_event_query = 0;
            for (const int e : left) CHECK(after[(size_t) e] == 0);   // told in every case: the slot may hold other bytes by now
            for (int e = 0; e < kExperts; ++e)
                if (served(e) && before[(size_t) e] != 0) CHECK(after[(size_t) e] == before[(size_t) e]);
            const bool lands = how == Late::lands;
            for (const int e : ids) CHECK((after[(size_t) e] != 0) == lands && served(e) == lands);
            CHECK(tier.tier_failed() == !lands);
            err.clear();
            CHECK(tier.lookup(0, ids, 2, lk, err) == lands);   // the next layer or window ends with the tier's error
            CHECK(err.empty() == lands && (lands || err.find("could not be restored safely") != std::string::npos));
            tier.settle();
            const std::vector<unsigned long long> last = told();
            for (const int e : ids) CHECK((last[(size_t) e] != 0) == lands && served(e) == lands);
        }
        CHECK(cudaStreamDestroy(st) == cudaSuccess);
        err.clear();
    }
