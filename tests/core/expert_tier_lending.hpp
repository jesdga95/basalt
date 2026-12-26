// Reserve lending and refill using the synthetic pack in expert_tier_grow_test.cpp.
#pragma once

static void check_lending(const auto& make_spec, const auto& open_with_ext, float* h_rows,
                          const std::vector<uint8_t>& data, uint64_t blob, uint64_t one_each) {
    std::string err;
    // Permanent homes stay in place when prompt work borrows the temporary copies.
    {
        auto spec = make_spec(0, /*keep_homes=*/true, "lend-homes-ext");
        auto tier_p = std::make_unique<core::ExpertTier>(spec); auto& tier = *tier_p;
        CHECK(cudaSetDevice(0) == cudaSuccess);
        uint64_t free_b = 0, total_b = 0; std::string why;
        CHECK(core::device_memory(-1, free_b, total_b, why));
        const uint64_t base_room = (uint64_t) kBaseTarget * one_each + one_each / 2;
        CHECK(free_b > base_room);
        if (free_b <= base_room) return;
        const uint64_t base_cap = (uint64_t) 8 * one_each;
        core::ExpertTier::Reserve res;
        res.homes = free_b - base_room;
        res.beside_homes = free_b > base_cap ? free_b - base_cap : 0;
        res.lendable_prompt_room = res.beside_homes;
        res.modules = 0;
        core::LoadPlan plan;
        bool ok = tier.open(res, h_rows, plan, err);
        if (ok) { core::Loader ld; ok = ld.run(plan, err) && tier.attach(err); }
        CHECK(ok);
        if (ok) {
            const int64_t full_slots = tier.slots();
            const int64_t home_slots = (int64_t) kLayers * tier.main_card_homes();
            const uint64_t beside = tier.ext_bytes();
            CHECK(tier.main_card_homes() > 0 && !tier.partial_lend() && full_slots == kLayers * kTotalTarget);
            CHECK(home_slots > 0 && full_slots > home_slots && beside > 0);
            // miss > beside must return false and drop nothing.
            CHECK(!tier.lend_bytes(beside + 1) && tier.slots() == full_slots && tier.ext_bytes() == beside);
            int n_kept = 0;
            CHECK(verify_all_resident(tier, 0, data, blob, n_kept) && n_kept == full_slots);
            // miss == beside must succeed, drop only ext_, and leave permanent homes intact.
            CHECK(tier.lend_bytes(beside) && tier.ext_bytes() == 0 && tier.slots() == home_slots);
            int n_homes = 0;
            CHECK(verify_all_resident(tier, 0, data, blob, n_homes) && n_homes == home_slots);
            // With ext_ already empty, another lend_bytes must return false without touching homes.
            CHECK(!tier.lend_bytes(1) && tier.slots() == home_slots);
            // Tighter VRAM: grow_start() clamps to what fits and closed_wanted() reports the missing portion.
            uint64_t free_after_lend = 0, total_after_lend = 0;
            CHECK(core::device_memory(-1, free_after_lend, total_after_lend, why));
            // As in case 2b, simulate pressure without allocating the rest of the card.
            const uint64_t half_room = beside / 2;
            if (free_after_lend > half_room + (1ull << 20)) {
                tier.set_free_floor((int64_t) ((free_after_lend - half_room) >> 20));
                tier.grow_start();
                CHECK(tier.grow_finish());
                CHECK(tier.slots() > home_slots && tier.slots() < full_slots);
                CHECK(tier.ext_bytes() > 0 && tier.ext_bytes() < beside);
                CHECK(tier.closed_wanted(0) > tier.free_floor());
                tier.set_free_floor(-1);
                // An existing partial extension excludes async refill. The first lookup
                // after synchronous growth must see the replacement arena's bytes.
                CHECK(!tier.can_grow_async());
                tier.grow();
                CHECK(!tier.ext_grow_in_flight() && tier.slots() == full_slots);
                tier.begin_token(1);
                core::ExpertTier::Lookup lookup;
                int32_t ids[] = {0, kBaseTarget};
                for (int l = 0; l < kLayers; ++l) {
                    CHECK(tier.lookup(l, ids, 2, lookup, err));
                    CHECK(lookup.dev[0] && lookup.dev[0] == tier.locate(l, ids[0]).dev);
                    CHECK(lookup.dev[1] && lookup.dev[1] == tier.locate(l, ids[1]).dev);
                }
                int n_sync = 0;
                CHECK(verify_all_resident(tier, 0, data, blob, n_sync) && n_sync == full_slots);
            }
            // Restoring with full VRAM brings all ext_ slots back cleanly.
            tier.shrink(); tier.grow_start();
            CHECK(tier.grow_finish() && tier.slots() == full_slots);
            int n_restored = 0;
            CHECK(verify_all_resident(tier, 0, data, blob, n_restored) && n_restored == full_slots);
            // Successful exclusive-mode lend() drops ext_ and keeps homes.
            uint64_t free_full = 0, total_full = 0;
            CHECK(core::device_memory(-1, free_full, total_full, why));
            const uint64_t lend_want = (free_full > tier.free_floor() ? free_full - tier.free_floor() : 0) + beside;
            CHECK(tier.lend(lend_want) && tier.ext_bytes() == 0 && tier.slots() == home_slots);
            int n_after_lend = 0;
            CHECK(verify_all_resident(tier, 0, data, blob, n_after_lend) && n_after_lend == home_slots);
            // Async refill path: queues ext_ on copy_stream_, stays safe across poll_bulk()/settle().
            CHECK(tier.can_grow_async() && !tier.ext_grow_in_flight());
            tier.grow_async();
            while (tier.ext_grow_in_flight()) {
                CHECK(!tier.all_on_main());
                (void) tier.poll_bulk();
            }
            CHECK(!tier.ext_grow_in_flight() && tier.slots() == full_slots);
            int n_async = 0;
            CHECK(verify_all_resident(tier, 0, data, blob, n_async) && n_async == full_slots);
            // Async refill followed immediately by shrink() must drain copy_stream_ cleanly.
            tier.shrink();
            CHECK(tier.can_grow_async());
            tier.grow_async();
            tier.shrink();
            CHECK(!tier.ext_grow_in_flight() && tier.ext_bytes() == 0 && tier.slots() == home_slots);
        }
    }
    // A non-segmented copy tier rejects lending without dropping its extension.
    {
        auto spec = make_spec(0, /*keep_homes=*/false, "lend-copy-nonseg");
        auto tier_p = std::make_unique<core::ExpertTier>(spec); auto& tier = *tier_p;
        const bool opened = open_with_ext(tier, 0, /*keep_homes=*/false);
        CHECK(opened);
        if (!opened) return;
        const int64_t full_slots = tier.slots();
        const uint64_t beside = tier.ext_bytes();
        CHECK(tier.main_card_homes() == 0 && !tier.partial_lend() && !tier.can_grow_async() && beside > 0);
        CHECK(!tier.lend_bytes(1) && !tier.lend_bytes(beside) && !tier.lend_bytes(beside + 1));
        CHECK(tier.slots() == full_slots && tier.ext_bytes() == beside);
        uint64_t free_b = 0, total_b = 0; std::string why;
        CHECK(core::device_memory(-1, free_b, total_b, why));
        const uint64_t want = (free_b > tier.free_floor() ? free_b - tier.free_floor() : 0) + 1;
        CHECK(!tier.lend(want) && tier.slots() == full_slots && tier.ext_bytes() == beside);
        int n_res = 0;
        CHECK(verify_all_resident(tier, 0, data, blob, n_res) && n_res == full_slots);
    }
}
