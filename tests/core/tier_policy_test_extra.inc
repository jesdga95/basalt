// tests/core/tier_policy_test_extra.inc - trailing test blocks of tier_policy_test.cpp.

    // the estimate is the load's count: both sums equal the experts the card's slots take past the RAM head
    {
        const int base[] = {285, 285, 285, 255, 273, 261, 202, 196, 219, 166, 178, 166, 184, 172, 202,
                            148, 196, 160, 214, 202, 190, 148, 160, 160, 166, 166, 196, 214, 383};
        const Homes h = plan_homes(512, 0, 406, 106, 208);
        int total = 0, check = 0;
        for (int b : base) {
            total += lead_dup_in_layer(b, h.ram, h.peer, 208);
            check += std::max(0, std::min(b, 208) - h.ram);
        }
        CHECK(total == check);
        // layers differ, so a uniform count (every layer at the widest) is not the load's count
        CHECK(total < (int) (sizeof(base) / sizeof(base[0])) * 102);
        // a layer with fewer slots than the head adds nothing
        CHECK(lead_dup_in_layer(100, h.ram, h.peer, 208) + lead_dup_in_layer(285, h.ram, h.peer, 208) == 102);
    }
    // the free RAM bounds the duplicate: the most places whose bytes fit, from the head up to what is wanted
    {
        const int base[] = {285, 255, 202, 166, 383};
        const auto bytes_for = [&](int places) {
            uint64_t sum = 0;
            for (int b : base) sum += (uint64_t) lead_dup_in_layer(b, 106, 406, places) * 3342336ull;
            return sum;
        };
        CHECK(lead_places_fit(106, 208, 0, bytes_for) == 106);                         // no room: none
        CHECK(lead_places_fit(106, 208, ~0ull, bytes_for) == 208);                     // room to spare: all wanted
        CHECK(lead_places_fit(106, 208, bytes_for(150), bytes_for) == 150);            // exactly 150 places
        CHECK(lead_places_fit(106, 208, bytes_for(150) - 1, bytes_for) == 149);        // a byte short: one fewer
        CHECK(lead_places_fit(106, 208, bytes_for(208) + 1, bytes_for) == 208);
        CHECK(lead_places_fit(106, 106, ~0ull, bytes_for) == 106);                     // nothing wanted past the head
        CHECK(lead_places_fit(106, 50, ~0ull, bytes_for) == 106);                      // never below the head
    }
    // the seed and the restore stamp with the hottest newest, so a lend keeps the hottest and a take-back returns them first
    {
        const uint64_t top = 1000;
        std::vector<uint64_t> st;
        for (int64_t put = 0; put < 208; ++put) st.push_back(seed_stamp(top, put));
        CHECK(st.front() == top && st.back() == top - 207);
        for (size_t i = 1; i < st.size(); ++i) CHECK(st[i] < st[i - 1]);
        std::vector<int> order(st.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = (int) i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return st[(size_t) a] > st[(size_t) b]; });
        for (size_t i = 0; i < order.size(); ++i) CHECK(order[i] == (int) i);   // newest first is rank order
        CHECK(seed_stamp(3, 5) >= 1);   // never 0, which bulk_place reads as no stamp
    }
    // prompt-share tuning budget preserves per-card asymmetric reserves before growing above base_peer
    {
        constexpr uint64_t MiB = 1ull << 20;
        const uint64_t base_peer = 400 * MiB, acc_keep = 400 * MiB;
        // Two peers with identical 2,600 MiB free VRAM and asymmetric reserves {450 MiB, 2,600 MiB}:
        // peer 0 can grow above base_peer while leaving 450 + 400 MiB free; peer 1 is capped at base_peer.
        const uint64_t b0 = peer_share_tune_budget(2600 * MiB, base_peer, 450 * MiB, acc_keep, 0);
        const uint64_t b1 = peer_share_tune_budget(2600 * MiB, base_peer, 2600 * MiB, acc_keep, 0);
        CHECK(b0 == 2150 * MiB);
        CHECK(b1 == base_peer);
        // When post-pin free VRAM is already below the pre-pin reserve, candidates <= base_peer still fit (freeing VRAM)
        // while keeping acc_keep intact, and growth above base_peer stays blocked.
        const uint64_t b_tight = peer_share_tune_budget(359 * MiB, 404 * MiB, 600 * MiB, acc_keep, 0);
        CHECK(b_tight == 363 * MiB && b_tight < 404 * MiB);
        // Prefill keep adds to both acc_keep and grow_keep without double counting.
        const uint64_t b_pf = peer_share_tune_budget(2600 * MiB, base_peer, 450 * MiB, acc_keep, 200 * MiB);
        CHECK(b_pf == 1950 * MiB);
        // Extreme shortage yields 0.
        CHECK(peer_share_tune_budget(100 * MiB, 200 * MiB, 600 * MiB, acc_keep, 0) == 0);
    }
    // landed file reads: all to the card beside a running CPU batch, else about two thirds; a lone one can stay on the CPU
    for (int nc = 0; nc <= 6; ++nc) {
        const int idle[] = {0, 1, 1, 2, 3, 3, 4};
        CHECK(ssd_gpu_want(nc, nc, false, false) == idle[nc]);
        CHECK(ssd_gpu_want(nc, nc, true, false) == nc && ssd_gpu_want(nc, nc, true, true) == nc);
        CHECK(ssd_gpu_want(nc, nc, false, true) == std::max(nc - 1, 0));
        CHECK(ssd_gpu_want(nc, 0, false, false) == 0 && ssd_gpu_want(nc, 0, true, false) == 0);
    }
    CHECK(ssd_gpu_want(6, 2, false, false) == 2 && ssd_gpu_want(6, 3, true, false) == 3);   // never past the eligible
    CHECK(ssd_gpu_want(4, 1, false, true) == 1);
    // a lone landed read: by size until the bus share is measured, then to the side that finishes an expert first
    {
        constexpr uint64_t small = kSsdLoneBigBytes, big = kSsdLoneBigBytes + 1;
        for (const float share : {kBusShareMin, kBusShareInit, kBusShareMax})
            for (const uint32_t obs : {0u, kBusShareFastObs - 1u})
                CHECK(lone_read_to_gpu(small, share, obs) && !lone_read_to_gpu(big, share, obs));
        for (const bool bus_slower : {false, true}) {
            float share = kBusShareInit;
            uint32_t obs = 0;
            for (; obs < kBusShareFastObs; ++obs) share = update_bus_share(share, bus_slower, obs);
            for (const uint64_t bytes : {small, big}) {
                const bool to_gpu = lone_read_to_gpu(bytes, share, obs);
                CHECK(to_gpu == !bus_slower);
                CHECK(ssd_gpu_want(1, 1, false, !to_gpu) == (bus_slower ? 0 : 1));
            }
        }
        CHECK(!lone_read_to_gpu(small, kBusShareInit, kBusShareFastObs));   // no faster: the bus stays free
    }
    // beside file reads the ready misses split by themselves, with at least one on each side to measure
    for (int ready = 2; ready <= 8; ++ready)
        for (const float share : {kBusShareMin, kBusShareInit, kBusShareMax}) {
            const int n = ready_bus_count(ready, share);
            CHECK(n >= 1 && n < ready);
        }
    CHECK(ready_bus_count(6, kBusShareInit) == 3);
    // explicit --resident-budget-gib warning fires only when available RAM room cuts the budget and leaves experts file-backed
    {
        constexpr uint64_t GiB = 1ull << 30;
        CHECK(!resident_budget_limited_by_ram(0, 8 * GiB, 10));                      // automatic sizing (no explicit budget)
        CHECK(!resident_budget_limited_by_ram(13 * GiB, 8 * GiB, 0));                // all off-card experts fit in RAM
        CHECK(!resident_budget_limited_by_ram(13 * GiB, 13 * GiB, 10));              // user budget itself was the limit
        CHECK(!resident_budget_limited_by_ram(13 * GiB, 20 * GiB, 10));              // ample free RAM above budget
        CHECK(!resident_budget_limited_by_ram(13 * GiB, 8 * GiB, 10, true));         // --diag-tier-ram overrides budget
        CHECK(resident_budget_limited_by_ram(13 * GiB, 9 * GiB, 1));                 // explicit budget cut with file spill
        CHECK(resident_budget_limited_by_ram(13 * GiB, 0, 64));                      // zero available RAM room with spill
    }
    // swap_sizes_of_ranks with include_peer=true covers sizes shared by (Main || Peer) and Ram,
    // including peer-only sizes and copies-only tiers (h.main == 0, h.peer > 0).
    {
        const uint64_t sz[12] = {100, 100, 200, 200, 300, 300, 100, 200, 300, 400, 200, 300};
        const auto at = [&](int r) { return sz[r]; };
        // Main=[0..2) (100), Peer=[2..6) (200, 300), Ram=[6..12) (100, 200, 300, 400)
        const Homes h_both{2, 4, 6, 0};
        const auto main_only = swap_sizes_of_ranks(h_both, 12, at);
        CHECK(main_only == std::vector<uint64_t>({100}));
        const auto with_peer = swap_sizes_of_ranks(h_both, 12, at, 0, true);
        CHECK(with_peer == std::vector<uint64_t>({100, 200, 300}));
        // Copies-only main (h.main == 0, copies == 2): Ram=[0..2) + [6..12), Peer=[2..6) (200, 300)
        const Homes h_copies{0, 4, 8, 0};
        CHECK(swap_sizes_of_ranks(h_copies, 12, at, 2, false).empty());
        CHECK(swap_sizes_of_ranks(h_copies, 12, at, 2, true) == std::vector<uint64_t>({200, 300}));
    }
    // PeerMoveGate: starvation-free round-robin gating when n_layers > cap (7 layers with cap = 6)
    {
        PeerMoveGate g;
        // 6 layers with cap = 6 bypasses the gate completely.
        CHECK(g.allow(5, 6, 6, 6, true));
        CHECK(g.gate == -1 && g.cap_layer == -1);
        // 7 layers with cap = 6: layers 0..5 fill the cap, layer 6 defers and records cap_layer = 6.
        size_t in_flight = 0;
        for (int l = 0; l < 6; ++l) {
            CHECK(g.allow(l, 7, in_flight, 6, false));
            ++in_flight;
        }
        CHECK(!g.allow(6, 7, in_flight, 6, false));
        CHECK(g.cap_layer == 6 && g.gate == -1);
        // Next window after backlog drains: early layers 0..5 yield until layer 6 gets its turn.
        g.next_window();
        CHECK(g.gate == 6 && g.cap_layer == -1);
        in_flight = 0;
        for (int l = 0; l < 6; ++l) CHECK(!g.allow(l, 7, in_flight, 6, false));
        CHECK(g.gate == 6);
        CHECK(g.allow(6, 7, in_flight, 6, false));
        CHECK(g.gate == -1 && g.cap_layer == -1);
        // A busy layer is skipped without tripping cap_layer; subsequent uncapped window lets layer 0 run.
        CHECK(!g.allow(2, 7, 0, 6, true));
        CHECK(g.cap_layer == -1);
        g.next_window();
        CHECK(g.gate == -1);
        CHECK(g.allow(0, 7, 0, 6, false));
        // reset() clears both gate and cap_layer.
        CHECK(!g.allow(6, 7, 6, 6, false));
        CHECK(g.cap_layer == 6);
        g.next_window();
        CHECK(g.gate == 6);
        g.reset();
        CHECK(g.gate == -1 && g.cap_layer == -1);
    }

    // Several layers miss the same window. Remember the first miss even if the backlog
    // persists through a whole window, then resume after a skipped layer and wrap to zero.
    {
        PeerMoveGate g;
        for (int l = 6; l < 15; ++l) CHECK(!g.allow(l, 15, 6, 6, false));
        g.next_window();
        for (int l = 0; l < 15; ++l) CHECK(!g.allow(l, 15, 6, 6, false));
        g.next_window();
        for (int l = 0; l < 6; ++l) CHECK(!g.allow(l, 15, 0, 6, false));
        // Layer 6 has no work this time, so layer 7 must clear the gate.
        for (int l = 7; l < 13; ++l) CHECK(g.allow(l, 15, l - 7, 6, false));
        CHECK(!g.allow(13, 15, 6, 6, false));
        CHECK(!g.allow(14, 15, 6, 6, false));
        g.next_window();
        for (int l = 0; l < 13; ++l) CHECK(!g.allow(l, 15, 0, 6, false));
        CHECK(g.allow(13, 15, 0, 6, false));
        CHECK(g.allow(14, 15, 1, 6, false));
        g.next_window();
        CHECK(g.allow(0, 15, 0, 6, false));
    }
