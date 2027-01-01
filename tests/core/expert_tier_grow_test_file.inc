    // 2c. Homes without a RAM tier: the slots beside them are filled from the file, at the start and after a shrink. A cap at
    // the homes opens no staging, and a tier whose staging fails keeps its homes.
    if (!core::current_device_unified_memory()) {
        auto spec = make_spec(0, /*keep_homes=*/true, "grow-from-file");
        spec.diag_tier_ram = 0;
        const auto run = [&](bool from_file, int cap, int want) {
            spec.copies_from_file = from_file;
            spec.diag_tier_vram = cap;
            core::ExpertTier tier(spec);
            const bool open = open_with_ext(tier, 0, /*keep_homes=*/true);
            CHECK(open);
            for (int round = 0; open && round < 2; ++round) {
                int n_res = 0;
                CHECK(tier.slots() == kLayers * want);
                CHECK(verify_all_resident(tier, 0, data, blob, n_res) && n_res == tier.slots());
                for (int i = 0; i < kLayers * kExperts; ++i) CHECK(tier.pinned_blob(i / kExperts, i % kExperts) == nullptr);
                tier.shrink();
                CHECK(tier.slots() == kLayers * kBaseTarget);
                tier.grow_start();
                CHECK(tier.grow_finish());
            }
        };
        run(true, kTotalTarget, kTotalTarget);
#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
        const int with = open_events;
        run(false, kTotalTarget, kBaseTarget);
        const int without = open_events;
        CHECK(with > without);
        run(true, kBaseTarget, kBaseTarget);
        CHECK(open_events == without);
        fail_event = without + 1;   // the first one of the staging
        run(true, kTotalTarget, kBaseTarget);
        CHECK(open_events == without + 1);
        fail_event = 0;
#endif
        // The fill also reads a mirror given as a spill path. One that differs from the pack stops the start.
        const std::string mirror = path + ".mirror";
        spec.spill_paths = {mirror};
        std::vector<uint8_t> bytes = data;
        const auto write_mirror = [&] {
            std::ofstream(mirror, std::ios::binary | std::ios::trunc).write((const char*) bytes.data(), (std::streamsize) bytes.size());
        };
        write_mirror();
        run(true, kTotalTarget, kTotalTarget);
        for (uint8_t& b : bytes) b ^= 1;
        write_mirror();
        {
            core::ExpertTier tier(spec);
            CHECK(!open_with_ext(tier, 0, /*keep_homes=*/true) && open_err.find("stale or different copy") != std::string::npos);
        }
        platform::remove_file(mirror);
    }

    // 2d. The same slots after a prompt borrowed a part of them, and after reads that fail.
    if (!core::current_device_unified_memory()) {
        auto spec = make_spec(0, /*keep_homes=*/true, "partial-from-file");
        spec.diag_tier_ram = 0;
        spec.copies_from_file = true;
        if (core::vmm::supported()) {
            spec.lend_segment = core::vmm::granularity();
            core::ExpertTier tier(spec);
            if (!open_with_ext(tier, 0, /*keep_homes=*/true)) return 1;
            auto check_res = [&](int64_t want) { int n = 0; return verify_all_resident(tier, 0, data, blob, n) && n == want; };
            CHECK(check_ext_partial_lend(tier, kLayers, kExperts, kBaseTarget, kTotalTarget, true, check_res));
            // Short of room only a part comes back, filled. The rest follows once there is room.
            const uint64_t seg = core::vmm::granularity();
            const int64_t full = tier.slots();
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            CHECK(core::device_memory(-1, free_b, total_b, why));
            CHECK(tier.lend(free_b - tier.free_floor() + 4 * seg));
            const int64_t left = tier.slots();
            CHECK(core::device_memory(-1, free_b, total_b, why));
            tier.set_free_floor((int64_t) ((free_b - 2 * seg) >> 20));
            CHECK(tier.reclaim(err, /*restore=*/true));
            CHECK(tier.slots() > left && tier.slots() < full && check_res(tier.slots()));
            tier.set_free_floor(-1);
            tier.grow_start();
            CHECK(tier.grow_finish() && tier.slots() == full && check_res(full));
            spec.lend_segment = 0;
        }
        // Only the homes and two more of the last layer's experts lie within the file.
        spec.layers.back().offset = data.size() - (kBaseTarget + 2) * blob;
        core::ExpertTier tier(spec);
        if (!open_with_ext(tier, 0, /*keep_homes=*/true)) return 1;
        for (int e = 0; e < kExperts; ++e) CHECK((tier.locate(kLayers - 1, e).dev != nullptr) == (e < kBaseTarget));
        for (int e = 0; e < kTotalTarget; ++e) CHECK(tier.locate(0, e).dev != nullptr);
        int32_t id = kBaseTarget;
        core::ExpertTier::Lookup lk;
        CHECK(tier.lookup(kLayers - 1, &id, 1, lk, err) && lk.dev[0] == nullptr && lk.host[0] != nullptr);
        CHECK(lk.host[0] && std::memcmp(lk.host[0], data.data() + data.size() - 2 * blob, (size_t) blob) == 0);
    }
