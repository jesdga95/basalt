    // 8. Segmented elastic ext_ partial lend: preserves base cache and hottest ext_ prefix, remaps & restores tail.
    if (core::vmm::supported()) {
        for (const bool keep_homes : {true, false}) {
            auto sp = make_spec(0, keep_homes, keep_homes ? "ext-partial-homes" : "ext-partial-copies");
            sp.lend_segment = core::vmm::granularity();
            auto tier_p = std::make_unique<core::ExpertTier>(sp);
            if (!open_with_ext(*tier_p, 0, keep_homes)) return 1;
            auto check_res = [&](int64_t want) { int n = 0; return verify_all_resident(*tier_p, 0, data, blob, n) && n == want; };
            CHECK(check_ext_partial_lend(*tier_p, kLayers, kExperts, kBaseTarget, kTotalTarget, keep_homes, check_res));
        }
    }

    // 9. Mixed-size relocation while an extension tail is partially lent.
    if (core::vmm::supported()) {
        const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_mc_ext_lent_reloc.bin";
        CHECK(check_ext_mixed_relocation(path, h_rows, Lcg{0x9e3779b97f4a7c15ull}));
    }

    // 10. Nested lend_bytes() / mapped_base() / reclaim_to() contract with live VMM-segmented ext_ (homes and copies).
    if (core::vmm::supported()) {
        const uint64_t gran = core::vmm::granularity();
        constexpr int kBase10 = 24;   // 96 base slots (~10.1 MiB) + 64 ext slots (~6.8 MiB) -> multiple 2 MiB granules each
        for (const bool keep_homes : {true, false}) {
            auto sp = make_spec(0, keep_homes, keep_homes ? "ext-nested-homes" : "ext-nested-copies");
            sp.lend_segment = gran;
            auto tier_p = std::make_unique<core::ExpertTier>(sp);
            auto& tier = *tier_p;
            uint64_t free_b = 0, total_b = 0;
            std::string why, oerr;
            CHECK(core::device_memory(-1, free_b, total_b, why));
            const uint64_t base_room = (uint64_t) kBase10 * one_each + one_each / 2;
            core::ExpertTier::Reserve res;
            if (keep_homes) res.homes = free_b - base_room;
            else res.copies = free_b - base_room;
            core::LoadPlan plan;
            core::Loader ld;
            const bool ok = tier.open(res, h_rows, plan, oerr) && ld.run(plan, oerr) && tier.attach(oerr);
            CHECK(ok);
            if (ok) {
                const uint64_t ext_bytes =
                    ((uint64_t) tier.ext_live_slots() * aligned + core::ExpertCache::kReadPast + gran - 1) / gran * gran;
                auto check_res = [&](int64_t want) { int n = 0; return verify_all_resident(tier, 0, data, blob, n) && n == want; };
                CHECK(check_ext_nested_loan(tier, gran, ext_bytes, keep_homes, check_res));
#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
                CHECK(check_ext_cow_constrained_regrow(tier, gran, &fail_bulk_sync, check_res));
#else
                CHECK(check_ext_cow_constrained_regrow(tier, gran, nullptr, check_res));
#endif
            }
        }
        CHECK(check_ext_read_past_guard(std::string(BASALT_TEST_TMPDIR) + "/expert_tier_seg_aligned.bin"));
    }
