// tests/core/expert_tier_grow_test_ext.inc - cases 9a..9f (weighted ext_, explicit cap, cold-tie eviction,
// grouped mixed-swap issue, contiguous-tail ext_ scratch loans, and their refill behind the windows), included inside case 9 of expert_tier_grow_test.cpp.

            // 9a. Weighted ext_ under automatic single-card mixed-home sizing + shrink/grow(live_fit).
            {
                uint64_t fb = 0, tb = 0;
                CHECK(core::device_memory(-1, fb, tb, why));
                auto sp = make_spec(0, /*keep_homes=*/true, "weighted-ext-homes");
                sp.diag_tier_ram = -1;
                sp.diag_tier_vram = -1;
                sp.weight_home_copies = true;
                sp.layer_weights = {1.8f, 1.4f, 0.5f, 0.3f};
                core::ExpertTier::Reserve res;
                res.homes = fb - home_room;
                res.beside_homes = fb - total_room;
                res.modules = 0;
                auto tier_p = std::make_unique<core::ExpertTier>(sp);
                auto& tier = *tier_p;
                core::LoadPlan plan;
                core::Loader loader;
                const bool ok = tier.open(res, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
                CHECK(ok);
                if (ok) {
                    const uint64_t ep0 = tier.backing_epoch();
                    const int64_t nh = tier.main_card_homes();
                    const int64_t full_slots = tier.slots();
                    CHECK(ep0 > 0 && nh > 0 && full_slots > kLayers * nh && full_slots < kLayers * kExperts);
                    const int c0 = count_layer(tier, 0), c3 = count_layer(tier, kLayers - 1);
                    CHECK(c0 > c3);
                    int n_res = 0;
                    CHECK(verify_all_resident(tier, 0, data, blob, n_res) && n_res == full_slots);
                    tier.shrink();
                    const uint64_t ep1 = tier.backing_epoch();
                    CHECK(ep1 > ep0 && tier.mapped_ext() == 0 && tier.slots() == kLayers * nh);
                    // Constrained live_fit: raise free_floor so only a partial ext_ fits, verify 0 < trimmed < full.
                    uint64_t fb_shrunk = 0, tb_shrunk = 0;
                    CHECK(core::device_memory(-1, fb_shrunk, tb_shrunk, why));
                    const int64_t partial_budget = (int64_t) ((fb_shrunk - (6 * one_each + (2ull << 20))) >> 20);
                    if (partial_budget > 0) {
                        tier.set_free_floor(partial_budget);
                        CHECK(tier.grow(/*live_fit=*/true));
                        const int64_t trimmed = tier.slots();
                        CHECK(trimmed > kLayers * nh && trimmed < full_slots);
                        CHECK(verify_all_resident(tier, 0, data, blob, n_res) && n_res == trimmed);
                        // Zero-capacity live_fit fallback: leave less than 1 slot above free_floor.
                        tier.shrink();
                        tier.set_free_floor((int64_t) ((fb_shrunk >> 20) + 8));
                        CHECK(tier.grow(/*live_fit=*/true));
                        CHECK(tier.mapped_ext() == 0 && tier.slots() == kLayers * nh && !tier.tier_failed());
                        // Restore original floor and verify full ext_ re-opens cleanly.
                        tier.set_free_floor(-1);
                    }
                    CHECK(tier.grow(/*live_fit=*/true));
                    const uint64_t ep2 = tier.backing_epoch();
                    CHECK(ep2 > ep1 && tier.slots() == full_slots);
                    CHECK(verify_all_resident(tier, 0, data, blob, n_res) && n_res == full_slots);
                }
            }

            // 9b. Explicit expert_cache cap stays uniform per layer even when weight_home_copies is enabled.
            {
                uint64_t fb = 0, tb = 0;
                CHECK(core::device_memory(-1, fb, tb, why));
                auto sp = make_spec(0, /*keep_homes=*/true, "weighted-ext-capped");
                sp.diag_tier_ram = -1;
                sp.diag_tier_vram = -1;
                sp.weight_home_copies = true;
                sp.layer_weights = {1.8f, 1.4f, 0.5f, 0.3f};
                sp.expert_cache = kLayers * 20;
                core::ExpertTier::Reserve res;
                res.homes = fb - home_room;
                res.beside_homes = fb - (total_room + (4ull << 20));
                res.modules = 0;
                auto tier_p = std::make_unique<core::ExpertTier>(sp);
                auto& tier = *tier_p;
                core::LoadPlan plan;
                core::Loader loader;
                const bool ok = tier.open(res, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
                CHECK(ok);
                if (ok) {
                    const int c0 = count_layer(tier, 0);
                    CHECK(c0 == 20);
                    for (int l = 1; l < kLayers; ++l) CHECK(count_layer(tier, l) == c0);
                }
            }

            // 9c. prefer_copy_on_cold_tie evicts a cold ext_ copy slot rather than swapping a zero-lookup base home.
            for (bool prefer_copy : {false, true}) {
                uint64_t fb = 0, tb = 0;
                CHECK(core::device_memory(-1, fb, tb, why));
                auto sp = make_spec(0, /*keep_homes=*/true, prefer_copy ? "cold-tie-copy" : "cold-tie-base");
                sp.diag_tier_ram = -1;
                sp.diag_tier_vram = -1;
                sp.victim_half_life = 64;
                sp.prefer_copy_on_cold_tie = prefer_copy;
                core::ExpertTier::Reserve res;
                res.homes = fb - home_room;
                res.beside_homes = fb - total_room;
                res.modules = 0;
                auto tier_p = std::make_unique<core::ExpertTier>(sp);
                auto& tier = *tier_p;
                core::LoadPlan plan;
                core::Loader loader;
                const bool ok = tier.open(res, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
                CHECK(ok);
                if (ok) {
                    const int nh = (int) tier.main_card_homes();
                    CHECK(nh > 0 && tier.mapped_ext() > 0);
                    std::vector<int> home_ids;
                    for (int e = 0; e < kExperts; ++e)
                        if (tier.locate(0, e).dev != nullptr && tier.ram_table()[(size_t) e] < 0) home_ids.push_back(e);
                    CHECK((int) home_ids.size() == nh);
                    int32_t cold_miss = -1;
                    for (int e = kExperts - 1; e >= 0; --e)
                        if (tier.locate(0, e).dev == nullptr) { cold_miss = e; break; }
                    CHECK(cold_miss >= 0);
                    if (cold_miss >= 0) {
                        core::ExpertTier::Lookup lk;
                        for (int i = 0; i < 2; ++i) {
                            tier.begin_token(1);
                            CHECK(tier.lookup(0, &cold_miss, 1, lk, err));
                            tier.promote(0, lk);
                            tier.settle();
                        }
                        CHECK(tier.locate(0, cold_miss).dev != nullptr);
                        int homes_kept = 0;
                        for (int h : home_ids) homes_kept += (tier.locate(0, h).dev != nullptr);
                        if (prefer_copy) CHECK(homes_kept == nh);
                        else CHECK(homes_kept == nh - 1);
                    }
                }
            }

            // 9d. Same-group issue_after_layers(0, kLayers, ev) overlaps a 2-way home swap and an independent
            // copy-slot promotion behind one real CUDA event, preserving device and evicted-home host RAM bytes.
            {
                uint64_t fb = 0, tb = 0;
                CHECK(core::device_memory(-1, fb, tb, why));
                auto sp = make_spec(0, /*keep_homes=*/true, "grouped-issue-mix");
                sp.diag_tier_ram = -1;
                sp.diag_tier_vram = -1;
                sp.victim_half_life = 64;
                sp.prefer_copy_on_cold_tie = false;
                core::ExpertTier::Reserve res;
                res.homes = fb - home_room;
                res.beside_homes = fb - total_room;
                res.modules = 0;
                auto tier_p = std::make_unique<core::ExpertTier>(sp);
                auto& tier = *tier_p;
                core::LoadPlan plan;
                core::Loader loader;
                const bool ok = tier.open(res, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
                CHECK(ok);
                if (ok) {
                    // Layer 1: keep ext_ slots cold and promote one miss -> home swap (prefer_copy=false picks base home).
                    // Layer 2: touch all base homes so they are warm while ext_ stays cold -> 1-way copy-slot promotion.
                    int32_t miss1 = -1, miss2 = -1;
                    std::vector<int32_t> l1_homes, l2_homes;
                    for (int e = 0; e < kExperts; ++e) {
                        if (tier.locate(1, e).dev != nullptr && tier.ram_table()[(size_t) kExperts + e] < 0) l1_homes.push_back(e);
                        if (tier.locate(2, e).dev != nullptr && tier.ram_table()[(size_t) 2 * kExperts + e] < 0) l2_homes.push_back(e);
                    }
                    for (int e = kExperts - 1; e >= 0; --e) {
                        if (miss1 < 0 && tier.locate(1, e).dev == nullptr) miss1 = e;
                        if (miss2 < 0 && tier.locate(2, e).dev == nullptr) miss2 = e;
                    }
                    CHECK(miss1 >= 0 && miss2 >= 0 && !l1_homes.empty() && !l2_homes.empty());
                    if (miss1 >= 0 && miss2 >= 0 && !l2_homes.empty()) {
                        core::ExpertTier::Lookup lk;
                        // Warm layer 2 base homes so layer 2's victim is an ext_ copy slot.
                        for (size_t i = 0; i < l2_homes.size(); i += 4) {
                            const int k = (int) std::min<size_t>(4, l2_homes.size() - i);
                            tier.begin_token(1);
                            CHECK(tier.lookup(2, l2_homes.data() + i, k, lk, err));
                        }
                        // First miss to satisfy 2-use admission filter.
                        tier.begin_token(1);
                        CHECK(tier.lookup(1, &miss1, 1, lk, err));
                        tier.promote(1, lk);
                        CHECK(tier.lookup(2, &miss2, 1, lk, err));
                        tier.promote(2, lk);
                        tier.settle();
                        // Second miss queues both (layer 1 home swap + layer 2 1-way copy) in the same [0, kLayers) group.
                        tier.begin_token(1);
                        CHECK(tier.lookup(1, &miss1, 1, lk, err));
                        tier.promote(1, lk);
                        CHECK(tier.lookup(2, &miss2, 1, lk, err));
                        tier.promote(2, lk);
                        cudaStream_t st = nullptr;
                        cudaEvent_t ev = nullptr;
                        CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
                        CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess);
                        CHECK(cudaEventRecord(ev, st) == cudaSuccess);
                        tier.issue_after_layers(0, kLayers, ev);
                        tier.settle();
                        CHECK(!tier.tier_failed());
                        CHECK(tier.locate(1, miss1).dev != nullptr);
                        CHECK(tier.locate(2, miss2).dev != nullptr);
                        int n_res = 0;
                        CHECK(verify_all_resident(tier, 0, data, blob, n_res));
                        // Verify the evicted layer-1 home landed intact in host RAM.
                        int evicted_l1 = -1;
                        for (int h : l1_homes)
                            if (tier.locate(1, h).dev == nullptr) { evicted_l1 = h; break; }
                        CHECK(evicted_l1 >= 0);
                        if (evicted_l1 >= 0) {
                            const uint8_t* hptr = tier.host_blob(1, evicted_l1);
                            CHECK(hptr != nullptr);
                            if (hptr) {
                                const uint8_t* want = data.data() + ((size_t) kExperts + (size_t) evicted_l1) * blob;
                                CHECK(std::memcmp(hptr, want, (size_t) blob) == 0);
                            }
                        }
                        if (ev) cudaEventDestroy(ev);
                        if (st) cudaStreamDestroy(st);
                    }
                }
            }

            // 9e. Depth-interleaved contiguous-tail ext_ scratch loan: partial tail borrow, canary overwrite of
            // borrowed bytes, untouched kReadPast guard verification, residual promotion safety during loan,
            // exact reclaim/restore, and full-tail (0-kept) loan + reclaim.
            {
                uint64_t fb = 0, tb = 0;
                CHECK(core::device_memory(-1, fb, tb, why));
                auto sp = make_spec(0, /*keep_homes=*/true, "ext-tail-loan");
                sp.diag_tier_ram = -1;
                sp.diag_tier_vram = -1;
                sp.weight_home_copies = true;
                sp.layer_weights = {1.8f, 1.4f, 0.5f, 0.3f};
                sp.victim_half_life = 64;
                core::ExpertTier::Reserve res;
                res.homes = fb - home_room;
                res.beside_homes = fb - total_room;
                res.modules = 0;
                auto tier_p = std::make_unique<core::ExpertTier>(sp);
                auto& tier = *tier_p;
                core::LoadPlan plan;
                core::Loader loader;
                const bool ok = tier.open(res, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
                CHECK(ok);
                if (ok) {
                    const int64_t nh = tier.main_card_homes();
                    const int64_t full_slots = tier.slots();
                    const uint64_t full_ext_b = (uint64_t) tier.mapped_ext();
                    CHECK(full_slots > kLayers * nh && full_ext_b > 0);
                    // Raise free_floor so free VRAM above floor is ~half of ext_ short of staging, forcing a partial tail loan.
                    uint64_t fb_live = 0, tb_live = 0;
                    CHECK(core::device_memory(-1, fb_live, tb_live, why));
                    const uint64_t slot_aligned = (blob + 255) / 256 * 256;
                    const uint64_t est_staging = 2ull * (uint64_t) (kExperts - nh) * slot_aligned;
                    const uint64_t want_avail = est_staging > full_ext_b / 2 ? est_staging - full_ext_b / 2 : 0;
                    const int64_t tight_floor = (int64_t) ((fb_live > want_avail ? fb_live - want_avail : 0) >> 20);
                    tier.set_free_floor(tight_floor);
                    const uint64_t avail_live = fb_live > tier.free_floor() ? fb_live - tier.free_floor() : 0;
                    const uint64_t target_total = avail_live + full_ext_b / 2;
                    const uint64_t base_need = target_total > est_staging ? target_total - est_staging : 0;
                    // No-fit check: asking for far more than free + ext_ must fail cleanly with zero state mutation.
                    const uint64_t ep_nofit = tier.backing_epoch();
                    CHECK(!tier.lend_ext(avail_live + full_ext_b + (64ull << 20), kLayers, slot_aligned));
                    CHECK(tier.ext_lent_bytes() == 0 && tier.slots() == full_slots && tier.backing_epoch() == ep_nofit);
                    // Partial tail loan: record layer-0 resident set before loan to identify a displaced expert.
                    std::vector<int> l0_before;
                    for (int e = 0; e < kExperts; ++e)
                        if (tier.locate(0, e).dev != nullptr) l0_before.push_back(e);
                    const uint64_t ep_before = tier.backing_epoch();
                    const bool partial_ok = tier.lend_ext(base_need, kLayers, slot_aligned);
                    CHECK(partial_ok);
                    const uint64_t loan_b = tier.ext_lent_bytes();
                    uint8_t* loan_ptr = tier.lent_data();
                    CHECK(loan_b > 0 && loan_ptr != nullptr && tier.backing_epoch() > ep_before);
                    CHECK(tier.slots() > kLayers * nh && tier.slots() < full_slots);
                    CHECK((uint64_t) tier.mapped_ext() == full_ext_b - loan_b);
                    if (partial_ok && loan_ptr && loan_b > 0 && tier.slots() > kLayers * nh) {
                        const uintptr_t loan_lo = reinterpret_cast<uintptr_t>(loan_ptr);
                        const uintptr_t loan_hi = loan_lo + (uintptr_t) loan_b;
                        const uintptr_t guard_lo = loan_lo - core::ExpertCache::kReadPast;
                        // Overwrite entire returned scratch region (first to last byte) with 0xFF canary.
                        CHECK(cudaMemset(loan_ptr, 0xff, (size_t) loan_b) == cudaSuccess);
                        auto check_guard_and_canary = [&]() {
                            std::vector<uint8_t> guard_buf(core::ExpertCache::kReadPast, 0xaa);
                            CHECK(cudaMemcpy(guard_buf.data(), loan_ptr - core::ExpertCache::kReadPast,
                                             core::ExpertCache::kReadPast, cudaMemcpyDeviceToHost) == cudaSuccess);
                            bool guard_zero = true;
                            for (uint8_t v : guard_buf)
                                if (v != 0) { guard_zero = false; break; }
                            CHECK(guard_zero);
                            uint8_t ends[2]{0, 0};
                            CHECK(cudaMemcpy(&ends[0], loan_ptr, 1, cudaMemcpyDeviceToHost) == cudaSuccess);
                            CHECK(cudaMemcpy(&ends[1], loan_ptr + loan_b - 1, 1, cudaMemcpyDeviceToHost) == cudaSuccess);
                            CHECK(ends[0] == 0xff && ends[1] == 0xff);
                        };
                        check_guard_and_canary();
                        // Verify every remaining active resident slot (base + kept ext_) is bit-exact and disjoint from loan+guard.
                        int n_kept = 0;
                        CHECK(verify_all_resident(tier, 0, data, blob, n_kept) && n_kept == tier.slots());
                        for (int l = 0; l < kLayers; ++l)
                            for (int e = 0; e < kExperts; ++e)
                                if (const uint8_t* p = tier.locate(l, e).dev) {
                                    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
                                    CHECK(a + blob <= guard_lo || a >= loan_hi);
                                }
                        // Pick a known displaced expert and force actual promotion during loan: must not touch loan or guard.
                        int32_t displaced = -1;
                        for (int e : l0_before)
                            if (tier.locate(0, e).dev == nullptr) { displaced = e; break; }
                        CHECK(displaced >= 0);
                        if (displaced >= 0) {
                            core::ExpertTier::Lookup lk;
                            for (int i = 0; i < 2; ++i) {
                                tier.begin_token(1);
                                CHECK(tier.lookup(0, &displaced, 1, lk, err));
                                tier.promote(0, lk);
                                tier.settle();
                            }
                            const uint8_t* p = tier.locate(0, displaced).dev;
                            CHECK(p != nullptr);
                            if (p) {
                                const uintptr_t a = reinterpret_cast<uintptr_t>(p);
                                CHECK(a + blob <= guard_lo || a >= loan_hi);
                            }
                            check_guard_and_canary();
                        }
                        // Mid-loan replan() must refuse cleanly without changing floor or invalidating the loan pointer.
                        std::string rep_err;
                        CHECK(!tier.replan(0, rep_err));
                        CHECK(tier.ext_lent_bytes() == loan_b && tier.lent_data() == loan_ptr && !tier.tier_failed());
                    }
                    // Reclaim and restore: all full_slots come back intact and bit-exact.
                    CHECK(tier.reclaim(err, /*restore=*/true));
                    CHECK(tier.ext_lent_bytes() == 0 && tier.slots() == full_slots && (uint64_t) tier.mapped_ext() == full_ext_b);
                    int n_restored = 0;
                    CHECK(verify_all_resident(tier, 0, data, blob, n_restored) && n_restored == full_slots);
                    // Zero-kept full-tail loan (K == 0) + reclaim(false) -> shrink() -> grow(true) round-trip.
                    const uint64_t ext_payload = full_ext_b;
                    const uint64_t zero_keep_base = avail_live + ext_payload > est_staging ? avail_live + ext_payload - est_staging : 0;
                    CHECK(tier.lend_ext(zero_keep_base, kLayers, slot_aligned));
                    CHECK(tier.slots() == kLayers * nh && tier.ext_lent_bytes() == ext_payload);
                    if (tier.lent_data() && tier.ext_lent_bytes() > 0)
                        CHECK(cudaMemset(tier.lent_data(), 0xff, (size_t) tier.ext_lent_bytes()) == cudaSuccess);
                    CHECK(tier.reclaim(err, /*restore=*/false));
                    CHECK(tier.ext_lent_bytes() == 0 && !tier.tier_failed());
                    tier.shrink();
                    // Partial live_fit regrowth under tight VRAM must report its deficit in closed_wanted(),
                    // stay a no-op while room is unchanged, and expand back to full_slots once room returns.
                    uint64_t fb_shrunk = 0, tb_shrunk = 0;
                    CHECK(core::device_memory(-1, fb_shrunk, tb_shrunk, why));
                    const uint64_t half_ext = full_ext_b / 2;
                    if (fb_shrunk > half_ext + (4ull << 20)) {
                        const int64_t tight_floor_mib = (int64_t) ((fb_shrunk - half_ext) >> 20);
                        tier.set_free_floor(tight_floor_mib);
                        CHECK(tier.grow(/*live_fit=*/true));
                        const int64_t partial_slots = tier.slots();
                        CHECK(partial_slots > kLayers * nh && partial_slots < full_slots);
                        CHECK(tier.closed_wanted(0) > 0);
                        const uint64_t ep_partial = tier.backing_epoch();
                        CHECK(tier.grow(/*live_fit=*/true));
                        CHECK(tier.slots() == partial_slots && tier.backing_epoch() == ep_partial);
                        tier.set_free_floor(-1);
                        CHECK(tier.grow(/*live_fit=*/true));
                        CHECK(tier.slots() == full_slots && tier.backing_epoch() > ep_partial);
                        CHECK(tier.closed_wanted(0) == 0);
                    } else {
                        tier.set_free_floor(-1);
                        CHECK(tier.grow(/*live_fit=*/true));
                        CHECK(tier.slots() == full_slots);
                    }
                    CHECK(tier.can_lend_ext());
                    CHECK(tier.mapped_ext() > 0);
                    CHECK(tier.most_off_without_ext(kLayers) == kExperts - nh);
                    CHECK(verify_all_resident(tier, 0, data, blob, n_restored) && n_restored == full_slots);
                }
            }

            // 9f. With refill_beside_windows a returned loan and a regrown arena open empty, and refill() brings the displaced
            // experts back a few a call: the same ones, bit-exact, each on the card only once it has landed.
            {
                uint64_t fb = 0, tb = 0;
                CHECK(core::device_memory(-1, fb, tb, why));
                auto sp = make_spec(0, /*keep_homes=*/true, "refill-beside-windows");
                sp.diag_tier_ram = -1;
                sp.diag_tier_vram = -1;
                sp.weight_home_copies = true;
                sp.refill_beside_windows = true;
                sp.layer_weights = {1.8f, 1.4f, 0.5f, 0.3f};
                sp.victim_half_life = 64;
                core::ExpertTier::Reserve res;
                res.homes = fb - home_room;
                res.beside_homes = fb - total_room;
                res.modules = 0;
                auto tier_p = std::make_unique<core::ExpertTier>(sp);
                auto& tier = *tier_p;
                core::LoadPlan plan;
                core::Loader loader;
                const bool ok = tier.open(res, h_rows, plan, err) && loader.run(plan, err) && tier.attach(err);
                CHECK(ok);
                if (ok) {
                    const int64_t homes = kLayers * tier.main_card_homes(), full = tier.slots();
                    const auto on_card = [&] {
                        std::vector<uint8_t> v;
                        for (int l = 0; l < kLayers; ++l)
                            for (int e = 0; e < kExperts; ++e) v.push_back(tier.locate(l, e).dev != nullptr);
                        return v;
                    };
                    const std::vector<uint8_t> before = on_card();
                    const auto refilled = [&] {
                        int n = 0, calls = 0;
                        CHECK(verify_all_resident(tier, 0, data, blob, n) && n < full);
                        const int away = (int) full - n;
                        for (int last = -1; n > last && calls < 1000; ++calls) {
                            last = n;
                            tier.refill(5);
                            int landed = 0;
                            CHECK(verify_all_resident(tier, 0, data, blob, landed) && landed == n);   // none before settle()
                            tier.settle();
                            CHECK(verify_all_resident(tier, 0, data, blob, n) && n - last <= 5);
                        }
                        CHECK(n == full && on_card() == before && calls == (away + 4) / 5 + 1);
                    };
                    uint64_t live = 0, all = 0;
                    CHECK(core::device_memory(-1, live, all, why));
                    const uint64_t slot_b = (blob + 255) / 256 * 256, staging = 2 * (uint64_t) (kExperts - homes / kLayers) * slot_b;
                    const uint64_t half = (live > tier.free_floor() ? live - tier.free_floor() : 0) + (uint64_t) tier.mapped_ext() / 2;
                    CHECK(half > staging && tier.lend_ext(half - staging, kLayers, slot_b, kExperts));
                    CHECK(tier.slots() > homes && tier.slots() < full && tier.reclaim(err, /*restore=*/true) && tier.slots() == full);
                    refilled();
                    tier.shrink();
                    CHECK(tier.slots() == homes && tier.grow(/*live_fit=*/true) && tier.slots() == full);
                    refilled();

                    // 9g. Transactional grow_scratch_loan on ext_ (declined no-op, growing an existing ext_ loan with
                    // fixed high endpoint, incremental staging funding, intact mandatory bytes, zero guard, and reclaim).
                    {
                        const uint64_t half2 = (live > tier.free_floor() ? live - tier.free_floor() : 0) + (uint64_t) tier.mapped_ext() / 3;
                        CHECK(half2 > staging && tier.lend_ext(half2 - staging, kLayers, slot_b, kExperts));
                        uint8_t* const base0 = tier.lent_data();
                        const uint64_t len0 = tier.ext_lent_bytes(), ep0 = tier.backing_epoch();
                        const int64_t slots0 = tier.slots();
                        const uint8_t* const hi0 = base0 + len0;
                        int old_stage = 0;
                        for (int l = 0; l < kLayers; ++l) old_stage = std::max(old_stage, kExperts - count_layer(tier, l));
                        const size_t canary_n = (size_t) std::min<uint64_t>(len0, 65536);
                        CHECK(cudaMemset(base0, 0x5A, canary_n) == cudaSuccess);
                        const auto need_ext = [&](uint64_t req) {
                            return [&, req](int most_off) -> uint64_t {
                                const uint64_t add = most_off > old_stage
                                    ? ((2ull * (uint64_t) (most_off - old_stage) * slot_b + core::ExpertCache::kReadPast + 255ull) & ~255ull)
                                    : 0;
                                return req + add;
                            };
                        };
                        int new_stage = old_stage;
                        CHECK(!tier.grow_scratch_loan(kLayers, need_ext((uint64_t) tier.mapped_ext() + 1), new_stage));
                        CHECK(tier.lent_data() == base0 && tier.ext_lent_bytes() == len0 && tier.backing_epoch() == ep0 && tier.slots() == slots0 && new_stage == old_stage);
                        // Request enough ext_ tail to force min-layer residency below its current count (leaving <= 4 slots).
                        const uint64_t ext_rem = (uint64_t) tier.mapped_ext();
                        const uint64_t grow_ask = ext_rem > 7 * slot_b ? ext_rem - 7 * slot_b : slot_b;
                        CHECK(tier.grow_scratch_loan(kLayers, need_ext(grow_ask), new_stage));
                        new_stage = std::max(old_stage, new_stage);
                        int actual_off = 0;
                        for (int l = 0; l < kLayers; ++l) actual_off = std::max(actual_off, kExperts - count_layer(tier, l));
                        const uint64_t extra_stg = new_stage > old_stage ? ((2ull * (uint64_t) (new_stage - old_stage) * slot_b + core::ExpertCache::kReadPast + 255ull) & ~255ull) : 0;
                        CHECK(new_stage > old_stage && new_stage >= actual_off && tier.ext_lent_bytes() >= len0 + grow_ask + extra_stg &&
                              tier.lent_data() + tier.ext_lent_bytes() == hi0 && tier.backing_epoch() > ep0);
                        std::vector<uint8_t> buf(canary_n, 0);
                        CHECK(cudaMemcpy(buf.data(), base0, canary_n, cudaMemcpyDeviceToHost) == cudaSuccess);
                        bool intact = true;
                        for (uint8_t b : buf) if (b != 0x5A) { intact = false; break; }
                        CHECK(intact);
                        CHECK(tier.slots() > homes);
                        if (tier.slots() > homes) {
                            std::vector<uint8_t> guard(core::ExpertCache::kReadPast, 0xAA);
                            CHECK(cudaMemcpy(guard.data(), tier.lent_data() - core::ExpertCache::kReadPast, guard.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
                            bool zero = true;
                            for (uint8_t b : guard) if (b != 0) { zero = false; break; }
                            CHECK(zero);
                        }
                        CHECK(tier.reclaim(err, /*restore=*/true) && tier.slots() == full);
                        refilled();
                    }
                }
            }
