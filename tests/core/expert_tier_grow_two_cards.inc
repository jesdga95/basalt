    // 4. Two-card overlapped grow_start/grow_finish.
    if (n_dev >= 2) {
        auto t0 = std::make_unique<core::ExpertTier>(make_spec(0, /*keep_homes=*/true, "grow-card0"));
        auto t1 = std::make_unique<core::ExpertTier>(make_spec(1, /*keep_homes=*/true, "grow-card1"));
        const bool ok0 = open_with_ext(*t0, 0, /*keep_homes=*/true);
        const bool ok1 = open_with_ext(*t1, 1, /*keep_homes=*/true);
        CHECK(ok0 && ok1);
        if (ok0 && ok1) {
            const int64_t s0 = t0->slots(), s1 = t1->slots();
            CHECK(cudaSetDevice(0) == cudaSuccess);
            t0->shrink();
            CHECK(s0 - t0->slots() > 128);
            CHECK(cudaSetDevice(1) == cudaSuccess);
            t1->shrink();
            CHECK(s1 - t1->slots() > 128);
            CHECK(cudaSetDevice(0) == cudaSuccess);
            t0->grow_start();
            CHECK(cudaSetDevice(1) == cudaSuccess);
            t1->grow_start();
            CHECK(cudaSetDevice(0) == cudaSuccess);
            t0->grow_finish();
            CHECK(cudaSetDevice(1) == cudaSuccess);
            t1->grow_finish();
            CHECK(t0->slots() == s0 && t1->slots() == s1);
            int n0 = 0, n1 = 0;
            CHECK(verify_all_resident(*t0, 0, data, blob, n0));
            CHECK(verify_all_resident(*t1, 1, data, blob, n1));
            CHECK(n0 == s0 && n1 == s1);
        }
        CHECK(cudaSetDevice(1) == cudaSuccess);
        t1.reset();
        CHECK(cudaSetDevice(0) == cudaSuccess);
        t0.reset();
    }

    // 4b. lead_copies=true beside a peer card: descending seed_stamp and copy_first across lend/reclaim.
    if (n_dev >= 2) {
        uint64_t free1 = 0, total1 = 0;
        std::string why1;
        CHECK(cudaSetDevice(1) == cudaSuccess);
        const bool mem1_ok = core::device_memory(-1, free1, total1, why1);
        CHECK(cudaSetDevice(0) == cudaSuccess);
        // The peer allocates its worker buffers before measuring expert room.
        const uint64_t keep1 = (uint64_t) 24 * one_each + (12ull << 20);
        if (mem1_ok && free1 > keep1) {
            core::ExpertTierSpec sp = make_spec(0, /*keep_homes=*/false, "lead-copies");
            sp.lead_copies = true;
            sp.diag_tier_ram = -1;
            sp.diag_tier_vram = kExperts;
            sp.share_stride = blob;
            sp.share_max_tokens = 16;
            sp.lend_segment = core::vmm::granularity();
            sp.peer_reserve_mib = (int) ((free1 - keep1) >> 20);
            sp.gpus.mode = program::GpuMode::Peer;
            sp.gpus.cards.resize(2);
            sp.gpus.cards[0].device = 0;
            sp.gpus.cards[1].device = 1;
            // A RAM backup of a peer home must not seed another copy on the main card, even on grow.
            {
                auto backed = sp;
                backed.name = "peer-backed";
                backed.lead_copies = false;
                backed.lend_segment = 0;
                backed.diag_tier_vram = kTotalTarget;
                auto copies = std::make_unique<core::ExpertTier>(backed);
                if (!open_with_ext(*copies, 0, false)) return 1;
                const auto distinct = [&] {
                    int on_main = 0;
                    for (int l = 0; l < kLayers; ++l) {
                        auto* peer = copies->peer_for(l);
                        CHECK(peer != nullptr);
                        for (int e = 0; e < kExperts; ++e) {
                            if (!copies->locate(l, e).dev) continue;
                            ++on_main;
                            CHECK(peer && !peer->has(l, e));
                        }
                    }
                    return on_main;
                };
                CHECK(copies->main_card_homes() == 0 && copies->peer_homes() > 0);
                // attach seeds the base first, then opens and seeds the extension.
                CHECK(copies->ext_live_slots() > 0);
                const int available = kLayers * (kExperts - copies->peer_homes());
                CHECK(distinct() == std::min<int64_t>(copies->slots(), available));
                copies->shrink();
                CHECK(distinct() == std::min<int64_t>(copies->slots(), available));
            }
            auto tier_p = std::make_unique<core::ExpertTier>(sp); auto& tier = *tier_p;
            core::LoadPlan plan;
            core::ExpertTier::Reserve res;
            bool ok = tier.open(res, h_rows, plan, err);
            if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
            if (!ok) std::fprintf(stderr, "lead copies: %s\n", err.c_str());
            CHECK(ok);
            if (ok) {
                std::vector<int> ram_only, both;
                // locate returns the main copy first. Query peer residency independently for duplicates.
                const auto* peer = tier.peer_for(0);
                for (int e = 0; e < kExperts; ++e) {
                    if (!tier.locate(0, e).dev) continue;
                    if (peer && peer->has(0, e)) both.push_back(e);
                    else ram_only.push_back(e);
                }
                CHECK(!ram_only.empty() && !both.empty());
                if (ram_only.size() >= 2) {
                    const int32_t pair[] = {ram_only[0], ram_only[1]};
                    uint64_t rec[2]{};
                    tier.stamps_of(0, pair, 2, rec);
                    CHECK(rec[0] > rec[1]);
                }
                for (int e : both) {
                    const int32_t id = e;
                    tier.begin_token();
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(0, &id, 1, lk, err));
                }
                tier.settle();
                uint64_t free_b = 0, total_b = 0;
                std::string why;
                CHECK(core::device_memory(-1, free_b, total_b, why));
                const int64_t before = tier.slots();
                const uint64_t want = (free_b > tier.free_floor() ? free_b - tier.free_floor() : 0) + sp.lend_segment;
                CHECK(tier.lend(want));
                CHECK(tier.slots() < before);
                int kept0 = 0, ram_kept = 0;
                for (int e = 0; e < kExperts; ++e) kept0 += tier.locate(0, e).dev != nullptr;
                for (int e : ram_only) ram_kept += tier.locate(0, e).dev != nullptr;
                CHECK(ram_kept == std::min<int>((int) ram_only.size(), kept0));
                CHECK(tier.reclaim(err, /*restore=*/true));
                CHECK(tier.slots() == before);
            }
        }
    }

    // 4c. ExpertTier::tune_share preserves explicit asymmetric per-card peer_reserves_mib (both tight and loose).
    if (n_dev >= 2) {
        uint64_t free1 = 0, total1 = 0;
        std::string why1;
        CHECK(cudaSetDevice(1) == cudaSuccess);
        const bool mem1_ok = core::device_memory(-1, free1, total1, why1);
        CHECK(cudaSetDevice(0) == cudaSuccess);
        constexpr uint64_t kShareStride = 4ull << 20;
        constexpr int kShareTokens = 4096;
        prefill::PeerShare::Dims ref_base;
        ref_base.n_embd = kDim;
        ref_base.n_ff = kDim;
        ref_base.group_bytes = (size_t) kShareStride * (size_t) ref_base.launch_experts;
        ref_base.act_bytes = prefill::mmq::q8_bytes(kShareTokens, kDim);
        ref_base.max_tokens = kShareTokens;
        ref_base.max_rows = (int64_t) kShareTokens * 4;
        ref_base.n_expert = kExperts;
        const uint64_t base_peer = prefill::PeerShare::peer_bytes(ref_base);
        // Leave enough room for open_plain + base PeerShare + peer slots, with < acc_keep (84 MiB) above tight_mib.
        const uint64_t headroom = base_peer + (64ull << 20) + (uint64_t) kExperts * one_each;
        if (mem1_ok && free1 > headroom + (256ull << 20)) {
            const int tight_mib = (int) ((free1 - headroom) >> 20);

            int tight_cap = 0, loose_cap = 0;
            // Tight per-card reserve {tight_mib, 64} with small scalar default 64: must not grow above base_peer.
            {
                core::ExpertTierSpec sp = make_spec(0, /*keep_homes=*/false, "peer-reserve-tight");
                sp.diag_tier_ram = kExperts;
                sp.diag_tier_vram = 4;
                sp.share_stride = kShareStride;
                sp.share_max_tokens = kShareTokens;
                sp.peer_reserve_mib = 64;
                sp.peer_reserves_mib = {tight_mib, 64};
                sp.gpus.mode = program::GpuMode::Peer;
                sp.gpus.cards.resize(2);
                sp.gpus.cards[0].device = 0;
                sp.gpus.cards[1].device = 1;
                auto tier_p = std::make_unique<core::ExpertTier>(sp); auto& tier = *tier_p;
                core::LoadPlan plan;
                core::ExpertTier::Reserve res;
                bool ok = tier.open(res, h_rows, plan, err);
                if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
                if (!ok) std::fprintf(stderr, "peer-reserve-tight: %s\n", err.c_str());
                CHECK(ok);
                if (ok && tier.peer_share()) {
                    const prefill::PeerShare::Dims& td = tier.peer_share()->dims();
                    const uint64_t tight_bytes = (uint64_t) tight_mib << 20;
                    CHECK(td.peer_reserve_bytes == tight_bytes);
                    CHECK(prefill::PeerShare::peer_bytes(td) <= base_peer);
                    uint64_t f_after = 0, t_after = 0;
                    CHECK(cudaSetDevice(1) == cudaSuccess);
                    CHECK(core::device_memory(-1, f_after, t_after, why1));
                    CHECK(cudaSetDevice(0) == cudaSuccess);
                    CHECK(f_after >= tight_bytes);
                    // Any dynamic staging estimated by stage_capacity must fit strictly above tight_bytes.
                    tight_cap = tier.peer_share()->stage_capacity(kShareTokens);
                    const int rpb = td.stage_experts > 0 ? td.stage_experts : td.launch_experts;
                    const int extra_bufs = std::max(0, tight_cap / rpb - td.stage_bufs);
                    CHECK((uint64_t) extra_bufs * (uint64_t) td.group_bytes <= f_after - tight_bytes);
                }
            }
            // Flipped asymmetric list {64, tight_mib} with high scalar default tight_mib: peer 0 uses 64 MiB and grows.
            {
                core::ExpertTierSpec sp = make_spec(0, /*keep_homes=*/false, "peer-reserve-loose");
                sp.diag_tier_ram = kExperts;
                sp.diag_tier_vram = 4;
                sp.share_stride = kShareStride;
                sp.share_max_tokens = kShareTokens;
                sp.peer_reserve_mib = tight_mib;
                sp.peer_reserves_mib = {64, tight_mib};
                sp.gpus.mode = program::GpuMode::Peer;
                sp.gpus.cards.resize(2);
                sp.gpus.cards[0].device = 0;
                sp.gpus.cards[1].device = 1;
                auto tier_p = std::make_unique<core::ExpertTier>(sp); auto& tier = *tier_p;
                core::LoadPlan plan;
                core::ExpertTier::Reserve res;
                bool ok = tier.open(res, h_rows, plan, err);
                if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
                if (!ok) std::fprintf(stderr, "peer-reserve-loose: %s\n", err.c_str());
                CHECK(ok);
                if (ok && tier.peer_share()) {
                    const prefill::PeerShare::Dims& td = tier.peer_share()->dims();
                    CHECK(td.peer_reserve_bytes == (64ull << 20));
                    CHECK(prefill::PeerShare::peer_bytes(td) > base_peer);
                    CHECK(td.stage_bufs == 4 && td.launch_rows == 4096);
                    uint64_t f_after = 0, t_after = 0;
                    CHECK(cudaSetDevice(1) == cudaSuccess);
                    CHECK(core::device_memory(-1, f_after, t_after, why1));
                    CHECK(cudaSetDevice(0) == cudaSuccess);
                    CHECK(f_after >= (64ull << 20));
                    loose_cap = tier.peer_share()->stage_capacity(kShareTokens);
                    CHECK(tight_cap < loose_cap);
                }
            }
        }
    }
