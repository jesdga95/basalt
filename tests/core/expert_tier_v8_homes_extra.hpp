// tests/core/expert_tier_v8_homes_extra.hpp - sections 6-8 of expert_tier_v8_homes_test.cpp
#pragma once

namespace {

inline void run_v8_homes_extra_tests(int n_dev, int fd, const std::string& path, const std::vector<uint8_t>& data,
                                     const std::vector<core::ExpertTierSpec::Layer>& layers,
                                     const kernels::NativeExpertLayout& l_xl, const kernels::NativeExpertLayout& l_md,
                                     const kernels::NativeExpertLayout& l_sm, float* h_rows) {
    // 6. Non-spilling main-card homes with fetch_scratch: repeated RAM misses served through scratch still reach
    //    promote_pinned() and claim cold main-card homes instead of staying permanently evicted once lk.fetched is set.
    {
        core::ExpertTierSpec s8;
        s8.area = "basalt test";
        s8.name = "test-v8-homes-scratch-promote";
        s8.n_layers = kLayers;
        s8.n_expert = kExperts;
        s8.top_k = 4;
        s8.n_embd = kDim;
        s8.n_ff = kDim;
        s8.layers = layers;
        s8.path = path;
        s8.fd = fd;
        s8.range = core::FileRange(path, 0, data.size());
        s8.diag_tier_vram = 24;
        s8.diag_tier_ram = 24;
        s8.keep_homes = true;   // homes_.main = 24, homes_.ram = 24, homes_.file = 0, home_swaps_ = true
        s8.fetch_scratch = 4;
        s8.admit_uses = 2;
        s8.admit_margin = 2;
        s8.victim_half_life = 64;
        auto tier8 = std::make_unique<core::ExpertTier>(s8);
        core::LoadPlan plan8;
        core::ExpertTier::Reserve res8;
        std::string err;
        bool ok = tier8->open(res8, h_rows, plan8, err);
        if (ok) {
            core::Loader loader8;
            ok = loader8.run(plan8, err) && tier8->attach(err);
        }
        if (!ok) std::fprintf(stderr, "%s: %s\n", s8.name.c_str(), err.c_str());
        CHECK(ok);
        if (ok) {
            CHECK(tier8->spill().experts == 0);
            // Route two RAM misses (expert 25 SM and expert 24 XL) beside two resident homes so adaptive_bus_count
            // fetches 1 of 2 misses per layer; mixed-rate ordering picks the smaller SM miss (25) for fetch_scratch
            // on both tokens while leaving XL (24) on the CPU. Without home promotion on scratch fetches, expert 25
            // stays off the card because promote() skips lk.fetched entries.
            const int32_t ids[4] = {1, 2, 25, 24};
            int fetched_25 = 0;
            for (int t = 0; t < 2 && ok; ++t) {
                tier8->begin_token(1);
                for (int l = 0; l < kLayers && ok; ++l) {
                    core::ExpertTier::Lookup lk;
                    tier8->pump(l, 0);
                    ok = tier8->lookup(l, ids, 4, lk, err);
                    CHECK(ok);
                    if (!ok) break;
                    const int nf = tier8->fetch(l, lk);
                    if (lk.fetched[2]) ++fetched_25;
                    if (nf > 0) {
                        ok = tier8->await_fetch(nullptr, err);
                        CHECK(ok);
                        tier8->release_fetch(nullptr);
                    }
                    tier8->promote(l, lk);
                    tier8->mark_gap(nullptr);
                    tier8->pump(-1, 3);
                }
            }
            tier8->settle();
            CHECK(ok && fetched_25 == 2 * kLayers);
            std::vector<uint8_t> buf(l_xl.bytes);
            for (int l = 0; l < kLayers; ++l) {
                // Both sides of each swap must survive reuse of the scratch banks by the next layers.
                const auto& ly = layers[(size_t) l];
                for (int e = 0; e < kExperts; ++e) {
                    const auto src = tier8->locate(l, e);
                    if (e == 25) CHECK(src.dev != nullptr);
                    CHECK((src.dev != nullptr) + (src.pinned != nullptr) == 1);
                    const uint64_t sz = ly.expert_bytes[(size_t) e];
                    const uint8_t* want = data.data() + ly.offset + ly.expert_offset[(size_t) e];
                    if (src.dev) {
                        CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                        CHECK(std::memcmp(buf.data(), want, sz) == 0);
                    } else if (src.pinned) {
                        CHECK(std::memcmp(src.pinned, want, sz) == 0);
                    }
                }
            }
            std::printf("expert_tier_v8_homes_test: %s ok (fetched_25=%d, promoted expert 25 into main-card homes)\n",
                        s8.name.c_str(), fetched_25);
        }
    }

    // 7. fetch_rows(layer, lk, start, warm): CSR token-multiplicity ordering takes priority over per-expert blob size
    //    on wide decode windows, while read-ahead warm experts stay on the CPU pool.
    {
        core::ExpertTierSpec s9;
        s9.area = "basalt test";
        s9.name = "v8-fetch-rows-multiplicity";
        s9.n_layers = kLayers;
        s9.n_expert = kExperts;
        s9.top_k = 4;
        s9.n_embd = kDim;
        s9.n_ff = kDim;
        s9.layers = layers;
        s9.path = path;
        s9.fd = fd;
        s9.range = core::FileRange(path, 0, data.size());
        s9.diag_tier_vram = 24;
        s9.diag_tier_ram = 24;
        s9.keep_homes = true;
        s9.fetch_scratch = 8;
        auto tier9 = std::make_unique<core::ExpertTier>(s9);
        core::LoadPlan plan9;
        core::ExpertTier::Reserve res9;
        std::string err;
        bool ok9 = tier9->open(res9, h_rows, plan9, err);
        if (ok9) {
            core::Loader loader9;
            ok9 = loader9.run(plan9, err) && tier9->attach(err);
        }
        if (!ok9) std::fprintf(stderr, "%s: %s\n", s9.name.c_str(), err.c_str());
        CHECK(ok9);
        if (ok9) {
            // 24 and 32 are XL RAM experts; 25 and 26 are SM RAM experts.
            CHECK(layers[0].expert_bytes[24] == l_xl.bytes && layers[0].expert_bytes[32] == l_xl.bytes);
            CHECK(layers[0].expert_bytes[25] == l_sm.bytes && layers[0].expert_bytes[26] == l_sm.bytes);
            const int32_t ids[4] = {24, 25, 26, 32};

            // (a) Without warm: nt = {4, 1, 1, 3} -> the two multi-token XL experts beat the smaller 1-token SM ones.
            tier9->begin_token(4);
            core::ExpertTier::Lookup lk1;
            CHECK(tier9->lookup(0, ids, 4, lk1, err));
            const int start1[5] = {0, 4, 5, 6, 9};
            const int nf1 = tier9->fetch_rows(0, lk1, start1);
            CHECK(nf1 == 2);
            CHECK(lk1.fetched[0] && !lk1.fetched[1] && !lk1.fetched[2] && lk1.fetched[3]);
            CHECK(lk1.dev[0] != nullptr && lk1.host[1] != nullptr && lk1.host[2] != nullptr && lk1.dev[3] != nullptr);
            CHECK(tier9->await_fetch(nullptr, err));
            tier9->release_fetch(nullptr);
            tier9->settle();

            // (b) With warm = {24}: warmed expert 24 stays on the CPU pool; next-highest nt (25, nt=3) is fetched.
            tier9->begin_token(4);
            core::ExpertTier::Lookup lk2;
            CHECK(tier9->lookup(0, ids, 4, lk2, err));
            const int start2[5] = {0, 4, 7, 8, 9};
            const std::vector<int> warm = {24};
            const int nf2 = tier9->fetch_rows(0, lk2, start2, &warm);
            CHECK(nf2 >= 1 && nf2 <= 2);
            CHECK(!lk2.fetched[0] && lk2.host[0] != nullptr);
            CHECK(lk2.fetched[1] && lk2.dev[1] != nullptr);
            CHECK(tier9->await_fetch(nullptr, err));
            tier9->release_fetch(nullptr);
            tier9->settle();
            std::printf("expert_tier_v8_homes_test: fetch_rows multiplicity & warm exclusion ok (nf1=%d nf2=%d)\n",
                        nf1, nf2);
        }
    }

    // 8. Dual-GPU compact v8 peer home swaps: repeated RAM misses across all 3 size classes swap into GPU 1
    //    while preserving home exclusivity and bit-exact payloads for every expert in every layer.
    if (n_dev >= 2) {
        size_t f1 = 0, t1 = 0; cudaSetDevice(1); const bool mem1_ok = cudaMemGetInfo(&f1, &t1) == cudaSuccess; cudaSetDevice(0);
        const int64_t f1_mib = (int64_t) (f1 >> 20);
        if (mem1_ok && f1_mib > 64) {
            core::ExpertTierSpec s10;
            s10.area = "basalt test"; s10.name = "test-v8-peer-compact-swaps";
            s10.n_layers = kLayers; s10.n_expert = kExperts; s10.top_k = 4; s10.n_embd = kDim; s10.n_ff = kDim;
            s10.layers = layers; s10.path = path; s10.fd = fd; s10.range = core::FileRange(path, 0, data.size());
            s10.diag_tier_vram = 12; s10.diag_tier_ram = kExperts; s10.keep_homes = true; s10.fetch_scratch = 4;
            s10.admit_margin = 2; s10.victim_half_life = 64; s10.peer_reserve_mib = (int) (f1_mib - 20);
            s10.gpus.mode = program::GpuMode::Peer; s10.gpus.cards.resize(2);
            s10.gpus.cards[0].device = 0; s10.gpus.cards[1].device = 1;
            auto tier10 = std::make_unique<core::ExpertTier>(s10);
            core::LoadPlan plan10; core::ExpertTier::Reserve res10; std::string err;
            bool ok10 = tier10->open(res10, h_rows, plan10, err);
            if (ok10) { core::Loader loader10; ok10 = loader10.run(plan10, err) && tier10->attach(err); }
            if (!ok10) std::fprintf(stderr, "%s: %s\n", s10.name.c_str(), err.c_str());
            CHECK(ok10);
            if (ok10 && tier10->peer_homes() > 0 && tier10->peer_homes() < kExperts - tier10->main_card_homes()) {
                CHECK(tier10->peer_compact() && tier10->spill().experts == 0);
                std::vector<int> init_peer, ram_by_sz[3];
                for (int e = 0; e < kExperts; ++e) {
                    const auto src = tier10->locate(0, e);
                    if (src.peer) init_peer.push_back(e);
                    else if (src.pinned && !src.dev) {
                        const uint64_t sz = layers[0].expert_bytes[(size_t) e];
                        ram_by_sz[sz == l_xl.bytes ? 0 : (sz == l_md.bytes ? 1 : 2)].push_back(e);
                    }
                }
                CHECK(!init_peer.empty() && !ram_by_sz[0].empty() && !ram_by_sz[1].empty() && !ram_by_sz[2].empty());
                for (int t = 0; t < 40 && ok10; ++t) {
                    tier10->begin_token(1);
                    for (int l = 0; l < kLayers && ok10; ++l) {
                        int32_t ids[4];
                        if (t < 12) { for (int k = 0; k < 4; ++k) ids[k] = ((t % 3) * 4 + k) % tier10->main_card_homes(); }
                        else {
                            ids[0] = t % tier10->main_card_homes();
                            for (int s = 0; s < 3; ++s) ids[s + 1] = ram_by_sz[s][(size_t) ((t / 4) % ram_by_sz[s].size())];
                        }
                        core::ExpertTier::Lookup lk; tier10->pump(l, 0);
                        ok10 = tier10->lookup(l, ids, 4, lk, err);
                        if (!ok10) break;
                        if (tier10->fetch(l, lk) > 0) { ok10 = tier10->await_fetch(nullptr, err); tier10->release_fetch(nullptr); }
                        tier10->promote(l, lk); tier10->mark_gap(nullptr); tier10->pump(-1, 6);
                    }
                }
                tier10->settle(); CHECK(ok10 && !tier10->tier_failed());
                int moved_in = 0, moved_out = 0;
                for (int s = 0; s < 3; ++s) for (int e : ram_by_sz[s]) if (tier10->locate(0, e).peer) ++moved_in;
                for (int e : init_peer) if (!tier10->locate(0, e).peer) ++moved_out;
                CHECK(moved_in > 0 && moved_out > 0);
                std::vector<uint8_t> buf(l_xl.bytes);
                for (int l = 0; l < kLayers; ++l) {
                    const auto& ly = layers[(size_t) l]; int n_peer_now = 0;
                    for (int e = 0; e < kExperts; ++e) {
                        const auto src = tier10->locate(l, e);
                        CHECK((src.dev != nullptr) + (src.peer != nullptr) + (src.pinned != nullptr) == 1);
                        const uint64_t sz = ly.expert_bytes[(size_t) e];
                        const uint8_t* want = data.data() + ly.offset + ly.expert_offset[(size_t) e];
                        if (src.dev) { CHECK(cudaMemcpy(buf.data(), src.dev, sz, cudaMemcpyDeviceToHost) == cudaSuccess && std::memcmp(buf.data(), want, sz) == 0); }
                        else if (src.peer) { ++n_peer_now; cudaSetDevice(1); CHECK(cudaMemcpy(buf.data(), src.peer, sz, cudaMemcpyDeviceToHost) == cudaSuccess); cudaSetDevice(0); CHECK(std::memcmp(buf.data(), want, sz) == 0); }
                        else if (src.pinned) { CHECK(std::memcmp(src.pinned, want, sz) == 0); }
                    }
                    CHECK(n_peer_now == tier10->peer_homes());
                }
                std::printf("expert_tier_v8_homes_test: %s ok (peer_homes=%d, moved_in=%d, moved_out=%d)\n", s10.name.c_str(), tier10->peer_homes(), moved_in, moved_out);
            }
        }
    }
}

}  // namespace
