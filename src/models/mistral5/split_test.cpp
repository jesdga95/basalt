// src/models/mistral5/split_test.cpp - host tests of split planning: the blocks' ranges, bytes and cells, the local MoE
// and state indices, the cut's refusals and flags, and the room and need accounting, over synthetic geometries.
#include "basalt/kernels/mx_vhead.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/split_plan.hpp"
#include "models/mistral5/split_graph.hpp"
#include "models/mistral5/split_run.hpp"
#include "models/mistral5/split_test_fixtures.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {
void test_index_helpers() {
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);    // 0: Gdp, MoE 0
    add_block(g, Kind::Sdsa, false);  // 1: Sdsa
    add_block(g, Kind::Gdp, false);   // 2: Gdp
    add_block(g, Kind::Sdsa, true);   // 3: Sdsa, MoE 1
    add_block(g, Kind::Mlp, false);   // 4: dense MLP
    add_block(g, Kind::Gdp, true);    // 5: Gdp, MoE 2
    const std::vector<int> first = {0, 2, 4};
    const int blocks = (int) g.blocks.size();

    const BlockRange r0 = card_block_range(first, blocks, 0), r1 = card_block_range(first, blocks, 1);
    const BlockRange r2 = card_block_range(first, blocks, 2);
    check(r0.begin == 0 && r0.end == 2 && r1.begin == 2 && r1.end == 4 && r2.begin == 4 && r2.end == 6,
          "card_block_range gives each card its contiguous range");
    check(block_owner(first, blocks, 0) == 0 && block_owner(first, blocks, 1) == 0 && block_owner(first, blocks, 2) == 1 &&
              block_owner(first, blocks, 3) == 1 && block_owner(first, blocks, 4) == 2 && block_owner(first, blocks, 5) == 2 &&
              block_owner(first, blocks, 6) == -1,
          "block_owner maps every block to its card, on both sides of each cut boundary");

    check(moe_lo_of(g, first, 0) == 0 && moe_lo_of(g, first, 1) == 1 && moe_lo_of(g, first, 2) == 2, "moe_lo_of per card");
    check(tier_block_layers(g, first, 0) == 1 && tier_block_layers(g, first, 1) == 1 && tier_block_layers(g, first, 2) == 1,
          "tier_block_layers per card");
    check(tier_layers_of(g, first, 0, false) == 1 && tier_layers_of(g, first, 0, true) == 2 &&
              tier_layers_of(g, first, 1, true) == 1 && tier_layers_of(g, first, 2, true) == 1,
          "tier_layers_of adds the MTP layer on card 0 only");
    check(tier_layer_of_block(g, first, 0) == 0 && tier_layer_of_block(g, first, 3) == 0 &&
              tier_layer_of_block(g, first, 5) == 0 && tier_layer_of_block(g, first, 1) == -1,
          "tier_layer_of_block gives each block's local tier layer");
    check(moe_local(g, first, 0) == 0 && moe_local(g, first, 1) == 0 && moe_local(g, first, 2) == 0 &&
              moe_local(g, first, 3) == -1,
          "moe_local maps each global MoE layer to its card's local layer");
    check(mtp_tier_layer(g, first) == 1, "the MTP layer follows card 0's block MoE layers");

    check(gdp_lo_of(g, first, 0) == 0 && gdp_lo_of(g, first, 1) == 1 && gdp_lo_of(g, first, 2) == 2 &&
              gdp_n_of(g, first, 0) == 1 && gdp_n_of(g, first, 1) == 1 && gdp_n_of(g, first, 2) == 1,
          "the Gdp state ranges are contiguous and cover every layer");
    check(sdsa_lo_of(g, first, 0) == 0 && sdsa_lo_of(g, first, 1) == 1 && sdsa_lo_of(g, first, 2) == 2 &&
              sdsa_n_of(g, first, 0) == 1 && sdsa_n_of(g, first, 1) == 1 && sdsa_n_of(g, first, 2) == 0,
          "the Sdsa cache ranges are contiguous and cover every layer");

    const uint64_t total_cells = cell_bytes(g, KvFmt::Fp8, true);
    const uint64_t sum = cell_bytes_for_card(g, KvFmt::Fp8, true, r0.begin, r0.end) +
                         cell_bytes_for_card(g, KvFmt::Fp8, false, r1.begin, r1.end) +
                         cell_bytes_for_card(g, KvFmt::Fp8, false, r2.begin, r2.end);
    check(sum == total_cells, "per-card cell bytes sum to the single-card cell_bytes");
    check(cell_sizes_for_card(g, KvFmt::Fp8, true, r0.begin, r0.end).size() == 4 &&
              cell_sizes_for_card(g, KvFmt::Fp8, false, r1.begin, r1.end).size() == 2 &&
              cell_sizes_for_card(g, KvFmt::Fp8, false, r2.begin, r2.end).empty() &&
              cell_bytes_for_card(g, KvFmt::Fp8, false, 10, 20) == 0,
          "cell_sizes_for_card lists a card's sparse caches, the MTP block's only with mtp, and is empty when none");
    check(cell_bytes_for_card(g, KvFmt::Int8, true, 0, blocks) == cell_bytes(g, KvFmt::Int8, true),
          "cell_bytes_for_card at the whole range equals cell_bytes");
}

void test_block_bytes() {
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);
    add_block(g, Kind::Sdsa, false);
    add_block(g, Kind::Mlp, false);
    Pack p = make_pack(g, 1234);
    add_tensor(p, "blk.0.attn_norm", 56);
    add_tensor(p, "blk.0.moe_norm", 78);
    add_tensor(p, "blk.10.ffn_up", 9999);
    check(block_weight_bytes(p, g.blocks[0]) == 1234 + 56 + 78, "block_weight_bytes sums the block's blk.<layer>.* tensors");
    check(block_weight_bytes(p, g.blocks[1]) == 1234, "block_weight_bytes does not take a longer layer number's tensors");
    const uint64_t cell = ((kv_row_bytes(KvFmt::Fp8) + 15) / 16 * 16) + ((kIdxRowBytes + 15) / 16 * 16);
    check(block_kv_state_bytes(g, KvFmt::Fp8, g.blocks[1], 2048, 3) == cell * 2048,
          "an Sdsa block's cells scale with the context");
    const uint64_t dp1 = block_kv_state_bytes(g, KvFmt::Fp8, g.blocks[0], 2048, 1);
    const uint64_t dp2 = block_kv_state_bytes(g, KvFmt::Fp8, g.blocks[0], 2048, 2);
    check(dp1 > 0 && dp2 == 2 * dp1, "a Gdp block's state is kept per slot");
    check(block_kv_state_bytes(g, KvFmt::Fp8, g.blocks[2], 2048, 2) == 0, "a dense MLP block has no cache or state");
}

void test_plan_maps_and_accounting() {
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);    // 0
    add_block(g, Kind::Sdsa, false);  // 1
    add_block(g, Kind::Gdp, true);    // 2
    add_block(g, Kind::Sdsa, false);  // 3
    add_block(g, Kind::Mlp, false);   // 4
    add_block(g, Kind::Gdp, true);    // 5
    Pack pack = make_pack(g, kBlockBytes);
    add_tensor(pack, "token_embd", 1 * kMiB);
    add_tensor(pack, "output", 2 * kMiB);
    add_tensor(pack, "output_norm", 4096);
    add_tensor(pack, "readout", 12);
    add_tensor(pack, "mtp.enorm", 4096);
    add_tensor(pack, "mtp.eh_proj", 1 * kMiB);

    const int cards_n = 3;
    const auto cards = make_cards(cards_n, 8 * kGiB);
    const model::LoadRequest req = equal_request(cards_n);
    const int64_t ctx = 1024;
    const int slots = 2;
    const int reserve_mib = 256;
    const SplitPlan pl = plan_for(pack, g, req, KvFmt::Fp8, ctx, slots, 0, true, 8 * kGiB, cards, false, reserve_mib);
    check(pl.ok(), "a 3-card split plans");
    if (!pl.ok()) return;
    check(ranges_cover(pl, (int) g.blocks.size(), cards_n), "the card ranges cover all blocks without overlap");
    check(pl.spec.layer.size() == g.blocks.size() && pl.spec.fixed.size() == (size_t) cards_n &&
              plan_for(pack, g, req, KvFmt::Fp8, ctx, slots, 0, true, 8 * kGiB, cards, false, reserve_mib).room.size() ==
                  (size_t) cards_n,
          "the spec has a layer per block and fixed, room and need per card");

    bool need_ok = pl.cut.need.size() == (size_t) cards_n;
    for (int c = 0; c < cards_n && need_ok; ++c) {
        uint64_t need = pl.spec.fixed[(size_t) c];
        for (int l = pl.block_begin[(size_t) c]; l < pl.block_end[(size_t) c]; ++l) need += pl.spec.layer[(size_t) l];
        need_ok = pl.cut.need[(size_t) c] == need;
    }
    check(need_ok, "each card's need is its fixed bytes plus its blocks' layers");

    const uint64_t keep0 = kSplitMargin + (uint64_t) reserve_mib * kMiB;
    check(pl.room[0] == 8 * kGiB - keep0 && pl.room[1] == 8 * kGiB - kSplitMargin && pl.room[2] == 8 * kGiB - kSplitMargin &&
              pl.spec.room == pl.room,
          "each card's room is its free memory past the reserve and margin");

    bool layer_ok = true;
    for (int l = 0; l < (int) g.blocks.size(); ++l) {
        const int state_slots = (req.diag_tier_frozen && slots > 1) ? slots : 1;
        const uint64_t want = block_weight_bytes(pack, g.blocks[(size_t) l]) +
                              block_kv_state_bytes(g, KvFmt::Fp8, g.blocks[(size_t) l], ctx, state_slots, kRows);
        layer_ok = layer_ok && pl.spec.layer[(size_t) l] == want;
    }
    check(layer_ok, "a block's layer is its weights plus its cells or state (no experts in this pack)");
    check(pl.spec.fixed[0] > pl.spec.fixed[1] && pl.spec.fixed[1] == pl.spec.fixed[2],
          "card 0's fixed part carries the main card's tensors and the later cards' do not");

    int tier_sum = 0, gdp_sum = 0, sdsa_sum = 0;
    bool maps_ok = true;
    for (int c = 0; c < cards_n; ++c) {
        const std::vector<int> first = pl.cut.first;
        const BlockRange r = card_block_range(first, (int) g.blocks.size(), c);
        maps_ok = maps_ok && r.begin == pl.block_begin[(size_t) c] && r.end == pl.block_end[(size_t) c] &&
                  moe_lo_of(g, first, c) == pl.moe_lo[(size_t) c] &&
                  tier_block_layers(g, first, c) == pl.tier_n[(size_t) c] &&
                  gdp_lo_of(g, first, c) == pl.gdp_lo[(size_t) c] && gdp_n_of(g, first, c) == pl.gdp_n[(size_t) c] &&
                  sdsa_lo_of(g, first, c) == pl.sdsa_lo[(size_t) c] && sdsa_n_of(g, first, c) == pl.sdsa_n[(size_t) c];
        tier_sum += pl.tier_n[(size_t) c];
        gdp_sum += pl.gdp_n[(size_t) c];
        sdsa_sum += pl.sdsa_n[(size_t) c];
    }
    check(maps_ok, "the plan stores each card's ranges and local index bases");
    check(tier_sum == g.n_moe && gdp_sum == g.gdp_layers() && sdsa_sum == g.sdsa_layers(),
          "the per-card MoE, Gdp and Sdsa counts partition the model's layers");
    check(pl.tier_n[0] == mtp_tier_layer(g, pl.cut.first) && tier_layers_of(g, pl.cut.first, 0, true) == pl.tier_n[0] + 1,
          "card 0's tier has its blocks' MoE layers, then the MTP layer");

    // Each global MoE and state index maps once, in block order, to its card's local range.
    bool moe_bijective = true, gdp_bijective = true, sdsa_bijective = true;
    std::vector<int> moe_seen((size_t) g.n_moe, 0), gdp_seen((size_t) g.gdp_layers(), 0), sdsa_seen((size_t) g.sdsa_layers(), 0);
    int gdp_at = 0, sdsa_at = 0;
    for (int b = 0; b < (int) g.blocks.size(); ++b) {
        const int card = block_owner(pl.cut.first, (int) g.blocks.size(), b);
        const Block& blk = g.blocks[(size_t) b];
        if (blk.moe >= 0) {
            const int local = tier_layer_of_block(g, pl.cut.first, b);
            moe_bijective = moe_bijective && card >= 0 && local == blk.moe - pl.moe_lo[(size_t) card] && local >= 0 &&
                            local < pl.tier_n[(size_t) card] && moe_local(g, pl.cut.first, blk.moe) == local;
            if (blk.moe >= 0 && blk.moe < g.n_moe) moe_seen[(size_t) blk.moe]++;
        }
        if (blk.kind == Kind::Gdp) {
            gdp_bijective = gdp_bijective && card >= 0 && gdp_at >= pl.gdp_lo[(size_t) card] &&
                            gdp_at - pl.gdp_lo[(size_t) card] < pl.gdp_n[(size_t) card];
            if (gdp_at < g.gdp_layers()) gdp_seen[(size_t) gdp_at]++;
            ++gdp_at;
        }
        if (blk.kind == Kind::Sdsa) {
            sdsa_bijective = sdsa_bijective && card >= 0 && sdsa_at >= pl.sdsa_lo[(size_t) card] &&
                             sdsa_at - pl.sdsa_lo[(size_t) card] < pl.sdsa_n[(size_t) card];
            if (sdsa_at < g.sdsa_layers()) sdsa_seen[(size_t) sdsa_at]++;
            ++sdsa_at;
        }
    }
    for (int v : moe_seen) moe_bijective = moe_bijective && v == 1;
    for (int v : gdp_seen) gdp_bijective = gdp_bijective && v == 1;
    for (int v : sdsa_seen) sdsa_bijective = sdsa_bijective && v == 1;
    check(moe_bijective, "the local MoE indices are bijective and follow block order");
    check(gdp_bijective, "the local Gdp state indices are bijective and follow block order");
    check(sdsa_bijective, "the local Sdsa cache indices are bijective and follow block order");

    uint64_t card_cells = 0;
    for (int c = 0; c < cards_n; ++c)
        card_cells += cell_bytes_for_card(g, KvFmt::Fp8, c == 0, pl.block_begin[(size_t) c], pl.block_end[(size_t) c]);
    check(card_cells == cell_bytes(g, KvFmt::Fp8, true), "the plan's per-card cells sum to cell_bytes with the MTP block");
    {
        const SplitPlan b = plan_for(pack, g, req, KvFmt::Fp8, ctx, slots, 32, true, 8 * kGiB, cards, false, reserve_mib);
        check(b.ok() && b.spec.fixed[0] > pl.spec.fixed[0] && b.spec.fixed[1] > pl.spec.fixed[1],
              "batch rows add their shared scratch to every card");
    }

    // Main-card-only bytes: embedding, head, norm, readout, MTP block and drafter.
    {
        Pack q = make_pack(g, kBlockBytes);
        const SplitPlan base = plan_for(q, g, req, KvFmt::Fp8, ctx, slots, 0, false, 8 * kGiB, cards, false, reserve_mib);
        add_tensor(q, "token_embd", 1 * kMiB);
        const SplitPlan pinned = plan_for(q, g, req, KvFmt::Fp8, ctx, slots, 0, false, 8 * kGiB, cards, false, reserve_mib);
        check(pinned.ok() && pinned.spec.fixed[0] == base.spec.fixed[0] && pinned.spec.fixed[1] == base.spec.fixed[1] &&
                  pinned.spec.fixed[2] == base.spec.fixed[2],
              "the pinned embedding adds nothing to any card's fixed part");
        add_tensor(q, "output", 2 * kMiB);
        const SplitPlan emb = plan_for(q, g, req, KvFmt::Fp8, ctx, slots, 0, false, 8 * kGiB, cards, false, reserve_mib);
        check(emb.ok() && emb.spec.fixed[0] == base.spec.fixed[0] + 2 * kMiB &&
                  emb.spec.fixed[1] == base.spec.fixed[1] && emb.spec.fixed[2] == base.spec.fixed[2],
              "the head bytes add to card 0's fixed part only");
        const SplitPlan mtp = plan_for(q, g, req, KvFmt::Fp8, ctx, slots, 0, true, 8 * kGiB, cards, false, reserve_mib);
        check(mtp.ok() && mtp.spec.fixed[0] > emb.spec.fixed[0] && mtp.spec.fixed[1] == emb.spec.fixed[1],
              "the MTP block and drafter bytes add to card 0's fixed part only");
        add_tensor(q, "mtp.eh_proj", 1 * kMiB);
        const SplitPlan mtp2 = plan_for(q, g, req, KvFmt::Fp8, ctx, slots, 0, true, 8 * kGiB, cards, false, reserve_mib);
        check(mtp2.ok() && mtp2.spec.fixed[0] == mtp.spec.fixed[0] + 1 * kMiB && mtp2.spec.fixed[1] == mtp.spec.fixed[1],
              "the MTP weights add to card 0's fixed part only");
    }

    // Vision room is card 0's.
    {
        Geometry gv = g;
        gv.vision = true;
        gv.v_layers = 2;
        gv.v_width = 768;
        gv.v_ff = 2048;
        gv.v_heads = 12;
        gv.v_patch = 14;
        gv.v_image = 1540;
        gv.v_merge = 2;
        const Pack q = make_pack(gv, 1024 * kMiB);
        model::LoadRequest no_vis = req;
        no_vis.vision = false;
        const SplitPlan p0 = plan_for(q, gv, no_vis, KvFmt::Fp8, ctx, slots, 0, false, 8 * kGiB, cards, false, reserve_mib);
        model::LoadRequest vis = req;
        vis.vision = true;
        const SplitPlan p1 = plan_for(q, gv, vis, KvFmt::Fp8, ctx, slots, 0, false, 8 * kGiB, cards, false, reserve_mib);
        check(p0.ok() && p1.ok() && p1.spec.fixed[0] > p0.spec.fixed[0] && p1.spec.fixed[1] == p0.spec.fixed[1] &&
                  p1.spec.fixed[2] == p0.spec.fixed[2],
              "the vision room adds to card 0's fixed part only");
    }
    // The dense adapter table is charged once to each distinct physical device.
    {
        const uint64_t dense = 3 * kMiB;
        const std::vector<uint64_t> free = equal_free(cards_n, 8 * kGiB);
        const SplitPlan zero = split_spec_of(pack, g, req, KvFmt::Fp8, ctx, slots, 0, true, free, cards, false, reserve_mib);
        const SplitPlan with = split_spec_of(pack, g, req, KvFmt::Fp8, ctx, slots, 0, true, free, cards, false, reserve_mib, dense);
        bool fixed_ok = with.ok() && with.spec.fixed.size() == (size_t) cards_n;
        for (int c = 0; c < cards_n && fixed_ok; ++c)
            fixed_ok = with.spec.fixed[(size_t) c] == zero.spec.fixed[(size_t) c] + dense &&
                       with.cut.need[(size_t) c] == zero.cut.need[(size_t) c] + dense;
        check(fixed_ok, "a dense adapter table adds its bytes once to every distinct device's fixed part and need");
        check(zero.spec.fixed == pl.spec.fixed && zero.cut.need == pl.cut.need && zero.cut.first == pl.cut.first,
              "the default zero adapter_dense leaves the split plan unchanged");

        std::vector<model::GpuCards::Card> dup = make_cards(2, 8 * kGiB);
        dup[1].device = dup[0].device;
        model::LoadRequest req2 = equal_request(2);
        req2.gpus.diag_cut = 3;
        const std::vector<uint64_t> free2 = equal_free(2, 8 * kGiB);
        const SplitPlan dup0 = split_spec_of(pack, g, req2, KvFmt::Fp8, ctx, 1, 0, true, free2, dup, false, reserve_mib);
        const SplitPlan dup1 = split_spec_of(pack, g, req2, KvFmt::Fp8, ctx, 1, 0, true, free2, dup, false, reserve_mib, dense);
        check(dup1.ok() && dup1.spec.fixed[0] == dup0.spec.fixed[0] + dense &&
                  dup1.spec.fixed[1] == dup0.spec.fixed[1] &&
                  dup1.cut.need[0] == dup0.cut.need[0] + dense && dup1.cut.need[1] == dup0.cut.need[1],
              "a duplicate device (--diag-gpu-same) pays the adapter table once");
        check(dup0.cut.first == dup1.cut.first, "the duplicate-device cut is unchanged by the adapter table");

        // Distinct original devices with --diag-gpu-same: both parts run on cards[0]'s
        // device, so the adapter table is charged once, on card 0 only.
        {
            const std::vector<model::GpuCards::Card> distinct = make_cards(2, 8 * kGiB);
            model::LoadRequest same_req = equal_request(2);
            same_req.gpus.diag_same = true;
            same_req.gpus.diag_cut = 3;
            const SplitPlan same0 = split_spec_of(pack, g, same_req, KvFmt::Fp8, ctx, 1, 0, true, free2, distinct, true, reserve_mib);
            const SplitPlan same1 = split_spec_of(pack, g, same_req, KvFmt::Fp8, ctx, 1, 0, true, free2, distinct, true, reserve_mib, dense);
            check(same1.ok() && same1.spec.fixed[0] == same0.spec.fixed[0] + dense && same1.spec.fixed[1] == same0.spec.fixed[1] &&
                  same1.cut.need[0] == same0.cut.need[0] + dense && same1.cut.need[1] == same0.cut.need[1] &&
                  (same1.cut.need[0] + same1.cut.need[1]) == (same0.cut.need[0] + same0.cut.need[1]) + dense,
                  "--diag-gpu-same with distinct original devices charges the adapter table once, on the effective device");
        }
        model::GpuCards gpus = req.gpus;
        gpus.cards = cards;
        gpus.mode = program::GpuMode::Split;
        std::vector<model::CardRoom> rooms;
        for (int i = 0; i < cards_n; ++i) {
            model::CardRoom r;
            r.device = cards[(size_t) i].device;
            r.visible = cards[(size_t) i].index;
            r.free = 8 * kGiB;
            r.total = 16 * kGiB;
            rooms.push_back(r);
        }
        model::SplitKv sk;
        model::MemoryPlan mp;
        const model::SplitCut cut = model::plan_split(gpus, rooms, with.spec, sk, mp);
        bool weights_ok = cut.need == with.cut.need && mp.cards.size() == (size_t) cards_n;
        for (int c = 0; c < cards_n && weights_ok; ++c)
            weights_ok = mp.cards[(size_t) c].weights == with.cut.need[(size_t) c];
        check(weights_ok, "model::plan_split reports each card's split need as its weights");
    }
}

void test_refusals_and_flags() {
    Geometry g = base_geometry();
    add_block(g, Kind::Mlp, false);
    add_block(g, Kind::Mlp, false);
    Pack p = make_pack(g, kBlockBytes);

    // Blocks fewer than cards.
    {
        const auto cards = make_cards(3, 8 * kGiB);
        const model::LoadRequest req = equal_request(3);
        const SplitPlan pl = plan_for(p, g, req, KvFmt::Fp8, 1024, 1, 0, false, 8 * kGiB, cards, false, 256);
        check(!pl.ok() && pl.cut.error.find("layers over") != std::string::npos,
              "a cut with fewer blocks than cards is refused");
    }

    // --diag-gpu-cut.
    {
        Geometry g6 = base_geometry();
        for (int i = 0; i < 6; ++i) add_block(g6, Kind::Mlp, false);
        Pack p6 = make_pack(g6, kBlockBytes);
        const auto cards = make_cards(2, 8 * kGiB);
        model::LoadRequest req = equal_request(2);
        req.gpus.diag_cut = 3;
        const SplitPlan pl = plan_for(p6, g6, req, KvFmt::Fp8, 1024, 1, 0, false, 8 * kGiB, cards, false, 256);
        check(pl.ok() && pl.cut.first.size() == 2 && pl.cut.first[0] == 0 && pl.cut.first[1] == 3 &&
                  pl.block_begin.size() == 2 && pl.block_begin[0] == 0 && pl.block_begin[1] == 3 && pl.block_end[0] == 3 &&
                  pl.block_end[1] == 6,
              "--diag-gpu-cut sets the two cards' cut");
        req.gpus.diag_cut = 6;
        const SplitPlan bad = plan_for(p6, g6, req, KvFmt::Fp8, 1024, 1, 0, false, 8 * kGiB, cards, false, 256);
        check(!bad.ok() && bad.cut.error.find("--diag-gpu-cut") != std::string::npos,
              "--diag-gpu-cut past the last block is refused");

        // --diag-gpu-same: one device holds both parts, the cut given by --diag-gpu-cut.
        model::LoadRequest same = equal_request(2);
        same.gpus.diag_cut = 2;
        same.gpus.diag_same = true;
        const SplitPlan ok = plan_for(p6, g6, same, KvFmt::Fp8, 1024, 1, 0, false, 0, cards, true, 256);
        check(ok.ok() && ok.diag_same && ok.cut.first.size() == 2 && ok.cut.first[1] == 2 &&
                  ok.spec.room[0] == std::numeric_limits<uint64_t>::max() &&
                  ok.spec.room[1] == std::numeric_limits<uint64_t>::max() && ok.room[0] == 0 && ok.room[1] == 0,
              "--diag-gpu-same leaves the card fit to the model and takes the given cut");
        model::LoadRequest no_cut = equal_request(2);
        no_cut.gpus.diag_same = true;
        const SplitPlan bad_same = plan_for(p6, g6, no_cut, KvFmt::Fp8, 1024, 1, 0, false, 0, cards, true, 256);
        check(!bad_same.ok() && bad_same.cut.error.find("--diag-gpu-same") != std::string::npos,
              "--diag-gpu-same without --diag-gpu-cut is refused");
    }

    // A gpu-share cut that does not fit its card is refused.
    {
        Geometry g6 = base_geometry();
        for (int i = 0; i < 6; ++i) add_block(g6, Kind::Mlp, false);
        Pack p6 = make_pack(g6, kBlockBytes);
        const auto cards = make_cards(2, 8 * kGiB);
        model::LoadRequest req = equal_request(2);
        std::vector<uint64_t> free = {8 * kGiB, 64 * kMiB};
        const SplitPlan pl = split_spec_of(p6, g6, req, KvFmt::Fp8, 1024, 1, 0, false, free, cards, false, 256);
        check(!pl.ok() && pl.cut.error.find("gpu-mode split:") != std::string::npos &&
                  pl.cut.error.find("card 1") != std::string::npos && pl.cut.error.find("--gpu-share") != std::string::npos &&
                  pl.cut.error.find("--max-context") != std::string::npos && pl.cut.error.find("--max-running") != std::string::npos,
              "a card whose part does not fit its room is refused with its numbers and the settings to lower");
    }
}

void test_equal_six_card_cut() {
    Geometry g = base_geometry();
    for (int i = 0; i < 18; ++i) add_block(g, Kind::Mlp, false);
    Pack p = make_pack(g, kBlockBytes);
    const int cards_n = 6;
    const auto cards = make_cards(cards_n, 8 * kGiB);
    const model::LoadRequest req = equal_request(cards_n);
    const SplitPlan pl = plan_for(p, g, req, KvFmt::Fp8, 1024, 1, 0, false, 8 * kGiB, cards, false, 256);
    check(pl.ok(), "an equal-share 6-card split plans");
    if (!pl.ok()) return;
    bool even = pl.cut.first.size() == (size_t) cards_n;
    for (int c = 0; c < cards_n && even; ++c) {
        const int begin = pl.block_begin[(size_t) c], end = pl.block_end[(size_t) c];
        even = begin == 3 * c && end == 3 * (c + 1);
    }
    check(even, "an equal-share 6-card cut splits 18 blocks evenly, 3 to each card");
}

void test_zero_moe_and_state_cards() {
    Geometry g = base_geometry();
    add_block(g, Kind::Mlp, false);
    add_block(g, Kind::Gdp, false);
    add_block(g, Kind::Sdsa, false);
    add_block(g, Kind::Mlp, false);
    Pack p = make_pack(g, kBlockBytes);
    const int cards_n = 4;
    const auto cards = make_cards(cards_n, 8 * kGiB);
    const model::LoadRequest req = equal_request(cards_n);
    const SplitPlan pl = plan_for(p, g, req, KvFmt::Fp8, 1024, 1, 0, false, 8 * kGiB, cards, false, 256);
    check(pl.ok(), "a 4-card split with cards holding no MoE, Gdp or Sdsa layers plans");
    if (!pl.ok()) return;
    check(ranges_cover(pl, 4, cards_n), "the zero-state split still covers every block");
    bool empty_cards = true, zero_tiers = true;
    int gdp_sum = 0, sdsa_sum = 0;
    for (int c = 0; c < cards_n; ++c) {
        empty_cards = empty_cards && (pl.gdp_n[(size_t) c] == 0 || pl.sdsa_n[(size_t) c] == 0);
        zero_tiers = zero_tiers && pl.tier_n[(size_t) c] == 0 && pl.moe_lo[(size_t) c] == 0;
        gdp_sum += pl.gdp_n[(size_t) c];
        sdsa_sum += pl.sdsa_n[(size_t) c];
        if (pl.sdsa_n[(size_t) c] == 0)
            check(cell_sizes_for_card(g, KvFmt::Fp8, false, pl.block_begin[(size_t) c], pl.block_end[(size_t) c]).empty() &&
                      cell_bytes_for_card(g, KvFmt::Fp8, false, pl.block_begin[(size_t) c], pl.block_end[(size_t) c]) == 0,
                  "a card without sparse attention layers has no cells");
    }
    check(empty_cards, "the split has cards with no state kind");
    check(zero_tiers, "cards without MoE layers have zero tier layers and base 0");
    check(gdp_sum == 1 && sdsa_sum == 1, "the Gdp and Sdsa layers are counted once");
    uint64_t cells = 0;
    for (int c = 0; c < cards_n; ++c)
        cells += cell_bytes_for_card(g, KvFmt::Fp8, false, pl.block_begin[(size_t) c], pl.block_end[(size_t) c]);
    check(cells == cell_bytes(g, KvFmt::Fp8, false), "the zero-state cards' cells sum to cell_bytes");
}

void test_tier_slice_and_slot_bytes() {
    // A split card's layer slice: its block MoE layers in order, then the MTP layer last on card 0.
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);    // 0: MoE 0
    add_block(g, Kind::Sdsa, false);  // 1
    add_block(g, Kind::Gdp, true);    // 2: MoE 1
    add_block(g, Kind::Sdsa, false);  // 3
    add_block(g, Kind::Mlp, false);   // 4
    add_block(g, Kind::Gdp, true);    // 5: MoE 2
    const std::vector<int> first = {0, 2, 4};
    const TierLayerSlice s0 = split_tier_slice(g, first, 0, true, 4);
    const TierLayerSlice s0_no_mtp = split_tier_slice(g, first, 0, false, 4);
    const TierLayerSlice s1 = split_tier_slice(g, first, 1, true, 4);
    const TierLayerSlice s2 = split_tier_slice(g, first, 2, true, 4);
    check(s0.layers == std::vector<int>{0, 3} && s0_no_mtp.layers == std::vector<int>{0} &&
              s1.layers == std::vector<int>{1} && s2.layers == std::vector<int>{2},
          "split_tier_slice gives each card its block MoE layers and card 0 the MTP layer last");
    bool local_map_ok = true;
    for (int l = 0; l < (int) s0.layers.size(); ++l)
        local_map_ok = local_map_ok && tier_moe_layer(g, first, 0, l, true) == s0.layers[(size_t) l];
    for (int l = 0; l < (int) s1.layers.size(); ++l)
        local_map_ok = local_map_ok && tier_moe_layer(g, first, 1, l, true) == s1.layers[(size_t) l];
    for (int l = 0; l < (int) s2.layers.size(); ++l)
        local_map_ok = local_map_ok && tier_moe_layer(g, first, 2, l, true) == s2.layers[(size_t) l];
    check(local_map_ok && tier_moe_layer(g, first, 0, 1, true) == g.n_moe &&
              tier_moe_layer(g, first, 0, 1, false) == -1 && tier_moe_layer(g, first, 1, 1, true) == -1 &&
              tier_moe_layer(g, first, -1, 0, true) == -1,
          "tier_moe_layer maps each local tier layer to its pack expert layer and the MTP layer last on card 0");
    check((int) s0.layers.size() == tier_layers_of(g, first, 0, true) &&
              (int) s0_no_mtp.layers.size() == tier_layers_of(g, first, 0, false) &&
              (int) s1.layers.size() == tier_layers_of(g, first, 1, true) &&
              (int) s2.layers.size() == tier_layers_of(g, first, 2, true),
          "split_tier_slice sizes match tier_layers_of");
    check(s0.weights.empty() && s1.weights.empty() && s2.weights.empty(),
          "split_tier_slice leaves weights empty when the model's layer table does not apply");
    check(split_tier_slice(g, first, -1, true, 4).layers.empty() &&
              split_tier_slice(g, std::vector<int>{}, 0, true, 4).layers.empty(),
          "split_tier_slice rejects an invalid card or cut");

    // A card with no block MoE layers still holds the MTP layer on card 0.
    Geometry gz = base_geometry();
    add_block(gz, Kind::Mlp, false);
    add_block(gz, Kind::Gdp, false);
    const std::vector<int> first_z = {0, 1};
    const TierLayerSlice z0 = split_tier_slice(gz, first_z, 0, true, 1);
    const TierLayerSlice z1 = split_tier_slice(gz, first_z, 1, true, 1);
    check(z0.layers == std::vector<int>{gz.n_moe} && z1.layers.empty(),
          "a card with no block MoE layers gets only the MTP layer on card 0");

    // Per-layer weight slicing over the 29-layer table: card 0's block layers then its MTP entry.
    Geometry gw = base_geometry();
    for (int i = 0; i < 28; ++i) add_block(gw, Kind::Gdp, true);
    const std::vector<int> first_w = {0, 10, 22};
    const TierLayerSlice w0 = split_tier_slice(gw, first_w, 0, true, 29);
    const TierLayerSlice w1 = split_tier_slice(gw, first_w, 1, true, 29);
    const TierLayerSlice w2 = split_tier_slice(gw, first_w, 2, true, 29);
    const TierLayerSlice w0_no_mtp = split_tier_slice(gw, first_w, 0, false, 28);
    check(w0.layers.size() == 11 && w0.layers.back() == gw.n_moe && w0.weights.size() == 11 &&
              w0.weights.front() == 1.412f && w0.weights[9] == 0.824f && w0.weights.back() == 1.9f,
          "card 0's weight slice takes its block layers and the MTP entry last");
    check(w1.layers.size() == 12 && w1.weights.size() == 12 && w1.weights.front() == 0.882f && w1.weights.back() == 0.735f,
          "card 1's weight slice is its block MoE range");
    check(w2.layers.size() == 6 && w2.weights.size() == 6 && w2.weights.front() == 0.794f && w2.weights.back() == 1.059f,
          "card 2's weight slice is its block MoE range");
    check(w0_no_mtp.layers.size() == 10 && w0_no_mtp.weights.size() == 10 && w0_no_mtp.weights.front() == 1.412f &&
              w0_no_mtp.weights.back() == 0.824f,
          "without the MTP layer the weight slice holds only the card's block layers");
    const TierLayerSlice w_bad = split_tier_slice(gw, first_w, 0, true, 30);
    check(w_bad.layers.size() == 11 && w_bad.weights.empty(),
          "a layer table of another layer count leaves the slice's weights empty");

    // Per-card slot bytes: card 0's own state includes the logits, final states and drafter; match slot_bytes whole.
    Geometry gs = base_geometry();
    add_block(gs, Kind::Gdp, true);
    add_block(gs, Kind::Sdsa, false);
    add_block(gs, Kind::Gdp, true);
    add_block(gs, Kind::Sdsa, false);
    check(slot_bytes_for_card(gs, true, true, gs.gdp_layers(), kRows) == slot_bytes(gs, true, kRows) &&
              slot_bytes_for_card(gs, false, true, gs.gdp_layers(), kRows) == slot_bytes(gs, false, kRows),
          "slot_bytes_for_card matches slot_bytes for the whole model on card 0");
    const uint64_t slot0 = slot_bytes_for_card(gs, true, true, gs.gdp_layers(), kRows);
    const uint64_t slot1 = slot_bytes_for_card(gs, true, false, 1, kRows);
    check(slot1 < slot0 && slot_bytes_for_card(gs, true, false, 0, kRows) < slot_bytes_for_card(gs, true, true, 0, kRows),
          "a later card's slot state leaves out card 0's logits, final states and drafter");
}

void test_card_cells_and_fixed_layout() {
    // Cards with both kinds of state, a card with no sparse attention and a card with no DeltaProduct layers.
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);    // 0
    add_block(g, Kind::Sdsa, false);  // 1
    add_block(g, Kind::Mlp, false);   // 2
    add_block(g, Kind::Gdp, false);   // 3
    add_block(g, Kind::Mlp, false);   // 4
    add_block(g, Kind::Sdsa, false);  // 5
    const std::vector<int> first = {0, 2, 4};
    const int blocks = (int) g.blocks.size();
    std::vector<int> begin, end;
    for (int c = 0; c < 3; ++c) {
        const BlockRange r = card_block_range(first, blocks, c);
        begin.push_back(r.begin), end.push_back(r.end);
    }
    const std::vector<CardCells> lay = cards_cells_layout(g, KvFmt::Fp8, true, begin, end);
    check(lay.size() == 3, "the cell layout lists every card");
    uint64_t stride_sum = 0, off = 0;
    bool order_ok = true, mtp_ok = true;
    for (int c = 0; c < 3; ++c) {
        const CardCells& l = lay[(size_t) c];
        stride_sum += l.stride();
        order_ok = order_ok && l.sdsa_bytes == cell_bytes_for_card(g, KvFmt::Fp8, false, begin[(size_t) c], end[(size_t) c]) &&
                   l.image_offset == off && l.image_offset == cell_bytes_for_card(g, KvFmt::Fp8, false, 0, begin[(size_t) c]);
        off += l.sdsa_bytes;
        mtp_ok = mtp_ok && l.mtp_bytes == (c == 0 ? cell_bytes_for_card(g, KvFmt::Fp8, true, 0, 0) : 0);
    }
    for (int c = 0; c < 3; ++c) mtp_ok = mtp_ok && lay[(size_t) c].mtp_image_offset == off;
    const uint64_t total = cell_bytes(g, KvFmt::Fp8, true);
    check(stride_sum == total, "the per-card cell strides sum to cell_bytes with the MTP cell");
    check(order_ok, "each card's sparse-attention slab follows block order in the shared image");
    check(mtp_ok && lay[0].mtp_bytes == ((kv_row_bytes(KvFmt::Bf16) + 15) / 16 * 16 + (kIdxRowBytes + 15) / 16 * 16) &&
              lay[0].mtp_image_offset + lay[0].mtp_bytes == total,
          "the MTP cell is on card 0 and last in the shared image");
    check(card_cell_spans(lay, 1).empty() && card_cell_spans(lay, 0).size() == 2 && card_cell_spans(lay, 2).size() == 1,
          "a card without sparse attention has no spans; card 0's MTP cell is its second span");
    const uint64_t sdsa_only = cell_bytes_for_card(g, KvFmt::Fp8, false, 0, blocks);
    check(lay[0].sdsa_bytes + lay[2].sdsa_bytes == sdsa_only, "the later cards' sparse-attention slabs partition the SDSA cells");

    // Stride/offset gather and scatter round-trip over three synthetic positions.
    constexpr int kPos = 3;
    const auto byte_of = [](int p, uint64_t col) -> uint8_t { return (uint8_t) ((p * 131 + (int) (col * 17) + 3) & 0xff); };
    std::vector<std::vector<uint8_t>> card_rows(lay.size());
    for (size_t c = 0; c < lay.size(); ++c) {
        card_rows[c].assign((size_t) kPos * (size_t) lay[c].stride(), 0);
        for (int p = 0; p < kPos; ++p)
            for (const CardCellSpan& sp : card_cell_spans(lay, (int) c))
                for (uint64_t i = 0; i < sp.bytes; ++i)
                    card_rows[c][(size_t) p * (size_t) lay[c].stride() + (size_t) sp.card_offset + (size_t) i] =
                        byte_of(p, sp.image_offset + i);
    }
    std::vector<uint8_t> image((size_t) kPos * (size_t) total, 0);
    for (size_t c = 0; c < lay.size(); ++c)
        for (const CardCellSpan& sp : card_cell_spans(lay, (int) c))
            for (int p = 0; p < kPos; ++p)
                for (uint64_t i = 0; i < sp.bytes; ++i)
                    image[(size_t) p * (size_t) total + (size_t) sp.image_offset + (size_t) i] =
                        card_rows[c][(size_t) p * (size_t) lay[c].stride() + (size_t) sp.card_offset + (size_t) i];
    bool image_ok = true;
    for (int p = 0; p < kPos && image_ok; ++p)
        for (uint64_t col = 0; col < total; ++col)
            if (image[(size_t) p * (size_t) total + (size_t) col] != byte_of(p, col)) {
                image_ok = false;
                break;
            }
    check(image_ok, "gathering every card's slab by its stride reproduces the old global cell image");
    std::vector<std::vector<uint8_t>> back(lay.size());
    for (size_t c = 0; c < lay.size(); ++c) {
        back[c].assign((size_t) kPos * (size_t) lay[c].stride(), 0);
        for (const CardCellSpan& sp : card_cell_spans(lay, (int) c))
            for (int p = 0; p < kPos; ++p)
                for (uint64_t i = 0; i < sp.bytes; ++i)
                    back[c][(size_t) p * (size_t) lay[c].stride() + (size_t) sp.card_offset + (size_t) i] =
                        image[(size_t) p * (size_t) total + (size_t) sp.image_offset + (size_t) i];
    }
    check(back == card_rows, "scattering the image back restores every card's rows");

    // Local state indices map bijectively within each card.
    std::vector<int> gdp_lo, gdp_n, sdsa_lo, sdsa_n;
    for (int c = 0; c < 3; ++c) {
        gdp_lo.push_back(gdp_lo_of(g, first, c));
        gdp_n.push_back(gdp_n_of(g, first, c));
        sdsa_lo.push_back(sdsa_lo_of(g, first, c));
        sdsa_n.push_back(sdsa_n_of(g, first, c));
    }
    bool map_ok = true;
    for (int s = 0; s < g.gdp_layers(); ++s) {
        const int card = state_owner_card(gdp_lo, gdp_n, s);
        const int local = card >= 0 ? state_local_index(gdp_lo[(size_t) card], gdp_n[(size_t) card], s) : -1;
        map_ok = map_ok && card >= 0 && local >= 0 && gdp_lo[(size_t) card] + local == s;
    }
    for (int s = 0; s < g.sdsa_layers(); ++s) {
        const int card = state_owner_card(sdsa_lo, sdsa_n, s);
        const int local = card >= 0 ? state_local_index(sdsa_lo[(size_t) card], sdsa_n[(size_t) card], s) : -1;
        map_ok = map_ok && card >= 0 && local >= 0 && sdsa_lo[(size_t) card] + local == s;
    }
    check(map_ok && state_owner_card(gdp_lo, gdp_n, -1) == -1 && state_owner_card(gdp_lo, gdp_n, g.gdp_layers()) == -1,
          "local state indices map each global state to its card's local range");
    check(state_local_index(0, g.gdp_layers(), 1) == 1 && state_local_index(0, 2, 2) == -1,
          "a single-card map is the identity and rejects out-of-range states");

    // Fixed state region layout per card against slot_bytes_for_card.
    Geometry gs = base_geometry();
    add_block(gs, Kind::Gdp, true);
    add_block(gs, Kind::Sdsa, false);
    add_block(gs, Kind::Gdp, true);
    add_block(gs, Kind::Sdsa, false);
    const uint64_t whole = fixed_state_bytes_for_card(gs, true, true, gs.gdp_layers(), kRows);
    check(whole + (64ull << 20) == slot_bytes_for_card(gs, true, true, gs.gdp_layers(), kRows) &&
              slot_bytes_for_card(gs, true, true, gs.gdp_layers(), kRows) == slot_bytes(gs, true, kRows),
          "card 0's fixed layout matches slot_bytes_for_card and the single-card slot_bytes");
    check(fixed_state_bytes_for_card(gs, true, false, 1, kRows) + (64ull << 20) == slot_bytes_for_card(gs, true, false, 1, kRows) &&
              fixed_state_bytes_for_card(gs, true, false, 1, kRows) < whole,
          "a later card's fixed layout omits card 0's head, pick and drafter buffers");
    check(fixed_state_bytes_for_card(gs, true, false, 0, kRows) == 6ull * 256 &&
              fixed_state_bytes_for_card(gs, false, false, 1, kRows) == fixed_state_bytes_for_card(gs, true, false, 1, kRows),
          "a card with no DeltaProduct layers keeps the empty arrays' alignment and never the MTP drafter's rows");
    check(fixed_state_bytes_for_card(gs, true, true, 0, kRows) > fixed_state_bytes_for_card(gs, true, false, 0, kRows),
          "card 0's head buffers are present even with no DeltaProduct layers");
}

void test_split_run_layout() {
    const uint64_t stream = split_handoff_streams_bytes(16, 256);
    check(stream == 16ull * kStreams * 256ull * 4ull, "one hand-off buffer holds rows x kStreams x n_embd fp32");
    check(split_handoff_streams_bytes(0, 256) == 0 && split_handoff_streams_bytes(16, 0) == 0,
          "an empty hand-off buffer is zero bytes");
    check(split_handoff_bytes(3, 16, 256, false) == 3 * stream &&
              split_handoff_bytes(6, 16, 256, false) == 6 * stream,
          "a non-same split allocates n - 1 cut buffers and one return buffer, one per card");
    check(split_handoff_bytes(2, 16, 256, false) == 2 * stream &&
              split_handoff_bytes(3, 16, 256, true) == 0 && split_handoff_bytes(1, 16, 256, false) == 0,
          "--diag-gpu-same and a single card need no hand-off buffers");
}

void test_split_prompt_helpers() {
    check(split_prompt_chunk_rows(1000, {4096, 2048}) == 1000 && split_prompt_chunk_rows(5000, {4096, 2048}) == 2048 &&
              split_prompt_chunk_rows(1024, {}) == 0 && split_prompt_chunk_rows(0, {512}) == 0 &&
              split_prompt_chunk_rows(512, {512, 0}) == 0,
          "split_prompt_chunk_rows takes the requested rows capped by every card's chunk");
    check(split_prompt_card_order(4) == std::vector<int>{0, 1, 2, 3} &&
              split_prompt_card_order(1) == std::vector<int>{0} && split_prompt_card_order(0).empty(),
          "split_prompt_card_order runs card 0 first, then each later card in order");
    check(split_prompt_peer_copy(0, 1, false) && !split_prompt_peer_copy(0, 0, false) &&
              !split_prompt_peer_copy(0, 1, true),
          "split_prompt_peer_copy selects a peer copy only between different devices of a non-same split");
}
void test_split_async_slice_helpers() {
    check(kSplitAsyncSliceRows == 16, "the async host staging slice is 16 rows");
    check(split_async_slice_count(352, 16) == 22 && split_async_slice_count(4096, 16) == 256 &&
              split_async_slice_count(4096, 32) == 128 && split_async_slice_count(353, 16) == 23 &&
              split_async_slice_count(16, 16) == 1 && split_async_slice_count(1, 16) == 1,
          "split_async_slice_count counts 352 rows as 22 slices and 4096 rows as 256 slices of 16 rows");
    check(split_async_slice_take(352, 0, 16) == 16 && split_async_slice_take(352, 336, 16) == 16 &&
              split_async_slice_take(353, 336, 16) == 16 && split_async_slice_take(353, 352, 16) == 1 &&
              split_async_slice_take(4096, 4080, 16) == 16,
          "split_async_slice_take takes full slices and a short final slice");
    check(split_async_slice_count(0, 16) == 0 && split_async_slice_count(352, 0) == 0 &&
              split_async_slice_count(-1, 16) == 0 && split_async_slice_take(352, 352, 16) == 0 &&
              split_async_slice_take(352, -1, 16) == 0 && split_async_slice_take(352, 0, 0) == 0,
          "async slice helpers reject invalid rows, offsets and slice sizes");
}


void test_split_part_and_main_card_bytes() {
    const std::string a = split_part_text(0, 3 * kGiB, true, true);
    check(a == "with their experts and caches (3.0 GiB), embedding, head, drafter, vision",
          "card 0's split part names its embedding, head, drafter and vision when present");
    const std::string b = split_part_text(0, 2 * kGiB, false, false);
    check(b == "with their experts and caches (2.0 GiB), embedding, head",
          "card 0's split part omits the drafter and vision when the model has neither");
    const std::string c = split_part_text(1, kGiB, true, true);
    check(c == "with their experts and caches (1.0 GiB)",
          "a later card's split part names only its experts and caches");

    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);
    Pack pack = make_pack(g, kBlockBytes);
    add_tensor(pack, "token_embd", 1 * kMiB);
    add_tensor(pack, "output", 2 * kMiB);
    add_tensor(pack, "output_norm", 4096);
    add_tensor(pack, "readout", 12);
    add_tensor(pack, "mtp.enorm", 3 * kMiB);
    add_tensor(pack, "mtp.eh_proj", 4 * kMiB);
    const int64_t ctx = 2048;
    // `none` forces the whole-vocab draft head: the drafter is its 2-bit screen alone, the `output` tensor counted
    // once in the head, not again in the drafter.
    draft_vocab_file() = "none";
    const MainCardBytes mb = main_card_bytes(pack, g, KvFmt::Fp8, ctx, true, false);
    const MainCardBytes bad_list = [&] {
        draft_vocab_file() = "/no/such/draft-vocab.txt";   // a given list that will not open: whole-head price, no crash
        return main_card_bytes(pack, g, KvFmt::Fp8, ctx, true, false);
    }();
    draft_vocab_file().clear();
    check(mb.embedding == 1 * kMiB && mb.head == 2 * kMiB + 4096 + 12 && mb.mtp_weights == 7 * kMiB &&
              mb.mtp_cell > 0 && mb.drafter == draft_head_bytes(g, 0) && bad_list.drafter == draft_head_bytes(g, 0) &&
              mb.total() == mb.embedding + mb.head + mb.mtp_weights + mb.mtp_cell + mb.drafter,
          "main_card_bytes prices the draft head at its whole-vocab screen and counts the head tensor once");
    const MainCardBytes no_mtp = main_card_bytes(pack, g, KvFmt::Fp8, ctx, false, false);
    check(no_mtp.mtp_weights == 0 && no_mtp.mtp_cell == 0 && no_mtp.drafter == 0,
          "main_card_bytes omits the MTP block and drafter without MTP");

    // The spare room's weighted expert bytes are recorded per layer and on card 0's fixed part.
    Geometry ge = base_geometry();
    add_block(ge, Kind::Gdp, true);
    add_block(ge, Kind::Sdsa, true);
    ge.mtp_layers = 1;
    ge.mtp_depth = 1;
    Pack pe = make_pack(ge, kBlockBytes);
    ExpertLayer ex;
    ex.blob_bytes = 8 * kMiB;
    pe.experts.assign(3, ex);
    const auto cards = make_cards(2, 16 * kGiB);
    const model::LoadRequest req = equal_request(2);
    const SplitPlan sp = split_spec_of(pe, ge, req, KvFmt::Fp8, 1024, 1, 0, true, equal_free(2, 16 * kGiB), cards, false, 256);
    check(sp.ok() && sp.layer_experts.size() == 2 && sp.fixed_experts.size() == 2,
          "a split with room past the mandatory bytes plans its expert shares");
    if (sp.ok() && sp.layer_experts.size() == 2) {
        const uint64_t mandatory0 = block_weight_bytes(pe, ge.blocks[0]) +
                                    block_kv_state_bytes(ge, KvFmt::Fp8, ge.blocks[0], 1024, 1);
        const uint64_t mandatory1 = block_weight_bytes(pe, ge.blocks[1]) +
                                    block_kv_state_bytes(ge, KvFmt::Fp8, ge.blocks[1], 1024, 1);
        check(sp.spec.layer[0] == mandatory0 + sp.layer_experts[0] &&
                  sp.spec.layer[1] == mandatory1 + sp.layer_experts[1] &&
                  sp.layer_experts[0] > 0 && sp.layer_experts[1] > 0 && sp.fixed_experts[0] > 0 &&
                  sp.fixed_experts[1] == 0,
              "the weighted expert bytes are recorded per MoE block and on card 0 for the MTP layer");
    }
}

void test_split_batch_scratch() {
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);
    add_block(g, Kind::Sdsa, false);
    add_block(g, Kind::Mlp, false);
    add_block(g, Kind::Gdp, true);
    add_block(g, Kind::Sdsa, false);
    add_block(g, Kind::Mlp, false);
    Pack pack = make_pack(g, kBlockBytes);
    const int64_t ctx = 1024;
    const int rows = 32;
    const bool mtp = true;
    check(batch_main_bytes(g, 0, ctx, mtp) == batch_bytes(g, 0, kRows, ctx),
          "batch_main_bytes at zero rows is the single-card shared scratch without batch rows");
    check(batch_main_bytes(g, rows, ctx, mtp) + batch_card_bytes(g, rows, ctx, g.sdsa_layers() + 1) + (256ull << 20) ==
              batch_bytes(g, rows, kRows, ctx),
          "batch_main_bytes and batch_card_bytes match batch_bytes for one card");
    check(batch_card_bytes(g, 0, ctx, 4) == 0 && batch_card_bytes(g, rows, ctx, 0) > 0 &&
              card_window_bytes(g, 0, rows, ctx) > 0,
          "a card with no cache rows still keeps its batch segment table and batch rows add Work");

    const int cards_n = 2;
    const auto cards = make_cards(cards_n, 8 * kGiB);
    model::LoadRequest req = equal_request(cards_n);
    req.gpus.diag_cut = 3;
    const SplitPlan p0 = plan_for(pack, g, req, KvFmt::Fp8, ctx, 2, 0, mtp, 8 * kGiB, cards, false, 256);
    const SplitPlan pb = plan_for(pack, g, req, KvFmt::Fp8, ctx, 2, rows, mtp, 8 * kGiB, cards, false, 256);
    check(p0.ok() && pb.ok() && p0.cut.first == pb.cut.first && p0.cut.first.size() == 2 && p0.cut.first[1] == 3,
          "the fixed cut plans with and without batch rows");
    if (p0.ok() && pb.ok()) {
        bool delta_ok = true, caches_ok = true;
        for (int c = 0; c < cards_n; ++c) {
            const int caches = pb.sdsa_n[(size_t) c] + ((c == 0 && mtp) ? 1 : 0);
            const uint64_t expect =
                (card_window_bytes(g, c, rows, ctx) - card_window_bytes(g, c, kRows, ctx)) +
                batch_card_bytes(g, rows, ctx, caches) +
                (c == 0 ? batch_main_bytes(g, rows, ctx, mtp) - batch_main_bytes(g, 0, ctx, mtp) : 0);
            delta_ok = delta_ok && pb.spec.fixed[(size_t) c] - p0.spec.fixed[(size_t) c] == expect;
            for (int l = 0; l < pb.sdsa_n[(size_t) c]; ++l) {
                const int global = pb.sdsa_lo[(size_t) c] + l;
                caches_ok = caches_ok && state_local_index(pb.sdsa_lo[(size_t) c], pb.sdsa_n[(size_t) c], global) == l;
            }
        }
        check(delta_ok,
              "batch rows add each card's batch Work, local row table, segment table and card 0's main scratch");
        check(caches_ok && pb.sdsa_n[0] == 1 && pb.sdsa_n[1] == 1 &&
                  (int) cell_sizes_for_card(g, KvFmt::Fp8, true, pb.block_begin[0], pb.block_end[0]).size() == 4,
              "per-card row tables map each card's local sparse-attention caches, card 0's MTP slot last");
    }

    Geometry gz = base_geometry();
    add_block(gz, Kind::Gdp, false);
    add_block(gz, Kind::Mlp, false);
    add_block(gz, Kind::Gdp, false);
    add_block(gz, Kind::Mlp, false);
    Pack pz = make_pack(gz, kBlockBytes);
    const auto cz = make_cards(2, 8 * kGiB);
    model::LoadRequest reqz = equal_request(2);
    reqz.gpus.diag_cut = 2;
    const SplitPlan pz0 = plan_for(pz, gz, reqz, KvFmt::Fp8, ctx, 1, 0, false, 8 * kGiB, cz, false, 256);
    const SplitPlan pzb = plan_for(pz, gz, reqz, KvFmt::Fp8, ctx, 1, rows, false, 8 * kGiB, cz, false, 256);
    check(pz0.ok() && pzb.ok() && pz0.cut.first == pzb.cut.first && pzb.sdsa_n[0] == 0 && pzb.sdsa_n[1] == 0 &&
              batch_card_bytes(gz, rows, ctx, 0) > 0 && batch_card_bytes(gz, 0, ctx, 0) == 0 &&
              pzb.spec.fixed[0] - pz0.spec.fixed[0] ==
                  card_window_bytes(gz, 0, rows, ctx) - card_window_bytes(gz, 0, kRows, ctx) +
                      batch_card_bytes(gz, rows, ctx, 0) +
                      batch_main_bytes(gz, rows, ctx, false) - batch_main_bytes(gz, 0, ctx, false) &&
              pzb.spec.fixed[1] - pz0.spec.fixed[1] ==
                  card_window_bytes(gz, 1, rows, ctx) - card_window_bytes(gz, 1, kRows, ctx) +
                      batch_card_bytes(gz, rows, ctx, 0),
          "cards with no sparse attention keep empty local row tables and the planned batch scratch still matches");
}

// The dry run over an in-memory pack: the split's plan matches the single-card convention on the pinned embedding.
void test_dry_run_split() {
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);
    add_block(g, Kind::Sdsa, true);
    Pack pack = make_pack(g, kBlockBytes);
    complete_dry_run_pack(pack, g, kBlockBytes);
    pack.experts.resize((size_t) g.n_moe);
    for (ExpertLayer& e : pack.experts) e.blob_bytes = 8 * kMiB;
    add_tensor(pack, "output", 16 * kMiB);
    model::MemoryAsk ask;
    ask.req.gpus.mode = program::GpuMode::Split;
    ask.context = 4096;
    for (int i = 0; i < 2; ++i) {
        model::CardRoom r;
        r.device = i;
        r.visible = i;
        r.free = 8 * kGiB;
        r.total = 16 * kGiB;
        ask.cards.push_back(r);
    }
    model::MemoryPlan p;
    plan_memory_from_pack(ask, pack, p);
    check(p.why.empty() && p.cards.size() == 2 && p.cards[0].role == "main" && p.cards[1].role == "split",
          "the split dry run plans two cards");
    const uint64_t blk_weights = p.cards[0].weights;
    add_tensor(pack, "token_embd", 32 * kMiB);
    model::MemoryPlan pinned;
    plan_memory_from_pack(ask, pack, pinned);
    check(pinned.why.empty() && pinned.cards[0].weights == blk_weights && pinned.cards[1].weights == p.cards[1].weights &&
              pinned.host.pinned == 32 * kMiB,
          "the pinned token embedding adds nothing to any split card's weights in the dry run");
    add_tensor(pack, "output", 16 * kMiB + 8 * kMiB);
    model::MemoryPlan bigger;
    plan_memory_from_pack(ask, pack, bigger);
    check(bigger.why.empty() && bigger.cards[0].weights == blk_weights + 8 * kMiB,
          "the head's bytes add to card 0's weights in the dry run");
    // A second slot adds exactly the start's per-card KV-pool overhead to each card's kv, nothing else.
    model::MemoryAsk two_slots = ask;
    two_slots.req.sessions = 2;
    model::MemoryPlan two;
    plan_memory_from_pack(two_slots, pack, two);
    check(two.why.empty() && two.cards.size() == 2 && two.cards[0].kv == p.cards[0].kv + 4 * kMiB &&
              two.cards[1].kv == p.cards[1].kv + 4 * kMiB,
          "the split dry run's SplitKv fixed carries slots * 4 MiB per card");
    // A missing dense tensor answers `reason`, not a plan; so does a missing vision tensor under --vision.
    Pack missing = pack;
    missing.tensors.erase("blk.0.gdp_in");
    model::MemoryPlan bad;
    plan_memory_from_pack(ask, missing, bad);
    check(bad.reason.find("mistral5: blk.0.gdp_in is missing") != std::string::npos && bad.cards.empty() && bad.why.empty(),
          "the split dry run refuses a pack missing a dense tensor");
    Geometry gv = g;
    gv.vision = true;
    gv.v_layers = 1;
    Pack vpack = make_pack(gv, kBlockBytes);
    complete_dry_run_pack(vpack, gv, kBlockBytes);
    vpack.experts.resize((size_t) gv.n_moe);
    for (ExpertLayer& e : vpack.experts) e.blob_bytes = 8 * kMiB;
    add_tensor(vpack, "output", 16 * kMiB);
    model::MemoryAsk vask = ask;
    vask.req.vision = true;
    model::MemoryPlan vplan;
    plan_memory_from_pack(vask, vpack, vplan);
    check(vplan.reason.find("mistral5: v.patch_embd is missing") != std::string::npos && vplan.cards.empty(),
          "the split dry run refuses --vision when a vision tensor is missing");
    // With every vision tensor present (1 byte each), the pinned host memory is exactly the
    // token embedding plus ImageEncoder::staged_bytes, once, in the split dry run.
    {
        Geometry gv2 = base_geometry();
        add_block(gv2, Kind::Gdp, true);
        add_block(gv2, Kind::Sdsa, false);
        add_block(gv2, Kind::Gdp, true);
        add_block(gv2, Kind::Sdsa, false);
        add_block(gv2, Kind::Sdsa, true);
        add_block(gv2, Kind::Gdp, true);
        gv2.vision = true;
        gv2.v_layers = 2;
        gv2.v_width = 768;
        gv2.v_ff = 2048;
        gv2.v_heads = 12;
        gv2.v_patch = 14;
        gv2.v_image = 1540;
        gv2.v_merge = 2;
        Pack vpack2 = make_pack(gv2, kBlockBytes);
        complete_dry_run_pack(vpack2, gv2, kBlockBytes);
        vpack2.experts.resize((size_t) gv2.n_moe);
        for (ExpertLayer& e : vpack2.experts) e.blob_bytes = 8 * kMiB;
        add_tensor(vpack2, "output", 16 * kMiB);
        for (const char* n : {"v.patch_embd", "v.ln_pre", "v.pre_proj_norm", "v.merger", "v.adapter_in", "v.adapter_out"})
            add_tensor(vpack2, n, 1);
        for (int l = 0; l < gv2.v_layers; ++l)
            for (const char* n : {"attn_qkv", "attn_out", "ffn_gate_up", "ffn_down", "attn_norm", "ffn_norm"})
                add_tensor(vpack2, "v.blk." + std::to_string(l) + "." + n, 1);
        add_tensor(vpack2, "token_embd", 32 * kMiB);
        model::MemoryAsk vask2 = ask;
        vask2.req.vision = true;
        model::MemoryPlan vplan2;
        plan_memory_from_pack(vask2, vpack2, vplan2);
        check(vplan2.reason.empty() && vplan2.why.empty() && !vplan2.cards.empty() &&
              vplan2.host.pinned == 32 * kMiB + ImageEncoder::staged_bytes(gv2),
              "the split dry run counts the staged vision bytes once in pinned host memory");
    }
}

// The MTP split dry run keeps the MTP cells once in card 0's KV and not in its weights.
void test_dry_run_split_mtp_accounting() {
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);
    add_block(g, Kind::Sdsa, true);
    g.mtp_layers = 1;
    g.mtp_depth = 1;
    Pack pack = make_pack(g, kBlockBytes);
    complete_dry_run_pack(pack, g, kBlockBytes);
    pack.experts.resize((size_t) g.n_moe + 1);
    for (ExpertLayer& e : pack.experts) e.blob_bytes = 8 * kMiB;
    add_tensor(pack, "output", 16 * kMiB);
    for (const char* n : {"enorm", "hnorm", "norm", "attn_norm", "ffn_norm", "eh_proj"})
        add_tensor(pack, std::string("mtp.") + n, 0);
    add_tensor(pack, "mtp.enorm", 1 * kMiB);
    add_tensor(pack, "mtp.eh_proj", 2 * kMiB);
    for (const char* n : {"attn_qkv", "attn_out", "idx_q", "idx_kw", "idx_q_norm", "idx_q_norm_b", "idx_k_norm", "idx_k_norm_b"})
        add_tensor(pack, std::string("mtp.") + n, 0);
    for (const char* n : {"moe_norm", "moe_router_bias", "moe_lat_norm", "moe_router", "moe_lat_down", "moe_lat_up", "shexp_up", "shexp_down"})
        add_tensor(pack, std::string("mtp.") + n, 0);
    draft_vocab_file() = "none";
    model::MemoryAsk ask;
    ask.req.gpus.mode = program::GpuMode::Split;
    ask.req.gpus.given.assign(2, 0.5);
    ask.req.spec = 2;
    ask.req.vram_reserve_given = true;
    ask.req.vram_reserve_mib = 256;
    ask.context = 2048;
    ask.kv = "fp8";
    for (int i = 0; i < 2; ++i) {
        model::CardRoom r;
        r.device = i;
        r.visible = i;
        r.free = 8 * kGiB;
        r.total = 16 * kGiB;
        ask.cards.push_back(r);
    }
    model::MemoryPlan p;
    plan_memory_from_pack(ask, pack, p);
    draft_vocab_file().clear();
    check(p.reason.empty() && p.why.empty() && p.cards.size() == 2, "the MTP split dry run plans two cards");
    if (!(p.reason.empty() && p.why.empty() && p.cards.size() == 2)) return;
    const uint64_t mtp_cell = cell_bytes_for_card(g, KvFmt::Fp8, true, 0, 0);
    const MainCardBytes mb = main_card_bytes(pack, g, KvFmt::Fp8, ask.context, true, false);
    const int state_slots = 1;
    const uint64_t expect_kv = (uint64_t) state_slots * (session_fixed_bytes(g, true, true, kRows) + kSlotWindowGraphBytes) +
                               1ull * (4ull * kMiB) + mtp_cell * (uint64_t) ask.context +
                               block_kv_state_bytes(g, KvFmt::Fp8, g.blocks[0], ask.context, state_slots, kRows);
    const uint64_t expect_w = block_weight_bytes(pack, g.blocks[0]) + mb.head + mb.mtp_weights + mb.drafter;
    check(p.cards[0].kv == expect_kv && p.cards[0].kv_per_token == mtp_cell && p.cards[0].weights == expect_w &&
              p.cards[0].used() == expect_w + expect_kv + p.cards[0].workspace + p.cards[0].runtime +
                                          p.cards[0].vision + p.cards[0].expert_bytes,
          "the MTP split dry run reports the KV/weight split and used bytes without double-counting the MTP cells");
}

// The dry run's validation at its own entry, the one-card and peer plans, and its refusals.
void test_dry_run_one_peer_and_refusals() {
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);
    add_block(g, Kind::Sdsa, true);
    Pack pack = make_pack(g, kBlockBytes);
    pack.experts.resize((size_t) g.n_moe);
    for (ExpertLayer& e : pack.experts) e.blob_bytes = 8 * kMiB;
    const uint64_t head_bytes = 16 * kMiB;
    add_tensor(pack, "output", head_bytes);
    complete_dry_run_pack(pack, g, kBlockBytes);
    Pack pinned_pack = pack;
    add_tensor(pinned_pack, "token_embd", 32 * kMiB);
    const auto ask_for = [&](program::GpuMode mode, int ncards) {
        model::MemoryAsk ask;
        ask.req.gpus.mode = mode;
        ask.context = 2048;
        for (int i = 0; i < ncards; ++i) ask.cards.push_back({i, i, 8 * kGiB, 16 * kGiB, 0});
        return ask;
    };
    const auto plan_of = [&](const model::MemoryAsk& ask, const Pack* p = nullptr, bool settle = true) {
        model::MemoryPlan out;
        plan_memory_from_pack(ask, p ? *p : pack, out);
        if (settle) model::settle(out);
        return out;
    };
    const uint64_t blk_bytes = 2 * kBlockBytes;
    // Upstream's two-stage verify head prices its 2-bit proxy and scratch in the main card's weights when it fits.
    const uint64_t vhead = basalt::kernels::mx_vhead_supported((int) g.n_embd, (int) g.n_vocab, 1)
                               ? (uint64_t) basalt::kernels::mx_vproxy_bytes((int) g.n_embd, (int) g.n_vocab) +
                                     basalt::kernels::mx_vhead_scratch_bytes()
                               : 0;
    const model::MemoryAsk one_ask = ask_for(program::GpuMode::One, 1);
    const model::MemoryPlan one = plan_of(one_ask);
    check(one.reason.empty() && one.why.empty() && (one.verdict == "fits" || one.verdict == "ram") && one.cards.size() == 1 &&
              one.cards[0].role == "main" && one.cards[0].weights == blk_bytes + head_bytes + vhead && one.host.pinned == 0,
          "the one-card dry run plans the main card, with no embedding counted in its weights");
    const model::MemoryPlan one_pinned = plan_of(one_ask, &pinned_pack);
    check(one_pinned.reason.empty() && one_pinned.why.empty() && (one_pinned.verdict == "fits" || one_pinned.verdict == "ram") &&
              one_pinned.cards[0].weights == one.cards[0].weights && one_pinned.host.pinned == 32 * kMiB,
          "the one-card dry run counts the pinned embedding in host memory only");
    const model::MemoryPlan peer = plan_of(ask_for(program::GpuMode::Peer, 2), &pinned_pack);
    check(peer.reason.empty() && peer.why.empty() && (peer.verdict == "fits" || peer.verdict == "ram") && peer.cards.size() == 2 &&
              peer.cards[0].role == "main" && peer.cards[1].role == "peer" &&
              peer.cards[0].weights == blk_bytes + head_bytes + vhead && peer.host.pinned == 32 * kMiB && peer.host.experts == 0,
          "the peer dry run plans the main card and a peer, with the embedding only in host memory");
    // Vision with every tensor present (1 byte each): one-card and peer pinned host memory
    // is exactly the token embedding plus ImageEncoder::staged_bytes, once.
    {
        Geometry gv = g;
        gv.vision = true;
        gv.v_layers = 2;
        gv.v_width = 768;
        gv.v_ff = 2048;
        gv.v_heads = 12;
        gv.v_patch = 14;
        gv.v_image = 1540;
        gv.v_merge = 2;
        Pack vpack = make_pack(gv, kBlockBytes);
        complete_dry_run_pack(vpack, gv, kBlockBytes);
        vpack.experts.resize((size_t) gv.n_moe);
        for (ExpertLayer& e : vpack.experts) e.blob_bytes = 8 * kMiB;
        add_tensor(vpack, "output", head_bytes);
        for (const char* n : {"v.patch_embd", "v.ln_pre", "v.pre_proj_norm", "v.merger", "v.adapter_in", "v.adapter_out"})
            add_tensor(vpack, n, 1);
        for (int l = 0; l < gv.v_layers; ++l)
            for (const char* n : {"attn_qkv", "attn_out", "ffn_gate_up", "ffn_down", "attn_norm", "ffn_norm"})
                add_tensor(vpack, "v.blk." + std::to_string(l) + "." + n, 1);
        add_tensor(vpack, "token_embd", 32 * kMiB);
        const uint64_t want_pinned = 32 * kMiB + ImageEncoder::staged_bytes(gv);
        model::MemoryAsk one_vis = ask_for(program::GpuMode::One, 1);
        one_vis.req.vision = true;
        const model::MemoryPlan one_v = plan_of(one_vis, &vpack);
        check(one_v.reason.empty() && one_v.why.empty() && !one_v.cards.empty() && one_v.host.pinned == want_pinned,
              "the one-card dry run counts the staged vision bytes once in pinned host memory");
        model::MemoryAsk peer_vis = ask_for(program::GpuMode::Peer, 2);
        peer_vis.req.vision = true;
        const model::MemoryPlan peer_v = plan_of(peer_vis, &vpack);
        check(peer_v.reason.empty() && peer_v.why.empty() && !peer_v.cards.empty() && peer_v.host.pinned == want_pinned,
              "the peer dry run counts the staged vision bytes once in pinned host memory");
    }

    model::MemoryAsk bad_kv = one_ask;
    bad_kv.kv = "bogus";
    const model::MemoryPlan kv = plan_of(bad_kv, nullptr, false);
    check(kv.reason.find("--kv") != std::string::npos && kv.why.empty() && kv.cards.empty(),
          "the dry run refuses an invalid --kv");
    model::MemoryAsk ctx = one_ask;
    ctx.context = 512;
    check(plan_of(ctx, nullptr, false).why.find("--max-context") != std::string::npos,
          "the dry run refuses a context below 1,024");
    ctx.context = 8192;
    check(plan_of(ctx, nullptr, false).why.find("--max-context") != std::string::npos,
          "the dry run refuses a context past the model's");
    model::MemoryAsk vis = one_ask;
    vis.req.vision = true;
    check(plan_of(vis, nullptr, false).why.find("--vision") != std::string::npos,
          "the dry run refuses --vision when the pack has no image encoder");
    model::MemoryAsk split_cache = ask_for(program::GpuMode::Split, 2);
    split_cache.req.expert_cache = 1024;
    check(plan_of(split_cache, nullptr, false).why.find("--expert-cache") != std::string::npos,
          "the dry run refuses --expert-cache with split");
    model::MemoryAsk diag_same = ask_for(program::GpuMode::Split, 2);
    diag_same.req.gpus.diag_cut = 1;
    diag_same.req.gpus.diag_same = true;
    const model::MemoryPlan same_plan = plan_of(diag_same, nullptr, false);
    check(same_plan.reason.find("--diag-gpu-same") != std::string::npos && same_plan.why.empty() && same_plan.cards.empty(),
          "the dry run refuses --diag-gpu-same with a reason");

    const model::MemoryPlan empty_one = plan_of(ask_for(program::GpuMode::One, 0), nullptr, false);
    const model::MemoryPlan empty_split = plan_of(ask_for(program::GpuMode::Split, 0), nullptr, false);
    const model::MemoryPlan short_split = plan_of(ask_for(program::GpuMode::Split, 1), nullptr, false);
    const model::MemoryPlan short_peer = plan_of(ask_for(program::GpuMode::Peer, 1), nullptr, false);
    model::MemoryAsk same_one = one_ask;
    same_one.req.gpus.diag_same = true;
    const model::MemoryPlan bad_same = plan_of(same_one, nullptr, false);
    check(empty_one.reason.find("no card") != std::string::npos && empty_one.cards.empty(),
          "the dry run refuses an empty card list for one card");
    check(empty_split.reason.find("no card") != std::string::npos && empty_split.cards.empty(),
          "the dry run refuses an empty card list for split");
    check(short_split.reason.find("two or more cards") != std::string::npos && short_split.cards.empty(),
          "the dry run refuses a split with fewer than two cards");
    check(short_peer.reason.find("two or more cards") != std::string::npos && short_peer.cards.empty(),
          "the dry run refuses a peer with fewer than two cards");
    const model::MemoryPlan one_two = plan_of(ask_for(program::GpuMode::One, 2), nullptr, false);
    const model::MemoryPlan seven_peer = plan_of(ask_for(program::GpuMode::Peer, 7), nullptr, false);
    const model::MemoryPlan seven_split = plan_of(ask_for(program::GpuMode::Split, 7), nullptr, false);
    check(one_two.reason.find("exactly one card") != std::string::npos && one_two.cards.empty(),
          "the dry run refuses one-card mode with two cards");
    check(seven_peer.reason.find("two to six cards") != std::string::npos && seven_peer.cards.empty(),
          "the dry run refuses seven cards in peer mode");
    check(seven_split.reason.find("two to six cards") != std::string::npos && seven_split.cards.empty(),
          "the dry run refuses seven cards in split mode");
    check(bad_same.reason.find("--diag-gpu-same") != std::string::npos && bad_same.cards.empty(),
          "the dry run refuses --diag-gpu-same outside split");
}

void test_multi_slot_split_sizing() {
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);
    add_block(g, Kind::Sdsa, false);
    Pack pack = make_pack(g, kBlockBytes);
    const std::vector<model::GpuCards::Card> cards = make_cards(2, 8 * kGiB);
    model::LoadRequest req = equal_request(2);
    const SplitPlan unfrozen = plan_for(pack, g, req, KvFmt::Fp8, 1024, 3, 0, false, 8 * kGiB, cards, false, 256);
    req.diag_tier_frozen = true;
    const SplitPlan frozen = plan_for(pack, g, req, KvFmt::Fp8, 1024, 3, 0, false, 8 * kGiB, cards, false, 256);
    check(frozen.spec.fixed[0] > unfrozen.spec.fixed[0] && frozen.spec.layer[0] > unfrozen.spec.layer[0],
          "multi-slot split sizes one slot's state unless the tier is frozen");
    // Unfrozen, one more slot adds only the start's per-card KV-pool overhead (4 MiB) to each card's fixed part.
    const model::LoadRequest plain = equal_request(2);
    const SplitPlan one_slot = plan_for(pack, g, plain, KvFmt::Fp8, 1024, 1, 0, false, 8 * kGiB, cards, false, 256);
    const SplitPlan two_slots = plan_for(pack, g, plain, KvFmt::Fp8, 1024, 2, 0, false, 8 * kGiB, cards, false, 256);
    check(one_slot.ok() && two_slots.ok() && one_slot.spec.layer == two_slots.spec.layer &&
              two_slots.spec.fixed[0] == one_slot.spec.fixed[0] + 4 * kMiB &&
              two_slots.spec.fixed[1] == one_slot.spec.fixed[1] + 4 * kMiB,
          "split_spec_of fixed carries slots * 4 MiB per card");
}

void test_mxfp4_sector_layers() {
    Geometry g = base_geometry();
    g.n_expert = 512;
    g.n_used = 10;
    g.n_moe = 28;
    g.mtp_layers = 1;
    model::LoadRequest req;
    req.gpus.mode = program::GpuMode::One;
    req.gpus.cards.resize(1);
    check(mxfp4_sector_layers_of(g, g.n_moe + 1, true, 1, req) == 28,
          "the release geometry on one card and slot packs 28 MoE layers' down weights by input pair");
    check(mxfp4_sector_layers_of(g, g.n_moe, true, 1, req) == 0,
          "a pack without the drafter layer keeps the pack layout");
    check(mxfp4_sector_layers_of(g, g.n_moe + 1, true, 2, req) == 0, "two slots keep the pack layout");
    check(mxfp4_sector_layers_of(g, g.n_moe + 1, false, 1, req) == 0, "no drafter keeps the pack layout");
    req.gpus.cards.resize(2);
    req.gpus.mode = program::GpuMode::Split;
    check(mxfp4_sector_layers_of(g, g.n_moe + 1, true, 1, req) == 0, "a two-card split keeps the pack layout");
    req.gpus.mode = program::GpuMode::Peer;
    check(mxfp4_sector_layers_of(g, g.n_moe + 1, true, 1, req) == 0, "a two-card peer keeps the pack layout");
    req.gpus.cards.resize(1);
    req.gpus.mode = program::GpuMode::One;
    req.expert_cache = 1024;
    check(mxfp4_sector_layers_of(g, g.n_moe + 1, true, 1, req) == 0,
          "a tier that may still move experts keeps the pack layout");
    req.diag_tier_frozen = true;
    check(mxfp4_sector_layers_of(g, g.n_moe + 1, true, 1, req) == 28, "a frozen tier packs by input pair");
    model::LoadRequest unlimited;
    unlimited.gpus.cards.resize(1);
    unlimited.expert_cache = -1;
    check(mxfp4_sector_layers_of(g, g.n_moe + 1, true, 1, unlimited) == 28,
          "an unlimited expert cache packs by input pair");
    model::LoadRequest other_req;
    other_req.gpus.cards.resize(1);
    Geometry fewer_layers = g;
    fewer_layers.n_moe = 27;
    check(mxfp4_sector_layers_of(fewer_layers, fewer_layers.n_moe + 1, true, 1, other_req) == 0,
          "a non-release MoE layer count keeps the pack layout");
    Geometry fewer_used = g;
    fewer_used.n_used = 9;
    check(mxfp4_sector_layers_of(fewer_used, g.n_moe + 1, true, 1, other_req) == 0,
          "another routed-expert count keeps the pack layout");
    Geometry fewer_experts = g;
    fewer_experts.n_expert = 256;
    check(mxfp4_sector_layers_of(fewer_experts, g.n_moe + 1, true, 1, other_req) == 0,
          "another expert count keeps the pack layout");
}

// The tensor dry run validates --vision and prices the staged encoder in pinned host RAM (its device buffers are borrowed).
void test_dry_run_tensor_vision() {
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);
    add_block(g, Kind::Sdsa, true);
    Pack pack = make_pack(g, kBlockBytes);
    complete_dry_run_pack(pack, g, kBlockBytes);
    pack.experts.resize((size_t) g.n_moe);
    for (ExpertLayer& e : pack.experts) e.blob_bytes = 8 * kMiB;
    add_tensor(pack, "output", 16 * kMiB);
    add_tensor(pack, "token_embd", 32 * kMiB);
    model::MemoryAsk ask;
    ask.host_available = 1ull << 40;
    ask.req.gpus.mode = program::GpuMode::Tensor;
    ask.context = 2048;
    ask.kv = "fp8";
    for (int i = 0; i < 2; ++i) ask.cards.push_back({i, i, 8 * kGiB, 16 * kGiB, 0});
    const auto plan_of = [&](const model::MemoryAsk& a, const Pack& p) {
        model::MemoryPlan out;
        plan_memory_from_pack(a, p, out);
        return out;
    };
    model::MemoryAsk vis_ask = ask;
    vis_ask.req.vision = true;
    const model::MemoryPlan no_enc = plan_of(vis_ask, pack);
    check(no_enc.why.find("--vision") != std::string::npos,
          "the tensor dry run refuses --vision when the pack has no image encoder");

    Geometry gv = g;
    gv.vision = true;
    gv.v_layers = 2;
    gv.v_width = 768;
    gv.v_ff = 2048;
    gv.v_heads = 12;
    gv.v_patch = 14;
    gv.v_image = 1540;
    gv.v_merge = 2;
    Pack vpack = make_pack(gv, kBlockBytes);
    complete_dry_run_pack(vpack, gv, kBlockBytes);
    vpack.experts.resize((size_t) gv.n_moe);
    for (ExpertLayer& e : vpack.experts) e.blob_bytes = 8 * kMiB;
    add_tensor(vpack, "output", 16 * kMiB);
    add_tensor(vpack, "token_embd", 32 * kMiB);
    for (const char* n : {"v.patch_embd", "v.ln_pre", "v.pre_proj_norm", "v.merger", "v.adapter_in", "v.adapter_out"})
        add_tensor(vpack, n, 1);
    for (int l = 0; l < gv.v_layers; ++l)
        for (const char* n : {"attn_qkv", "attn_out", "ffn_gate_up", "ffn_down", "attn_norm", "ffn_norm"})
            add_tensor(vpack, "v.blk." + std::to_string(l) + "." + n, 1);
    const model::MemoryPlan base = plan_of(ask, vpack);
    check(base.reason.empty() && base.why.empty() && base.cards.size() == 2,
          "the tensor dry run plans two cards without vision");
    const model::MemoryPlan vis = plan_of(vis_ask, vpack);
    check(vis.reason.empty() && vis.why.empty() && vis.cards.size() == 2 &&
              vis.host.pinned == base.host.pinned + ImageEncoder::staged_bytes(gv),
          "the tensor dry run counts the staged vision weights once in pinned host memory");
    Pack missing = vpack;
    missing.tensors.erase("v.patch_embd");
    const model::MemoryPlan bad = plan_of(vis_ask, missing);
    check(bad.reason.find("mistral5: v.patch_embd is missing") != std::string::npos && bad.cards.empty() && bad.why.empty(),
          "the tensor dry run refuses --vision when a vision tensor is missing");
}

bool same_required_state(const SplitPlan& a, const SplitPlan& b) {
    return a.spec.fixed == b.spec.fixed && a.spec.layer == b.spec.layer && a.cut.first == b.cut.first &&
           a.cut.need == b.cut.need && a.cut.error == b.cut.error && a.layer_experts == b.layer_experts &&
           a.fixed_experts == b.fixed_experts && a.block_begin == b.block_begin && a.block_end == b.block_end &&
           a.moe_lo == b.moe_lo && a.tier_n == b.tier_n && a.gdp_lo == b.gdp_lo && a.gdp_n == b.gdp_n &&
           a.sdsa_lo == b.sdsa_lo && a.sdsa_n == b.sdsa_n && a.diag_same == b.diag_same;
}

bool same_required_plan(const SplitPlan& a, const SplitPlan& b) {
    return same_required_state(a, b) && a.spec.room == b.spec.room && a.room == b.room;
}


uint64_t optional_card_bytes(const SplitOptionalCardPlan& c) {
    return c.vhead_proxy + c.vhead_scratch + c.window_transport + c.prompt_transport + c.batch_scratch + c.prefill_pass_bytes;
}

uint64_t optional_max_bytes(const SplitOptionalPlan& p) {
    uint64_t most = 0;
    for (const SplitOptionalCardPlan& c : p.cards) most = std::max(most, optional_card_bytes(c));
    return most;
}

bool same_optional_bytes(const SplitOptionalPlan& a, const SplitOptionalPlan& b) {
    if (a.cards.size() != b.cards.size()) return false;
    for (size_t c = 0; c < a.cards.size(); ++c) {
        const SplitOptionalCardPlan& x = a.cards[c];
        const SplitOptionalCardPlan& y = b.cards[c];
        if (x.vhead_proxy != y.vhead_proxy || x.vhead_scratch != y.vhead_scratch ||
            x.window_transport != y.window_transport || x.prompt_transport != y.prompt_transport ||
            x.batch_scratch != y.batch_scratch || x.prefill_pass_bytes != y.prefill_pass_bytes)
            return false;
    }
    return true;
}

struct OptionalTestCase {
    Geometry g;
    Pack pack;
    std::vector<model::GpuCards::Card> cards;
    model::LoadRequest req;
};

OptionalTestCase make_optional_test_case(bool with_experts) {
    OptionalTestCase f;
    f.g = base_geometry();
    add_block(f.g, Kind::Gdp, true);
    add_block(f.g, Kind::Sdsa, false);
    f.pack = make_pack(f.g, kBlockBytes);
    f.cards = make_cards(2, 64 * kGiB);
    f.req = equal_request(2);
    f.req.gpus.diag_cut = with_experts ? 0 : 1;
    f.req.diag_tier_frozen = false;
    f.req.resident_budget = 0;
    f.req.expert_cache = 0;
    f.req.diag_tier_vram = -1;
    f.req.diag_tier_ram = -1;
    f.req.reproducible = false;
    if (with_experts) f.pack.experts.assign((size_t) f.g.n_moe, ExpertLayer{39, 39, 0, 8 * kMiB});
    return f;
}

SplitOptionalPlanInput optional_input(int cards) {
    SplitOptionalPlanInput in;
    in.enabled = true;
    in.p2p = true;
    in.window_rows = 64;
    in.prompt_rows = 4096;
    in.vram_resident.assign((size_t) cards, true);
    in.sector_resident.assign((size_t) cards, true);
    in.shared_pool = false;
    in.shared_cluster = false;
    in.fixed_tier = false;
    in.sector_capable = true;
    return in;
}

SplitOptionalPlan optional_plan_for(const OptionalTestCase& f, const SplitPlan& required,
                                    const std::vector<uint64_t>& free, int64_t ctx, int slots, int batch_rows, bool mtp,
                                    const SplitOptionalPlanInput& input) {
    return split_optional_plan_of(required, f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, mtp, free, f.cards,
                                  false, 256, 0, &input);
}

bool required_kv_matches(const OptionalTestCase& f, const SplitPlan& required, int64_t ctx, int slots) {
    const int state_slots = (f.req.diag_tier_frozen && slots > 1) ? slots : 1;
    if (required.spec.layer.size() != f.g.blocks.size() || required.layer_experts.size() != f.g.blocks.size())
        return false;
    for (size_t i = 0; i < f.g.blocks.size(); ++i) {
        const int moe = f.g.blocks[i].moe;
        const uint64_t expert = moe >= 0 && moe < (int) f.pack.experts.size()
                                    ? f.pack.experts[(size_t) moe].blob_bytes * (uint64_t) f.g.n_expert
                                    : 0;
        if (required.layer_experts[i] != expert) return false;
        const uint64_t want = block_weight_bytes(f.pack, f.g.blocks[i]) + expert +
                              block_kv_state_bytes(f.g, KvFmt::Fp8, f.g.blocks[i], ctx, state_slots, kRows);
        if (required.spec.layer[i] != want) return false;
    }
    return true;
}


void test_optional_hop_transport() {
    OptionalTestCase f = make_optional_test_case(true);
    f.pack.experts[0].blob_bytes = 4096;   // a real, nonzero expert allocation without threshold drift
    const int64_t ctx = 1024;
    const int slots = 2, batch_rows = 64;
    const std::vector<uint64_t> free = equal_free(2, 64 * kGiB);
    const SplitPlan required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, false, free,
                                                      f.cards, false, 256);
    check(required.ok(), "the per-hop fixture has a valid required split");
    if (!required.ok()) return;
    SplitOptionalPlanInput in = optional_input(2);
    const uint64_t window_b = (uint64_t) in.window_rows * (uint64_t) kStreams * (uint64_t) f.g.n_embd * sizeof(float);

    in.p2p = false;   // the per-hop vector, not an all-pairs P2P flag, drives both pipelines
    in.hop_transport = {SplitHopTransport::kPeer, SplitHopTransport::kAsyncMapped};
    const SplitOptionalPlan mixed = optional_plan_for(f, required, free, ctx, slots, batch_rows, false, in);
    check(mixed.prefill_pipeline && mixed.batch_pipeline,
          "peer and async-mapped hops both retain prefill and the usable-transport batch pipeline");
    check(mixed.cards[0].window_transport == 4 * window_b && mixed.cards[1].window_transport == 4 * window_b,
          "each eligible hop gets its own transport allocation");

    in.hop_transport = {SplitHopTransport::kPeer, SplitHopTransport::kLegacyMapped};
    const SplitOptionalPlan partial = optional_plan_for(f, required, free, ctx, slots, batch_rows, false, in);
    check(!partial.prefill_pipeline && !partial.batch_pipeline,
          "a legacy hop defers the atomic pipelines without disabling other hops' transport plan");
    check(partial.cards[0].window_transport == 4 * window_b && partial.cards[1].window_transport == 0,
          "partial mesh accounting follows each hop rather than an all-pairs gate");

    in.hop_transport = {SplitHopTransport::kAsyncMapped, SplitHopTransport::kAsyncMapped};
    const SplitOptionalPlan mapped = optional_plan_for(f, required, free, ctx, slots, batch_rows, false, in);
    check(mapped.prefill_pipeline && mapped.batch_pipeline,
          "async-mapped-only hops support both pipelines without requiring peer access");

    in.hop_transport = {SplitHopTransport::kLegacyMapped, SplitHopTransport::kLegacyMapped};
    const SplitOptionalPlan serial = optional_plan_for(f, required, free, ctx, slots, batch_rows, false, in);
    check(!serial.prefill_pipeline && !serial.batch_pipeline && serial.cards[0].window_transport == 0 &&
              serial.cards[1].window_transport == 0,
          "legacy-only hops retain the serial path and admit no optional transport buffers");
}


void test_prompt_path_reserve_real() {
    // Real PromptPath statics through model_mistral5 (real prompt.cpp), not the memory_plan_test stubs.
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);
    add_block(g, Kind::Sdsa, false);
    const int64_t ctx = 1024;
    const int home_rows = PromptPath::kHomeChunk;
    const int short_rows = 4096;
    const uint64_t home_buffer = PromptPath::buffer_bytes(g, ctx, home_rows);
    const uint64_t home_reserve = PromptPath::reserve_bytes(g, ctx);
    const uint64_t margin = home_reserve > home_buffer ? home_reserve - home_buffer : 0;
    const uint64_t row_bytes = PromptPath::pass_row_bytes(g);
    check(row_bytes == (uint64_t) kStreams * (uint64_t) g.n_embd * sizeof(float) + 2 * sizeof(int32_t),
          "real PromptPath pass_row_bytes follows the streams and row-table formula");
    check(home_reserve == home_buffer + 256 * kMiB,
          "real PromptPath home reservation is the home buffer plus the 256 MiB launch margin");
    check(PromptPath::reserve_bytes_for_rows(g, ctx, home_rows, 1) == home_reserve,
          "real PromptPath one-pass home reservation equals reserve_bytes");
    check(PromptPath::reserve_bytes_for_rows(g, ctx, home_rows, 3) == home_reserve + 2 * (uint64_t) home_rows * row_bytes,
          "real PromptPath three-pass home reservation adds two pass rows");
    const uint64_t short_buffer = PromptPath::buffer_bytes(g, ctx, short_rows);
    const uint64_t short_one = PromptPath::reserve_bytes_for_rows(g, ctx, short_rows, 1);
    check(short_one == short_buffer + margin,
          "real PromptPath different-row one-pass reservation preserves the home margin");
    check(PromptPath::reserve_bytes_for_rows(g, ctx, short_rows, 2) == short_one + (uint64_t) short_rows * row_bytes,
          "real PromptPath two-pass different-row reservation adds one pass row");
    check(reserve_bytes_for_rows(g, ctx, home_rows, 3) == PromptPath::reserve_bytes_for_rows(g, ctx, home_rows, 3) &&
          reserve_bytes_for_rows(g, ctx, short_rows, 2) == PromptPath::reserve_bytes_for_rows(g, ctx, short_rows, 2),
          "the split planner's reserve_bytes_for_rows forwards the real PromptPath reservation");
    check(PromptPath::reserve_bytes_for_rows(g, ctx, home_rows, 0) == home_reserve,
          "real PromptPath clamps a zero pass count to one pass");
}

void test_optional_plan_preserves_required_state() {
    OptionalTestCase f = make_optional_test_case(true);
    const int64_t ctx = 1024;
    const int slots = 2, batch_rows = 64;
    const bool mtp = false;
    const uint64_t free_bytes = 64 * kGiB;
    const std::vector<uint64_t> free = equal_free(2, free_bytes);
    const SplitPlan required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, mtp, free,
                                                      f.cards, false, 256);
    check(required.ok(), "the optional fixture has a valid required split");
    if (!required.ok()) return;
    check(std::any_of(required.layer_experts.begin(), required.layer_experts.end(), [](uint64_t b) { return b > 0; }),
          "the fixture contains real planned expert residency");

    SplitOptionalPlanInput input = optional_input(2);
    SplitOptionalPlanInput off_input = input;
    off_input.enabled = false;
    check(required_kv_matches(f, required, ctx, slots),
          "the required plan's layer, KV, and expert bytes match independent recomputation from the fixture");
    const SplitPlan snapshot = required;   // snapshot before optional planning
    const SplitOptionalPlan on = optional_plan_for(f, required, free, ctx, slots, batch_rows, mtp, input);
    check(same_required_plan(snapshot, required) && required_kv_matches(f, required, ctx, slots) &&
              on.prompt_rows == input.prompt_rows && input.prompt_rows != PromptPath::kHomeChunk,
          "optional-on preserves the required plan, rooms, KV/expert bytes, and non-home prompt rows");
    const SplitOptionalPlan off = optional_plan_for(f, required, free, ctx, slots, batch_rows, mtp, off_input);
    check(same_required_plan(snapshot, required) && required_kv_matches(f, required, ctx, slots) &&
              off.prompt_rows == input.prompt_rows && optional_max_bytes(off) == 0 && !off.batch_pipeline &&
              !off.prefill_pipeline && !off.sector_packing && !off.automatic_copies && off.prefill_pass_count == 1,
          "optional-off preserves the required plan, rooms, KV/expert bytes, and prompt rows with zero optional storage");
    if (on.cards.size() != 2) {
        check(false, "the optional plan has one entry per card");
        return;
    }

    const uint64_t window_b = (uint64_t) input.window_rows * (uint64_t) kStreams * (uint64_t) f.g.n_embd * sizeof(float);
    const uint64_t prompt_b = (uint64_t) input.prompt_rows * (uint64_t) kStreams * (uint64_t) f.g.n_embd * sizeof(float);
    const uint64_t batch_b = (uint64_t) batch_rows * (uint64_t) kStreams * (uint64_t) f.g.n_embd * sizeof(float);
    check(window_b == split_handoff_streams_bytes(input.window_rows, f.g.n_embd) &&
              on.cards[0].window_transport == 4 * window_b && on.cards[0].prompt_transport == 4 * prompt_b,
          "optional transport uses the actual window rows and non-home prompt rows");
    for (int c = 0; c < 2; ++c) {
        int caches = c < (int) required.sdsa_n.size() ? required.sdsa_n[(size_t) c] : 0;
        if (c == 0 && mtp) ++caches;
        const uint64_t stage_scratch = batch_card_bytes(f.g, batch_rows, ctx, caches) +
                                       (c == 0 ? batch_main_bytes(f.g, batch_rows, ctx, mtp) : 0);
        check(on.cards[(size_t) c].batch_scratch == stage_scratch + 8 * batch_b,
              "batch storage includes the stage-1 scratch and both stages' transport rings");
        const uint64_t base_prompt = PromptPath::reserve_bytes(f.g, ctx);
        const uint64_t multi_prompt = PromptPath::reserve_bytes_for_rows(f.g, ctx, input.prompt_rows, 3);
        const uint64_t extra = multi_prompt > base_prompt ? multi_prompt - base_prompt : 0;
        check(on.cards[(size_t) c].prefill_pass_bytes == extra,
              "prefill storage is the actual multi-pass reservation past the required home reserve");
    }
}

void test_optional_plan_sheds_in_priority_order() {
    OptionalTestCase f = make_optional_test_case(true);
    f.pack.experts[0].blob_bytes = 4096;   // real expert bytes, small enough to keep threshold residency fixed
    const int64_t ctx = 1024;
    const int slots = 2, batch_rows = 64;
    const bool mtp = false;
    const uint64_t free_bytes = 64 * kGiB;
    const std::vector<uint64_t> free = equal_free(2, free_bytes);
    const SplitPlan required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, mtp, free,
                                                      f.cards, false, 256);
    check(required.ok(), "the priority fixture has a valid required split");
    if (!required.ok()) return;
    SplitOptionalPlanInput input = optional_input(2);
    const SplitOptionalPlan all = optional_plan_for(f, required, free, ctx, slots, batch_rows, mtp, input);
    check(all.batch_pipeline && all.prefill_pipeline && all.automatic_copies && all.cards.size() == 2,
          "the priority fixture starts with batch, prefill and automatic copies enabled");
    if (all.cards.size() != 2) return;
    const uint64_t one_scratch = basalt::kernels::mx_vhead_scratch_bytes();
    check(all.cards[0].vhead_scratch == 2 * one_scratch, "batch planning includes the stage-1 vhead scratch");

    SplitOptionalPlan after_batch = all;
    after_batch.batch_pipeline = false;
    for (SplitOptionalCardPlan& c : after_batch.cards) c.batch_scratch = 0;
    after_batch.cards[0].vhead_scratch = one_scratch;
    SplitOptionalPlan after_prefill = after_batch;
    after_prefill.prefill_pipeline = false;
    after_prefill.prefill_pass_count = 1;
    for (SplitOptionalCardPlan& c : after_prefill.cards) {
        c.prefill_pass_bytes = 0;
        c.prompt_transport = 0;
    }
    SplitOptionalPlan after_window = after_prefill;
    for (SplitOptionalCardPlan& c : after_window.cards) c.window_transport = 0;
    SplitOptionalPlan after_vhead = after_window;
    for (SplitOptionalCardPlan& c : after_vhead.cards) {
        c.vhead_proxy = 0;
        c.vhead_scratch = 0;
    }
    const std::vector<SplitOptionalPlan> stages = {all, after_batch, after_prefill, after_window, after_vhead};
    for (int c = 0; c < 2; ++c) {
        for (size_t i = 0; i + 1 < stages.size(); ++i) {
            if (optional_card_bytes(stages[i].cards[(size_t) c]) == optional_card_bytes(stages[i + 1].cards[(size_t) c]))
                continue;
            check(optional_card_bytes(stages[i].cards[(size_t) c]) > optional_card_bytes(stages[i + 1].cards[(size_t) c]),
                  "each priority stage releases a nonzero bundle on every card that owns it");
        }
    }

    std::vector<uint64_t> keep(2, 0);
    for (int c = 0; c < 2; ++c) keep[(size_t) c] = free_bytes - required.room[(size_t) c];
    const auto at_spare = [&](int card, uint64_t spare) {
        std::vector<uint64_t> at_free = free;
        at_free[(size_t) card] = required.cut.need[(size_t) card] + keep[(size_t) card] + spare;
        SplitPlan on_required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, mtp, at_free,
                                                       f.cards, false, 256);
        check(on_required.ok() && required_kv_matches(f, on_required, ctx, slots) &&
                  same_required_state(required, on_required),
              "each threshold's required plan matches independent recomputation from the fixture");
        check(on_required.room[(size_t) card] == required.cut.need[(size_t) card] + spare &&
                  on_required.spec.room[(size_t) card] == on_required.room[(size_t) card],
              "each threshold preserves the requested room and spare exactly");
        const SplitPlan snapshot = on_required;   // snapshot before optional planning
        SplitOptionalPlanInput off_input = input;
        off_input.enabled = false;
        const SplitOptionalPlan got = optional_plan_for(f, on_required, at_free, ctx, slots, batch_rows, mtp, input);
        check(same_required_plan(snapshot, on_required) && required_kv_matches(f, on_required, ctx, slots) &&
                  got.prompt_rows == input.prompt_rows,
              "optional-on at each threshold preserves the required plan, rooms, KV/expert bytes, and prompt rows");
        const SplitOptionalPlan off = optional_plan_for(f, on_required, at_free, ctx, slots, batch_rows, mtp, off_input);
        check(same_required_plan(snapshot, on_required) && required_kv_matches(f, on_required, ctx, slots) &&
                  off.prompt_rows == input.prompt_rows && optional_max_bytes(off) == 0 && !off.batch_pipeline &&
                  !off.prefill_pipeline && !off.sector_packing && !off.automatic_copies && off.prefill_pass_count == 1,
              "optional-off at each threshold preserves the required plan, rooms, KV/expert bytes, and prompt rows with zero optional bytes");
        return got;
    };

    for (size_t i = 0; i < 4; ++i) {
        for (int c = 0; c < 2; ++c) {
            if (optional_card_bytes(stages[i].cards[(size_t) c]) == optional_card_bytes(stages[i + 1].cards[(size_t) c]))
                continue;
            for (int below = 0; below < 2; ++below) {
                const uint64_t spare = optional_card_bytes(stages[i].cards[(size_t) c]) - (below ? 1 : 0);
                const SplitOptionalPlan got = at_spare(c, spare);
                const SplitOptionalPlan& want = stages[below ? i + 1 : i];
                check(got.batch_pipeline == want.batch_pipeline && got.prefill_pipeline == want.prefill_pipeline &&
                          got.sector_packing == want.sector_packing && got.automatic_copies == want.automatic_copies &&
                          got.prefill_pass_count == want.prefill_pass_count && same_optional_bytes(got, want),
                      "individual and cumulative thresholds shed in batch, prefill, transport, fast-path order");
            }
        }
    }

    std::vector<uint64_t> low_free;
    for (int c = 0; c < 2; ++c) low_free.push_back(required.cut.need[(size_t) c] + keep[(size_t) c] - 1);
    const SplitPlan low_required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, mtp,
                                                          low_free, f.cards, false, 256);
    const SplitOptionalPlan low = optional_plan_for(f, low_required, low_free, ctx, slots, batch_rows, mtp, input);
    check(!low_required.ok() && !low.batch_pipeline && !low.prefill_pipeline && !low.sector_packing &&
              !low.automatic_copies && low.prefill_pass_count == 1 && optional_max_bytes(low) == 0 &&
              low.prompt_rows == input.prompt_rows,
          "an infeasible required plan sheds every optional group without changing prompt rows");

    SplitOptionalPlanInput off_card = input;
    off_card.vram_resident[1] = false;
    check(!optional_plan_for(f, required, free, ctx, slots, batch_rows, mtp, off_card).batch_pipeline,
          "an off-card expert tier disables the batch pipeline");
    SplitOptionalPlanInput no_p2p = input;
    no_p2p.p2p = false;
    const SplitOptionalPlan serial = optional_plan_for(f, required, free, ctx, slots, batch_rows, mtp, no_p2p);
    check(!serial.batch_pipeline && !serial.prefill_pipeline, "without P2P both pipelines retain the serial path");

    OptionalTestCase release = make_optional_test_case(false);
    release.g.n_moe = 28;
    release.g.n_expert = 512;
    release.g.n_used = 10;
    release.g.n_latent = 768;
    release.g.n_ff_exp = 4096;
    release.g.mtp_layers = 1;
    release.pack.geo = release.g;
    release.pack.experts.assign((size_t) release.g.n_moe + 1, ExpertLayer{39, 39, 0, 8 * kMiB});
    const SplitPlan release_required = split_spec_required_of(release.pack, release.g, release.req, KvFmt::Fp8, ctx, 1, 0,
                                                              true, free, release.cards, false, 256);
    check(release_required.ok(), "the release-geometry optional fixture plans");
    if (!release_required.ok()) return;
    SplitOptionalPlanInput sector = optional_input(2);
    // This positive predicate is deliberately scoped to a future private, non-split tier with Task 11 capability.
    sector.shared_pool = false;
    sector.shared_cluster = false;
    const SplitOptionalPlan positive = optional_plan_for(release, release_required, free, ctx, 1, 0, true, sector);
    check(positive.sector_packing, "the post-Task-11 private-tier predicate admits eligible sector packing");
    const auto sector_off = [&](SplitOptionalPlanInput in, const char* what) {
        check(!optional_plan_for(release, release_required, free, ctx, 1, 0, true, in).sector_packing, what);
    };
    SplitOptionalPlanInput unwired;
    unwired.window_rows = sector.window_rows;
    unwired.prompt_rows = sector.prompt_rows;
    unwired.sector_resident.assign(2, true);
    unwired.sector_capable = true;
    check(!optional_plan_for(release, release_required, free, ctx, 1, 0, true, unwired).sector_packing,
          "default inputs keep sector packing disabled until the real tier capability is wired");
    SplitOptionalPlanInput wired = sector;
    wired.shared_pool = true;    // model_tier.cpp joins split tiers to split_pool_
    wired.shared_cluster = true; // profile_layers makes each split tier an ExpertTier split stage
    sector_off(wired, "the real split-tier wiring keeps sector packing disabled before Task 11");
    SplitOptionalPlanInput bad = sector;
    bad.shared_pool = true;
    sector_off(bad, "a shared expert pool disables sector packing");
    bad = sector;
    bad.shared_cluster = true;
    sector_off(bad, "a shared cluster or split stage disables sector packing");
    bad = sector;
    bad.fixed_tier = true;
    sector_off(bad, "a fixed expert tier disables sector packing");
    bad = sector;
    bad.sector_resident[0] = false;
    sector_off(bad, "an off-card or file-backed expert disables sector packing");
    bad = sector;
    bad.sector_capable = false;
    sector_off(bad, "missing sector hardware or pool capability disables sector packing");
    model::LoadRequest fixed_req = release.req;
    fixed_req.diag_tier_vram = 0;
    check(!split_optional_plan_of(release_required, release.pack, release.g, fixed_req, KvFmt::Fp8, ctx, 1, 0, true, free,
                                  release.cards, false, 256, 0, &sector).sector_packing,
          "the fixed-tier request flag is not bypassed by optional planning");

    std::vector<uint64_t> release_low_free;
    for (int c = 0; c < 2; ++c) {
        const uint64_t release_keep = free_bytes - release_required.room[(size_t) c];
        release_low_free.push_back(release_required.cut.need[(size_t) c] + release_keep - 1);
    }
    const SplitPlan release_low_required = split_spec_required_of(release.pack, release.g, release.req, KvFmt::Fp8, ctx, 1, 0,
                                                                  true, release_low_free, release.cards, false, 256);
    const SplitOptionalPlan release_low =
        optional_plan_for(release, release_low_required, release_low_free, ctx, 1, 0, true, sector);
    check(!release_low.sector_packing && !release_low.automatic_copies,
          "the final fast paths are shed after every byte-carrying group");
}

void test_split_vhead_budget_and_exact_logits() {
    // Eligible single-slot planning: the vhead proxy once on card 0 and one scratch, card 1 none.
    OptionalTestCase f = make_optional_test_case(true);
    f.pack.experts[0].blob_bytes = 4096;
    const int64_t ctx = 1024;
    const uint64_t free_bytes = 64 * kGiB;
    const std::vector<uint64_t> free = equal_free(2, free_bytes);
    const SplitPlan required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, 1, 0, false, free, f.cards, false, 256);
    check(required.ok(), "the vhead budget fixture has a valid required split");
    if (!required.ok()) return;
    const SplitPlan snapshot = required;
    const SplitOptionalPlanInput input = optional_input(2);
    const SplitOptionalPlan single = optional_plan_for(f, required, free, ctx, 1, 0, false, input);
    const uint64_t proxy = basalt::kernels::mx_vproxy_bytes((int) f.g.n_embd, f.g.n_vocab);
    const uint64_t scratch = basalt::kernels::mx_vhead_scratch_bytes();
    check(basalt::kernels::mx_vhead_supported((int) f.g.n_embd, (int) f.g.n_vocab, kRows) &&
              !basalt::kernels::mx_vhead_supported((int) f.g.n_embd, (int) f.g.n_vocab, basalt::kernels::kMxVheadMaxCols + 1) &&
              single.cards.size() == 2 && single.cards[0].vhead_proxy == proxy &&
              single.cards[0].vhead_scratch == scratch && single.cards[1].vhead_proxy == 0 &&
              single.cards[1].vhead_scratch == 0 && same_required_plan(snapshot, required),
          "eligible split planning charges the vhead proxy and one scratch once on card 0, required state unchanged");
    // Batch planning adds exactly the stage-1 vhead scratch (Task 17's second stage context).
    const SplitPlan batch_required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, 2, 64, false, free, f.cards, false, 256);
    check(batch_required.ok(), "the batch vhead budget fixture has a valid required split");
    if (!batch_required.ok()) return;
    const SplitOptionalPlan batched = optional_plan_for(f, batch_required, free, ctx, 2, 64, false, input);
    check(batched.batch_pipeline && batched.cards.size() == 2 && batched.cards[0].vhead_proxy == proxy &&
              batched.cards[0].vhead_scratch == 2 * scratch,
          "batch planning charges the stage-1 vhead scratch in addition to the single-slot charge");
    // Unsupported width: zero vhead charge and the required state exactly as computed for that geometry.
    OptionalTestCase bad = f;
    bad.g.n_embd = 1024;
    bad.pack.geo = bad.g;
    check(!basalt::kernels::mx_vhead_supported((int) bad.g.n_embd, (int) bad.g.n_vocab, kRows),
          "the unsupported-width fixture is outside mx_vhead's supported widths");
    const SplitPlan bad_required = split_spec_required_of(bad.pack, bad.g, bad.req, KvFmt::Fp8, ctx, 1, 0, false, free, bad.cards, false, 256);
    check(bad_required.ok(), "the unsupported-width fixture still has a valid required split");
    if (!bad_required.ok()) return;
    const SplitPlan bad_snapshot = bad_required;
    const SplitOptionalPlan bad_plan = optional_plan_for(bad, bad_required, free, ctx, 1, 0, false, input);
    check(bad_plan.cards.size() == 2 && bad_plan.cards[0].vhead_proxy == 0 && bad_plan.cards[0].vhead_scratch == 0 &&
              bad_plan.cards[1].vhead_proxy == 0 && bad_plan.cards[1].vhead_scratch == 0 &&
              same_required_plan(bad_snapshot, bad_required),
          "unsupported geometry charges no vhead storage and leaves the required state unchanged");
    // One byte short of the full optional bundle on card 0: shedding reaches vhead, required state unchanged.
    const uint64_t keep = free_bytes - batch_required.room[0];
    std::vector<uint64_t> at_free = free;
    at_free[0] = batch_required.cut.need[0] + keep + proxy + scratch - 1;
    const SplitPlan tight_required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, 2, 64, false, at_free, f.cards, false, 256);
    check(tight_required.ok() && same_required_state(batch_required, tight_required),
          "the one-byte-short threshold preserves the required state");
    if (!tight_required.ok()) return;
    const SplitPlan tight_snapshot = tight_required;
    const SplitOptionalPlan tight = optional_plan_for(f, tight_required, at_free, ctx, 2, 64, false, input);
    check(same_required_plan(tight_snapshot, tight_required) && !tight.batch_pipeline &&
              tight.cards.size() == 2 && tight.cards[0].vhead_proxy == 0 && tight.cards[0].vhead_scratch == 0,
          "one byte short of the full bundle sheds vhead with the required state unchanged");
}


void test_split_hop_policy_partial_mesh() {
    // Three-card partial P2P mesh: 0->1 and 1->0 verified, 1->2 not verified, 2->1 verified,
    // return 2->0 not verified (0->2 verified). Forward hops and return hops[cards-1] must be
    // selected independently, with each ordered pair probed at most once.
    const std::vector<int> devs = {0, 1, 2};
    int calls[3][3] = {};
    const bool matrix[3][3] = {
        {false, true,  true },
        {true,  false, false},
        {false, true,  false},
    };
    const auto probe = [&](int src, int dst) -> bool {
        if (src >= 0 && src < 3 && dst >= 0 && dst < 3) ++calls[src][dst];
        return src >= 0 && src < 3 && dst >= 0 && dst < 3 ? matrix[src][dst] : false;
    };
    const std::vector<SplitHopTransport> policy = split_hop_policy(devs, false, probe, {true, true, true});
    check(policy.size() == 3 &&
              policy[0] == SplitHopTransport::kPeer &&
              policy[1] == SplitHopTransport::kAsyncMapped &&
              policy[2] == SplitHopTransport::kAsyncMapped,
          "partial 3-card mesh selects kPeer for 0->1 and kAsyncMapped for 1->2 and return 2->0");
    check(calls[0][1] == 1 && calls[1][0] == 1 && calls[1][2] == 1 && calls[2][1] == 1 &&
              calls[2][0] == 1 && calls[0][2] == 1,
          "each ordered adjacent/return pair is probed once");

    // Two-card ring shares ordered pairs between forward (0->1) and return (1->0): probe once per ordered pair.
    int calls2[2][2] = {};
    const auto probe2 = [&](int src, int dst) -> bool {
        if (src >= 0 && src < 2 && dst >= 0 && dst < 2) ++calls2[src][dst];
        return src != dst;
    };
    const std::vector<SplitHopTransport> p2 = split_hop_policy({0, 1}, false, probe2, {true, true});
    check(p2.size() == 2 && p2[0] == SplitHopTransport::kPeer && p2[1] == SplitHopTransport::kPeer &&
              calls2[0][1] == 1 && calls2[1][0] == 1,
          "two-card ring probes each ordered pair once across forward and return hops");

    // Optional storage shed on a single hop falls back to kLegacyMapped only on that hop.
    const std::vector<SplitHopTransport> shed = split_hop_policy(devs, false, probe, {true, false, true});
    check(shed.size() == 3 && shed[0] == SplitHopTransport::kPeer &&
              shed[1] == SplitHopTransport::kLegacyMapped && shed[2] == SplitHopTransport::kAsyncMapped,
          "shedding optional storage falls back to kLegacyMapped only on the shed hop");

    // --diag-gpu-same forces kLegacyMapped on every hop without probing peer access.
    int same_calls = 0;
    const std::vector<SplitHopTransport> same_p = split_hop_policy(
        devs, true, [&](int, int) { ++same_calls; return true; }, {true, true, true});
    check(same_p.size() == 3 && same_p[0] == SplitHopTransport::kLegacyMapped &&
              same_p[1] == SplitHopTransport::kLegacyMapped && same_p[2] == SplitHopTransport::kLegacyMapped &&
              same_calls == 0,
          "--diag-gpu-same selects kLegacyMapped for all hops without peer probing");

    // Actual-row byte accounting for prompt hops vs window_rows() accounting.
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);
    add_block(g, Kind::Sdsa, false);
    add_block(g, Kind::Gdp, true);
    Pack pack = make_pack(g, kBlockBytes);
    const auto cards3 = make_cards(3, 64 * kGiB);
    model::LoadRequest req3 = equal_request(3);
    const std::vector<uint64_t> free3 = equal_free(3, 64 * kGiB);
    const SplitPlan req_plan = split_spec_required_of(pack, g, req3, KvFmt::Fp8, 1024, 1, 0, false, free3, cards3, false, 256);
    check(req_plan.ok(), "3-card partial-mesh required split plans");
    if (req_plan.ok()) {
        SplitOptionalPlanInput in;
        in.enabled = true;
        in.window_rows = 16;
        in.prompt_rows = 352;
        in.hop_transport = policy;
        in.vram_resident.assign(3, true);
        const SplitOptionalPlan opt = split_optional_plan_of(
            req_plan, pack, g, req3, KvFmt::Fp8, 1024, 1, 0, false, free3, cards3, false, 256, 0, &in);
        const uint64_t win_b = split_hop_bytes(16, g.n_embd, SplitHopTransport::kPeer);
        const uint64_t prompt_b = split_hop_bytes(352, g.n_embd, SplitHopTransport::kPeer);
        check(opt.prefill_pipeline && opt.cards.size() == 3 && prompt_b != win_b &&
                  opt.cards[0].window_transport == win_b && opt.cards[1].window_transport == win_b &&
                  opt.cards[2].window_transport == win_b &&
                  opt.cards[0].prompt_transport == prompt_b && opt.cards[1].prompt_transport == prompt_b &&
                  opt.cards[2].prompt_transport == prompt_b,
              "prompt hops account actual prompt_rows bytes rather than window_rows bytes");
    }
}

void test_split_prompt_hop_budget_cap() {
    // The cap is a pure function of the planned per-hop prompt_transport budget, not the runtime chunk size.
    Geometry g = base_geometry();
    const int planned_rows = 352;
    const uint64_t budget = split_hop_bytes(planned_rows, g.n_embd, SplitHopTransport::kPeer);
    check(budget == split_hop_bytes(planned_rows, g.n_embd, SplitHopTransport::kAsyncMapped) &&
              split_prompt_hop_cap_rows(planned_rows, budget, g.n_embd) == planned_rows &&
              split_prompt_hop_cap_rows(planned_rows - 1, budget, g.n_embd) == planned_rows - 1 &&
              split_prompt_hop_cap_rows(16, budget, g.n_embd) == 16,
          "prompt hop cap keeps rows at and below the planned budget unchanged");
    check(split_prompt_hop_cap_rows(8192, budget, g.n_embd) == planned_rows &&
              split_prompt_hop_cap_rows(16384, budget, g.n_embd) == planned_rows &&
              split_hop_bytes(planned_rows, g.n_embd, SplitHopTransport::kPeer) <= budget &&
              split_hop_bytes(8192, g.n_embd, SplitHopTransport::kPeer) > budget &&
              split_handoff_streams_bytes(8192, g.n_embd) >
                  split_handoff_streams_bytes(planned_rows, g.n_embd),
          "prompt hop cap clamps rows above the planned budget, so oversized chunks use the legacy fallback");
    const uint64_t small_budget = split_hop_bytes(100, g.n_embd, SplitHopTransport::kAsyncMapped);
    check(split_prompt_hop_cap_rows(8192, small_budget, g.n_embd) == 100 &&
              split_prompt_hop_cap_rows(50, small_budget, g.n_embd) == 50 &&
              split_prompt_hop_cap_rows(planned_rows, budget, g.n_embd) == planned_rows,
          "prompt hop caps are independent per hop budget");
    check(split_prompt_hop_cap_rows(planned_rows, 0, g.n_embd) == 0 &&
              split_prompt_hop_cap_rows(planned_rows, budget, 0) == 0 &&
              split_prompt_hop_cap_rows(0, budget, g.n_embd) == 0 &&
              split_prompt_hop_cap_rows(-1, budget, g.n_embd) == 0,
          "prompt hop cap is zero for a shed budget or invalid rows/n_embd");
    check(split_card_keep_bytes(true, 256) == (512ull << 20) + (256ull << 20) &&
              split_card_keep_bytes(false, 256) == (512ull << 20) &&
              split_card_keep_bytes(true, 0) == (512ull << 20) &&
              split_card_keep_bytes(true, -1) == (512ull << 20) &&
              split_card_keep_bytes(false, 0) == (512ull << 20),
          "card keep adds reserve_mib only on card 0's device");

    // Planned budgets from split_optional_plan_of: a runtime chunk above planned prompt_rows is capped per hop.
    add_block(g, Kind::Gdp, true);
    add_block(g, Kind::Sdsa, false);
    add_block(g, Kind::Gdp, true);
    Pack pack = make_pack(g, kBlockBytes);
    const auto cards3 = make_cards(3, 64 * kGiB);
    model::LoadRequest req3 = equal_request(3);
    const std::vector<uint64_t> free3 = equal_free(3, 64 * kGiB);
    const SplitPlan req_plan = split_spec_required_of(pack, g, req3, KvFmt::Fp8, 1024, 1, 0, false, free3, cards3, false, 256);
    check(req_plan.ok(), "prompt-hop budget fixture plans");
    if (req_plan.ok()) {
        SplitOptionalPlanInput in;
        in.enabled = true;
        in.window_rows = 16;
        in.prompt_rows = planned_rows;
        in.hop_transport = {SplitHopTransport::kPeer, SplitHopTransport::kAsyncMapped, SplitHopTransport::kAsyncMapped};
        in.vram_resident.assign(3, true);
        const SplitOptionalPlan opt = split_optional_plan_of(
            req_plan, pack, g, req3, KvFmt::Fp8, 1024, 1, 0, false, free3, cards3, false, 256, 0, &in);
        check(opt.prefill_pipeline && opt.prompt_rows == planned_rows && opt.cards.size() == 3 &&
                  opt.cards[0].prompt_transport == budget && opt.cards[1].prompt_transport == budget &&
                  opt.cards[2].prompt_transport == budget &&
                  split_prompt_hop_cap_rows(8192, opt.cards[1].prompt_transport, g.n_embd) == planned_rows &&
                  split_prompt_hop_cap_rows(planned_rows, opt.cards[2].prompt_transport, g.n_embd) == planned_rows,
              "planned prompt_transport budgets cap runtime prompt hops at planned prompt_rows");
        // A legacy hop sheds the prefill prompt transport for every hop (prefill requires usable hops), so caps are zero.
        SplitOptionalPlanInput shed_in = in;
        shed_in.hop_transport = {SplitHopTransport::kPeer, SplitHopTransport::kLegacyMapped, SplitHopTransport::kAsyncMapped};
        const SplitOptionalPlan shed = split_optional_plan_of(
            req_plan, pack, g, req3, KvFmt::Fp8, 1024, 1, 0, false, free3, cards3, false, 256, 0, &shed_in);
        check(!shed.prefill_pipeline && shed.cards.size() == 3 &&
                  shed.cards[0].prompt_transport == 0 && shed.cards[1].prompt_transport == 0 &&
                  shed.cards[2].prompt_transport == 0 && shed.cards[0].window_transport > 0 &&
                  shed.cards[1].window_transport == 0 &&
                  split_prompt_hop_cap_rows(planned_rows, shed.cards[0].prompt_transport, g.n_embd) == 0,
              "a legacy hop sheds planned prompt transport, so prompt hops cap to zero and fall back");
    }

    // Tight free on card 0 sheds batch then prefill (prompt transport) before window transport, preserving required state.
    OptionalTestCase f = make_optional_test_case(true);
    f.pack.experts[0].blob_bytes = 4096;
    const int64_t ctx = 1024;
    const int slots = 2, batch_rows = 64;
    const uint64_t free_bytes = 64 * kGiB;
    const std::vector<uint64_t> free = equal_free(2, free_bytes);
    const SplitPlan required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, false, free,
                                                      f.cards, false, 256);
    check(required.ok(), "prompt-hop shed fixture has a valid required split");
    if (required.ok()) {
        SplitOptionalPlanInput input = optional_input(2);
        const SplitOptionalPlan all = optional_plan_for(f, required, free, ctx, slots, batch_rows, false, input);
        check(all.batch_pipeline && all.prefill_pipeline && all.cards.size() == 2,
              "prompt-hop shed fixture starts with batch and prefill enabled");
        if (all.cards.size() == 2) {
            SplitOptionalPlan after_batch = all;
            after_batch.batch_pipeline = false;
            for (SplitOptionalCardPlan& c : after_batch.cards) c.batch_scratch = 0;
            after_batch.cards[0].vhead_scratch = basalt::kernels::mx_vhead_scratch_bytes();
            SplitOptionalPlan after_prefill = after_batch;
            after_prefill.prefill_pipeline = false;
            after_prefill.prefill_pass_count = 1;
            for (SplitOptionalCardPlan& c : after_prefill.cards) {
                c.prefill_pass_bytes = 0;
                c.prompt_transport = 0;
            }
            const uint64_t keep0 = free_bytes - required.room[0];
            std::vector<uint64_t> at_free = free;
            at_free[0] = required.cut.need[0] + keep0 + optional_card_bytes(after_batch.cards[0]) - 1;
            const SplitPlan on_required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, false,
                                                                 at_free, f.cards, false, 256);
            check(on_required.ok() && same_required_state(required, on_required),
                  "prompt-hop shed threshold preserves the required plan");
            if (on_required.ok()) {
                const SplitPlan snapshot = on_required;
                const SplitOptionalPlan got = optional_plan_for(f, on_required, at_free, ctx, slots, batch_rows, false, input);
                check(same_required_plan(snapshot, on_required) && !got.batch_pipeline && !got.prefill_pipeline &&
                          got.prefill_pass_count == 1 && got.cards.size() == 2 &&
                          got.cards[0].prompt_transport == 0 && got.cards[1].prompt_transport == 0 &&
                          got.cards[0].window_transport > 0 && got.cards[1].window_transport > 0 &&
                          same_optional_bytes(got, after_prefill) &&
                          split_prompt_hop_cap_rows(input.prompt_rows, got.cards[0].prompt_transport, f.g.n_embd) == 0,
                      "tight free sheds prompt transport before window transport, so prompt hops fall back to legacy");
            }
        }
    }
}

void test_split_graph_keys_and_eviction() {
    // Decode key: every scalar in `fields`, keys alone in `bucket`.
    const SplitGraphKey base = split_decode_graph_key(1, 2048, true, false, 1, 2, 0, false, SplitHopTransport::kAsyncMapped);
    check(base.fields == std::vector<uint64_t>{1, 1, 0, 1, 2, 0, 0, 1} && base.bucket == std::vector<int64_t>{2048},
          "split_decode_graph_key stores every scalar in order and keys as the bucket");
    check(split_decode_graph_key(1, 2048, true, false, 1, 2, 0, false, SplitHopTransport::kAsyncMapped) == base,
          "split_decode_graph_key is deterministic for identical scalars");
    check(split_decode_graph_key(0, 2048, true, false, 1, 2, 0, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes card");
    check(split_decode_graph_key(1, 4096, true, false, 1, 2, 0, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes keys bucket");
    check(split_decode_graph_key(1, 2048, false, false, 1, 2, 0, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes all_on_card");
    check(split_decode_graph_key(1, 2048, true, true, 1, 2, 0, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes off_card");
    check(split_decode_graph_key(1, 2048, true, false, 2, 2, 0, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes head");
    check(split_decode_graph_key(1, 2048, true, false, 1, 3, 0, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes rows");
    check(split_decode_graph_key(1, 2048, true, false, 1, 2, 1, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes vhead");
    check(split_decode_graph_key(1, 2048, true, false, 1, 2, 0, true, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes adapted");
    check(split_decode_graph_key(1, 2048, true, false, 1, 2, 0, false, SplitHopTransport::kLegacyMapped) != base &&
          split_decode_graph_key(1, 2048, true, false, 1, 2, 0, false, SplitHopTransport::kPeer) != base,
          "split_decode_graph_key distinguishes copy_out transport");

    // Batch key: every staged scalar in `fields`, ordered segment keys in `bucket`.
    SplitBatchGraphInput in;
    in.card = 0;
    in.session_ids = {11, 22};
    in.row0 = {0, 4};
    in.rows = {4, 2};
    in.heads = {1, 0};
    in.adapters = {-1, 3};
    in.positions = {31, 31};
    in.keys = {1024, 2048};
    in.all_on_card = true;
    in.off_card = false;
    in.total_rows = 6;
    in.copy_out = SplitHopTransport::kLegacyMapped;
    const SplitGraphKey bbase = split_batch_graph_key(in);
    check(bbase.fields == std::vector<uint64_t>{0, 11, 22, 0, 4, 4, 2, 1, 0, 0xFFFFFFFFull, 3, 31, 31, 1, 0, 6, 0} &&
          bbase.bucket == std::vector<int64_t>{1024, 2048},
          "split_batch_graph_key stores every staged scalar in order and segment keys as the bucket");
    const auto mutated = [&](auto fn) {
        SplitBatchGraphInput m = in;
        fn(m);
        return split_batch_graph_key(m);
    };
    check(mutated([](SplitBatchGraphInput& m) { m.card = 1; }) != bbase, "split_batch_graph_key distinguishes card");
    check(mutated([](SplitBatchGraphInput& m) { m.session_ids[1] = 23; }) != bbase, "split_batch_graph_key distinguishes session ids");
    check(mutated([](SplitBatchGraphInput& m) { m.row0[0] = 1; }) != bbase, "split_batch_graph_key distinguishes row0");
    check(mutated([](SplitBatchGraphInput& m) { m.rows[1] = 3; }) != bbase, "split_batch_graph_key distinguishes rows");
    check(mutated([](SplitBatchGraphInput& m) { m.heads[0] = 0; }) != bbase, "split_batch_graph_key distinguishes heads");
    check(mutated([](SplitBatchGraphInput& m) { m.adapters[1] = -1; }) != bbase, "split_batch_graph_key distinguishes adapters");
    check(mutated([](SplitBatchGraphInput& m) { m.positions[0] = 30; }) != bbase, "split_batch_graph_key distinguishes staged positions");
    check(mutated([](SplitBatchGraphInput& m) { m.keys[1] = 1024; }) != bbase, "split_batch_graph_key distinguishes segment keys");
    check(mutated([](SplitBatchGraphInput& m) { std::swap(m.keys[0], m.keys[1]); }) != bbase,
          "split_batch_graph_key bucket order is the segment order");
    check(mutated([](SplitBatchGraphInput& m) { m.all_on_card = false; }) != bbase, "split_batch_graph_key distinguishes all_on_card");
    check(mutated([](SplitBatchGraphInput& m) { m.off_card = true; }) != bbase, "split_batch_graph_key distinguishes off_card");
    check(mutated([](SplitBatchGraphInput& m) { m.total_rows = 7; }) != bbase, "split_batch_graph_key distinguishes total_rows");
    check(mutated([](SplitBatchGraphInput& m) { m.copy_out = SplitHopTransport::kPeer; }) != bbase, "split_batch_graph_key distinguishes copy_out");

    // Cache eviction: only the kept bucket survives; direct/nocapture marks reset on clear.
    SplitGraphCache cache;
    cache.insert(split_decode_graph_key(0, 1024, true, false, 1, 1, 0, false, SplitHopTransport::kLegacyMapped), SplitGraphSet{});
    cache.insert(split_decode_graph_key(0, 2048, true, false, 1, 1, 0, false, SplitHopTransport::kLegacyMapped), SplitGraphSet{});
    cache.insert(split_decode_graph_key(1, 1024, true, false, 1, 1, 0, false, SplitHopTransport::kLegacyMapped), SplitGraphSet{});
    check(cache.size() == 3 && cache.find(base) == nullptr, "SplitGraphCache stores sets by exact key");
    check(cache.evict_bucket({1024}) == 1 && cache.size() == 2, "evict_bucket drops only stale-bucket sets");
    check(cache.evict_bucket({1024}) == 0 && cache.size() == 2, "evict_bucket keeps the current bucket");
    cache.mark_direct(base);
    cache.mark_nocapture(base);
    check(cache.direct(base) && cache.nocapture(base), "SplitGraphCache records direct and nocapture marks");
    check(cache.evict_bucket({999}) == 2 && cache.size() == 0, "evict_bucket with an unseen bucket drops every set");
    cache.clear();
    check(cache.size() == 0 && !cache.direct(base) && !cache.nocapture(base), "SplitGraphCache::clear drops sets and marks");
}

void test_split_decode_graph_key_card0_vhead() {
    // Regression for the split decode graph key: card 0's body and finish_head live in
    // one SplitGraphSet, so both calls must key with the same vhead. The production
    // run_card lambda keys with `c == 0 ? vhead : 0` (head is already passed
    // identically for both card-0 calls); the pre-fix `finish_head ? vhead : 0`
    // keyed the body with vhead 0 and the finish_head with vhead 1/2, so the
    // finish_head lookup missed and was never captured or replayed.
    const auto key_for = [](int c, int vhead) {
        return split_decode_graph_key(c, 1024, true, false, 1, 1, c == 0 ? vhead : 0, false,
                                     SplitHopTransport::kAsyncMapped);
    };
    const SplitGraphKey body1 = key_for(0, 1);
    const SplitGraphKey finish1 = key_for(0, 1);  // finish_head call: same card, same head, same vhead
    check(body1 == finish1 && body1.fields == std::vector<uint64_t>{0, 1, 0, 1, 1, 1, 0, 1} &&
              body1.bucket == std::vector<int64_t>{1024},
          "card-0 body and finish_head share one graph key when vhead == 1");
    const SplitGraphKey body2 = key_for(0, 2);
    const SplitGraphKey finish2 = key_for(0, 2);
    check(body2 == finish2 && body2.fields[5] == 2,
          "card-0 body and finish_head share one graph key when vhead == 2");
    check(key_for(0, 1) != key_for(0, 0) && key_for(0, 2) != key_for(0, 0),
          "card-0 vhead still discriminates the shared key from vhead == 0");
    check(key_for(1, 1) == key_for(1, 2) && key_for(1, 1).fields[5] == 0 && key_for(1, 1) != key_for(0, 1),
          "non-card-0 keys ignore vhead and stay distinct from card 0");
}

}  // namespace

int main() {
    test_index_helpers();
    test_block_bytes();
    test_plan_maps_and_accounting();
    test_refusals_and_flags();
    test_equal_six_card_cut();
    test_zero_moe_and_state_cards();
    test_tier_slice_and_slot_bytes();
    test_card_cells_and_fixed_layout();
    test_split_run_layout();
    test_split_prompt_helpers();
    test_split_async_slice_helpers();
    test_split_part_and_main_card_bytes();
    test_split_batch_scratch();
    test_dry_run_split();
    test_dry_run_split_mtp_accounting();
    test_dry_run_tensor_vision();
    test_dry_run_one_peer_and_refusals();
    test_multi_slot_split_sizing();
    test_mxfp4_sector_layers();
    test_optional_hop_transport();
    test_prompt_path_reserve_real();

    test_optional_plan_preserves_required_state();
    test_optional_plan_sheds_in_priority_order();
    test_split_hop_policy_partial_mesh();
    test_split_prompt_hop_budget_cap();
    test_split_graph_keys_and_eviction();
    test_split_decode_graph_key_card0_vhead();
    test_split_vhead_budget_and_exact_logits();
    return fail ? 1 : 0;
}
