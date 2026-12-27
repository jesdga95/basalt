// src/models/mistral5/split_test_dry_run.cpp - host tests of split planning: the blocks' ranges, bytes and cells, the local MoE
// and state indices, the cut's refusals and flags, and the room and need accounting, over synthetic geometries.
#include "basalt/kernels/mx_vhead.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/split_plan.hpp"
#include "models/mistral5/split_run.hpp"
#include "models/mistral5/split_test_fixtures.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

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

}  // namespace

int main() {
    test_dry_run_split();
    test_dry_run_split_mtp_accounting();
    test_dry_run_one_peer_and_refusals();
    test_multi_slot_split_sizing();
    test_mxfp4_sector_layers();
    test_dry_run_tensor_vision();
    return fail ? 1 : 0;
}
