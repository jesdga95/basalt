// src/models/mistral5/split_test_fixtures.hpp - split_test.cpp's shared fixtures: the reference geometry and
// synthetic pack builders, the card and range helpers, and the check() tally every split host test starts from.
#pragma once

#include "models/mistral5/model.hpp"
#include "models/mistral5/split_plan.hpp"
#include "models/mistral5/split_run.hpp"

#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::models::mistral5;
namespace model = basalt::model;
namespace program = basalt::program;

namespace {

int fail = 0;
[[maybe_unused]] void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++fail;
}

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kBlockBytes = 64 * kMiB;

[[maybe_unused]] Geometry base_geometry() {
    Geometry g;
    g.n_embd = 2048;
    g.n_ff = 2048;
    g.n_vocab = 1024;
    g.context_length = 4096;
    g.n_head = 8;
    g.head_dim = 256;
    g.idx_heads = 4;
    g.idx_dim = 128;
    g.top_k = 256;
    g.gdp.heads = 4;
    g.gdp.n = 2;
    g.gdp.conv = 3;
    g.n_expert = 8;
    g.n_used = 2;
    g.n_ff_exp = 512;
    g.n_latent = 512;
    g.n_moe = 0;
    g.mtp_layers = 0;
    g.mtp_depth = 0;
    return g;
}

[[maybe_unused]] void add_block(Geometry& g, Kind kind, bool moe) {
    Block b;
    b.layer = (int) g.blocks.size();
    b.kind = kind;
    if (moe) b.moe = g.n_moe++;
    g.blocks.push_back(b);
}

[[maybe_unused]] void add_tensor(Pack& p, const std::string& name, uint64_t bytes) {
    TensorRef t;
    t.name = name;
    t.bytes = bytes;
    p.tensors[name] = t;
}

[[maybe_unused]] Pack make_pack(const Geometry& g, uint64_t block_bytes) {
    Pack p;
    p.geo = g;
    for (const Block& b : g.blocks) add_tensor(p, "blk." + std::to_string(b.layer) + ".ffn_up", block_bytes);
    return p;
}

[[maybe_unused]] void complete_dry_run_pack(Pack& p, const Geometry& g, uint64_t block_bytes) {
    const auto add = [&](const std::string& name, uint64_t bytes) {
        if (!p.find(name)) add_tensor(p, name, bytes);
    };
    add("output_norm", 0);
    add("readout", 0);
    for (const Block& b : g.blocks) {
        const std::string n = "blk." + std::to_string(b.layer) + ".";
        add(n + (b.kind == Kind::Gdp ? "gdp_in" : "attn_qkv"), block_bytes);
        for (const char* k : {"attn_norm", "attn_read", "attn_write", "attn_retain", "ffn_norm", "ffn_read", "ffn_write",
                              "ffn_retain", "moe_read", "moe_norm", "moe_router_bias", "moe_lat_norm", "moe_router",
                              "moe_lat_down", "moe_lat_up", "shexp_up", "shexp_down", "gdp_out", "gdp_ab", "gdp_conv",
                              "gdp_a_log", "gdp_dt_bias", "gdp_norm", "attn_out", "idx_q", "idx_kw", "idx_q_norm",
                              "idx_q_norm_b", "idx_k_norm", "idx_k_norm_b"})
            add(n + k, 0);
    }
}

[[maybe_unused]] std::vector<model::GpuCards::Card> make_cards(int n, uint64_t free_b) {
    std::vector<model::GpuCards::Card> cards((size_t) n);
    for (int i = 0; i < n; ++i) {
        cards[(size_t) i].device = i;
        cards[(size_t) i].index = i;
        cards[(size_t) i].label = "GPU " + std::to_string(i);
        cards[(size_t) i].free = free_b;
        cards[(size_t) i].info.name = "test";
        cards[(size_t) i].info.smi = i;
    }
    return cards;
}

[[maybe_unused]] model::LoadRequest equal_request(int n) {
    model::LoadRequest req;
    req.gpus.mode = program::GpuMode::Split;
    req.gpus.given.assign((size_t) n, 1.0 / (double) n);
    return req;
}

[[maybe_unused]] std::vector<uint64_t> equal_free(int n, uint64_t free_b) { return std::vector<uint64_t>((size_t) n, free_b); }

[[maybe_unused]] bool ranges_cover(const SplitPlan& p, int blocks, int cards) {
    if ((int) p.block_begin.size() != cards || (int) p.block_end.size() != cards) return false;
    int at = 0;
    for (int c = 0; c < cards; ++c) {
        if (p.block_begin[(size_t) c] != at || p.block_end[(size_t) c] < p.block_begin[(size_t) c]) return false;
        at = p.block_end[(size_t) c];
    }
    return at == blocks;
}

[[maybe_unused]] SplitPlan plan_for(const Pack& pack, const Geometry& g, const model::LoadRequest& req, KvFmt kv, int64_t ctx, int slots,
                   int batch_rows, bool mtp, uint64_t free_b, const std::vector<model::GpuCards::Card>& cards,
                   bool diag_same, int reserve_mib) {
    return split_spec_of(pack, g, req, kv, ctx, slots, batch_rows, mtp, equal_free((int) cards.size(), free_b), cards,
                         diag_same, reserve_mib);
}
}  // namespace
