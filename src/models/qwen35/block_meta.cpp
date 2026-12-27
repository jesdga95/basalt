// src/models/qwen35/block_meta.cpp - the pack's DFlash 2 block drafter's shape (qwen35.dflash.* metadata).
#include "models/qwen35/loaded.hpp"

namespace basalt::models::qwen35 {

bool block_meta(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err) {
    const auto u = [&](const char* k) { const MetaValue* v = gg.get(std::string("qwen35.dflash.") + k); return v ? (int) v->u : 0; };
    const auto f = [&](const char* k) { const MetaValue* v = gg.get(std::string("qwen35.dflash.") + k); return v ? (float) v->num() : 0.0f; };
    d.block = u("block_size");
    d.mask_id = u("mask_token_id");
    d.conv_group = u("conv_group");
    d.rank = u("selector_rank");
    d.top_k = u("selector_top_k");
    d.window = u("sliding_window");
    d.n_head = u("attention.head_count");
    d.n_kv = u("attention.head_count_kv");
    d.head_dim = u("attention.key_length");
    d.theta = f("rope.freq_base");
    d.eps = f("attention.layer_norm_rms_epsilon");
    const int n_blocks = u("block_count");
    d.target_layers.clear();
    if (const MetaValue* t = gg.get("qwen35.dflash.target_layers"))
        for (const MetaValue& x : t->items) d.target_layers.push_back((int) x.u);
    bool targets_ok = !d.target_layers.empty();
    for (int tl : d.target_layers) targets_ok = targets_ok && tl >= 0 && tl < n_layers;
    const int ck = u("conv_kernel");
    const bool conv_ok = (ck == 0 && d.conv_group == 0) || (ck == 2 && d.conv_group > 0 && H % d.conv_group == 0);
    if (d.block < 2 || d.block > 16 || !targets_ok || !conv_ok || n_blocks <= 0 ||
        d.n_kv <= 0 || d.n_head <= 0 || d.n_head % d.n_kv != 0 || d.n_head / d.n_kv > 8 ||
        (d.head_dim != 128 && d.head_dim != 256) || d.top_k <= 0 || d.top_k > 64 || d.rank <= 0 ||
        d.window <= 0) {
        err = "qwen35: the pack's block drafter has a shape the engine does not run";
        return false;
    }
    d.layers.clear();
    for (int l = 0; l < n_blocks; ++l) d.layers.emplace_back();
    d.present = true;
    return true;
}

}  // namespace basalt::models::qwen35
