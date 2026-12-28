// src/models/flint/pack.cpp - reads the Flint pack's meta section.
#include "models/flint/pack.hpp"

#include "basalt/model/pack_json.hpp"

#include <sstream>

namespace basalt::models::flint {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "flint") {
        err = path + ": not a flint pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    std::string missing;
    auto k = [&](const std::string& s) {
        const Json* j = kv->get("flint." + s);
        if (!j && missing.empty()) missing = "flint." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    Geometry& g = p.geo;
    g.n_layers = (int) num("block_count");
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_head = (int) num("attention.head_count");
    g.n_kv = (int) num("attention.head_count_kv");
    g.window = (int) num("attention.sliding_window");
    g.swa = bools(k("attention.sliding_window_pattern"));
    g.rope = bools(k("attention.rope_pattern"));
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.rope_base = (float) num("rope.freq_base");
    g.context_length = (int64_t) num("context_length");
    g.lead = (int) num("leading_dense_block_count");
    g.n_expert = (int) num("expert_count");
    g.n_used = (int) num("expert_used_count");
    g.n_ff_exp = (int) num("expert_feed_forward_length");
    g.n_ff_shexp = (int) num("expert_shared_feed_forward_length");
    const bool gate_ok = (int) num("expert_gating_func") == 2 && num("expert_weights_scale") == 1.0;
    const Json* wn = k("expert_weights_norm");
    const int hd_k = (int) num("attention.key_length"), hd_v = (int) num("attention.value_length");
    if (const Json* t = kv->get("tokenizer.ggml.tokens")) g.n_vocab = (int) t->count;
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    if (g.n_layers <= 0 || (int) g.swa.size() != g.n_layers || (int) g.rope.size() != g.n_layers || g.n_vocab <= 0 ||
        g.window <= 0 || g.lead < 1 || g.lead >= g.n_layers) {
        err = path + ": meta.gguf_kv's flint geometry is incomplete";
        return false;
    }
    const int group = g.n_kv > 0 && g.n_head % g.n_kv == 0 ? g.n_head / g.n_kv : 0;
    if (hd_k != kHeadDim || hd_v != kHeadDim || g.n_head > kMaxHeads || group < 1 || group > kMaxGroup || (group & (group - 1))) {
        err = path + ": a Flint attention layout this engine does not run (heads of 128, at most " + std::to_string(kMaxHeads) +
              " query heads, a power of two up to " + std::to_string(kMaxGroup) + " per key head)";
        return false;
    }
    if (!gate_ok || !wn || !wn->b) {
        err = path + ": a Flint router this engine does not run (sigmoid scores, the chosen ones normalised to 1)";
        return false;
    }
    // the NVFP4 products take rows in 128s and K in 256s
    if (g.n_embd % 256 || g.n_ff % 256 || g.n_ff_shexp % 256 || g.n_ff_exp % 128 || g.n_vocab % 128 || g.n_expert > 256 ||
        g.n_used < 1 || g.n_used * kBatchRows > kMoePairs) {
        err = path + ": Flint widths this engine does not run";
        return false;
    }

    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        std::string section = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) section = s->s;
        const core::ModelFile::Section* sec = p.file.find(section);
        if (!sec) {
            err = path + ": tensor " + name + " names a missing section " + section;
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }

    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    p.experts.assign((size_t) g.moe_layers(), ExpertLayer{});
    std::vector<bool> seen((size_t) g.moe_layers(), false);
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long l, gu, dt;
        unsigned long long off, by;
        if (!(ls >> l >> gu >> dt >> off >> by) || l < g.lead || l >= g.n_layers || seen[(size_t) (l - g.lead)]) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        p.experts[(size_t) (l - g.lead)] = {(int) gu, (int) dt, off, by};
        seen[(size_t) (l - g.lead)] = true;
    }
    for (int i = 0; i < g.moe_layers(); ++i)
        if (!seen[(size_t) i]) {
            err = "experts.layout lists no experts for layer " + std::to_string(g.lead + i);
            return false;
        }
    return true;
}

}  // namespace basalt::models::flint
