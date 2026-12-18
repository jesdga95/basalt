// src/models/museglimmer/pack.cpp - reads the Muse Glimmer pack's meta section.
#include "models/museglimmer/pack.hpp"

#include "basalt/model/pack_json.hpp"

namespace basalt::models::museglimmer {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "museglimmer") {
        err = path + ": not a museglimmer pack";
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
        const Json* j = kv->get("museglimmer." + s);
        if (!j && missing.empty()) missing = "museglimmer." + s;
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
    g.hd = (int) num("attention.key_length");
    g.window = (int) num("attention.sliding_window");
    g.swa = bools(k("attention.sliding_window_pattern"));
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.post_eps = (float) num("attention.post_norm_epsilon");
    g.q_scale = (float) num("attention.q_scale");
    g.rope_base = (float) num("rope.freq_base");
    g.out_mult = (float) num("output_multiplier");
    g.softcap = (float) num("final_logit_softcapping");
    g.image_token = (int) num("image_token_id");
    g.context_length = (int64_t) num("context_length");
    if (const Json* t = kv->get("tokenizer.ggml.tokens")) g.n_vocab = (int) t->count;
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    if (g.n_layers <= 0 || (int) g.swa.size() != g.n_layers || g.n_vocab <= 0 || g.n_embd % 256 || g.n_ff % 256 || g.window <= 0 ||
        g.softcap <= 0.f || g.rms_eps <= 0.f || g.post_eps <= 0.f || g.q_scale <= 0.f || g.out_mult <= 0.f) {
        err = path + ": meta.gguf_kv's museglimmer geometry is incomplete";
        return false;
    }
    if (g.hd != kHeadDim || g.n_kv < 1 || g.n_head % g.n_kv || g.n_head > kMaxHeads || g.n_head / g.n_kv > kMaxGroup ||
        (g.n_head / g.n_kv & (g.n_head / g.n_kv - 1)) || (g.n_head * g.hd) % 256) {
        err = path + ": a Muse Glimmer attention layout this engine does not run (heads of 128, at most " +
              std::to_string(kMaxHeads) + " query heads, a power of two up to " + std::to_string(kMaxGroup) + " per key head)";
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
    return true;
}

}  // namespace basalt::models::museglimmer
