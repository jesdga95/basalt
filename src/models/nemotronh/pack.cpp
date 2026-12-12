// src/models/nemotronh/pack.cpp - reads the nemotronh pack's meta section into a Pack.
#include "models/nemotronh/pack.hpp"

#include "basalt/artifact/gguf_reader.hpp"   // ggml_type_name, for what a pack's experts are

#include <algorithm>
#include <cstdlib>
#include <sstream>

namespace basalt::models::nemotronh {
namespace {

using core::Json;

double num_or(const Json* j, double d) { return j && j->is_number() ? j->num() : d; }

// "layer up_type down_type offset blob" per line after a "# experts vN" header; layers without experts are absent.
bool read_expert_layout(const core::ModelFile& file, int n_layers, std::vector<ExpertLayer>& out, std::string& err) {
    std::vector<uint8_t> text;
    if (!file.read("experts.layout", text, err)) return false;
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    int version = 0;
    while (std::getline(in, line)) {
        if (line.rfind("# experts v", 0) == 0) version = std::atoi(line.c_str() + 11);
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long l, gu, d, up = -1;
        unsigned long long off, by;
        if (!(ls >> l >> gu >> d >> off >> by) || l < 0 || l >= n_layers || (version >= 7 && !(ls >> up))) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        if (gu == 0 || d == 0) {
            err = "experts.layout: layer " + std::to_string(l) + "'s experts are " + ggml_type_name((uint32_t) gu) + " (up) and " +
                  ggml_type_name((uint32_t) d) + " (down); nemotronh computes them in their packed formats";
            return false;
        }
        if ((size_t) l >= out.size()) out.resize((size_t) l + 1);
        out[(size_t) l] = {(int) gu, (int) d, off, by};
    }
    return true;
}

// A per-layer array of the geometry (the GGUF writes some keys as one number per layer): its largest value.
int max_of(const Json* j) {
    if (!j) return 0;
    if (j->is_number()) return (int) j->num();
    int m = 0;
    if (j->is_array())
        for (const Json& x : j->items) m = std::max(m, (int) x.num());
    return m;
}

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "nemotronh") {
        err = path + ": not a nemotronh pack";
        return false;
    }
    const Json* gj = meta.get("geometry");
    const Json* tj = meta.get("tensors");
    if (!gj || !gj->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no geometry / tensors";
        return false;
    }
    Geometry& g = p.geo;
    std::vector<std::string> missing;
    auto at = [&](const char* k) {
        const Json* j = gj->get(k);
        if (!j || !j->is_number()) {
            missing.emplace_back(k);
            return 0.;
        }
        return j->num();
    };
    auto opt = [&](const char* k, double d) { return num_or(gj->get(k), d); };
    g.n_layers = (int) at("block_count");
    g.n_embd = (int) at("embedding_length");
    g.n_vocab = (int) at("vocab_size");
    g.n_head = (int) at("attention.head_count");
    g.ssm_conv = (int) at("ssm.conv_kernel");
    g.ssm_state = (int) at("ssm.state_size");
    g.ssm_groups = (int) at("ssm.group_count");
    g.ssm_inner = (int) at("ssm.inner_size");
    g.ssm_heads = (int) at("ssm.time_step_rank");
    g.rms_eps = (float) opt("attention.layer_norm_rms_epsilon", 1e-5);
    g.context_length = (int64_t) opt("context_length", 0);
    g.n_head_kv = max_of(gj->get("attention.head_count_kv"));
    g.head_dim = (int) opt("attention.key_length", g.n_head > 0 ? g.n_embd / g.n_head : 0);
    g.n_ff = max_of(gj->get("feed_forward_length"));
    g.n_expert = (int) opt("expert_count", 0);
    g.n_used = (int) opt("expert_used_count", 0);
    g.n_shared = (int) opt("expert_shared_count", 0);
    g.n_ff_exp = (int) opt("expert_feed_forward_length", 0);
    g.n_ff_shexp = (int) opt("expert_shared_feed_forward_length", g.n_ff_exp);
    g.latent = (int) opt("moe_latent_size", 0);
    g.expert_scale = (float) opt("expert_weights_scale", 1.0);
    if (const Json* j = gj->get("expert_weights_norm"); j && j->type == Json::Type::Bool) g.expert_norm = j->b;
    if (const Json* j = gj->get("layer_kinds"); j && j->is_string())
        g.kinds = j->s;
    else
        missing.emplace_back("layer_kinds");
    if (!missing.empty()) {
        err = path + ": meta.geometry lacks";
        for (const std::string& k : missing) err += " " + k + ",";
        err.pop_back();
        return false;
    }
    if (const Json* j = gj->get("nextn_layer_kinds"); j && j->is_string()) g.nextn_kinds = j->s;
    if (g.nextn_kinds.find_first_not_of("ME*-") != std::string::npos) {
        err = path + ": meta.geometry.nextn_layer_kinds '" + g.nextn_kinds + "' names a layer kind nemotronh does not run";
        return false;
    }
    if (g.n_layers <= 0 || (int) g.kinds.size() != g.n_layers || g.kinds.find_first_not_of("ME*-") != std::string::npos) {
        err = path + ": meta.geometry.layer_kinds '" + g.kinds + "' does not describe " + std::to_string(g.n_layers) + " layers";
        return false;
    }
    if (g.ssm_heads <= 0 || g.ssm_inner % g.ssm_heads || g.ssm_groups <= 0 || g.ssm_heads % g.ssm_groups) {
        err = path + ": the Mamba-2 geometry (" + std::to_string(g.ssm_heads) + " heads, " + std::to_string(g.ssm_inner) +
              " inner, " + std::to_string(g.ssm_groups) + " groups) does not divide";
        return false;
    }
    if (g.count('*') > 0 && (g.n_head_kv <= 0 || g.n_head % g.n_head_kv || g.head_dim <= 0)) {
        err = path + ": the attention geometry (" + std::to_string(g.n_head) + " heads over " + std::to_string(g.n_head_kv) +
              " KV heads of " + std::to_string(g.head_dim) + ") does not divide";
        return false;
    }
    for (const char* k : {"expert_group_count", "expert_group_used_count"})
        if (const Json* j = gj->get(k); j && j->is_number() && (int) j->num() != 1) {
            err = path + ": " + k + " is " + std::to_string((int) j->num()) + "; nemotronh selects its experts across all of them";
            return false;
        }
    if (const Json* gk = meta.get("gguf_kv"))
        if (const Json* t = gk->get("tokenizer.ggml.tokens"); t && (int) t->count != g.n_vocab) {
            err = path + ": geometry vocab_size " + std::to_string(g.n_vocab) + " disagrees with the vocabulary's " +
                  std::to_string(t->count) + " tokens";
            return false;
        }

    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = (int) num_or(t.get("type_id"), 0);
        if (const Json* sh = t.get("shape"))
            for (const Json& d : sh->items) r.shape.push_back(d.u64());
        r.bytes = (uint64_t) num_or(t.get("bytes"), 0);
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
    if (g.count('E') > 0) {
        p.experts_range = p.file.range("experts");
        if (!read_expert_layout(p.file, g.n_all(), p.experts, err)) return false;
        for (int l = 0; l < g.n_all(); ++l) {
            const bool listed = l < (int) p.experts.size() && p.experts[(size_t) l].blob_bytes != 0;
            if (listed != (g.kind_any(l) == 'E')) {
                err = path + ": layer " + std::to_string(l) + " is '" + std::string(1, g.kind_any(l)) + "' but the experts.layout " +
                      (listed ? "lists" : "does not list") + " it";
                return false;
            }
        }
    }
    return true;
}

}  // namespace basalt::models::nemotronh
