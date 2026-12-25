// src/models/dory2/pack.cpp - reads the dory2 pack's meta section into a Pack, and checks its tensor table.
#include "models/dory2/pack.hpp"

#include <algorithm>

namespace basalt::models::dory2 {
namespace {

using core::Json;

/// Reads required numbers by name; a missing one is listed.
struct Reader {
    const Json& o;
    std::vector<std::string> missing;
    double num(const char* k) {
        const Json* j = o.get(k);
        if (!j || !j->is_number()) {
            missing.emplace_back(k);
            return 0;
        }
        return j->num();
    }
    /// A number an int cannot hold is refused as if it were missing.
    int i(const char* k) {
        const double v = num(k);
        if (v >= -2147483648.0 && v <= 2147483647.0) return (int) v;
        missing.emplace_back(std::string(k) + " in the range of an int");
        return 0;
    }
};

bool geometry_from(const Json& gj, Geometry& g, std::string& err) {
    Reader r{gj, {}};
    g.n_embd = r.i("hidden_size");
    g.n_vocab = r.i("vocab_size");
    g.n_ff = r.i("intermediate_size");
    g.n_head = r.i("num_attention_heads");
    g.n_kv_head = r.i("num_key_value_heads");
    g.head_dim = r.i("head_dim");
    g.gdp_hk = r.i("linear_num_key_heads");
    g.gdp_k = r.i("linear_key_head_dim");
    g.gdp_hv = r.i("linear_num_value_heads");
    g.gdp_v = r.i("linear_value_head_dim");
    g.gdp_m = r.i("linear_num_householder");
    g.conv = r.i("linear_conv_kernel_dim");
    g.n_in = r.i("n_input_layers");
    g.n_rec = r.i("n_recurrent_layers");
    g.n_out = r.i("n_output_layers");
    g.cond_dim = r.i("loop_conditioning_hidden_size");
    g.adapter_rank = r.i("loop_adapter_rank");
    g.max_loops = r.i("loop_conditioning_max_loops");
    g.default_loops = r.i("n_recurrent_loops");
    g.eps = (float) r.num("rms_norm_eps");
    g.context = r.i("max_position_embeddings");
    const int declared = r.i("num_hidden_layers");
    if (!r.missing.empty()) {
        err = "meta.geometry lacks";
        for (size_t k = 0; k < r.missing.size(); ++k) err += (k ? ", " : " ") + r.missing[k];
        return false;
    }
    if (const Json* ha = gj.get("hidden_act"); ha && ha->is_string()) g.hidden_act = ha->s;
    if (const Json* tw = gj.get("tie_word_embeddings"); tw && tw->type == Json::Type::Bool) g.tie_word_embeddings = tw->b;
    if (const Json* im = gj.get("loop_input_mixing"); im && im->type == Json::Type::Bool) g.input_mixing = im->b;
    if (const Json* pq = gj.get("per_tensor_quantization"))
        g.per_tensor_quantization = pq->type != Json::Type::Null && !(pq->type == Json::Type::Bool && !pq->b);
    const Json* lt = gj.get("layer_types");
    if (!lt || !lt->is_array() || lt->count != lt->items.size()) {
        err = "meta.geometry layer_types is not a short enough array";
        return false;
    }
    for (const Json& x : lt->items) {
        if (x.is_string() && x.s == "linear_attention") g.kinds.push_back(Kind::Gdp);
        else if (x.is_string() && x.s == "full_attention") g.kinds.push_back(Kind::Attention);
        else if (x.is_string() && x.s == "mlp") g.kinds.push_back(Kind::Mlp);
        else {
            err = "meta.geometry layer_types entry is not linear_attention, full_attention or mlp";
            return false;
        }
    }
    if (g.n_layers() != declared) {
        err = "layer_types has " + std::to_string(g.n_layers()) + " entries, num_hidden_layers is " + std::to_string(declared);
        return false;
    }
    return true;
}

bool uint_of(const Json* j, uint64_t& out) {
    if (!j || !j->is_number()) return false;
    out = j->u64();
    return true;
}

/// Whether a matrix may be packed: a per-tensor-quantized pack, and never the embedding.
bool quant_ok(const TensorSpec& w, const Geometry& g) {
    return w.matrix && g.per_tensor_quantization && w.name != "token_embd.weight";
}

/// The type a tensor may have: F32 for vectors; BF16, or NVFP4 and MXFP8 where quant is allowed, for matrices.
bool type_ok(const TensorSpec& w, uint64_t type, bool quant) {
    if (!w.matrix) return type == (uint64_t) kTypeF32;
    return type == (uint64_t) kTypeBf16 || (quant && (type == (uint64_t) kTypeNvfp4 || type == (uint64_t) kTypeMxfp8));
}

}  // namespace

std::vector<TensorSpec> expected_tensors(const Geometry& g) {
    std::vector<TensorSpec> out;
    // `logical` is the checkpoint's row-major order
    auto add = [&](const std::string& name, bool matrix, std::vector<uint64_t> logical) {
        TensorSpec t;
        t.name = name;
        t.matrix = matrix;
        t.shape.assign(logical.rbegin(), logical.rend());
        out.push_back(std::move(t));
    };
    const uint64_t D = g.n_embd, V = g.n_vocab, F = g.n_ff, C = g.cond_dim, R = g.adapter_rank;
    const uint64_t H = g.n_head, KV = g.n_kv_head, hd = g.head_dim;
    const uint64_t Ck = (uint64_t) g.gdp_hk * g.gdp_k, Hv = g.gdp_hv, Cv = (uint64_t) g.gdp_hv * g.gdp_v;
    const uint64_t nh = g.gdp_m, K = g.conv;
    const uint64_t conv = Ck + nh * Ck + nh * Cv;   // mixed = concat(v, k, q)

    add("token_embd.weight", true, {V, D});
    add("output.weight", true, {V, D});
    add("output_norm.weight", false, {D});
    for (int p = 0; p < g.n_layers(); ++p) {
        const std::string b = "blk." + std::to_string(p) + ".";
        add(b + "norm.weight", false, {D});
        switch (g.kinds[p]) {
            case Kind::Gdp:
                add(b + "gdp_q.weight", true, {Ck, D});
                add(b + "gdp_k.weight", true, {nh * Ck, D});
                add(b + "gdp_v.weight", true, {nh * Cv, D});
                add(b + "gdp_z.weight", true, {Cv, D});
                add(b + "gdp_a.weight", true, {Hv, D});
                add(b + "gdp_b.weight", true, {nh * Hv, D});
                add(b + "gdp_out.weight", true, {D, Cv});
                add(b + "gdp_conv.weight", false, {conv, K});
                add(b + "gdp_a_log", false, {Hv});
                add(b + "gdp_dt", false, {Hv});
                add(b + "gdp_norm.weight", false, {Cv});
                break;
            case Kind::Attention:
                add(b + "attn_q.weight", true, {H * hd, D});
                add(b + "attn_k.weight", true, {KV * hd, D});
                add(b + "attn_v.weight", true, {KV * hd, D});
                add(b + "attn_output.weight", true, {D, H * hd});
                break;
            case Kind::Mlp:
                add(b + "ffn_up.weight", true, {F, D});
                add(b + "ffn_down.weight", true, {D, F});
                break;
        }
        if (p >= g.n_in) {
            for (const char* hf : {"cond_gamma", "cond_beta", "cond_gate"}) {
                add(b + hf + ".weight", true, {D, C});
                add(b + hf + ".bias", false, {D});
            }
            add(b + "cond_adapter_gate.weight", true, {R, C});
            add(b + "cond_adapter_gate.bias", false, {R});
            add(b + "adapter_up.weight", true, {D, R});
            add(b + "adapter_down.weight", true, {R, D});
        }
    }
    add("cond_mlp_0.weight", true, {C, 2 * C});
    add("cond_mlp_0.bias", false, {C});
    add("cond_mlp_2.weight", true, {C, C});
    add("cond_mlp_2.bias", false, {C});
    for (const char* s : {"loop_entry_gamma", "loop_entry_beta", "loop_exit_gate", "loop_input_mix"}) {
        add(std::string(s) + ".weight", true, {D, C});
        add(std::string(s) + ".bias", false, {D});
    }
    add("loop_entry_norm.weight", false, {D});
    add("state_update.weight", true, {D, D});
    add("state_update.bias", false, {D});
    add("state_alpha", false, {D});
    return out;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != kArch) {
        err = path + ": not a dory2 pack";
        return false;
    }
    const Json* gj = meta.get("geometry");
    const Json* tj = meta.get("tensors");
    if (!gj || !gj->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no geometry / tensors";
        return false;
    }
    std::string why;
    if (!geometry_from(*gj, p.geo, why)) {
        err = path + ": " + why;
        return false;
    }
    if (why = p.geo.check(); !why.empty()) {
        err = path + ": " + why;
        return false;
    }
    const core::ModelFile::Section* sec = p.file.find("gguf");
    if (!sec) {
        err = path + ": no gguf section";
        return false;
    }
    std::vector<TensorSpec> want = expected_tensors(p.geo);
    // An NVFP4 matrix X.weight is followed by its matrix scale X.scale, F32 [1].
    const size_t n_expected = want.size();
    for (size_t i = 0; i < n_expected; ++i) {
        uint64_t ty = 0;
        if (!want[i].matrix || !uint_of(tj->get(want[i].name) ? tj->get(want[i].name)->get("type_id") : nullptr, ty) ||
            ty != (uint64_t) kTypeNvfp4)
            continue;
        TensorSpec s;
        s.name = want[i].name.substr(0, want[i].name.size() - 7) + ".scale";
        s.shape = {1};
        want.push_back(std::move(s));
    }
    for (const auto& [name, t] : tj->members) {
        if (std::none_of(want.begin(), want.end(), [&](const TensorSpec& w) { return w.name == name; })) {
            err = path + ": unknown tensor " + name;
            return false;
        }
    }
    for (const TensorSpec& w : want) {
        const Json* t = tj->get(w.name);
        if (!t || !t->is_object()) {
            err = path + ": missing tensor " + w.name;
            return false;
        }
        uint64_t type_id = 0, bytes = 0, off = 0, n = 1;
        if (!uint_of(t->get("type_id"), type_id) || !type_ok(w, type_id, quant_ok(w, p.geo))) {
            err = path + ": tensor " + w.name + " is not " + (w.matrix ? "BF16" : "F32");
            return false;
        }
        const Json* sh = t->get("shape");
        if (!sh || !sh->is_array() || sh->items.size() != w.shape.size() || sh->count != w.shape.size()) {
            err = path + ": tensor " + w.name + " has the wrong rank";
            return false;
        }
        for (size_t i = 0; i < w.shape.size(); ++i) {
            if (sh->items[i].u64() != w.shape[i]) {
                err = path + ": tensor " + w.name + " has the wrong shape";
                return false;
            }
            n *= w.shape[i];
        }
        const bool quantized = type_id == (uint64_t) kTypeNvfp4 || type_id == (uint64_t) kTypeMxfp8;
        const uint64_t want_bytes = quantized ? packed_bytes((int) type_id, (int64_t) w.shape[0], (int64_t) w.shape[1])
                                              : n * (w.matrix ? 2 : 4);
        if (!uint_of(t->get("bytes"), bytes) || want_bytes == 0 || bytes != want_bytes) {
            err = path + ": tensor " + w.name + " has the wrong byte count";
            return false;
        }
        if (!uint_of(t->get("offset"), off) || off > sec->bytes || bytes > sec->bytes - off) {
            err = path + ": tensor " + w.name + " lies outside the gguf section";
            return false;
        }
        TensorRef r;
        r.name = w.name;
        r.type = (int) type_id;
        r.shape = w.shape;
        r.offset = sec->offset + off;
        r.bytes = bytes;
        p.tensors.emplace(w.name, std::move(r));
    }
    return true;
}

}  // namespace basalt::models::dory2
