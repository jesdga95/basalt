#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::muse_glimmer {

constexpr int kTypeF32 = 0, kTypeQ8_0 = 8, kTypeBf16 = 30, kTypeNvfp4 = 40, kTypeF8 = 44, kTypeNvfp4Planes = 45;

inline std::string linear_type_error(const std::string& base, uint32_t type, int64_t rows, int64_t cols) {
    if (type == kTypeNvfp4)
        return "muse_glimmer: " + base + ".weight is NVFP4 in ggml blocks; expected NVFP4_PLANES";
    if (type != kTypeQ8_0 && type != kTypeNvfp4Planes && type != kTypeF8 && type != kTypeBf16)
        return "muse_glimmer: " + base + ".weight is " + ggml_type_name(type) +
               "; expected Q8_0, NVFP4_PLANES, F8_E4M3 or BF16";
    if (type == kTypeNvfp4Planes && !kernels::nvfp4p::fits(rows, cols))
        return "muse_glimmer: " + base + ".weight: NVFP4_PLANES of " + std::to_string(rows) + " x " +
               std::to_string(cols);
    if ((type == kTypeF8 || type == kTypeBf16) && cols % 256 != 0)
        return "muse_glimmer: " + base + ".weight: rows of " + std::to_string(cols) + " values (expected multiple of 256)";
    return {};
}

inline const MetaValue* key(const GgufFile& g, const char* suffix) {
    if (const MetaValue* v = g.get(std::string("muse_glimmer.") + suffix)) return v;
    return g.get(std::string("muse-glimmer.") + suffix);
}

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = key(g, suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "muse_glimmer" && arch->s != "muse-glimmer")
        return "architecture is '" + arch->s + "', this adapter requires 'muse_glimmer'";
    for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "attention.head_count",
                          "attention.head_count_kv", "attention.key_length", "attention.sliding_window"})
        if (key_u(g, k) == 0) return std::string("missing or zero muse_glimmer.") + k;
    if (!g.get("tokenizer.ggml.tokens")) return "missing tokenizer.ggml.tokens";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = "muse_glimmer";
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

inline dense::Geometry geometry(const GgufFile& g, std::string& err) {
    dense::Geometry o;
    o.n_layers = (int) key_u(g, "block_count");
    o.n_embd = (int) key_u(g, "embedding_length");
    o.n_ff = (int) key_u(g, "feed_forward_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) o.n_vocab = (int) t->count;
    o.n_head = (int) key_u(g, "attention.head_count");
    o.n_kv = (int) key_u(g, "attention.head_count_kv");
    o.head_dim = (int) key_u(g, "attention.key_length");
    o.context_length = (int64_t) key_u(g, "context_length");
    o.eps = 1e-5f;
    if (const MetaValue* e = key(g, "attention.layer_norm_rms_epsilon")) o.eps = (float) e->num();
    o.post_norm_eps = 1e-8f;
    o.embd_norm = true;
    o.separate_attn_gate = true;
    if (const MetaValue* ls = key(g, "logit_scale")) o.logit_scale = (float) ls->num();
    if (const MetaValue* sc = key(g, "final_logit_softcapping")) o.logit_softcap = (float) sc->num();
    o.swa_window = (int) key_u(g, "attention.sliding_window");
    o.rope.rot = o.head_dim;
    o.rope.theta = 500000.0f;
    if (const MetaValue* f = key(g, "rope.freq_base")) o.rope.theta = (float) f->num();
    o.rope.interleaved = true;
    if (const TensorInfo* out = g.find("output.weight"); out && out->shape.size() >= 2 && out->shape[1] >= (uint64_t) o.n_vocab)
        o.head_rows_pad = (int64_t) out->shape[1];
    else
        o.head_rows_pad = (o.n_vocab + 127) / 128 * 128;
    const MetaValue* pat = key(g, "attention.sliding_window_pattern");
    o.kinds.assign((size_t) o.n_layers, dense::Mixer::Attention);
    o.swa.resize((size_t) o.n_layers, false);
    o.nope.resize((size_t) o.n_layers, false);
    for (int il = 0; il < o.n_layers; ++il) {
        const bool is_swa = (pat && pat->items.size() == (size_t) o.n_layers) ? (pat->items[(size_t) il].u != 0)
                                                                              : ((il + 1) % 4 != 0);
        o.swa[(size_t) il] = is_swa;
        o.nope[(size_t) il] = !is_swa;
    }
    if (err.empty()) err = o.check();
    return o;
}

}  // namespace basalt::models::muse_glimmer
