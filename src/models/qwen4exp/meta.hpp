// src/models/qwen4exp/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <string>

namespace basalt::models::qwen4exp {

/// The geometry a pack's metadata states.  The layer count and the expert count are the pack's own; every other width is
/// a kernel contract, so a pack whose metadata names another one is refused here with the key and the width the kernels
/// are built for, instead of running a kernel on a shape it does not take.  A key the pack leaves out keeps the
/// model's width (older packs name fewer keys).
inline std::string geometry_from_meta(const GgufFile& g, core::ModelGeometry& out) {
    const core::ModelGeometry built;   // what the kernels are built for
    out = built;
    struct Field {
        const char* key;
        int64_t* into;
        int64_t builtin;
        bool free;                     // the pack's own, not a kernel contract
    };
    const Field fields[] = {
        {"qwen4exp.block_count", &out.n_layers, built.n_layers, true},
        {"qwen4exp.expert_count", &out.n_expert, built.n_expert, true},
        {"qwen4exp.embedding_length", &out.n_embd, built.n_embd, false},
        {"qwen4exp.attention.head_count", &out.n_head, built.n_head, false},
        {"qwen4exp.attention.head_count_kv", &out.n_head_kv, built.n_head_kv, false},
        {"qwen4exp.attention.key_length", &out.head_dim, built.head_dim, false},
        {"qwen4exp.full_attention_interval", &out.qsa_interval, built.qsa_interval, false},
        {"qwen4exp.ssm.state_size", &out.ssm_state_size, built.ssm_state_size, false},
        {"qwen4exp.ssm.group_count", &out.ssm_k_heads, built.ssm_k_heads, false},
        {"qwen4exp.ssm.time_step_rank", &out.ssm_v_heads, built.ssm_v_heads, false},
        {"qwen4exp.ssm.conv_kernel", &out.ssm_d_conv, built.ssm_d_conv, false},
        {"qwen4exp.attention.indexer.head_count", &out.idx_q_heads, built.idx_q_heads, false},
        {"qwen4exp.attention.indexer.key_length", &out.idx_key_dim, built.idx_key_dim, false},
        {"qwen4exp.attention.indexer.top_k", &out.idx_top_k, built.idx_top_k, true},
        {"qwen4exp.rope.dimension_count", &out.n_rot, built.n_rot, false},
        {"qwen4exp.hyper_connection.count", &out.hc, built.hc, false},
        {"qwen4exp.hyper_connection.low_rank", &out.hc_lr, built.hc_lr, false},
        {"qwen4exp.expert_feed_forward_length", &out.n_ff, built.n_ff, false},
    };
    std::string refused;
    for (const Field& f : fields) {
        const MetaValue* v = g.get(f.key);
        if (!v) continue;
        *f.into = (int64_t) v->u;
        if (!f.free && *f.into != f.builtin)
            refused += std::string(refused.empty() ? "" : "; ") + f.key + " = " + std::to_string(*f.into) +
                       ", the kernels are built for " + std::to_string(f.builtin);
    }
    if (const MetaValue* v = g.get("qwen4exp.attention.compress_ratios")) {
        for (const MetaValue& r : v->items)
            if (r.u != 0) {
                out.idx_block = (int64_t) r.u;
                break;
            }
        if (out.idx_block != built.idx_block)
            refused += std::string(refused.empty() ? "" : "; ") + "qwen4exp.attention.compress_ratios = " +
                       std::to_string(out.idx_block) + ", the kernels are built for " + std::to_string(built.idx_block);
    }
    if (out.idx_top_k % out.idx_block != 0)
        refused += std::string(refused.empty() ? "" : "; ") + "qwen4exp.attention.indexer.top_k is not whole blocks";
    out.ssm_conv_channels = 2 * out.ssm_state_size * out.ssm_k_heads + out.ssm_state_size * out.ssm_v_heads;
    out.ssm_value_dim = out.ssm_state_size * out.ssm_v_heads;
    if (const MetaValue* v = g.get("qwen4exp.expert_shared_feed_forward_length"))
        if ((int64_t) v->u != out.n_ff)
            refused += std::string(refused.empty() ? "" : "; ") + "qwen4exp.expert_shared_feed_forward_length = " +
                       std::to_string(v->u) + ", it must equal the routed experts' width " + std::to_string(out.n_ff);
    if (out.n_layers % out.qsa_interval != 0)
        refused += std::string(refused.empty() ? "" : "; ") + "the layer count is not whole groups of " +
                   std::to_string(out.qsa_interval);
    return refused;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this adapter requires 'qwen4exp'";
    for (const char* key : {"qwen4exp.block_count", "qwen4exp.embedding_length", "qwen4exp.expert_count",
                            "qwen4exp.expert_used_count", "qwen4exp.attention.head_count",
                            "qwen4exp.attention.head_count_kv"})
        if (!g.get(key)) return std::string("missing ") + key;
    core::ModelGeometry geometry;
    return geometry_from_meta(g, geometry);
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    core::ModelGeometry geometry;
    geometry_from_meta(g, geometry);
    model::ModelDesc d;
    d.arch = "qwen4exp";
    d.n_layers = geometry.n_layers;
    d.n_embd = geometry.n_embd;
    d.n_expert = geometry.n_expert;
    d.n_expert_used = 10;
    d.n_ff_exp = geometry.n_ff;
    d.n_vocab = 248320;
    if (const MetaValue* v = g.get("qwen4exp.expert_used_count")) d.n_expert_used = (int64_t) v->u;
    return d;
}

}  // namespace basalt::models::qwen4exp
