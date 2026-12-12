// src/models/nemotronh/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
//
// The keys keep llama.cpp's GGUF prefix, `nemotron_h_moe.` for the mixture-of-experts checkpoints (Nemotron 3 Nano and
// Super, the text model of Nemotron 3.5 Super VL) and `nemotron_h.` for the dense Nemotron-H, in a pack converted from a
// GGUF and in one converted from the checkpoint alike (tools/convert/arch/nemotronh.py, checkpoint_nemotronh.py). A layer
// is Mamba-2, attention, MoE or a dense MLP; the pack's meta.geometry.layer_kinds spells them in the release's notation.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::nemotronh {

inline constexpr const char* kArch = "nemotronh";             ///< the Basalt name, `meta.arch` of the pack
inline constexpr const char* kGgufArch = "nemotron_h_moe";    ///< the GGUF's own architecture, which the pack's gguf_kv keeps
inline constexpr const char* kGgufArchDense = "nemotron_h";   ///< the same for the dense Nemotron-H

/// The prefix of the metadata keys: the GGUF architecture the file names.
inline std::string key_prefix(const GgufFile& g) {
    const MetaValue* a = g.get("general.architecture");
    return (a && a->s == kGgufArchDense) ? std::string(kGgufArchDense) : std::string(kGgufArch);
}

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(key_prefix(g) + "." + suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch && arch->s != kGgufArch && arch->s != kGgufArchDense)
        return "architecture is '" + arch->s + "', this adapter requires '" + kGgufArch + "' or '" + kGgufArchDense + "'";
    for (const char* k : {"block_count", "embedding_length", "ssm.conv_kernel", "ssm.state_size", "ssm.group_count",
                          "ssm.inner_size", "ssm.time_step_rank", "attention.head_count"})
        if (key_u(g, k) == 0) return "missing or zero " + key_prefix(g) + "." + k;
    if (key_u(g, "expert_used_count") > key_u(g, "expert_count"))
        return "the router keeps " + std::to_string(key_u(g, "expert_used_count")) + " of " +
               std::to_string(key_u(g, "expert_count")) + " experts";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) key_u(g, "expert_feed_forward_length");
    d.n_expert_shared = (int64_t) key_u(g, "expert_shared_count");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace basalt::models::nemotronh
