// src/models/hyv3/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can check it
// without linking the model.
//
// The keys keep llama.cpp's GGUF prefix, `hy_v3.`, in a pack converted from a GGUF and in one converted from the checkpoint
// alike (tools/convert/checkpoint_hyv3.py). A layer is a dense MLP (D) or a mixture of experts (E); the pack's
// meta.geometry.layer_kinds spells them.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::hyv3 {

inline constexpr const char* kArch = "hyv3";        ///< the Basalt name, `meta.arch` of the pack
inline constexpr const char* kGgufArch = "hy_v3";   ///< the GGUF's own architecture, which the pack's gguf_kv keeps

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kGgufArch) + "." + suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch && arch->s != kGgufArch)
        return "architecture is '" + arch->s + "', this adapter requires '" + kGgufArch + "'";
    for (const char* k : {"block_count", "embedding_length", "attention.head_count", "attention.head_count_kv", "expert_count",
                          "expert_used_count", "expert_feed_forward_length"})
        if (key_u(g, k) == 0) return std::string("missing or zero ") + kGgufArch + "." + k;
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

}  // namespace basalt::models::hyv3
