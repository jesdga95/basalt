// src/models/xing41/meta.hpp - metadata validation and description for Xing4.1-Flash packs (CPU-only, no CUDA).
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <string>
#include <vector>

namespace basalt::models::xing41 {

inline constexpr const char* kArch = "xing41";

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string("xing41.") + suffix);
    return v ? v->u : 0;
}

inline std::vector<uint64_t> indexer_types_meta(const GgufFile& g) {
    const MetaValue* v = g.get("xing41.attention.indexer.types");
    if (!v || v->type != MetaType::ARRAY) return {};
    std::vector<uint64_t> out;
    out.reserve(v->items.size());
    for (const MetaValue& x : v->items) out.push_back(x.u);
    return out;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires 'xing41'";
    for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "expert_count",
                          "expert_used_count", "expert_feed_forward_length", "attention.head_count",
                          "attention.q_lora_rank", "attention.kv_lora_rank", "attention.qk_nope_head_dim",
                          "attention.qk_rope_head_dim", "attention.v_head_dim", "attention.indexer.head_count",
                          "attention.indexer.head_dim", "attention.indexer.top_k"}) {
        if (key_u(g, k) == 0) return std::string("missing or zero xing41.") + k;
    }
    const uint64_t n_layers = key_u(g, "block_count");
    const uint64_t n_dense = key_u(g, "leading_dense_block_count");
    if (n_dense >= n_layers)
        return "xing41.leading_dense_block_count (" + std::to_string(n_dense) + ") >= block_count (" +
               std::to_string(n_layers) + ")";
    if (key_u(g, "expert_used_count") > key_u(g, "expert_count"))
        return "xing41.expert_used_count exceeds expert_count";
    const std::vector<uint64_t> idx_types = indexer_types_meta(g);
    if (idx_types.size() != n_layers)
        return "xing41.attention.indexer.types length (" + std::to_string(idx_types.size()) +
               ") does not match block_count (" + std::to_string(n_layers) + ")";
    if (idx_types.empty() || idx_types[0] != 1)
        return "xing41.attention.indexer.types[0] must be 1 (full indexer)";
    for (size_t i = 0; i < idx_types.size(); ++i) {
        if (idx_types[i] > 1)
            return "xing41.attention.indexer.types[" + std::to_string(i) + "] must be 0 (shared) or 1 (full)";
    }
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
    if (d.n_vocab == 0) d.n_vocab = (int64_t) key_u(g, "vocab_size");
    return d;
}

}  // namespace basalt::models::xing41
