// src/models/llama/meta.hpp - what a plain-llama pack's metadata and vocabulary say about the model: free of the
// runtime, so a CPU test can check it without linking the model. Plain llama (LlamaForCausalLM: Nanbeige4.3-33B and
// Llama-3.1) carries the llama.* keys and nothing of the Qwen3.5 family's: no ssm.*, no full_attention_interval, no
// rope.dimension_sections. Its vocabulary tells which chat dialect the pack writes (vocab_is_llama3).
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/model/adapter.hpp"

#include <initializer_list>
#include <string>
#include <string_view>

namespace basalt::models::llama {

constexpr int kTypeF32 = 0, kTypeQ8_0 = 8, kTypeBf16 = 30, kTypeNvfp4 = 40, kTypeF8 = 44, kTypeNvfp4Planes = 45;

/// Why `<base>.weight`, of tensor type `type` and rows x cols, is not a matrix the dense kernels read; empty when it is.
inline std::string linear_type_error(const std::string& base, uint32_t type, int64_t rows, int64_t cols) {
    if (type == kTypeNvfp4)
        return "llama: " + base + ".weight is NVFP4 in ggml blocks, from a pack older than NVFP4_PLANES: re-convert the "
               "pack (tools/convert/convert.py --checkpoint, docs/model-file.md)";
    if (type != kTypeQ8_0 && type != kTypeNvfp4Planes && type != kTypeF8)
        return "llama: " + base + ".weight is " + ggml_type_name(type) + "; the dense kernels read Q8_0, NVFP4_PLANES and F8_E4M3";
    if (type == kTypeNvfp4Planes && !kernels::nvfp4p::fits(rows, cols))
        return "llama: " + base + ".weight: NVFP4_PLANES of " + std::to_string(rows) + " x " + std::to_string(cols) +
               " (planes need rows in 128s and 64-value groups)";
    if (type == kTypeF8 && cols % 256 != 0)
        return "llama: " + base + ".weight: F8_E4M3 rows of " + std::to_string(cols) + " values (the kernels read multiples of 256)";
    return {};
}

inline const MetaValue* key(const GgufFile& g, const char* suffix) {
    return g.get(std::string("llama.") + suffix);
}
inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = key(g, suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "llama") return "architecture is '" + arch->s + "', this adapter requires 'llama'";
    // plain llama carries none of the Qwen3.5 family's keys (no ssm.*, no full_attention_interval): they are not asked for
    for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "attention.head_count",
                          "attention.head_count_kv", "attention.key_length", "rope.dimension_count"})
        if (key_u(g, k) == 0) return std::string("missing or zero llama.") + k;
    // the epsilon is an F32 value: its integer payload is 0, so it is checked by its number, not by key_u
    if (const MetaValue* e = key(g, "attention.layer_norm_rms_epsilon"); !e || e->num() == 0)
        return "missing or zero llama.attention.layer_norm_rms_epsilon";
    if (!g.get("tokenizer.ggml.tokens")) return "missing tokenizer.ggml.tokens";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = "llama";
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

/// The dense stack's geometry from the metadata; empty `err` when it is whole.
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
    if (const MetaValue* e = key(g, "attention.layer_norm_rms_epsilon")) o.eps = (float) e->num();
    o.rope.rot = (int) key_u(g, "rope.dimension_count");
    if (const MetaValue* f = key(g, "rope.freq_base")) o.rope.theta = (float) f->num();
    // plain llama: every layer is attention, no gate half per head (q projects queries only, 128-wide heads),
    // no GDN, and full rotary on every dimension. The pack has no rope.dimension_sections (interleaved M-RoPE is a
    // Qwen3.5-family key), so the axes stay 0 (plain rope) and there is nothing to cover.
    o.attn_gated = false;
    o.kinds.assign((size_t) o.n_layers, dense::Mixer::Attention);
    if (err.empty()) err = o.check();
    return o;
}

/// Whether a pack's vocabulary (`tokenizer/vocab.json`) is Llama-3's own: `<|eot_id|>` is a control token Llama-3
/// alone names, so a vocabulary that holds it writes Llama-3's chat markup, not the ChatML of the Metaspace family
/// (Nanbeige4.3-33B). The adapter's pack-aware `tool_form()` and `token_names()` ask with this one rule.
inline bool vocab_is_llama3(std::string_view vocab) {
    return vocab.find("<|eot_id|>") != std::string_view::npos;
}

/// Llama-3's turn tokens: a reply ends at `<|eot_id|>`, at `<|eom_id|>` when a tool call closes the message, and at
/// `<|end_of_text|>` in a base pack (the checkpoint's generation_config names all three); a turn opens with
/// `<|start_header_id|>` and the role word right after it, as the ChatML family does, so the reply- and system-role
/// words carry over. The model is text-only, so it asks for no image or video pad.
inline model::TokenNames llama3_token_names() {
    return {{"<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"}, "<|start_header_id|>", "", "", "assistant", "system"};
}

}  // namespace basalt::models::llama