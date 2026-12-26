// src/models/dory2/meta.hpp - the Dory 2.0 config (meta.geometry of the pack, config.json of the checkpoint), its refusals,
// and what the GGUF metadata says about the model. Free of the runtime: a CPU test can check it without the model.
//
// The keys are the ones tools/convert/checkpoint_dory2.py writes.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::dory2 {

inline constexpr const char* kArch = "dory2";        ///< meta.arch of the pack and general.architecture of its GGUF
inline constexpr const char* kKeyPrefix = "dory2.";  ///< the GGUF metadata keys' prefix

/// What a physical layer is: the GDP (linear attention), full attention, or the squared-ReLU MLP.
enum class Kind : uint8_t { Gdp, Attention, Mlp };

struct Geometry {
    int n_embd = 0, n_vocab = 0, n_ff = 0;         ///< D, vocab, the MLP's hidden width
    int n_head = 0, n_kv_head = 0, head_dim = 0;   ///< attention heads (24), key/value heads (8), head width (128)
    int gdp_hk = 0, gdp_k = 0;                     ///< GDP key heads (8) and key width per head (64)
    int gdp_hv = 0, gdp_v = 0;                     ///< GDP value heads (96) and value width per head (32)
    int gdp_m = 0, conv = 0;                       ///< GDP sub-steps (3) and conv taps (4)
    int n_in = 0, n_rec = 0, n_out = 0;            ///< the three blocks of physical layers (14, 24, 14)
    std::vector<Kind> kinds;                       ///< per physical layer, from layer_types
    int cond_dim = 0, adapter_rank = 0;            ///< loop_conditioning_hidden_size (256), loop_adapter_rank
    int max_loops = 0;                             ///< loop_conditioning_max_loops
    int default_loops = 0;                         ///< n_recurrent_loops
    float eps = 1e-5f;                             ///< rms_norm_eps
    bool gdp_bf16 = false;                         ///< --gdp-state bf16 (not the pack's)
    int64_t context = 0;                           ///< max_position_embeddings
    std::string hidden_act;
    bool tie_word_embeddings = false;
    bool input_mixing = false;                     ///< loop_input_mixing
    bool per_tensor_quantization = false;          ///< mixed pack: the key is neither null nor false

    int n_layers() const { return (int) kinds.size(); }
    /// The conditioned layers: physical layers n_in .. n_layers() - 1 (recurrent and output blocks).
    int n_cond() const { return n_layers() - n_in; }

    /// Empty when the model can run, else why it is refused.
    std::string check() const;
};

/// The GDP kernels' updates per token (kMaxM in kernels/gdp.cu).
inline constexpr int kGdpMaxUpdates = 4;
/// Upper bounds on the geometry: far above any model, far below what the products of the sizes can wrap at.
inline constexpr int64_t kMaxLayers = 1024, kMaxVocab = 1 << 20, kMaxWidth = 1 << 16;
inline constexpr int64_t kMaxContext = int64_t(1) << 26;

/// Empty when v <= max, else the field and its limit.
inline std::string over(const char* what, int64_t v, int64_t max) {
    if (v <= max) return {};
    return std::string(what) + " is " + std::to_string(v) + ", the limit is " + std::to_string(max);
}

inline std::string Geometry::check() const {
    if (hidden_act != "relu2") return "hidden_act is '" + hidden_act + "', the model needs relu2";
    if (tie_word_embeddings) return "tie_word_embeddings: the Dory 2.0 head is untied";
    if (!input_mixing) return "loop_input_mixing is off, the model needs it";
    // the bounds come first, so no sum or product of the fields below can wrap
    for (const std::string& e : {over("n_input_layers", n_in, kMaxLayers), over("n_recurrent_layers", n_rec, kMaxLayers),
                                 over("n_output_layers", n_out, kMaxLayers), over("vocab_size", n_vocab, kMaxVocab),
                                 over("intermediate_size", n_ff, kMaxWidth), over("num_attention_heads", n_head, kMaxWidth),
                                 over("num_key_value_heads", n_kv_head, kMaxWidth),
                                 over("linear_num_key_heads", gdp_hk, kMaxWidth),
                                 over("linear_num_value_heads", gdp_hv, kMaxWidth),
                                 over("linear_value_head_dim", gdp_v, kMaxWidth),
                                 over("GDP value width", (int64_t) gdp_hv * gdp_v, kMaxWidth),
                                 over("GDP key width", (int64_t) gdp_hk * gdp_k, kMaxWidth),
                                 over("loop_conditioning_hidden_size", cond_dim, kMaxWidth),
                                 over("loop_adapter_rank", adapter_rank, kMaxWidth),
                                 over("max_position_embeddings", context, kMaxContext)})
        if (!e.empty()) return e;
    if (n_in < 1 || n_rec < 1 || n_out < 1) return "each of the input, recurrent and output blocks needs a layer";
    if (n_layers() != n_in + n_rec + n_out)
        return "input + recurrent + output layers is " + std::to_string(n_in + n_rec + n_out) + ", layer_types has " +
               std::to_string(n_layers());
    if (n_embd <= 0 || n_vocab <= 0 || n_ff <= 0) return "embedding, vocabulary and MLP widths must be positive";
    if (n_head <= 0 || n_kv_head <= 0 || head_dim <= 0 || n_head % n_kv_head != 0)
        return "attention heads: head_count is not a multiple of head_count_kv";
    // what the shared attention, product and norm kernels take
    if (head_dim != 128 && head_dim != 256) return "head_dim is " + std::to_string(head_dim) + ", the attention takes 128 or 256";
    if (n_head / n_kv_head > 16) return "more than 16 attention heads share a key/value head";
    if (n_embd % 256 != 0 || n_embd > 8192) return "hidden_size must be a multiple of 256, at most 8192";
    if (n_ff % 2 != 0 || adapter_rank % 2 != 0 || (gdp_hv * gdp_v) % 2 != 0) return "the MLP, adapter and GDP value widths must be even";
    if (gdp_hk <= 0 || gdp_k <= 0 || gdp_hv <= 0 || gdp_v <= 0 || gdp_m <= 0)
        return "the GDP head counts and widths must be positive";
    if (gdp_hv % gdp_hk != 0) return "linear_num_value_heads is not divisible by linear_num_key_heads";
    // the GDP kernels' rule (gdp_supported); this header is free of CUDA, so the rule is stated here too
    if (gdp_k != 16 && gdp_k != 32 && gdp_k != 64 && gdp_k != 128)
        return "linear_key_head_dim is " + std::to_string(gdp_k) + ", the GDP kernels take 16, 32, 64 or 128";
    if (gdp_v != 16 && gdp_v % 32 != 0)
        return "linear_value_head_dim is " + std::to_string(gdp_v) + ", the GDP kernels take 16 or a multiple of 32";
    if (gdp_m > kGdpMaxUpdates)
        return "linear_num_householder is " + std::to_string(gdp_m) + ", the GDP kernels take at most " +
               std::to_string(kGdpMaxUpdates);
    if (context <= 0) return "max_position_embeddings must be positive";
    if (conv != 4) return "linear_conv_kernel_dim is " + std::to_string(conv) + ", the GDP conv takes 4 taps";
    if (cond_dim <= 0 || cond_dim % 2 != 0) return "loop_conditioning_hidden_size must be a positive even number";
    if (adapter_rank <= 0) return "loop_adapter_rank must be positive";
    if (max_loops < 1 || max_loops > 16) return "loop_conditioning_max_loops is " + std::to_string(max_loops) + ", loops are 1..16";
    if (default_loops < 1 || default_loops > 16) return "n_recurrent_loops is " + std::to_string(default_loops) + ", loops are 1..16";
    return {};
}

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kKeyPrefix) + suffix);
    return v ? v->u : 0;
}

/// The GGUF metadata's own checks: the architecture, and the keys model_kv writes (non-zero, heads divisible).
inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    for (const char* k : {"block_count", "context_length", "embedding_length", "feed_forward_length",
                          "attention.head_count", "attention.head_count_kv", "attention.key_length"})
        if (key_u(g, k) == 0) return std::string("missing or zero dory2.") + k;
    if (key_u(g, "attention.head_count") % key_u(g, "attention.head_count_kv") != 0)
        return "dory2.attention.head_count is not a multiple of dory2.attention.head_count_kv";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace basalt::models::dory2
