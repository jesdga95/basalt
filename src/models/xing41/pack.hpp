// src/models/xing41/pack.hpp - Xing4.1-Flash .basalt pack geometry, tensor table, and routed-experts layout.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::xing41 {

struct Geometry {
    int n_layers = 0;          ///< transformer layers (45 on release; layer 45 MTP excluded)
    int n_dense = 3;           ///< leading dense layers (0..n_dense-1)
    int n_embd = 0;            ///< hidden_size (4096)
    int n_ff = 0;              ///< dense MLP intermediate_size (18432)
    int n_vocab = 0;           ///< vocab_size (131072)
    int64_t context_length = 0;

    // Norms: layer/final norms use rms_eps (1e-5); q_a_layernorm & kv_a_layernorm use lora_rms_eps (1e-6);
    // indexer.k_norm is a full LayerNorm with weight + bias and idx_ln_eps (1e-6).
    float rms_eps = 1e-5f;
    float lora_rms_eps = 1e-6f;
    float idx_ln_eps = 1e-6f;

    // MLA geometry
    int n_head = 128;
    int q_lora = 1536;
    int kv_lora = 512;
    int qk_nope = 128;
    int qk_rope = 64;
    int v_dim = 128;

    // YaRN RoPE geometry (shared by interleaved MLA RoPE and NeoX partial indexer RoPE)
    float rope_theta = 100000.0f;
    float yarn_factor = 32.0f;
    int yarn_orig_ctx = 32768;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    float yarn_mscale = 1.0f;
    float yarn_mscale_all_dim = 1.0f;

    // DSA + IndexShare geometry
    int idx_heads = 64;
    int idx_dim = 128;
    int idx_top_k = 2048;
    std::vector<int> indexer_types;   ///< per layer: 1 = full indexer, 0 = shared (reuses previous full layer's top-k)
    std::vector<int> indexer_slot;    ///< per layer: 0..n_full-1 for full layers, -1 for shared layers

    // MoE geometry
    int n_expert = 256;
    int n_used = 8;
    int n_shared = 1;
    int n_ff_exp = 2048;
    float routed_scale = 2.5f;
    bool norm_topk_prob = true;

    int qk_head_dim() const { return qk_nope + qk_rope; }
    bool is_dense_mlp(int l) const { return l >= 0 && l < n_dense; }
    bool is_full_indexer(int l) const { return l >= 0 && l < (int) indexer_types.size() && indexer_types[(size_t) l] != 0; }
    int num_full_indexers() const {
        int c = 0;
        for (int t : indexer_types) c += (t != 0);
        return c;
    }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
    uint64_t offset = 0;           ///< absolute file offset
    uint64_t bytes = 0;
    bool dense_stq = false;        ///< true when backed by meta.dense_stq (PAIR1 trellis + suh + svh)
    int stq_rate_n = 0;            ///< even PAIR1 rate in 24..64 when dense_stq == true
    int stq_window = 16;           ///< 16 (W16) or 18 (W18) when dense_stq == true
};

/// True when `type_id` is a dense STQ-PAIR1 type (192..212 W16 n24..64, or 217..227 W18 n44..64).
inline bool parse_dense_stq_type(int type_id, int& rate_n, int& window) noexcept {
    if (type_id >= 192 && type_id <= 212) {
        rate_n = 24 + 2 * (type_id - 192);
        window = 16;
        return true;
    }
    if (type_id >= 217 && type_id <= 227) {
        rate_n = 44 + 2 * (type_id - 217);
        window = 18;
        return true;
    }
    return false;
}

/// True when `type` is an EXL3 or STQ-PAIR1 trellis expert format.
inline bool is_stq_type(int type) noexcept {
    return kernels::cpu::exl3_supported(type) || kernels::cpu::stq_pair_supported(type);
}

struct ExpertLayer {
    bool present = false;
    int gu_type = 0;
    int d_type = 0;
    uint64_t offset = 0;       ///< offset inside the experts section
    uint64_t blob_bytes = 0;   ///< uniform or widest (v8) expert blob bytes
    // Optional v8 per-expert overrides (empty on uniform v6/v7 packs)
    std::vector<int> expert_gu_type;
    std::vector<int> expert_d_type;
    std::vector<uint64_t> expert_off;     ///< byte offset from layer `offset`
    std::vector<uint64_t> expert_bytes;

    bool has_per_expert() const { return !expert_bytes.empty(); }
    int gu_type_of(int e) const { return has_per_expert() ? expert_gu_type[(size_t) e] : gu_type; }
    int d_type_of(int e) const { return has_per_expert() ? expert_d_type[(size_t) e] : d_type; }
    uint64_t blob_offset(int e) const {
        return offset + (has_per_expert() ? expert_off[(size_t) e] : (uint64_t) e * blob_bytes);
    }
    uint64_t blob_size(int e) const { return has_per_expert() ? expert_bytes[(size_t) e] : blob_bytes; }
    uint64_t total_bytes(int n_expert) const {
        if (!present || n_expert <= 0) return 0;
        if (!has_per_expert()) return (uint64_t) n_expert * blob_bytes;
        uint64_t sum = 0;
        for (uint64_t b : expert_bytes) sum += b;
        return sum;
    }
};

inline bool is_stq_layer(const ExpertLayer& e) noexcept {
    return e.present && (is_stq_type(e.gu_type) || is_stq_type(e.d_type));
}

struct MtpPack {
    bool present = false;
    int layer = 45;
    std::map<std::string, TensorRef> tensors;
    ExpertLayer experts;
    core::FileRange experts_range;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;   ///< indexed by layer [0..n_layers-1]; present=false for dense layers
    core::FileRange experts_range;
    MtpPack mtp;
    bool has_dense_stq = false;
    int64_t dense_stq_max_k = 0;
    int64_t dense_stq_max_out = 0;
    int64_t dense_stq_max_ff = 0;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorRef* find(int layer, const char* suffix) const {
        return find("blk." + std::to_string(layer) + "." + suffix);
    }
};

/// Parses an experts.layout text (v6, v7, or v8 per-expert EXL3/STQ-PAIR1) against geometry `g` and `section_bytes`.
bool parse_experts_layout(const std::string& text, const Geometry& g, uint64_t section_bytes,
                          std::vector<ExpertLayer>& out, std::string& err);

/// Opens the pack file and fills `p`. Returns false with `err` on missing/malformed metadata or layout.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::xing41
