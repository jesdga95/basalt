// src/models/hy4flash/pack.hpp - the Hy4-flash .basalt pack as the loader sees it: geometry, the tensor table, the experts
// layout and the Engram table, all from the pack's meta section (tools/convert/arch/hy4flash.py writes it).
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::hy4flash {

struct Geometry {
    int n_layers = 0, n_embd = 0, n_vocab = 0, n_ff = 0, n_dense = 0;
    int q_lora = 0, kv_lora = 0, qk_dim = 0, v_dim = 0, rope_dim = 0;
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_shared = 0, n_latent = 0;
    float expert_scale = 1.f, rms_eps = 1e-5f, hc_eps = 1e-6f, hc_magnitude = 2.f;
    int hc_mult = 4;
    int window = 512;
    float rope_base = 1e7f, rope_base_swa = 1e4f;
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0, idx_pool = 0;
    bool idx_select_tail = true;
    int64_t context_length = 0;
    std::vector<int> heads;          ///< per layer
    std::vector<bool> swa;           ///< per layer: a sliding-window layer
    std::vector<bool> indexed;       ///< per layer: owns an indexer (the sparse layers)
    std::vector<float> clamp_exp;    ///< per layer: the routed experts' SwiGLU limit
    int head_dim() const { return qk_dim; }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
    uint64_t offset = 0;           ///< absolute file offset
    uint64_t bytes = 0;
};

struct ExpertLayer {
    bool present = false;
    int gu_type = 0, d_type = 0, up_type = 0;
    uint64_t offset = 0, blob_bytes = 0;   ///< offset inside the experts section; blob_bytes = max blob for v8
    /// v8: per-expert types, relative offsets inside the layer, and exact blob sizes. Empty for uniform layers.
    std::vector<int> expert_gu_type, expert_d_type, expert_up_type;
    std::vector<uint64_t> expert_off, expert_bytes;

    bool has_per_expert() const { return !expert_bytes.empty(); }
    int gu_type_of(int e) const { return has_per_expert() ? expert_gu_type[(size_t) e] : gu_type; }
    int up_type_of(int e) const { return has_per_expert() ? expert_up_type[(size_t) e] : up_type; }
    int d_type_of(int e) const { return has_per_expert() ? expert_d_type[(size_t) e] : d_type; }
    uint64_t blob_size(int e) const { return has_per_expert() ? expert_bytes[(size_t) e] : blob_bytes; }
    uint64_t blob_offset(int e) const {
        return offset + (has_per_expert() ? expert_off[(size_t) e] : (uint64_t) e * blob_bytes);
    }
    uint64_t total_bytes(int n_expert) const {
        if (!has_per_expert()) return blob_bytes * (uint64_t) n_expert;
        uint64_t s = 0;
        for (uint64_t b : expert_bytes) s += b;
        return s;
    }
};

/// Whether a matrix type belongs to the EXL3 or STQ-PAIR1 families (types 160+ / 192+): their grouped kernels take
/// the token rows in fp32 and the prompt path dequantizes the blob to fp16 instead of reading it with MMQ.
inline bool is_exl3_type(int t) { return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t); }
/// Whether layer `el`'s routed experts run on either of those families: one of the layer line's or of the per-expert
/// types is in them. A v8 layer runs one family across all its experts (plan() enforces it).
inline bool layer_is_exl3(const ExpertLayer& el) {
    if (is_exl3_type(el.gu_type) || is_exl3_type(el.up_type) || is_exl3_type(el.d_type)) return true;
    for (int t : el.expert_gu_type)
        if (is_exl3_type(t)) return true;
    for (int t : el.expert_d_type)
        if (is_exl3_type(t)) return true;
    for (int t : el.expert_up_type)
        if (is_exl3_type(t)) return true;
    return false;
}

/// The Engram hash constants and table.
struct EngramInfo {
    bool present = false;
    int type = 43;                ///< original ggml row codec: F8_E4M3, Q5_0 or Q8_0
    uint64_t file_offset = 0;      ///< absolute offset of row 0
    uint64_t rows = 0;
    uint32_t row_bytes = 96;       ///< packed bytes, independent of row_values
    int row_values = 96;
    std::vector<int> layers;
    int n_gram = 3, n_head = 8, pad_token_id = 0;
    std::vector<uint64_t> mult, primes, offsets;
    std::vector<int32_t> token_map;
    int n_cols() const { return (n_gram - 1) * n_head; }
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;   ///< per layer
    core::FileRange experts_range;
    EngramInfo engram;
    core::FileRange vision;   ///< the vision/mmproj section (empty when the pack carries none)

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorRef* find(int layer, const char* suffix) const {
        return find("blk." + std::to_string(layer) + "." + suffix);
    }
};

/// Parses a pack's `experts.layout` text into per-layer entries (`g.n_layers` of them, the dense lead layers absent).
/// A `# experts v<N>` header, then one line per expert layer `<l> <gu> <d> <off> <bytes> [<up>]`; v8 adds one line per
/// expert `e <l> <expert> <gu> <d> <up> <bytes>` with the layer's bytes the widest blob and the blobs packed one after
/// another from the layer's offset (`section_bytes` the experts section's size). False with `err` on a malformed file.
bool parse_experts_layout(const std::string& text, const Geometry& g, uint64_t section_bytes,
                          std::vector<ExpertLayer>& out, std::string& err);

/// Opens the pack and fills `p`. False with `err` when it is not a Hy4-flash pack, is malformed or has a layout this
/// engine does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::hy4flash
