// src/models/nemotronh/pack.hpp - the nemotronh .basalt pack as the loader sees it: geometry, the tensor table and the
// routed-experts layout, all read from the pack's meta section. meta.geometry carries the whole `nemotron_h_moe.*` (or
// `nemotron_h.*`) GGUF block with the prefix stripped, and `layer_kinds`: one letter a layer, M Mamba-2, * attention,
// E mixture-of-experts, - dense MLP. A routed expert's blob is [up | down] (not gated), up in the latent width when the
// model has one.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

struct Geometry {
    int n_layers = 0;
    int n_embd = 0, n_vocab = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0;   ///< the attention layers' (one KV head count for all of them)
    int ssm_conv = 0, ssm_state = 0, ssm_groups = 0, ssm_inner = 0, ssm_heads = 0;
    int n_expert = 0, n_used = 0, n_shared = 0;
    int n_ff_exp = 0, n_ff_shexp = 0, n_ff = 0;    ///< routed expert, shared expert and dense MLP widths
    int latent = 0;                                 ///< the experts' width (moe_latent_size; n_embd without one)
    float expert_scale = 1.f;
    bool expert_norm = true;
    float rms_eps = 1e-5f;
    int64_t context_length = 0;
    std::string kinds;                              ///< one letter a layer
    std::string nextn_kinds;                        ///< the MTP block's layers after the main stack ('' without one)

    int ssm_head_dim() const { return ssm_heads > 0 ? ssm_inner / ssm_heads : 0; }
    int conv_dim() const { return ssm_inner + 2 * ssm_groups * ssm_state; }
    int in_proj_rows() const { return 2 * ssm_inner + 2 * ssm_groups * ssm_state + ssm_heads; }
    int expert_width() const { return latent > 0 ? latent : n_embd; }
    /// The width the packed experts read and write: expert_width() in whole 256-value tiles, the grouped kernels' unit.
    int expert_io() const { return (expert_width() + 255) / 256 * 256; }
    char kind(int l) const { return l >= 0 && l < (int) kinds.size() ? kinds[(size_t) l] : '?'; }
    /// A layer of the main stack or of the MTP block after it (layers n_layers ..).
    char kind_any(int l) const {
        return l < n_layers ? kind(l) : l - n_layers < (int) nextn_kinds.size() ? nextn_kinds[(size_t) (l - n_layers)] : '?';
    }
    int n_all() const { return n_layers + (int) nextn_kinds.size(); }
    int count(char k) const {
        int n = 0;
        for (char c : kinds) n += c == k;
        return n;
    }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
    uint64_t offset = 0;           ///< absolute file offset
    uint64_t bytes = 0;
};

struct ExpertLayer {
    int gu_type = 0, d_type = 0;               ///< the up rows' type, and the down rows'
    uint64_t offset = 0, blob_bytes = 0;       ///< inside the experts section, and ONE expert's blob
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;          ///< by layer; empty entries for the layers without experts
    core::FileRange experts_range;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorRef* find(int layer, const char* suffix) const { return find("blk." + std::to_string(layer) + "." + suffix); }
};

/// Opens the pack and fills `p`. False with `err` when it is not a nemotronh pack or is malformed.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::nemotronh
