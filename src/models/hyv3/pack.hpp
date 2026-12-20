// src/models/hyv3/pack.hpp - the hyv3 .basalt pack as the loader sees it: geometry, the tensor table and the routed-experts
// layout, all read from the pack's meta section. meta.geometry carries the whole `hy_v3.*` GGUF block with the prefix stripped,
// and `layer_kinds`: one letter a layer, D dense MLP, E mixture of experts. A routed expert's blob is [gate | up | down].
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::hyv3 {

struct Geometry {
    int n_layers = 0;
    int n_embd = 0, n_vocab = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0;
    int n_expert = 0, n_used = 0, n_shared = 0;
    int n_ff_exp = 0, n_ff_shexp = 0, n_ff = 0;    ///< routed expert, shared expert and dense MLP widths
    float expert_scale = 1.f;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.f;
    int64_t context_length = 0;
    std::string kinds;                              ///< one letter a layer

    char kind(int l) const { return l >= 0 && l < (int) kinds.size() ? kinds[(size_t) l] : '?'; }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
    uint64_t offset = 0;           ///< absolute file offset
    uint64_t bytes = 0;
};

struct ExpertLayer {
    int gu_type = 0, d_type = 0;               ///< the gate and up rows' type, and the down rows'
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

/// Opens the pack and fills `p`. False with `err` when it is not a hyv3 pack or is malformed.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::hyv3
