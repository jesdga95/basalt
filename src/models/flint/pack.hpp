// src/models/flint/pack.hpp - the Flint .basalt pack as the loader sees it: geometry from the meta's gguf_kv, the
// tensor table, the experts layout (tools/convert/checkpoint_flint.py writes it).
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/models/flint/kernels.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::flint {

struct Geometry {
    int n_layers = 0, n_embd = 0, n_vocab = 0, n_ff = 0;
    int n_head = 0, n_kv = 0, window = 0;
    int lead = 0;                                 ///< the first layers, dense; the others route their experts
    float rms_eps = 1e-6f, rope_base = 1e4f;
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
    int64_t context_length = 0;
    std::vector<bool> swa, rope;                  ///< per layer: a sliding-window layer, a layer with rotary embedding

    int moe_layers() const { return n_layers - lead; }
    LayerShape shape(int l) const { return {n_head, n_kv, rope[(size_t) l], swa[(size_t) l] ? window : 0}; }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first
    uint64_t offset = 0;             ///< absolute file offset
    uint64_t bytes = 0;
};

struct ExpertLayer {
    int gu_type = 0, d_type = 0;
    uint64_t offset = 0, blob_bytes = 0;   ///< offset inside the experts section
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;      ///< per expert layer: layer lead + i at i
    core::FileRange experts_range;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// Opens the pack and fills `p`. False with `err` when it is not a Flint pack, is malformed or has a layout this engine
/// does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::flint
