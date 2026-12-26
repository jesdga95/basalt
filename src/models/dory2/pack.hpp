// src/models/dory2/pack.hpp - the Dory 2.0 .basalt pack as the loader sees it: the geometry from meta.geometry, and the
// tensor table with every tensor the geometry implies, checked by name, type and shape. Tensor names are the ones
// tools/convert/checkpoint_dory2.py writes (`blk.N.` = physical layer). Shapes are GGUF order, innermost first.
#pragma once

#include "models/dory2/matrix.hpp"
#include "models/dory2/meta.hpp"

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::dory2 {

/// One tensor the geometry implies.
struct TensorSpec {
    std::string name;
    bool matrix = false;             ///< a matrix (BF16, or NVFP4/MXFP8 in a per-tensor-quantized pack); else F32
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first
};

/// Every tensor of the model under `g` (the converter's schema), in pack order.
std::vector<TensorSpec> expected_tensors(const Geometry& g);

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first
    uint64_t offset = 0;             ///< absolute file offset
    uint64_t bytes = 0;
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// Opens the pack and fills `p`. False with `err` when it is not a dory2 pack, its geometry is refused, a tensor is
/// missing, unknown, of the wrong type or shape, or lies outside the gguf section.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::dory2
