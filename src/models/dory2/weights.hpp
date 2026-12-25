// src/models/dory2/weights.hpp - the model's device weights and the per-conversation state, sized from the geometry.
#pragma once

#include "models/dory2/kernels/gdp.hpp"
#include "models/dory2/loop_table.hpp"
#include "models/dory2/matrix.hpp"
#include "models/dory2/pack.hpp"

#include <cstdint>
#include <vector>

namespace basalt::models::dory2 {

/// One physical layer's device pointers; the ones its kind has not are null. Matrices [out][in] in their type, vectors F32.
struct LayerWeights {
    Kind kind = Kind::Mlp;
    const float* norm = nullptr;
    Matrix q, k, v, out;                                                       ///< GDP and attention
    Matrix z, a, b;                                                            ///< GDP
    const float *conv = nullptr, *a_log = nullptr, *dt = nullptr, *gdp_norm = nullptr;
    Matrix up, down;                                                           ///< MLP
    Matrix adapter_up, adapter_down;                                           ///< conditioned layers
};

struct Weights {
    std::vector<LayerWeights> layers;
    const uint16_t* embd = nullptr;
    Matrix head;
    const float *out_norm = nullptr, *entry_norm = nullptr;
    Matrix state_update;
    const float *state_update_bias = nullptr;
    const float* alpha = nullptr;        ///< softplus(state_alpha)
    const float* loop_table = nullptr;   ///< build_loop_table's rows (LoopShape offsets)
};

/// The instances a run of `loops` loops executes: input layers once, recurrent layers once a loop, output layers once.
struct Instance {
    int layer = 0;   ///< physical
    int loop = 0;    ///< 0 outside the recurrent block
    int state = -1;  ///< index of its GDP state or of its KV cache, among those of its kind; -1 for an MLP
};
/// In execution order.
std::vector<Instance> instances(const Geometry& g, int loops);

GdpShape gdp_shape(const Geometry& g);

/// What a conversation holds on the card for `loops` loops.
struct StateSize {
    int gdp = 0, attn = 0;            ///< instances of each kind
    uint64_t gdp_floats = 0;          ///< one GDP instance: state [hv][v][k] (fp32 or bf16), then history [channels][3]
    uint64_t kv_cell_bytes = 0;       ///< one attention instance, one position, K and V in fp16
    uint64_t running_bytes() const { return (uint64_t) gdp * gdp_floats * sizeof(float); }
    uint64_t position_bytes() const { return (uint64_t) attn * kv_cell_bytes; }
};
StateSize state_size(const Geometry& g, int loops);

}  // namespace basalt::models::dory2
