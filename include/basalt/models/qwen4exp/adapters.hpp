// include/basalt/models/qwen4exp/adapters.hpp - the places an adapter may change in a Qwen4-Exp model.
#pragma once

#include "basalt/adapter/adapter.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

namespace basalt::models::qwen4exp {

/// A layer's projections. Attention layers have the first four, DeltaNet layers the next five, every layer the last three.
/// Q holds each head's query and gate.
enum class Proj : int { Q, K, V, O, Qkv, Z, Alpha, Beta, Out, Gate, Up, Down, kCount };

inline int adapter_place(int64_t layer, Proj p) { return (int) layer * (int) Proj::kCount + (int) p; }

/// Every place of the model, at the index adapter_place gives it; the ones a layer does not have carry no name.
basalt::adapter::Places adapter_places(const core::ModelGeometry& g);

}  // namespace basalt::models::qwen4exp
