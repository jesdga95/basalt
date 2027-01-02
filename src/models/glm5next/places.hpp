// src/models/glm5next/places.hpp - what an adapter may change in a GLM-5.3-Flash model.
#pragma once

#include "basalt/adapter/adapter.hpp"

namespace basalt::models::glm5next {

struct Geometry;

/// A model layer's adapter places. Linear-attention (KDA) layers populate Q..Gb and Out; sparse-MLA layers populate
/// Qa, Kv, Qb and Out. Dense lead layers populate Gate/Up/Down for the dense MLP; sparse layers populate them for the
/// shared expert. OutAfter and DownAfter are steps on the outputs of Out and Down. Stream is the post-FFN residual.
enum class At : int {
    Q, K, V, Fa, Ga, Beta, Fb, Gb,
    Qa, Kv, Qb, Out,
    Gate, Up, Down,
    OutAfter, DownAfter, Stream,
    kCount,
};

inline int place_of(int layer, At at) { return layer * (int) At::kCount + (int) at; }

/// Global places after the model layers (the next-n drafter block is not adapted).
int head_place(const Geometry& g);
int embed_place(const Geometry& g);

adapter::Places adapter_places(const Geometry& g);

}  // namespace basalt::models::glm5next
