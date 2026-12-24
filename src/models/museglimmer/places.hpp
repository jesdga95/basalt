// src/models/museglimmer/places.hpp - what an adapter may change in a Muse Glimmer model.
#pragma once

#include "basalt/adapter/adapter.hpp"

namespace basalt::models::museglimmer {

struct Geometry;

/// A layer's places. Q and Gate, K and V are rows of the one stacked projection; Stream is the residual after the layer.
enum class At : int { Q, Gate, K, V, O, MlpGate, MlpUp, Down, Stream, kCount };
inline int place_of(int layer, At at) { return layer * (int) At::kCount + (int) at; }
/// The token embedding's, after every layer's.
int embed_place(const Geometry& g);

adapter::Places adapter_places(const Geometry& g);

}  // namespace basalt::models::museglimmer
