// src/models/mistral5/places.hpp - what an adapter may change in a Mistral 5 model.
#pragma once

#include "basalt/adapter/adapter.hpp"

namespace basalt::models::mistral5 {

struct Geometry;

/// A layer's places, a layer being a mixer (DeltaProduct or sparse attention) with the MLP or the experts after it. Gate is a
/// DeltaProduct's; Up and Down are the dense MLP's or the shared expert's, LatDown and LatUp the projections into and out of
/// the routed experts' width; Stream is the residual after the layer. The three After are steps on the output of what writes
/// the residual, after the steps beside it.
enum class At : int { Q, K, V, Gate, Out, Up, Down, LatDown, LatUp, OutAfter, DownAfter, LatUpAfter, Stream, kCount };
inline int place_of(int mixer, At at) { return mixer * (int) At::kCount + (int) at; }

adapter::Places adapter_places(const Geometry& g);

}  // namespace basalt::models::mistral5
