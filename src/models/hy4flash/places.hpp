// src/models/hy4flash/places.hpp - what an adapter may change in a Hy4-flash / Hy4.1-flash model.
#pragma once

#include "basalt/adapter/adapter.hpp"

#include <vector>

namespace basalt::models::hy4flash {

struct Geometry;

/// A layer's places: attention (Qa, Qb, Kv, Gate, Out), dense MLP or shared expert (MlpGate, MlpUp, MlpDown),
/// routed experts' latent projections on MoE layers (LatDown, LatUp), Engram on its layers, output projection edits
/// (OutAfter, DownAfter, LatUpAfter), and the residual stream (Stream) after the layer.
enum class At : int {
    Kv,
    Qa,
    Qb,
    Gate,
    Out,
    MlpGate,
    MlpUp,
    MlpDown,
    LatDown,
    LatUp,
    Engram,
    OutAfter,
    DownAfter,
    LatUpAfter,
    Stream,
    kCount
};
inline int place_of(int layer, At at) { return layer * (int) At::kCount + (int) at; }

/// `engram`: layers carrying an Engram step; `engram_in`: width of a token's Engram row.
adapter::Places adapter_places(const Geometry& g, const std::vector<int>& engram, int engram_in);

}  // namespace basalt::models::hy4flash
