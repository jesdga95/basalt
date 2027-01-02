// src/models/deepseek41/places.hpp - what an adapter may change in a DeepSeek 4.1 model.
#pragma once

#include "basalt/adapter/adapter.hpp"

namespace basalt::models::deepseek41 {

struct Geometry;

/// A layer's places. Qa and Qb are the query's two products, Out the attention output's second one (behind the groups' own); Engram
/// stands on the layers that have it; Stream is the residual after the layer and StreamJoint is the concatenated 4-stream residual.
/// OutAfter and DownAfter are steps on the output of Out and Down. ExpertDown is the routed experts' down projection.
enum class At : int { Kv, Qa, Qb, Out, Gate, Up, Down, ExpertDown, Engram, OutAfter, DownAfter, Stream, StreamJoint, kCount };
inline int place_of(int layer, At at) { return layer * (int) At::kCount + (int) at; }

/// `engram_in`: the width of a token's Engram row, on the layers `engram`.
adapter::Places adapter_places(const Geometry& g, const std::vector<int>& engram, int engram_in);

}  // namespace basalt::models::deepseek41
