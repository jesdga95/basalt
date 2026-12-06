// src/models/deepseek41/control_vectors.hpp - control vectors on the deepseek41 residual: the request's
// `--control-vector*` files into the shared kernel's tables.  The kernel stands in qwen4exp's kernels and the
// hooks are this model's own loops (issue #964's model-specific wiring): after every layer's FFN write, where
// `hc_post` has just materialized the hc residual, so the vector needs no pending write.
#pragma once

#include "models/deepseek41/pack.hpp"

#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::deepseek41 {

/// Reads every `--control-vector-scaled` file's `direction.<l>` (f32, n_embd) into the tables `cvec_upload`
/// takes.  True with none given (the stock model).
bool load_control_vectors(const model::LoadRequest& req, const Geometry& g, std::string& err);

}  // namespace basalt::models::deepseek41
