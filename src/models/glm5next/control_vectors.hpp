// src/models/glm5next/control_vectors.hpp - control vectors on the glm5next residual: the request's
// `--control-vector*` files into the shared kernel's tables.  The kernel stands in qwen4exp's kernels and the
// hook is this model's own block loop (issue #964's model-specific wiring): after every block's FFN write,
// where `hc_post` has just materialized the hc residual, so the vector needs no pending write.
#pragma once

#include "models/glm5next/pack.hpp"

#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::glm5next {

/// Reads every `--control-vector-scaled` file's `direction.<l>` (f32, n_embd) into the tables `cvec_upload`
/// takes.  True with none given (the stock model).  The drafter's blocks are out of the steering range.
bool load_control_vectors(const model::LoadRequest& req, const Geometry& g, std::string& err);

}  // namespace basalt::models::glm5next
