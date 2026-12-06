// src/models/hy4flash/control_vectors.hpp - control vectors on the hy4flash residual: the request's
// `--control-vector*` files into the shared kernel's tables.  The kernel stands in qwen4exp's kernels and the
// hooks are this model's own layer bodies (issue #964's model-specific wiring, as in the deepseek41 and
// glm5next ports): after every layer's FFN write, where the hc_post has just materialized the four hc
// streams, so the vector needs no pending write.
#pragma once

#include "models/hy4flash/pack.hpp"

#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::hy4flash {

/// Reads every `--control-vector-scaled` file's `direction.<l>` (f32, n_embd) into the tables `cvec_upload`
/// takes.  True with none given (the stock model).  Geometry's n_layers already excludes the DFly2 drafter.
bool load_control_vectors(const model::LoadRequest& req, const Geometry& g, std::string& err);

}  // namespace basalt::models::hy4flash
