// Load the refusal-direction bank selected by the CLI.
#pragma once

#include "basalt/models/qwen4exp/shared_names.hpp"
#include <string>
#include <vector>

namespace basalt::core {
struct ModelGeometry;
}

namespace basalt::models::qwen4exp::cli {

// The host copy of a validated bank: unit rows laid out [layer][n_embd] (zero rows for unsteered layers),
// with the layers that steer it.
struct RefusalHost {
    std::vector<float> dir;      ///< n_layers * n_embd, unit rows, zero rows elsewhere
    std::vector<float> s;        ///< n_layers: 1.0 = steered, 0 = the layer is not steered
    std::string summary;         ///< what the INFO line prints
};

/// Validate `path` against the geometry, normalize its rows (float64) and fill `out`.
bool load_refusal(const std::string& path, const basalt::core::ModelGeometry& g, RefusalHost& out, std::string& error);

}  // namespace basalt::models::qwen4exp::cli
