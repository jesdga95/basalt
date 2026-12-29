// Load the opt-in Looped-Qwen4-35B-A3B sidecar adapter.
#pragma once

#include "basalt/models/qwen4exp/shared_names.hpp"
#include <string>

namespace basalt::core {
struct ModelGeometry;
}

namespace basalt::models::qwen4exp {
struct Options;
}

namespace basalt::models::qwen4exp::cli {

bool load_loop_adapter(const Options& o, const basalt::core::ModelGeometry& g, std::string& error);

}  // namespace basalt::models::qwen4exp::cli
