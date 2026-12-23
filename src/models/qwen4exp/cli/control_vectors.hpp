// Load the control-vector files selected by the CLI.
#pragma once

#include "basalt/models/qwen4exp/shared_names.hpp"
#include <string>
#include <vector>

namespace basalt::core {
struct ModelGeometry;
}

namespace basalt::models::qwen4exp {
struct Options;
}

namespace basalt::models::qwen4exp::cli {

/// Prepared host-side control-vector buffers and their deterministic disk-cache identity.
struct PreparedControlVectors {
    std::vector<float> dir;
    std::vector<float> s;
    int mode = 0;
    int first = 0;
    int last = -1;
    int single = -1;
    int steered = 0;
    std::string identity;
};

bool prepare_control_vectors(const Options& o, const basalt::core::ModelGeometry& g, PreparedControlVectors& out,
                             std::string& error);
bool load_control_vectors(const Options& o, const basalt::core::ModelGeometry& g, std::string& summary,
                          std::string& error);

}  // namespace basalt::models::qwen4exp::cli
