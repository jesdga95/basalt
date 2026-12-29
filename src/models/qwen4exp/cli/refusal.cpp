// src/models/qwen4exp/cli/refusal.cpp - compatibility stub: qwen4exp control-vector projection is unified under --adapter.
#include "refusal.hpp"

namespace basalt::models::qwen4exp::cli {

bool load_refusal(const std::string& path, const basalt::core::ModelGeometry&, std::string&, std::string& err) {
    err = path + ": use --adapter FILE,mode=project (control vectors are unified under --adapter)";
    return false;
}

}  // namespace basalt::models::qwen4exp::cli
