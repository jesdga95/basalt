#pragma once

#include "basalt/kernels/cpu/expert_layout.hpp"

#include <string>

namespace basalt::models::qwen4exp::cli {

// The file name under data/profiles a start without --expert-profile reads for the pack `key` names. One card cannot swap
// experts across layers whose experts differ in size, so there the profile spreads the slots by each layer's misses.
inline std::string default_profile(const std::string& key, bool one_card, const basalt::kernels::cpu::ExpertLayout& layout) {
    return key + (key == "qwen4exp-48x512" && one_card && !layout.one_blob_size() ? "-mixed.prof" : ".prof");
}

}  // namespace basalt::models::qwen4exp::cli
