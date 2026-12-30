// src/models/qwen4exp/serve/split_words.hpp - the words a conversation on disk carries for a layer split's cut (host only).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// `first`: the first layer of each later card, in card order; empty on one card.
inline std::string split_words(const std::vector<int64_t>& first) {
    std::string out = "layers cut";
    for (const int64_t l : first) out += " " + std::to_string(l);
    return out;
}

}  // namespace basalt::models::qwen4exp::serve
