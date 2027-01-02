#pragma once

#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::series {

/// One additional graph, made of whole glue tiles that fit the device-planned expert tail.
constexpr int rows(int tail, int ordinary) {
    using namespace basalt::kernels;
    const int full = std::min(tail, kVerifySegMaxT) / kGlueMaxT * kGlueMaxT;
    return full > ordinary ? full : 0;
}

/// Keep the anchor in the final neural window, including when it falls exactly on a tile boundary.
constexpr int prefix(int anchor, int width) { return anchor / width * width; }

}  // namespace basalt::models::qwen4exp::series
