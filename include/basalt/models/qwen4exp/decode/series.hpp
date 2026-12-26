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

/// Only sustained high acceptance pays for graph capture and occasional rejected series.
constexpr bool ready(int64_t solo_windows, int64_t offered, int64_t accepted) {
    return solo_windows >= 64 && offered >= solo_windows && accepted * 10 >= offered * 9;
}

/// Allow one nominal swap opportunity per expert outside the GPUs. A fixed placement needs none.
constexpr bool cache_ready(int64_t rounds, int64_t off_gpu, int swaps) {
    return off_gpu <= 0 || swaps <= 0 || rounds >= (off_gpu + swaps - 1) / swaps;
}

/// Keep the anchor in the final neural window, including when it falls exactly on a tile boundary.
constexpr int prefix(int anchor, int width) { return anchor / width * width; }

}  // namespace basalt::models::qwen4exp::series
