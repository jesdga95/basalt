// include/basalt/models/gemma4/context_refusal.hpp - the refusal of a context the card cannot hold, one wording for the
// start and --gpu-plan.
#pragma once

#include "basalt/models/gemma4/kernels.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::gemma4 {

/// `need` bytes, `reserve` of them the VRAM reserve still to be kept free, against the card's `free` bytes.
inline std::string context_refusal(int64_t context, uint64_t need, uint64_t reserve, uint64_t free, KvType kv) {
    return "--max-context " + std::to_string(context) + " needs " + std::to_string(need >> 20) + " MiB (" +
           std::to_string(reserve >> 20) + " MiB of it VRAM reserve), " + std::to_string(free >> 20) +
           " MiB available; lower --max-context" + (kv == KvType::F8 ? "" : " or use --kv fp8");
}

}  // namespace basalt::models::gemma4
