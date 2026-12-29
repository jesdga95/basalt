// include/basalt/models/gemma4/context_refusal.hpp - the refusal of a context the card cannot hold, one wording for the
// start and --gpu-plan.
#pragma once

#include "basalt/models/context_room.hpp"
#include "basalt/models/gemma4/kernels.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::gemma4 {

/// `need` bytes, `reserve` of them the VRAM reserve still to be kept free, against the card's `free` bytes.
inline std::string context_refusal(int64_t context, uint64_t need, uint64_t reserve, uint64_t free, KvType kv) {
    const char* hint = kv == KvType::F4 ? "" : kv == KvType::F8 ? " or use --kv nvfp4" : " or use --kv fp8 or --kv nvfp4";
    return context_room_refusal(context, need, reserve, free, hint);
}

}  // namespace basalt::models::gemma4
