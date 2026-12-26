// include/basalt/models/context_room.hpp - explain the same VRAM check at start and in --gpu-plan.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::models {

/// The weights are already accounted for. The reserve is part of need even at the shortest context.
inline std::string context_room_refusal(int64_t context, uint64_t need, uint64_t reserve, uint64_t available,
                                        const char* alternative = "") {
    const auto mib = [](uint64_t bytes) { return bytes && !(bytes >> 20) ? std::string("<1") : std::to_string(bytes >> 20); };
    std::string msg = "--max-context " + std::to_string(context) + " needs " + mib(need) + " MiB (" + mib(reserve) +
                      " MiB of it VRAM reserve), " + mib(available) + " MiB available after weights";
    if (available <= reserve) return msg + ". Free VRAM or use a smaller pack";
    return msg + ". Lower --max-context" + alternative;
}

}  // namespace basalt::models
