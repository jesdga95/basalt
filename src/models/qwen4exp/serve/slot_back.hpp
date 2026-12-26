// src/models/qwen4exp/serve/slot_back.hpp - fresh-slot remap pass for Engine::slot_kv_back.
#pragma once

#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"

#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

// A side that grows records its old cells for rollback and whether it needs a reset after all sides fit.
struct SlotBacking {
    core::SessionState* state = nullptr;
    int64_t cells = -1;
    int device = -1;

    bool fresh() const { return cells == 0 && state && !state->kv_extra.empty(); }
};

template <typename Remap>
bool remap_fresh_sides(const std::vector<SlotBacking>& before, Remap remap, std::string& err) {
    for (const SlotBacking& side : before) {
        if (!side.fresh()) continue;
        const core::OnDevice on(side.device);
        if (!remap(*side.state, err)) return false;
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
