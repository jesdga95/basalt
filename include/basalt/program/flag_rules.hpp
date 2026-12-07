// include/basalt/program/flag_rules.hpp - rules for flags every model reads the same way.
#pragma once

namespace basalt::program {

/// The batch slots a start runs from `--max-running`. 1 given is the same as unset: a pooled served start runs one slot
/// over the KV pool, any other start runs its solo session (0). 2 or more are that many slots.
inline int resolve_batch_slots(int max_running, bool serve, bool pooled) {
    if (max_running > 1) return max_running;
    return serve && pooled ? 1 : 0;
}

}  // namespace basalt::program
