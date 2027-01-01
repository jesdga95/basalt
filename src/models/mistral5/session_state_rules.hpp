// src/models/mistral5/session_state_rules.hpp - Pure host rules for Mistral 5 checkpoint cell validity and for
// clearing a reusable running-state description (kept free of CUDA headers so CPU tests can exercise them).
#pragma once

#include "basalt/core/checkpoint_regions.hpp"

#include <cstdint>

namespace basalt::models::mistral5 {

/// Whether `positions` cells can be saved: a failed or in-flight read leaves no state to save, `backed` is the
/// allocation extent, and `cells_valid` is the completed-cell extent (a checkpoint restore can leave it shorter).
enum class ParkCellsCheck { Ok, Stale, NeverRun, PastValidCells };

/// Classify a save request before any stream synchronization or copy.
inline ParkCellsCheck check_park_cells(bool stale, int64_t positions, int64_t backed, int64_t cells_valid) noexcept {
    if (stale) return ParkCellsCheck::Stale;
    if (positions < 0 || positions > backed) return ParkCellsCheck::NeverRun;
    if (positions > cells_valid) return ParkCellsCheck::PastValidCells;
    return ParkCellsCheck::Ok;
}

/// Clear every field running_state fills, so a reused RunningState describes only the current view.
inline void clear_running_state(core::RunningState& st) noexcept {
    st.head.clear();
    st.regions.clear();
    st.stream = nullptr;
    st.peer_regions.clear();
    st.peer_stream = nullptr;
    st.peer_device = -1;
    st.further.clear();
}

}  // namespace basalt::models::mistral5
