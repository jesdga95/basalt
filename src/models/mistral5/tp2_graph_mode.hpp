// src/models/mistral5/tp2_graph_mode.hpp - Pure host selection of a tensor-pair window's capture/replay/direct mode.
#pragma once

#include <cstdint>
#include <set>

namespace basalt::models::mistral5 {

enum class Tp2GraphMode { Replay, Direct, Capture };

/// Select a tensor-pair window's run mode and update the persistent direct/nocapture sets.
/// A shape that skipped capturing once, or could not capture for memory, runs direct; an embedding
/// read always runs direct; a shape with both ranks' graphs replays.
inline Tp2GraphMode tp2_select_graph_mode(bool embeds, bool have_graphs, std::set<uint64_t>& direct,
                                          const std::set<uint64_t>& nocapture, uint64_t key, bool skip_first) {
    if (embeds) return Tp2GraphMode::Direct;
    if (have_graphs) return Tp2GraphMode::Replay;
    if (nocapture.count(key) != 0 || (skip_first && direct.insert(key).second)) return Tp2GraphMode::Direct;
    return Tp2GraphMode::Capture;
}

}  // namespace basalt::models::mistral5
