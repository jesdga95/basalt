// src/models/qwen4exp/load/kv_vram.hpp - when a peer run would pin its KV cache, and a layer split can hold that cache in VRAM.
#pragma once

#include <cstdint>

namespace basalt::core {
struct PackFiles;
}

namespace basalt::models::qwen4exp {

struct Options;

namespace engine_local {

/// Peer mode, two or more cards, a streamed cache (`0 < resident < context`), an expert profile, a server, not dense.
/// `block_drafter`: DFlash 2 was chosen. It reads every layer on one card, so this run stays peer.
inline bool kv_vram_split_candidate(bool peer, int n_cards, int64_t kv_resident, int64_t max_context, bool dense,
                                    bool has_profile, bool serve, bool block_drafter) {
    return peer && serve && n_cards >= 2 && !dense && has_profile && !block_drafter && kv_resident > 0 &&
           max_context > kv_resident;
}

/// When the candidate's fully resident layer split fits, set `gpu-mode` to split and `--kv-resident` to 0. Otherwise
/// leave the peer run alone. The fit is the same cut the load makes later.
bool hold_kv_in_vram(Options& o, const basalt::core::PackFiles& pack, bool dense);

}  // namespace engine_local
}  // namespace basalt::models::qwen4exp
