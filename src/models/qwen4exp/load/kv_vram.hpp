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
inline bool kv_vram_split_candidate(bool peer, int n_cards, int64_t kv_resident, int64_t max_context, bool dense,
                                    bool has_profile, bool serve) {
    return peer && serve && n_cards >= 2 && !dense && has_profile && kv_resident > 0 && max_context > kv_resident;
}

/// A layer stage runs on every token, so it needs a full host link: 20 GB/s, the same bar as a full expert share.
/// A failed probe (`gbps` <= 0) keeps the card.
inline bool kv_vram_stage_link(double gbps) {
    return gbps <= 0.0 || gbps >= 20.0;
}

/// When the candidate's fully resident layer split fits, set `gpu-mode` to split and `--kv-resident` to 0. Otherwise
/// leave the peer run alone. The fit is the same cut the load makes later.
bool hold_kv_in_vram(Options& o, const basalt::core::PackFiles& pack, bool dense);

}  // namespace engine_local
}  // namespace basalt::models::qwen4exp
