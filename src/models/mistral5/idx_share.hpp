// src/models/mistral5/idx_share.hpp - the plan the sequence-parallel prompt's indexer split shares between the two ranks
// (prompt_tp2_sp.hpp): one group size for both, each rank's rows of a group. Host only.
#pragma once

#include <algorithm>

namespace basalt::models::mistral5 {

/// The rows of an attention group both ranks use: each rank proposes a pass from its own card's multiprocessors
/// (sdsa_pass_rows), and the smaller one is the plan, so two cards of different sizes still walk the same groups.
inline int idx_share_group_rows(int pass_rank0, int pass_rank1) { return std::min(pass_rank0, pass_rank1); }

/// Rank `rank`'s rows [lo, hi) of a group of `gn` rows: rank 0 the first half rounded up to 32 rows (a screen group),
/// rank 1 the rest.
struct IdxShareRows {
    int lo = 0, hi = 0;
};
inline IdxShareRows idx_share_rows(int gn, int rank) {
    const int half = std::min(gn, (gn / 2 + 31) / 32 * 32);
    return rank == 0 ? IdxShareRows{0, half} : IdxShareRows{half, gn};
}

}  // namespace basalt::models::mistral5
