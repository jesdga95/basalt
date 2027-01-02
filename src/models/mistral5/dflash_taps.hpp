// src/models/mistral5/dflash_taps.hpp - the rows of a prompt pass the block drafter taps (dflash.hpp): the pass's last
// rows, as many as the drafter keeps of a read, found chunk by chunk.
#pragma once

#include <algorithm>

namespace basalt::models::mistral5 {

/// A chunk's rows [row0, row0 + rows) are the pass's kept rows from `to` on (0 rows: it has none of them).
struct TapSpan {
    int row0 = 0, rows = 0, to = 0;
};

/// A pass of `pass_rows` rows keeps its last `keep` (every row of a shorter pass). The part of them in the chunk that
/// holds the pass's rows [first, first + n). Nothing is kept with `keep` 0 (no drafter, or pictures sharing a pass, whose
/// chunks do not follow each other row by row).
inline TapSpan tap_span(int first, int n, int pass_rows, int keep) {
    if (keep < 1) return {};
    const int from = pass_rows - std::min(pass_rows, keep);   // the pass's first kept row
    const int row0 = std::max(from - first, 0);
    if (row0 >= n) return {};
    return {row0, n - row0, first + row0 - from};
}

}  // namespace basalt::models::mistral5
