// include/basalt/model/prefill_yield.hpp - cooperative prompt reads at resumable chunk boundaries.
#pragma once

#include <functional>

namespace basalt::model {

struct PrefillYield {
    /// Called with the rows a return would leave read and the chunk's rows, before another chunk is queued or inside a chunk
    /// that can end early (ModelSession::prefill_alone_cuts). True asks for a resumable return, not a cancellation.
    std::function<bool(int, int)> requested;
    /// The rows read, filled only once they, the running state and the draft context have committed. The workspaces are
    /// returned too, except those of a grid's chunk, which end_prompt() returns.
    int tokens = 0;
    int chunk_rows = 0;
};

/// Keep the original partition when a read continues: balancing the remainder would move its chunk boundaries.  A read
/// that resumes with less room than it started with (a wide read resuming in prompt windows beside decoding slots)
/// partitions its remainder anew.
inline int prefill_chunk_rows(int tokens, int capacity, int resumed = 0) {
    if (resumed > 0 && resumed <= capacity) return resumed;
    const int chunks = (tokens + capacity - 1) / capacity;
    return (tokens + chunks - 1) / chunks;
}

}  // namespace basalt::model
