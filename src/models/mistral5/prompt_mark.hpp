// src/models/mistral5/prompt_mark.hpp - the position inside a prompt read whose state is kept on the way: which rows of a chunk lie
// before it, where the windows stop for it, and when it is handed over, once.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5 {

struct PromptMark {
    int64_t at = -1;   // the position (-1: none asked for, or handed over)
    int rows = 0;      // of the chunk in hand, the rows up to it (0: it lies in another chunk)

    /// A read of `n` rows at `pos`: the mark lies inside them, not at an end.
    void open(int64_t pos, int n, int64_t wanted) {
        at = wanted > pos && wanted < pos + n ? wanted : -1;
        rows = 0;
    }
    void close() { *this = {}; }
    /// A chunk of `n` rows at `pos` takes the state after its last row before the mark, also where the mark is its end.
    void chunk(int64_t pos, int n) { rows = at > pos && at <= pos + n ? (int) (at - pos) : 0; }
    /// The rows of a window at `pos`: it ends at the mark at the latest.
    int window(int64_t pos, int n) const { return at > pos ? (int) std::min<int64_t>(n, at - pos) : n; }
    /// The running state itself stands at the mark, before the rows at `pos` run.
    bool here(int64_t pos) const { return at >= 0 && at == pos; }
    /// The pass of `n` rows at `pos` that is now done ran over the mark: its kept copies are the state there.
    bool passed(int64_t pos, int n) const { return at > pos && at < pos + n; }
    /// Handed over: no later pass takes it again.
    int64_t take() {
        const int64_t p = at;
        at = -1;
        return p;
    }
};

}  // namespace basalt::models::mistral5
