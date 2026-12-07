// include/basalt/model/batch_check.hpp - the batch conformance check every batching model passes (docs/architecture/batching.md):
// through the session interface only, so it names no model. `basalt --model FILE --max-running N --tokens-file F
// --diag-batch-check` runs it.
#pragma once

#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::model {

struct BatchCheck {
    int compared = 0;     ///< windows compared, row by row and their last logits
    int differ = 0;       ///< of them, those whose bits are not the solo window's
    std::string report;   ///< one line per batch shape tried
};

/// Sessions ss[0..n) (n >= 2) of one batching model each read `prompt` from a different start (session i skips its first
/// i * 7 tokens). Then for `steps` rounds, in several compositions (all sessions in order, in reverse order: another
/// leader and every segment elsewhere in the call, and each pair), each session's window of 1, 2 or 3 rows (its last
/// token and drafts that are mostly rejected) runs alone (decode_window) and then as one batch at the same positions;
/// every row's pick and each window's last logits must be bitwise the solo window's: a row's bits do not depend on the
/// other rows of its call nor on its place among them. Each session then keeps its first pick. Error: a session failed.
Result check_batch(ModelSession* const* ss, int n, const std::vector<int32_t>& prompt, int steps, int64_t n_vocab, BatchCheck& out);

/// The mixed-step check: a prompt read and decode windows in the same step. Session ss[0] reads a prompt of several chunks of
/// the canonical grid (`prompt` repeated) alone, and its first window's picks and logits are kept. The other sessions read
/// `prompt` from their own starts. Then ss[0] reads the same prompt again from its start, its chunks on a worker thread, while
/// this thread runs rounds of the others: each round their windows alone (decode_window) and then as one batch, all beside the
/// chunk in flight. Every window must be bitwise its solo run, and ss[0]'s first window after the read bitwise the one after
/// the read alone: a prompt chunk's rows and a decode window's rows do not change each other's bits. n >= 3.
Result check_mixed(ModelSession* const* ss, int n, const std::vector<int32_t>& prompt, int64_t n_vocab, BatchCheck& out);

}  // namespace basalt::model
