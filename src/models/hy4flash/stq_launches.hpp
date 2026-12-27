// src/models/hy4flash/stq_launches.hpp - how the STQ/EXL3 prompt path orders a layer's staged experts: the ones only the pack
// holds split off to run last, their read batches, and the launches a list of experts runs in. Pure, no GPU (pack_test.cpp).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::hy4flash {

/// Takes the experts only the pack holds (no copy on a card or in pinned RAM) out of `list`; both keep their order.
template <class Exp>
std::vector<Exp> split_file_experts(std::vector<Exp>& list) {
    const auto at = std::stable_partition(list.begin(), list.end(),
                                          [](const Exp& x) { return x.src.dev || x.src.pinned || x.src.peer; });
    std::vector<Exp> file(at, list.end());
    list.erase(at, list.end());
    return file;
}

/// The end of the batch of at most `cap` experts that starts at `b0` of `n`.
inline size_t stq_batch_end(size_t b0, size_t n, size_t cap) { return std::min(b0 + cap, n); }

struct StqLaunch {
    size_t end = 0;      ///< one past the launch's last expert
    int64_t rows = 0;    ///< its token rows
    bool solo = false;   ///< a single expert of more than `max_rows` rows, whose tokens go up a slice at a time
};

template <class Exp>
bool stq_staged_small(const Exp& x, int64_t fused_rows) {
    return !x.src.dev && x.ne <= fused_rows;
}

/// A run of staged small experts within one token launch and read batch. An empty run leaves b0 to run alone.
template <class Exp>
StqLaunch next_stq_staged_small(const std::vector<Exp>& list, size_t b0, size_t end, size_t max_experts,
                                int64_t max_rows, int64_t fused_rows) {
    StqLaunch batch{b0, 0, false};
    const size_t stop = stq_batch_end(b0, end, max_experts);
    while (batch.end < stop) {
        const Exp& x = list[batch.end];
        if (!stq_staged_small(x, fused_rows) || batch.rows + x.ne > max_rows) break;
        batch.rows += x.ne;
        ++batch.end;
    }
    return batch;
}

/// The launch that starts at `u0`: the experts up to `end` whose rows together stay within `max_rows`, or a larger one alone.
template <class Exp>
StqLaunch next_stq_launch(const std::vector<Exp>& list, size_t u0, size_t end, int64_t max_rows) {
    StqLaunch x;
    x.end = u0 + 1;
    x.rows = list[u0].ne;
    x.solo = x.rows > max_rows;
    while (!x.solo && x.end < end && x.rows + list[x.end].ne <= max_rows) x.rows += list[x.end++].ne;
    return x;
}

/// Bytes for one MMQ staging blob buffer: zero on all-STQ cards, which stage into their own single-blob STQ slots.
inline size_t scratch_stage_blob_bytes(bool all_stq, size_t stride, size_t stage_experts, size_t past) {
    return all_stq ? 0 : stride * stage_experts + past;
}

/// Bytes for one prompt activation scratch buffer (`xq1` or `xq2`): FP16 slice only on all-STQ cards.
inline size_t scratch_xq_bytes(bool all_stq, size_t mmq_bytes, size_t stq_bytes) {
    return all_stq ? stq_bytes : std::max(mmq_bytes, stq_bytes);
}

}  // namespace basalt::models::hy4flash
