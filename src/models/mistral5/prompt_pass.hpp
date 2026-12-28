// src/models/mistral5/prompt_pass.hpp - grouping adjacent pieces of a text read.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace basalt::models::mistral5 {

inline constexpr int kSelectiveRows = 10240;

// A first kernel load can wait on the copy stream. When starting at the router,
// queue only layer zero, then launch each layer before copying the next.
// The physical bank count still determines the addresses and reuse events.
struct PromptTransfers {
    int ahead;
    bool at_router;
};

constexpr PromptTransfers prompt_transfers(int banks, bool peer, int solo_ram_rows) {
    if (peer || solo_ram_rows > kSelectiveRows) return {1, true};
    return {banks, false};
}

// A single chunk can overlap the initial transfers with the dense blocks. Beyond 8192 rows
// the dense work covers the opening two banks for most inputs, then a longer third prefix.
// Larger chunks already hide nearly all transfers with the ordinary staging pipeline.
constexpr int initial_prompt_layers(int rows) { return rows > 8192 ? 2 : 1; }

constexpr int prompt_ahead(int layer, int rows) {
    if (initial_prompt_layers(rows) == 2) {
        if (layer < 2) return 512;
        if (layer == 2) return std::min(232, 8 + rows * 20 / 1024);
    }
    if (layer == 0) return std::min(512, rows * 44 / 1024);
    const int rate = layer % 4 == 3 ? 16 : 5;
    return std::min(170, 8 + rows * rate / 1024);
}

// Reusing an already matched prefix only changes the offsets of the
// attention reads. A single new piece can still use its own route counts.
// Bound this to short late edits where a full staging sweep dominates.
constexpr bool selective_suffix(int64_t pos, int rows, int remaining) {
    return pos >= 1024 && rows > 320 && rows <= remaining && remaining <= 4096;
}

// A short standalone text read can keep the live expert tables and avoid staging every layer.
// Limit this to the initial attention shape, with a replicated drafter on one slot.
constexpr bool prompt_windows(int rows, int64_t pos, bool alone, bool replicated, bool priority) {
    return alone && replicated && rows <= (priority ? 768 : 400) && pos + rows <= 1024;
}

// Repetition concentrates the routes of a fresh text read. Staging each active expert
// once can beat moving the same weights or waiting for them in every 32-row window.
// Count repeated groups exactly without changing allocation or retaining prompt text.
inline bool stage_repeated(const int32_t* tokens, int rows, int total, bool more) {
    constexpr int width = 4, max_rows = 768;
    if (!tokens || rows <= 400 || rows > max_rows) return false;
    // The server may also have a short question after the document checkpoint.
    // Keep the question on its existing path and the checkpoint in the same place.
    if (total < rows || total > rows + 64 || more != (total > rows)) return false;
    std::array<uint16_t, max_rows - width + 1> order;
    const int n = rows - width + 1;
    for (int i = 0; i < n; ++i) order[i] = (uint16_t) i;
    std::sort(order.begin(), order.begin() + n, [&](int a, int b) {
        return std::lexicographical_compare(tokens + a, tokens + a + width, tokens + b, tokens + b + width);
    });
    int repeats = 0, words = 1;
    for (int i = 1; i < n; ++i) {
        const int32_t* a = tokens + order[i - 1];
        const int32_t* b = tokens + order[i];
        words += *a != *b;
        repeats += std::equal(a, a + width, b);
    }
    // The sorted four-token sequences also group their starting tokens.
    // A very small vocabulary can keep transfers cheap even after shuffling.
    return words * 8 <= n || (words * 5 <= n && repeats * 2 >= n);
}

// A separate window tail follows the last whole piece. A short read of its own still needs to make progress.
constexpr int prompt_bulk_rows(int remaining, int piece, int window_rows) {
    const int tail = remaining % piece;
    return remaining > tail && tail <= window_rows ? remaining - tail : remaining;
}

// A short tail can share the preceding piece's staging. Very short tails are
// cheaper as separate windows, even with the experts already on the card.
constexpr int prompt_lookahead(int remaining, int piece, bool alone) {
    constexpr int kSeparateTailRows = 80;
    if (alone && remaining > piece + kSeparateTailRows) return remaining;
    return std::min(piece, remaining);
}

struct PromptPass {
    int chunks;   // how many sets of streams and positions to request, subject to free space
    int rows;     // upper bound on what this pass may consume
};

// Join adjacent pieces with their original chunk boundaries. Keep the final
// piece and its eligible tail together if there is no room to join both pieces.
constexpr PromptPass prompt_pass(int offered, int piece, int width, int capacity = 5) {
    // With room for eight quarter-width chunks, two complete pieces can share their
    // staged experts. Keep every row boundary and the existing tail policy.
    if (offered >= 2 * piece && width * 4 == piece)
        return {8, capacity >= 8 ? 2 * piece : piece};
    if (offered > piece && width * 2 == piece) {
        // A three-buffer read can carry a third full chunk whenever there is
        // room. Keep short tails on their existing grouping and arithmetic.
        if (width == 8192 && capacity == 3 && offered >= 3 * width &&
            (offered % width == 0 || offered % width > 320))
            return {3, 3 * width};
        // A final pair of chunks can follow two full pieces on the existing
        // staging. Leave window-sized or very short tails in the old plan.
        if (offered > 2 * piece + width && offered <= 3 * piece &&
            prompt_lookahead(offered - 2 * piece, width, true) > width)
            return {6, capacity >= 6 ? offered : capacity >= 4 ? 2 * piece : piece};
        if (offered <= piece + width) return {3, capacity >= 3 ? offered : piece};
        const int next = prompt_lookahead(offered - piece, piece, true);
        const bool with_tail = next > piece && next <= piece + width;
        const int chunks = with_tail ? 5 : 4;
        const int rows = piece + (with_tail ? next : std::min(next, piece));
        return {chunks, capacity >= chunks ? rows : piece};
    }
    const int rows = std::min(offered, piece);
    return {(rows + width - 1) / width, rows};
}

// With a short last slice, capacity can decide whether it uses the
// prompt or window path. Preserve the old capacity in that case.
constexpr bool can_join(int rows, int piece) {
    const int tail = rows % (piece / 2);
    return rows > piece && (!tail || tail > 320);
}

// Multiple full chunks can share a single staging pass without changing
// their row boundaries. Respect a small tail held for window kernels.
constexpr PromptPass joined_pass(int offered, int piece, int width, int capacity) {
    if (width == piece && offered > piece + 320)
        return {2, capacity >= 2 ? std::min(offered, 2 * piece) : piece};
    const auto ordinary = prompt_pass(offered, piece, width, capacity);
    if (width * 2 == piece && offered > 3 * piece && can_join(offered, piece)) {
        // Join the final piece only when every chunk fits. Otherwise
        // leave at least one full chunk beside the tail, so an earlier
        // document checkpoint can still use the final pass's scratch.
        if (offered <= 4 * piece) {
            const int chunks = (offered + width - 1) / width;
            return {chunks, capacity >= chunks ? offered : ordinary.rows};
        }
        return {6, capacity >= 6 ? 3 * piece : ordinary.rows};
    }
    return ordinary;
}

// Size the full chunks first. Only their last pass may use a separate short stream.
// pass_chunks checks the actual capacity of that stream after the width is known.
constexpr int prompt_pass_rows(int offered, int piece, int width, int capacity, bool joined, int ride) {
    const int tail = ride > 0 && offered > ride && offered % piece == ride ? ride : 0;
    const int whole = offered - tail;
    const auto plan = joined ? joined_pass(whole, piece, width, capacity)
                             : prompt_pass(whole, piece, width, capacity);
    return plan.rows == whole ? offered : plan.rows;
}

// A long solo read can already own many more backed cells than it has filled.
// Fit the stream buffers for one more complete pass at the far end of that
// allocation. Leave a full chunk untouched after the last row of both passes.
// Limit all byte products to the 1M-position path and keep each buffer aligned.
constexpr int64_t prompt_tail_offset(int width, int chunks, int rows, int64_t start, int64_t end,
                                     int64_t backed, int64_t stride, int64_t bytes) {
    if (width != 4096 || chunks < 2 || chunks > 4 || rows != chunks * width ||
        start < 0 || start >= end || start % width || end < (1 << 19) || end > (1 << 20) || end > backed ||
        stride <= 0 || stride > (1 << 20) || bytes <= 0 || bytes > (1 << 29) || bytes % 256) return 0;
    const int64_t offset = end * stride / 256 * 256 - chunks * bytes;
    return offset >= (start + 2 * rows + width) * stride ? offset : 0;
}

// Exclusive row counts inside one chunk. A zero count skips that cut.
struct SnapshotRows {
    int earlier = 0;
    int root = 0;
    int nearby = 0;
    int interior = 0;
};

// The final pass owns idle window scratch until it returns to the serving thread.
// In particular a following window tail must never overwrite the saved state.
struct PromptCapture {
    int chunk = -1;
    int count = 0;
    constexpr int rows_in(int s) const { return s == chunk ? count : 0; }
};

constexpr PromptCapture prompt_capture(int64_t pos, int64_t end, int64_t start, int rows, int width,
                                       int history, int capacity) {
    if (rows <= 0 || width <= 0 || history < 1 || history > capacity || end - start != rows ||
        pos <= start || pos >= end) return {};
    const int n = (int) (pos - start);
    const int chunk = (n - 1) / width, count = n - chunk * width;
    if (count < history) return {};
    return {chunk, count};
}

}  // namespace basalt::models::mistral5
