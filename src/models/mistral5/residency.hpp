// src/models/mistral5/residency.hpp - residency tracking and graph-key helpers shared by TierExperts and the window
// sessions (kept free of CUDA headers so CPU tests can exercise the full -> partial -> full transitions).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::mistral5 {

struct ResidencyState {
    size_t on_card_count = 0;
    bool all_on_card = false;
    std::vector<uint8_t> on_card;

    void reset(size_t total) {
        on_card_count = 0;
        all_on_card = false;
        on_card.assign(total, 0);
    }

    size_t begin_refresh(bool incremental) {
        all_on_card = false;
        return incremental ? on_card_count : 0;
    }

    void update_entry(size_t idx, uint8_t on, bool incremental, size_t& next_on_card) {
        if (incremental) {
            if (on != on_card[idx]) next_on_card = on ? next_on_card + 1 : next_on_card - 1;
        } else {
            next_on_card += on;
        }
        on_card[idx] = on;
    }

    void commit(size_t total, size_t next_on_card) {
        on_card_count = next_on_card;
        all_on_card = total > 0 && next_on_card == total;
    }

    void fail() {
        all_on_card = false;
    }
};

/// `vhead`: the head runs in its two stages (mx_vhead), 2 to the depth of a min_p list. `head` and `rows` are at most 64, so bits
/// 15 and 7 are free for it.
inline uint64_t single_window_graph_key(int64_t keys, bool all_on_card, int head, int rows, int vhead = 0, bool adapted = false) {
    return ((uint64_t) keys << 18) | ((uint64_t) adapted << 17) | ((uint64_t) all_on_card << 16) | ((uint64_t) (vhead > 0) << 15) | ((uint64_t) (vhead > 1) << 7) | ((uint64_t) head << 8) | (uint64_t) rows;
}

inline int64_t single_window_graph_keys(uint64_t key) { return (int64_t) (key >> 18); }

constexpr int kDraftGraphSuffixBits = 9;   // eight bits for step count and one for the RAM policy
inline uint64_t draft_graph_key(int64_t keys, int steps, bool ram) {
    return ((uint64_t) keys << kDraftGraphSuffixBits) | ((uint64_t) steps << 1) | (uint64_t) ram;
}

inline int64_t draft_graph_keys(uint64_t key) { return (int64_t) (key >> kDraftGraphSuffixBits); }

inline void append_batch_graph_key(std::vector<uint64_t>& key, bool any_head, bool all_on_card) {
    key.push_back(any_head ? 1u : 0u);
    key.push_back(all_on_card ? 1u : 0u);
}

}  // namespace basalt::models::mistral5
