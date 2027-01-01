// src/models/mistral5/residency.hpp - residency tracking and graph-key helpers shared by TierExperts and the window
// sessions (kept free of CUDA headers so CPU tests can exercise the full -> partial -> full transitions).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

// A saved bank retains its allocation even while its expert pointers are unpublished.
template<class Table>
uint64_t copy_bank_bytes(const uint8_t* data, const Table& table, uint64_t stride, uint64_t pad) {
    if (!data) return 0;
    return pad + stride * std::count_if(table.begin(), table.end(), [](const auto* p) { return p != nullptr; });
}

// A posted job owns the peer's single mailbox even when all experts are resident.
// Settle it before deciding whether this window needs the off-card choice log.
template<class Window, class Stream>
bool finish_peer_window(Window& w, Stream stream) {
    if (w.direct_on) {
        if (std::string err; !w.pd->settle(err)) w.fail(err);
        try {
            w.pd->end(stream);
        } catch (const std::exception& ex) {
            w.fail(ex.what());
        }
        w.direct_on = false;
    }
    return w.off;
}

// Sustained decode layer copies. Finish the drafter first, then the early layers most often
// waiting for the CPU. A layer must fit in full, including its read-ahead pad.
struct DecodePlan {
    static constexpr int kExperts = 512, kDraft = 28;
    static constexpr int kDelay = 8;
    struct Source {
        bool resident;
        const uint8_t* pinned;
    };
    struct Copy {
        int layer, expert;
        const uint8_t* src;
        uint64_t offset;
    };
    std::vector<Copy> copies;
    uint64_t size = 0;
    uint32_t reserved = 0, ready = 0;
    int age = 0;

    bool due() { return age < kDelay && ++age == kDelay; }
    static bool has(uint32_t mask, int l) { return (unsigned) l < 32 && (mask & (1u << l)); }

    template<class Locate>
    void build(uint64_t bytes, uint64_t pad, uint64_t room, Locate locate) {
        for (int l : {kDraft, 1, 2, 4, 0}) {
            const size_t first = copies.size();
            uint64_t end = size;
            bool fits = true;
            for (int e = 0; e < kExperts; ++e) {
                const Source src = locate(l, e);
                if (src.resident) continue;
                if (!src.pinned || room - end < bytes) { fits = false; break; }
                copies.push_back({l, e, src.pinned, end});
                end += bytes;
            }
            if (copies.size() == first && fits) continue;
            if (!fits || room - end < pad) {
                copies.resize(first);
                if (l == kDraft) return;
                continue;
            }
            reserved |= 1u << l;
            size = end + pad;
        }
    }

    bool end_layer(size_t sent) const {
        return sent && sent <= copies.size() &&
               (sent == copies.size() || copies[sent].layer != copies[sent - 1].layer);
    }

    void publish(size_t sent) {
        if (end_layer(sent)) ready |= 1u << copies[sent - 1].layer;
    }
};

// Resident routes are cumulative device counters. A failed read may have overwritten part of the
// scratch buffer, so only a complete read advances the baseline for the next map.
struct ResidentRoutes {
    std::vector<uint32_t> seen, delta;

    void reset(size_t total) {
        seen.assign(total, 0);
        delta.assign(total, 0);
    }

    template<class Read>
    bool sample(Read read) {
        if (!read(delta.data(), delta.size())) return false;
        for (size_t i = 0; i < seen.size(); ++i) seen[i] = delta[i] - seen[i];   // wraps as the counters do
        seen.swap(delta);
        return true;
    }
};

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

    // The allocation includes padding and transfers in flight. Only the published table can raise the slot count.
    void report_copies(int64_t& slots, uint64_t& bytes, uint64_t allocated, bool tables) const {
        if (!allocated) return;
        bytes += allocated;
        if (tables) slots = std::max(slots, (int64_t) on_card_count);
    }

    void fail() {
        all_on_card = false;
    }
};

// For min_p alone the last eligible logit is at most -log(min_p) below the best.
// Round -log(.005) up to the next eighth, the verify head's histogram step.
// Keep a single wider graph for smaller floors down to exp(-7).
constexpr float kVheadDepth = 7.0f;
constexpr int min_p_vhead(float min_p) { return min_p >= 0.005f ? 3 : 2; }
constexpr float vhead_depth(int mode) { return mode == 3 ? 5.375f : mode == 2 ? kVheadDepth : 0.0f; }

/// The two stages capture the depth by value. Bits 15 and 7 hold the two mode bits
/// without overlapping `head` or `rows`, both at most 64.
inline uint64_t single_window_graph_key(int64_t keys, bool all_on_card, int head, int rows, int vhead = 0, bool adapted = false) {
    return ((uint64_t) keys << 18) | ((uint64_t) adapted << 17) | ((uint64_t) all_on_card << 16) |
           ((uint64_t) (vhead & 1) << 15) | ((uint64_t) head << 8) | ((uint64_t) (vhead >> 1) << 7) | (uint64_t) rows;
}

inline int64_t single_window_graph_keys(uint64_t key) { return (int64_t) (key >> 18); }

// Two four-bit step bounds plus collection, step-zero RAM and host hand-off bits.
constexpr int kDraftGraphSuffixBits = 11;
inline uint64_t draft_graph_key(int64_t keys, bool collect, int first, int n, bool ram, bool off_card) {
    return ((uint64_t) keys << kDraftGraphSuffixBits) | ((uint64_t) off_card << 10) | ((uint64_t) ram << 9) |
           ((uint64_t) collect << 8) | ((uint64_t) first << 4) | (uint64_t) n;
}

inline int64_t draft_graph_keys(uint64_t key) { return (int64_t) (key >> kDraftGraphSuffixBits); }

inline void append_batch_graph_key(std::vector<uint64_t>& key, bool any_head, bool all_on_card, bool adapted = false) {
    key.push_back(any_head ? 1u : 0u);
    key.push_back(all_on_card ? 1u : 0u);
    key.push_back(adapted ? 1u : 0u);
}

/// Whether VRAM expert placement is automatic (eligible to borrow the unbacked KV tail past kDefaultContext
/// and enable single-card decode copies). `--resident-budget-gib` caps only the host RAM tier and leaves
/// automatic VRAM placement enabled.
inline bool automatic_vram_placement(int expert_cache, bool diag_tier_frozen, int diag_tier_vram, int diag_tier_ram) {
    return expert_cache <= 0 && !diag_tier_frozen && diag_tier_vram < 0 && diag_tier_ram < 0;
}

}  // namespace basalt::models::mistral5
