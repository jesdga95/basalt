// src/models/mistral5/residency.hpp - residency tracking and graph-key helpers shared by TierExperts and the window
// sessions (kept free of CUDA headers so CPU tests can exercise the full -> partial -> full transitions).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

// A settled host-routed pair has three independently movable slot maps. Compare blocks
// within one layer, then resolve only changed entries in their original expert order.
struct SlotChanges {
    const std::vector<int32_t> &main, &old_main, &ram, &old_ram, &peer, &old_peer;

    size_t next(size_t i, size_t end) const {
        constexpr size_t block = 16, bytes = block * sizeof(int32_t);
        while (i < end) {
            if (end - i >= block &&
                !std::memcmp(main.data() + i, old_main.data() + i, bytes) &&
                !std::memcmp(ram.data() + i, old_ram.data() + i, bytes) &&
                !std::memcmp(peer.data() + i, old_peer.data() + i, bytes)) {
                i += block;
                continue;
            }
            if (main[i] != old_main[i] || ram[i] != old_ram[i] || peer[i] != old_peer[i]) break;
            ++i;
        }
        return i;
    }
};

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

/// `vhead`: the head runs in its two stages (mx_vhead), 2 to the depth of a min_p list. `head` and `rows` are at most 64, so bits
/// 15 and 7 are free for it.
inline uint64_t single_window_graph_key(int64_t keys, bool all_on_card, int head, int rows, int vhead = 0, bool adapted = false, int profile = 0) {
    return ((uint64_t) keys << 20) | ((uint64_t) profile << 18) | ((uint64_t) adapted << 17) | ((uint64_t) all_on_card << 16) | ((uint64_t) (vhead > 0) << 15) | ((uint64_t) (vhead > 1) << 7) | ((uint64_t) head << 8) | (uint64_t) rows;
}

inline int64_t single_window_graph_keys(uint64_t key) { return (int64_t) (key >> 20); }

constexpr int kDraftGraphSuffixBits = 10;   // eight bits for step count, RAM policy and doorbell use
inline uint64_t draft_graph_key(int64_t keys, int steps, bool ram, bool off_card) {
    return ((uint64_t) keys << kDraftGraphSuffixBits) | ((uint64_t) steps << 2) | ((uint64_t) off_card << 1) | (uint64_t) ram;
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
