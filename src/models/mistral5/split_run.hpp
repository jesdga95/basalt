// src/models/mistral5/split_run.hpp - what a split's sessions share across the cards: each card's forward scratch, stream
// and events, the per-card expert windows and the mapped-pinned residual hand-off between adjacent cards and back to
// card 0. A decode window runs the cards backwards in launch order (later cards wait on the flags), each card on its own
// stream, and card 0 finishes the head once the last card's rows return. With --diag-gpu-same every range runs in turn
// on card 0's stream and Work with no mapped hand-off.
#pragma once

#include "models/mistral5/session_internal.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

class Mistral5Model;

constexpr uint64_t kSplitFlagStride = 64;   // bytes between two mapped hand-off flags

/// Bytes of one hand-off buffer: [rows][kStreams][n_embd] fp32.
uint64_t split_handoff_streams_bytes(int rows, int n_embd);
/// Bytes of the mapped flag region for `cards` cards (index 0 is the return flag, c the flag into card c).
uint64_t split_handoff_flag_bytes(int cards);
/// Byte offset of flag `index` within the mapped flag region.
uint64_t split_flag_offset_bytes(int index);
/// Total mapped-pinned hand-off bytes for `cards` cards; 0 with one card or with --diag-gpu-same.
uint64_t split_handoff_bytes(int cards, int rows, int n_embd, bool same);
/// The order the cards' launches are enqueued: later cards first for a split hand-off, card 0..cards-1 in turn for
/// --diag-gpu-same.
std::vector<int> split_launch_order(int cards, bool same);
/// The rows a split prompt chunk takes: `requested` capped by every card's chunk rows; 0 when a card can take none.
int split_prompt_chunk_rows(int requested, const std::vector<int>& card_chunk_rows);
/// The order a split prompt runs its cards: card 0 (embeddings) first, each later card after the stream hand-off.
std::vector<int> split_prompt_card_order(int cards);
/// Whether a split prompt's stream hand-off copies between devices with a peer copy rather than same-device D2D.
bool split_prompt_peer_copy(int src_dev, int dst_dev, bool same);
struct SplitShared {
    struct Card {
        int dev = 0;
        cudaStream_t stream = nullptr;     ///< this card's stream (card 0: the model/session stream)
        bool own_stream = false;           ///< false for card 0, whose stream the model owns
        cudaStream_t side = nullptr;       ///< the card's MoE fork stream
        cudaEvent_t fork_ev = nullptr, join_ev = nullptr;
        cudaEvent_t done = nullptr;        ///< the card's work done event
        Work work;                         ///< [window_rows] rows on this card
        std::vector<void*> bufs;           ///< the work's device allocations
        cudaEvent_t stage_ev[kStage] = {}; ///< pinned staging slots
        int32_t* io_h = nullptr;           ///< pinned [kStage][2][window_rows]
        uint64_t stage_n = 0;
    };
    struct Hand {
        float* streams = nullptr;          ///< mapped host pointer [window_rows][kStreams][E]
        float* streams_dev = nullptr;      ///< its device-visible pointer
        uint32_t* flag = nullptr;          ///< mapped host flag, written by the producing card
        uint32_t* flag_dev = nullptr;      ///< its device-visible pointer
    };

    std::vector<Card> cards;               ///< [card]
    std::vector<Hand> into;                ///< [card]: into[c] for card c >= 1; [0] unused
    Hand ret;                              ///< the last card's rows back to card 0
    std::vector<void*> host;               ///< mapped-pinned allocations
    // Decode windows run one after another on card 0's stream, whose wait for the previous window's return flag orders
    // each next window after every card's consumer copy; a hand-off buffer is therefore never overwritten for a new
    // generation while an older one is unread (no double buffer or reset needed; flags compare >= generation).
    uint32_t gen = 0;                      ///< the last window's generation
    bool same_ = false;

    ~SplitShared();
    bool init(const Mistral5Model& m, cudaStream_t main_stream, std::string& err);
    bool sync() const;
    Card& card(int card) { return cards[(size_t) card]; }
    const Card& card(int card) const { return cards[(size_t) card]; }
    Hand& hand_into(int card) { return into[(size_t) card]; }
    const Hand& hand_into(int card) const { return into[(size_t) card]; }
    bool same() const { return same_; }
    uint32_t next_generation();
    /// Stage `rows` tokens and positions into card `card`'s Work.io from its pinned slot.
    bool stage(int card, const int32_t* tokens, int rows, int64_t pos0, std::string& err);
};

}  // namespace basalt::models::mistral5
