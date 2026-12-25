// src/models/mistral5/split_run.hpp - what a split's sessions share across the cards: each card's forward scratch, stream
// and events, the per-card expert windows and the mapped-pinned residual hand-off between adjacent cards and back to
// card 0. A decode window runs the cards in order, each on its own stream, the rows handed on through mapped-pinned
// memory and each card's done event; card 0 finishes the head once the last card's rows return. With --diag-gpu-same every
// range runs in turn on card 0's stream and Work with no mapped hand-off.
#pragma once

#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/split_graph.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

class Mistral5Model;

/// Bytes of one hand-off buffer: [rows][kStreams][n_embd] fp32.
uint64_t split_handoff_streams_bytes(int rows, int n_embd);
/// Total mapped-pinned hand-off bytes for `cards` cards (one per card: the rows into each later card and the last
/// card's return to card 0); 0 with one card or with --diag-gpu-same.
uint64_t split_handoff_bytes(int cards, int rows, int n_embd, bool same);
/// The rows a split prompt chunk takes: `requested` capped by every card's chunk rows; 0 when a card can take none.
int split_prompt_chunk_rows(int requested, const std::vector<int>& card_chunk_rows);
/// The order a split prompt runs its cards: card 0 (embeddings) first, each later card after the stream hand-off.
std::vector<int> split_prompt_card_order(int cards);
/// Whether a split prompt's stream hand-off copies between devices with a peer copy rather than same-device D2D.
bool split_prompt_peer_copy(int src_dev, int dst_dev, bool same);
/// Per-hop transport policy for a ring of `devices` (outgoing hop c -> (c+1)%n, return hop at n-1).
/// Probes each ordered device pair at most once. When `optional_fits` is non-empty and false for hop c,
/// hop c falls back to kLegacyMapped without affecting other hops.
std::vector<SplitHopTransport> split_hop_policy(const std::vector<int>& devices, bool same,
                                                const std::function<bool(int, int)>& can_peer,
                                                const std::vector<bool>& optional_fits = {});
/// Test-only hook: optional per-hop transport override applied by SplitShared::init (empty: topology-driven).
std::vector<SplitHopTransport>& split_hop_transport_override_for_test();
/// The largest rows a prompt hop may allocate from its planned `prompt_transport` budget: `rows` capped so
/// `split_hop_bytes(capped, n_embd, transport)` fits the budget, and 0 when the budget is shed (0) or `n_embd` is
/// invalid. Runtime rows above the cap keep the safe legacy-mapped fallback instead of allocating past the plan.
int split_prompt_hop_cap_rows(int rows, uint64_t prompt_transport_bytes, int n_embd);
/// Bytes a card must keep free past its planned state: the split margin, plus `reserve_mib` on card 0's device only.
uint64_t split_card_keep_bytes(bool card0_device, int reserve_mib);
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
        int32_t* io_h = nullptr;           ///< pinned [kStage][3][window_rows]
        uint64_t stage_n = 0;
    };
    struct Hand {
        float* streams = nullptr;          ///< mapped host pointer [window_rows][kStreams][E]
        float* streams_dev = nullptr;      ///< its device-visible pointer
    };

    std::vector<Card> cards;               ///< [card]
    std::vector<Hand> into;                ///< [card]: into[c] for card c >= 1; [0] unused
    Hand ret;                              ///< the last card's rows back to card 0
    std::vector<void*> host;               ///< mapped-pinned allocations
    bool same_ = false;
    std::vector<SplitHop> window_hops;     ///< [card]: outgoing hop c -> (c+1)%n; [cards-1] is return hop
    std::vector<SplitHop> prompt_hops;     ///< [card]: outgoing prompt hop c -> (c+1)%n; [cards-1] is return hop
    int window_rows_ = 0;
    int n_embd_ = 0;
    int reserve_mib_ = 0;                     ///< card 0's VRAM reserve, captured from the model for hop keep checks
    std::vector<const float*> prompt_legacy_src_;
    std::vector<bool> prompt_optional_fits_;  ///< [card]: planned prompt_transport > 0
    std::vector<uint64_t> prompt_transport_budget_; ///< [card]: planned prompt_transport bytes (0: shed)
    std::vector<uint64_t> prompt_attempted_bytes_; ///< [card]: desired hop bytes last attempted (avoids re-syncing on shed)

    ~SplitShared();
    bool init(const Mistral5Model& m, cudaStream_t main_stream, std::string& err);
    bool init_optional_hops(const Mistral5Model& m, std::string& err);
    bool sync() const;
    Card& card(int card) { return cards[(size_t) card]; }
    const Card& card(int card) const { return cards[(size_t) card]; }
    Hand& hand_into(int card) { return into[(size_t) card]; }
    const Hand& hand_into(int card) const { return into[(size_t) card]; }
    /// Stage `rows` tokens and positions into card `card`'s Work.io from its pinned slot, with the adapter
    /// index (-1: no adapter) in the third plane.
    bool stage(int card, const int32_t* tokens, int rows, int64_t pos0, std::string& err, int adapter_idx = -1);
    SplitHopTransport window_hop_transport(int src_card) const;
    SplitHopTransport prompt_hop_transport(int src_card) const;
    bool ensure_prompt_hops(int rows, std::string& err);
    bool send_window_hop(int src_card, const float* src_streams, int rows, cudaStream_t src_stream, std::string& err);
    bool recv_window_hop(int src_card, float* dst_streams, int rows, cudaStream_t dst_stream, std::string& err);
    bool send_prompt_hop(int src_card, const float* src_streams, int rows, cudaStream_t src_stream, std::string& err);
    bool recv_prompt_hop(int src_card, float* dst_streams, int rows, cudaStream_t dst_stream, std::string& err);
};

}  // namespace basalt::models::mistral5
