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
/// Rows per slice for the sliced asynchronous non-P2P prompt staging (16 rows).
constexpr int kSplitAsyncSliceRows = 16;
/// Number of `slice`-row slices needed for `rows` rows (ceil); 0 for invalid inputs.
int split_async_slice_count(int rows, int slice);
/// Rows taken by the slice starting at `offset` (the last slice may be shorter); 0 for invalid inputs.
int split_async_slice_take(int rows, int offset, int slice);
/// Test-only observer for SplitShared::copy_host_async: every cudaStreamSynchronize the function
/// makes goes through its observed wrapper, so a direct call added to the slice loop (or anywhere
/// else in the function) that bypasses the wrapper is the only way to hide a sync; the wrapper
/// records slice-loop syncs separately from drain syncs. `calls`/`total_slices` accumulate
/// across calls so a full-model run can prove the function actually ran, not just that it
/// returned true.
struct AsyncHostBounceObserver {
    int total_stream_syncs = 0;
    int slice_loop_stream_syncs = 0;
    int drain_stream_syncs = 0;
    int slices_run = 0;
    int calls = 0;
    int total_slices = 0;
    void record_stream_sync(bool drain) {
        ++total_stream_syncs;
        if (drain) ++drain_stream_syncs; else ++slice_loop_stream_syncs;
    }
};
/// Test-only hook: the observer copy_host_async records its stream synchronizations into.
AsyncHostBounceObserver& async_host_bounce_observer_for_test();
/// Test-only hook: slice index at which copy_host_async should fail (simulated event/copy failure),
/// or -1 (default) to disable injection. No effect on shipped behaviour when -1.
int& async_host_bounce_fail_slice_for_test();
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
    bool prototype_mode_ = false;                  ///< test-only: per-card graph capture prototype (Session dispatch)
    ~SplitShared();
    bool init(const Mistral5Model& m, cudaStream_t main_stream, std::string& err);
    bool init_optional_hops(const Mistral5Model& m, std::string& err);
    /// Test-only prototype switch: when on, Session runs decode/batch windows through the
    /// per-card graph-capture prototype instead of the serial direct path (never under
    /// --diag-gpu-same). Off by default; shipped behaviour is unchanged.
    void set_prototype_mode(bool on) { prototype_mode_ = on; }
    bool prototype_mode() const { return prototype_mode_; }
    /// Drain every card's main and MoE-fork streams: all-card, head (card 0's
    /// stream) and transport (hops run on the card streams) work. `sync()` is
    /// the same drain, kept as a wrapper for existing callers.
    bool sync_all() const;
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
    /// Whether hop `src_card` should be staged by copy_host_async for `rows` rows: an allocated
    /// kAsyncMapped prompt hop whose whole-chunk bytes cover the transfer. Peer, legacy (shed or
    /// oversized) and unallocated hops keep the send/recv_prompt_hop paths.
    bool prompt_hop_uses_async_staging(int src_card, int rows) const;
    /// Sliced asynchronous non-P2P staging: transfer `rows` rows of [rows][kStreams][n_embd] fp32
    /// from `src` on `src_dev`/`src_stream` to `dst` on `dst_dev`/`dst_stream` in `slice`-row slices
    /// through hop's two pinned/dst_dev slots: D2H into pinned[slot], ready[slot] on src_stream,
    /// dst_stream waits on ready, H2D into dst_dev[slot] then D2D into dst, consumed[slot] on
    /// dst_stream. Before reusing a slot, src_stream waits on its prior consumed event. No
    /// cudaStreamSynchronize in the slice loop (all syncs go through the observed wrapper);
    /// on any error both streams are drained unconditionally, using the returned cudaError_t,
    /// and the first error is preserved even if a drain sync also fails. Requires a
    /// kAsyncMapped hop allocated for at least one slice.
    bool copy_host_async(SplitHop& hop, float* dst, int dst_dev, const float* src, int src_dev,
                         cudaStream_t src_stream, int rows, int slice, cudaStream_t dst_stream,
                         std::string& err);
};

}  // namespace basalt::models::mistral5
