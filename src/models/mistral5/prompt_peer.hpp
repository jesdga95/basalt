// src/models/mistral5/prompt_peer.hpp - a Mistral 5 prompt chunk's routed experts on the peer cards that hold a layer's
// experts. A layer whose every expert has a home on one peer card runs its expert products there, through the same W4A8
// MXFP8 kernels as the main card (grouped by expert, the squared ReLU rounded straight to MXFP8 planes, the down product)
// and the layer's latent combine, in row blocks so the card's scratch stays bounded. The chunk's inputs go out from the
// main card to page-locked memory and its combined latent rows come back into the session's latn.
#pragma once

#include "models/mistral5/pack.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {
class ExpertTier;
}

namespace basalt::models::mistral5 {

/// The scratch of one peer block of `block_rows` rows: sort scratch, the bounds/blk tables, the pairs' choices and
/// weights, MXFP8 planes of the latent input and hidden rows, the pair outputs, the latent input and combined rows, the
/// latent norm and the layer tables. `*_bytes` are the aligned field sizes; their sum is `bytes`.
struct PeerScratch {
    void* block = nullptr;
    uint64_t bytes = 0;
    int block_rows = 0;
    uint64_t sort_bytes = 0, bounds_bytes = 0, blk_bytes = 0, tok_bytes = 0, dst_bytes = 0, exp_bytes = 0;
    uint64_t ids_bytes = 0, rw_bytes = 0, xq_h_bytes = 0, xq_lat_bytes = 0, out_bytes = 0, lat_in_bytes = 0;
    uint64_t comb_bytes = 0, norm_bytes = 0, up_tab_bytes = 0, dn_tab_bytes = 0;
    void* sort_scr = nullptr;
    int32_t *bounds = nullptr, *tok = nullptr, *dst = nullptr, *exp = nullptr, *blk = nullptr, *ids = nullptr;
    float *rw = nullptr, *lat_norm = nullptr, *out = nullptr, *lat_in = nullptr, *comb = nullptr;
    void* xq_h = nullptr;
    void* xq_lat = nullptr;
    unsigned long long* up_tab = nullptr;
    unsigned long long* dn_tab = nullptr;
};

/// The device bytes of one peer block's scratch for `block_rows` rows.
uint64_t peer_scratch_bytes(const Geometry& g, int block_rows);
/// The block-ladder rung fitting `avail` bytes: 3072, 1536, 768, 384, 192, 96 or 64 rows, else 0 (card disabled).
int peer_block_rows(uint64_t avail, const Geometry& g);
/// Allocates `s` for a block of `block_rows` rows; false with `err` on failure.
bool peer_scratch_alloc(PeerScratch& s, const Geometry& g, int block_rows, std::string& err);
void peer_scratch_free(PeerScratch& s);

/// One block of rows on a peer card: quantizes `lat` to MXFP8 planes, runs the routed experts (the same
/// `expert_products` sequence as the main card's prompt path) into `s.out`, then combines them with `rw` and `lat_norm`
/// into `comb`. All pointers are on the card that owns `s`, `up_tab`/`dn_tab` are its [n_expert] blob addresses.
void peer_block_run(const Geometry& g, const PeerScratch& s, const unsigned long long* up_tab, const unsigned long long* dn_tab,
                    const float* lat, const int32_t* ids, const float* rw, const float* lat_norm, int rows, float* comb,
                    cudaStream_t stream);

/// The prompt path's peer compute across the second cards: per-card block scratch, its stream and cross-device events,
/// and the page-locked bounce the chunk's inputs and combined rows cross through.
class PromptPeer {
public:
    PromptPeer();
    ~PromptPeer();
    PromptPeer(const PromptPeer&) = delete;
    PromptPeer& operator=(const PromptPeer&) = delete;

    /// Sets up the cards' streams, events and page-locked bounce (no VRAM). An empty device list leaves the proxy idle.
    bool init(const Geometry& g, int main_device, const std::vector<int>& devices, int max_chunk_rows, std::string& err);
    /// Classifies every MoE layer from the tier's placement: all-peer layers go to their card, the rest fall back to the
    /// main card's staging. Nothing when the tier has fewer than two peers.
    void classify(core::ExpertTier& tier);
    /// Opens each used card's scratch for a chunk of `chunk_rows` rows, its budget from the card's free memory less the
    /// tier reserve and a 64 MiB module margin.
    bool open(int chunk_rows, std::string& err);
    /// `open` with explicit per-card available budgets (a parity test drives this); OOM halves down the ladder and a card
    /// with no room for 64 rows is disabled.
    bool open_with_budget(const std::vector<uint64_t>& budgets, int chunk_rows, std::string& err);

    /// One layer on its peer card: the chunk's inputs out to the bounce on `main`, then blocks on the peer card, the
    /// combined rows back to the bounce and `out_ev` recorded.
    void launch(int layer, const float* lat, const int32_t* ids, const float* rw, const float* lat_norm, int rows,
                cudaStream_t main);
    /// Waits for the launched `layer`'s `out_ev` on `main`, copies its combined rows into `latn` and records `out_read_ev`.
    /// A layer other than the one in flight is an error.
    void join(int layer, int rows, float* latn, cudaStream_t main);
    /// Drains every peer stream, captures the first error and frees the cards' scratch; idempotent.
    void end(cudaStream_t main);
    /// Drains and frees the cards' scratch, keeping the streams, events and bounce for the next read.
    void free_all();
    bool failed(std::string& err) const;

    /// The active card holding `layer`'s prompt experts, or -1 (not classified, or its card disabled).
    int layer_card(int layer) const;
    int layer_count() const { return n_layers_; }
    int card_count() const { return (int) cards_.size(); }
    int device(size_t card) const;
    int block_rows(size_t card) const;

    /// Classification's own placement entries, exposed so a parity test can configure a card without a tier.
    bool set_layer(int layer, int card, const std::vector<unsigned long long>& up, const std::vector<unsigned long long>& dn,
                   std::string& err);
    void reset_layers();

private:
    struct Card;
    void shutdown();
    void free_scratch(Card& c);
    void fail(const std::string& why);
    [[noreturn]] void throw_error(const std::string& why);

    Geometry g_;
    core::ExpertTier* tier_ = nullptr;
    int main_dev_ = 0;
    int max_chunk_rows_ = 0;
    int n_layers_ = 0, n_expert_ = 0, k_ = 0, lt_ = 0, ff_ = 0;
    size_t down_off_ = 0;
    std::vector<int> layer_card_;
    std::vector<int> card_layer_count_;
    std::vector<unsigned long long> up_host_, dn_host_;
    std::vector<std::unique_ptr<Card>> cards_;
    int inflight_card_ = -1, inflight_layer_ = -1, inflight_rows_ = 0;
    mutable std::mutex err_mu_;
    bool failed_ = false;
    std::string error_;
};

}  // namespace basalt::models::mistral5
