// src/models/glm5next/prompt_moe.hpp - a prompt chunk's routed experts, as one batch per expert.
//
// A decode window runs its experts through the tier's lookup, eight tokens a block: the card computes the experts it
// holds and the CPU pool the rest. A prompt chunk routes to nearly every expert of a layer many times over, so the
// chunk's (token, slot) pairs are grouped by expert instead, each expert's blob is staged on the main card once - from
// its card slot, its pinned RAM place or the mapped file - and multiplied over all of its rows through the MMQ products
// (gate/up, the clamped SwiGLU, down). With `--gpu-mode peer` the second card computes its own experts and a priced
// share of the RAM ones over its own link (prefill::PeerShare), beside the main card. Every row is a card row over a
// q8_1 activation, wherever the tier keeps the expert, and the weighted sum takes a token's picks in k order.
#pragma once

#include <cstdint>
#include <string>
#include <future>
#include <vector>
#include "basalt/prefill/peer_share.hpp"

#include <cuda_runtime.h>

#include "basalt/prefill/moe_mmq.hpp"
#include "models/glm5next/pack.hpp"

namespace basalt::models::glm5next {

class GlmModel;

/// Experts staged together for one launch of the products, and the staged sets in flight.
inline constexpr int kPromptStageExperts = 8;
inline constexpr int kPromptStages = 3;
/// Ring places one launch covers: a run of a slot's experts, the ones without rows taking an empty bound.
inline constexpr int kPromptRingLaunch = 16;

/// The bytes between two staged experts, the same for every layer: the largest blob rounded up to whole blocks of every
/// layer's formats and 16 bytes. The products find expert q at q times this stride counted in blocks of the matrix's
/// format, so a stride that is not a whole number of a layer's blocks reads that layer's later experts from the wrong
/// bytes.
uint64_t prompt_stage_stride(const Pack& p);

/// Whether this build and pack can run prompt chunks this way: the MMQ path is built and covers every layer's formats.
bool prompt_moe_usable(const Pack& p);

/// The device bytes the path keeps for the whole session (its staging), which the pass's footprint counts.
uint64_t prompt_moe_fixed_bytes(const Pack& p);

class PromptMoe final {
public:
    PromptMoe(const GlmModel& model, cudaStream_t stream) : m_(model), stream_(stream) {}
    ~PromptMoe();
    PromptMoe(const PromptMoe&) = delete;
    PromptMoe& operator=(const PromptMoe&) = delete;

    /// The staging buffers and the copy stream; the MMQ tiles readied on every card that runs them.
    bool init(std::string& err);

    /// The per-token buffers of a chunk of up to `tokens` tokens, each block handed to `alloc` (the pass's window
    /// scratch, so its plan bounds them and a resize frees them).
    template <class Alloc>
    bool size(int tokens, Alloc&& alloc) {
        const Need r = rows_for(tokens);
        cap_ = 0;
        if (!alloc((void**) &rows_, r.rows) || !alloc((void**) &map_, r.map) || !alloc((void**) &ident_, r.ident) ||
            !alloc((void**) &tok_, r.tok) || !alloc((void**) &gu_, r.gu) || !alloc((void**) &h_, r.h) ||
            !alloc(&xq_tok_, r.xq_tok) || !alloc(&xq1_, r.xq1) || !alloc(&xq2_, r.xq2))
            return false;
        prefill::mmq::iota(ident_, (int64_t) r.ident, stream_);
        cap_ = tokens;
        return true;
    }
    /// The window was freed: nothing of it may be used until the next `size`.
    void forget() { cap_ = 0; }
    int cap() const { return cap_; }

    /// Overlapped D2H of the router's ids [T * n_used]: start_ids queues the copy on a non-blocking stream right after
    /// the router so the shared expert can execute on the main stream before wait_ids synchronizes on the copy.
    bool start_ids(const int32_t* d_ids, int32_t* h_ids, int T, std::string& err);
    bool wait_ids(std::string& err);

    /// The ring a long prompt reads its experts through: two slots, each holding one layer's experts that the main card
    /// computes, the next layer's copied while this one multiplies and the next attention runs, so the main card's
    /// link works through the whole chunk instead of only once a layer's routing is known. `ring_bytes` is what it takes
    /// (the session makes the room); `open_ring` allocates it, false when it cannot, and the chunks stage per launch.
    uint64_t ring_bytes() const;
    bool open_ring();
    void close_ring();
    bool ring_on() const { return ring_ != nullptr; }
    /// A chunk of `T` tokens starts: the ring forgets the layers it held and starts copying the first routed layer's.
    void ring_begin(int T);
    /// Non-blocking check: if layer `il`'s background SSD reads into pinned bounce are done, queue their H2D onto copy_.
    void poll_file_copies(int il);

    /// out[t] = sum_k w[t][k] * expert(ids[t][k])(x[t]) over T <= cap() tokens of model layer `layer`: `x` and `w` on
    /// the device, `ids` on the host. Queued on the pass's stream.
    bool routed(int layer, int T, const float* x, const int32_t* ids, const float* w, float clamp, float* out,
                std::string& err);

private:
    /// The 4-byte units each per-token buffer takes for `tokens` tokens (prefill_plan.hpp bounds the same sum).
    struct Need {
        uint64_t rows, map, ident, tok, gu, h, xq_tok, xq1, xq2;
    };
    Need rows_for(int tokens) const;
    /// Which experts of layer `il` the second card takes in a chunk of `T` tokens before its routing is known: its own,
    /// and the RAM ones its link prices lower with every expert taking an even share of the rows.
    void plan_away(int il, int T, std::vector<uint8_t>& away) const;
    /// Queues the copies of layer `il`'s main-card experts into its ring slot, behind the slot's last reader.
    void ring_start(int il, int T);
    bool routed_ring(int il, int T, const float* x, const int32_t* ids, const float* w, float clamp, float* out,
                     std::string& err);
    static constexpr double kPreRouteCycles = 1.7e6;
    prefill::PeerShare::Layer make_share_layer(int il, float clamp) const;
    void stage_away(int il);
    /// The second card's share of a layer: `experts` (with rows), its rows from row `at` of rows_ on.
    /// Sets `peer_acc` when PeerShare reduces the peer's weighted rows on the second card.
    bool start_peer(int il, int T, const float* x, const float* w, const std::vector<int>& experts, int64_t& at,
                    float clamp, const float*& peer_acc, std::string& err);
    void group_pairs(int T, const int32_t* ids);
    /// Queues the copy of (il, e) to `dst` on the copy stream, from wherever the tier keeps it.
    bool copy_expert(int il, int e, uint8_t* dst, std::string& err);
    /// One launch's products over the main card's rows [pos, pos + rows). When `w_gu` and `w_d` are non-null, reads
    /// per-expert device pointers directly (zero-copy VRAM experts + staged non-VRAM experts); otherwise strided `blobs`.
    void products(int il, int T, const uint8_t* blobs, const void* const* w_gu, const void* const* w_d,
                  const int32_t* bounds, int nb, int64_t pos, int64_t rows, int64_t max_rows, float clamp);
    /// The second card's rows joined, the map uploaded and the weighted sum queued.
    bool finish(int il, int T, const float* w, float* out, bool peer, const float* peer_acc, std::string& err, bool map_uploaded = false);

    struct Stage {
        uint8_t* blobs = nullptr;      // kPromptStageExperts staged experts, stride_ apart, then a zeroed tail
        int32_t* bounds = nullptr;     // device: the launch's row bounds
        int32_t* host = nullptr;       // pinned: the bounds as uploaded
        const void** w_gu = nullptr;   // device: per-expert gate/up pointers (zero-copy path)
        const void** w_d = nullptr;    // device: per-expert down pointers (zero-copy path)
        const void** w_gu_h = nullptr; // pinned: gate/up pointers as uploaded
        const void** w_d_h = nullptr;  // pinned: down pointers as uploaded
        cudaEvent_t copied = nullptr, done = nullptr;
    };

    const GlmModel& m_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t copy_ = nullptr;
    cudaStream_t ids_stream_ = nullptr;
    cudaEvent_t ids_ready_ = nullptr, ids_done_ = nullptr, host_done_ = nullptr;
    prefill::mmq::Context ctx_;
    Stage stage_[kPromptStages];
    uint64_t launch_ = 0;
    size_t stride_ = 0;
    int cap_ = 0;
    // the window's blocks, owned by the pass's scratch
    float* rows_ = nullptr;     // [T * K][n_embd] every pair's expert row, main card's first, then the second card's
    int32_t* map_ = nullptr;    // [T * K] pair -> its row in rows_ (-1: a pick nothing computes)
    int32_t* ident_ = nullptr;  // [T * K + tile] the identity row map the products write through
    int32_t* tok_ = nullptr;    // [T * K] the token of every main-card row, launch after launch
    float* gu_ = nullptr;       // [T][2 n_ff] a launch's gate and up rows
    float* h_ = nullptr;        // [T][n_ff] its SwiGLU (unfused fallback when clamp <= 0 or n_ff % 4 != 0)
    void* xq_tok_ = nullptr;    // the chunk's T activations in q8_1, quantized once per layer
    void* xq1_ = nullptr;       // a launch's activations in q8_1, gathered from xq_tok_
    void* xq2_ = nullptr;       // ... and its SwiGLU, for the down product
    int32_t* tok_pin_ = nullptr;  // pinned [kMaxChunk * K]: the main card's row tokens of a layer, uploaded once
    int32_t* map_pin_ = nullptr;  // pinned [kMaxChunk * K]: the layer's pair -> row map
    std::vector<int32_t> start_, fill_, pairs_;   // the layer's pairs grouped by expert
    std::vector<std::vector<int32_t>> peer_tok_;  // the second card's experts' row tokens
    std::vector<std::vector<int32_t>> peer_pair_; // router pair indices into w_main for peer reduction
    // the ring
    uint8_t* ring_ = nullptr;
    int ring_cap_ = 0;                            // experts a slot holds
    int ring_layer_[2] = {-1, -1};
    bool ring_has_copy_[2] = {false, false};
    struct RingFileJob { int e; uint8_t* dst; uint64_t off; uint64_t bytes; };
    uint8_t* file_bounce_[2] = {nullptr, nullptr};
    size_t file_bounce_cap_[2] = {0, 0};
    cudaEvent_t bounce_copied_[2] = {nullptr, nullptr};
    bool bounce_in_use_[2] = {false, false};
    std::vector<RingFileJob> ring_file_[2];
    std::vector<std::future<bool>> file_futs_[2];
    void drain_file_jobs(int slot);
    bool finish_file_copies(int slot, std::string& err);
    std::vector<int32_t> ring_pos_[2];            // [slot][expert] its place in the slot, -1 not in ring_
    std::vector<const uint8_t*> ring_ptr_[2];     // [slot][expert] device blob pointer (src.dev or ring_ slot)
    std::vector<uint8_t> ring_away_[2];           // [slot][expert] the second card computes it
    cudaEvent_t ring_copied_[2] = {}, ring_done_[2] = {};
    int32_t* rb_dev_[2] = {};                     // a ring layer's launch bounds, uploaded once a layer
    int32_t* rb_pin_[2] = {};
    const void** rb_w_gu_dev_[2] = {};            // a ring layer's per-expert gate/up pointers (zero-copy path)
    const void** rb_w_gu_pin_[2] = {};
    const void** rb_w_d_dev_[2] = {};             // ... and down pointers
    const void** rb_w_d_pin_[2] = {};
};

}  // namespace basalt::models::glm5next
