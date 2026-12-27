// src/models/deepseek41/layer_ops.hpp - the parts of a layer that other kernel groups provide: attention, the routed
// experts and the shared expert. The layer loop calls these; the default implementation reports what is missing.
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "models/deepseek41/pack.hpp"
#include "models/deepseek41/places.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace basalt::core {
class ExpertTier;
}

namespace basalt::models::deepseek41 {

class DsModel;

// True for the expert types that run through the EXL3 / STQ kernels.
inline bool is_exl3_type(int t) {
    return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t);
}
inline bool layer_is_exl3(const ExpertLayer& el) {
    if (is_exl3_type(el.gu_type)) return true;
    for (int t : el.expert_gu_type)
        if (is_exl3_type(t)) return true;
    return false;
}

// The latest index source at or below layer il (-1 before the first).
inline int index_source(int il) {
    int s = -1;
    for (int c : {2, 8, 14, 20, 24, 28, 32, 36})
        if (c <= il) s = c;
    return s;
}

class LayerOps {
public:
    virtual ~LayerOps() = default;
    /// Attention of `layer` for the token at `pos`. `x` is the normed sublayer input [n_embd] (device); the result
    /// goes to `out` [n_embd] (device), after the output projection.
    virtual bool attention(int layer, int64_t pos, int32_t token, const float* x, float* out, void* stream,
                           std::string& err) = 0;
    /// Routed experts: `ids` [k] and `weights` [k] (device, weights already scaled) over the normed input `x`;
    /// the weighted sum goes to `out` [n_embd] (device). Stages its row and ids itself.
    virtual bool routed_experts(int layer, const float* x, const int32_t* ids, const float* weights, float* out,
                                void* stream, std::string& err) = 0;
    /// The shared expert over `x`; the result goes to `out` [n_embd] (device).
    virtual bool shared_expert(int layer, const float* x, float* out, void* stream, std::string& err) = 0;
    /// routed_experts after stage_rows and stage_ids of the same layer ran on the stream (the default runs routed_experts).
    virtual bool routed_experts_staged(int layer, const float* x, const int32_t* ids, const float* weights, float* out,
                                       void* stream, std::string& err) {
        return routed_experts(layer, x, ids, weights, out, stream, err);
    }
    /// routed_experts_staged plus the shared expert: `out` = routed sum + shared result, with `shared_out` as the
    /// shared expert's scratch. An implementation may run the shared expert while the experts' host phase is in flight.
    virtual bool routed_and_shared_staged(int layer, const float* x, const int32_t* ids, const float* weights,
                                          float* out, float* shared_out, void* stream, std::string& err);
    /// The same three ops over T consecutive prompt tokens at pos0.. (x, out: [T][n_embd]; ids, weights: [T][k]).
    /// The defaults run the single-token ops one after another; an implementation may batch them.
    virtual bool attention_batch(int layer, int64_t pos0, int n_tokens, const int32_t* tokens, const float* x,
                                 float* out, int n_embd, void* stream, std::string& err);
    virtual bool routed_experts_batch(int layer, int64_t pos0, int n_tokens, const float* x, const int32_t* ids,
                                      const float* weights, int k, float* out, int n_embd, void* stream,
                                      std::string& err);
    virtual bool shared_expert_batch(int layer, int64_t pos0, int n_tokens, const float* x, float* out, int n_embd,
                                     void* stream, std::string& err);
    /// Only what later layers read of T tokens' attention at `layer`: the compressed latents and index keys, in place of
    /// attention_batch for rows no later token's attention can reach.
    virtual bool compress_batch(int layer, int64_t pos0, int n_tokens, const float* x, void* stream, std::string& err) {
        (void) layer; (void) pos0; (void) n_tokens; (void) x; (void) stream;
        err = "deepseek41: this layer ops implementation has no batched compressor";
        return false;
    }
    /// The workspaces of attention_batch and compress_batch for chunks of up to `max_tokens`: a prompt's, opened and
    /// released with its other workspaces so the expert tier plans for them.
    virtual bool open_batch(int max_tokens, std::string& err, void* = nullptr) { (void) max_tokens; (void) err; return true; }
    virtual void close_batch() {}
    virtual bool enable_batch_dual(std::string& err) { (void) err; return false; }
    virtual void disable_batch_dual() {}
    virtual void set_batch_slot(int slot) { (void) slot; }
    /// Pre-allocates the card's small pinned expert staging buffers before any card's ExpertTier pins host RAM.
    virtual bool ensure_staging(std::string& err) { (void) err; return true; }
    /// The expert tier (VRAM slots and the pinned RAM copy), opened on first use; null when this implementation has none.
    virtual core::ExpertTier* expert_tier(std::string& err) { (void) err; return nullptr; }
    /// Backs the per-position state (the compressed caches) for positions below `positions`; the layer calls need it
    /// before they reach those positions.
    virtual bool ensure_positions(int64_t positions, std::string& err) {
        (void) positions; (void) err;
        return true;
    }
    /// The last ensure_positions failed because the pool or device lacked room; existing cells are unchanged.
    virtual bool kv_pool_short() const { return false; }
    /// A new sequence starts: gives back the cache memory a long earlier one left mapped (`ensure_positions` maps it
    /// again as positions arrive).
    virtual void trim_positions() {}
    /// Gives the KV pool back the caches past `positions` (0: every row).
    virtual void trim_to(int64_t positions) { (void) positions; }
    /// The device bytes the caches map now.
    virtual uint64_t kv_backing() const { return 0; }
    /// The bytes trim_to(0) returns to this card's KV pool.
    virtual uint64_t kv_pool_held() const { return kv_backing(); }
    /// The pool bytes ensure_positions(positions) would add beyond what is backed now.
    virtual uint64_t kv_growth(int64_t positions) const { (void) positions; return 0; }
    /// The compressed caches below `positions`, to and from the host; ensure_positions backs them first.
    virtual size_t cache_bytes(int64_t positions) const { (void) positions; return 0; }
    /// Copy the completed compressed rows of another slot on the same card.
    virtual bool copy_prefix(const LayerOps&, int64_t, void*, void*, std::string& err) { (void) err; return false; }
    virtual bool save_cache(void* stream, int64_t positions, std::vector<core::ConversationKv>& kv, std::string& err) { (void) stream; (void) positions; (void) kv; (void) err; return true; }
    virtual bool restore_cache(void* stream, const std::vector<core::ConversationKv>& kv, std::string& err) { (void) stream; (void) kv; (void) err; return true; }
    /// gpu-mode tensor: this rank's caches and rolling state become `src`'s (the other rank's) for positions from..
    /// positions (the compressed rows from the group `from` falls in, the rolling state whole), once
    /// `src`'s stream has written them. Both live in memory mapped for their own card only, so each piece goes through
    /// `bounce` (plain memory on `src`'s card, `bounce_bytes` long): out on `src_stream`, in over the link on `stream`.
    virtual bool mirror_from(const LayerOps& src, int64_t from, int64_t positions, void* src_stream, void* stream, void* bounce,
                             size_t bounce_bytes, std::string& err) {
        (void) src; (void) from; (void) positions; (void) src_stream; (void) stream; (void) bounce; (void) bounce_bytes;
        err = "deepseek41: this layer ops implementation cannot mirror another rank";
        return false;
    }
    /// The rolling attention state (window rings, compressor partial groups): its bytes and where it lives.
    virtual size_t turn_bytes() const { return 0; }
    virtual void turn_regions(std::vector<core::DeviceRegion>& out) const { (void) out; }
    /// The regions hold a checkpoint's bytes again: the ring starts empty.
    virtual void turn_restored() {}
    /// Forgets the conversation (a new sequence starts at position 0).
    virtual void reset() {}
    /// Called once per token, or per window of `n_tokens`, before its layers run.
    virtual void begin_token(int64_t pos, int n_tokens = 1) { (void) pos; (void) n_tokens; }
    /// Uploads what the layers read from device memory for the `n_tokens` tokens at `pos` (positions and window bounds),
    /// so the per-layer calls need no host input and can be captured into graphs. Called after begin_token. The rows of
    /// an earlier window before `pos` are kept; the rest are dropped.
    virtual bool stage_token(int64_t pos, int n_tokens, void* stream, std::string& err) {
        (void) pos; (void) n_tokens; (void) stream; (void) err;
        return true;
    }
    /// The rows of the last window before `next_pos` join the carried state; the rest leave no trace.
    virtual void commit_window(int64_t next_pos, void* stream) { (void) next_pos; (void) stream; }
    /// What waits for an idle bus goes now, once a token's or window's last launches went out: its copies yield to the
    /// output's and the next window's, and land while the drafter runs.
    virtual void end_window() {}
    /// A verify window: attention of the `n_tokens` staged rows; `x`, `out`: [n_tokens][n_embd].
    virtual bool attention_window(int layer, int n_tokens, const float* x, float* out, void* stream, std::string& err) = 0;
    /// A batch window's attention on this card's shared scratch: the projections over all `rows` rows of `x` (`out`:
    /// [rows][n_embd]) and, for each of the `n_segs` sessions' ops in `segs`, its window ring, compressor, indexer and
    /// sparse attention over its rows [row0[i], row0[i] + n[i]) (each staged by its stage_token). `pos`: the rows'
    /// positions (window_positions). Each row's result is what its session's attention_window gives it.
    virtual bool attention_rows(int layer, int n_segs, LayerOps* const* segs, const int* row0, const int* n, int rows,
                                const int32_t* pos, const float* x, float* out, void* stream, std::string& err) = 0;
    /// Uploads a batch window's row positions (host, `rows` of them) on `stream`; the device array attention_rows reads.
    virtual const int32_t* window_positions(const int32_t* pos, int rows, void* stream) = 0;
    /// The session's own bytes (make_kernel_ops' `extra_fixed`) of the region on this card that lives with the conversation:
    /// one region with the rings, the compressor state and the positions, mapped from the card's KV pool with its first
    /// position and given back with its last (an idle session holds none).
    virtual void* fixed_extra() const = 0;
    /// Enqueues what the routed experts read of `n_tokens` normed rows x [n_tokens][n_embd]: their copy in pinned host
    /// memory and the cards' input. stage_ids of the same rows runs after it on the stream or behind it through an event.
    virtual bool stage_rows(int n_tokens, const float* x, void* stream, std::string& err) = 0;
    /// Records the device input pointer staged for the current layer's routed experts (used on captured graph replay).
    virtual void set_staged_act(const float* x) { (void) x; }
    /// Enqueues the copy of the router's expert ids [n_tokens][k] to pinned host memory: once they land, the host reads
    /// the rows too.
    virtual void stage_ids(int n_tokens, const int32_t* ids, void* stream) = 0;
    /// The shared expert over the rows of a window.
    virtual bool shared_expert_window(int layer, int n_tokens, const float* x, float* out, void* stream, std::string& err) = 0;
    /// routed_and_shared_staged for the rows of a window: each distinct expert runs once over the rows that routed to it.
    virtual bool routed_shared_window(int layer, int n_tokens, const float* weights, float* out, float* shared_out, void* stream,
                                      std::string& err) = 0;
    /// Registers a one-shot host callback fired inside the next routed_shared_window / routed_and_shared_staged once
    /// the GPU, peer, and CPU expert work is in flight and before waiting on peer/CPU joins.
    virtual void set_routed_overlap(bool (*fn)(void*), void* ctx) { (void) fn; (void) ctx; }
    /// True when attention, the staging and shared_expert only enqueue work on the stream (graph capturable).
    virtual bool graph_capable() const { return false; }

    // ---- adapters: low-rank steps beside the projections (places.hpp), y [rows][out] behind what read x [rows][in]
    /// The adapter of the conversation (an index into the model's bank, -1: none): what its prompt chunks run with.
    virtual void set_adapter(int adapter) { (void) adapter; }
    /// The adapters of a window's rows (host, -1: none), before its layers.
    virtual void stage_adapters(std::span<const int32_t> rows, void* stream) { (void) rows; (void) stream; }
    /// The step of a window's rows, each by its staged adapter; for At::Stream `x` is [rows][streams][n_embd].
    virtual void adapt_window(int layer, At at, const float* x, float* y, int rows, void* stream) {
        (void) layer; (void) at; (void) x; (void) y; (void) rows; (void) stream;
    }
    /// The same for rows that are all the conversation's, of a prompt chunk or its own Engram; adapts_chunk: there is one.
    virtual bool adapts_chunk(int layer, At at) const { (void) layer; (void) at; return false; }
    virtual void adapt_chunk(int layer, At at, const float* x, float* y, int64_t rows, void* stream) {
        (void) layer; (void) at; (void) x; (void) y; (void) rows; (void) stream;
    }
    /// Routed experts' down-projection LoRA step on a prompt chunk's expert rows (`h_num`: F16 or F32).
    virtual void adapt_chunk_experts(int layer, const int32_t* experts, int n, int64_t rows, const int32_t* bounds,
                                     const void* h, adapter::Num h_num, float* down, const float* const* down_scale,
                                     void* stream) {
        (void) layer; (void) experts; (void) n; (void) rows; (void) bounds;
        (void) h; (void) h_num; (void) down; (void) down_scale; (void) stream;
    }
};

/// Ops built from the kernel groups' entry points (ops_kernels.cpp). With gpu-mode split, `card` says which card's layers
/// the ops run: it owns their rings, caches and workspaces on its device and opens that card's expert tier. Default 0:
/// every layer, the way a single card runs them.
std::unique_ptr<LayerOps> make_kernel_ops(const DsModel& model, std::string& err, int card = 0, uint64_t extra_fixed = 0);

}  // namespace basalt::models::deepseek41
