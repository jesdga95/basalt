// src/models/deepseek41/attn_batch.hpp - attention of a chunk of prompt tokens for one layer.
#pragma once

#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

class DsModel;

/// The per-layer caches the decode path and the batch path share (owned by the decode ops).
struct AttnCaches {
    void* loan = nullptr;   ///< non-owning FFN output slab sized by compact_rows
    CacheFormat format = CacheFormat::Fp8;       ///< the rows' format (--kv)
    std::vector<uint8_t*>* ring = nullptr;       ///< window rows [kWindowSlots][win_row_bytes] per layer
    std::vector<uint8_t*>* comp_kv = nullptr;    ///< compressed rows of the kv-source layers
    std::vector<uint8_t*>* comp_ik = nullptr;    ///< their index keys
    std::vector<float*>* st_kv = nullptr;        ///< partial-group compressor state
    std::vector<float*>* st_sc = nullptr;
    const float* freq[2] = {nullptr, nullptr};   ///< rotary tables of the two layer kinds
    const RopeTable* rope = nullptr;             ///< [2]
    const int* adapter = nullptr;                ///< the conversation's adapter (LayerOps::set_adapter)
};

constexpr int kAttnBatchRows = 1024;   ///< tokens per dense sub-chunk

class AttnBatch {
public:
    virtual ~AttnBatch() = default;
    /// Attention of `layer` over T tokens at pos0.. (x: normed input [T][n_embd]; out: [T][n_embd]). Layers run in order
    /// 0..n-1 for one chunk; the layer-0 call starts a chunk.
    virtual bool run(int layer, int64_t pos0, int n_tokens, const float* x, float* out, void* stream, std::string& err) = 0;
    /// Only the compressor of a kv-source layer over T tokens: their compressed latents and index keys.
    virtual bool compress_only(int layer, int64_t pos0, int n_tokens, const float* x, void* stream, std::string& err) = 0;
    /// The scratch of an adapter's step over up to kAttnBatchRows rows, free between its calls.
    virtual float* adapter_scratch() const = 0;
    /// Rebinds to another session's caches without reallocating the scratch workspaces.
    virtual void rebind(const AttnCaches& caches) = 0;
    /// Drains pending position copies and clears session cache pointers while idle.
    virtual void detach() = 0;
    /// Allocates a second chunk slot (positions + top-k ids/counts) for dual-chunk layer-major prefill.
    virtual bool enable_dual(std::string& err) { (void) err; return false; }
    virtual void disable_dual() {}
    /// Selects active chunk slot (0 or 1) for subsequent run() / compress_only() calls.
    virtual void set_slot(int slot) { (void) slot; }
};

/// The workspaces of a batch of up to `max_tokens` tokens per call. They are a prompt's workspaces: opened and
/// released with the others, and counted with them (attn_batch_fixed_bytes + attn_batch_token_bytes per token).
std::unique_ptr<AttnBatch> make_attn_batch(const DsModel& model, const AttnCaches& caches, int max_tokens, int max_positions,
                                           std::string& err);
uint64_t attn_batch_fixed_bytes(CacheFormat format, int adapter_rank);
uint64_t attn_batch_scratch_bytes(CacheFormat format, int rank);
uint64_t attn_batch_token_bytes();

/// Sizes of the dense EXL3 prompt Q8 scratch AttnBatch allocates for a pack: the Q8-plane weight scratch of the
/// largest dense attention projection, the activation plane of kAttnBatchRows rows over the widest product (the
/// 8*4096-column attention row plane on the wo_a slice route), and the eight hoisted attn_output_a slice Q8 planes.
/// All zero for a pack with no dense EXL3 attention tensor. Impl::init allocates exactly these; prompt_dims counts
/// them (attn_batch_dense_q8_bytes) in Dims::dense_q8_bytes.
struct AttnDenseQ8 { uint64_t w_bytes = 0, act_bytes = 0, slice_bytes = 0; };
AttnDenseQ8 attn_dense_q8_layout(const DsModel& model);
uint64_t attn_batch_dense_q8_bytes(const DsModel& model);

}  // namespace basalt::models::deepseek41
