// src/models/flint/model.hpp - a loaded Flint pack: every projection, the shared experts and the head in NVFP4 planes with
// a scale per matrix on the main card, the routed experts' NVFP4 blobs where core::ExpertTier keeps them, the token
// embedding in mapped host memory.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/flint/kernels.hpp"
#include "models/flint/pack.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::flint {

constexpr int64_t kDefaultContext = 8192;
/// Rows of a prompt chunk (prompt.hpp): a window layer's ring holds its window and a chunk.
constexpr int kChunk = 2048;

/// A projection [rows][K]: NVFP4 planes (kernels/nvfp4_planes.hpp) and its device FP32 scale.
struct Mat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    int64_t rows = 0, K = 0;
};

struct LayerWeights {
    LayerShape sh;
    const float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *sinks = nullptr, *ffn_norm = nullptr;
    Mat q, k, v, o;
    Mat gate, up, down;                   ///< the MLP of a dense layer, the shared expert of an expert layer
    const float* router = nullptr;        ///< F32 [n_expert][n_embd]; null on a dense layer
    size_t blob_bytes = 0;
    int gu_type = 0, d_type = 0;
};

/// The room of the tier's slots: one in every layer, and the largest (256-byte aligned, as the tier lays them out).
struct ExpertRoom {
    uint64_t one_each = 0, slot = 0;
};

class PromptPath;
class TierExperts;

/// The dry run of a start (memory_plan.hpp), from the pack's tensor table and experts layout.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

class FlintModel final : public model::LoadedModel {
public:
    FlintModel();
    ~FlintModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    const uint16_t* embedding() const { return embd_dev_; }   ///< BF16 [n_vocab][n_embd], mapped host memory or VRAM fallback
    const Mat& head() const { return head_; }               ///< rows n_vocab
    const float* output_norm() const { return output_norm_; }
    const RopeTab& rope() const { return rope_; }
    int device() const { return device_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    const model::LoadRequest& flags() const { return flags_; }
    /// What the sessions share (session_internal.hpp's Shared): made by the first, gone with the last.
    std::weak_ptr<void>& shared() { return shared_; }
    /// The routed experts' placement and their tables and hand-off (experts.hpp).
    core::ExpertTier* tier() const { return tier_.get(); }
    TierExperts* experts() const { return experts_.get(); }
    /// A prompt's staging of the experts off the card: the experts a layer's buffer holds (0: every expert is on the card)
    /// and the bytes of each.
    int stage_experts() const { return stage_experts_; }
    int tier_max_rows() const { return tier_max_rows_; }
    uint64_t stage_slot() const { return stage_slot_; }
    /// A pack served on one card backs every session from a KV pool (model/adapter.hpp kv_back): its full layers' cells as
    /// its conversation grows, its rings and logits while it holds one.
    uint64_t weight_bytes() const { return weight_bytes_; }   ///< the card's projection and head bytes (the load log's figure)
    uint64_t embedding_bytes() const { return (uint64_t) pack_.geo.n_vocab * pack_.geo.n_embd * 2; }   ///< the BF16 token embedding
    bool embedding_in_ram() const { return embd_host_ != nullptr; }
    /// Some routed expert is off the card: a window's pairs then fit the host hand-off (kMoePairs) and a prompt stages the
    /// experts through the tier, so windows stay at kRows rows and prompt chunks read between windows.
    bool experts_off() const;
    /// The rows of a batch window (model::batch_window_rows): the sessions' windows of kRows each, at most kBatchRows (kRows
    /// for a pack with experts without the KV pool or with experts off the card).
    int window_rows() const;
    core::SharedKvPool& kv_pool() { return kv_pool_; }
    cudaStream_t clear_stream() const { return clear_stream_; }   ///< new pool pages are cleared here (the greatest priority)
    /// What a running session takes from the pool at least (set by each session made).
    void set_least(uint64_t bytes) { least_ = bytes; }
    uint64_t pool_spare() const { return pool_spare_; }
    uint64_t elastic_room_bytes() const { return elastic_room_bytes_; }
    int64_t elastic_room_tokens() const { return elastic_room_tokens_; }
    /// The full layers' bytes of one position.
    uint64_t position_bytes() const;

private:
    ExpertRoom expert_room() const;
    bool open_tier(const model::LoadRequest& req, uint64_t need, uint64_t free_b, core::LoadPlan& reads, std::string& err);
    std::unique_ptr<core::ExpertTier> tier_;
    int64_t kv_floor_ = 0;   // --kv-pool: the tokens held from start (core::kKvFloorFull: every slot at the whole context)
    core::SharedKvPool kv_pool_;
    cudaStream_t clear_stream_ = nullptr;
    uint64_t least_ = 0, pool_spare_ = 0, floor_bytes_ = 0, floor_extra_ = 0, elastic_room_bytes_ = 0;   // floor_extra_: the held floor beyond one conversation
    int64_t elastic_room_tokens_ = 0;
    core::KvFloorShape floor_shape_;   // the floor the start holds (kv_floor_shape)
    uint64_t pool_room() const;   ///< the device memory the pool may take now
    std::unique_ptr<TierExperts> experts_;
    float* tier_rows_ = nullptr;   ///< mapped [tier_max_rows_ * n_used][n_embd]: the host's expert rows
    int stage_experts_ = 0;
    int tier_max_rows_ = kRows;
    uint64_t stage_slot_ = 0;
    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    /// An NVFP4-planes matrix and its scale; its bytes added to weight_bytes_.
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err);
    void* device_buf(uint64_t bytes);

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    std::vector<void*> dev_;                 ///< every device allocation, freed with the model
    uint16_t* embd_host_ = nullptr;          ///< pinned, mapped
    uint16_t* embd_dev_ = nullptr;
    Mat head_;
    float* output_norm_ = nullptr;
    RopeTab rope_;
    uint64_t weight_bytes_ = 0;              ///< the card's projection and head bytes
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    std::weak_ptr<void> shared_;
};

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(FlintModel& model, std::string& err);

/// The device bytes a session takes for `context` positions: its caches (a window layer's ring of the window and a
/// chunk's rows, a full layer's cells), its logits and graphs.
uint64_t session_bytes(const Geometry& g, int64_t context);
/// The device bytes a running slot's window graphs take, counted in the pool beside its pages.
constexpr uint64_t kSessionGraphs = 48ull << 20;
/// The device bytes every session shares once on the card: the forward's scratch and the prompt path's.
uint64_t shared_bytes(const Geometry& g, int sessions);
/// A session's per-position caches as the KV pool lays them side by side (core::PooledKv::add_cells), each one's bytes a
/// position: the full layers' K and V in `full` (over the context), the window layers' in `ring` (over the window and a chunk).
void pool_cells(const Geometry& g, std::vector<uint64_t>& full, std::vector<uint64_t>& ring);
/// The device bytes the start's attach allocates for `sessions` slots beside the pool, one allocation each as they are made:
/// the forward's scratch and the prompt path's buffers the first session makes, and every session's own buffers (the picks,
/// the logprobs' rows). The attach-time KV check's input in --gpu-plan.
uint64_t attach_bytes(const Geometry& g, int sessions);
/// A session's fixed region of the KV pool (its logits), mapped while it holds a conversation.
uint64_t pool_fixed_bytes(const Geometry& g);
/// The KV floor (--kv-pool full|N, core::KvFloorShape) from the pack and the flags alone, the one the start holds and
/// --gpu-plan lays out: a conversation maps a session's fixed region, its full layers' cells and its rings as far as it
/// reaches, in whole granules of `gran`; the expert tier, opened after it, keeps its least placement.
core::KvFloorShape kv_floor_shape(const Pack& pack, int64_t context, int sessions, uint64_t gran);
/// The split-K workspace of every product of `rows` rows (the head's of a decode window's), in floats of partial sums and
/// tickets.
void product_workspace(const Geometry& g, int rows, size_t& partial, size_t& tickets);

}  // namespace basalt::models::flint
