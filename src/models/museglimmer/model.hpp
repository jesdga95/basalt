// src/models/museglimmer/model.hpp - a loaded Muse Glimmer pack: every weight on the main card as the release stores it
// (NVFP4 planes: the attention's stacked [q; gate; k; v] and output projections, the MLP, the token embedding and the
// head), the norms as fp32 factors made from their BF16 weights at load.
#pragma once

#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/vision/encoder.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

constexpr int64_t kDefaultContext = 8192;
/// Rows of a prompt chunk (prompt.hpp): a window layer's ring holds its window and a chunk.
constexpr int kChunk = 2048;
/// The layers whose residual outputs the DFlash 2 drafter reads (its target_layer_ids), tap j after layer kTapLayers[j].
constexpr int kTaps = 5;
constexpr int kTapLayers[kTaps] = {1, 13, 25, 37, 49};

/// An NVFP4 matrix [rows][K] in planes (kernels/nvfp4_planes.hpp) and its device FP32 tensor scale.
struct Mat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    int64_t rows = 0, K = 0;
};

struct LayerWeights {
    LayerShape sh;
    RopeTab rope;                         ///< the layer kind's rotary tables (a global layer's rotate nothing)
    /// the norms' factors: 1 + w of the release's centered BF16 weights, in fp32
    const float *attn_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
    Mat qgkv, o, gate, up, down;          ///< qgkv: rows q [n_head hd], gate [n_head hd], k [n_kv hd], v [n_kv hd]
    /// the release's static activation scales of the MLP (device fp32 scalars), for the prompt path's W4A4 MLP: gate's
    /// (the release gives up the same one) and down's
    const float *in_gate_up = nullptr, *in_down = nullptr;
};

/// The dry run of a start (memory_plan.hpp), from the pack's tensor table.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

class PromptPath;
struct DraftWeights;

class MuseGlimmerModel final : public model::LoadedModel {
public:
    MuseGlimmerModel();
    ~MuseGlimmerModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    const Mat& embedding() const { return embd_; }            ///< NVFP4 [vocab_rows][n_embd]
    const Mat& head() const { return head_; }                 ///< NVFP4 [vocab_rows][n_embd]
    const float* output_norm() const { return output_norm_; }
    KvType kv_type() const { return kv_; }
    int device() const { return device_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    const model::LoadRequest& flags() const { return flags_; }
    /// The pack holds a drafter (its dflash.* tensors) and it is loaded (drafter.hpp; --spec 2 or more).
    bool has_drafter() const { return draft_ != nullptr; }
    const DraftWeights& drafter() const { return *draft_; }
    /// What the sessions share (session_internal.hpp's Shared): made by the first, gone with the last.
    std::weak_ptr<void>& shared() { return shared_; }
    /// Each layer's projection bytes on the card (the server's weight map).
    const std::vector<uint64_t>& layer_bytes() const { return layer_bytes_; }
    uint64_t weight_bytes() const { return weight_bytes_; }   ///< the card's weight bytes (the load log's figure)
    int window_rows() const { return museglimmer::window_rows(sessions()); }
    core::SharedKvPool& kv_pool() { return kv_pool_; }
    cudaStream_t clear_stream() const { return clear_stream_; }   ///< new pool pages are cleared here (the greatest priority)
    /// What a running session takes from the pool at least (set by each session made).
    void set_least(uint64_t bytes) { least_ = bytes; }
    /// [vision] The image encoder (staged with --vision, else empty) and the card's spare its region's room is lent beside.
    vision::ImageEncoder& encoder() const { return vis_; }
    uint64_t card_spare() const { return card_spare_; }
    /// The global layers' bytes of one position.
    uint64_t position_bytes() const;

private:
    float* norm(const std::string& name, bool centered, std::string& err);
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err);
    float* small_f32(const std::string& name, core::LoadPlan& reads, int file, std::string& err);
    // drafter_load.cpp
    bool load_drafter(core::LoadPlan& reads, int file, std::string& err);
    float* f32_of_bf16(const std::string& name, int64_t n, std::string& err);
    const uint16_t* bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file, std::string& err);
    void* device_buf(uint64_t bytes);
    uint64_t pool_room() const;   ///< the device memory the pool may take now

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    std::vector<void*> dev_;                 ///< every device allocation, freed with the model
    Mat embd_, head_;
    std::unique_ptr<DraftWeights> draft_;
    float* output_norm_ = nullptr;
    RopeTab rope_swa_, rope_full_;
    uint64_t weight_bytes_ = 0;
    std::vector<uint64_t> layer_bytes_;
    KvType kv_ = KvType::F16;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    std::weak_ptr<void> shared_;
    int64_t kv_floor_ = 0;
    core::SharedKvPool kv_pool_;
    cudaStream_t clear_stream_ = nullptr;
    uint64_t least_ = 0, pool_spare_ = 0, floor_extra_ = 0;
    core::KvFloorShape floor_shape_;
    mutable vision::ImageEncoder vis_;       ///< [vision]
    uint64_t card_spare_ = 0;
};

/// [vision] The device bytes a request's pictures take beyond the prompt path's buffers they borrow (0 without --vision or
/// with a pack without the tower).
uint64_t vision_room(const Pack& pack, bool vision);

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(MuseGlimmerModel& model, std::string& err);

/// The device bytes a running slot's window graphs take, counted in the pool beside its pages.
constexpr uint64_t kSessionGraphs = 48ull << 20;
/// The device bytes every session shares once on the card: the forward's scratch and the prompt path's.
uint64_t shared_bytes(const Geometry& g, int64_t context, KvType kv, int sessions);
/// A session's per-position caches as it lays them side by side (core::PooledKv::add_cells), each one's bytes a position:
/// the global layers' K and V in `full` (over the context), the window layers' in `ring` (over `ring_cap` positions, the
/// window and a chunk).
void pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap);
/// The device bytes the start's attach allocates for `sessions` slots beside the pool: the forward's scratch and the
/// prompt path's buffers the first session makes, and every session's own buffers.
uint64_t attach_bytes(const Pack& pack, int64_t context, KvType kv, int sessions);
/// A session's fixed region of the pool (its logits and the head's padded rows), mapped while it holds a conversation.
uint64_t pool_fixed_bytes(const Geometry& g);
/// The KV floor (--kv-pool full|N, core::KvFloorShape) from the pack and the flags alone.
core::KvFloorShape kv_floor_shape(const Pack& pack, KvType kv, int64_t context, int sessions, uint64_t gran);
/// The split-K workspace of the decode window's products (floats of partial sums, tickets).
void window_workspace(const Geometry& g, size_t& partial, size_t& tickets);

}  // namespace basalt::models::museglimmer
