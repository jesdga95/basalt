// src/models/gemma4/model.hpp - a loaded Gemma 4 pack: each layer on its assigned card (the projections FP8 E4M3 with a
// scale per matrix, or the MLP's NVFP4 planes, the experts of a layer in one run of NVFP4 blobs, the head FP8 rows with a
// scale per row), the token embedding in mapped host memory.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/gemma4/kernels.hpp"
#include "models/gemma4/pack.hpp"
#include "models/gemma4/vision_encoder.hpp"   // [vision]

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::gemma4 {

constexpr int64_t kDefaultContext = 8192;
/// Rows of a prompt chunk (prompt.hpp): a window layer's ring holds its window and a chunk.
constexpr int kChunk = 2048;

/// A projection [rows][K]: FP8 E4M3 codes, or NVFP4 planes (kernels/nvfp4_planes.hpp), and its device FP32 scale (per
/// matrix, or per row for the FP8 head).
struct Mat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    int64_t rows = 0, K = 0;
    basalt::kernels::wgemm::Format fmt = basalt::kernels::wgemm::Format::F8;
};

struct LayerWeights {
    LayerShape sh;
    RopeTab rope;                         ///< the layer kind's rotary tables
    const float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *post_attn = nullptr;
    const float *ffn_norm = nullptr, *post_ffw = nullptr, *scalar = nullptr;
    Mat q, k, v, o, gate, up, down;       ///< v empty on a layer whose keys are its values; the MLP's three FP8 or NVFP4
    // the experts (a layer with experts; core::ExpertTier keeps their blobs, experts.hpp their tables)
    const float *post_ffw1 = nullptr, *post_ffw2 = nullptr, *pre_ffw2 = nullptr;
    const float* router = nullptr;        ///< F32 [n_expert][n_embd], its input scale folded in
    size_t blob_bytes = 0;
    int gu_type = 0, d_type = 0;
};

/// The room of the tier's slots: one in every layer, and the largest (256-byte aligned, as the tier lays them out).
struct ExpertRoom {
    uint64_t one_each = 0, slot = 0;
};

/// One layer of the assistant drafter: its queries read the keys and values of the model's last layer of its kind
/// (`source`), at the anchor's position.
struct DrafterLayer {
    LayerShape sh;
    int source = 0;
    RopeTab rope;
    const float *attn_norm = nullptr, *q_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
    const float* scalar = nullptr;
    Mat q, o, gate, up, down;
};

/// Google's assistant drafter (gemma4.assistant.*): [the anchor's embedding | the model's last normed state] projected
/// to its width, its layers, its head over the vocabulary, and the state it hands its next step.
struct DrafterWeights {
    int n_embd = 0;
    int64_t n_ff_pad = 0;
    Mat pre, post, head;
    const float* out_norm = nullptr;
    std::vector<DrafterLayer> layers;
};

class PromptPath;
class TierExperts;

/// The dry run of a start (memory_plan.hpp), from the pack's tensor table and experts layout.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

class Gemma4Model final : public model::LoadedModel, public model::SplitHooks {
public:
    Gemma4Model();
    ~Gemma4Model() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    std::string gpu_report(int card) const override { return split() ? split_report((size_t) card) : std::string(); }
    bool split() const { return cut_ > 0; }
    bool split_on_one_card() const override { return split() && card_device(0) == card_device(1); }
    int cut() const { return cut_; }
    int card_of(int layer) const { return split() && layer >= cut_ ? 1 : 0; }
    int card_device(int card) const { return card == 1 && second_ >= 0 ? second_ : device_; }
    const float* cut_norm() const { return cut_norm_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    bool mxfp8_experts() const { return mxfp8_experts_; }   ///< some layer's experts are MXFP8
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    const uint16_t* embedding(int part = 0) const { return part == 1 ? embd_second_ : embd_dev_; }   ///< BF16 [n_vocab][n_embd]
    const Mat& head() const { return head_; }               ///< rows n_vocab, a scale per row
    const float* output_norm() const { return output_norm_; }
    const float* ones(int part = 0) const { return part == 1 ? ones_second_ : ones_; } ///< router input's unweighted norm
    int64_t n_ff_pad() const { return n_ff_pad_; }            ///< the MLP's inner width as the products read it
    bool mlp_nvfp4() const { return mlp_nvfp4_; }             ///< the MLP's projections are NVFP4 planes (else FP8)
    KvType kv_type() const { return kv_; }
    int device() const { return device_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    const model::LoadRequest& flags() const { return flags_; }
    /// The assistant drafter; null without one in the pack or with --spec below 2.
    const DrafterWeights* drafter() const { return drafter_.get(); }
    /// What the sessions share (session_internal.hpp's Shared): made by the first, gone with the last.
    std::weak_ptr<void>& shared(int part = 0) { return shared_[(size_t) part]; }
    void* cut_stage() const { return cut_stage_; }
    void* prompt_stage() const { return prompt_stage_; }
    /// [vision] The image encoder: staged with --vision, else it refuses pictures. One per model; ENC runs between requests.
    ImageEncoder& encoder() const { return vis_; }
    /// [vision] The sessions' prompt path (session.cpp's shared scratch registers it, null once it is gone): its buffers are
    /// the room the image encoder borrows.
    void set_prompt(PromptPath* p) const { prompt_ = p; }
    /// The routed experts' placement (null for a dense model) and their tables and hand-off (experts.hpp).
    core::ExpertTier* tier(int part = 0) const { return tier_[(size_t) part].get(); }
    TierExperts* experts(int part = 0) const { return experts_[(size_t) part].get(); }
    int tier_lo(int part = 0) const { return tier_lo_[(size_t) part]; }
    int tier_n(int part = 0) const { return tier_n_[(size_t) part]; }
    /// A prompt's staging of the experts off the card: the experts a layer's buffer holds (0: every expert is on the card)
    /// and the bytes of each.
    int stage_experts(int part = 0) const { return stage_experts_[(size_t) part]; }
    int tier_max_rows() const { return tier_max_rows_; }
    uint64_t stage_slot(int part = 0) const { return stage_slot_[(size_t) part]; }
    /// A pack served on one card backs every session from a KV pool (model/adapter.hpp kv_back): its full layers' cells as
    /// its conversation grows, its rings and logits while it holds one.
    /// Each layer's projection bytes on the card (the server's weight map of a dense pack).
    const std::vector<uint64_t>& layer_bytes() const { return layer_bytes_; }
    uint64_t weight_bytes() const { return weight_bytes_; }   ///< the card's projection and head bytes (the load log's figure)
    uint64_t embedding_bytes() const { return (uint64_t) pack_.geo.n_vocab * pack_.geo.n_embd * 2; }   ///< the BF16 token embedding
    bool embedding_in_ram() const { return embd_host_ != nullptr; }
    /// Some routed expert is off the card: a window's pairs then fit the host hand-off (kMoePairs) and a prompt stages the
    /// experts through the tier, so windows stay at kRows rows and prompt chunks read between windows.
    bool experts_off() const;
    /// The rows of a batch window (model::batch_window_rows): the sessions' windows of kRows each, at most kBatchRows (kRows
    /// for a pack with experts without the KV pool or with experts off the card).
    int window_rows() const;
    core::SharedKvPool& kv_pool(int part = 0) { return kv_pool_[(size_t) part]; }
    cudaStream_t clear_stream(int part = 0) const { return clear_stream_[(size_t) part]; }   ///< new pool pages are cleared here (the greatest priority)
    /// What a running session takes from the pool at least (set by each session made).
    void set_least(uint64_t bytes, int part = 0) { least_[(size_t) part] = bytes; }
    uint64_t pool_spare(int part = 0) const { return pool_spare_[(size_t) part]; }
    std::mutex& kv_back_mu() const { return kv_back_mu_; }
    /// The device memory the pool may take now (false with `err` on a CUDA query failure).
    bool pool_room(int part, uint64_t& room, std::string& err) const;
    /// The device memory the pool may take now (0 on a CUDA query failure).
    uint64_t pool_room(int part = 0) const;
    uint64_t elastic_room_bytes() const { return elastic_room_bytes_; }
    int64_t elastic_room_tokens() const { return elastic_room_tokens_; }
    /// The full layers' bytes of one position.
    uint64_t position_bytes(int part = 0) const;
    uint64_t gpu_embedding_bytes() const {
        return embedding_in_ram() ? 0 : embedding_bytes() * (embd_second_ && embd_second_ != embd_dev_ ? 2 : 1);
    }

private:
    model::SplitSpec split_spec(const model::GpuCards& cards) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t part) const override;
    bool mxfp8_experts_ = false;
    // [vision] the image encoder's lender: the prompt path's buffers go back to the driver while pictures are read
    bool lend_room(uint64_t bytes, std::string& err);
    void refill();
    mutable PromptPath* prompt_ = nullptr;
    bool parked_ = false;
    bool vis_lent_ = false;
    uint64_t card_spare_ = 0;   ///< the free VRAM the plan keeps beside the caches
    uint64_t vision_room_ = 0;  ///< extra picture region beyond the prompt path's buffers, subtracted from runtime free
    mutable std::mutex kv_back_mu_;
    struct RangeBudget {
        core::KvFloorShape floor;
        uint64_t work = 0, extra = 0;
        uint64_t need() const { return work + floor.plan.conv(floor.plan.context) + extra; }
    };
    RangeBudget range_budget(int part, int cut, bool wide, int device) const;
    bool planned_split_wide(int cut) const;
    ExpertRoom expert_room(int lo, int hi) const;
    core::ExpertTierSpec tier_spec(int part, const model::LoadRequest& req) const;
    bool open_tier(const model::LoadRequest& req, int part, uint64_t need, uint64_t free_b, core::LoadPlan& reads, std::string& err);
    std::array<std::shared_ptr<core::ExpertTier>, 2> tier_;
    int64_t kv_floor_ = 0;   // --kv-pool: the tokens held from start (core::kKvFloorFull: every slot at the whole context)
    std::array<core::SharedKvPool, 2> kv_pool_;
    std::array<cudaStream_t, 2> clear_stream_{};
    std::array<uint64_t, 2> least_{}, pool_spare_{};
    uint64_t floor_bytes_ = 0;
    std::array<uint64_t, 2> floor_extra_{};   // floor_extra_: the held floor beyond one conversation
    uint64_t elastic_room_bytes_ = 0;
    int64_t elastic_room_tokens_ = 0;
    std::array<core::KvFloorShape, 2> floor_shape_;   // the floor the start holds (kv_floor_shape)
    std::array<uint64_t, 2> gran_{};
    mutable std::vector<uint8_t> split_wide_cuts_;   ///< per split cut: the batch windows use the wide row count
    std::array<uint64_t, 2> split_need_{}, split_free_{};
    std::array<std::unique_ptr<TierExperts>, 2> experts_;
    std::array<float*, 2> tier_rows_{};   ///< mapped [tier_max_rows_ * n_used][n_embd]: the host's expert rows
    std::array<int, 2> stage_experts_{};
    int tier_max_rows_ = kRows;
    std::array<uint64_t, 2> stage_slot_{};
    std::array<int, 2> tier_lo_{}, tier_n_{};
    mutable std::shared_ptr<kernels::cpu::ExpertPool> split_pool_;
    std::array<std::weak_ptr<void>, 2> shared_;
    uint16_t* embd_second_ = nullptr;
    float* ones_second_ = nullptr;
    float* cut_norm_ = nullptr;
    void* cut_stage_ = nullptr;
    void* prompt_stage_ = nullptr;
    int cut_ = 0, second_ = -1, weight_device_ = 0;
    bool embd_vram_ = false;
    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, std::string& err);
    /// An FP8 matrix, or with `nvfp4` an NVFP4-planes one; its bytes added to `bytes`.
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, Mat& m, std::string& err,
             bool per_row = false, bool nvfp4 = false);
    void* device_buf(uint64_t bytes);

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    std::vector<std::pair<int, void*>> dev_; ///< allocations and their owning devices
    uint16_t* embd_host_ = nullptr;          ///< pinned, mapped
    uint16_t* embd_dev_ = nullptr;
    Mat head_;
    float* output_norm_ = nullptr;
    float* ones_ = nullptr;
    RopeTab rope_swa_[2], rope_full_[2];
    int64_t n_ff_pad_ = 0;
    bool mlp_nvfp4_ = false;
    uint64_t weight_bytes_ = 0;              ///< the card's projection and head bytes
    std::vector<uint64_t> layer_bytes_;      ///< each layer's projection bytes (the server's weight map)
    KvType kv_ = KvType::F16;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    std::unique_ptr<DrafterWeights> drafter_;
    mutable ImageEncoder vis_;   // [vision]
};

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(Gemma4Model& model, std::string& err);

/// The device bytes a session takes for `context` positions: its caches (a window layer's ring of the window and a
/// chunk's rows, a full layer's cells), its logits and graphs.
uint64_t session_bytes(const Geometry& g, int64_t context, KvType kv);
/// The device bytes a running slot's window graphs take, counted in the pool beside its pages.
constexpr uint64_t kSessionGraphs = 48ull << 20;
/// With the KV pool: what a session keeps beside the pool (the drafter's chain buffers, the sampling buffers).
constexpr uint64_t kSessionOwn = 16ull << 20;
/// The device bytes every session shares once on the card: the forward's scratch and the prompt path's.
uint64_t shared_bytes(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8, int sessions);
/// With the KV pool: a session's per-position caches as it lays them side by side (core::PooledKv::add_cells), each one's
/// bytes a position: the full layers' K and V in `full` (over the context), the window layers' in `ring` (over `ring_cap`
/// positions, the window and a chunk). False when the window layers' windows differ.
bool pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap, int lo = 0,
                int hi = -1);
/// The device bytes the start's attach allocates for `sessions` slots beside the pool, one allocation each as they are made:
/// the forward's scratch and the prompt path's buffers the first session makes, and every session's own buffers (the
/// drafter's chain with `drafter`, the picks, the logprobs' rows). The attach-time KV check's input in --gpu-plan.
uint64_t attach_bytes(const Pack& pack, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8, bool drafter,
                      int sessions, int lo = 0, int hi = -1, bool head = true, int rows = -1, bool side_prompt = true);
/// With the KV pool: a session's fixed region of it (its logits, the drafter's taps), mapped while it holds a conversation.
uint64_t pool_fixed_bytes(const Geometry& g, bool drafter, bool head = true);
/// The KV floor (--kv-pool full|N, core::KvFloorShape) from the pack and the flags alone, the one the start holds and
/// --gpu-plan lays out: a conversation maps a session's fixed region, its full layers' cells and its rings as far as it
/// reaches, in whole granules of `gran`; the expert tier, opened after it, keeps its least placement.
core::KvFloorShape kv_floor_shape(const Pack& pack, KvType kv, bool drafter, int64_t context, int sessions, uint64_t gran, int lo = 0,
                                  int hi = -1, bool head = true);
/// The split-K workspace of the decode window's NVFP4 MLP products (floats of partial sums, tickets); 0 for FP8.
void mlp_workspace(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, size_t& partial, size_t& tickets, int rows);
/// The tier reserves the two payloads. The allocator also accounts for the tail padding below.
uint64_t expert_stage_reserve(uint64_t slot, int experts);
/// Resident weights and staging at the requested number of homes, with optional RAM fallback.
uint64_t expert_placed_bytes(const ExpertRoom& room, int n_expert, int n_used, int homes, bool ram);
/// Two staging buffers of `experts` off-card experts (`slot` bytes each) and the zeroed tail the products read past.
uint64_t expert_stage_bytes(uint64_t slot, int experts);

}  // namespace basalt::models::gemma4
