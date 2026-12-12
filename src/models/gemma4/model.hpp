// src/models/gemma4/model.hpp - a loaded Gemma 4 pack: dense weights on the main card or their layer's split card (the projections FP8 E4M3 with a
// scale per matrix, or the MLP's NVFP4 planes, the experts in NVFP4 or MXFP8 blobs, the head FP8 rows with a scale per row),
// the token embedding in mapped host memory.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/gemma4/kernels.hpp"
#include "models/gemma4/pack.hpp"
#include "models/gemma4/vision_encoder.hpp"   // [vision]

#include <cstdint>
#include <array>
#include <memory>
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
    const unsigned long long* expert_tab = nullptr; ///< split: resident experts on this layer's card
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
    const uint16_t* embedding(int card = 0) const { return card == 1 ? embd_second_ : embd_dev_; }   ///< BF16 [n_vocab][n_embd]
    const Mat& head() const { return head_; }               ///< rows n_vocab, a scale per row
    const float* output_norm() const { return output_norm_; }
    const float* ones(int card = 0) const { return card == 1 ? ones_second_ : ones_; } ///< router input's unweighted norm
    int64_t n_ff_pad() const { return n_ff_pad_; }            ///< the MLP's inner width as the products read it
    bool mlp_nvfp4() const { return mlp_nvfp4_; }             ///< the MLP's projections are NVFP4 planes (else FP8)
    KvType kv_type() const { return kv_; }
    int device() const { return device_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    const model::LoadRequest& flags() const { return flags_; }
    /// The assistant drafter; null without one in the pack or with --spec below 2.
    const DrafterWeights* drafter() const { return drafter_.get(); }
    /// What the sessions share, one per card of a layer split (session.cpp's Shared): the first session makes them and
    /// the last session's exit frees them. Card 0 holds the batch logits, card 1 the drafter's tap.
    std::weak_ptr<void>& shared(int card = 0) { return shared_[(size_t) card]; }
    /// A split's pinned host staging, shared by the sessions (one window or prompt chunk crosses at a time): the cut
    /// hand-off (the residual rows, the packed activations, the tokens and positions) and a prompt chunk's rows.
    void* cut_stage() const { return cut_stage_; }
    void* prompt_stage() const { return prompt_stage_; }
    /// [vision] The image encoder: staged with --vision, else it refuses pictures. One per model; ENC runs between requests.
    ImageEncoder& encoder() const { return vis_; }
    /// [vision] The sessions' prompt path (session.cpp's shared scratch registers it, null once it is gone): its buffers are
    /// the room the image encoder borrows.
    void set_prompt(PromptPath* p) const { prompt_ = p; }
    /// The routed experts' placement on `card` (null for a dense model) and their tables and hand-off (experts.hpp). A
    /// split has one per card; a pack served on one card uses card 0.
    core::ExpertTier* tier(int card = 0) const { return tier_[(size_t) card].get(); }
    TierExperts* experts(int card = 0) const { return experts_[(size_t) card].get(); }
    /// `card`'s tier covers layers [tier_lo, tier_lo + tier_n).
    int tier_lo(int card = 0) const { return tier_lo_[(size_t) card]; }
    int tier_n(int card = 0) const { return tier_n_[(size_t) card]; }
    /// A prompt's staging of the experts off `card`: the experts a layer's buffer holds (0: every expert is on the card)
    /// and the bytes of each.
    int stage_experts(int card = 0) const { return stage_experts_[(size_t) card]; }
    uint64_t stage_slot(int card = 0) const { return stage_slot_[(size_t) card]; }
    /// A pack served on one card backs every session from a KV pool (model/adapter.hpp kv_back): its full layers' cells as
    /// its conversation grows, its rings and logits while it holds one.
    bool pooled() const { return pooled_; }
    /// Each layer's projection bytes (the server's weight map of a dense pack).
    const std::vector<uint64_t>& layer_bytes() const { return layer_bytes_; }
    uint64_t weight_bytes() const { return weight_bytes_; }   ///< projection and head bytes across the cards
    uint64_t embedding_bytes() const { return (uint64_t) pack_.geo.n_vocab * pack_.geo.n_embd * 2; }   ///< the BF16 token embedding
    bool embedding_in_ram() const { return embd_host_ != nullptr; }
    uint64_t gpu_embedding_bytes() const {
        return embd_host_ ? 0 : embedding_bytes() * (1 + (embd_second_ && embd_second_ != embd_dev_ ? 1 : 0));
    }
    /// Some routed expert is off the card: a window's pairs then fit the host hand-off (kMoePairs) and a prompt stages the
    /// experts through the tier, so windows stay at kRows rows and prompt chunks read between windows.
    bool experts_off() const;
    /// The rows of a batch window (model::batch_window_rows): the sessions' windows of kRows each, at most kBatchRows (kRows
    /// for a pack with experts without the KV pool or with experts off the card).
    int window_rows() const;
    core::SharedKvPool& kv_pool(int card = 0) { return kv_pool_[(size_t) card]; }
    cudaStream_t clear_stream(int card = 0) const { return clear_stream_[(size_t) card]; }
    /// What a running session takes from the pool at least (set by each session made).
    void set_least(uint64_t bytes, int card = 0) { least_[(size_t) card] = bytes; }
    /// The full layers' bytes of one position.
    uint64_t position_bytes(int card = 0) const;
    /// One conversation's window rings, whole (the KV pool maps them as far as the conversation reaches).
    uint64_t rings_bytes(int card = 0) const;

private:
    model::SplitSpec split_spec(const model::GpuCards& cards) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override;
    bool mxfp8_experts_ = false;
    // [vision] the image encoder's lender: the prompt path's buffers go back to the driver while pictures are read
    bool lend_room(uint64_t bytes, std::string& err);
    void refill();
    mutable PromptPath* prompt_ = nullptr;
    bool parked_ = false;
    uint64_t card_spare_ = 0;   ///< the free VRAM the plan keeps beside the caches
    ExpertRoom expert_room(int card) const;
    /// The device bytes a slot keeps beside the pool on `card` (its draw/log-probability buffers, and the drafter's).
    uint64_t slot_own_bytes(int card) const;
    /// Whether every card's pool would still hold one conversation with one more slot made.
    bool slot_room() const;
    /// The tier descriptor of `card`: the MoE layers it covers, its own device in a split, the shared CPU pool.
    core::ExpertTierSpec tier_spec(int card, const model::LoadRequest& req) const;
    /// Sizes `card`'s homes from what it has left (`need` is what the card keeps beside the tier) and queues its experts'
    /// reads in `reads`.
    bool open_tier(const model::LoadRequest& req, int card, uint64_t need, uint64_t free_b, core::LoadPlan& reads,
                   std::string& err);
    std::array<std::shared_ptr<core::ExpertTier>, 2> tier_;
    bool pooled_ = false;
    std::array<core::SharedKvPool, 2> kv_pool_;
    std::array<cudaStream_t, 2> clear_stream_{};
    std::array<uint64_t, 2> least_{}, pool_spare_{};
    uint64_t pool_room(int card = 0) const;   ///< the device memory the card's pool may take now
    std::array<std::unique_ptr<TierExperts>, 2> experts_;
    std::array<float*, 2> tier_rows_{};   ///< mapped [kMoePairs][n_embd]: the host's expert rows, one per card
    std::array<int, 2> stage_experts_{};
    std::array<uint64_t, 2> stage_slot_{};
    std::array<int, 2> tier_lo_{0, 0}, tier_n_{0, 0};
    mutable std::shared_ptr<kernels::cpu::ExpertPool> split_pool_;   ///< a split's two tiers share one CPU worker budget
    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    /// An FP8 matrix, or with `nvfp4` an NVFP4-planes one; its bytes added to `bytes`.
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err,
             bool per_row = false, bool nvfp4 = false);
    void* device_buf(uint64_t bytes);

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    std::vector<std::pair<int, void*>> dev_;  ///< allocations and the devices that own them
    uint16_t* embd_host_ = nullptr;          ///< pinned, mapped
    uint16_t* embd_dev_ = nullptr;
    uint16_t* embd_second_ = nullptr;
    bool embd_vram_ = false;              ///< pinning failed: price the BF16 embedding on each card that reads it
    Mat head_;
    float* output_norm_ = nullptr;
    float* ones_ = nullptr;
    float* ones_second_ = nullptr;
    RopeTab rope_swa_[2], rope_full_[2];
    const float* cut_norm_ = nullptr;
    int cut_ = 0, second_ = -1, weight_device_ = 0;
    const model::LoadRequest* planning_ = nullptr;
    int64_t n_ff_pad_ = 0;
    bool mlp_nvfp4_ = false;
    uint64_t weight_bytes_ = 0;              ///< projection and head bytes across the cards
    std::vector<uint64_t> layer_bytes_;      ///< each layer's projection bytes (the server's weight map)
    KvType kv_ = KvType::F16;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    std::array<std::weak_ptr<void>, 2> shared_;
    void* cut_stage_ = nullptr;      ///< a split's pinned cut hand-off, shared by both cards' sessions
    void* prompt_stage_ = nullptr;   ///< a split's pinned prompt-chunk rows, the first card's for the second
    std::unique_ptr<DrafterWeights> drafter_;
    mutable ImageEncoder vis_;   // [vision]
};

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(Gemma4Model& model, std::string& err);

/// The device bytes a session takes for `context` positions: its caches (a window layer's ring of the window and a
/// chunk's rows, a full layer's cells), its logits and graphs.
uint64_t session_bytes(const Geometry& g, int64_t context, KvType kv);
/// The device bytes every session shares once on the card: the forward's scratch and the prompt path's.
uint64_t shared_bytes(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8, bool pooled,
                      bool beside, bool head, int sessions);
/// The split-K workspace of the decode window's NVFP4 MLP products (floats of partial sums, tickets); 0 for FP8.
void mlp_workspace(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int rows, size_t& partial, size_t& tickets);

}  // namespace basalt::models::gemma4
