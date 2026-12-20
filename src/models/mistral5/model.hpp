// src/models/mistral5/model.hpp - a loaded Mistral 5 pack: the dense weights on the main card (MXFP8 products as released
// or rounded once from BF16, the router, the latent projections and the small products BF16), the token embedding in
// mapped host memory, the routed experts (MXFP4 as released) where core::ExpertTier places them.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/spec/draft_ctx.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

// A single session can use a wider verification window. Batch windows keep the per-slot record stride.
constexpr int kSoloRows = 2 * kRows;
static_assert(kSoloRows <= 32);

constexpr int64_t kDefaultContext = 32768;
constexpr int kMaxSecondCards = 5;   // --gpu-mode peer: the experts' blocks of layers on up to five cards beside the main one
/// MTP drafts after an anchor at most (the pack's depth caps it).
constexpr int kMaxDrafts = 3;
// a subset draft head's spare rows (spec::DraftCtx), of which a prompt may take kDraftCtxPromptRows; the target's picks
// are given rows kDraftCtxMin at a time
constexpr int64_t kDraftCtxRows = 512, kDraftCtxPromptRows = 384, kDraftCtxMin = 4;

/// An MXFP8 matrix (type 46) [rows][K] on the card.
struct Mx8 {
    const uint8_t* w = nullptr;
    int64_t rows = 0, K = 0;
};
/// A BF16 matrix [rows][K] on the card.
struct Bf16 {
    const uint16_t* w = nullptr;
    int64_t rows = 0, K = 0;
};
/// A block's port on the residual streams: its read logits, its write logits and its retention logits (kStreams each).
struct Ports {
    const float *read = nullptr, *write = nullptr, *retain = nullptr;
};

struct SdsaWeights {
    Mx8 qkv, out, idx_q;
    Bf16 idx_kw;   ///< the indexer's key projection (kIdxDim rows), its head weights, zero rows to a multiple of 16
    const float *q_norm = nullptr, *q_norm_b = nullptr, *k_norm = nullptr, *k_norm_b = nullptr;
};
struct GdpWeights {
    Mx8 in, out;
    Bf16 ab;       ///< the decay inputs (heads) and the steps' betas (heads x n)
    const float *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *norm = nullptr;
};
struct MoeWeights {
    int layer = -1;   ///< the experts' layer (the tier's index)
    const float *read = nullptr, *norm = nullptr, *bias = nullptr, *lat_norm = nullptr;
    Bf16 router, lat_down, lat_up;
    Mx8 sh_up, sh_down;
};
struct BlockWeights {
    Block b;
    int state = -1;   ///< the DeltaProduct's state index, or the sparse attention's cache index
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    Ports attn, ffn;
    GdpWeights gdp;
    SdsaWeights sdsa;
    Mx8 up, down;     ///< a dense MLP block's
    MoeWeights moe;   ///< layer -1: none
};
/// The MTP block: its input projection of [rms(embedding) | rms(hidden)], a sparse attention with BF16 caches, the
/// routed and shared experts, and its final norm before the model's head.
struct MtpWeights {
    const float *enorm = nullptr, *hnorm = nullptr, *norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    Mx8 eh;
    SdsaWeights sdsa;
    MoeWeights moe;
};

struct Sizing;
class TierExperts;
class PromptPath;
struct BatchScratch;
struct SplitShared;

class Mistral5Model final : public model::LoadedModel, private model::SplitHooks {
public:
    Mistral5Model();
    ~Mistral5Model() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    model::PeerHooks* peer() const override;
    std::string gpu_report(int card) const override;
    /// The dry run of a start (memory_plan.hpp).
    static void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);
    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const std::vector<BlockWeights>& blocks() const { return blocks_; }
    const MtpWeights* mtp() const { return mtp_ ? &mtp_w_ : nullptr; }
    const uint16_t* embedding() const { return embd_dev_; }
    const uint16_t* embedding_host() const { return embd_host_; }   ///< null when the table is in VRAM
    const Mx8& head() const { return head_; }
    /// The MTP block's head: the rows of the draft vocabulary's tokens (draft_map: a row's token), else the whole head
    /// (draft_map null).
    const Mx8& draft_head() const { return dmap_ ? dhead_ : head_; }
    const int32_t* draft_map() const { return dmap_; }
    const uint8_t* head_screen() const { return head_screen_; }
    /// The draft head's context rows (a subset head): a request's prompt (`prompt`, may be null) and the target's pick
    /// (`pick`, -1 none) noted, the tokens the subset lacks given spare rows (their head rows, their 2-bit copy and their
    /// map entries rewritten on `stream`). Rows only ever hold a token's own row, so a slot's draft read alongside picks
    /// from rows that are some token's.
    void draft_ctx(const int32_t* prompt, int64_t n, int32_t pick, void* stream);
    const float* readout() const { return readout_; }
    const float* output_norm() const { return output_norm_; }
    KvFmt kv_fmt() const { return kv_; }
    int device() const { return device_; }
    /// The cards the run divides the blocks over: 1, or the split's cards with gpu-mode split.
    int cards() const { return split_mode_ ? (int) devices_.size() : 1; }
    bool split() const { return split_mode_; }
    bool split_mode() const { return split_mode_; }
    bool split_same() const { return split_mode_ && split_same_; }
    /// The card that runs `block` (0 with one card).
    int card_of_block(size_t block) const;
    /// Card `card`'s blocks [begin, end).
    int block_begin(int card) const;
    int block_end(int card) const;
    /// Card `card`'s DeltaProduct states and sparse-attention caches: the first global index and the count (the
    /// whole model on card 0 with one card, 0 for cards without any).
    int gdp_lo(int card) const { return split_mode_ && card >= 0 && card < (int) gdp_lo_.size() ? gdp_lo_[(size_t) card] : 0; }
    int gdp_n(int card) const {
        if (!split_mode_) return card == 0 ? pack_.geo.gdp_layers() : 0;
        return card >= 0 && card < (int) gdp_n_.size() ? gdp_n_[(size_t) card] : 0;
    }
    int sdsa_lo(int card) const { return split_mode_ && card >= 0 && card < (int) sdsa_lo_.size() ? sdsa_lo_[(size_t) card] : 0; }
    int sdsa_n(int card) const {
        if (!split_mode_) return card == 0 ? pack_.geo.sdsa_layers() : 0;
        return card >= 0 && card < (int) sdsa_n_.size() ? sdsa_n_[(size_t) card] : 0;
    }
    /// The CUDA device card `card` runs on (the main device with one card, and with --diag-gpu-same for every card).
    int card_device(int card) const { return card >= 0 && card < (int) devices_.size() ? devices_[(size_t) card] : device_; }
    /// The first global MoE layer of card `card`'s tier.
    int tier_lo(int card) const { return card >= 0 && card < (int) moe_lo_.size() ? moe_lo_[(size_t) card] : 0; }
    /// The MoE layers of card `card`'s blocks (its tier's MTP layer follows on card 0).
    int tier_block_layers(int card) const {
        return card >= 0 && card < (int) tier_n_.size() ? tier_n_[(size_t) card] : pack_.geo.n_moe;
    }
    /// The tier layers on card `card`, including the MTP block's on card 0 when it runs.
    int tier_layers(int card) const { return tier_block_layers(card) + (card == 0 && mtp_ ? 1 : 0); }
    /// The expert tier descriptor for card `card` (card 0's full model with one card, its layer slice with a split).
    core::ExpertTierSpec tier_spec(int card = 0) const;
    /// Global MoE layer `global_moe`'s local tier layer on its card.
    int moe_local(int global_moe) const;
    /// The pack expert layer (its Block::moe, or the MTP layer n_moe) of local tier layer `local` on `card`.
    int tier_expert_layer(int card, int local) const;
    const model::LoadRequest& flags() const { return flags_; }
    int drafts() const { return drafts_; }   ///< the MTP's drafts after an anchor (0: no drafting)
    core::ExpertTier* tier() const { return tier(0); }
    core::ExpertTier* tier(int card) const {
        return card >= 0 && card < (int) tiers_.size() ? tiers_[(size_t) card].get() : nullptr;
    }
    TierExperts* experts() const { return experts(0); }
    TierExperts* experts(int card) const {
        return card >= 0 && card < (int) experts_.size() ? experts_[(size_t) card].get() : nullptr;
    }
    /// The experts a prompt stages a layer (0: every expert is on the card) and the bytes of each slot.
    int stage_experts() const { return stage_experts_; }
    uint64_t stage_slot() const { return stage_slot_; }
    bool experts_off() const;
    uint64_t weight_bytes() const { return weight_bytes_; }
    ImageEncoder& encoder() const { return vis_; }
    /// The slots a start runs (--max-running): each a session; with more than one, their windows batch.
    int slots() const { return slots_; }
    /// The rows of a batch window (every running slot's draft window side by side, at least a session window's kRows, at
    /// most kBatchCap); 0 with one slot. The experts' hand-off (TierExperts) and the peer's take this many rows.
    int batch_rows() const { return batch_rows_; }
    /// The rows a window of any kind holds at most: the hand-off's size.
    int window_rows() const { return batch_rows_ ? batch_rows_ : verify_rows_; }
    /// What every session shares: one stream (so a slot's work never runs beside another's on the shared buffers), the
    /// prompt path, the batch window's scratch and graphs. Made with the first session.
    cudaStream_t stream() const { return stream_; }
    /// A window's routed experts run beside its mixer on side() (forked and joined with these events, one window at a time).
    cudaStream_t side() const { return side_; }
    cudaEvent_t fork_ev() const { return fork_ev_; }
    cudaEvent_t join_ev() const { return join_ev_; }
    PromptPath& prompt() const { return prompt(0); }
    PromptPath& prompt(int card) const { return *prompts_[(size_t) card]; }
    int prompt_count() const { return (int) prompts_.size(); }
    const std::vector<std::unique_ptr<PromptPath>>& prompts() const { return prompts_; }
    BatchScratch& batch() const { return *batch_; }
    /// The split's per-card state and hand-off (null with one card or a peer run).
    SplitShared* split_shared() const { return split_shared_.get(); }
    bool shared_init(std::string& err);
    /// Card `card`'s KV pool: one conversation of its cells and every slot's state (continuous.md).
    core::SharedKvPool& kv_pool() const { return kv_pool(0); }
    core::SharedKvPool& kv_pool(int card) const { return *kv_pools_[(size_t) card]; }
    /// The device bytes KV growth leaves free on card `card` for a prompt chunk (card 0's is prompt_room()).
    uint64_t prompt_reserve_bytes() const { return prompt_reserve_bytes(0); }
    uint64_t prompt_reserve_bytes(int card) const {
        return card >= 0 && card < (int) prompt_reserve_card_.size() ? prompt_reserve_card_[(size_t) card] : 0;
    }
    int reserve_mib() const { return reserve_mib_; }
    /// Soft device-byte reserve KV growth tries to leave free for a prompt chunk: a full-width chunk's buffers and the
    /// staging of the experts off the card, less what the open prompt path already holds; 0 when the card holds only
    /// copies, which a prompt borrows instead. KV growth drops this down to free_floor() before refusing a conversation.
    uint64_t prompt_room() const;
    uint64_t prompt_room(int card) const;

private:
    // ---- gpu-mode split: the layer split's hooks (model/split_hooks.hpp)
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override;

    struct DevBuf {
        void* ptr = nullptr;
        int device = 0;
    };
    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    bool mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m, std::string& err);
    bool bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m, std::string& err);
    bool ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err);
    bool sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err);
    bool moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err);
    void* device_buf(uint64_t bytes);
    bool draft_vocab(std::string& err);
    bool open_tier(const model::LoadRequest& req, const Sizing& sizing, core::LoadPlan& reads, std::string& err);
    bool open_tier(const model::LoadRequest& req, const std::vector<uint64_t>& need, core::LoadPlan& reads, std::string& err);
    bool open_tier_cards(const model::LoadRequest& req, const Sizing& sizing, const std::vector<uint64_t>& need,
                         core::LoadPlan& reads, std::string& err);

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<BlockWeights> blocks_;
    MtpWeights mtp_w_;
    bool mtp_ = false;
    int drafts_ = 0;
    std::vector<DevBuf> dev_;
    uint16_t* embd_host_ = nullptr;
    uint16_t* embd_dev_ = nullptr;
    Mx8 head_;
    Mx8 dhead_;
    int32_t* dmap_ = nullptr;
    uint8_t* head_screen_ = nullptr;   // the draft head's 2-bit copy (mx_screen)
    spec::DraftCtx dctx_;              // the subset head's spare rows: after its dbase_ own
    int64_t dbase_ = 0;
    int32_t* dctx_ids_ = nullptr;      // the spare rows' tokens, staged for their gather
    int32_t* dctx_host_ = nullptr;     // page-locked: their copy's source
    std::mutex dctx_mu_;
    float *readout_ = nullptr, *output_norm_ = nullptr;
    uint64_t weight_bytes_ = 0;
    KvFmt kv_ = KvFmt::Fp8;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    int reserve_mib_ = 0;
    std::vector<uint64_t> prompt_reserve_card_;
    std::vector<std::unique_ptr<core::ExpertTier>> tiers_;
    std::vector<std::unique_ptr<TierExperts>> experts_;
    std::vector<float*> tier_rows_;
    mutable std::shared_ptr<kernels::cpu::ExpertPool> split_pool_;   // gpu-mode split: one CPU pool every card's tier joins
    int stage_experts_ = 0;
    uint64_t stage_slot_ = 0;
    mutable ImageEncoder vis_;
    int slots_ = 1, batch_rows_ = 0, verify_rows_ = kRows;
    cudaStream_t stream_ = nullptr, side_ = nullptr;
    cudaEvent_t fork_ev_ = nullptr, join_ev_ = nullptr;
    std::vector<std::unique_ptr<PromptPath>> prompts_;
    std::unique_ptr<BatchScratch> batch_;
    mutable std::vector<std::unique_ptr<core::SharedKvPool>> kv_pools_;
    std::unique_ptr<SplitShared> split_shared_;
    // ---- gpu-mode split: the cut, the cards' devices and the per-card index maps
    std::vector<int> cut_first_, devices_, moe_lo_, tier_n_, gdp_lo_, gdp_n_, sdsa_lo_, sdsa_n_;
    std::vector<uint64_t> split_need_;
    mutable std::vector<uint64_t> split_room_;
    mutable model::SplitSpec split_spec_;
    const model::LoadRequest* req_ = nullptr;
    bool split_same_ = false, split_mode_ = false;
};

/// The dry run over an already opened pack (no file read): `Mistral5Model::plan_memory` reads the pack and calls this.
void plan_memory_from_pack(const model::MemoryAsk& ask, const Pack& pack, model::MemoryPlan& p);

/// --draft-vocab FILE (empty: the shipped list; `none`: the whole head), set while the flags are read.
std::string& draft_vocab_file();
/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(Mistral5Model& model, std::string& err);
/// The device bytes of a position's cells (every cache's, side by side) and of a slot's own state and graphs.
uint64_t cell_bytes(const Geometry& g, KvFmt kv, bool mtp);
uint64_t slot_bytes(const Geometry& g, bool mtp, int rows);
/// The device bytes of the batch window's shared scratch for `rows` rows (0: none).
uint64_t batch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context);

/// The device bytes batch_init takes (the sessions' shared scratch) for `rows` batch rows.
uint64_t scratch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool mtp);

/// What the start sizes beside the experts' tier for a context: the slots, the rows of a batch window, the KV pool's cells
/// and budget, and `need`, the bytes the tier keeps free beside its copies (cells, the slots' state room, the shared scratch
/// and the kernel modules' room). One function sizes the start and its dry run.
struct Sizing {
    int slots = 1, batch_rows = 0, verify_rows = kRows;
    uint64_t cells = 0, pool = 0, need = 0, lendable = 0;
};
Sizing size_start(const Geometry& g, KvFmt kv, bool mtp, int drafts, int64_t context, const model::LoadRequest& req);
/// The bytes of the largest expert slot (256-byte aligned) of the layers the tier holds.
uint64_t expert_slot(const std::vector<ExpertLayer>& layers);
/// The main card bytes each tier arrangement leaves free (core::ExpertTier::Reserve) for `sizing` at `context`.
core::ExpertTier::Reserve tier_reserve(const Geometry& g, const Sizing& sizing, int64_t context, uint64_t slot);
/// The MTP head's draft-vocabulary token list (--draft-vocab FILE, else the shipped one; none or no list: empty, the whole
/// head), cut to a multiple of 16, with the list's `path` and a `note` on a list skipped. A non-empty return is the error.
std::string read_draft_ids(int n_vocab, std::vector<int32_t>& ids, std::string& path, std::string& note);
/// The device bytes the MTP head takes beside the weights: the draft head's rows, their map and the spare rows' staging
/// (`ids` tokens in the list, 0 for the whole head, which takes no rows of its own) and the 2-bit copy of its rows.
uint64_t draft_head_bytes(const Geometry& g, size_t ids);
/// The dry run (--gpu-plan's memory section): the main card's start and, in gpu-mode peer, the experts' blocks on the others.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);
/// The dry run over an already opened pack (no file read): `Mistral5Model::plan_memory` reads the pack and calls this.
void plan_memory_from_pack(const model::MemoryAsk& ask, const Pack& pack, model::MemoryPlan& p);
/// The device bytes of one card's window Work for `rows` rows.
uint64_t card_window_bytes(const Geometry& g, int card, int rows, int64_t context);
/// The device bytes of one split card's batch scratch for `rows` batch rows and `caches` local cache rows (its sparse
/// attention caches and, on card 0, the MTP block's slot when the model has MTP).
uint64_t batch_card_bytes(const Geometry& g, int rows, int64_t context, int caches);
/// Card 0's main-only shared batch scratch: the solo window Work, the MTP chain scratch when `mtp`, the log probabilities'
/// scratch, and with batch rows the logits, the batched drafter scratch, draws and picks.
uint64_t batch_main_bytes(const Geometry& g, int rows, int64_t context, bool mtp);

}  // namespace basalt::models::mistral5
