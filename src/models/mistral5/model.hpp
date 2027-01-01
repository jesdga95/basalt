// src/models/mistral5/model.hpp - a loaded Mistral 5 pack: the dense weights on the main card (MXFP8 products as released
// or rounded once from BF16, the router, the latent projections and the small products BF16), the token embedding in
// mapped host memory, the routed experts (MXFP4 as released) where core::ExpertTier places them.
#pragma once

#include "basalt/adapter/bank.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/spec/draft_ctx.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/split_plan.hpp"
#include "models/mistral5/tp_experts.hpp"
#include "models/mistral5/tp_worker.hpp"

struct HostKvCopyTestAccess;
struct SaveReusingCellsTestAccess;
#include "models/mistral5/vision.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;
/// What the start takes after the plan beside the KV pool and the shared scratch (the experts' hand-off, the kernel modules
/// a first window loads): the pool's first pages map after it, above the VRAM reserve.
constexpr uint64_t kModuleRoom = 256ull << 20;

// A single session can use a wider verification window. Batch windows keep the per-slot record stride.
constexpr int kSoloRows = 2 * kRows;
// The logits below a row's best that mx_vhead scores exactly for a min_p list without a top_k: min_p down to exp(-7), 0.0009.
constexpr float kVheadDepth = 7.0f;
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
    bool paired = false;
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

/// The refusal of --adapter with --gpu-mode tensor, whose pair holds the projections in halves.
inline constexpr const char* kNoAdapters = "--adapter: this model's --gpu-mode tensor takes no adapter";

struct Sizing;
class TierExperts;
class PromptPath;
class TpPromptPath;
struct BatchScratch;
struct SplitShared;
class Session;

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
    int fd() const { return fd_; }   ///< the pack's descriptor, for positional reads through the file cache
    /// The adapters served beside the weights; null: none.
    const adapter::Bank* adapters() const { return pack_.geo.adapter_rank > 0 ? &bank_ : nullptr; }
    const Geometry& geo() const { return pack_.geo; }
    /// A card's share of the geometry: geo() on one card or peer; in --gpu-mode tensor the DeltaProduct heads, the attention
    /// heads and the MLP width halved.
    const Geometry& local_geo() const { return local_geo_; }
    bool tp2() const { return tp2_; }
    // `rank`: the card of a --gpu-mode tensor pair (0 the main card); one card, peer and split use rank 0 only.
    const std::vector<BlockWeights>& blocks(int rank = 0) const { return rank == 0 ? blocks_ : tp_r1_.blocks; }
    const MtpWeights* mtp(int rank = 0) const {
        if (!mtp_) return nullptr;
        return rank == 0 ? &mtp_w_ : &tp_r1_.mtp_w;
    }
    const uint16_t* embedding() const { return embd_dev_; }
    const uint16_t* embedding_host() const { return embd_host_; }   ///< null when the table is in VRAM
    const Mx8& head(int rank = 0) const { return rank == 0 ? head_ : tp_r1_.head; }
    /// The MTP block's head: the rows of the draft vocabulary's tokens (draft_map: a row's token), else the whole head
    /// (draft_map null).
    const Mx8& draft_head(int rank = 0) const {
        return draft_map(rank) ? (rank == 0 ? dhead_ : tp_r1_.dhead) : head(rank);
    }
    const int32_t* draft_map(int rank = 0) const { return rank == 0 ? dmap_ : tp_r1_.dmap; }
    const uint8_t* head_screen(int rank = 0) const { return rank == 0 ? head_screen_ : tp_r1_.head_screen; }
    /// The main head's 2-bit verify proxy (mx_vhead; null: none).
    const uint8_t* vproxy(int rank = 0) const {
        return rank >= 0 && (size_t) rank < vproxy_.size() ? vproxy_[(size_t) rank] : nullptr;
    }
    /// mx_vhead's scratch on one card, which the slots' windows share (the tensor pair's sessions hold their own).
    void* vhead_scratch() const { return vhead_scr_; }
    /// The draft head's context rows (a subset head): a request's prompt (`prompt`, may be null) and the target's pick
    /// (`pick`, -1 none) noted, the tokens the subset lacks given spare rows (their head rows, their 2-bit copy and their
    /// map entries rewritten on `stream`). Rows only ever hold a token's own row, so a slot's draft read alongside picks
    /// from rows that are some token's.
    void draft_ctx(const int32_t* prompt, int64_t n, int32_t pick, void* stream);
    const float* readout(int rank = 0) const { return rank == 0 ? readout_ : tp_r1_.readout; }
    const float* output_norm(int rank = 0) const { return rank == 0 ? output_norm_ : tp_r1_.output_norm; }
    KvFmt kv_fmt() const { return kv_; }
    bool kv_host_vmm() const { return kv_host_vmm_; }
    uint64_t kv_host_bytes() const { return kv_host_bytes_; }   ///< every slot's cells in host memory at the full context
    int device(int rank = 0) const { return rank == 0 ? device_ : dev1_; }
    /// The cards the run divides the blocks over: 1, the split's cards with gpu-mode split, or the tensor pair.
    int cards() const { return tp2_ ? 2 : (split_mode_ ? (int) devices_.size() : 1); }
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
    /// --gpu-mode tensor: the experts split between the pair's cards and RAM (null otherwise).
    TpExpertStore* tp_experts() const { return tp_experts_.get(); }
    /// The experts a prompt stages a layer (0: every expert is on the card) and the bytes of each slot.
    int stage_experts() const { return stage_experts_; }
    uint64_t stage_slot() const { return stage_slot_; }
    bool experts_off() const;
    /// Whether short reads beside a peer stay on the decode windows up to kPromptChunkFromPeer rows (pass_plan.hpp). Decided once,
    /// from the placement the start ends with: experts that move later do not change which path a read takes.
    bool prompt_peer_windows() const { return prompt_peer_windows_; }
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
    cudaStream_t stream(int rank = 0) const { return rank == 0 ? stream_ : tp_r1_.stream; }
    /// A window's routed experts run beside its mixer on side() (forked and joined with these events, one window at a time).
    cudaStream_t side(int rank = 0) const { return rank == 0 ? side_ : tp_r1_.side; }
    cudaEvent_t fork_ev(int rank = 0) const { return rank == 0 ? fork_ev_ : tp_r1_.fork_ev; }
    cudaEvent_t join_ev(int rank = 0) const { return rank == 0 ? join_ev_ : tp_r1_.join_ev; }
    PromptPath& prompt() const { return prompt(0); }
    PromptPath& prompt(int card) const { return *prompts_[(size_t) card]; }
    int prompt_count() const { return (int) prompts_.size(); }
    const std::vector<std::unique_ptr<PromptPath>>& prompts() const { return prompts_; }
    /// --gpu-mode tensor: the pair's prompt path (prompt() is not made).
    TpPromptPath& tp_prompt() const { return *tp_prompt_; }
    BatchScratch& batch(int rank = 0) const { return rank == 0 ? *batch_ : *tp_r1_.batch; }
    uint64_t batch_round_gen() const { return batch_round_gen_; }
    void bump_batch_round_gen() { ++batch_round_gen_; }
    /// The split's per-card state and hand-off (null with one card or a peer run).
    SplitShared* split_shared() const { return split_shared_.get(); }
    const SplitOptionalPlan& split_optional_plan() const { return split_optional_; }
    bool shared_init(std::string& err);
    /// Allocate and pack card 0's mx_vhead proxy/scratch when the split optional plan admitted
    /// them (shared_init, after the plan is computed); no-op otherwise. Failure degrades to no
    /// vhead, leaving the exact head path intact.
    bool init_split_vhead(std::string& err);
    /// Card `card`'s KV pool: one conversation of its cells and every slot's state (continuous.md).
    core::SharedKvPool& kv_pool() const { return kv_pool(0); }
    core::SharedKvPool& kv_pool(int card) const { return *kv_pools_[(size_t) card]; }
    /// The device bytes KV growth leaves free on card `card` for a prompt chunk (card 0's is prompt_room()).
    uint64_t prompt_reserve_bytes() const { return prompt_reserve_bytes(0); }
    uint64_t prompt_reserve_bytes(int card) const {
        return card >= 0 && card < (int) prompt_reserve_card_.size() ? prompt_reserve_card_[(size_t) card] : 0;
    }
    int reserve_mib() const { return reserve_mib_; }
    /// The RAM the expert tier could take when it was sized (core::ram_tier_room); 0 without a reading of the free RAM.
    uint64_t tier_ram_room() const { return tier_ram_room_; }
    // Unified memory can raise the initial floor above the configured VRAM reserve without a loan.
    bool vram_loan() const {
        for (const auto& t : tiers_)
            if (t && t->above_start_floor()) return true;
        return false;
    }
    bool vram_loan(int card) const {
        const core::ExpertTier* t = tier(card);
        return t && t->above_start_floor();
    }
    /// Soft device-byte reserve KV growth tries to leave free for a prompt chunk: a full-width chunk's buffers and the
    /// staging of the experts off the card, less what the open prompt path already holds; 0 when the card holds only
    /// copies, which a prompt borrows instead. KV growth drops this down to free_floor() before refusing a conversation.
    uint64_t prompt_room() const;
    uint64_t prompt_room(int card) const;
    void register_session(Session* s);
    void unregister_session(Session* s);
    std::mutex& sessions_mu() const { return sessions_mu_; }
    bool claim_idle_kv(Session* s);
    bool reclaim_idle_kv(Session* except, uint64_t need_pool, uint64_t need_vram, uint64_t keep_free,
                         bool count_reservoir = false);
    uint64_t idle_kept_bytes(const Session* except = nullptr, const Session* except2 = nullptr) const;

    // --gpu-mode tensor: the pair's link, the second card's thread, the launch gate and the exchanges' sync pairs (decode
    // window, the routed latent beside it, the drafter, the prompt).
    basalt::kernels::TpLink tp_link() const { return tp_link_; }
    TpWorker& tp_worker() const { return *tp_worker_; }
    TpLaunchGate& tp_gate() const { return tp_gate_; }
    basalt::kernels::TpSync& tp_dec(int rank) { return tp_dec_[rank]; }
    basalt::kernels::TpSync& tp_lat(int rank) { return tp_lat_[rank]; }
    basalt::kernels::TpSync& tp_mtp(int rank) { return tp_mtp_[rank]; }
    basalt::kernels::TpSync& tp_pf(int rank) { return tp_pf_[rank]; }
    const basalt::kernels::TpSync& tp_dec(int rank) const { return tp_dec_[rank]; }
    void tp_abort_all();
    bool tp_timed_out_any() const;
    bool tp_recover_all(int wait_ms, std::string& err);
    void tp_recover_or_exit(int wait_ms);

private:
    friend struct ::HostKvCopyTestAccess;
    friend struct ::SaveReusingCellsTestAccess;
    // ---- gpu-mode split: the layer split's hooks (model/split_hooks.hpp)
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override;

    struct DevBuf {
        void* ptr = nullptr;
        int device = 0;
    };
    struct KSplitJob {
        uint64_t stage_off = 0;
        void* dst0 = nullptr;
        void* dst1 = nullptr;
        int64_t rows = 0;
        uint64_t row_bytes = 0;
    };
    /// --gpu-mode tensor rank 1's copy of the model state; rank 0 uses the one-card fields above.
    struct TpRank1 {
        std::vector<BlockWeights> blocks;
        MtpWeights mtp_w;
        Mx8 head;
        Mx8 dhead;
        int32_t* dmap = nullptr;
        uint8_t* head_screen = nullptr;
        const float* readout = nullptr;
        const float* output_norm = nullptr;
        int32_t* dctx_ids = nullptr;
        cudaStream_t stream = nullptr, side = nullptr;
        cudaEvent_t fork_ev = nullptr, join_ev = nullptr;
        std::unique_ptr<BatchScratch> batch;
    };
    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    bool mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m, std::string& err);
    bool bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m, std::string& err);
    bool ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err);
    bool sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err);
    bool moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err);
    void* device_buf(uint64_t bytes, int rank = 0);
    void* dense_buf(uint64_t bytes);
    /// Repack `card`'s blocks' down weights (and the MTP block's on card 0) into the paired layout the solo-window
    /// decode kernels read; nothing for a model with more than one slot per card.
    bool pack_paired_downs(int card, std::string& err);
    bool draft_vocab(std::string& err);
    bool open_tier(const model::LoadRequest& req, const Sizing& sizing, core::LoadPlan& reads, std::string& err);
    bool open_tier(const model::LoadRequest& req, const std::vector<uint64_t>& need, core::LoadPlan& reads, std::string& err);
    bool open_tier_cards(const model::LoadRequest& req, const Sizing& sizing, const std::vector<uint64_t>& need,
                         core::LoadPlan& reads, std::string& err);

    // model_tp2.cpp: --gpu-mode tensor
    model::Result plan_tp2(const model::LoadRequest& req, core::LoadPlan& reads, int file);
    model::Result attach_tp2(std::vector<std::unique_ptr<model::ModelSession>>& sessions);
    bool shared_init_tp2(std::string& err);
    void draft_ctx_tp2(const int32_t* prompt, int64_t n, int32_t pick);
    bool small_rep_tp2(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, const float*& p0,
                       const float*& p1, std::string& err);
    bool small_split_tp2(const std::string& name, const std::vector<uint64_t>& sec_floats, core::LoadPlan& reads, int file,
                         const float*& p0, const float*& p1, std::string& err);
    bool ports_rep_tp2(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p0, Ports& p1,
                       std::string& err);
    bool mx8_rep_tp2(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m0, Mx8& m1,
                     std::string& err);
    bool mx8_rows_tp2(const std::string& name, int64_t full_rows, int64_t K, const std::vector<int64_t>& sec_rows,
                      core::LoadPlan& reads, int file, Mx8& m0, Mx8& m1, std::string& err);
    bool mx8_qkv_tp2(const std::string& name, int64_t q_rows, int64_t kv_rows, int64_t K, core::LoadPlan& reads, int file,
                     Mx8& m0, Mx8& m1, std::string& err);
    bool mx8_ksplit_tp2(const std::string& name, int64_t rows, int64_t full_K, core::LoadPlan& reads, int file, Mx8& m0,
                        Mx8& m1, std::string& err);
    bool bf16_rep_tp2(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m0, Bf16& m1,
                      std::string& err);
    bool bf16_rows_tp2(const std::string& name, int64_t full_rows, int64_t K, const std::vector<int64_t>& sec_rows,
                       core::LoadPlan& reads, int file, Bf16& m0, Bf16& m1, std::string& err);
    bool bf16_ksplit_tp2(const std::string& name, int64_t rows, int64_t full_K, core::LoadPlan& reads, int file, Bf16& m0,
                         Bf16& m1, std::string& err);
    bool sdsa_tp2(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w0, SdsaWeights& w1, std::string& err);
    bool moe_tp2(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w0, MoeWeights& w1,
                 std::string& err);
    bool draft_vocab_tp2(std::string& err);
    bool upload_ksplit_tp2(std::string& err);

    Pack pack_;
    adapter::Bank bank_;
    Geometry local_geo_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    bool tp2_ = false;
    int dev1_ = -1;
    basalt::kernels::TpLink tp_link_ = basalt::kernels::TpLink::P2P;
    std::unique_ptr<TpWorker> tp_worker_;
    mutable TpLaunchGate tp_gate_;
    basalt::kernels::TpSync tp_dec_[2];
    basalt::kernels::TpSync tp_lat_[2];
    basalt::kernels::TpSync tp_mtp_[2];
    basalt::kernels::TpSync tp_pf_[2];
    std::vector<uint8_t> kshard_stage_;   // the K-split products' rows read whole, then split between the cards
    std::vector<KSplitJob> ksplit_jobs_;
    uint64_t head_file_off_ = 0;
    std::vector<BlockWeights> blocks_;
    MtpWeights mtp_w_;
    bool mtp_ = false;
    bool kv_host_vmm_ = false;
    int drafts_ = 0;
    std::vector<DevBuf> dev_;
    uint8_t* dense_arena_ = nullptr;
    uint64_t dense_arena_bytes_ = 0;
    uint64_t dense_at_ = 0;
    uint16_t* embd_host_ = nullptr;
    uint16_t* embd_dev_ = nullptr;
    Mx8 head_;
    Mx8 dhead_;
    int32_t* dmap_ = nullptr;
    uint8_t* head_screen_ = nullptr;   // the draft head's 2-bit copy (mx_screen)
    std::vector<uint8_t*> vproxy_;      // the main head's 2-bit verify proxy (mx_vhead)
    void* vhead_scr_ = nullptr;        // its scratch on one card
    spec::DraftCtx dctx_;              // the subset head's spare rows: after its dbase_ own
    int64_t dbase_ = 0;
    int32_t* dctx_ids_ = nullptr;      // the spare rows' tokens, staged for their gather
    int32_t* dctx_host_ = nullptr;     // page-locked: their copy's source
    uint8_t* dctx_row_host_ = nullptr; // tensor mode over the host link: the spare rows read from the file
    std::vector<int32_t> dvocab_init_ids_;   // tensor mode over the host link: the draft head's tokens for attach
    std::mutex dctx_mu_;
    const float *readout_ = nullptr, *output_norm_ = nullptr;
    uint64_t weight_bytes_ = 0;
    uint64_t adapter_dense_bytes_ = 0;
    KvFmt kv_ = KvFmt::Fp8;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    int reserve_mib_ = 0;
    std::vector<uint64_t> prompt_reserve_card_;
    std::vector<std::unique_ptr<core::ExpertTier>> tiers_;
    std::vector<std::unique_ptr<TierExperts>> experts_;
    bool prompt_peer_windows_ = false;
    uint64_t prompt_reserve_bytes_ = 0, tier_ram_room_ = 0, kv_host_bytes_ = 0;
    std::unique_ptr<TpExpertStore> tp_experts_;
    std::vector<float*> tier_rows_;
    mutable std::shared_ptr<kernels::cpu::ExpertPool> split_pool_;   // gpu-mode split: one CPU pool every card's tier joins
    int stage_experts_ = 0;
    uint64_t stage_slot_ = 0;
    mutable ImageEncoder vis_;
    int slots_ = 1, batch_rows_ = 0, verify_rows_ = kRows;
    cudaStream_t stream_ = nullptr, side_ = nullptr;
    cudaEvent_t fork_ev_ = nullptr, join_ev_ = nullptr;
    std::vector<std::unique_ptr<PromptPath>> prompts_;
    std::unique_ptr<TpPromptPath> tp_prompt_;
    std::unique_ptr<BatchScratch> batch_;
    mutable std::vector<std::unique_ptr<core::SharedKvPool>> kv_pools_;
    std::unique_ptr<SplitShared> split_shared_;
    TpRank1 tp_r1_;
    // ---- gpu-mode split: the cut, the cards' devices and the per-card index maps
    std::vector<int> cut_first_, devices_, moe_lo_, tier_n_, gdp_lo_, gdp_n_, sdsa_lo_, sdsa_n_;
    std::vector<uint64_t> split_need_;
    mutable std::vector<uint64_t> split_room_;
    mutable model::SplitSpec split_spec_;
    mutable SplitOptionalPlan split_optional_;
    mutable std::vector<uint64_t> split_required_free_;
    mutable std::vector<model::GpuCards::Card> split_cards_;
    mutable bool split_optional_ready_ = false;
    const model::LoadRequest* req_ = nullptr;
    bool split_same_ = false, split_mode_ = false;
    uint64_t batch_round_gen_ = 0;
    mutable std::mutex sessions_mu_;
    std::vector<Session*> sessions_;
};

/// A K/V format by the name --kv gives it.
constexpr const char* kv_name(KvFmt kv) { return kv == KvFmt::Fp8 ? "fp8" : "int8"; }
/// --draft-vocab FILE (empty: the shipped list; `none`: the whole head), set while the flags are read.
std::string& draft_vocab_file();
/// --diag-tensor-link p2p|host (empty: p2p when the cards reach each other), set while the flags are read.
std::string& tensor_link_mode();
/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(Mistral5Model& model, std::string& err);
/// The device bytes of a position's cells (every cache's, side by side) and of a slot's own state and graphs.
uint64_t cell_bytes(const Geometry& g, KvFmt kv, bool mtp);
uint64_t slot_bytes(const Geometry& g, bool mtp, int rows);
/// The tier's budget for shared scratch for `rows` batch rows (0: none). Count scores and attention separately
/// for placement; scratch_bytes and batch_init reuse the same storage for the two phases.
/// Without `need_lp` no row_logprobs scratch, without `need_draft_screen` / `need_draft_logits` no drafter head screen or
/// logits (a tensor-mode card that never reads them).
uint64_t batch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool need_lp = true,
                     bool need_draft_screen = true, bool need_draft_logits = true);

/// --gpu-mode tensor: a card's bytes of a session's fixed region (its DeltaProduct states and records, its window's final
/// states and picks, its drafter's own rows) for windows of `rows` rows.
uint64_t tp_slot_bytes(const Geometry& local, bool mtp, int rows);

/// The device bytes batch_init takes (the sessions' shared scratch) for `rows` batch rows.
uint64_t scratch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool mtp);

/// What the start sizes beside the experts' tier for a context: the slots, the rows of a batch window, the KV pool's cells
/// and budget, and `need`, the bytes the tier keeps free beside its copies (cells, the slots' state room, the shared scratch
/// and the kernel modules' room). One function sizes the start and its dry run.
struct Sizing {
    int slots = 1, batch_rows = 0, verify_rows = kRows;
    uint64_t cells = 0, pool = 0, need = 0, lendable = 0;
    uint64_t kv_per_token = 0, kv_host_bytes = 0;
    uint64_t slot = 0, prompt_room = 0;
    bool fill_prompt_room = false;   // copies beside the homes fill the idle prompt room
};
int verify_window_rows(const model::LoadRequest& req, int drafts);
Sizing size_start(const Geometry& g, KvFmt kv, bool mtp, int drafts, int64_t context, const model::LoadRequest& req,
                  const std::vector<ExpertLayer>& layers, uint64_t free_b);
/// The aligned bytes of one expert slot across `layers` (the largest blob).
uint64_t expert_slot(const std::vector<ExpertLayer>& layers);
/// The main card bytes each tier arrangement leaves free (core::ExpertTier::Reserve).
core::ExpertTier::Reserve tier_reserve(const Sizing& sizing);
/// Card bytes of the verify head's 2-bit copy and scratch on one card, 0 when the start skips them: the head's shape has no
/// such kernel, or beside them the `free` bytes the weights leave would not hold the reserve, the context and the fewest
/// expert slots the tier opens with (or the `expert_cache` the user gave).
uint64_t vhead_bytes(const Geometry& g, const std::vector<ExpertLayer>& experts, const Sizing& sizing,
                     int expert_cache, uint64_t free, uint64_t reserve);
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
/// The device bytes of one split card's batch row tables alone (no Work or staging).
uint64_t batch_card_table_bytes(const Geometry& g, int caches);
/// Card 0's main-only shared batch scratch: the solo window Work, the MTP chain scratch when `mtp`, the log probabilities'
/// scratch, and with batch rows the logits, the batched drafter scratch, draws and picks.
uint64_t batch_main_bytes(const Geometry& g, int rows, int64_t context, bool mtp);
/// Sum of 256-byte-aligned dense tensor bytes packed into the main card's single dense weight arena.
uint64_t dense_weight_bytes(const Pack& pack, bool mtp, std::string& missing);

}  // namespace basalt::models::mistral5
