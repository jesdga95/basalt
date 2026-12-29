// src/models/mistral5/model.hpp - a loaded Mistral 5 pack: the dense weights on the main card (MXFP8 products as released
// or rounded once from BF16, the router, the latent projections and the small products BF16), or split between two cards
// in --gpu-mode tensor, the token embedding in mapped host memory, the routed experts (MXFP4 as released) where
// core::ExpertTier (one card, peer) or TpExpertStore (tensor) places them.
#pragma once

#include "basalt/adapter/bank.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/spec/draft_ctx.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/tp_experts.hpp"
#include "models/mistral5/tp_worker.hpp"
#include "models/mistral5/vision.hpp"

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;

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
class Session;

class Mistral5Model final : public model::LoadedModel {
public:
    Mistral5Model();
    ~Mistral5Model() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    model::PeerHooks* peer() const override;

    const Pack& pack() const { return pack_; }
    int fd() const { return fd_; }   ///< the pack's descriptor, for positional reads through the file cache
    /// The adapters served beside the weights; null: none.
    const adapter::Bank* adapters() const { return pack_.geo.adapter_rank > 0 ? &bank_ : nullptr; }
    const Geometry& geo() const { return pack_.geo; }
    /// A card's share of the geometry: geo() on one card or peer; in --gpu-mode tensor the DeltaProduct heads, the attention
    /// heads and the MLP width halved.
    const Geometry& local_geo() const { return local_geo_; }
    bool tp2() const { return tp2_; }

    // `rank`: the card of a --gpu-mode tensor pair (0 the main card); one card and peer use rank 0 only.
    const std::vector<BlockWeights>& blocks(int rank = 0) const { return blocks_[rank]; }
    const MtpWeights* mtp(int rank = 0) const { return mtp_ ? &mtp_w_[rank] : nullptr; }
    const uint16_t* embedding() const { return embd_dev_; }
    const uint16_t* embedding_host() const { return embd_host_; }   ///< null when the table is in VRAM
    const Mx8& head(int rank = 0) const { return head_[rank]; }
    /// The MTP block's head: the rows of the draft vocabulary's tokens (draft_map: a row's token), else the whole head
    /// (draft_map null).
    const Mx8& draft_head(int rank = 0) const { return dmap_[rank] ? dhead_[rank] : head_[rank]; }
    const int32_t* draft_map(int rank = 0) const { return dmap_[rank]; }
    const uint8_t* head_screen(int rank = 0) const { return head_screen_[rank]; }
    /// The main head's 2-bit verify proxy (mx_vhead; null: none).
    const uint8_t* vproxy(int rank = 0) const { return vproxy_[rank]; }
    /// mx_vhead's scratch on one card, which the slots' windows share (the tensor pair's sessions hold their own).
    void* vhead_scratch() const { return vhead_scr_; }
    /// The draft head's context rows (a subset head): a request's prompt (`prompt`, may be null) and the target's pick
    /// (`pick`, -1 none) noted, the tokens the subset lacks given spare rows (their head rows, their 2-bit copy and their
    /// map entries rewritten on `stream`). Rows only ever hold a token's own row, so a slot's draft read alongside picks
    /// from rows that are some token's.
    void draft_ctx(const int32_t* prompt, int64_t n, int32_t pick, void* stream);
    const float* readout(int rank = 0) const { return readout_[rank]; }
    const float* output_norm(int rank = 0) const { return output_norm_[rank]; }
    KvFmt kv_fmt() const { return kv_; }
    bool kv_host_vmm() const { return kv_host_vmm_; }
    bool idx_sharded() const { return idx_sharded_; }
    uint64_t kv_host_bytes() const { return kv_host_bytes_; }   ///< every slot's cells in host memory at the full context
    int device(int rank = 0) const { return rank == 0 ? device_ : dev1_; }
    const model::LoadRequest& flags() const { return flags_; }
    int drafts() const { return drafts_; }   ///< the MTP's drafts after an anchor (0: no drafting)
    core::ExpertTier* tier() const { return tier_.get(); }
    TierExperts* experts() const { return experts_.get(); }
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
    /// The rows of a session's verification window (kSoloRows for a single slot drafting kMaxDrafts, else kRows).
    int verify_rows() const { return verify_rows_; }
    /// What every session shares: one stream (so a slot's work never runs beside another's on the shared buffers), the
    /// prompt path, the batch window's scratch and graphs. Made with the first session.
    cudaStream_t stream(int rank = 0) const { return stream_[rank]; }
    /// A window's routed experts run beside its mixer on side() (forked and joined with these events, one window at a time).
    cudaStream_t side(int rank = 0) const { return side_[rank]; }
    cudaEvent_t fork_ev(int rank = 0) const { return fork_ev_[rank]; }
    cudaEvent_t join_ev(int rank = 0) const { return join_ev_[rank]; }
    PromptPath& prompt() const { return *prompt_; }
    /// --gpu-mode tensor: the pair's prompt path (prompt() is not made).
    TpPromptPath& tp_prompt() const { return *tp_prompt_; }
    BatchScratch& batch(int rank = 0) const { return *batch_[rank]; }
    uint64_t batch_round_gen() const { return batch_round_gen_; }
    void bump_batch_round_gen() { ++batch_round_gen_; }
    bool shared_init(std::string& err);
    /// The sessions' KV pool: one conversation of the whole context's cells and every slot's state (continuous.md). In
    /// --gpu-mode tensor each card of the pair has its own, of the same cells.
    core::SharedKvPool& kv_pool(int rank = 0) const { return kv_pool_[rank]; }
    int reserve_mib() const { return reserve_mib_; }
    /// The RAM the expert tier could take when it was sized (core::ram_tier_room); 0 without a reading of the free RAM.
    uint64_t tier_ram_room() const { return tier_ram_room_; }
    // Unified memory can raise the initial floor above the configured VRAM reserve without a loan.
    bool vram_loan() const { return tier_->above_start_floor(); }
    /// Soft device-byte reserve KV growth tries to leave free for a prompt chunk: a full-width chunk's buffers and the
    /// staging of the experts off the card, less what the open prompt path already holds; 0 when the card holds only
    /// copies, which a prompt borrows instead. KV growth drops this down to free_floor() before refusing a conversation.
    uint64_t prompt_room() const;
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
    struct KSplitJob {
        uint64_t stage_off = 0;
        void* dst0 = nullptr;
        void* dst1 = nullptr;
        int64_t rows = 0;
        uint64_t row_bytes = 0;
    };

    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    bool mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m, std::string& err);
    bool bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m, std::string& err);
    bool ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err);
    bool sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err);
    bool moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err);
    void* device_buf(uint64_t bytes, int rank = 0);
    void* dense_buf(uint64_t bytes);
    bool pack_paired_downs(int rank, std::string& err);
    bool draft_vocab(std::string& err);
    bool open_tier(const model::LoadRequest& req, const Sizing& sizing, core::LoadPlan& reads, std::string& err);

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
    bool init_kv_pool_tp2(int64_t kv_floor, int64_t want, bool kv_host_vmm, uint64_t base_kv, uint64_t slot_fixed,
                          uint64_t non_kv0, uint64_t non_kv1, uint64_t reserve_b, uint64_t& need0, uint64_t& need1,
                          std::string& err);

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
    std::vector<BlockWeights> blocks_[2];
    MtpWeights mtp_w_[2];
    bool mtp_ = false;
    bool kv_host_vmm_ = false;
    bool idx_sharded_ = false;
    int drafts_ = 0;
    std::vector<void*> dev_[2];
    uint8_t* dense_arena_ = nullptr;
    uint64_t dense_arena_bytes_ = 0;
    uint64_t dense_at_ = 0;
    uint16_t* embd_host_ = nullptr;
    uint16_t* embd_dev_ = nullptr;
    Mx8 head_[2];
    Mx8 dhead_[2];
    int32_t* dmap_[2] = {};
    uint8_t* head_screen_[2] = {};       // the draft head's 2-bit copy (mx_screen)
    uint8_t* vproxy_[2] = {};            // the main head's 2-bit verify proxy (mx_vhead)
    void* vhead_scr_ = nullptr;          // its scratch on one card
    spec::DraftCtx dctx_;                // the subset head's spare rows: after its dbase_ own
    int64_t dbase_ = 0;
    int32_t* dctx_ids_[2] = {};          // the spare rows' tokens, staged for their gather
    int32_t* dctx_host_ = nullptr;       // page-locked: their copy's source
    uint8_t* dctx_row_host_ = nullptr;   // tensor mode over the host link: the spare rows read from the file
    std::vector<int32_t> dvocab_init_ids_;   // tensor mode over the host link: the draft head's tokens for attach
    std::mutex dctx_mu_;
    const float* readout_[2] = {};
    const float* output_norm_[2] = {};
    uint64_t weight_bytes_ = 0;
    KvFmt kv_ = KvFmt::Fp8;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    int reserve_mib_ = 0;
    bool prompt_peer_windows_ = false;
    uint64_t prompt_reserve_bytes_ = 0, tier_ram_room_ = 0, kv_host_bytes_ = 0;
    std::unique_ptr<core::ExpertTier> tier_;
    std::unique_ptr<TierExperts> experts_;
    std::unique_ptr<TpExpertStore> tp_experts_;
    float* tier_rows_ = nullptr;
    int stage_experts_ = 0;
    uint64_t stage_slot_ = 0;
    mutable ImageEncoder vis_;
    int slots_ = 1, batch_rows_ = 0, verify_rows_ = kRows;
    cudaStream_t stream_[2] = {}, side_[2] = {};
    cudaEvent_t fork_ev_[2] = {}, join_ev_[2] = {};
    std::unique_ptr<PromptPath> prompt_;
    std::unique_ptr<TpPromptPath> tp_prompt_;
    std::unique_ptr<BatchScratch> batch_[2];
    uint64_t batch_round_gen_ = 0;
    mutable core::SharedKvPool kv_pool_[2];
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

inline bool tp_idx_sharded_env() {
    const char* e = std::getenv("BASALT_TP_IDX_SHARD");
    return !(e && e[0] == '0');
}

/// One card's KV floor shape (--kv-pool full|N; core/kv_floor.hpp) for Mistral 5 (single-card or one rank of TP=2):
/// under --kv-resident host (`kv_host_vmm`), each conversation maps only its indexer keys in VRAM while the 16K 4-way
/// tail cache stays fixed per slot in `after`; otherwise it maps full K/V + indexer cells.
inline core::KvFloorShape kv_floor_shape(const std::string& label, const Geometry& g, KvFmt kv, bool mtp, int slots,
                                         int64_t context, bool kv_host_vmm, uint64_t slot_fixed, uint64_t after,
                                         uint64_t gran, bool idx_sharded = false) {
    const uint64_t full_row = cell_bytes(g, kv, mtp);
    const uint64_t idx_row = (uint64_t) (g.sdsa_layers() + (mtp ? 1 : 0)) * ((kIdxRowBytes + 15ull) & ~15ull);
    const uint64_t vram_row = kv_host_vmm ? idx_row : full_row;
    const bool shard = kv_host_vmm && idx_sharded;
    core::KvFloorShape s;
    s.label = label;
    s.after = after;
    s.plan.slots = std::max(1, slots);
    s.plan.context = context;
    s.plan.conv = [=](int64_t p) -> uint64_t {
        if (p <= 0) return 0;
        const uint64_t q = (uint64_t) std::min(p, context);
        const uint64_t n = shard ? (q + 1) >> 1 : q;
        return core::kv_pages(slot_fixed, gran) + core::kv_pages(n * vram_row, gran);
    };
    return s;
}

/// Host-VMM KV RAM bytes scaled for `--kv-pool N|full` (returns `default_bytes` when elastic).
inline uint64_t host_kv_pool_bytes(int64_t kv_floor, int slots, int64_t context, uint64_t host_row, uint64_t default_bytes) {
    if (kv_floor == 0 || host_row == 0 || slots < 1 || context < 1) return default_bytes;
    const int64_t cap = (int64_t) slots * context;
    const int64_t tot = kv_floor == core::kKvFloorFull ? cap : std::max(context, std::min(kv_floor, cap));
    return (uint64_t) tot * host_row;
}
/// The tier's budget for shared scratch for `rows` batch rows (0: none). Count scores and attention separately
/// for placement; scratch_bytes and batch_init reuse the same storage for the two phases.
/// Without `need_lp` no row_logprobs scratch, without `need_draft_screen` / `need_draft_logits` no drafter head screen or
/// logits (a tensor-mode card that never reads them), without `need_graph_reserve` no 256 MiB batch-graph reserve
/// (tensor-mode shares composition-agnostic graphs and already budgets 64 MiB/slot in `tp_slot_bytes`).
uint64_t batch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool need_lp = true,
                     bool need_draft_screen = true, bool need_draft_logits = true, bool need_logits = true,
                     bool need_graph_reserve = true);

/// --gpu-mode tensor: a card's bytes of a session's fixed region (its DeltaProduct states and records, its window's final
/// states and picks, its drafter's own rows) for windows of `rows` rows.
uint64_t tp_slot_bytes(const Geometry& local, bool mtp, int rows);

/// --gpu-mode tensor: KV sizing split between per-card VRAM indexer rows and shared host-VMM KV rows.
struct TpKvSizing {
    uint64_t vram_row = 0, host_bytes = 0, state_slack = 0, cells = 0;
};
TpKvSizing tp_kv_sizing(const Geometry& local_geo, KvFmt kv, bool mtp, int64_t want, bool kv_host_vmm,
                        bool idx_sharded = false);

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
/// Sum of 256-byte-aligned dense tensor bytes packed into the main card's single dense weight arena.
uint64_t dense_weight_bytes(const Pack& pack, bool mtp, std::string& missing);

}  // namespace basalt::models::mistral5
