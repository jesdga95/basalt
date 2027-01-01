// src/models/hy4flash/model.hpp - a loaded Hy4-flash pack: the dense tensors on the card that runs their layers, the token
// embedding in host memory, every routed expert in a RAM tier run by the CPU (its VRAM homes on the card of their layer), and
// the Engram table read from the file by row. gpu-mode split (model/split_hooks.hpp) divides the layers between two cards:
// card 0 runs the first layers, card 1 the rest with the output head and the drafter (cards(), card_of()).
#pragma once

#include "basalt/adapter/bank.hpp"
#include "basalt/models/hy4flash/kv_row.hpp"

#include "basalt/model/batch_rows.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/ram_table.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/models/hy4flash/kernels.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "models/hy4flash/dfly.hpp"   // DFLY HOOK
#include "models/hy4flash/pack.hpp"
#include "models/hy4flash/vision_encoder.hpp"   // [vision]

#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::hy4flash {

struct DevTensor {
    void* ptr = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    int device = 0;
    bool q8_planes = false;   ///< Q8_0 repacked to wgemm::q8_planes (int8 codes [n_out][n_in], fp16 scales [n_out][n_in/32])
    void* q8_planes_base = nullptr;            ///< shared packed allocation when paired (owned by the q8_planes_row0 == 0 slice)
    const uint16_t* q8_planes_scales = nullptr;///< slice's fp16 scale plane inside q8_planes_base (null when standalone)
    int q8_planes_row0 = 0;                    ///< row offset inside q8_planes_base
    int q8_planes_total = 0;                   ///< total rows in q8_planes_base (0 when standalone)
    std::vector<uint64_t> shape;
};

/// The most second cards whose expert tiers a start uses (gpu-mode peer takes no more cards than the main card and these).
constexpr int kMaxSecondCards = 3;
/// What a card's KV pool leaves beside the reserve: the kernel modules and graphs still to load (512 MiB) and a prompt
/// chunk's buffers (1 GiB).
constexpr uint64_t kPoolKeep = (512ull << 20) + (1ull << 30);
constexpr int kBatchRows = 64;  // the widest batch window: the slots' windows side by side, one slot's at least a row
/// Rows of the batch windows of `sessions` sessions (model::batch_window_rows).
constexpr int window_rows(int sessions) { return model::batch_window_rows(sessions, kMaxWindow, kBatchRows); }
constexpr int kMaxChunk = 32768;   // rows a prompt chunk may carry (the residual streams and the experts' pairs)
constexpr int64_t kDefaultContext = 8192;
constexpr uint64_t kExpertLendSegment = 256ull << 20;

/// The device bytes `name` takes as it loads (the tensor loop's own roundings: the Q8_0 head, the BF16 routers).
uint64_t tensor_dev_bytes(const std::string& name, const TensorRef& t);

class Hy4Model final : public model::LoadedModel, private model::SplitHooks {
public:
    Hy4Model();
    ~Hy4Model() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    /// The second cards are the expert tier's (model/peer_hooks.hpp).
    model::PeerHooks* peer() const override;
    /// What each card holds of a split, for the start line (model/multi_gpu.hpp gpu_parts_line).
    std::string gpu_report(int card) const override;

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    /// Device tensor `blk.<layer>.<suffix>` or a global name; null when absent.
    const DevTensor* tensor(const std::string& name) const;
    const DevTensor* tensor(int layer, const char* suffix) const { return tensor("blk." + std::to_string(layer) + "." + suffix); }
    /// One token-embedding row, dequantised into `out` (n_embd floats).
    bool embedding_row(int32_t token, float* out) const;
    ngram::PleReader& engram_reader() const { return *engram_; }
    const char* ple_io() const { return engram_ ? (engram_ram_.data() ? "ram" : "direct") : ""; }
    /// The tier's descriptor: the MoE layers only (the tier's layer 0 is the first of them), over the 1536-wide latent.
    /// With a layer split, card `card`'s own part of them: its MoE layers, whose first global layer tier_lo() names.
    core::ExpertTierSpec tier_spec(int card = 0) const;
    /// The dry run of a start (memory_plan.hpp).
    static void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);
    /// Checks the offloaded drafter card's room and returns its per-slot runner sizes (--drafter-gpu).
    bool prepare_drafter_offload(const model::LoadRequest& req, const Geometry& g, int drafter_dev, uint64_t head_bytes,
                                 DflyRunnerSizes& sizes, std::string& err);
    /// A session's sizes from the pack and the flags: a sparse layer's latent row (--kv format) and pooled key a
    /// position, a window layer's ring, the indexer's rows of the last positions.
    uint64_t cache_row_bytes() const;
    uint64_t pool_key_bytes() const { return (uint64_t) pack_.geo.idx_dim * 2 / (uint64_t) pack_.geo.idx_pool; }
    uint64_t ring_bytes() const;
    uint64_t raw_bytes() const;
    /// The device bytes of a session's slot state on card `card`, a fixed region of its KV pool: the card's window layers'
    /// rings, its sparse layers' indexer rows and, on the head card, the logits and their logprobs' scratch.
    uint64_t slot_fixed_bytes(int card) const;
    /// The device memory a session past the first allocates on card `card` beside its pool pages (Session::init_card's own
    /// buffers; the forward scratch is the first session's), which the start takes out of the card's pool budget for each
    /// such slot and --gpu-plan counts the same way.
    uint64_t slot_buffer_bytes(int card) const;
    /// The KV floor (--kv-pool full|N) on card `card` (core::KvFloorShape) from the pack and the flags alone, the one the
    /// start holds and --gpu-plan lays out: a conversation maps a session's slot state and its sparse layers' latent rows
    /// and pooled keys; the expert tier, opened after it, keeps its least placement.
    core::KvFloorShape kv_floor_shape(int card) const;
    /// The global layer index card `card`'s tier layer 0 covers (g_.n_dense with one card).
    int tier_lo(int card = 0) const { return tier_lo_[(size_t) card]; }
    /// The MoE layer count of card `card`'s tier (every MoE layer with one card).
    int tier_layers(int card = 0) const { return tier_n_[(size_t) card]; }
    /// Bytes between two staged experts of the prompt path: the largest blob rounded to every matrix type's block size, as MMQ
    /// steps from expert to expert in whole blocks (the main card's launches and the second card's share alike).
    size_t expert_stride() const;
    /// The start's reads while it plans (null after): what the first session's tier queues into.
    core::LoadPlan* planning() const { return planning_; }
    /// The expert tier and the pinned rows it shares with a second card: one per model card of a layer split, whatever the sessions.
    struct SharedTier {
        std::shared_ptr<core::ExpertTier> tier;
        float* h_x = nullptr;
        float* h_rows = nullptr;
    };
    SharedTier& shared_tier(int card = 0) const { return shared_tier_[(size_t) card]; }
    /// What every session's batch windows share (model/batch_driver.hpp).
    model::BatchShared& batch_shared() const { return batch_; }
    /// The forward scratch every session shares (session_bufs.hpp's Scratch, allocated by the first session): row buffers, expert
    /// staging and workspaces. Sessions hold only their conversation's state. One per card of a layer split.
    std::shared_ptr<void>& forward_scratch(int card = 0) const { return scratch_[(size_t) card]; }
    const model::LoadRequest& flags() const { return flags_; }
    const std::string& path() const { return path_; }
    /// The pack, opened read-only through the file cache.
    int fd() const { return fd_; }
    /// What --vram-reserve-mib comes to here (the default spare follows the card count; a split's cut is known only later).
    program::VramReserve vram_reserve() const;
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    /// Rows of the sessions' batch windows (model::batch_window_rows): every session's window side by side, at most kBatchRows.
    int batch_rows() const { return window_rows(sessions()); }
    /// Card `card`'s KV pool (continuous.md): every session backs its latent caches, pooled keys and its slot state there
    /// as its conversation grows; the expert tier gives its copies way to them.
    core::SharedKvPool& kv_pool(int card) const { return kv_pool_[(size_t) card]; }
    /// The device bytes a slot's drafter takes beside its pooled state (measured as the first one is made; 0 before).
    uint64_t& drafter_bytes() const { return drafter_bytes_; }
    /// The sessions whose own decode windows hold captured graphs (a session's graphs read its caches): the most recent few
    /// keep them, an older one's go when another session captures.
    std::vector<void*>& solo_graph_owners() const { return solo_owners_; }
    int device() const { return device_; }
    /// The cards the run splits its layers over: 1, or 2 with gpu-mode split.
    int cards() const { return cut_ > 0 ? 2 : 1; }
    /// The card that runs layer `l` and owns its caches (0 with one card).
    int card_of(int l) const { return cut_ > 0 && l >= cut_ ? 1 : 0; }
    /// The CUDA device card `card` runs on (the main device with one card, and with --diag-gpu-same for both).
    int card_device(int card) const { return card == 0 || second_ < 0 ? device_ : second_; }
    /// The layer card 1's part starts at (0: no split).
    int split_at() const { return cut_; }
    /// The card that runs the output head, the logits, the sampling and the drafter: the second one with a split.
    int head_card() const { return cut_ > 0 ? 1 : 0; }
    /// Sparse latent row format, shared by the target and drafter.
    KvRow cache_format() const { return kv_row_; }
    /// --kv-resident host: back the sparse layers' latent KV rows with host NUMA VMM (pooled indexer keys and SWA rings stay in VRAM).
    bool kv_host_vmm() const { return kv_host_vmm_; }
    /// Host-VMM bytes of the sparse layers' latent KV rows at `ctx_` (card < 0: all cards; else layers on `card`).
    uint64_t kv_host_bytes_for(int card = -1) const;
    /// --kv f32 (diagnostic): every latent row as fp32, the reference's own precision.
    bool cache_f32() const { return kv_row_ == KvRow::F32; }
    /// --diag-rows: the rows of one forward call of a prompt (0: the largest the session takes).
    int diag_rows() const { return diag_rows_; }
    /// DFLY HOOK: the drafter's weights (null: none in the pack, or no drafting) and the verify window --spec asked for.
    const DflyWeights* dfly() const { return dfly_.get(); }
    /// The CUDA device the drafter runs on (the head card unless --drafter-gpu named another; -1 without a drafter).
    int drafter_device() const { return dfly_ ? dfly_->device() : -1; }
    /// True when the drafter's weights and scratch live on another card (--drafter-gpu).
    bool drafter_offloaded() const { return dfly_ && dfly_->device() != card_device(head_card()); }
    /// Frees one per-slot scratch reservation on the offloaded drafter's card before a slot makes its runner (no-op
    /// without a reserve).
    void take_drafter_offload_reserve();
    int spec() const { return spec_; }
    const std::string& diag_dump() const { return diag_dump_; }
    /// [vision] The image encoder: staged with --vision, else it refuses pictures. One per model; ENC runs between requests.
    ImageEncoder& encoder() const { return vis_; }
    /// Any layer's routed experts in the EXL3 or STQ-PAIR1 families (experts.layout v6-v8 types 160+/192+): the decode
    /// takes FP32 activation rows and the prompt path dequantizes to FP16 instead of reading the blobs with MMQ.
    bool has_stq_layers() const { return stq_pack_; }
    /// Every present layer's routed experts in the EXL3 or STQ-PAIR1 families: the prompt's uniform expert staging
    /// (the ring, the PeerShare) steps aside only when all of a card's layers are STQ -- a mixed pack still stages
    /// its plain layers through them.
    bool all_stq_layers() const;
    /// Loaded runtime adapters (null when none were given at start).
    const adapter::Bank* adapters() const { return pack_.geo.adapter_rank > 0 ? &bank_ : nullptr; }
    adapter::Places places() const;
    /// True when at least one STQ expert uses PAIR1 on a 128-aligned (n_latent, n_ff_exp) geometry.
    bool has_stq_pair1() const;
    /// True when every STQ/EXL3 expert across the pack uses PAIR1 on a 128-aligned geometry (no FP16 dequant needed).
    bool all_stq_pair1() const;

private:
    friend struct Synthetic;
    // ---- gpu-mode split: the layer split's hooks (model/split_hooks.hpp)
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override;

    Pack pack_;
    adapter::Bank bank_;
    model::ModelDesc desc_;
    std::map<std::string, DevTensor> dev_;
    core::LoadPlan* planning_ = nullptr;
    mutable std::array<SharedTier, 2> shared_tier_;
    mutable std::shared_ptr<kernels::cpu::ExpertPool> split_pool_;   // gpu-mode split: one CPU pool both cards' tiers join
    mutable model::BatchShared batch_;
    mutable std::array<std::shared_ptr<void>, 2> scratch_;
    mutable std::array<core::SharedKvPool, 2> kv_pool_;
    mutable uint64_t drafter_bytes_ = 0;
    mutable std::vector<void*> drafter_offload_reserve_;  ///< per-slot runner scratch held on the drafter's card until a slot takes it
    mutable std::vector<void*> solo_owners_;
    model::GpuCards gpus_;                    ///< the cards the load received
    model::LoadRequest flags_;
    std::string path_;
    std::vector<uint8_t> embd_;
    uint32_t embd_type_ = 0;
    std::string diag_dump_;
    core::RamTable engram_ram_;   // --ple-io ram: the table whole in memory, which the reader below reads
    std::unique_ptr<ngram::PleReader> engram_;
    int device_ = 0, fd_ = -1;
    int vision_device_ = -1;               ///< the image encoder's CUDA device (--vision-gpu or the main card)
    int cut_ = 0, second_ = -1;               ///< the split: card 1's first layer and its CUDA device (-1: no split)
    std::array<int, 2> tier_lo_ {0, 0};       ///< the first global layer each card's tier covers
    std::array<int, 2> tier_n_ {0, 0};        ///< the MoE layers each card's tier holds
    std::vector<uint64_t> split_need_;        ///< the split's bytes on each card, as the cut counted them (re-counted when split_place moves the cut)
    mutable std::vector<uint64_t> split_room_;   ///< what each card had for the model at the cut
    mutable model::SplitSpec split_spec_;     ///< the spec split_spec built, kept so a moved cut can re-count both cards' bytes
    const model::LoadRequest* req_ = nullptr; ///< what split_spec reads while plan runs
    KvRow kv_row_ = KvRow::Fp16;
    bool kv_host_vmm_ = false;                ///< --kv-resident host: latent KV rows in host NUMA VMM
    bool stq_pack_ = false;                   ///< plan(): some layer's routed experts are EXL3 or STQ-PAIR1
    int diag_rows_ = 0;
    mutable ImageEncoder vis_;   // [vision]
    std::unique_ptr<DflyWeights> dfly_;   // DFLY HOOK
    int spec_ = 0;
    int64_t ctx_ = kDefaultContext;
};

/// A session over `model`; null with `err` set. Its caches and slot state are reserved address ranges, backed from the card's
/// KV pool as its conversation grows (kv_back).
std::unique_ptr<model::ModelSession> make_session(Hy4Model& model, std::string& err);

}  // namespace basalt::models::hy4flash
