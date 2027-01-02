// src/models/museglimmer/model.hpp - a loaded Muse Glimmer pack: the weights as the release stores them
// (NVFP4 planes: the attention's stacked [q; gate; k; v] and output projections, the MLP, the token embedding and the
// head), the norms as fp32 factors made from their BF16 weights at load. An 8-bit pack holds the same matrices as MXFP8
// blocks (Pack::mx8), the MLP's gate and up stacked.
#pragma once

#include "basalt/adapter/bank.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/kernels/stq_dense.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/split.hpp"
#include "models/museglimmer/tensor.hpp"
#include "models/museglimmer/vision/encoder.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;

constexpr int64_t kDefaultContext = 8192;
constexpr int kCheckpointGrid = 2048;
/// An interval that cuts a full chunk in half keeps the smaller grid throughout the read.
constexpr int prompt_grid(int64_t interval, int chunk) {
    return chunk > kCheckpointGrid && interval % chunk ? kCheckpointGrid : chunk;
}

/// Ending a piece in the grid's first window runs those rows through decode. Stop at the previous
/// grid boundary instead so a new checkpoint does not change their prompt arithmetic.
constexpr int64_t prompt_turn_cut(int64_t pos, int grid) {
    const int64_t tail = pos % grid;
    return tail <= kRows ? pos - tail : pos;
}

/// A lone DFlash session can check a greedy lookup proposal in more target rows than its neural block has: a full batch
/// on an NVFP4 pack or a two-card STQ split, two blocks on a one-card STQ pack, whose products and decode scratch grow
/// with the rows. The neural block and the attention scratch keep their own widths.
constexpr int kLookupRows = kBatchRows;
inline int verify_rows(const Pack& pack, const model::LoadRequest& req, bool split) {
    if (split && (req.gpus.cards.size() != 2 || req.gpus.diag_same || req.gpus.cards[0].device == req.gpus.cards[1].device))
        return kRows;
    const bool lone = req.sessions <= 1 && req.draft && req.spec == kRows && pack.geo.draft.block == kRows;
    if (!lone || pack.mx8) return kRows;   // an 8-bit pack keeps the block width
    if (pack.stq_trunk() && !split) return 2 * kRows;
    return kLookupRows;
}

/// The next neural block already needs its pages. Before reserving them, take the widest proposal within
/// that same budget on every card. Zero leaves the full lookup available.
template <class Pools>
int lookup_limit(const Pools& pools, int64_t pos) {
    int limit = 0;
    for (const auto& kv : pools) {
        const uint64_t wide = kv.growth(pos + kLookupRows);
        if (!wide) continue;
        const uint64_t budget = kv.growth(pos + kRows);
        if (wide <= budget) continue;
        if (kv.growth(pos + 2 * kRows) > budget) return kRows;
        limit = 2 * kRows;
    }
    return limit;
}

/// The layers whose residual outputs the DFlash 2 drafter reads (its target_layer_ids), tap j after layer kTapLayers[j].
constexpr int kTaps = 5;
constexpr int kTapLayers[kTaps] = {1, 13, 25, 37, 49};
/// Whether a tap follows layer `l`.
constexpr bool tap_after(int l) {
    for (int j = 0; j < kTaps; ++j)
        if (kTapLayers[j] == l) return true;
    return false;
}

// Copying a full prefix does not pay for a short reply. Scale the minimum reply budget
// by the fraction still missing. A warm mirror can catch up a narrow window even at the tail.
inline bool share_head_window(int rows, int64_t pos, int64_t mirrored, int64_t remaining) {
    if (rows < 2 || rows > kRows || pos < (rows <= 4 ? 262144 : 65536)) return false;
    const int64_t missing = pos - mirrored;   // mirrored was clipped to the first write
    constexpr int64_t cold = 512;
    if (missing <= kRows || remaining >= cold) return true;
    return remaining > 0 && missing * cold <= pos * remaining;
}

/// Whether a split session and pack allow sharing a global attention group across the two cards (PeerHeads::init):
/// single-session INT8 KV in VRAM on an NVFP4 trunk (with or without an STQ drafter) over two distinct cards.
inline bool peer_heads_eligible(const Pack& pack, const CardCut& cut, int sessions, bool kv_host_vmm, KvType kv) {
    return sessions == 1 && !kv_host_vmm && kv == KvType::I8 && !pack.stq_trunk() && !pack.mx8 &&
           cut.cards() == 2 && cut.device_of(0) != cut.device_of(1);
}

// Only the main card projects the taps. The second card can hold the last tap in its activation buffer and
// the others in its unused projection matrix, kCheckpointGrid rows of each (prompt_grid below). STQ and MXFP8 use the
// second sum buffer for layer inputs, so only their plain reads overlap.
inline bool split_ahead(const Pack& pack, const CardCut& cut, bool draft) {
    if (pack.geo.tensor || pack.mx8 || cut.cards() != 2 || cut.device_of(0) == cut.device_of(1)) return false;
    if (pack.stq_trunk()) return !draft;
    if (!draft) return true;
    if (!pack.drafter_blas) return false;   // pure STQ drafter skips wb_
    int taps = 0;
    for (int l : kTapLayers) taps += l >= cut.begin(1);
    return (taps - 1) * kCheckpointGrid <= pack.geo.n_embd;
}

/// The grid a model's prompt chunks end on. Two cards that overlap their chunks take the shorter one: at a read's two ends one
/// card waits for the other, half as long with chunks half as long, and more of a chunk's taps fit on the second card.
inline int prompt_grid(const Pack& pack, const CardCut& cut, int64_t interval) {
    return split_ahead(pack, cut, false) ? kCheckpointGrid : prompt_grid(interval, pack.geo.chunk);
}

/// A text piece is a decode window only within the first kRows of one prompt chunk.
inline bool prompt_fits_window(const Pack& pack, const CardCut& cut, int64_t interval, int64_t at, int64_t rows) {
    const int grid = prompt_grid(pack, cut, interval);
    return at >= 0 && rows > 0 && rows <= kRows - at % grid;
}

/// An NVFP4 matrix [rows][K] in planes (kernels/nvfp4_planes.hpp) and its device FP32 tensor scale; in an 8-bit pack an
/// MXFP8 matrix (type 46 blocks, a row's K / 128 blocks of 132 bytes) with no tensor scale.
struct Mat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    int64_t rows = 0, K = 0;
};

struct LayerWeights {
    LayerShape sh;
    RopeTab rope;                         ///< the layer kind's rotary tables (a global layer's rotate nothing)
    /// the norms' factors: 1 + w of the release's centered BF16 weights, in fp32 (on a split attn_norm sits on the card
    /// of the layer before, whose ffn_end applies it)
    const float *attn_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
    Mat qgkv, o, gate, up, down;          ///< qgkv: rows q [n_head hd], gate [n_head hd], k [n_kv hd], v [n_kv hd]
    Mat gate_up;                          ///< an 8-bit pack's MLP input matrices as one: gate's n_ff rows, then up's
    Mat o_half[2];                        ///< [tensor] o for card 0's heads and for card 1's, both on this card (o is its own)
    StqMat stq_qgkv, stq_o, stq_gate, stq_up, stq_down;   ///< non-null blob when that projection is STQ_PAIR1
    /// the release's static activation scales of the MLP (device fp32 scalars), for the prompt path's W4A4 MLP: gate's
    /// (the release gives up the same one) and down's
    const float *in_gate_up = nullptr, *in_down = nullptr;
};

// The dense STQ-Trellis kernels are a shared library (basalt::kernels); these declarations keep the model's
// call sites unqualified.
using basalt::kernels::StqDenseMat;
using basalt::kernels::StqDecodeScratch;
using basalt::kernels::StqPromptScratch;
using basalt::kernels::stq_decode_scratch_bytes;
using basalt::kernels::stq_decode_scratch_init;
using basalt::kernels::stq_dense_gemm;
using basalt::kernels::stq_dense_gemm_prepped;
using basalt::kernels::stq_dense_mlp;
using basalt::kernels::stq_dense_prepare_device;
using basalt::kernels::stq_dense_swiglu;
using basalt::kernels::stq_prompt_gemm;
using basalt::kernels::stq_prompt_norm_mlp;
using basalt::kernels::stq_prompt_scratch_bytes;
using basalt::kernels::stq_prompt_scratch_init;
using basalt::kernels::stq_rms_norm_f32;

inline StqDenseMat dense_of(const StqMat& m) {
    return {m.trellis(), m.suh(), m.svh(), m.rows, m.K, m.rate_n, m.window};
}

/// One device slab holds a layer's projections at 4 KiB offsets, avoiding per-matrix 2 MiB rounding.
/// MXFP8 stacks gate and up at off_gate, so off_up equals off_down.
struct LayerSlab {
    uint64_t off_qgkv = 0, off_o = 0, off_gate = 0, off_up = 0, off_down = 0, slab_bytes = 0;
};

/// Whether layer `l`'s projections can be packed into one device slab, and its layout.
bool make_layer_slab(const Pack& pack, int l, LayerSlab& out);
/// One device slab holds the NVFP4 and STQ_PAIR1 drafter projections at 4 KiB offsets, avoiding per-matrix 2 MiB
/// rounding. Not the MLPs' of a tensor pair, whose halves each card loads on its own (draft_mlp_shared).
struct DraftSlab {
    std::map<std::string, uint64_t> offsets;
    uint64_t slab_bytes = 0;
};
/// Whether the pack holds drafter projections that can be packed into one device slab, and its layout.
bool make_draft_slab(const Pack& pack, DraftSlab& out);
/// Whether a layer's gate, up and down are not all STQ or all NVFP4: an adapted MLP runs them as one format's products.
bool mlp_formats_mixed(const Pack& pack);
/// Each layer's device weight bytes after slab packing, shared by single-card planning and split accounting.
std::vector<uint64_t> packed_layer_weight_bytes(const Pack& pack);
/// Total device weight bytes for a single-card load before any host embedding mapping.
uint64_t packed_card_weight_bytes(const Pack& pack, const model::LoadRequest& req, int64_t want);

/// Shared single-card weight and embedding placement decision for both dry planning and live loading.
struct SingleCardPlacement {
    uint64_t gpu_weights = 0;       ///< packed weights placed on the card
    uint64_t host_embedding = 0;    ///< mapped pinned host bytes for token_embd (0 when on card)
    uint64_t host_draft_selectors = 0; ///< mapped pinned host bytes for dflash.selector.{pred,succ} (0 when on card)
    uint64_t workspace = 0;         ///< shared_bytes(...)
    uint64_t reserve = 0;           ///< VRAM reserve + vision_room(...)
    uint64_t conv = 0;              ///< kSessionOwn + conv_bytes(...)
    bool map_embd_host = false;     ///< true when token_embd is placed in mapped pinned host RAM
    bool map_draft_selectors_host = false; ///< true when dflash.selector.{pred,succ} are placed in mapped pinned host RAM

    /// Move only the table, charging its stored bytes to RAM and releasing its rounded device allocation.
    void try_map_embedding(const TensorRef& table, std::optional<uint64_t> host_pinnable);
    /// Move both DFlash selector tables to mapped pinned host RAM when still tight after attempting token_embd.
    void try_map_draft_selectors(const Pack& pack, std::optional<uint64_t> host_pinnable);
};

// Only fixed device KV lacks a later fallback. Auto can shrink the chunk and host KV can
// reduce staging, so their initial estimate cannot justify slower mapped selector reads.
inline bool allow_selector_offload(const model::LoadRequest& req) {
    return req.draft && !req.kv_host_vmm && !req.kv_host_vmm_auto;
}

/// Pure single-card embedding placement decision from precomputed byte budgets (no CUDA calls; CPU-testable).
/// `host_pinnable`: known page-locked host RAM budget in bytes, or nullopt when unknown.
SingleCardPlacement decide_single_card_placement(const Pack& pack, uint64_t packed_weights, uint64_t workspace,
                                                 uint64_t reserve, uint64_t conv, uint64_t free_vram,
                                                 bool vram_known, std::optional<uint64_t> host_pinnable,
                                                 bool draft = true);

/// The other weights are in place. Would moving just token_embd to host recover a conversation that no longer fits?
bool embedding_spill_fits(uint64_t table_bytes, uint64_t one_conv, uint64_t free_vram, bool has_scale);

SingleCardPlacement plan_single_card_placement(const Pack& pack, const model::LoadRequest& req, int64_t want, KvType kv,
                                               uint64_t free_vram, bool vram_known, std::optional<uint64_t> host_pinnable,
                                               uint64_t adapter_bytes = 0);

/// plan_single_card_placement for `--kv-resident auto`: every cell in VRAM, less what the check after it counts past that.
SingleCardPlacement plan_auto_placement(const Pack& pack, const model::LoadRequest& req, int64_t want, KvType kv, uint64_t free_vram,
                                        bool vram_known, std::optional<uint64_t> host_pinnable, uint64_t adapter_bytes);
/// One conversation's device caches and fixed region at `context` positions.
uint64_t conv_bytes(const Geometry& g, int64_t context, KvType kv, bool drafter, int rows, bool kv_host_vmm = false);
/// Whether an optional second staging buffer (counted in `need`) leaves room for the rest of the requested KV pool.
bool staging_fits(uint64_t need, uint64_t free_b, const core::KvFloorPlan& plan, int64_t floor);
int global_layers(const Geometry& g);
/// Whether the prompt path's staging planes hold two decode staging slots at `context` positions.
bool prompt_aliases_two(const Geometry& g, int64_t context, KvType kv);

/// The tensor table cached in MemoryAsk::reads across the dry run's context and KV choices.
struct PackRead {
    Pack pack;
    std::string err;
    bool ok = false;
};

/// The dry run of a start (memory_plan.hpp), from the pack's tensor table.
KvType kv_type_of(const std::string& kv);
const char* no_adapters(const Pack& pack, const model::LoadRequest& req);
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

/// Room for allocations after auto placement, when attach can no longer spill. A lone device session is covered by
/// shared_bytes' uncounted slack. With several slots the measured cost can exceed that estimate (134 MiB over on a 5090).
/// The spilling path keeps this allowance for its KV floor check as well.
inline constexpr uint64_t kAutoUncounted = 192ull << 20;
/// What `auto` keeps free past device_kv_fits' sum when token_embd stays on the card: page rounding and an image encoder's
/// modules past their estimate. Without it a start at the edge keeps the table and then cannot attach its KV.
inline constexpr uint64_t kAutoTableSlack = 80ull << 20;
/// Estimated single-card cost before the load measures free VRAM again after placing weights.
inline constexpr uint64_t kRuntimeBytes = 128ull << 20;
/// Explicit host KV uses a larger allowance. The load still checks the actual remaining memory.
inline constexpr uint64_t kRuntimeKvHostBytes = 384ull << 20;

/// Whether `--kv-resident auto` keeps every global layer in VRAM on one card: what `--kv-resident 0` starts with fits
/// `free_b`, the card's free bytes beside its weights (no CUDA calls; CPU-testable). As there, several slots share the
/// pool: one conversation of the whole context must fit (its window graphs counted), and the KV floor asked for.
/// `dev`: the floor shape with every cell in VRAM; `workspace`, `reserve`, `conv`: SingleCardPlacement's for that layout.
bool device_kv_fits(const core::KvFloorShape& dev, int64_t kv_floor, uint64_t workspace, uint64_t reserve, uint64_t conv,
                    uint64_t free_b);

/// Pick the largest prompt chunk that keeps all global layers in VRAM. If all spill, use the fastest chunk.
/// `spare` excludes the image encoder's room. `free_b` is free VRAM beside the weights.
int auto_chunk(const Pack& pack, const model::LoadRequest& req, int64_t want, KvType kv, uint64_t gran, int rows, uint64_t spare,
               uint64_t free_b);

/// Holds the KV floor (--kv-pool) beside one conversation of `one_conv` bytes, then selects how many global layers stay in
/// VRAM once `--kv-resident auto` spills (device_kv_fits is false), with the exact `kv_floor_shape` helper, and recomputes
/// `floor_shape`/`floor_shapes`/`floor_extra` for the chosen mixed layout. `err`: why the start refuses, for plan() and for
/// --gpu-plan alike; empty: it does not. `spare`: least_spare, part of `one_conv`.
int assign_host_vmm_layers(const Pack& pack, int64_t want, KvType kv, bool has_drafter, int verify_rows,
                           uint64_t gran, int n_sess, uint64_t free_b, uint64_t one_conv, uint64_t spare, int64_t kv_floor,
                           bool kv_host_vmm, bool kv_host_vmm_auto, std::vector<uint8_t>& host_vmm_layer,
                           core::KvFloorShape& floor_shape, std::vector<core::KvFloorShape>& floor_shapes,
                           uint64_t& floor_extra, std::string& err);

class PromptPath;
struct DraftWeights;

class MuseGlimmerModel final : public model::LoadedModel, public model::SplitHooks {
public:
    MuseGlimmerModel();
    ~MuseGlimmerModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    std::string gpu_report(int card) const override {
        return card < 0 ? std::string() : tensor_ ? tensor_report(card) : split_report((size_t) card);
    }

    const Pack& pack() const { return pack_; }
    /// The adapters served beside the weights; null: none.
    const adapter::Bank* adapters() const { return pack_.geo.adapter_rank > 0 ? &bank_ : nullptr; }
    const float* ones() const { return ones_; }               ///< [n_embd], with an adapter on the embedding: its norm has no weight
    const Geometry& geo() const { return pack_.geo; }
    const LayerWeights& layer(int l, int rank = 0) const { return rank == 0 ? layers_[(size_t) l] : tensor_layers_[(size_t) l]; }
    const Mat& embedding() const { return embd_; }            ///< [vocab_rows][n_embd], NVFP4 or MXFP8 (Pack::mx8)
    const Mat& head() const { return head_; }                 ///< [vocab_rows][n_embd], the same
    const Mat& draft_head1() const { return draft_head1_; }   ///< [tensor] card 1's rows of the drafts' head (tensor.hpp), else empty
    const float* output_norm() const { return output_norm_; }
    KvType kv_type() const { return kv_; }
    bool kv_host_vmm() const { return kv_host_vmm_; }
    bool layer_host_vmm(int l) const {
        return kv_host_vmm_ && l >= 0 && (size_t) l < host_vmm_layer_.size() && host_vmm_layer_[(size_t) l];
    }
    int host_vmm_layers() const;
    int kv_stage_slots() const { return kv_stage_slots_; }
    bool kv_alias_prompt() const { return kv_alias_prompt_; }
    /// The format layer `l`'s cells take (kernels.hpp layer_kv: --kv nvfp4 keeps the window layers fp16).
    KvType layer_kv_type(int l) const { return layer_kv(kv_, pack_.geo.swa[(size_t) l]); }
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
    uint64_t weight_bytes() const { return weight_bytes_; }             ///< the card's weight bytes (the load log's figure)
    uint64_t host_embedding_bytes() const { return host_embedding_bytes_; } ///< mapped pinned host bytes for token_embd (0 on card)
    uint64_t host_selector_bytes() const { return host_selector_bytes_; }
    int verify_rows() const { return cut_.split() ? split_rows_ : museglimmer::verify_rows(pack_, flags_, false); }
    int window_rows() const { return std::max(verify_rows(), museglimmer::window_rows(sessions())); }
    /// [split] Where the layers run (split.hpp): one card unless gpu-mode split.
    const CardCut& cut() const { return cut_; }
    bool tensor() const { return tensor_; }
    bool multi_card() const { return cut_.split() || tensor_; }
    int cards() const { return tensor_ ? kTensorCards : cut_.cards(); }
    int card_of(int l) const { return cut_.card_of(l); }
    int device_of(int card) const { return tensor_ ? tensor_devs_[(size_t) card] : cut_.device_of(card); }
    /// Card `card`'s KV pool: the cells of its layers (and on the main card the sessions' fixed regions).
    core::SharedKvPool& kv_pool(int card = 0) { return *pools_[(size_t) card]; }
    const core::SharedKvPool& kv_pool(int card = 0) const { return *pools_[(size_t) card]; }
    /// New pool pages of card `card` are cleared here (the greatest priority).
    cudaStream_t clear_stream(int card = 0) const { return clear_streams_[(size_t) card]; }
    /// What a running session takes from the pool at least (set by each session made).
    void set_least(uint64_t bytes) { least_ = bytes; }
    /// [vision] The image encoder (staged with --vision, else empty) and the card's spare its region's room is lent beside.
    vision::ImageEncoder& encoder() const { return vis_; }
    vision::ImageEncoder& pair_encoder() const { return vis_pair_; }
    uint64_t card_spare() const { return card_spare_; }
    uint64_t pool_spare(int card = 0) const {
        return card >= 0 && (size_t) card < pool_spares_.size() ? pool_spares_[(size_t) card] : card_spare_;
    }
    /// The global layers' bytes of one position (on card `card`; -1: every card).
    uint64_t position_bytes(int card = -1) const;
    /// Same, counted on host NUMA VMM when `--kv-resident host` backs the global layers (0 otherwise).
    uint64_t host_position_bytes(int card = -1) const;

private:
    float* norm(const std::string& name, bool centered, std::string& err);
    const uint8_t* matrix_data(const TensorRef& t, core::LoadPlan& reads, int file, bool host, std::string& err, void* dst = nullptr);
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err,
             bool host = false);
    bool proj_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& nv, StqMat& stq, std::string& err);
    bool mx8_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err,
                 bool host, void* dst = nullptr);
    bool mat_into_dev(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, void* dev_dst, Mat& m,
                      std::string& err);
    bool proj_mat_into_dev(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, void* dev_dst,
                           uint64_t dst_cap, Mat& nv, StqMat& stq, std::string& err);
    float* small_f32(const std::string& name, core::LoadPlan& reads, int file, std::string& err);
    // drafter_load.cpp
    bool load_drafter(core::LoadPlan& reads, int file, std::string& err, bool map_selectors_host = false);
    float* f32_of_bf16(const std::string& name, int64_t n, std::string& err);
    const uint16_t* bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file, std::string& err);
    const uint16_t* bf16_as_stored_pinned(const std::string& name, int64_t rows, int64_t cols, std::string& err);
    bool stq_tensor_into_dev(const std::string& tensor_name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                             void* dev_dst, uint64_t dst_cap, StqMat& stq, std::string& err);
    bool bf16_or_stq(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                     uint8_t* slab_base, const DraftSlab* slab, const uint16_t*& bf16, StqMat& stq, std::string& err);
    void* device_buf(uint64_t bytes);
    void release_dev_from(size_t mark);
    void* host_mapped_buf(uint64_t bytes, void*& dev_ptr);
    uint64_t pool_room(int card = 0) const;   ///< the device memory card `card`'s pool may take now
    // [split] split.cpp: the hooks (model/split_hooks.hpp), each card's fit at the context and its pool's budget
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override;
    model::Result split_fit(int64_t want, uint64_t vision_extra, uint64_t vision_modules, SplitFitMiss* miss = nullptr);
    model::Result split_pools();
    std::vector<uint64_t> split_free_;      ///< each card's free bytes before the load
    int split_rows_ = kRows;
    int64_t split_want_ = 0;
    uint64_t split_vision_ = 0;
    // [tensor] tensor.cpp: two-card tensor parallelism
    bool tensor_open(const model::GpuCards& cards, std::string& err);
    bool mat_row_slices(const std::string& name, int64_t full_rows, int64_t K,
                        const std::vector<std::pair<int64_t, int64_t>>& slices, core::LoadPlan& reads, int file, Mat& m,
                        std::string& err);
    /// A matrix's halves by K: to[card][half] takes a half onto a card (null: that card goes without it).
    bool mat_k_shard(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                     std::vector<uint8_t>& host_tmp, std::vector<uint8_t>& host_shard, Mat* const (&to)[2][2], std::string& err);
    bool tensor_load_layer(int l, core::LoadPlan& reads, int file, std::vector<uint8_t>& host_tmp,
                           std::vector<uint8_t>& host_shard, std::string& err);
    model::Result tensor_fit(int64_t want, uint64_t vision_extra, uint64_t vision_modules);
    std::string tensor_report(int card) const;
    bool tensor_ = false;
    std::vector<int> tensor_devs_;
    std::vector<LayerWeights> tensor_layers_;

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    std::vector<std::pair<int, void*>> dev_; ///< every device allocation and its device, freed with the model
    std::vector<void*> host_bufs_;           ///< mapped host allocations, freed with the model
    uint64_t host_embedding_bytes_ = 0;
    uint64_t host_selector_bytes_ = 0;
    int load_dev_ = 0;                       ///< the device mat()/norm()/device_buf() allocate on (the layer's card)
    Mat embd_, head_;
    Mat draft_head1_;                        ///< [tensor] the head's rows from draft_head_rows0 on, on card 1: its share of the drafts' head
    std::unique_ptr<DraftWeights> draft_;
    float* output_norm_ = nullptr;
    std::vector<RopeTab> rope_swa_;          ///< per card
    RopeTab rope_full_;
    adapter::Bank bank_;
    float* ones_ = nullptr;
    uint64_t weight_bytes_ = 0;
    std::vector<uint64_t> layer_bytes_;
    KvType kv_ = KvType::F16;
    bool kv_host_vmm_ = false;
    std::vector<uint8_t> host_vmm_layer_;                      // per layer: 1 if global layer is backed in host NUMA VMM
    int kv_stage_slots_ = 0;                 ///< dedicated Shared kv_k/v staging slots (0 when aliased to PromptPath)
    bool kv_alias_prompt_ = false;           ///< alone(): decode staging reuses PromptPath::tmp_/mlp_ (0 extra VRAM)
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    std::weak_ptr<void> shared_;
    int64_t kv_floor_ = 0;
    CardCut cut_;
    std::vector<std::unique_ptr<core::SharedKvPool>> pools_;   // per card
    std::vector<cudaStream_t> clear_streams_;                  // per card
    std::vector<uint64_t> pool_spares_;                        // per card: what its pool leaves free
    uint64_t least_ = 0;
    std::vector<uint64_t> floor_extras_;     ///< per card: what the KV floor adds beside one conversation
    core::KvFloorShape floor_shape_;
    std::vector<core::KvFloorShape> floor_shapes_;   ///< per card: its cells' share of a conversation
    mutable vision::ImageEncoder vis_;       ///< [vision]
    mutable vision::ImageEncoder vis_pair_;  ///< [vision] second-card execution; destroyed before the owner of its weights
    uint64_t card_spare_ = 0;
};

/// The embedding's rows of `tokens` (device) into `out` [rows][n_embd], normed without a weight unless `norm` is false
/// (the drafter's anchor and mask rows): embed_rows, or embed_rows_mx8 over an 8-bit pack's table.
inline void embed_tokens(const MuseGlimmerModel& m, const int32_t* tokens, int rows, float* out, void* stream, bool norm = true) {
    const Geometry& g = m.geo();
    const Mat& em = m.embedding();
    if (m.pack().mx8) embed_rows_mx8(em.w, tokens, rows, g.n_embd, g.rms_eps, out, stream, norm);
    else embed_rows(em.w, em.scale, em.rows, tokens, rows, g.n_embd, g.rms_eps, out, stream, norm);
}

/// [vision] The device bytes a request's pictures take beyond the prompt path's buffers they borrow (0 without --vision or
/// with a pack without the tower).
uint64_t vision_room(const Pack& pack, bool vision, bool drafter, int64_t stage_cells = 0, bool split = false);

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(MuseGlimmerModel& model, std::string& err);

/// What a session keeps beside the pool on the main card (the sampling buffers and staging).
constexpr uint64_t kSessionOwn = 16ull << 20;
/// The device bytes a running slot's window graphs take, counted in the pool beside its pages.
constexpr uint64_t kSessionGraphs = 48ull << 20;
/// The device bytes every session shares once on the card: the forward's scratch and the prompt path's.
/// A text-only split can use a prompt projection plane for the wide head between prompts. The main card of a `split` keeps
/// its attention scratches and head rows apart.
uint64_t shared_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool drafter, bool has_stq = false,
                      bool mx8 = false, int rows = kRows, bool kv_host_vmm = false, int kv_stage_slots = -1,
                      bool text_split = false, bool split = false, bool has_stq_drafter = false,
                      bool drafter_blas = true);
/// A window layer's ring: the window and a chunk, rounded up to whole tiles of the prompt attention's keys (32 and 48), so
/// a tile's cells never wrap.
inline int64_t ring_cells(const Geometry& g) { return ((int64_t) g.window + g.chunk + 95) / 96 * 96; }
/// A cell of a window layer (`window`) or a global one under --kv `kv`.
inline uint64_t cell_bytes(const Geometry& g, KvType kv, bool window, int n_kv_override = 0) {
    return (uint64_t) kv_cell_bytes(layer_kv(kv, window), n_kv_override > 0 ? n_kv_override : g.n_kv, g.hd);
}
/// The prompt path's two prefetch planes (prompt.cpp's kv_k_ and kv_v_): the keys and the values of one spilled global layer
/// over `cells` positions. It makes them only while they leave kPrefetchKeep (or the card's spare, if larger) free, and
/// otherwise reads the host cells directly, which is slower.
inline constexpr uint64_t kPrefetchKeep = 256ull << 20;
inline uint64_t prefetch_bytes(const Geometry& g, KvType kv, int64_t cells) { return 2 * cell_bytes(g, kv, false) * (uint64_t) cells; }
/// What that takes free beside the card's spare: the planes, and as much of kPrefetchKeep as `spare` does not already hold.
inline uint64_t prefetch_room(const Geometry& g, KvType kv, int64_t cells, uint64_t spare) {
    return prefetch_bytes(g, kv, cells) + (spare < kPrefetchKeep ? kPrefetchKeep - spare : 0);
}
/// The least the card's spare is once `asked` bytes are to stay free, known before an image encoder is staged: its kernels take
/// at most half of them (plan() holds them to it), and `room` (vision_room) comes on top. plan() and --gpu-plan size the
/// layers they keep with it, so that both keep the same ones.
inline uint64_t least_spare(uint64_t asked, bool vision, uint64_t room) { return asked - (vision ? asked / 2 : 0) + room; }
/// Minimum per-plane PromptPath staging bytes to alias 2-slot host-VMM ping-pong (bumps `int8` from 512 to 544 B/token).
inline size_t host_vmm_alias_bytes(const Geometry& g, int64_t context, KvType kv) {
    if (kv != KvType::I8 || context <= 0) return 0;
    const size_t cell_b = (size_t) kv_cell_bytes(kv, g.n_kv, g.hd);
    const size_t stride = (((size_t) context * cell_b) + 255) & ~(size_t) 255;
    return stride + (size_t) context * cell_b;
}
/// A session's per-position caches as it lays them side by side (core::PooledKv::add_cells), each one's bytes a position:
/// the global layers' K and V in `full` (over the context), the window layers' in `ring` (over `ring_cap` positions,
/// ring_cells). Layers [l0, l1) (l1 -1: to the last), the cells a card of a split holds.
void pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap,
                int l0 = 0, int l1 = -1, int n_kv_override = 0);
/// The device bytes the start's attach allocates for `sessions` slots beside the pool: the forward's scratch and the
/// prompt path's buffers the first session makes, and every session's own buffers.
uint64_t attach_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter, int rows = kRows,
                      bool kv_host_vmm = false, int kv_stage_slots = -1,
                      bool text_split = false, bool split = false);
/// Device-staged batch segment descriptor bytes allocated on single-GPU multi-slot starts.
uint64_t batch_dev_bytes(const Geometry& g, bool drafter, int sessions = basalt::kernels::kWindowSegsMax);
/// A session's fixed region of the pool, mapped while it holds a conversation: its logits and the head's padded rows, then
/// with the drafter (`drafter`) its rings (pool_draft_rings).
uint64_t pool_fixed_bytes(const Geometry& g, bool drafter, int rows = kRows);
/// The drafter's rings in a fixed region at `at` (its bytes past the logits): layer l's keys at [2 l], values at [2 l + 1].
void pool_draft_rings(const Geometry& g, int rows, uint8_t* at, std::vector<uint16_t*>& dk, std::vector<uint16_t*>& dv);
/// The KV floor (--kv-pool full|N, core::KvFloorShape) from the pack and the flags alone.
/// Layers [l0, l1) only, and the fixed region only on the `main` card: a card of a split.
core::KvFloorShape kv_floor_shape(const Pack& pack, KvType kv, int64_t context, int sessions, bool drafter, int rows, uint64_t gran,
                                  int l0 = 0, int l1 = -1, bool main = true, bool kv_host_vmm = false,
                                  int resident_globals = -1, int n_kv_override = 0);
/// [split] A later card's device bytes beside its layers and pool: its forward scratch (no head) and its prompt path's
/// buffers (session.cpp).
uint64_t later_card_bytes(const Geometry& g, int sessions, bool drafter, bool has_stq = false, bool mx8 = false,
                          int rows = kRows, int64_t stage_cells = 0, size_t kv_stage_bytes = 0, int kv_stage_slots = 2,
                          bool has_stq_drafter = false, bool drafter_blas = true);
/// Allow wider verification only if both cards have room at the original cut. For explicit shares,
/// keep that cut in the caller's local copy of the placement request.
int split_verify_rows(const Pack& pack, const model::LoadRequest& req, int64_t want, KvType kv, model::GpuCards& cards);
/// The drafter's weights on the main card when it runs: its BF16 vectors as fp32, the rest as stored (model.cpp).
uint64_t drafter_card_bytes(const Pack& pack);
/// The split-K workspace of the decode window's products (floats of partial sums, tickets): the text model's NVFP4
/// products (an 8-bit pack's, `mx8`, take none) and the drafter's.
void window_workspace(const Geometry& g, size_t& partial, size_t& tickets, bool mx8 = false);

}  // namespace basalt::models::museglimmer
