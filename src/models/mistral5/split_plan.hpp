// src/models/mistral5/split_plan.hpp - pure planning and indexing for gpu-mode split: the blocks divided between the
// cards in order, the bytes each block and each card needs, the cells and state they hold, and the local MoE, DeltaProduct
// and sparse-attention indices of each card. No GPU calls.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

/// The bytes every card keeps free past its part.
constexpr uint64_t kSplitMargin = 512ull << 20;
/// The card's kernel modules and first launches beside the plan's other bytes.
constexpr uint64_t kSplitModuleRoom = 256ull << 20;
/// One state slot's window graphs room on a card (slot_bytes_for_card adds it to the slot's fixed state).
constexpr uint64_t kSlotWindowGraphBytes = 64ull << 20;

/// Card `card`'s blocks: [begin, end). `first` is the cut's first block per card (model::SplitCut::first).
struct BlockRange {
    int begin = 0, end = 0;
};
BlockRange card_block_range(const std::vector<int>& first, int blocks, int card);
/// The card that runs `block`, -1 when a cut does not cover it.
int block_owner(const std::vector<int>& first, int blocks, int block);
/// The card-local index of global state `global` on a card whose first is `lo` and count `n`; -1 outside.
int state_local_index(int lo, int n, int global);
/// The card owning global state `global` among the per-card `lo`/`count` ranges; -1 when none.
int state_owner_card(const std::vector<int>& lo, const std::vector<int>& count, int global);

/// The global MoE layer (Block::moe) of each card's first MoE block: the MoE blocks before it. `pack.experts` uses the same
/// indices, with the MTP layer last when the model has one.
int moe_lo_of(const Geometry& g, const std::vector<int>& first, int card);
/// The MoE layers of `card`'s blocks (not counting the MTP layer).
int tier_block_layers(const Geometry& g, const std::vector<int>& first, int card);
/// The tier's layers on `card`: its MoE blocks' layers, plus the MTP layer after them on card 0 when `mtp`.
int tier_layers_of(const Geometry& g, const std::vector<int>& first, int card, bool mtp);
/// The tier layer of block `block` on its card, -1 when the block has no MoE layer.
int tier_layer_of_block(const Geometry& g, const std::vector<int>& first, int block);
/// The tier layer of global MoE layer `moe` on the card that runs it, -1 when no block has it. The MTP layer's local
/// index is tier_block_layers of card 0.
int moe_local(const Geometry& g, const std::vector<int>& first, int moe);
/// The pack expert layer (Block::moe, or g.n_moe for the MTP layer) of local tier layer `local` on `card`; -1 outside.
int tier_moe_layer(const Geometry& g, const std::vector<int>& first, int card, int local, bool mtp);
/// The MTP block's tier layer on card 0: after card 0's block MoE layers.
int mtp_tier_layer(const Geometry& g, const std::vector<int>& first);

/// The MoE layers whose mixed RAM and GPU MXFP4 down weights pack by input pair: the release geometry (28 MoE
/// layers, 512 experts, 10 used, the drafter's layer after them) on one card and slot with the tier free to place
/// experts (or frozen in place); 0 otherwise (a split tier shares a pool and a peer run spans cards).
int mxfp4_sector_layers_of(const Geometry& g, int layers, bool mtp, int slots, const model::LoadRequest& flags);

/// The first DeltaProduct state of `card`: the Gdp blocks before it.
int gdp_lo_of(const Geometry& g, const std::vector<int>& first, int card);
/// The DeltaProduct layers of `card`.
int gdp_n_of(const Geometry& g, const std::vector<int>& first, int card);
/// The first sparse-attention cache of `card`: the Sdsa blocks before it.
int sdsa_lo_of(const Geometry& g, const std::vector<int>& first, int card);
/// The sparse-attention layers of `card`.
int sdsa_n_of(const Geometry& g, const std::vector<int>& first, int card);

/// The pack's `blk.<layer>.*` tensor bytes of `b`.
uint64_t block_weight_bytes(const Pack& pack, const Block& b);
/// The bytes `b` needs beside its weights for one conversation at `context` and `slots` slots: a sparse-attention
/// block's cells at the context (one conversation's, as the KV pool budgets), a DeltaProduct block's kept states,
/// convolution history and window records for every slot; 0 for a dense MLP block.
uint64_t block_kv_state_bytes(const Geometry& g, KvFmt kv, const Block& b, int64_t context, int slots, int rows = kRows);

/// The per-position cell sizes of `card`'s blocks in block order: each sparse-attention layer's key/value row and indexer
/// row, then the MTP block's when `mtp`.
std::vector<uint64_t> cell_sizes_for_card(const Geometry& g, KvFmt kv, bool mtp, int block_begin, int block_end);
/// The per-position cell bytes of `card`'s blocks: the aligned sum of cell_sizes_for_card.
uint64_t cell_bytes_for_card(const Geometry& g, KvFmt kv, bool mtp, int block_begin, int block_end);

/// One card's cell layout within a position's shared cell image: its sparse-attention cells (a prefix of its stride),
/// the MTP block's cell after them on card 0, and where each lands in the image.
struct CardCells {
    uint64_t sdsa_bytes = 0;        ///< aligned bytes of the card's sparse-attention cells in a position
    uint64_t mtp_bytes = 0;         ///< aligned bytes of the MTP cell (card 0 when the model has MTP)
    uint64_t image_offset = 0;      ///< its sparse-attention cells' byte offset in the image's position
    uint64_t mtp_image_offset = 0;  ///< the MTP cell's byte offset in the image's position
    uint64_t stride() const { return sdsa_bytes + mtp_bytes; }
};
/// The per-card cell layout for `cards` cards with block ranges `block_begin[i]..block_end[i]`: the strides sum to
/// cell_bytes(g, kv, mtp), the sparse-attention slabs follow block order and the MTP cell is last.
std::vector<CardCells> cards_cells_layout(const Geometry& g, KvFmt kv, bool mtp, const std::vector<int>& block_begin,
                                          const std::vector<int>& block_end);
/// A byte span of one card's cell row mapped to the shared image row.
struct CardCellSpan {
    uint64_t card_offset = 0, image_offset = 0, bytes = 0;
};
/// The spans of card `card`'s cells in the shared image: its sparse-attention cells, then card 0's MTP cell.
std::vector<CardCellSpan> card_cell_spans(const std::vector<CardCells>& layouts, int card);

/// A split card's expert tier layers: the global MoE layer of each local tier layer, in local tier order (its block MoE
/// layers in block order, then the MTP layer g.n_moe last on card 0 when `mtp`), and their copy weights when the model's
/// layer-weight table applies to `n_expert_layers` (empty otherwise).
struct TierLayerSlice {
    std::vector<int> layers;    ///< global MoE layer of each local tier layer
    std::vector<float> weights; ///< copy weight per local layer (empty when the table does not apply)
};
TierLayerSlice split_tier_slice(const Geometry& g, const std::vector<int>& first, int card, bool mtp, int n_expert_layers);

/// The device bytes of one slot's own fixed state and window graphs on a card: its `gdp_layers` DeltaProduct layers'
/// states and records, and on card 0 the logits, final states, pick and, with the MTP block, the drafter's own rows, plus
/// the graphs' room.
uint64_t slot_bytes_for_card(const Geometry& g, bool mtp, bool card0, int gdp_layers, int rows);
/// The bytes of one slot's fixed state region on a card (without its windows' graphs): its DeltaProduct arrays sized for
/// `gdp_layers` layers, and on card 0 the logits, tap, last hidden state, pick and, with MTP, the drafter's own rows.
uint64_t fixed_state_bytes_for_card(const Geometry& g, bool mtp, bool card0, int gdp_layers, int rows);
/// The per-session fixed bytes on card `card` outside its blocks: card 0's logits, tap, last hidden state, pick and,
/// with MTP, the drafter's own rows (0 on later cards; their DeltaProduct state is counted in their blocks).
uint64_t session_fixed_bytes(const Geometry& g, bool mtp, bool card0, int rows = kRows);
/// Card 0's fixed bytes beyond the common per-card part, by what allocates them.
struct MainCardBytes {
    uint64_t embedding = 0;   ///< the token embedding's headroom (pinned host memory: reported, never priced into a card's bytes)
    uint64_t head = 0;        ///< the output head, its norm and the readout ports
    uint64_t mtp_weights = 0; ///< the MTP block's weights
    uint64_t mtp_cell = 0;    ///< the MTP block's sparse caches at `ctx`
    uint64_t drafter = 0;     ///< the draft head's rows at most, their token map and 2-bit screen
    uint64_t vision = 0;      ///< the image encoder's largest picture's buffers
    uint64_t total() const { return embedding + head + mtp_weights + mtp_cell + drafter + vision; }
};
MainCardBytes main_card_bytes(const Pack& pack, const Geometry& g, KvFmt kv, int64_t ctx, bool mtp, bool vision);

/// A split start's plan: the byte spec and cut model::split_cut makes, and the maps each card's blocks use.
struct SplitPlan {
    model::SplitSpec spec;              ///< per-block and per-card bytes; spec.room is unlimited when diag_same
    model::SplitCut cut;                ///< the cut and each card's need; cut.error non-empty: no run
    std::vector<uint64_t> room;         ///< per card: bytes free for the model past its reserve and margin
    std::vector<int> block_begin;       ///< per card: its first block
    std::vector<int> block_end;         ///< per card: one past its last block
    std::vector<int> moe_lo;            ///< per card: its first global MoE layer
    std::vector<int> tier_n;            ///< per card: its block MoE layers (the MTP layer follows on card 0)
    std::vector<int> gdp_lo, gdp_n;     ///< per card: its first DeltaProduct state and its count
    std::vector<int> sdsa_lo, sdsa_n;   ///< per card: its first sparse-attention cache and its count
    std::vector<uint64_t> layer_experts; ///< per block: the expert bytes added to its layer
    std::vector<uint64_t> fixed_experts; ///< per card: the expert bytes added to its fixed part

    bool diag_same = false;             ///< every part runs on the main card
    bool ok() const { return cut.error.empty(); }
};

/// Card `card`'s part of a split for the start line: its experts and caches, and on card 0 the tensors it keeps.
std::string split_part_text(size_t card, uint64_t need, bool drafter, bool vision);

/// Plans a split over `cards` with `free_per_card` bytes free on each. `spec.layer` counts each block's weights plus its
/// cells and state; `spec.fixed` counts the prompt floor, window and batch scratch, the slots' fixed state, the module
/// room and each card's KV-pool overhead (`slots` * 4 MiB, as the start's `cells_c`), and, on card 0, the head, norm,
/// readout, MTP block, drafter and vision room (not the embedding: it is pinned
/// host memory). When the cards' room exceeds the mandatory bytes, a share of the spare room is added to the MoE blocks'
/// layers (the MTP layer's to card 0's fixed part) by the tier's layer weights. `flags.gpus` supplies the mode's shares,
/// cut and direction; `cards` the
/// devices and labels. With `diag_same` (or `flags.gpus.diag_same`), the cut must be a two-card --diag-gpu-cut and the
/// rooms are left to the model's fit.
SplitPlan split_spec_of(const Pack& pack, const Geometry& g, const model::LoadRequest& flags, KvFmt kv, int64_t ctx,
                        int slots, int batch_rows, bool mtp, const std::vector<uint64_t>& free_per_card,
                        const std::vector<model::GpuCards::Card>& cards, bool diag_same, int reserve_mib,
                        uint64_t adapter_dense = 0);

/// Optional split storage, kept separate from the required SplitPlan. A zero byte bundle means that group is shed.
/// Rows per slice for the sliced asynchronous non-P2P prompt staging (16 rows).
/// split_run's kAsyncMapped hops hold one such slice in pinned host memory.
constexpr int kSplitAsyncSliceRows = 16;

/// Optional split storage, kept separate from the required SplitPlan. A zero byte bundle means that group is shed.
/// `window_transport`/`prompt_transport` are source-keyed enable/budgets: nonzero iff the outgoing hop is enabled,
/// independent of the device/host charges below. A kAsyncMapped prompt hop's budget is its two pinned host slices
/// (see prompt_host_staging), a kPeer prompt hop's is the full planned chunk; the runtime cap and slice check use
/// the same values. `*_host_staging` is pinned host memory on the source card and `*_device_bytes` is device
/// staging on the destination card (the outgoing hop's `(c + 1) % n`); only the device fields are VRAM.
struct SplitOptionalCardPlan {
    uint64_t vhead_proxy = 0, vhead_scratch = 0;
    uint64_t window_transport = 0, prompt_transport = 0;
    uint64_t window_host_staging = 0, prompt_host_staging = 0;
    uint64_t window_device_bytes = 0, prompt_device_bytes = 0;
    uint64_t batch_scratch = 0, prefill_pass_bytes = 0;
};

/// Transport selected independently for each adjacent hop and the return hop.
enum class SplitHopTransport { kLegacyMapped, kAsyncMapped, kPeer };

SplitHopTransport split_hop_transport(int src_dev, int dst_dev, bool same, bool src_peer, bool dst_peer);


struct SplitOptionalPlan {
    std::vector<SplitOptionalCardPlan> cards;
    int prompt_rows = 0;
    int prefill_pass_count = 1;
    bool batch_pipeline = false;
    bool prefill_pipeline = false;
    bool sector_packing = false;
    bool automatic_copies = false;
};

/// Actual runtime inputs for optional split planning. Empty residency vectors mean that no fast path is eligible;
/// the compatibility entry point without this object uses the home-chunk and conservative serial defaults.
struct SplitOptionalPlanInput {
    bool enabled = true;
    bool p2p = false;
    int window_rows = 0;   ///< actual window_rows(); 0 selects the legacy batch/kRows default
    int prompt_rows = 0;   ///< actual split prompt chunk rows; 0 selects kHomeChunk
    std::vector<bool> vram_resident;    ///< per card: every expert is VRAM-resident
    std::vector<bool> sector_resident;  ///< per card: exactly one private VRAM or pinned-RAM home per expert
    bool shared_pool = true;
    bool shared_cluster = true;
    std::vector<SplitHopTransport> hop_transport; ///< one per card: outgoing hop, with the return hop last

    bool fixed_tier = false;
    bool sector_capable = false;
};

/// The required model state, before any optional split storage is admitted.
SplitPlan split_spec_required_of(const Pack& pack, const Geometry& g, const model::LoadRequest& flags, KvFmt kv, int64_t ctx,
                                 int slots, int batch_rows, bool mtp, const std::vector<uint64_t>& free_per_card,
                                 const std::vector<model::GpuCards::Card>& cards, bool diag_same, int reserve_mib,
                                 uint64_t adapter_dense = 0);

/// Start with every optional group enabled and shed it until the required plan plus the remaining bundles fits.
SplitOptionalPlan split_optional_plan_of(const SplitPlan& required, const Pack& pack, const Geometry& g,
                                         const model::LoadRequest& flags, KvFmt kv, int64_t ctx, int slots, int batch_rows,
                                         bool mtp, const std::vector<uint64_t>& free_per_card,
                                         const std::vector<model::GpuCards::Card>& cards, bool diag_same, int reserve_mib,
                                         uint64_t adapter_dense = 0, const SplitOptionalPlanInput* input = nullptr);

/// Pure form of the prompt path's reservation for actual rows and pass count, used by the split planner.
uint64_t reserve_bytes_for_rows(const Geometry& g, int64_t context, int rows, int pass_count);

}  // namespace basalt::models::mistral5
