// include/basalt/core/expert_tier_spec.hpp - what a model tells the expert tier about its routed experts and the
// flags that size it (ExpertTierSpec), and the word its sums wait for (JoinWord), declared here so expert_tier.hpp stays
// within the file-length limit.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/model/multi_gpu.hpp"

namespace basalt::core {

/// What a model tells the tier about its routed experts and the flags that size it.
struct ExpertTierSpec {
    /// One layer's experts: a blob is [gate | up | down] and the layers' blobs are laid out one expert after another from
    /// `offset` in the experts section.
    struct Layer {
        int gu_type = 0, d_type = 0;
        uint64_t offset = 0, blob_bytes = 0;
        float clamp = 0;          ///< the SwiGLU clamp of the layer's experts (0: none)
        float gate_softcap = 0;   ///< > 0: SiTU-GLU softcap on gate (cg * tanh(g/cg) * sigmoid(g))
        float up_softcap = 0;     ///< > 0: SiTU-GLU softcap on up (cu * tanh(u/cu))
        bool gelu = false;        ///< the GELU gate (tanh form) in place of the SwiGLU
        float relu2 = 0;          ///< > 0: gateless experts, blob [up | down], h = relu(c tanh(u / c))^2 with c = relu2
        /// v8: optional per-expert types, relative offsets inside the layer, and exact blob sizes. Empty for uniform.
        std::vector<int> expert_gu_type{}, expert_up_type{}, expert_d_type{};
        std::vector<uint64_t> expert_offset{}, expert_bytes{};
        bool has_per_expert() const { return !expert_bytes.empty(); }
    };
    std::string area;   ///< log area, "basalt <model>"
    std::string name;   ///< the model's name in refusals
    int n_layers = 0, n_expert = 0, top_k = 0;
    /// The main card quantizes an expert's input with kernels::native_quantize_q8_1: a second card quantizes the same way, so an
    /// expert gives the same rows on either card.
    bool lead_quantizer = false;
    int n_embd = 0;     ///< width of an expert's input (the layer's input, or the latent a model projects it to)
    int n_ff = 0;       ///< width of an expert's hidden layer
    std::vector<Layer> layers;
    std::string path;           ///< the pack
    int fd = -1;                ///< a descriptor of it
    FileRange range;            ///< the experts section
    /// The cards the load received: in gpu-mode peer the cards after the main one are the second cards, each holding a
    /// block of layers, dealt by model::PeerHooks.
    model::GpuCards gpus;
    int diag_tier_ram = -1, diag_tier_vram = -1;   ///< fixed experts per layer (-1: sized from free memory)
    int diag_tier_pin_layers = -1;               ///< pin only layers [0, N) in tests (-1: all layers)
    bool diag_tier_frozen = false;
    int vram_reserve_mib = 0, peer_reserve_mib = 600;
    /// The bytes of a KV floor (--kv-pool full|N) held on the main card before the tier is sized, and of one conversation of
    /// the whole context there. Without a floor a conversation's caches map into the room the base placement leaves for them
    /// (Reserve::caches), so that placement counts the floor free up to one conversation and that room: a floor that fits
    /// leaves the homes or copies as without one, a larger one shrinks them by the rest. The prompt workspaces' room, the
    /// kernel modules' room and the VRAM reserve never count it, and the slots beside the base arena are sized from what
    /// the card has free with the floor held.
    uint64_t kv_floor_bytes = 0, kv_floor_one_conv = 0;
    /// Optional extra peer VRAM held free beside `peer_reserve_mib` for model-specific peer prefill buffers (capped at
    /// 10% of each peer card's free VRAM so small cards never lose their decode tier). 0: none.
    uint64_t peer_prefill_reserve_bytes = 0;
    /// With two or more second cards, each holds a share of every layer's second-card homes (core::policy::PeerSplit)
    /// instead of a block of layers, so every layer's second-card work runs on all of them. Needs one blob size per
    /// layer; a model with per-expert sizes keeps the blocks.
    bool peer_split = false;
    std::vector<int> peer_reserves_mib;
    int peer_reserve_for(size_t peer) const {
        return peer < peer_reserves_mib.size() ? peer_reserves_mib[peer] : peer_reserve_mib;
    }
    int expert_cache = 0;
    uint64_t resident_budget = 0;
    int pool_workers = 0;
    kernels::cpu::PoolAffinity pool_affinity = kernels::cpu::PoolAffinity::All;
    bool pool_affinity_given = false;
    // When set, the tier joins this CPU expert pool instead of starting its own: with a layer split the two cards'
    // tiers share ONE pool (the machine's worker budget once), so both cards' CPU shares take turns on the same
    // workers rather than each holding half of them idle. Default null: every other model starts its own pool, unchanged.
    std::shared_ptr<kernels::cpu::ExpertPool> shared_pool;
    std::string expert_profile;   ///< the routing order of the experts (empty: the file's own)
    bool learn_profile = false;    ///< count lookups independently of the map and victim policy
    /// When this tier covers only a slice of the model's layers (a `--gpu-mode split` card): the model's total MoE
    /// layer count and this tier's first layer in it. Used both to slice a full-model expert profile in `load_rank`
    /// (`core::build_expert_rank`) and to share the machine's RAM room proportionally across split tiers when
    /// computing `plan_homes`'s `ram_cap` (`core::policy::split_ram_share`). 0/0: the tier owns every MoE layer.
    int profile_layers = 0;
    int profile_layer_lo = 0;
    /// CPU uses that earn a slot (policy::count_use) for every placement; 0: the repeat-miss rule with RAM holding all
    /// experts and kPromoteUses with the file's, the way the first model ran them.
    int admit_uses = 0;
    /// Copies (bus fetches and promotions) a window may claim per row; 0: 128 a window whatever its rows, the way the first
    /// model ran them. A window's rows route to mostly different experts, so a per-row budget keeps their admissions.
    int claims_per_row = 0;
    /// With victim_half_life: an admitted expert is promoted only when its lookup count is at least this much above its
    /// victim's (a promotion moves two experts' bytes through RAM, the victim out and the expert in, so swapping two
    /// experts about as hot costs more reads than it saves); 0: every admitted expert, the way the first model ran them.
    int admit_margin = 0;
    /// Tokens after which the lookup counts that pick the main card's victims halve; 0: the slot used longest ago gives way,
    /// the way the first model ran them. With N, the slot whose expert was looked up least lately gives way (every lookup
    /// counts, hits too, and the counts halve every N tokens), the one used longest ago among equals: an expert that recurs
    /// over hundreds of tokens keeps its slot through a run of experts that come once.
    int victim_half_life = 0;
    /// The main card's copies per layer in these proportions (one weight per layer; core::policy::layer_slots spreads the
    /// same total), for a model whose layers miss at different rates. Empty: every layer the same, the way the first model
    /// ran them. Main card homes are always the same in every layer.
    std::vector<float> layer_weights;
    /// The main card keeps its homes whatever room RAM has: for a model whose prompts stage the RAM experts on the card
    /// and never borrow its slots. False: where RAM is roomy the card holds copies only, which a long prompt borrows.
    bool keep_homes = false;
    /// With homes on one card with memory of its own and no RAM tier: the slots beside the homes are filled from the file, in
    /// the profile's order.
    bool copies_from_file = false;
    /// On one card with memory of its own, without the RAM to keep the whole file cached, the thread that computes a layer's
    /// CPU share has the layer's file experts read (ExpertTier::visit): for a model whose lookups come after the window that
    /// needs them. False: a lookup reads them.
    bool visit_reads = false;
    /// Copies-only beside a second card: also hold in RAM the experts the second card homes that the card's copy slots
    /// take, within the free RAM the start saw, so every copy slot fills from RAM and a lend or a take-back restores it
    /// from RAM. False: only the experts no card homes are in RAM, and the copy slots past them stay empty. Needs
    /// per-expert layers; such a tier opens no extra slots beside the prompt workspaces (they could not be filled).
    bool lead_copies = false;
    /// Bytes of each segment the base arena of copies is mapped in, so a prompt or the caches can borrow part of it
    /// (ExpertTier::lend) and the rest keep their experts; 0: one allocation, which only lend_all gives up.
    uint64_t lend_segment = 0;
    /// A prompt can read direct-file experts still mapped beside its workspace.
    bool keep_direct = false;
    bool shared_direct = false;
    int prompt_admit_margin = -1;
    /// Per-tier device scratch blob slots reserved for non-evicting fetch() transfers of cold RAM misses (0: off,
    /// fetch() claims permanent LRU slots as before). When > 0, all pinned RAM misses are eligible for PCIe fetch:
    /// misses that satisfy admit_uses/admit_margin claim a permanent slot, while cold misses stage into scratch
    /// without evicting hot resident experts. Callers must call release_fetch(main) after consuming fetched experts.
    int fetch_scratch = 0;
    /// While the RAM tier caches the file, stage ready pinned RAM hits through non-evicting fetch_scratch under the
    /// adaptive PCIe/CPU split.
    bool fetch_spill_hits = false;
    /// The prompt path's host buffers, which are allocated before the RAM tier is sized beside them. Each is optional.
    struct Host {
        std::function<bool(std::string&)> open;                 ///< before the RAM tier is sized
        std::function<uint64_t()> bytes;                        ///< what `open` took
        std::function<bool(int, std::string&)> set_ring;        ///< the pinned ring of file reads, `ring_pieces` experts
        std::function<void()> ram_only;                         ///< no expert is left in the file
    } host;
    int ring_pieces = 0;
    uint64_t share_stride = 0;   ///< bytes between experts in a second card's prompt staging (the largest layer's)
    int share_max_tokens = 0;    ///< most tokens of a prompt chunk
    /// --route-tail-skip R and --route-prior LAMBDA (basalt/model/route_flags.hpp; 0 = off): the tier keeps the device
    /// table of the experts the GPUs hold that the model's decode windows route with (ExpertTier::publish_held).
    int route_tail_skip = 0;
    float route_prior = 0.0f;
    /// Permute gateless MXFP4 down matrices column-major once in RAM before seeding card copies so CPU sparse down,
    /// GPU sparse down, and prefill W4A8 share one layout when every expert fits in RAM on an AVX2 + FMA or AVX-512 host.
    bool sparse_down = false;
    /// Target layers whose MXFP4 down planes may be packed in place when RAM and the main card each own experts.
    int mxfp4_sector_layers = 0;
    bool weight_home_copies = false;        ///< distribute elastic ext_ copy slots by layer_weights when homes_.main > 0
    bool prefer_copy_on_cold_tie = false;   ///< prefer evicting a cold ext_ copy slot over a base home on equal capacity
    bool refill_beside_windows = false;     ///< the model calls refill() behind its windows: displaced ext_ copies come back there, a
                                            ///< few a window (with experts in the file, whose reads move RAM places, all at once)
    /// Pool replicas may share one canonical RAM region holding every expert (see ExpertTier::shared_*):
    /// set only by a model whose copies-only complete RAM tier needs no write-back into RAM. Off: private tier.
    bool shared_ram_ok = false;
};

// The word a model's weighted sum waits for on its own stream: armed with the value the sum was queued behind, the
// host writes it once the CPU pool's and any second card's rows landed - or on any way out of the block, so a stream
// never waits for good. The release publishes the rows to the waiting kernel.
struct JoinWord {
    uint32_t* word = nullptr;
    uint32_t value = 0;
    bool armed = false;
    ~JoinWord() { raise(); }
    void raise() {
        if (!armed) return;
        std::atomic_ref<uint32_t>(*word).store(value, std::memory_order_release);
        armed = false;
    }
};

}  // namespace basalt::core
