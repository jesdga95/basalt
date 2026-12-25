// include/basalt/core/expert_tier.hpp - where the routed experts of a pack live while a token runs.
//
// An expert's home is a slot of the main card, a slot of a second card, the pinned RAM tier or the pack file mapped
// read-only (core::policy::Homes); the routing order deals them out at the start. With experts left in the file, the RAM tier
// is also a cache of it: a lookup reads the file experts it routes to into the places of the layer's least recently used
// pinned ones (FileReads), and the CPU computes them from there. The main card's other slots (shared
// core::ExpertCache storage) hold copies of pinned experts; its homes and copies share a per-layer LRU, and a home that
// loses its slot, on either card, goes to RAM, into the place of the expert taking the slot. The GPUs compute the experts they
// hold; the CPU pool computes the rest from RAM or the mapped file while the GPUs work, and the pinned experts it
// computed are copied into the main card's LRU on a side stream so the next token finds them there.
#pragma once
#include <algorithm>
#include <vector>

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/program/expert_spill.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/route_lossy.hpp"
#include "basalt/model/peer_hooks.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/core/file_reads.hpp"
#include "basalt/core/lab_queue_reads.hpp"
#include "basalt/core/tier_policy.hpp"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <thread>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <vector>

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
};

// The word a model's weighted sum waits for on its own stream: armed with the value the sum was queued behind, the
// host writes it once the CPU pool's and any second card's rows landed - or on any way out of the block, so a stream
// never waits for good. The fence matters: what the host wrote before the word must be visible to the work queued
// behind it.
struct JoinWord {
    uint32_t* word = nullptr;
    uint32_t value = 0;
    bool armed = false;
    ~JoinWord() { raise(); }
    void raise() {
        if (!armed) return;
        std::atomic_thread_fence(std::memory_order_release);   // the rows before the word
        *(volatile uint32_t*) word = value;
        armed = false;
    }
};

/// The tier is the peer of every model that runs it (model/peer_hooks.hpp): each second card holds the second-card homes of
/// a block of layers and the prompt share of those layers.
class ExpertTier final : public model::PeerHooks {
public:
    static constexpr int kMaxK = 512;     ///< distinct experts one lookup holds (a window's rows times their routed experts, at most a layer's experts)
    static constexpr int kMaxWindow = 8;  ///< rows a Use names (start_cpu_rows / fetch_rows take wider windows)
    static constexpr int kMaxRows = 64;   ///< rows of the widest window the CPU's share quantizes

    /// The tier lookup of one layer's routed experts.
    struct Lookup {
        int k = 0;
        const uint8_t* dev[kMaxK] = {};    ///< device blob of an expert the VRAM tier holds, else null
        const uint8_t* peer[kMaxK] = {};   ///< device blob of an expert the second card holds or fetched, else null
        const uint8_t* host[kMaxK] = {};   ///< host blob of the others (and of those the second card fetched)
        int experts[kMaxK] = {};
        bool again[kMaxK] = {};            ///< a miss that repeats one from the last kPromoteWindow tokens
        bool fetched[kMaxK] = {};          ///< `dev` or `peer` is being copied in by `fetch`
        bool reading[kMaxK] = {};          ///<  is a RAM place a file read is filling (await_reads)
        bool dropped[kMaxK] = {};          ///< id -1: --route-tail-skip dropped the entry; nothing computes it
        bool guest[kMaxK] = {};            ///< lab: `dev` is a guest place (LAB_GUESTS); RAM holds the expert
    };

    /// The window rows that use one looked-up expert: row i of token tok[i] is `row[i]` of the output rows.
    struct Use {
        int nt = 0;
        int tok[kMaxWindow] = {};
        int row[kMaxWindow] = {};
    };

    /// Which of a wide window's missed experts go over the bus (a row-aware split, model-independent). Missed expert i has
    /// `rows[i]` window rows; `copyable[i]` says its blob can be copied (pinned). The pool takes about as long for a missed
    /// expert whatever its rows (it streams the weights: `cpu_us`), the bus takes the blob's bytes over the link (`bus_us`),
    /// so both finish together when the bus has the share cpu_us / (cpu_us + bus_us) of the misses, counted in groups (all of
    /// them with `all_bus`). The experts with the MOST rows go first: their weights cross once and the card computes all their rows.
    /// An expert of more rows than `group_rows` is several groups of one blob; `groups_cap` bounds the groups the bus
    /// takes (the staging blobs). Sets `to_bus[i]`; returns the groups used.
    static int bus_by_rows(const int* rows, const uint8_t* copyable, int n, double cpu_us, double bus_us, bool all_bus,
                           int group_rows, int groups_cap, uint8_t* to_bus);

    explicit ExpertTier(ExpertTierSpec spec);
    ~ExpertTier();
    ExpertTier(const ExpertTier&) = delete;
    ExpertTier& operator=(const ExpertTier&) = delete;

    /// Main card bytes each arrangement leaves free.
    struct Reserve {
        uint64_t copies = 0;       ///< beside slots that are all copies, which a long prompt borrows
        uint64_t homes = 0;        ///< beside homes, which stay through a prompt at the full context
        /// ... and this much more for each expert a layer leaves off the main card (a keep_homes prompt's staging of it), so
        /// the homes and the staging's room come from one reading of the free memory
        uint64_t per_off = 0;
        uint64_t beside_homes = 0; ///< beside homes and the copies next to them, where a short prompt's workspaces fit
        uint64_t modules = 0;      ///< ... until a first token has loaded the kernel modules
        /// Of `copies` and `homes`, the caches of one whole-context conversation, which grow into that room: what a KV floor
        /// held before the tier stands for (0: the reserves are workspaces alone and the caches grow into the tier's slots).
        uint64_t caches = 0;
    };
    /// The free device memory open() needs on the main card for its least placement: a copy for each of a token's routed
    /// experts in every layer beside `reserve.copies` and the VRAM reserve (more room never opens fewer). What a KV floor held
    /// before the tier opens leaves it (core::kv_floor_room).
    static uint64_t least_free(const ExpertTierSpec& spec, const Reserve& reserve);
    /// Sizes the tiers and queues their experts' reads in `reads` (the start's one pass places them). `h_rows`: the mapped
    /// rows a second card shares with the CPU pool.
    bool open(const Reserve& reserve, float* h_rows, core::LoadPlan& reads, std::string& err);
    /// One stage of a layer split opened together with its siblings so host RAM and `--resident-budget-gib` are shared.
    struct SplitStage {
        ExpertTier* tier = nullptr;
        Reserve reserve{};
        float* h_rows = nullptr;
        int device = 0;
    };
    /// Opens split stages together: probes each stage's GPU VRAM, divides the machine's available host RAM and shared
    /// resident budget proportionally across stages before any stage commits RAM, then opens and queues every stage.
    static bool open_split(const std::vector<SplitStage>& stages, core::LoadPlan& reads, std::string& err);
    /// Once the experts have landed: the RAM tier pinned, the main card's copies seeded, and the slots beside the base arena
    /// planned once (an exact --expert-cache that does not fit stops the start here) and opened.
    bool attach(std::string& err);
    /// True when every expert's MXFP4 down matrix is stored in the unified column-major sparse layout.
    bool sparse_down() const { return sparse_down_; }

    /// The tier's size is planned once, at the start (`attach`); nothing reads the free VRAM afterwards. A prompt
    /// borrows slots inside that total and gives the same number back.
    ///
    /// Gives the VRAM slots that the prompt path's workspaces occupy back to the driver (call before they are
    /// allocated); `grow` opens the planned slots beside the base arena again once they are free, with the experts a
    /// shrink or lend took off the card (most recently used first) and then the profile's ranked ones.
    void shrink();
    /// Keep a direct extension's mapped prefix for locate() while a prompt needs `bytes` above the floor.
    /// With insufficient room or no direct tier, return false for the usual shrink/lend path.
    bool keep_for_prompt(uint64_t bytes, uint64_t free_bytes);
    bool can_keep_for_prompt() const { return s_.keep_direct && direct_vram_ssd_ && ext_per_layer_ && homes_.main && !tier_failed_; }
    bool keeping_for_prompt() const { return !kept_direct_.empty(); }
    void grow();
    /// Splits `grow` into async open/enqueue and final stream sync so multi-card callers can overlap cards.
    void grow_start();
    bool grow_finish();
    /// A long prompt streams every expert to the main card and needs the card for its chunks: the slots that are
    /// copies go back whole, and reclaim() opens the same number again (an error if the card cannot hold them any
    /// more): empty, or with `restore` holding the experts the lend took off the card, the most recently used first,
    /// copied before it returns. Homes stay.
    void lend_all();
    /// On failure no_room distinguishes a lend that can safely stay out from a query, allocation or restore error.
    bool reclaim(std::string& err, bool restore = false, bool* no_room = nullptr);
    static bool lab_refill();   ///< lab: LAB_REFILL=1: a prompt's end fills the slots it gave back at once
    /// Whether lend() can give up part of the base arena (ExpertTierSpec::lend_segment, copies, a segmented arena).
    bool partial_lend() const { return !live_.empty(); }
    /// Leaves `bytes` device bytes free above the floor by giving up the fewest slots: the ones beside the base arena,
    /// then each layer's last base slots in proportion to its share (the arena's tail holds every layer's last ones).
    /// First the most recently used experts of each layer move into the slots it keeps. False, with nothing given up,
    /// when all of them would not free that much (or without partial_lend). reclaim() maps them again (refilled with restore).
    /// For temporary scratch, keep the surrendered tail mapped when possible. Its bytes then count
    /// towards the request. Use it after the final lend and finish using it before reclaim() or lend_all().
    /// `preserve` estimates the bytes at the beginning of a scratch loan worth saving displaced copies in.
    /// The first `staged_layers` can also use copies farther into the loan before scratch overwrites them.
    bool lend(uint64_t bytes, bool scratch = false, uint64_t preserve = 0, int staged_layers = 0);
    /// A displaced expert that lies entirely in the first `untouched` bytes of the mapped scratch loan.
    /// The caller may read it until those bytes are used for scratch or the loan ends.
    const uint8_t* lent_copy(int layer, int expert, uint64_t untouched) const;
    uint64_t lent_bytes() const { return lent_bytes_; }
    uint8_t* lent_data() { return lent_bytes_ ? cache_.device_slot(0) + (cache_.mapped_bytes() - lent_bytes_) : nullptr; }
    /// During an external loan, even the free VRAM can already be promised. Borrow scratch entirely from the
    /// remaining copies and restore only up to the saved segmented arena boundary when the scratch is released.
    int64_t mapped_base() const { return cache_.mapped_bytes(); }
    bool lend_bytes(uint64_t bytes, bool scratch = false, uint64_t preserve = 0, int staged_layers = 0);
    bool reclaim_to(int64_t boundary, std::string& err);
    /// An explicit new --vram-reserve-mib (`mib` < 0: the start's): the one time the size is planned again after the
    /// start. The slots that fit above the new reserve are opened; the response reports them.
    bool replan(int64_t mib, std::string& err);
    /// Main card bytes the tier, the caches and the prompt path leave free: --vram-reserve-mib, or `mib` once set
    /// (`mib` < 0: back to the start's). The arena is not resized here.
    void set_free_floor(int64_t mib);
    /// The bytes beyond `free_bytes` (the card's free memory) that the slots a shrink, a lend or a cache's grow closed
    /// need to open again (reclaim, then grow) above the floor; 0 when every planned slot is open.
    uint64_t closed_wanted(uint64_t free_bytes) const;
    uint64_t free_floor() const { return free_floor_; }
    bool above_start_floor() const { return free_floor_ > start_floor_; }
    /// --diag-tier-frozen: the start's placement holds, so a cache that grows never takes the tier's slots.
    bool frozen() const { return s_.diag_tier_frozen; }

    /// Called before each token or window. The copies queued during the previous one (promotions, second card exchanges)
    /// land layer by layer: each before its layer's next lookup (`pump`), so what a lookup finds depends only on the
    /// routing history, as if every copy had landed at the window's start.
    void begin_token(int n_tokens = 1);
    /// A prompt starts, which may change the topic: the use counts that pick the main card's victims start again (with
    /// ExpertTierSpec::victim_half_life; the slots keep their experts).
    void forget_use();
    /// lab: LAB_CHECK_TIER=N compares N random experts held on the card and in RAM with the file, byte for byte, and logs the result
    void check_held(int n);
    /// Looks up `ids[0..k)` of `layer` and stamps them as used; `layer`'s queued copies land first. The file experts
    /// among them start reading into the RAM tier (`reading`). An id of -1 (route_tail_skip dropped it) is `dropped`: no
    /// source, no stamp, and fetch, promote and the CPU's share pass it by.
    bool lookup(int layer, const int32_t* ids, int k, Lookup& lk, std::string& err);
    /// lab: LAB_LEARN=N: the experts the routing wanted and a lossy flag left out are read behind the decode, up to N at once, so
    /// that the next word finds them in RAM. Called after the layer's own reads; `wants` [n]: experts of `layer` or -1, the
    /// weightiest first; `ids` [k]: the experts of the layer's lookup, whose places stay.
    /// LAB_LEARN_BESIDE=N: the same beside the look ahead, N more at once, behind every read a layer waits for or will soon
    static int learn_beside();
    /// lab: LAB_LOOK: from which part of its token's weight on a missing expert is waited for (as LAB_WAIT), from now on: `slow` for the
    /// window's rows whose bit is set in `rows`, `fast` for the others.
    void set_care(uint32_t rows, float fast, float slow) { care_rows_ = rows, care_fast_ = fast, care_slow_ = slow; }
    /// LAB_ROW_WAIT=1: the limit of each of the window's first 8 rows, times this (null: 1)
    void set_row_waits(const float* f) { for (int i = 0; i < 8; ++i) row_waits_[i] = f != nullptr ? f[i] : 1.0f; }
    static bool by_row();
    static bool see_learns();   ///< lab: LAB_SEE_LEARN=rate: the learned maps (LAB_FORESEE) go on learning from what each window's tokens really chose
    bool careful() const { return care_fast_ >= 0.0f && care_rows_ != 0; }   ///< does a row of this window wait longer?
    static int plan_care();   ///< lab: LAB_PLAN_CARE
    uint32_t in_time() const { return plan_care() == 2 && careful() ? care_rows_ : 0u; }   ///< lab: rows of a planned window none of whose experts comes a layer late
    bool learning() const { return !later_.empty() && (!looks_ahead() || learn_beside() > 0); }
    /// lab: LAB_EARLY=D: a layer's router input is also shown to the router of the layer D further on; the experts it names there and
    /// that only the file holds are read in the drive's idle time. `early` starts one such read into a RAM place, never one of `busy`
    /// (experts of `layer`); it counts as used now, or the next such read would take its place before the layer comes. False when it
    /// is at hand or on its way, or nothing is free.
    static int lab_early();
    /// lab: LAB_GHOST=1: while a layer waits for the file, the cards go on without the missing experts, only to learn what the next
    /// layers will ask for (`peek`: where the experts are, nothing stamped or read); those are read by `early`.
    static bool lab_ghost();
    static bool looks_ahead() { return lab_early() > 0 || lab_ghost(); }
    void peek(int layer, const int32_t* ids, int k, Lookup& lk);
    /// Whether every read of the last lookup has landed; reads ahead go on from then.
    bool reads_landed() const;
    bool early(int layer, int expert, const int32_t* busy = nullptr, int n_busy = 0, int patient = 0);
    /// lab: LAB_FORESEE: the same for a layer further on (`patient` 1; 2: for the layers that run first): the read makes way for every read a layer waits for.
    bool at_hand_or_coming(int layer, int e) const;
    void note_wait(double ms);    ///< lab: a layer has waited so long for what the last read_misses asked for
    int guests_moving() const;    ///< lab: LAB_SEE_GUESTS: copies to guest places on their way
    int64_t guests_in() const { return guests_in_; }
    bool in_ram_only(int layer, int e) const { return res_[(size_t) layer * n_expert_ + e] < 0 && pinned(layer, e); }
    void land_reads() { later_land(false); }   ///< what was read ahead and has landed counts from now on
    /// ... and one that is at hand and will likely be asked for in this window: nothing takes its place before that.
    /// `ahead`: this store's part of the window has not begun (begin_token), its lookups are still to come.
    void keep_for_now(int layer, int e, bool ahead, int windows = 1) { uint64_t& s = stamp_[(size_t) layer * n_expert_ + e]; s = std::max(s, tick_ + (ahead ? (uint64_t) (n_layers_ * windows) : 0)); }
    /// lab: LAB_GUESTS=N: N places of the card beside its slots, for experts that RAM holds and a look ahead has named: they are copied
    /// there while a layer waits for the file, and the card computes them instead of the processor when their layer comes. An expert is the
    /// same bytes wherever it stands, so nothing else changes.
    static int lab_guests();
    void invite(int layer, int expert);
    void invite_landed();   ///< the experts read ahead that have landed in RAM meanwhile
    /// lab: the experts a look ahead found at hand stay until the layer comes.
    void touch(int layer, const int32_t* ids, int k) {
        for (int i = 0; i < k; ++i)
            if (ids[i] >= 0 && ids[i] < n_expert_) stamp_[(size_t) layer * n_expert_ + ids[i]] = tick_;
    }
    /// lab: LAB_WARM=N (with LAB_EARLY=1 and LAB_CPU_GROUPS=1): up to N experts of the next layer that only RAM holds and that its router names one layer early
    /// are read into the processor's cache between two batches. `warm` puts one on the list, `warm_start` begins once the layer's own batch is done; the
    /// next batch ends it. A wrong guess costs nothing but the read.
    static int lab_warm() {
        static const int n = [] { const char* v = std::getenv("LAB_WARM"); return v != nullptr ? std::atoi(v) : 0; }();
        return n;
    }
    bool warm(int layer, int expert, int list = 0) {
        if (res_[(size_t) layer * n_expert_ + expert] >= 0 || !pinned(layer, expert)) return false;
        pool_->warm_expert(fmt_[(size_t) layer], blob_of(layer, expert), list);
        return true;
    }
    bool cpu_batch_active() const { return cpu_batch_active_; }   ///< a batch of this store is at work: started, not finished
    void warm_start(int list = 0) {   ///< `list`: the card's: the halves of a token on both cards each have their own (LAB_PIPE)
        if (lab_warm() > 0 && pool_ && pool_->groups() > 1) pool_->warm_start(list);
    }
    bool at_hand(int layer, int expert) const { return res_[(size_t) layer * n_expert_ + expert] >= 0 || pinned(layer, expert); }
    void learn(int layer, const int32_t* wants, int n, const int32_t* ids, int k);
    /// lab: LAB_PROMPT_HEAT=H: a prompt's own choices of experts count (half forgotten after H of its tokens), and the RAM tier takes
    /// the experts that have the most of it while the prompt reads them from the file anyway, so that the reply finds them. 0: off.
    static double prompt_heat();
    int64_t lab_at_hand(int* hottest = nullptr) const;   ///< lab: how many different experts the card and RAM hold; `hottest`: how many % of them the prompts' heat would choose
    void heat_add(int layer, const int32_t* ids, int n_tokens, int k, const uint8_t* marks = nullptr);   ///< `marks` [token]: a chat's mark
    static bool heat_all();
    void heat_age(int layer);
    float heat_of(int layer, int e) const { return heat_.empty() ? 0.0f : heat_[(size_t) layer * n_expert_ + e]; }
    /// The exchange that is worth it: `in` are file experts, `out` as many RAM experts with less heat that make room (one a card
    /// holds as well first), the hottest and the coldest first.
    void heat_plan(int layer, std::vector<int32_t>& in, std::vector<int32_t>& out) const;
    /// `in` takes the place of `out`: the caller fills the returned bytes before anything reads them.
    uint8_t* heat_take(int layer, int in, int out);
    /// The same for the card's slots: `in` are experts that are not on the card, in RAM or not; heat_take_card gives the slot's device address.
    void heat_plan_card(int layer, std::vector<int32_t>& in, std::vector<int32_t>& out) const;
    uint8_t* heat_take_card(int layer, int in, int out);
    /// lab (LAB_COLDEST): the expert that leaves memory for a new one: the coldest of card and RAM together, among those `free` allows. One that both hold leaves RAM first (twice).
    struct Coldest {
        int expert = -1;
        bool on_card = false, twice = false;
        float heat = 0.0f;
    };
    Coldest heat_coldest(int layer, const std::vector<uint8_t>& free, bool card_only) const;
    /// lab: `in` (in RAM) and `out` (on the card) change places: out's bytes go from `slot` to `place`, then in's into `slot`. False: not possible.
    bool heat_swap(int layer, int in, int out, uint8_t*& slot, uint8_t*& place);
    /// The held experts' recency follows the heat, so the coldest leave first when the reply starts.
    void heat_stamp(int layer);
    /// The recency of `n` experts of a layer, for stamp_rows to give back.
    void stamps_of(int layer, const int32_t* experts, int n, uint64_t* out) const;
    /// After the layer's lookup of the window's experts `seen` (their recency before it: `before`): an expert's recency is
    /// the last of the `keep`-marked rows of `ids` ([rows][k]) that chose it, and unchanged when none did, so it follows
    /// the order of the rows kept and not how they were grouped into windows.
    void stamp_rows(int layer, const int32_t* ids, int rows, int k, const uint8_t* keep, const int32_t* seen, int n_seen,
                    const uint64_t* before);
    /// The reads the last lookup started have landed.
    bool await_reads(std::string& err);
    /// Run the reading experts on the CPU as each blob lands. `start`/`tok`/`row` are null for single-token decode.
    bool run_reading_cpu(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                         float* rows, std::string& err);
    /// The CPU's share: the experts of `lk` without a device blob, over the activation `x` (n_embd floats, host).
    /// Row i of `rows` (n_embd floats each) gets expert i's output. Started here, it runs on the pool's workers while
    /// the caller launches the GPUs' shares; finish_cpu joins it. `lk` and `rows` stay as they are until then.
    /// `reading` picks the experts being read instead of the others: they start once finish_cpu and await_reads returned.
    void start_cpu(int layer, const float* x, const Lookup& lk, float* rows, bool reading = false);
    /// The same over a window: `x` holds a row per token and each expert i runs over the rows `use[i]` names, into those
    /// rows of `rows`.
    void start_cpu_window(int layer, const float* x, const Lookup& lk, const Use* use, float* rows, bool reading = false);
    /// The same over a window of up to kMaxRows rows: expert i runs over the entries [start[i], start[i + 1]), entry j being
    /// token tok[j]'s row and output row row[j]. An expert of more rows than a CPU job takes is several jobs of one blob.
    void start_cpu_rows(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row, float* rows,
                        bool reading = false);
    void finish_cpu();
    /// lab (LAB_PLAN_LATE with two windows in flight): while on, start_cpu_rows hands its batch to a thread of its own, which gives the pool back as soon as it is done;
    /// finish_cpu waits for it. Without it the pool belongs to this tier until finish_cpu, for a layer or so, and the other card's work waits.
    void cpu_aside(bool on) { aside_ = on; }
    /// The promotions' copies, and the second card's exchanges, wait for the bus to idle: mark_gap notes the point of
    /// `main` (a layer's sum) they start behind, and pump issues up to `pieces` promotion pieces there (and at most
    /// core::policy::kPeerGapPieces exchange pieces on the second card's bus), after the next launches went out (the next
    /// layer's head; at the window's end, its output), so they do not take the host memory's bandwidth from the CPU's
    /// share and the bus copies of a layer's misses. A copy queued after them on another stream (a layer's bus fetch)
    /// waits for one piece at most. With `layer` >= 0 (called before the layer's lookup) that layer's queued copies first
    /// go out whole and land.
    void mark_gap(cudaStream_t main, bool coming = false);   ///< coming: copies may be queued after this call
    void pump(int layer, int pieces);
    /// `layer`'s queued copies (promotions, second card moves) go out whole once `ev` (an event of any card) is reached:
    /// a model whose windows read the places from tables of their own, which keep the experts where they were until
    /// the copies land, issues them behind the layer's experts in the next window and lands them (settle) after it.
    void issue_after(int layer, cudaEvent_t ev);
    static constexpr int kAllPieces = 1 << 20;
    /// Starts the bus copy of the pinned misses of `lk` beyond the CPU's half (core::policy::bus_count) into the VRAM tier; those
    /// experts get a device blob in `lk`, marked `fetched`, so the GPU computes them while the CPU does the rest. With a
    /// second card, core::policy::peer_bus_count of them cross its own link into its scratch slots instead (`peer`, marked
    /// `fetched`); their VRAM tier copies follow off the token path. How many the main card's link started; `await_fetch`
    /// makes `main` wait for them. A direct file fetch also marks cold CPU misses in `reading`: wait
    /// with await_reads() and finish the CPU batch before the next lookup reuses the staging ring.
    int fetch(int layer, Lookup& lk, const Use* use = nullptr);
    /// fetch over a window of up to kMaxRows rows: expert i has the rows [start[i], start[i + 1]) of the window's entries.
    int fetch_rows(int layer, Lookup& lk, const int* start);
    bool await_fetch(cudaStream_t main, std::string& err);
    /// Marks the point on `main` after which the last fetch()'s non-evicting scratch slots may be overwritten by a
    /// subsequent layer's fetch(). No-op when fetch_scratch is 0 or the last fetch used no scratch slot.
    void release_fetch(cudaStream_t main);
    /// Queues the pinned misses the CPU computed that missed before within kPromoteWindow tokens for a copy into the
    /// VRAM tier (side stream, off the token path, in pieces).
    void promote(int layer, const Lookup& lk);

    /// The copies under way land: every expert is in its place. A prompt reads the places, so it comes first.
    void settle();
    /// Where a resident copy of (layer, e) lives: a main card slot, a second card slot or the pinned RAM tier; all null
    /// when only the file has it. Read-only: no stamp, no promotion.
    struct Source {
        const uint8_t* dev = nullptr;
        const uint8_t* peer = nullptr;
        const uint8_t* pinned = nullptr;
    };
    Source locate(int layer, int e) const;
    /// The expert at a position in this layer's startup profile, for read-ahead only.
    int ranked(int layer, int r) const;
    /// The host bytes of (layer, e): its RAM place (possibly pageable), else the mapped file when it holds experts; null when
    /// neither has it (it is on a card).
    const uint8_t* host_blob(int layer, int e) const;
    /// The RAM bytes of (layer, e) only when the tier has confirmed CUDA pinning for that layer, else null.
    const uint8_t* pinned_blob(int layer, int e) const;
    /// The first second card (null without any): for "is there a second card" questions; per-layer work takes peer_for.
    core::PeerExperts* peer() const { return peers_.empty() ? nullptr : peers_[0].get(); }
    /// The second card that holds `layer`'s second-card homes (each card owns a block of layers), or null.
    core::PeerExperts* peer_for(int layer) const {
        return (peers_.empty() || layer < 0 || (size_t) layer >= layer_card_.size())
                   ? nullptr
                   : peers_[(size_t) layer_card_[(size_t) layer]].get();
    }
    /// Every second card, in block order (for work each card does once, such as loading kernel modules).
    const std::vector<std::unique_ptr<core::PeerExperts>>& peers() const { return peers_; }
    /// Index into `peers()` for `layer`, or -1 without peers.
    int peer_card_index(int layer) const { return peers_.empty() ? -1 : layer_card_[(size_t) layer]; }
    /// The second card holding (layer, e) now (an index into peers()), or -1 when none does. With split homes it differs
    /// by expert within a layer; peer_card_index(layer) is then only the layer's prompt-share card.
    int home_card(int layer, int e) const;
    /// The split of every layer's second-card homes over the cards (empty without one: blocks of layers).
    const core::policy::PeerSplit& peer_split() const { return split_; }
    /// Measured PCIe/SM rates for `layer`'s peer card, or null when no peer owns `layer`.
    const prefill::ShareRates* share_rates_for(int layer) const {
        return (size_t) layer < rates_.size() ? &rates_[(size_t) layer] : nullptr;
    }
    /// VRAM to keep free on the zero-based peer in peers().
    uint64_t peer_reserve_bytes(size_t peer) const { return (uint64_t) s_.peer_reserve_for(peer) << 20; }
    /// Number of peer homes per layer (0 without peers) and whether v8 compact per-expert peer slots are active.
    int peer_homes() const { return homes_.peer; }
    /// Main card homes per layer (the same in every layer).
    int main_card_homes() const { return homes_.main; }
    /// The tables `locate` and `host_blob` answer from: each [layer * n_expert + e]'s card slot (or -1) and pinned RAM slot
    /// (or -1), and whether the tier failed. A model that keeps its own view of the places compares them with the copy
    /// it took when it last rebuilt that view.
    const std::vector<int32_t>& residency_table() const { return res_; }
    const std::vector<int32_t>& ram_table() const { return ram_idx_; }
    bool tier_failed() const { return tier_failed_; }
    bool reads_open() const { return reads_.is_open(); }
    bool peer_compact() const { return peer_compact_; }
    /// The first second card's share of a prompt chunk's experts; null without a second card.
    prefill::PeerShare* peer_share() const { return shares_.empty() ? nullptr : shares_[0].get(); }
    /// The share of `layer`'s prompt experts, opened on peer_for(layer)'s card; null without a second card.
    prefill::PeerShare* share_for(int layer) const {
        return shares_.empty() ? nullptr : shares_[(size_t) layer_card_[(size_t) layer]].get();
    }
    /// Releases any temporary peer-side prompt reduction buffers across all second cards.
    void release_peer_reduce();
    /// Of a prompt layer's experts in pinned RAM (`ram_rows`, in the order the second card takes them), how many the second
    /// card computes beside its own experts' `peer_rows`, against the main card's `main_rows` and bus bytes `main_bytes`, at
    /// the layer's prices (prefill::peer_take). In a ringed chunk of `tokens` rows the main card's link reads ahead while
    /// the layer's attention runs, `pre_route_cycles` main card SM-cycles a row.
    int peer_take(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                  int tokens, double pre_route_cycles) const;
    kernels::cpu::ExpertPool* pool() const { return pool_.get(); }
    /// The pool itself, shared: a second tier opens with ExpertTierSpec::shared_pool set to this and joins it (the
    /// split's two cards run one CPU worker budget).
    const std::shared_ptr<kernels::cpu::ExpertPool>& pool_shared() const { return pool_; }
    const kernels::cpu::NativeFmt& fmt(int layer) const { return fmt_[(size_t) layer]; }

    /// The VRAM slots open now, every layer's.
    int64_t slots() const { return live_base() + (int64_t) n_layers_ * ext_per_layer_; }
    /// The experts the GPUs hold now: the main card's (the caller's device) and each second card's slots and the VRAM their
    /// slots take; and the slots' sum, what the engine reports as its expert slots.
    struct CardSlots { int device = 0; int64_t slots = 0; uint64_t bytes = 0; };
    std::vector<CardSlots> slots_by_card() const;
    int64_t gpu_slots() const;
    /// The bytes of the pinned RAM tier's places, every layer's.
    uint64_t ram_bytes() const;

    /// The lossy routing flags (ExpertTierSpec::route_*) this tier applies: 0 when off, or when every expert is held by a
    /// GPU (attach switches them off then, as nothing would be skipped and a bonus for every expert changes a biased choice).
    int route_tail_skip() const { return route_tail_skip_; }
    float route_prior() const { return route_prior_; }
    bool route_lossy() const { return route_tail_skip_ > 0 || route_prior_ > 0.0f; }
    /// A decode window starts: the device table of the experts the GPUs hold now (a main card or second card slot) goes
    /// out on `stream` for the window's routers, the layers that changed since the last window. Copies that land during
    /// the window count from the next one. Only with route_lossy().
    void publish_held(cudaStream_t stream);
    /// lab: LAB_PLAN=1: a decode window that waits for no read is computed by what publish_held told the card at its start: the card finds its experts
    /// itself (card_addrs: [n_expert] the bytes' addresses, 0 where the card has none), and `lookup` with `published` gives the processor the rest, by the same table.
    static bool lab_plan();
    const unsigned long long* card_addrs(int layer) const { return addr_dev_ != nullptr ? addr_dev_ + (size_t) layer * n_expert_ : nullptr; }
    bool waits_for_reads() const;   ///< may a row of this window wait for the drive more than once in a while?
    void set_published(bool on) { published_ = on; }
    bool lab_still(int layer, int e, const uint8_t* bytes) const { return ram_idx_[(size_t) layer * n_expert_ + e] >= 0 && blob_of(layer, e) == bytes; }   ///< lab: does the expert still own the place it was computed from?
    std::string lab_where(int layer, int e, const uint8_t* bytes, bool on_card) const;   ///< lab: do these bytes equal the file's, and where does the tier think the expert is?
    bool published_in_ram(int layer, int e) const { return !held_pub_.empty() && held_pub_[(size_t) layer * n_expert_ + e] == 1; }   ///< does the card think so?
    /// `layer`'s held table as the routing kernels read it (empty without route_lossy()).
    kernels::ResidentTabs held_tabs(int layer) const;
    /// The tail skip's counters (basalt/kernels/route_lossy.hpp), device; null without route_lossy().
    unsigned long long* route_counts() const { return route_counts_; }
    /// n_embd zeros on the main card: the output row of a dropped entry.
    const float* zero_row() const { return zero_row_; }

    void report(const char* tag) const;
    void save_order() const;   ///< lab: LAB_ORDER_SAVE
    /// lab: LAB_AUTO: the part of the routed weight that the quick rules would have left out of the last windows, or did (a running mean over some ten of them, one window late), -1 when nothing was counted yet
    double quick_lost_of_late() const { return quick_lost_; }
    void set_quick(bool on) { quick_ = on; }                    ///< lab: LAB_AUTO: the quick rules hold from the next window on
    /// The routed experts so far: hits of the main card's slots, those plus the CPU's, a bus copy's or the second card's.
    int64_t hits() const { return hits_; }
    int64_t lookups() const { return hits_ + cpu_; }
    int64_t offloaded() const { return fetched_ + peer_hits_; }
    /// Of `offloaded`, the lookups whose expert a second card held; the rest are bus copies.
    int64_t peer_lookups() const { return peer_hits_; }
    /// Of the CPU's, those read from the file.
    int64_t file_lookups() const { return file_hits_; }
    /// True when every expert of every layer in this tier currently resides on the main card.
    bool all_on_main() const;
    /// The experts only the file holds.
    program::ExpertSpill spill() const;
    /// The tier's pairs (layer-major) with each one's home (core::ExpertHome) and its lookups since the last call (the first
    /// call starts counting them): what core::tier_map joins over a session's tiers into the server's one map.
    void expert_pairs(std::vector<uint8_t>& pair_home, std::vector<uint32_t>& lookups);

private:
    /// Per-stage GPU/layout probe shared by open() and open_split(); owns any temporary early VRAM guard.
    struct OpenProbe {
        Reserve reserve{};
        int device = 0;
        uint64_t one_each = 0, one_each_ram = 0, max_blob = 0, compact_ram_total = 0;
        uint64_t free_b = 0, ram_reserve = 0, eff_ram_reserve = 0, vram_floor = 0, unified_gpu_reserve = 0;
        uint64_t planned_vram_bytes = 0;
        bool unified = false, any_per_expert = false;
        int copies = 0, main_homes = 0, uniform_peer_slots = 0, peer_slots = 0;
        void* early_vram_guard = nullptr;
        std::vector<std::vector<uint64_t>> ranked_bytes;
        OpenProbe() = default;
        OpenProbe(const OpenProbe&) = delete;
        OpenProbe& operator=(const OpenProbe&) = delete;
        OpenProbe(OpenProbe&& o) noexcept;
        ~OpenProbe();
    };
    uint64_t homes_room(const OpenProbe& p, int homes) const;
    uint64_t main_homes_bytes(const OpenProbe& p, int homes) const;
    uint64_t homes_commit(const OpenProbe& p, int homes) const;
    uint64_t floor_credit(const OpenProbe& p, uint64_t beside) const;
    int copies_in(const OpenProbe& p, uint64_t room) const;
    int main_homes_in(const OpenProbe& p, uint64_t room) const;
    uint64_t cold_ram_bytes(int homed) const;
    int peer_compact_count(OpenProbe& p, const std::vector<int>& rank_offset) const;
    bool probe_open(const Reserve& reserve, float* h_rows, uint64_t planned_vram_on_dev, OpenProbe& p, std::string& err);
    bool finish_open(OpenProbe& p, core::policy::Homes homes, int ram_slots, int ram_cap, uint64_t avail,
                     uint64_t usable, uint64_t eff_ram_reserve, uint64_t tier_extra, uint64_t est_ram_bytes,
                     bool ram_given, bool log_ram_floor, bool commit_short, core::LoadPlan& reads, std::string& err);
    bool plan_ext(std::string& err);
    bool reopen_base(int64_t n, std::string& err);
    /// A slot's copy on its way. `out` >= 0: the home it replaces is on its way to RAM place `place`.
    struct Pending {
        int layer, expert, slot, event;
        int out = -1, place = -1;
        bool kept = false;   ///< lab: LAB_SWAP: `out` goes to a place in RAM that another expert gave up
    };
    /// A promotion whose copies wait for an idle bus: the home's bytes out to `home_to` (on the out stream), then `src`
    /// into `dst` once they are out.
    struct Queued {
        Pending p;
        uint8_t* dst;
        const uint8_t* src;
        uint8_t* home_to;
        uint64_t bytes, home_bytes, off = 0, home_off = 0;
    };
    /// `in` on its way into the second card's `slot`, its pieces waiting for an idle bus; `out`, which held it, on its
    /// way to RAM place `place`: the slot's bytes out to `to` first, then `from` in.
    struct PeerMove {
        int layer, in, out, slot, place;
        uint8_t* to;
        const uint8_t* from;
        uint64_t in_bytes, out_bytes, out_off = 0, in_off = 0;
        int64_t in_mark = -1;   ///< the second card's mark behind its last piece
        int card = 0;           ///< the second card the slot is on
    };
    /// Issues what is left of `layer`'s queued copies (>= 0), then up to `pieces` pieces of the others, oldest first:
    /// the main card's and the second card's.
    void issue(int layer, int pieces);
    void issue_peer(int layer, int pieces);
    /// The copies queued for `layer` (or every layer) land: the experts take their places.
    void land(int layer);
    void land_all();
    void apply(const Pending& p);
    void apply(const PeerMove& m);
    /// A layer split's stage: each stage opens a tier of its own on the card that runs its layers.
    bool split_stage() const { return s_.profile_layers > 0 && peers_.empty(); }
    bool load_ram(core::LoadPlan& reads, std::string& err);
    bool land_ram(std::string& err);
    /// lab: LAB_SPREAD=1: at the start the card holds the first experts of the routing order and RAM the next ones, instead of the
    /// same ones twice (the file is the last tier, no fixed places on the card).
    bool spread(std::string& err);
    bool open_share(size_t card, std::string& err);
    void tune_share(size_t card);
    void fill_share_rates();
    // model::PeerHooks: each second card's plain slots and prompt share, the blocks dealt by the rooms they leave
    bool peer_card(size_t card, int device, std::string& err) override;
    uint64_t peer_room(size_t card) const override;
    model::PeerSpec peer_spec() const override;
    bool peer_place(const model::PeerPlacement& p, std::string& err) override;
    std::string peer_main() const override;
    float* peer_rows_ = nullptr;            ///< the mapped rows the second cards share with the CPU pool, while open() runs
    int main_homes_ = 0;                    ///< the homes the main card can hold, while open() runs
    bool load_rank(std::string& err);
    /// `n` copies in each layer, or with `base_shares` each layer's base arena share (base_n).
    bool seed_copies(int64_t n, bool base_shares = false);
    void seed_copies_enqueue(int64_t n, bool base_shares);
    /// [layer] the experts a shrink, lend or lend_all took off the card that no restore has put back, the most recently used
    /// first; `recall` adds the owners of slots [lo, lo + n) of `layer` (call before they are cleared).
    std::vector<std::vector<int32_t>> recall_;
    void recall(int layer, int64_t lo, int64_t n);
    bool recalled() const;
    /// Fills each layer's empty slots with its recall_ experts, then with `ranked_too` the profile's order, and waits for
    /// the copies (a placement the next lookup sees whatever the timing).
    bool restore(bool ranked_too);
    void promote_pinned(int layer, const Lookup& lk, int i);
    void restore_enqueue(bool ranked_too);
    void refill_enqueue();   ///< lab: LAB_REFILL: slots left empty take the most recently used RAM experts
    bool bulk_place(int layer, int e, uint64_t stamp = 0);   ///< `stamp` 0: the next tick; else the recency the expert starts with
    bool place_with_reloc(int layer, int e, bool allow_base, uint64_t stamp = 0);
    bool rebalance_weighted_base(uint64_t& free_b, uint64_t room, std::string& err);
    bool resize_weighted_base(uint64_t& free_b, uint64_t room, std::string& err);
    bool base_ready();
    bool finish_bulk();
    bool pinned(int layer, int e) const { return ram_idx_[(size_t) layer * n_expert_ + e] >= 0; }
    /// A lead tier's expert only RAM homes (no second card holds it): a lend and a take-back favour its copy.
    bool ram_homed(int layer, int e) const { return !ram_home_.empty() && ram_home_[(size_t) layer * n_expert_ + e] != 0; }
    bool cuda_pinned(int layer) const {
        return layer >= 0 && (size_t) layer < ram_pins_.size() && ram_pins_[(size_t) layer].registered_bytes > 0;
    }
    /// Whether `layer` carries per-expert formats/sizes (from ExpertTierSpec::Layer or global expert_layout).
    bool has_per_expert(int layer) const;
    /// The layer's exact expert bytes: the sum of a v8 layer's per-expert sizes, else the slot size times the count.
    uint64_t layer_bytes(int layer) const;
    /// The blob's exact bytes, relative offset inside the layer, and absolute offset in the pack file.
    uint64_t blob_bytes_at(int layer, int e) const;
    uint64_t blob_rel_off_at(int layer, int e) const;
    uint64_t blob_off_at(int layer, int e) const;
    /// Pointer to expert `e`'s pinned RAM bytes in `layer` (compact offset or slot-strided place).
    uint8_t* ram_ptr(int layer, int e) const;
    /// v8: the CPU share of a per-expert layer, in jobs grouped by their format (the uniform path above stays untouched).
    /// `start` null: one entry per expert, token 0, output row i; else entries [start[i], start[i + 1)).
    void cpu_start_grouped(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                           float* rows, bool reading);
    /// Gives the file experts of `ids` the RAM places of the layer's least recently used pinned experts outside `ids`
    /// and starts reading them there; `reading[i]` marks those of `ids`.
    bool read_misses(int layer, const int32_t* ids, int k, bool* reading, std::string& err);
    const uint8_t* blob_of(int layer, int e) const;
    const uint8_t* slot_ptr(int32_t slot) const;
    uint64_t slot_total() const { return (uint64_t) (base_slots() + (int64_t) n_layers_ * ext_per_layer_); }   ///< slot numbers in use
    /// Copies (layer, e) from `src` into the least recently used free slot of the layer; the slot, or -1. With `homes_too`
    /// that slot may be a home's, when the layer has a free RAM place for it. `whole`: one copy, for a layer that waits
    /// on it; else pieces, which let a waited copy pass. With `later` the pieces wait in the queue for pump.
    int32_t claim(int layer, int e, const uint8_t* src, cudaStream_t stream, bool homes_too = false, bool whole = false,
                  bool later = false);
    /// The free slot of the layer's main card share that gives way first (the least recently used; with victim_half_life the
    /// least looked up, skipping experts this very lookup uses), or -1; `best` gets its last use (the current tick when
    /// every slot is in use by this lookup). When `need_bytes > 0`, only slots with capacity >= `need_bytes` qualify.
    int32_t oldest_slot(int layer, bool homes_too, uint64_t& best, uint64_t need_bytes = 0) const;
    /// Byte capacity of a main-card slot (exact multi-class size when base_cap_ is active, else layer max blob_bytes).
    uint64_t slot_cap(int layer, int32_t slot) const;
    /// Computes per-layer base slot counts (weighted by layer_weights when copies-only + weighted, else uniform per_layer).
    std::vector<int64_t> base_counts_for(int64_t per_layer, bool allow_weighted) const;
    /// One capacity class of a v8 mixed-rate layer's base VRAM slots (256B-aligned `cap`, `count` slots).
    struct SlotClass {
        uint64_t cap = 0;
        int64_t count = 0;
    };
    /// Plans a multi-class VRAM slot split for a v8 mixed-rate layer with `N` slots; falls back to uniform {{max_b, N}}.
    void plan_layer_classes(int layer, int64_t N, std::vector<SlotClass>& out) const;
    /// Total 256B-aligned VRAM bytes of a multi-class base arena with `per_layer` average slots per layer.
    uint64_t tiered_base_bytes(int64_t per_layer, bool allow_weighted = true) const;
    /// True iff any layer in this tier has per-expert v8 sizes.
    bool any_per_expert() const;
    /// Maximum average base slots per layer (<= cap) fitting into `free_b - room_reserve - floor_b` under multi-class sizing.
    int64_t fit_tiered_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap,
                             bool allow_weighted = true) const;
    /// Plans a multi-class slot split for `N` ext_ slots of a v8 mixed-rate layer (over the experts beyond homes_.main).
    void plan_ext_classes(int layer, int64_t N, std::vector<SlotClass>& out) const;
    /// Total 256B-aligned VRAM bytes of a multi-class ext_ arena with `ext_per_layer` slots per layer (plus kReadPast).
    uint64_t tiered_ext_bytes(int64_t ext_per_layer) const;
    /// Maximum ext_ slots per layer fitting into `free_b - room_reserve - floor_b` under multi-class sizing.
    int64_t fit_tiered_ext_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap) const;
    /// Least-used idle peer slot in `layer` (global slot index, or -1 if every slot is in use this tick).
    int32_t oldest_peer_slot(int layer, uint64_t& best_stamp, uint16_t& best_looks) const;
    /// Moves (layer, e) into the second card when peer promotion beats the main card by age, bandwidth, and load.
    bool move_to_peer(int layer, int e, const uint8_t* src);
    /// Background swap of one hot expert across main and peer when `layer` has sustained load skew.
    void rebalance_peer(int layer, const int32_t* ids, int k);
    /// Memory bandwidth (GB/s) of the main card and the peer owning `layer` (0 when unknown).
    void peer_bandwidths(int layer, double& main_gbps, double& peer_gbps) const;

    const ExpertTierSpec s_;
    core::ExpertCache cache_;
    int device_ = -1;                       ///< CUDA device open() bound this tier's primary cache to (-1 before open)
    int n_layers_ = 0, n_expert_ = 0;
    int64_t per_layer_ = 0;                 ///< VRAM slots per layer in the base arena (their mean, with layer_weights)
    int64_t base_layer_cap_ = 0;            ///< optional cap on weighted base slots so base_n(l) + ext_n_ <= n_expert_
    std::vector<int64_t> base_lo_;          ///< [layer] its first base arena slot; [n_layers] the arena's size
    /// The base arena's layout for `per_layer` slots a layer on average: the layers' shares (set_base), each layer's, all.
    void set_base(int64_t per_layer);
    int64_t base_n(int layer) const { return base_lo_[(size_t) layer + 1] - base_lo_[(size_t) layer]; }
    int64_t base_slots() const { return base_lo_.empty() ? 0 : base_lo_.back(); }
    /// Opens the base arena for `per_layer` slots a layer on average (set_base), segmented with ExpertTierSpec::lend_segment.
    bool open_base(int64_t per_layer, std::string& err);
    /// With a segmented arena: [base slot] its place in the arena, each layer's k-th slot at depth (k + 1/2) / base_n, so
    /// cutting the arena's tail leaves every layer a prefix of its slots in proportion to its share. Empty: the slot's own.
    std::vector<int32_t> phys_;
    /// [base slot] byte capacity of each base slot when multi-class mixed-rate VRAM sizing is active (empty = uniform max_blob).
    std::vector<uint64_t> base_cap_;
    /// With a segmented arena: [layer] its base slots mapped now (a prefix); empty without one (all of base_n).
    std::vector<int64_t> live_;
    int64_t live_n(int layer) const { return live_.empty() ? base_n(layer) : live_[(size_t) layer]; }
    int64_t live_base() const;
    void count_live();
    /// Moves the most recently used experts of each layer into its first keep[layer] base slots and clears the rest.
    void keep_hottest(const std::vector<int64_t>& keep, const uint8_t* save_end, int staged_layers);
    core::ExpertCache ext_;                 ///< extra slots; a direct prompt may keep a mapped prefix
    int64_t ext_per_layer_ = 0;             ///< slots each layer owns in `ext_`
    // During a prompt: pair -> retained physical slot. During decode: logical extension slot -> physical slot.
    std::vector<int32_t> kept_direct_, direct_phys_;
    void shrink_ext(int64_t keep_bytes);
    bool open_extension(const std::vector<int64_t>& sizes, std::string& err);
    /// [ext slot] byte capacity of each ext_ slot when multi-class mixed-rate sizing is active (empty = uniform max_blob).
    std::vector<uint64_t> ext_cap_;
    bool ram_queued_ = false;               ///< the RAM tier's reads are in the start's pass
    std::chrono::steady_clock::time_point ram_t0_{};
    int64_t ext_n_ = 0;                     ///< the slots per layer `grow` opens in `ext_`: planned at the start (and by replan)
    int64_t exact_per_layer_ = 0;           ///< an exact --expert-cache, per layer; 0 when auto
    std::vector<const uint8_t*> lent_copies_;   ///< [layer * n_expert + e] displaced copies in the mapped tail
    uint64_t lent_bytes_ = 0;              ///< the arena's mapped tail on loan as scratch
    int64_t lent_per_layer_ = 0;            ///< base slots given up by lend_all(), 0 when none
    int64_t planned_per_layer_ = 0;         ///< the base slots a reclaim opens again when they fit (the largest lent)
    std::vector<int32_t> res_;              ///< [layer * n_expert + e] VRAM slot or -1
    std::vector<uint64_t> stamp_;           ///< [layer * n_expert + e] last use
    std::vector<uint16_t> looks_;           ///< [layer * n_expert + e] lookups, halved every victim_half_life tokens (empty when 0)
    std::vector<int32_t> owner_;            ///< [slot] expert it holds or is receiving, or -1
    std::vector<uint8_t> busy_;             ///< [slot] a promotion is copying into it
    struct BulkPending {
        int layer = 0;
        int expert = 0;
        int32_t slot = -1;
    };
    std::vector<BulkPending> bulk_pending_; ///< whole-expert bulk copies queued on copy_stream_ by restore/seed_copies
    bool bulk_late_ = false;                ///< lab: LAB_BULK_LATE: the refill behind a prompt is on its way while the reply runs
    cudaEvent_t bulk_ev_ = nullptr;         ///< lab: behind its last copy
    std::vector<uint8_t> bulk_src_;         ///< lab: [layer * n_expert + e] its RAM place is the source of such a copy
    void poll_bulk();
    struct D2dPending {
        int layer = 0;
        int expert = 0;
        int32_t src_slot = -1;
        int32_t dst_slot = -1;
    };
    std::vector<D2dPending> d2d_pending_;   ///< D2D slot relocations queued on copy_stream_ for multi-class bin-packing
    bool base_zero_pending_ = false;        ///< base arena zeroed on stream 0, not yet synced against copy_stream_
    bool ext_zero_pending_ = false;         ///< ext_ arena memset queued on copy_stream_ awaiting sync
    bool bulk_submit_failed_ = false;
    bool tier_failed_ = false;              ///< a failed zero/drain could not be recovered safely
    std::vector<Pending> pending_;          ///< issued copies not landed yet
    std::vector<Queued> queue_;             ///< promotions not yet fully issued, oldest first
    std::vector<PeerMove> peer_moves_;      ///< second card exchanges not landed yet, oldest first
    std::vector<int32_t> peer_owner_;       ///< [second card slot] expert it holds or is receiving
    std::vector<float> ema_main_;           ///< [layer] smoothed main-card hits per window (non-empty with peers)
    std::vector<float> ema_peer_;           ///< [layer] smoothed peer-card hits per window (non-empty with peers)
    std::vector<uint32_t> ema_obs_;         ///< [layer] lookup observations since start / prompt reset
    std::vector<cudaEvent_t> events_;       ///< [event] behind a copy's last piece in
    std::vector<cudaEvent_t> out_events_;   ///< [event] behind the last piece out of the home a promotion replaces
    std::vector<int> free_events_;
    int claims_ = 0;                        ///< copies claimed since the last begin_token (at most claim_cap_)
    int claim_cap_ = 0;                     ///< what this window may claim
    std::atomic<int> window_tokens_{1};     ///< the rows of the window being fetched (begin_token), at least one
    /// [bus_regime] the bus's share of the misses (core::policy::kBusShare*): where the PCIe bus(es) and the CPU experts
    /// split a window, learned without a sync from finish_cpu's non-blocking query of fetch_ev_ (and peer fetch_ev_)
    std::atomic<float> bus_share_[core::policy::kBusRegimes] = {{core::policy::kBusShareInit}, {core::policy::kBusShareInit}};
    /// [bus_regime] paired CPU+bus observations the share has learned from (the fast ramp's first kBusShareFastObs).
    std::atomic<uint32_t> bus_obs_[core::policy::kBusRegimes]{};
    /// Multi-miss layers that sent every miss over the bus, counted to re-probe the split every 32nd one.
    std::atomic<uint32_t> bus_probe_tick_{0};
    std::atomic<bool> fetch_active_{false}; ///< the last fetch started bus copies; finish_cpu observes their events once
    bool fetch_main_ = false;               ///< the last active fetch recorded fetch_ev_ on the main card
    core::PeerExperts* fetch_peer_ = nullptr; ///< the last active fetch started copies on this peer card (or null)
    cudaStream_t copy_stream_ = nullptr;    ///< promotions, off the token path
    cudaStream_t out_stream_ = nullptr;     ///< the homes they replace, out to RAM beside them
    cudaStream_t fetch_stream_ = nullptr;   ///< copies a layer waits for (high priority)
    cudaEvent_t fetch_ev_ = nullptr;
    cudaEvent_t fetch_done_ev_[2] = {nullptr, nullptr}; ///< recorded on main after each scratch bank is consumed
    uint8_t* fetch_scratch_ = nullptr;      ///< non-evicting flat byte-packed scratch arena (1 or 2 banks, allocated in attach())
    uint64_t fetch_scratch_bank_bytes_ = 0; ///< usable byte capacity per bank (256-byte aligned)
    uint64_t fetch_scratch_max_blob_ = 0;   ///< largest aligned layer blob_bytes (for attach() sizing)
    int fetch_scratch_banks_ = 0;           ///< 0 (off), 1 (single-buffered), or 2 (double-buffered)
    int fetch_scratch_bank_ = 0;            ///< active bank for current fetch() -> release_fetch()
    bool fetch_scratch_used_ = false;
    bool fetch_scratch_released_[2] = {false, false};
    cudaEvent_t gap_ev_ = nullptr;          ///< the main stream's point the pumped pieces start behind
    bool gap_marked_ = false;               ///< gap_ev_ was recorded for the next pump
    uint64_t tick_ = 0;
    uint64_t one_each_ = 0, reserve_ = 0, modules_ = 0;
    uint64_t start_floor_ = 0, free_floor_ = 0;
    int64_t cap_per_layer_ = -1;            ///< --expert-cache or the diagnostic's slots per layer, -1 when neither

    std::vector<core::RamAllocation> ram_allocations_;
    std::vector<core::RamPin> ram_pins_;    ///< [layer] what each span's pin got
    std::vector<uint8_t*> ram_;             ///< [layer] cover_ + 1 pinned expert slots (or exact compact bytes when ram_compact_[layer])
    std::vector<uint8_t> ram_compact_;      ///< [layer] 1 when v8 compact packing is active for this layer (homes_.file == 0)
    std::vector<uint64_t> ram_compact_span_;///< [layer] exact byte span of compact-packed RAM experts in this layer
    std::vector<uint64_t> ram_compact_off_; ///< [layer * n_expert + e] byte offset in ram_[layer] when ram_compact_[layer]
    core::policy::Homes homes_;
    std::vector<int32_t> rank_;             ///< [layer * n_expert + rank] expert; empty: the file's order
    int cover_ = 0;                         ///< experts per layer in the RAM tier
    int ram_places_ = 0;                    ///< RAM places per layer the load holds for the lead copies (past the RAM head); 0: none
    bool lead_on_ = false;                  ///< a lead-copies tier: the copy slots fill from RAM, so no extra slots open beside the prompt workspaces
    std::vector<uint8_t> ram_home_;         ///< [layer * n_expert + e] 1 for an expert only RAM homes, in a lead tier; else empty
    std::vector<int32_t> ram_idx_;          ///< [layer * n_expert + e] pinned slot or -1
    std::vector<int32_t> spare_;            ///< [layer] pinned slot free for a home leaving the main card, or -1
    std::vector<uint64_t> last_miss_;       ///< [layer * n_expert + e] token + 1 of the last miss
    uint64_t token_ = 0;
    platform::MappedFile file_;             ///< the experts section
    core::FileReads reads_;                       ///< open when the file holds experts and the RAM tier caches them
    std::vector<core::FileReads::Blob> blobs_;    ///< the reads of the last lookup
    FileReads::ReadState read_states_[kMaxK] = {};
    int read_index_[kMaxK] = {};                 ///< lookup entry -> blob in the current batch (duplicate picks share a blob)
    int read_experts_[kMaxK] = {};               ///< blob -> expert, for invalidating failed reads
    int read_layer_ = 0;
    std::vector<std::vector<int32_t>> vacant_ram_; ///< failed reads' RAM places, available for another demand read
    std::vector<uint16_t> uses_;            ///< [layer * n_expert + e] CPU uses toward a promotion, with reads_ open
    int64_t read_ = 0;                      ///< experts read into the RAM tier or direct staging ring
    struct Later {                          ///< lab: one read behind the decode; the expert gets its place when it landed
        core::LabQueueReads::Job job;
        int layer = -1, expert = -1;
        int32_t slot = -1;
        bool by_map = false;                ///< a learned map named it (LAB_FORESEE)
    };
    std::vector<std::unique_ptr<Later>> later_;
    std::unique_ptr<core::LabQueueReads> later_reads_;   // after later_: it ends first
    /// lab: LAB_POOL=1: the layers share the RAM places, so that a layer with more need holds more experts; the one that was used longest
    /// ago in any layer leaves. A place is then `span_` * the layer whose span holds it + its slot there (0: each layer has its own).
    int32_t span_ = 0;
    /// lab: LAB_LAND=1: a RAM place has 4 KB more, and an expert lies in it at the same distance from a 4 KB border as in the file: the drive
    /// writes it there itself, without the copy out of a buffer that every read needed (an expert is 1687.5 blocks of 4 KB)
    uint64_t slack_ = 0;
    uint64_t ram_stride(int layer) const {
        const uint64_t b = s_.layers[(size_t) layer].blob_bytes;
        return slack_ > 0 ? (b + slack_ - 1) / slack_ * slack_ + slack_ : b;
    }
    uint8_t* place_ptr(int layer, int32_t place, int e) const {
        const int home = span_ > 0 ? place / span_ : layer;
        return ram_[(size_t) home] + (size_t) (span_ > 0 ? place % span_ : place) * (size_t) ram_stride(home) + (slack_ > 0 ? (size_t) (blob_off_at(layer, e) % slack_) : 0);
    }
    void pool_open();
    /// A RAM place for an expert of `layer`: a vacant one or its victim's, never one of `busy` or the source of a copy on its way; -1: none.
    /// `busy_layer`: the layer `busy` are experts of (-1: `layer`).
    int32_t take_place(int layer, const int32_t* busy, int n_busy, bool keep_twice = false, int busy_layer = -1);
    /// lab: LAB_HOT=N: up to N experts the routing wanted and the lossy rule left out wait in a list; whenever a background read is free, the
    /// one used most of late (a count that halves every 128 tokens) is read next, whatever its layer.
    struct Wish {
        int layer = -1, expert = -1;
    };
    static int lab_hot();
    std::vector<Wish> wishes_;
    std::vector<uint8_t> wished_;            ///< [layer * n_expert + e] in wishes_
    std::vector<float> hot_;                 ///< [layer * n_expert + e] uses, as of token hot_at_
    std::vector<uint64_t> hot_at_;
    float hot_now(size_t id) const { return hot_[id] * std::exp2(-(float) (token_ - hot_at_[id]) / 128.0f); }
    void warm(size_t id, float by) { hot_[id] = hot_now(id) + by, hot_at_[id] = token_; }
    void learn_hot(int layer, const int32_t* wants, int n, const int32_t* ids, int k);
    /// lab: LAB_RULE (research-moe/math/README.md). 1: which expert leaves RAM and which wish is read first go by the squares of the weights it was
    /// chosen with in the last 32, 128 and 512 tokens (by its place among the choices, whose squares are known on average). 2: by its uses, for a
    /// tier that leaves nothing out. Both: an expert moves to a card only when it was used LAB_RULE_UP times (4) as often of late as the one that
    /// has to leave there, the least used of the layer.
    std::vector<std::array<float, 3>> sq_;   ///< [layer * n_expert + e] the squares, as of token sq_at_
    std::vector<uint64_t> sq_at_;
    static float old(int half, uint64_t tokens);   ///< what a count is worth after `tokens`: half: 0, 1, 2 for a half-life of 32, 128, 512
    float worth(size_t id) const;
    bool only_cold_ = false;    ///< lab: LAB_SWAP: take_place gives up nothing that this window has asked for
    int64_t swapped_ = 0, not_kept_ = 0;
    float least_gain_ = 0.0f;   ///< lab: take_place gives up nothing worth this or more (0: whatever is worth the least)
    int64_t not_worth_ = 0;
    bool earns_card(int layer, int e) const;

public:
    static int lab_rule();
    /// A window's choices [n_tokens][k], the heaviest first, whether they were computed or not (-1: not known). `reach`: how likely each row counts.
    void note_choices(int layer, const int32_t* ids, int n_tokens, int k, const float* reach);

private:
    uint32_t care_rows_ = 0;
    float care_fast_ = -1.0f, care_slow_ = -1.0f, row_waits_[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    int64_t learned_ = 0, unlearned_ = 0;
    Later* early_[kMaxK] = {};               ///< [read of the last lookup] the early read it waits for (their entries are the last ones)
    int n_early_ = 0;
    std::vector<uint8_t> named_;             ///< [layer * n_expert + e] read early and not asked for yet
    int64_t early_reads_ = 0, early_used_ = 0, early_met_ = 0;
    struct { long n = 0, experts = 0; double ms = 0; } wait_[3];   ///< lab: waits for the drive: for an expert nobody had named, for one a learned map had named (late), for one a look ahead had named
    std::vector<float> wait_by_;   ///< lab: [layer * 2 + (0: nobody had named it, 1: somebody had)] ms
    struct Guest {                          ///< lab: a guest place: whose bytes it holds, for which token, and the event behind its copy
        int layer = -1, expert = -1;
        uint64_t token = 0;
        cudaEvent_t in = nullptr;
    };
    std::vector<Guest> guests_;
    uint8_t* guest_mem_ = nullptr;
    uint64_t guest_stride_ = 0;
    size_t guest_next_ = 0;
    cudaStream_t guest_stream_ = nullptr;
    int64_t guests_in_ = 0, guests_met_ = 0, guests_late_ = 0;
    void guests_open();
    void guests_close();
    /// The place that holds the expert, landed (with `keep` it stays until the token is through its layer); null: none.
    const uint8_t* guest_at(int layer, int expert, bool keep);
    std::vector<uint64_t> heat_at_;         ///< lab: [layer] the token its heat stands at (LAB_HEAT_ALL)
    std::vector<float> heat_;               ///< lab: [layer * n_expert + e]
    int64_t heated_ = 0, heated_card_ = 0;
    void later_land(bool wait);
    bool lands_late() const;                   ///< lab: LAB_LAZY
    bool on_its_way(int layer, int e) const;   ///< lab: a copy of the expert to the card is queued or running
    uint64_t host_bytes_ = 0;               ///< what the model's host buffers took
    std::vector<std::unique_ptr<core::PeerExperts>> peers_;   ///< [card] the second cards, each holding blocks_'s layers
    std::vector<std::unique_ptr<prefill::PeerShare>> shares_; ///< [card] the prompt share on the same card
    std::vector<uint64_t> peer_init_room_;                    ///< [card] free peer VRAM before open_slots
    bool peer_compact_ = false;                               ///< true when peer slots use exact v8 per-expert sizes
    uint64_t peer_prefill_keep(uint64_t room) const {
        if (s_.peer_prefill_reserve_bytes == 0) return 0;
        return std::min<uint64_t>(s_.peer_prefill_reserve_bytes, room / 10);
    }
    core::policy::PeerBlocks blocks_;             ///< card c holds the second-card homes of layers [lo[c], hi[c])
    core::policy::PeerSplit split_;               ///< split homes: every card holds a share of every layer (else empty)
    /// The device address of (layer, e) on the second card holding it, or null.
    const uint8_t* peer_blob(int layer, int e) const;
    /// Peer rank n of `layer`: the card holding it and its slot in that card's own numbering.
    int peer_card_of(int layer, int n) const { return split_.on() ? split_.card[(size_t) n] : layer_card_[(size_t) layer]; }
    int32_t peer_local_of(int layer, int n) const {
        return split_.on() ? split_.local(layer, n) : core::policy::local_slot(blocks_, homes_.peer, layer, n);
    }
    std::vector<int> layer_card_;           ///< [layer] its card in peers_ / shares_
    std::vector<prefill::ShareRates> rates_;    ///< [layer]
    std::vector<kernels::cpu::NativeFmt> fmt_;   ///< [layer]
    std::vector<kernels::cpu::NativeFmt> fmt_at_;   ///< v8: [layer * n_expert + expert], empty for a uniform model
    std::shared_ptr<kernels::cpu::ExpertPool> pool_;   // the tier's own, or ExpertTierSpec::shared_pool with a layer split
    uint8_t* act_ = nullptr;                ///< the quantized activation the CPU jobs share, kMaxRows rows of act_stride_
    size_t act_stride_ = 0;                 ///< bytes per token's activation (native_act_stride)
    static constexpr int kMaxJobs = kMaxK + kMaxRows * 8 / kernels::cpu::MAXT;   ///< a window's experts, split in jobs of MAXT rows
    kernels::cpu::ExpertJobMulti cpu_jobs_[kMaxJobs];   ///< the CPU share started and not yet joined
    bool cpu_batch_active_ = false;         ///< true iff this tier's start_cpu* holds pool_'s batch gate
    bool aside_ = false, aside_active_ = false;   ///< lab: cpu_aside
    std::thread aside_thread_;
    std::atomic<uint32_t> aside_go_{0}, aside_done_{0};
    std::atomic<bool> aside_quit_{false};
    const kernels::cpu::NativeFmt* aside_fmt_ = nullptr;
    int aside_n_ = 0;
    void aside_start(const kernels::cpu::NativeFmt& f, int n);
    void aside_stop();

    int route_tail_skip_ = 0;
    float route_prior_ = 0.0f;
    bool sparse_down_ = false;
    bool init_sparse_down(std::string& err);
    bool init_mxfp4_sectors(int layers, std::string& err);
    bool open_route(std::string& err);
    void open_fetch_scratch(bool after_reclaim = false);
    void close_fetch_scratch();
    int fetch_impl(int layer, Lookup& lk, const Use* use, const int* start);

    // Unified-memory direct file->VRAM staging ring: bypasses the per-layer RAM LRU when file experts spill on a
    // unified-memory GPU by reading misses via FileReads into a small shared device-accessible host ring and copying
    // them inline on the caller's stream into permanent VRAM slots via copy_spans_sm.
    struct DirectPending {
        int layer = 0;
        int expert = 0;
        int32_t vram_slot = -1;
        int stage_slot = 0;
        uint64_t bytes = 0;
    };
    static constexpr int kStageSlots = 16;
    bool direct_vram_ssd_ = false;
    uint8_t* stage_buf_ = nullptr;
    const uint8_t* stage_dev_ = nullptr;
    uint64_t stage_mapped_ = 0;             ///< > 0 when backed by vmm::alloc_host; 0 when cudaHostAllocMapped
    uint64_t stage_stride_ = 0;             ///< 4096-byte aligned slot stride for unbuffered file reads
    uint64_t stage_bytes_ = 0;              ///< total ring bytes
    int stage_head_ = 0;
    cudaEvent_t stage_ev_[kStageSlots] = {};
    bool stage_in_flight_[kStageSlots] = {};
    std::vector<DirectPending> direct_pending_;
    bool open_direct_staging(uint64_t max_blob);
    void close_direct_staging();
    void wait_stage_all();
    void drain_direct_pending();
    void seed_direct_ext();
    int fetch_direct_ssd(int layer, Lookup& lk, const Use* use, const int* start);
    bool await_direct_ssd(cudaStream_t main, std::string& err);

    bool held(int layer, int e) const;
    unsigned long long *counts_pin_ = nullptr, counts_was_[8] = {};   ///< lab: route_counts_ as of the last window's start
    double quick_lost_ = -1.0;
    bool quick_ = true;
    int32_t* held_dev_ = nullptr;            ///< [layer * n_expert + e] 0 when a GPU holds it, else -1 (device)
    int32_t* held_pin_ = nullptr;            ///< its staging (pinned host)
    std::vector<int32_t> slot_pub_;          ///< lab: the slot (or -1) of every expert as published last
    unsigned long long *addr_dev_ = nullptr, *addr_pin_ = nullptr;
    bool published_ = false;                 ///< lab: lookups go by held_pub_
    uint64_t window_from_ = 0;               ///< lab: the first stamp of the running window: what has it or a later one is in use
    std::vector<int32_t> held_pub_;          ///< what was published last
    cudaEvent_t held_ev_ = nullptr;          ///< behind the last publish's copies
    unsigned long long* route_counts_ = nullptr;
    float* zero_row_ = nullptr;

    core::ExpertMapTally map_;              ///< the expert map's cells, counted from the first expert_pairs()
    int64_t hits_ = 0, cpu_ = 0, ram_hits_ = 0, promoted_ = 0, fetched_ = 0, dropped_ = 0, peer_hits_ = 0, file_hits_ = 0;
};

// (inline: the models that do not link the tier's other code call it too)
inline int ExpertTier::bus_by_rows(const int* rows, const uint8_t* copyable, int n, double cpu_us, double bus_us, bool all_bus,
                            int group_rows, int groups_cap, uint8_t* to_bus) {
    std::vector<int> cand;
    for (int i = 0; i < n; ++i) {
        to_bus[i] = 0;
        if (copyable[i]) cand.push_back(i);
    }
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return rows[a] > rows[b]; });
    const double share = all_bus ? 1.0 : cpu_us / (cpu_us + bus_us);
    const int want = (int) ((double) n * share + 0.5);
    int used = 0;
    for (const int i : cand) {
        if (used >= want) break;
        const int parts = (rows[i] + group_rows - 1) / group_rows;
        if (used + parts > groups_cap) continue;
        to_bus[i] = 1;
        used += parts;
    }
    return used;
}

}  // namespace basalt::core
