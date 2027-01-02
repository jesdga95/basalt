// include/basalt/core/expert_tier.hpp - where the routed experts of a pack live while a token runs.
// Each expert lives on a card, in RAM or in the mapped file. RAM caches file reads by decayed use and recency,
// or by visit order when a worker reads ahead. The CPU pool computes misses while the cards run.
// Card slots can also hold RAM copies. A displaced card home takes a RAM place and the promoted expert
// releases its old place once both copies land.
#pragma once
#include <algorithm>

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/expert_tier_spec.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/ready_experts.hpp"
#include "basalt/core/shared_ram.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/program/expert_spill.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/route_lossy.hpp"
#include "basalt/model/peer_hooks.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/core/file_reads.hpp"
#include "basalt/core/tier_policy.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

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
        bool dropped[kMaxK] = {};          ///< id -1: a lossy routing flag dropped the entry; nothing computes it
        /// lookup_weighted: original experts that earned promotion (promote_weighted), and their lookup slot (-1: swapped)
        int n_promote = 0;
        int promote_queue[kMaxK] = {};
        int promote_at[kMaxK] = {};
    };

    /// The window rows that use one looked-up expert: row i of token tok[i] is `row[i]` of the output rows.
    struct Use {
        int nt = 0;
        int tok[kMaxWindow] = {};
        int row[kMaxWindow] = {};
    };

    /// Set to_bus for pinned misses, most rows first. The bus takes cpu_us / (cpu_us + bus_us) of the groups
    /// (all with all_bus) to overlap the pool. Each group_rows rows need a staging blob, up to groups_cap.
    /// Return the number of groups used.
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

    /// Before allocating prompt workspaces, release extension slots. grow restores the planned slots,
    /// most recent displaced experts first, then profile order. Capacity shortfalls leave the extension closed.
    void shrink();
    /// Keep a direct extension's mapped prefix for locate() while a prompt needs `bytes` above the floor.
    /// With insufficient room or no direct tier, return false for the usual shrink/lend path.
    bool keep_for_prompt(uint64_t bytes, uint64_t free_bytes);
    bool can_keep_for_prompt() const { return s_.keep_direct && direct_vram_ssd_ && ext_per_layer_ && homes_.main && !tier_failed_; }
    bool keeping_for_prompt() const { return !kept_direct_.empty(); }
    bool grow(bool live_fit = false);
    /// Splits `grow` into async open/enqueue and final stream sync so multi-card callers can overlap cards.
    void grow_start(bool live_fit = false);
    bool grow_finish();
    /// Release all copy slots for a long prompt. Homes stay. reclaim reopens the same count, optionally
    /// restoring the displaced copies in recency order before returning.
    void lend_all();
    /// On failure no_room distinguishes a lend that can safely stay out from a query, allocation or restore error.
    bool reclaim(std::string& err, bool restore = false, bool* no_room = nullptr, bool defer_peer = false);
    bool has_deferred_restore() const { return !deferred_queue_.empty(); }
    /// Whether lend() can give up part of the base or extension arena (ExpertTierSpec::lend_segment, copies, a segmented arena).
    bool partial_lend() const { return !live_.empty() || ext_partial_lend(); }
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
    /// Borrows a contiguous slot-aligned tail of `ext_` as temporary prompt scratch without freeing `ext_`.
    bool can_lend_ext() const;
    int most_off_without_ext(int main_layers) const;
    bool lend_ext(uint64_t base_need, int main_layers, uint64_t slot_bytes, int stage_cap = 0);
    uint64_t lent_bytes() const { return lent_bytes_ + ext_lent_bytes_; }
    uint64_t ext_lent_bytes() const { return ext_lent_bytes_; }
    uint8_t* lent_data() { return ext_lent_bytes_ ? ext_.device_slot(0) + (ext_.bytes() - ext_lent_bytes_) : lent_bytes_ ? cache_.device_slot(0) + (cache_.mapped_bytes() - lent_bytes_) : nullptr; }
    /// During an external loan, even the free VRAM can already be promised. Borrow scratch entirely from the
    /// remaining copies and restore only up to the saved segmented arena boundary when the scratch is released.
    int64_t mapped_base() const { return cache_.mapped_bytes() + (ext_partial_lend() ? ext_.mapped_bytes() : 0); }
    /// Queue up to n displaced copies for free slots after launch. They land at the next settle().
    void refill(int n);
    int64_t mapped_ext() const { const int64_t m = ext_.mapped_bytes(); return m > (int64_t) ext_lent_bytes_ ? m - (int64_t) ext_lent_bytes_ : 0; }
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

    /// Age the counters before a token or window. Queued copies land before their layer's next lookup.
    void begin_token(int n_tokens = 1);
    /// At prompt start, reset lookup counts for both tiers while keeping placements and recency stamps.
    void forget_use();
    /// Land queued copies, stamp and count picks, and start file reads unless visit_reads(). A dropped id
    /// (-1 with a lossy routing flag) has no source or stamp and skips fetch, promotion and CPU work.
    bool lookup(int layer, const int32_t* ids, int k, Lookup& lk, std::string& err);
    /// Weighted lookup for route_good_lossy(): `uniq` [nu] runs as in lookup; `orig`/`fin`/`share` [n] score kept picks
    /// (fin >= 0) into w_score_ and queue misses (including substituted ones) into lk.promote_queue.
    bool lookup_weighted(int layer, const int32_t* uniq, int nu, const int32_t* orig, const int32_t* fin, const float* share,
                         int n, Lookup& lk, std::string& err);
    /// The recency of `n` experts of a layer, for stamp_rows to give back.
    void stamps_of(int layer, const int32_t* experts, int n, uint64_t* out) const;
    /// Restore the stamps of seen experts from before lookup, then replay only kept rows of ids in row order.
    void stamp_rows(int layer, const int32_t* ids, int rows, int k, const uint8_t* keep, const int32_t* seen, int n_seen,
                    const uint64_t* before);
    /// After stamp_rows: the experts the `keep`-marked rows of `ids` ([rows][k], -1 none) ran take the current tick, so
    /// none of them gives its slot away before the next window.
    void stamp_ran(int layer, const int32_t* ids, int rows, int k, const uint8_t* keep);
    /// The reads the last lookup started have landed. (A visit ends its own.)
    bool await_reads(std::string& err) { return visit_reads_ || finish_reads(err); }
    /// Whether `visit`, not `lookup`, reads the file experts: ExpertTierSpec::visit_reads, where it applies.
    bool visit_reads() const { return visit_reads_; }
    /// How a model's prompt path opens its own reads of file experts: as the tier's refills (policy::refill_cache), but
    /// BypassOnLinux where those use the file cache or there are none.
    platform::FileCache prompt_cache() const { return prompt_cache_; }
    /// The CPU worker owns the layer's RAM places from launch to merge, then lookup owns them until launch.
    /// For distinct off-card ids, reuse the least recently visited places and mark reading. host_blob gives each
    /// destination. The visit ends when next_landed returns zero or less.
    bool visit(int layer, const int32_t* ids, int k, bool* reading, std::string& err);
    /// Move completed reads to landed. Return the count, zero at the end, or -1 on a failed batch.
    int next_landed(bool* reading, bool* landed, int k, std::string& err);
    /// Run the reading experts on the CPU as each blob lands. `start`/`tok`/`row` are null for single-token decode.
    bool run_reading_cpu(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                         float* rows, std::string& err, const kernels::cpu::ExpertPool::AfterDown* after = nullptr);
    /// Whether finish_reading_hybrid can stage `layer`'s landed file reads through fetch scratch: one card, whose RAM tier
    /// caches the file in page-locked places (fetch_spill_hits).
    bool can_stage_ssd_reads(int layer) const;
    /// Queues the experts idx[0..n) of the lookup, whose `dev` blobs are complete once `ready` is reached, on the main stream.
    using SsdGpuDispatch = std::function<bool(const int* idx, int n, cudaEvent_t ready, std::string& err)>;
    /// run_reading_cpu with the main card's help: the reads land in fetch scratch for `dispatch_gpu` or on the CPU pool
    /// (core::policy::ssd_gpu_want), beside a CPU share the caller started. A staged expert gets a device blob in `lk`,
    /// marked `fetched`. On return every CPU row, the caller's share included, is in `rows` and the staged ones are queued on
    /// `main`; `main` must not wait for the host meanwhile. After a failure neither the reads, the pool nor a stream is busy.
    bool finish_reading_hybrid(int layer, const float* x, Lookup& lk, const int* start, const int* tok, const int* row,
                               float* rows, cudaStream_t main, const SsdGpuDispatch& dispatch_gpu, std::string& err);
    /// Run off-card experts on the pool, writing n_embd floats per expert. Keep lk and rows until finish_cpu.
    /// Start the reading subset only after finish_cpu and await_reads.
    void start_cpu(int layer, const float* x, const Lookup& lk, float* rows, bool reading = false,
                   const kernels::cpu::ExpertPool::AfterDown* after = nullptr);
    /// One input row per token, with use[i] naming expert i's input and output rows.
    void start_cpu_window(int layer, const float* x, const Lookup& lk, const Use* use, float* rows, bool reading = false);
    /// The same over a window of up to kMaxRows rows: expert i runs over the entries [start[i], start[i + 1]), entry j being
    /// token tok[j]'s row and output row row[j]. An expert of more rows than a CPU job takes is several jobs of one blob.
    void start_cpu_rows(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row, float* rows,
                        bool reading = false, const kernels::cpu::ExpertPool::AfterDown* after = nullptr);
    void finish_cpu();
    /// Mark the layer sum on main. After the next launch pump can issue pieces of queued promotions and
    /// up to kPeerGapPieces of peer exchanges without delaying a bus fetch by more than one piece.
    /// With layer >= 0, first issue and land that layer's copies before lookup.
    void mark_gap(cudaStream_t main);
    void pump(int layer, int pieces);
    /// Issue queued copies after ev on any card. Callers with their own placement tables settle them later.
    void issue_after(int layer, cudaEvent_t ev);
    void issue_after_layers(int layer_lo, int layer_hi, cudaEvent_t ev);
    static constexpr int kAllPieces = 1 << 20;
    /// Fetch selected pinned misses into main or peer slots, mark them fetched and return the main-link count.
    /// await_fetch orders the main stream. For direct reads, await_reads and finish the CPU batch before
    /// the next lookup reuses staging. With read-ahead, leave warm experts to the pool and fetch the rest
    /// by use. Those fetches populate the cache, so skip CPU promotions.
    int fetch(int layer, Lookup& lk, const Use* use = nullptr, const std::vector<int>* warm = nullptr);
    /// fetch over a window of up to kMaxRows rows: expert i has the rows [start[i], start[i + 1]) of the window's entries.
    int fetch_rows(int layer, Lookup& lk, const int* start, const std::vector<int>* warm = nullptr);
    bool await_fetch(cudaStream_t main, std::string& err);
    /// Mark when the next layer can reuse fetch scratch on main. No effect if the fetch used none.
    void release_fetch(cudaStream_t main);
    /// Queue admitted pinned misses for background promotion.
    void promote(int layer, const Lookup& lk);
    /// promote after lookup_weighted: candidates in lk.promote_queue not taken by fetch, passing scaled admit_margin.
    void promote_weighted(int layer, const Lookup& lk);

    /// The copies under way land: every expert is in its place. A prompt reads the places, so it comes first.
    void settle(bool drain_restore = true);
    /// Resident sources without stamping or promoting. All null for a file-only expert.
    struct Source {
        const uint8_t* dev = nullptr;
        const uint8_t* peer = nullptr;
        const uint8_t* pinned = nullptr;
    };
    Source locate(int layer, int e) const;
    /// After settle(), keep a staged RAM expert in a copy slot unused by this prompt chunk, if one fits.
    /// offsets holds one prefix sum of row counts per expert plus the end. The prompt stream orders all uses.
    bool retain_staged(int layer, int e, const uint8_t* staged, const std::vector<int32_t>& offsets, cudaStream_t stream);
    /// The expert at a position in this layer's startup profile, for read-ahead only.
    int ranked(int layer, int r) const;
    /// RAM bytes, else the mapped file, or null for a card-only expert without a file mapping.
    const uint8_t* host_blob(int layer, int e) const;
    /// The RAM bytes of (layer, e) only when the tier has confirmed CUDA pinning for that layer, else null.
    const uint8_t* pinned_blob(int layer, int e) const;
    /// The expert's bytes in the RAM tier, page-locked or not; null when it is not there (the mapped file's are not).
    const uint8_t* ram_blob(int layer, int e) const;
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
    /// Card and RAM tables indexed by layer * n_expert + e, with -1 for absent experts. Compare to detect moves.
    const std::vector<int32_t>& residency_table() const { return res_; }
    /// Borrow the prompt ring for overflow only after the prompt finishes. The caller
    /// must settle the tier before reusing it for the next prompt.
    std::vector<uint8_t*> retain_prompt(int layer, const std::vector<int>& rows, uint8_t* ring, size_t bytes, int max_group);
    bool finish_retained(cudaStream_t stream, bool success);
    const std::vector<int32_t>& ram_table() const { return ram_idx_; }
    uint64_t backing_epoch() const { return backing_epoch_; }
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
    /// How many pinned experts in ram_rows order the peer can take beside its own work at this layer's rates.
    /// For ringed chunks pre_route_cycles is the main card's read-ahead time per row in SM cycles.
    /// `main_macs`: multiply-adds an SM retires per cycle in the kernel that runs this layer's experts on the main card.
    /// `add_return`: see `prefill::peer_plan`.
    int peer_take(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                  int tokens, double pre_route_cycles, double main_macs = prefill::kMmqMacsPerSmCycle,
                  bool add_return = false) const;
    kernels::cpu::ExpertPool* pool() const { return pool_.get(); }
    /// Pass as shared_pool to share one CPU worker budget across split stages.
    const std::shared_ptr<kernels::cpu::ExpertPool>& pool_shared() const { return pool_; }
    const kernels::cpu::NativeFmt& fmt(int layer) const { return fmt_[(size_t) layer]; }

    /// The VRAM slots open now, every layer's.
    int64_t slots() const { return live_base() + ext_live_slots(); }
    int64_t ext_per_layer() const { return ext_per_layer_; }
    int64_t ext_live_slots() const;
    /// Open slots and bytes by card, main card first. gpu_slots sums the counts.
    struct CardSlots { int device = 0; int64_t slots = 0; uint64_t bytes = 0; };
    std::vector<CardSlots> slots_by_card() const;
    int64_t gpu_slots() const;
    /// The bytes of the pinned RAM tier's places, every layer's.
    uint64_t ram_bytes() const;

    /// The lossy routing flags (ExpertTierSpec::route_*) this tier applies: 0 when off, or when every expert is held by a
    /// GPU (attach switches them off then, as nothing would be skipped and a bonus for every expert changes a biased choice).
    int route_tail_skip() const { return route_tail_skip_; }
    float route_prior() const { return route_prior_; }
    /// Fraction of off-GPU experts homed on disk (0 when all off-GPU experts fit in RAM).
    float route_file_frac() const {
        const int64_t off_gpu = homes_.ram + homes_.file;
        return homes_.file > 0 && off_gpu > 0 ? (float) homes_.file / (float) off_gpu : 0.0f;
    }
    float route_tail_skip_share() const { return route_tail_skip_share_; }
    float route_substitution_gap() const { return route_substitution_gap_; }
    /// --route-tail-skip-share or --route-substitution-gap: route_good_lossy's windows, learned by lookup_weighted.
    bool route_good_lossy() const { return route_tail_skip_share_ > 0.0f || route_substitution_gap_ > 0.0f; }
    bool route_lossy() const { return route_tail_skip_ > 0 || route_prior_ > 0.0f || route_good_lossy(); }
    /// A decode window starts: the device table of the experts the GPUs hold now (a main card or second card slot) goes
    /// out on `stream` for the window's routers, the layers that changed since the last window. Copies that land during
    /// the window count from the next one. Only with route_lossy().
    void publish_held(cudaStream_t stream, uint32_t layer_mask = 0);
    /// `layer`'s held table as the routing kernels read it (empty without route_lossy()).
    kernels::ResidentTabs held_tabs(int layer) const;
    /// The lossy routing kernels' counters (basalt/kernels/route_lossy.hpp, kRouteCounts), device; null without route_lossy().
    unsigned long long* route_counts() const { return route_counts_; }
    /// n_embd zeros on the main card: the output row of a dropped entry.
    const float* zero_row() const { return zero_row_; }

    void report(const char* tag) const;
    /// Fully resident windows can bypass lookup. Count their routes in request and shutdown statistics.
    void record_resident_routes(int64_t routes) { hits_ += routes; }
    /// The same windows' lookups per pair (layer-major), as the card counted them: the expert map's share of them.
    void note_resident_routes(const std::vector<uint32_t>& pairs) { map_.add(pairs); }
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
    /// Append the learned order of this tier's slice of the model, with global layer numbers.
    void append_profile(std::vector<std::pair<int32_t, int32_t>>& pairs) const;

#include "expert_tier_fields.inc"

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
