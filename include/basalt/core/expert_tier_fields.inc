// include/basalt/core/expert_tier_fields.inc - ExpertTier private members extracted from expert_tier.hpp.
#pragma once

private:
    /// Per-stage GPU/layout probe shared by open() and open_split(); owns any temporary early VRAM guard.
    struct OpenProbe {
        Reserve reserve{};
        int device = 0;
        uint64_t one_each = 0, one_each_ram = 0, max_blob = 0, compact_ram_total = 0;
        uint64_t free_b = 0, ram_reserve = 0, eff_ram_reserve = 0, vram_floor = 0, unified_gpu_reserve = 0;
        uint64_t planned_vram_bytes = 0, avail_ram_room = 0, swap_ram_room = 0;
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
    /// One RAM place of every layer, each for that layer's largest expert and `slack` (core::policy::kPlaceSlack or 0).
    uint64_t ram_each(const OpenProbe& p, uint64_t slack) const { return p.one_each_ram + (uint64_t) n_layers_ * slack; }
    int peer_compact_count(OpenProbe& p, const std::vector<int>& rank_offset) const;
    bool probe_open(const Reserve& reserve, float* h_rows, uint64_t planned_vram_on_dev, OpenProbe& p, std::string& err);
    bool finish_open(OpenProbe& p, core::policy::Homes homes, int ram_slots, int ram_cap, uint64_t avail,
                     uint64_t usable, uint64_t eff_ram_reserve, uint64_t tier_extra, uint64_t est_ram_bytes,
                     bool ram_given, bool log_ram_floor, bool commit_short, core::LoadPlan& reads, std::string& err);
    bool plan_ext(std::string& err);
    bool reopen_base(int64_t n, std::string& err);
    /// A slot's copy on its way. `out` >= 0: the home it replaces is on its way to RAM place `place`.
    /// `stage` >= 0: pinned host staging slot holding a copy of a pageable RAM source until the transfer lands.
    /// `held`: the RAM place the copy reads, from hold_ram.
    struct Pending {
        int layer, expert, slot, event;
        int out = -1, place = -1;
        int stage = -1;
        int32_t held = -1;
    };
    /// A promotion whose copies wait for an idle bus: the home's bytes out to `home_to` (on the out stream), then `src`
    /// into `dst` once they are out.
    struct Queued {
        Pending p;
        uint8_t* dst;
        const uint8_t* src;
        uint8_t* home_to;
        uint64_t bytes, home_bytes, off = 0, home_off = 0;
        const uint8_t* scratch = nullptr;   ///< also available on the card until this lookup releases its bank
        uint64_t scratch_tick = 0;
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
        bool upgrade_hint = false; ///< when true, seed last_miss_[out] on landing so main card admits it immediately
        int32_t held = -1;      ///< the RAM place `from` lies in, from hold_ram
    };
    /// Issues what is left of `layer`'s queued copies (>= 0), then up to `pieces` pieces of the others, oldest first:
    /// the main card's and the second card's.
    void issue(int layer, int pieces);
    void issue_range(int layer_lo, int layer_hi, int pieces);
    bool fail_cuda(const char* op, cudaError_t ce);
    void swap_from_scratch(cudaEvent_t done);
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
    bool restore(bool ranked_too, bool defer_peer = false);
    void promote_pinned(int layer, const Lookup& lk, int i);
    void restore_enqueue(bool ranked_too);
    bool restore_deferred(bool ranked_too);
    bool finish_deferred_restore(bool cancel_queued);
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
    /// Where expert `e` (-1: none) starts in RAM place `place` of `layer`, and where pinned expert `e` is.
    uint8_t* place_ptr(int layer, int place, int e) const;
    uint8_t* ram_ptr(int layer, int e) const { return place_ptr(layer, ram_idx_[(size_t) layer * n_expert_ + e], e); }
    /// Exact places swap like sizes. File-backed size classes accept any blob that fits.
    bool has_place_off(int layer) const { return !place_off_.empty() && !place_off_[(size_t) layer].empty(); }
    bool exact_places(int layer) const { return homes_.file == 0 && has_place_off(layer); }
    bool tiered_ram(int layer) const { return homes_.file > 0 && has_place_off(layer); }
    /// The largest expert the place takes: its bytes less the slack.
    uint64_t place_cap(int layer, int place) const;
    /// With ExpertTierSpec::pool_ram, where file reads and use counts pick the victims: number the places across the layers.
    void open_ram_pool();
    /// Expert `e` of `layer` takes a RAM place, or leaves the one it returns (-1: it had none).
    void set_ram(int layer, int e, int32_t place);
    int32_t drop_ram(int layer, int e);
    /// A place of the pool for `need` bytes of a `layer` expert, its expert dropped, or -1.
    int32_t take_pool_place(int layer, uint64_t need);
    /// A copy starts to read (layer, e)'s place: no miss takes it before ram_pool_.release(). -1 without the pool.
    int32_t hold_ram(int layer, int e);
    /// Hold it for a copy into fetch scratch: the card's, done behind `done`, or `peer`'s. release_uploads() ends the holds
    /// of those that are done.
    void hold_upload(int layer, int e, const core::PeerExperts* peer, cudaEvent_t done);
    void release_uploads();
    void init_ram_classes();
    /// The same capacities in every layer, so that a place fits any layer's experts of its size.
    void init_shared_ram_classes();
    /// The RAM tier's bytes under size classes: of placement `h` with `base_counts` copies a layer, or of `ram_slots`
    /// experts a layer behind `dev_homes` on the cards; and the most such experts, short of all of them, that `room` holds.
    uint64_t tiered_ram_bytes_for(const core::policy::Homes& h, const std::vector<int64_t>& base_counts) const;
    uint64_t tiered_ram_bytes(int dev_homes, int ram_slots) const;
    int tiered_ram_places(uint64_t room, int dev_homes) const;
    /// Whether a copy on its way to a card reads (layer, e)'s RAM place.
    bool ram_in_flight(int layer, int e) const;
    /// Whether pinned expert `v` can leave tiered `layer`'s RAM for a home: the file still has it, and nothing reads it now.
    bool ram_evictable(int layer, int v) const;
    /// The largest home that fits now, or zero if no place is available.
    uint64_t max_home_place_cap(int layer) const;
    /// Reserve a fitting free or vacant place, else an evictable expert's place. Return -1 if none fits.
    int32_t take_home_place(int layer, int incoming_e, uint64_t need_bytes);
    /// Uniform layers need a spare RAM place when homes move or the tier reads from the file.
    bool ram_moves() const { return homes_.ram > 0 && (homes_.file > 0 || homes_.main > 0 || homes_.peer > 0); }
    /// The bytes of `layer`'s RAM places: the ones that hold experts, or with the free ones.
    uint64_t held_bytes(int layer) const;
    uint64_t ram_span(int layer) const;
    /// The bytes of the RAM tier that the OS has already taken from its free RAM: host VMM is committed as it is backed.
    uint64_t committed_ram() const;
    /// A free RAM place of `layer` for a home of `bytes` leaving a card, or -1; take_place reserves it.
    int32_t free_place(int layer, uint64_t bytes) const;
    int32_t take_place(int layer, uint64_t bytes);
    /// Exact swap sizes common to the initial main card and RAM homes.
    std::vector<uint64_t> swap_sizes(int layer) const;
    /// Plans exact-size RAM free places for v8 main-card home swaps after `homes_` settles; returns the updated RAM bytes.
    uint64_t plan_home_swaps(bool any_per_expert, uint64_t base_ram_bytes, uint64_t swap_ram_room);
    /// v8: the CPU share of a per-expert layer, in jobs grouped by their format (the uniform path above stays untouched).
    /// `start` null: one entry per expert, token 0, output row i; else entries [start[i], start[i + 1)).
    void cpu_start_grouped(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                           float* rows, bool reading, const kernels::cpu::ExpertPool::AfterDown* after = nullptr);
    /// Visit reads follow their own clock. Frozen tiers retain stamp order even with VRAM counters.
    const uint16_t* ram_looks(size_t base) const {
        return visit_reads_ || frozen() || looks_.empty() ? nullptr : &looks_[base];
    }
    /// Start file reads into RAM, protecting every expert in ids. Mark the reads in reading.
    bool read_misses(int layer, const int32_t* ids, int k, bool* reading, std::string& err);
    /// Every read of the last batch has landed. A failed one leaves its RAM place vacant.
    bool finish_reads(std::string& err);
    const uint8_t* blob_of(int layer, int e) const;
    const uint8_t* slot_ptr(int32_t slot) const;
    uint64_t slot_total() const { return (uint64_t) (base_slots() + ext_slots()); }   ///< slot numbers in use
    /// Claim a slot or return -1. Replacing a home needs a RAM place. Copy whole or in pieces, queued if later.
    int32_t claim(int layer, int e, const uint8_t* src, cudaStream_t stream, bool homes_too = false, bool whole = false,
                  bool later = false, uint64_t recent_span = 0);
    bool vram_by_use() const { return s_.victim_half_life > 0; }
    /// Pick a fitting VRAM victim by recency or use, returning its stamp in best. Exact swaps must preserve size.
    /// A nonzero recent_span boosts recent hits. A stamp of tick_ protects the current lookup.
    int32_t oldest_slot(int layer, bool homes_too, uint64_t& best, uint64_t need_bytes = 0, uint64_t recent_span = 0,
                        const int32_t* logical = nullptr, const uint8_t* prompt_hits = nullptr) const;
    /// Byte capacity of a main-card slot (exact multi-class size when base_cap_ is active, else layer max blob_bytes).
    uint64_t slot_cap(int layer, int32_t slot) const;
    /// Computes per-layer base slot counts (weighted by layer_weights when copies-only + weighted, else uniform per_layer).
    std::vector<int64_t> base_counts_for(int64_t per_layer, bool allow_weighted) const;
    /// Computes per-layer elastic ext_ slot counts (weighted by layer_weights when homes_.main > 0, else uniform).
    std::vector<int64_t> ext_counts_for(int64_t ext_per_layer) const;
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
    /// Allocation bytes of an elastic ext_ arena for `ext_per_layer` average slots per layer (weighted counts + kReadPast).
    uint64_t ext_alloc_bytes_for(int64_t ext_per_layer) const;
    /// Maximum ext_ slots per layer fitting into `free_b - room_reserve - floor_b` under multi-class sizing.
    int64_t fit_tiered_ext_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap) const;
    /// Extension slots per layer that fit the card's current free memory, bounded by `cap`.
    int64_t fit_ext_slots(int64_t cap, bool live_fit = false) const;
    /// Least-used idle peer slot in `layer` (global slot index, or -1 if every fitting slot is busy or in use this tick).
    /// When `exact_size` is true, restricts victims to peer slots whose exact capacity and resident blob equal `need_bytes`.
    int32_t oldest_peer_slot(int layer, uint64_t& best_stamp, uint16_t& best_looks,
                             uint64_t need_bytes = 0, bool exact_size = false) const;
    bool peer_slot_busy(int layer, int card, int32_t local_slot) const;
    bool peer_layer_busy(int layer) const;
    /// Moves (layer, e) into the second card when peer promotion beats the main card by age, bandwidth, and load.
    bool move_to_peer(int layer, int e, const uint8_t* src);
    /// Background swap of one hot expert across main and peer when `layer` has sustained load skew.
    void rebalance_peer(int layer, const int32_t* ids, int k);
    /// When a slower peer is overloaded, stage one super-hot peer expert back to RAM (swapping in a warm
    /// same-size RAM expert) so the faster main card immediately admits it on its next lookup.
    void upgrade_peer_to_main(int layer, const int32_t* ids, int k);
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
    void move_base_slot(int layer, int32_t src, int32_t dst);
    int32_t fit_base_slot(int layer, int64_t kept, uint64_t bytes, const uint8_t* hot);
    std::vector<std::vector<int32_t>> homes_out_;   ///< per layer, displaced base homes with no RAM copy
    bool reclaim_slots(std::string& err, bool restore_lent, bool* no_room, bool defer_peer);
    bool take_back_homes(std::string& err);
    core::ExpertCache ext_;                 ///< extra slots; a direct prompt may keep a mapped prefix
    int64_t ext_per_layer_ = 0;             ///< logical slots per layer in `ext_` (their mean, with weighted ext_)
    // During a prompt: pair -> retained physical slot. During decode: logical extension slot -> physical slot.
    std::vector<int32_t> kept_direct_, direct_phys_;
    void shrink_ext(int64_t keep_bytes);
    bool open_extension(const std::vector<int64_t>& sizes, std::string& err);
    std::vector<int64_t> ext_lo_;           ///< [layer] its first `ext_` slot; [n_layers] total `ext_` slots
    int64_t ext_n(int layer) const;
    int64_t ext_lo(int layer) const;
    int64_t ext_slots() const;
    int64_t ext_live_n(int layer) const;
    bool ext_partial_lend() const { return ext_per_layer_ > 0 && ext_.segmented() && !ext_live_.empty(); }
    void count_ext_live();
    void keep_hottest_ext(const std::vector<int64_t>& keep_ext);
    bool refill_ = false;                   ///< recall_ holds experts that refill() brings back,
    int refill_at_ = 0;                     ///< from this layer on
    std::vector<int32_t> ext_phys_;         ///< [ext logical slot] physical slot in ext_ (empty when identity)
    std::vector<int64_t> ext_live_;         ///< [layer] active ext_ slots while ext_lent_bytes_ > 0 (empty when full)
    uint64_t ext_lent_bytes_ = 0;           ///< ext_ mapped tail on loan as prompt scratch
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
    std::vector<uint16_t> looks_;           ///< [layer * n_expert + e] decayed lookup counts shared by RAM and VRAM
    std::vector<uint64_t> profile_looks_;   ///< cumulative since startup, only when saving profiles
    std::vector<int32_t> owner_;            ///< [slot] expert it holds or is receiving, or -1
    std::vector<uint8_t> busy_;             ///< [slot] a promotion is copying into it
    struct BulkPending { int layer = 0, expert = 0; int32_t slot = -1, held = -1; };   ///< `held`: see Pending
    bool refill_homes(const std::vector<BulkPending>& homes, std::string& err);
    std::vector<BulkPending> bulk_pending_; ///< whole-expert bulk copies queued on copy_stream_ by restore/seed_copies
    struct D2dPending { int layer = 0, expert = 0; int32_t src_slot = -1, dst_slot = -1; };
    std::vector<D2dPending> d2d_pending_;   ///< D2D slot relocations queued on copy_stream_ for multi-class bin-packing
    std::vector<BulkPending> deferred_queue_; ///< peer-homed refills deferred past decode to avoid PCIe contention
    bool base_zero_pending_ = false;        ///< base arena zeroed on stream 0, not yet synced against copy_stream_
    bool ext_zero_pending_ = false, ext_loan_zero_pending_ = false;   ///< ext_ / returned tail memset awaiting sync
    bool bulk_submit_failed_ = false;
    bool tier_failed_ = false;              ///< a failed zero/drain could not be recovered safely
    std::vector<Pending> pending_;          ///< issued copies not landed yet
    std::vector<Queued> queue_;             ///< promotions not yet fully issued, oldest first
    std::vector<PeerMove> peer_moves_;      ///< second card exchanges not landed yet, oldest first
    std::vector<int32_t> peer_owner_;       ///< [second card slot] expert it holds or is receiving
    std::vector<uint64_t> peer_slot_bytes_; ///< [second card slot] exact byte capacity when compact peer slots are active
    core::policy::PeerMoveGate peer_gate_;  ///< starvation-free round-robin gate for capped compact peer moves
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
    /// Layers whose usual split measures nothing, counted to probe it on every 8th (beside file reads) or 32nd (all on the bus).
    std::atomic<uint32_t> bus_probe_tick_{0};
    std::atomic<bool> fetch_active_{false}; ///< the last fetch started bus copies; finish_cpu observes their events once
    bool fetch_main_ = false;               ///< the last active fetch recorded fetch_ev_ on the main card
    core::PeerExperts* fetch_peer_ = nullptr; ///< the last active fetch started copies on this peer card (or null)
    cudaStream_t copy_stream_ = nullptr;    ///< promotions, off the token path
    cudaStream_t out_stream_ = nullptr;     ///< the homes they replace, out to RAM beside them
    cudaStream_t fetch_stream_ = nullptr;   ///< copies a layer waits for (high priority)
    cudaEvent_t fetch_ev_ = nullptr;
    cudaEvent_t landed_ev_ = nullptr;       ///< behind the last landed file reads' uploads (fetch_ev_ still times the fetch)
    cudaEvent_t fetch_done_ev_[2] = {nullptr, nullptr}; ///< behind the last reader of each scratch bank
    uint8_t* fetch_scratch_ = nullptr;      ///< non-evicting flat byte-packed scratch arena (1 or 2 banks, allocated in attach())
    uint64_t fetch_scratch_bank_bytes_ = 0; ///< usable byte capacity per bank (256-byte aligned)
    uint64_t fetch_scratch_max_blob_ = 0;   ///< largest aligned layer blob_bytes (for attach() sizing)
    int fetch_scratch_banks_ = 0;           ///< 0 (off), 1 (single-buffered), or 2 (double-buffered)
    int fetch_scratch_bank_ = 0;            ///< active bank for current fetch() -> release_fetch()
    bool fetch_scratch_used_ = false;
    bool fetch_scratch_released_[2] = {false, false};
    uint8_t* promo_stage_ = nullptr;        ///< pinned host staging ring for promotions from pageable RAM layers
    uint64_t promo_stage_stride_ = 0;       ///< bytes per staging slot (256-byte aligned max pageable layer blob)
    std::vector<int> free_stage_;           ///< available indices in promo_stage_
    cudaEvent_t gap_ev_ = nullptr;          ///< the main stream's point the pumped pieces start behind
    bool gap_marked_ = false;               ///< gap_ev_ was recorded for the next pump
    uint64_t tick_ = 0;
    uint64_t one_each_ = 0, reserve_ = 0, modules_ = 0;
    uint64_t start_floor_ = 0, free_floor_ = 0;
    int64_t cap_per_layer_ = -1;            ///< --expert-cache or the diagnostic's slots per layer, -1 when neither

    /// Shared canonical RAM region (pool replicas): valid when shared_held_. The owner populates it once
    /// (including the in-place sparse-down transform) and publishes readiness; attachers map the same region.
    /// A uniform layer's expert e lives at shared_layer_off_[layer] + e * blob_bytes; a per-expert layer's at
    /// shared_layer_off_[layer] + place_off_[layer][e] (the cumulative size of its experts), for the tier's whole
    /// lifetime.
    core::SharedRamRegion shared_ram_;
    bool shared_held_ = false;
    bool shared_owner_ = false;
    std::vector<uint64_t> shared_layer_off_;
    uint64_t shared_region_bytes_ = 0;
    bool shared_try_open(uint64_t host_room);
    bool shared_pin(std::string& err);
    bool load_shared_ram(core::LoadPlan& plan);
    bool shared_await_landed(std::string& err);
    bool shared_attach_transforms(std::string& err);
    void shared_probe(bool unified, int main_homes, int peer_slots, int ram_cap,
                          const platform::HostMemory& hm, uint64_t usable,
                          uint64_t ram_reserve, uint64_t plan_extra,
                          const std::function<int()>& ram_slots_for);
    std::vector<core::RamAllocation> ram_allocations_;
    uint8_t* ram_range_ = nullptr;          ///< the addresses reserved for all of them, under host VMM
    uint64_t ram_range_bytes_ = 0;
    std::thread ram_backing_;               ///< backs ram_allocations_ beside the start's reads, until land_ram()
    std::atomic<bool> ram_backing_stop_{false};
    std::vector<core::RamPin> ram_pins_;    ///< [layer] what each span's pin got
    std::vector<uint8_t*> ram_;             ///< [layer] its pinned RAM places
    /// [layer] RAM place offsets and end, each place's slack included; empty for uniform places of blob_bytes and the slack.
    std::vector<std::vector<uint64_t>> place_off_;
    std::vector<std::vector<uint64_t>> ram_class_caps_;   ///< [layer] its size classes' capacities, ascending; empty: one size
    bool home_swaps_ = false;               ///< a v8 tier with nothing in the file has the RAM for a free place of each swap size
    core::policy::Homes homes_;
    std::vector<int32_t> rank_;             ///< [layer * n_expert + rank] expert; empty: the file's order
    int cover_ = 0;                         ///< experts per layer in the RAM tier
    int ram_places_ = 0;                    ///< RAM places per layer the load holds for the lead copies (past the RAM head); 0: none
    bool lead_on_ = false;                  ///< a lead-copies tier: the copy slots fill from RAM, so no extra slots open beside the prompt workspaces
    std::vector<uint8_t> ram_home_;         ///< [layer * n_expert + e] 1 for an expert only RAM homes, in a lead tier; else empty
    std::vector<int32_t> ram_idx_;          ///< [layer * n_expert + e] pinned slot or -1
    std::vector<std::vector<int32_t>> free_places_;   ///< [layer] RAM places free for a home leaving a card
    core::policy::RamPool ram_pool_;        ///< when on, it numbers the places ram_idx_, free_places_ and vacant_ram_ name
    struct Upload { int32_t place; const core::PeerExperts* peer; cudaEvent_t done; };
    std::vector<Upload> uploads_;           ///< hold_upload's holds
    std::vector<uint64_t> last_miss_;       ///< [layer * n_expert + e] token + 1 of the last miss
    uint64_t token_ = 0;
    platform::MappedFile file_;             ///< the experts section
    core::FileReads reads_;                       ///< open when the file holds experts and the RAM tier caches them
    core::FileReads home_reads_;   ///< lazy pack reader for prompt loans, independent of decode spill
    platform::FileCache prompt_cache_ = platform::FileCache::BypassOnLinux;   ///< see prompt_cache()
    std::vector<core::FileReads::Blob> blobs_;    ///< the reads of the last lookup or visit
    FileReads::ReadState read_states_[kMaxK] = {};
    int read_index_[kMaxK] = {};                 ///< its entry -> blob in the current batch (duplicate picks share a blob)
    int read_experts_[kMaxK] = {};               ///< blob -> expert, for invalidating failed reads
    int read_layer_ = 0;
    std::vector<std::vector<int32_t>> vacant_ram_; ///< failed reads' RAM places, available for another demand read
    bool visit_reads_ = false;              ///< visit, not lookup, reads the file experts
    uint64_t visits_ = 0;                   ///< the visits so far, visited_'s clock (stamp_ follows a window later)
    std::vector<uint64_t> visited_;         ///< [layer * n_expert + e] its last visit; one on the card gets none, so its RAM copy goes first
    std::vector<uint8_t> from_file_;        ///< [layer * n_expert + e] a visit took it from the file, no lookup has counted it yet
    std::vector<uint16_t> uses_;            ///< [layer * n_expert + e] CPU uses toward a promotion, with reads_ open
    int64_t read_ = 0;                      ///< experts read into the RAM tier or direct staging ring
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
    std::unique_ptr<ReadyExperts> ready_;   ///< bit-plane copies of the experts the CPU computes most
    bool cpu_batch_active_ = false;         ///< true iff this tier's start_cpu* holds pool_'s batch gate

    int route_tail_skip_ = 0;
    float route_prior_ = 0.0f;
    bool sparse_down_ = false;
    bool init_sparse_down(std::string& err, bool permute = true);
    uint64_t backing_epoch_ = 0;
    bool init_mxfp4_sectors(int layers, std::string& err);
    bool open_route(std::string& err);
    void open_fetch_scratch(bool after_reclaim = false);
    void close_fetch_scratch();
    void open_promo_stage();
    void close_promo_stage();
    int fetch_impl(int layer, Lookup& lk, const Use* use, const int* start, const std::vector<int>* warm = nullptr);

    // Direct file reads bypass the RAM cache, staging in a shared ring for inline copies to permanent slots.
    struct DirectPending { int layer = 0, expert = 0; int32_t vram_slot = -1; int stage_slot = 0; uint64_t bytes = 0; };
    static constexpr int kStageSlots = 16;
    bool direct_vram_ssd_ = false;
    /// The slots beside the homes are filled from the file, not from the RAM tier (ExpertTierSpec::copies_from_file).
    bool copies_from_file() const { return direct_vram_ssd_ || fill_reads_.is_open(); }
    core::FileReads fill_reads_;   ///< open only for copies_from_file without direct_vram_ssd_
    std::vector<uint32_t> slot_prefix_;
    bool shared_base() const;
    uint64_t direct_capacity(uint64_t bytes) const;
    bool open_direct_base(std::vector<int64_t>& sizes, bool segmented, std::string& err);
    struct RetainedSlot { int layer, expert, slot; };
    struct DispatchChange { int base, expert, old, slot; };
    std::vector<RetainedSlot> retained_;
    std::vector<DispatchChange> dispatch_changes_;
    std::vector<int32_t> logical_owner_, logical_res_;
    std::vector<uint8_t> prompt_hits_;       ///< latest prompt chunk, for cold physical ties only
    std::vector<uint64_t> prompt_until_;     ///< last eligible verification row per layer
    std::vector<int> mapped_reads_;
    uint8_t* overflow_host_ = nullptr;
    const uint8_t* overflow_dev_ = nullptr;
    int overflow_slots_ = 0;
    cudaEvent_t overflow_ev_ = nullptr;
    bool overflow_used_ = false, overflow_busy_ = false;
    void direct_dispatch(int layer, const Lookup& lk, const Use* use, const int* start, bool* gpu);
    void finish_dispatch(bool success);
    bool wait_overflow();
    uint64_t retained_count_ = 0, shared_fills_ = 0, overflow_reads_ = 0;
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
    int32_t* held_dev_ = nullptr;            ///< [layer * n_expert + e] 0 when a GPU holds it, else -1 (device)
    int32_t* held_pin_ = nullptr;            ///< its staging (pinned host)
    std::vector<int32_t> held_pub_;          ///< what was published last
    cudaEvent_t held_ev_ = nullptr;          ///< behind the last publish's copies
    unsigned long long* route_counts_ = nullptr;
    float* zero_row_ = nullptr;

    core::ExpertMapTally map_;              ///< the expert map's cells, counted from the first expert_pairs()
    int64_t hits_ = 0, cpu_ = 0, ram_hits_ = 0, promoted_ = 0, promoted_home_ = 0, promoted_peer_ = 0, upgraded_peer_ = 0, fetched_ = 0, dropped_ = 0, peer_hits_ = 0, file_hits_ = 0;
