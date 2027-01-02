// include/basalt/models/qwen4exp/decode/verify_fields.inc - Verifier private members extracted from verify.hpp.
#pragma once

private:
    struct WindowRecorder;
    int fork_row_ = 0;
    static constexpr int kForkMaxT = 8;
    bool fork_ready_[kForkMaxT + 1] = {};
    // Short solo windows store T token IDs followed by T logical row numbers.
    static constexpr uint64_t token_words(uint64_t rows) {
        return rows < 2 * kForkMaxT ? 2 * kForkMaxT : rows;
    }
    const int32_t* fork_offsets(int T) const {
        return !batch_rec_ && T >= 3 && T <= kForkMaxT && T <= max_t_ && ar_on() && df_taps_ ? tok_ + T : nullptr;
    }
    PeerExperts* peer_ = nullptr;
    std::vector<PeerExperts*> xpeers_;
    basalt::kernels::cpu::ExpertPool* warm_pool_ = nullptr;
    ExpertSource* warm_src_ = nullptr;
    DecMoe* dm_ = nullptr;   // the device-planned MoE tail (null: off)
    int dm_rows_ = 0;        // the rows of a window it holds
    /// The rows a window holds when `init` is asked for `max_t`: at most as many as fit their entries in the device plan.
    static int plan_rows(const ModelGeometry& g, int64_t k, int max_t);
    // the window's sizes that the arena's layout reads: the vocabulary, the selection width, the index blocks, the plan
    void size_window(int64_t n_vocab, const ModelGeometry& g, int64_t max_cells, int64_t k, int max_t);
    // lays the arena out from `base` (null: counts only) for the head of form `head_form_`; its bytes
    uint64_t carve(uint8_t* base, const ModelGeometry& g, int64_t k, int max_t, bool solo);
    bool kv_loan_expected_ = false;   // the configured KV would take memory from the expert cache
    /// Plan a peer-only tail on the host while any expert has no copy on either card.
    bool peer_only_tail_ = false;
    bool tail_on() const { return dm_ != nullptr && !ar_on() && !(peer_only_tail_ && ar_off_); }
    /// An R-row batch window plans its experts on the device. The peers' persistent kernels take no adapter: with one that
    /// has factors for routed experts the host plans the window, and the peer computes its share by plain launches.
    bool batch_tail(int R) const;
    bool dm_init(std::string& err);
    // the head split by vocabulary with the peer card, when the peer streams its rows faster than CUDA0 does
    void hs_init();
    void hs_free();
    /// The peer's share of this window's head (T columns), queued behind its persistent window: a no-op without the
    /// two-stage split or for an exact head.
    bool hs_launch(int T, std::string& err);
    // the GDN mixer split by key head with the peer card, when the peer streams the mixer's bytes faster than CUDA0
    void gs_init();
    void gs_free();
    // the peer's heads of every GDN layer between CUDA0's full state and gs_state_: to the peer before the first split
    // window, back before anything reads the whole state (wait_commit, a batch window); between windows only
    bool gs_move(bool to_peer, std::string& err);
    bool dm_sync(std::string& err);        ///< the residency tables to the devices, before a window
    bool dm_begin(std::string& err, DecodeGaps* gm);   ///< the tail's window start (tables, flags, the peer window)
    bool dm_end(std::string& err);         ///< the peer window's end
    void dm_free();
    std::string peer_released();           ///< after a release: whether the peer window ended (see dm_note)
    bool capture(int T, std::string& err);
    // run(), in three parts: the launch, the host's serving of the rings, the finish
    bool run_begin(int T, const int32_t* tokens, int64_t pos0, std::string& err, cudaEvent_t after = nullptr);
    bool run_serve(PoolMultiFn pool, void* user, std::string& err);
    bool run_end(int32_t* out, std::string& err);
    /// A Q8_0 head in bit planes runs two-stage in the window (q80p_vhead) with the exact list this long: the top_k of
    /// a sampled request (64 at most), 1 for a greedy pick; 0 (every row exact) for a request whose sampling reads more
    /// than that list: a longer list, a logit bias, non-neutral penalties.
    int head_keep() const;
    bool head_adapted() const;   ///< the last window's head has an adapter's step: its logits are never made again
    /// Batch-window analogue of head_keep() for TP=2 distributed LM head push/finish (0 = full logits).
    int batch_head_keep(int S) const;
    /// The list length for the next launched window (stream-ordered, written only when it changes).
    void set_head_keep(int keep);
    /// After a two-stage window: the head again over its columns, every row exact (the plain kernel's bits).
    bool head_exact_again() const;
    bool window_intact(std::string& err);   // after a window's sync: false on kv_disk error or device wait timeout
    friend struct VerifierDiskTestAccess;
    void ar_handoff();                      // the zero-doorbell window's one hand-off (its rows are staged)
    bool ar_plan_intact(std::string& err);  // after a zero-doorbell window: false when its plan met an expert out of VRAM
    /// One step of the host's service of the window's rings: 1 = every ring served, 0 = the GPU has not reached the next
    /// one, -1 = an error.
    int serve_poll(PoolMultiFn pool, void* user, std::string& err);
    struct WindowFlight {
        int T = 0;
        int64_t pos0 = 0;
        bool do_ple = false, ple_early = false, sampled = false, biased = false, early_sample = false, probe = false;
        std::vector<uint32_t> ple_rows;
        int64_t k = 0;                      ///< the next ring to serve
        bool waiting = false;               ///< the wait for ring k has started
        uint32_t spins = 0;
        std::chrono::steady_clock::time_point wait_t0, last_flush;
        std::function<void()> on_taps;
    } fl_;
    uint16_t* df_taps_ = nullptr;   ///< set_dflash2_taps
    int64_t df_ld_ = 0;
    std::vector<int> df_layers_;
    bool df_hc_mean_ = false;
    cudaEvent_t wait_ev_ = nullptr;
    cudaEvent_t ev_opt_ = nullptr;         ///< recorded behind an optimistic commit
    bool pdl_rec_ = false;   // record_window may use programmatic dependent launch
    bool pdl_off_ = false;                 ///< ... a window failed to capture with it: the later ones go without
    // batch windows (see init_slots)
    std::vector<SessionState*> slots_;
    struct GdnFold;
    GdnFold* fold_ = nullptr;   // fold_init
    void fold_free();
    /// A slot's GDN state of layer 0, as the segment tables address it (layer l's at + l * gdn_floats).
    float* fold_gdn_base(int slot) const;
    bool fold_confirm_commit(std::string& err);
    void fold_commit_end(bool ok);
    bool fold_stage(const int* slots, const int* lens, int S, std::string& err);   // stage_batch's fold half
    void fold_launched(const int* slots, int S);   // the staged lengths
    void fold_window_end(bool ok);
    bool fold_window_read(std::string& err);
    bool fold_window_check(std::string& err);
    std::string fold_verdict() const;
    bool fold_keep(const int* n_keep, const FoldKeep* keep, std::string& err);
    void fold_commit_launched(const int* n_keep, bool ok);
    bool fold_boundary_check(int slot, std::string& err);
    bool fold_poll(std::string& err);
    bool fold_check_ok(std::string& err) const;
    void fold_note(int i, const uint64_t before[4], int at, const char* where);
    // the graphs' parts: the tables' copies, a layer's recurrence, the commit's stash
    void fold_record_inputs(int T, cudaStream_t cs);
    void fold_record_layer(int64_t gi, const basalt::kernels::DecRecArgs& ra, int n, cudaStream_t cs);
    void fold_record_commit(int R, cudaStream_t cs);
    static uint64_t fold_bytes(const ModelGeometry& g, int slots, int max_t, int mode);
    bool batch_rec_ = false;               ///< record_window is capturing a batch window
    bool last_batch_ = false;              ///< the last run was a batch window (set_plan_slot: one group)
    /// One window graph per (hand-off base, row count, doorbell variant) and one commit graph per row count.  Which
    /// slots the rows are is data (the staged segment tables), so a membership change re-records nothing.
    std::map<uint64_t, cudaGraphExec_t> exec_bm_;
    std::map<int, cudaGraphExec_t> commit_bm_;   // the indexer, PLE and table commits, on the window's stream
    std::map<int, cudaGraphExec_t> commit_gm_;   // the GDN commit, on the commit stream
    std::map<int, uint64_t> bm_used_;     ///< the window counter of each row count's last window (the graphs the least lately used go first)
    uint64_t bm_tick_ = 0;
    /// Destroys the graphs of the row count whose last window is the oldest (not `keep`, not the last window's): the device
    /// cannot hold another row count's. False when none is left to give up.
    bool evict_batch_graph(int keep);
    int last_rows_[basalt::kernels::kVerifyMaxT] = {};                ///< the slot of each row of the last batch window
    const int32_t* bh_d_ = nullptr;        ///< set_batch_history
    int bh_len_ = 0;
    int last_nseg_ = 0, last_seg_slot_[basalt::kernels::kVerifyMaxT] = {}, last_seg_len_[basalt::kernels::kVerifyMaxT] = {};   ///< its segments
    int64_t last_seg_pos0_[basalt::kernels::kVerifyMaxT] = {};   ///< each segment's starting position (for multi-slot kv_disk flush)
    std::chrono::steady_clock::time_point commit_t0_;   ///< commit_slots_begin
    std::vector<int> commit_next_keep_;                 ///< its counts, for the next stage
    uint64_t bkey(int S) const { return (uint64_t) S << 32 | (ar_off_ ? 1ull << 63 : 0ull) | (adapted_ ? 1ull : 0ull); }
    // an adapted window's own graphs and buffers (with a bank only)
    bool adapted_ = false;                 ///< the window being staged, captured or run has an adapter's rows
    std::vector<int> slot_ad_;             ///< set_slot_adapter
    int32_t* h_ad_ = nullptr; int32_t* m_ad_ = nullptr;   ///< each row's adapter, staged; ad_ on the device
    int32_t* ad_ = nullptr;
    float *ad_y_ = nullptr, *ad_ab_ = nullptr;            ///< the out projection's FP32 input; what alpha and beta gain
    enum AdRegion { kAdMain, kAdV, kAdK, kAdShared, kAdRegions };
    float* ad_z_[kAdRegions] = {};         ///< the adapter kernels' scratch, one for each stream they run on at a time
    /// Instantiates a finished batch capture as the executable of a new key.
    bool instantiate_batch(cudaGraphExec_t& ex, cudaGraph_t graph, std::string& err, bool priority = false);
    std::vector<basalt::kernels::SamplerParams> slot_sp_;
    std::vector<int32_t> slot_rope_off_;
    int32_t solo_rope_off_ = 0;
    /// The sampled slots' rows of the last batch window.  `sync` false queues the sampling and leaves the wait to the caller
    /// (the window's own wait covers it when it is queued before that wait).
    bool sample_rows(int S, std::string& err, bool sync = true);
    int32_t* h_commitb_ = nullptr; int32_t* m_commitb_ = nullptr;   // per slot [1, 0, pos, -1 ..], stride 2 + max_t
    int32_t* commitb_ = nullptr;
    float* tail_snap_b_ = nullptr;         ///< per (slot, QSA layer) indexer tail snapshot
    /// The window's segment table, one entry per row: staged from the host (mapped) at the start of the window and of
    /// the commit, so the GDN kernels take slot identity as data.
    basalt::kernels::SegRow* h_segb_ = nullptr; basalt::kernels::SegRow* m_segb_ = nullptr;
    basalt::kernels::SegRow* segb_ = nullptr;
    // each segment's first row alone (entries past the window's segments carry j = 1): the segment kernels launch one
    // block row a segment instead of one a window row
    basalt::kernels::SegRow* h_segf_ = nullptr; basalt::kernels::SegRow* m_segf_ = nullptr; basalt::kernels::SegRow* segf_ = nullptr;
    int segf_cap_ = 0;
    /// The QSA chain's segment tables (qsa_seg.hpp): one entry per row and per segment, staged with the segment table;
    /// the per-layer, per-slot pointers are uploaded once.
    basalt::kernels::QsaSeg* h_qseg_ = nullptr; basalt::kernels::QsaSeg* m_qseg_ = nullptr;
    basalt::kernels::QsaSeg* d_qrows_ = nullptr;   ///< kQsaSegMaxRows row entries, then the segment entries
    basalt::kernels::QsaSeg* d_qsegs_ = nullptr;
    std::vector<basalt::kernels::QsaSegSlot*> d_qslots_;   ///< per QSA layer ordinal: [slot] (null outside the stage)
    std::vector<basalt::kernels::KvSharedMap> shared_maps_;   ///< per QSA layer ordinal: shared CLOCK pool map (when batch_shared_)
    float** d_ple_slots_ = nullptr;        ///< each slot's PLE history
    float* ple_work_ = nullptr;            ///< each row's PLE history while the window runs
    bool batch_dm_ = false;                ///< a batch window runs the device-planned tail
    bool batch_stream_ = false;            ///< a slot's QSA K/V is streamed: batch windows resolve before attending
    bool batch_shared_ = false;            ///< streamed slots share one VRAM pool per QSA layer (KvSharedMap)
    bool batch_disk_ = false;              ///< streamed slots are disk-backed via shared KvDiskBacking
    void* arena_b_ = nullptr;
    int64_t last_pos_b_[basalt::kernels::kVerifyMaxT] = {};
    bool capture_batch(int R, std::string& err);
    void collect_profile();   // --profile: add the last window's stamps to prof_sum_
    bool capture_commit_batch(int R, std::string& err);
    bool capture_commit_side_batch(int R, std::string& err);
    bool capture_commit_gdn_batch(int R, std::string& err);
    bool stage_batch(const int* slots, const int* lens, int S, const int32_t* tokens, const int64_t* pos0, std::string& err);
    /// A zero-doorbell batch window's PLE rows are gathered after its graph is launched (the graph reads them behind the hand-off's
    /// flag): stage_batch leaves their keys here and run_slot_segs gathers them before ar_handoff.
    std::vector<uint32_t> ple_defer_keys_;
    size_t ple_defer_n_ = 0;
    basalt::kernels::SamplerParams sampling_ = [] {
        basalt::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();   ///< greedy by default; per-request via set_sampling
    basalt::models::qwen4exp::PhaseSampler phase_;   ///< per-phase sampling (thinking temperature until the `</think>` token)
    const int32_t* hist_d_ = nullptr;   // penalty-history row (set_history); null = no penalties apply
    int hist_len_ = 0;
    int head_from_ = 0;
    int32_t* h_head_from_ = nullptr; int32_t* m_head_from_ = nullptr;
    int32_t* h_pprev_ = nullptr; int32_t* m_pprev_ = nullptr;   ///< the window's two PLE predecessors (device gather)
    /// --exp ple_dev: a solo window's PLE rows are hashed and decoded on the GPU from the RAM table (ple_dev.hpp)
    const basalt::kernels::PleDev* ple_dev_ = nullptr;
    bool ple_dev_tried_ = false;
    void pick_ple_dev();
    bool head_sampling_ = true;          ///< set_head_sampling
    bool draft_probe_ = false;           ///< set_draft_probe
    float* row_bias_device_ = nullptr;      ///< resample_row's per-row bias override (e.g. ScriptGuard)
    uint32_t* row_mask_device_ = nullptr;   ///< resample_row's packed allow bitmask
    float* lp_buf_ = nullptr;            ///< row_logprobs: its scratch, kLogprobStride floats a row, then the picks
    size_t lp_cap_ = 0;                  ///< its rows
    int device_ = -1;                    ///< the device `init` ran on: run/commit switch to it (layer split)
    std::atomic<bool> released_{false};   // release_gpu_waits ran (maybe on the watchdog thread): no more windows
    bool all_resident_ = false;           ///< 100% of experts in [lb_, le_) resident in VRAM: zero-doorbell graph
    /// The zero-doorbell graph plans from the device residency table alone, so it is right only while every expert of
    /// the stage is in VRAM.  A prompt loan, a VRAM shrink or an adaptive swap marks some -1: the windows then run the
    /// doorbell graph (exec_nr_ / the batch key's top bit), its MoE tail planned on the device when the stage has one
    /// (tail_on).  refresh_ar() reads the host table before each window; false with `err` when the last commit could
    /// not be settled before the windows change graphs (settle_commit).
    bool ar_off_ = false;
    bool ar_forced_ = false;   ///< --force-zero-doorbell: all_resident_ whatever the residency table says
    bool ar_on() const { return (all_resident_ && !ar_off_) || (g_ != nullptr && g_->dense()); }   // (a dense model has no experts to plan: its windows ring no layer)
    bool refresh_ar(std::string& err);
    uint32_t* h_plan_err_ = nullptr; uint32_t* m_plan_err_ = nullptr;   // set by resident_plan on a -1 (zero-doorbell graph)
    bool device_plan_ = false;   // resident-only layers planned on the device
    uint32_t* skip_ = nullptr;   // per group, the ring whose plan the device built (0: the host's)
    unsigned long long* slot_off_d_ = nullptr;   // the slot offsets on the device
    /// The zero-doorbell graph's routed-expert counts [n_layers * n_expert] (device, ever growing): the plan kernels add
    /// one per routed entry, the server's expert map reads them (route_tally_read) since the host never sees the routing.
    uint32_t* tally_ = nullptr;
    uint32_t* route_done_ = nullptr;   ///< the arrivals of native_router_pair_plan_2048's blocks, zero between launches
    int64_t lb_ = 0, le_ = -1;           ///< set_stage: the layers this verifier runs (-1: to the last)
    const float* hand_in_ = nullptr;
    float* hand_out_ = nullptr;
    Verifier* next_ = nullptr;
    void* next_user_ = nullptr;
    bool ple_stage() const { return lb_ <= 1 && 1 < le_; }   ///< holds layer 1, where the PLE block runs
    void stage_inputs(int T, const int32_t* tokens, int64_t pos0);
    bool staged_ = false;
    bool capture_commit(int T, std::string& err);
    bool capture_commit_bucket(int b, std::string& err);
    bool record_window(int T, cudaStream_t cs, std::string& err);
    double prof_graph0_ = 0;                        // the graph's start to layer 0's first stamp (ns, summed)
    static constexpr int kProfPer = 33;              // stamps per layer (32 left the hc-read second
                                      // half's up-stamp at slot 32 = the next layer's slot 0: D8)
    bool prof_on_ = false;
    /// Batch windows' staged copies timed on the GPU (two stamps a layer, written around the copy when it runs inline) and the link rate they imply.
    unsigned long long* link_st_ = nullptr;
    unsigned long long* prof_ = nullptr;              // device: n_layers * kProfPer + 4 stamps
    std::vector<unsigned long long> prof_h_;
    double prof_sum_[2][kProfPer] = {};   // [GDN / QSA layers][stage]
    int64_t prof_windows_ = 0;

    const WeightTable* wt_ = nullptr;
    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    VerifyHits hits_;
    const NativeHead* head_ = nullptr;
    NativeHead::Form head_form_;   // head_'s form, which the arena's layout reads (no head: none of its buffers)
    bool head_on_ = false;
    int max_t_ = 0;
    int batch_seg_max_ = basalt::kernels::kSegMaxT;   // the widest segment a batch window commits (its slot window, at most kSegMaxT)
    bool allow_series_ = false;
    int series_rows_ = 0;
    int elastic_series_ = 0;
    std::unique_ptr<ElasticArray> series_arena_;
    uint16_t* other_taps_ = nullptr;
    bool series_layout(bool wide, std::string& err);
    int solo_max_t_ = basalt::kernels::kVerifySegMaxT;   // the widest solo window (the session's spec, at most kVerifySegMaxT)
    int last_t_ = 0;
    int last_cap_ = 0;   // captured row count of the last batch window (may round up from last_t_)
    int64_t last_pos0_ = 0;
    int32_t last_tokens_[basalt::kernels::kVerifyMaxT] = {};
    int64_t n_vocab_ = 0;
    cudaStream_t cs_ = nullptr;
    cudaStream_t sh_cs_ = nullptr;
    cudaStream_t sh_hi_ = nullptr;   // the shared expert's side stream at the greatest priority
    cudaStream_t sh_hi2_ = nullptr;  // its up projection's, beside the gate projection
    cudaEvent_t ev_sh2_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    cudaEvent_t ev_rg_ = nullptr;   ///< the router's launch, which also dotted the shared expert's gate input
    cudaStream_t qs_[3] = {nullptr, nullptr, nullptr};   // a QSA layer's branches
    cudaEvent_t qev_[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    cudaStream_t ring_hi_ = nullptr;   // the MoE ring's stream at the greatest priority
    cudaEvent_t ev_ring_ = nullptr, ev_ring_join_ = nullptr;
    cudaStream_t ple_s_ = nullptr;   // layer 1's PLE projections, from the window's start
    cudaStream_t ple_s2_ = nullptr;  // the value projection's, beside the key's
    cudaEvent_t ev_ple_fork_ = nullptr, ev_ple_join_ = nullptr, ev_ple_val_ = nullptr;
    bool ple_side_[2][basalt::kernels::kVerifySegMaxT + 1] = {};   // the window's graph computes them there (the host raises h_flag_[8] with the rows), per graph variant (exec_, exec_nr_) and row count
    cudaGraphExec_t exec_[basalt::kernels::kVerifySegMaxT + 1] = {};
    cudaGraphExec_t exec_nr_[basalt::kernels::kVerifySegMaxT + 1] = {};   // the doorbell variant of a stage that is all-resident otherwise
    // the commit by its form (every GDN layer, or the first with the later ones lazy) and its row bucket: the commit's
    // kept rows are claimed one at a time, and a bucket's graph holds only that many rows of k/v/g/b per thread
    static constexpr int kCommitBuckets = 3;
    static constexpr int kSeriesBucket = kCommitBuckets - 1;
    int commit_bucket(int n) const {
        // Even a short acceptance must use the graph with the wide stash and strides.
        if (elastic_series_ && max_t_ == series_rows_) return kSeriesBucket;
        return n <= 8 ? 0 : (n <= basalt::kernels::kSegMaxT ? 1 : 2);
    }
    cudaGraphExec_t commit_exec_[2][kCommitBuckets] = {};
    int last_keep_ = 0;   ///< the last commit's kept rows: the bound of an epoch's commit and its lazy layers
    struct SoloGraphs {
        cudaGraphExec_t exec[basalt::kernels::kVerifySegMaxT + 1] = {}, exec_nr[basalt::kernels::kVerifySegMaxT + 1] = {}, commit[2][kCommitBuckets] = {};
        bool stale[basalt::kernels::kVerifySegMaxT + 1] = {}, stale_nr[basalt::kernels::kVerifySegMaxT + 1] = {}, stale_commit[2][kCommitBuckets] = {};   // still pointed at an earlier session
        bool fork_ready[kForkMaxT + 1] = {};
        std::vector<uint8_t> in_place[2];   // in_place_
        uint64_t bound = 0;   // when its session was last bound (bind_tick_)
    };
    uint64_t bind_tick_ = 0;
    std::map<SessionState*, SoloGraphs> solo_sets_;   // the solo graphs of the sessions not bound now
    // The slots' sessions keep sets of their own (each its own instances, so a slot that runs alone again finds its graphs
    // captured); a session bound without one and not given a new one takes the least recently bound slot's set, and each
    // graph is pointed at it on its next capture (cudaGraphExecUpdate of the same work, no new memory).
    SessionState* home_ss_ = nullptr;
    bool stale_[basalt::kernels::kVerifySegMaxT + 1] = {}, stale_nr_[basalt::kernels::kVerifySegMaxT + 1] = {}, stale_commit_[2][kCommitBuckets] = {};
    /// `graph` into `ex`: an update of a graph that points at another session's state, else a new instance.
    bool place_graph(cudaGraphExec_t& ex, bool& stale, cudaGraph_t graph, unsigned long long flags);

    // mapped staging (host pointer, device alias)
    int32_t* h_tok_ = nullptr;   int32_t* m_tok_ = nullptr;     // token_words(T)
    int32_t* h_step_ = nullptr;  int32_t* m_step_ = nullptr;    // T * kStepCount
    int32_t* h_pos_ = nullptr;   int32_t* m_pos_ = nullptr;     // T * n_head
    // [n_keep, n_keep-1, pos_0 .. pos_{T-1}, the GDN layers' in-place words (GdnCommitLayers::in_place), epoch]
    int32_t* h_commit_ = nullptr; int32_t* m_commit_ = nullptr;
    float* h_ple_ = nullptr;     float* m_ple_ = nullptr;       // T * n_embd
    int32_t* h_out_ = nullptr;   int32_t* m_out_ = nullptr;     // T argmax ids
    int32_t* h_q_ = nullptr;     int32_t* m_q_ = nullptr;       // the probe's tokens: the window's drafts
    float* h_qp_ = nullptr;      float* m_qp_ = nullptr;        // the probe's probabilities
    int32_t* h_top_ = nullptr;   int32_t* m_top_ = nullptr;     // T * kTopIds: the sampled rows' kept lists
    bool top_valid_ = false;                                    // the last window wrote them
    float* h_x_ = nullptr;       float* m_x_ = nullptr;         // doorbell payload: T * n_embd
    int32_t* h_ids_ = nullptr;   int32_t* m_ids_ = nullptr;     // T * k
    uint32_t* h_seq_ = nullptr;  uint32_t* m_seq_ = nullptr;
    uint32_t* h_flag_ = nullptr; uint32_t* m_flag_ = nullptr;
    uint32_t* h_flagA_ = nullptr; uint32_t* m_flagA_ = nullptr;  // the GPU plan is in place
    uint32_t* h_flagB_ = nullptr; uint32_t* m_flagB_ = nullptr;  // the PCIe share's DMA copies have landed
    std::function<void()> post_launch_;
    std::function<void()> served_hook_;
    std::function<void()> taps_hook_;   ///< set_taps_hook
    cudaEvent_t df_taps_ev_ = nullptr;  ///< df_taps_event
    cudaEvent_t fence_ev_ = nullptr;      // dm_fence
    bool landed_glue_ = true;             // every device-planned layer captured so far ran dec_moe_glue
    cudaEvent_t commit_done_ = nullptr;   // recorded after an async commit (set_commit_async); see wait_commit
    bool commit_pending_ = false;
    int commit_deferred_ = 0;   ///< commit_defer's kept rows, its graph not launched yet
    bool go_recorded_ = false;  ///< ev_commit_go_ already marks the window the deferred commit follows
    bool early_ = false;        ///< commit_early launched the last window's commit graph
    // The async commit's own stream, after an event on cs_.  The next window's first node (the finisher) takes what the
    // commit has not claimed and returns once it is complete; h_pend_ is the epoch whose begin kernel has run.
    cudaStream_t cm_ = nullptr;
    cudaEvent_t ev_commit_go_ = nullptr;
    basalt::kernels::CommitCtl* commit_ctl_ = nullptr;
    uint32_t* h_pend_ = nullptr; uint32_t* m_pend_ = nullptr;   // the epoch the commit's begin kernel last started
    uint32_t commit_epoch_ = 0;
    // the one-row window's GDN layers whose mid chain writes them in place, per graph variant (exec_[1], exec_nr_[1]),
    // by GDN index; in_place_run_: the variant the last window ran (-1: a wider window)
    std::vector<uint8_t> in_place_[2];
    int in_place_run_ = -1;
    /// h_commit_ for a commit of `n_keep` rows of the last window, the epoch advanced.
    void stage_commit(int n_keep);
    bool commit_in_window() const;   // the last window wrote its own commit (a one-row window, every GDN layer in place)
    int fin_blocks_ = 0;
    int mid_max_t_ = 4;
    bool gdn_in_place_ = true;   // a one-row window's mid chain writes the GDN state in place (--exp gdn_in_place=0: the commit replays it)
    bool mid_rec_flags_ = false;   // --exp mid_rec_flags=1: the mid chain's rec heads wait on per-tile flags
    // Lazy GDN layers (lazy_on): the commit graph and the finisher take only the first GDN layer; the later ones are
    // committed inside the next solo window, on lz_s_ from the previous layer's FFN read (that layer's own items and,
    // until the previous layer's combine has its CPU rows, later ones), joined before the layer's GDN kernels.  The
    // same launches (and one before each QSA layer) read the next layer's projection weights into L2 while the
    // previous layer's combine waits for the CPU pool or the peer's rows.
    cudaStream_t lz_s_ = nullptr;
    cudaEvent_t lz_fork_ = nullptr, lz_join_ = nullptr;
    bool lz_pending_ = false;                       ///< a commit whose lazy layers no window has applied yet
    bool finisher_on() const;                        ///< solo windows start with the finisher
    bool lazy_on() const;                            ///< the GDN layers after the first are committed lazily
    /// A commit takes its GDN layers in the form of the graphs that ran its window (lazy_on follows tail_on), and the next
    /// window's finisher and lazy launches claim in that same form.  Before the windows change graphs the last commit ends
    /// whole in its own form, its epoch marked finished and no lazy layer owed.
    bool settle_commit(std::string& err);
    bool commit_begun() const;                       ///< the begin kernel of the last async commit has run
    /// a launch on cs_ outside the solo windows follows the async commit (and its lazy layers, unless `solo`)
    void order_after_commit(bool solo = false);
    void apply_lazy();                               ///< the pending lazy layers on cm_, before commit_done_
    basalt::kernels::GdnCommitLayers commit_gdn_args() const;
    basalt::kernels::GdnCommitLayers commit_gdn_layer(int64_t gdn_index) const;   ///< one GDN layer's commit
    basalt::kernels::GdnCommitLayers commit_gdn_lazy_args() const;              ///< the lazy layers' commit
    static void raise_flag_b(void* ctx);
    static void raise_flag(uint32_t* flag, uint32_t value);
    int32_t* h_plan_ = nullptr;  int32_t* m_plan_ = nullptr;     // counts | start | dst | tok | ptr (as int32 pairs)
    int64_t plan_i32_ = 0;                                        // int32 words in the plan block
    GpuPlanSink sink_;
    int route_tail_skip_ = 0;
    float route_file_frac_ = 0.0f;
    float route_prior_ = 0.0f;
    uint32_t cur_layer_ = 0;
    static void publish_plan(void* ctx);
    void set_plan_slot();
    float* h_ymiss_ = nullptr;   float* m_ymiss_ = nullptr;     // T * k * n_embd

    // device
    void* arena_ = nullptr;
    uint64_t arena_held_ = 0;
    // the dense STQ-Trellis decode scratch (meta.dense_stq): one carve shared by every STQ projection of the
    // window's layers on this card, so no two of their gemms ever run beside each other (the fused and forked
    // native paths are off while any projection is STQ)
    void* stq_sc_buf_ = nullptr;
    basalt::kernels::StqDecodeScratch stq_sc_ = {};
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *commit_ = nullptr;
    float *ple_ = nullptr, *emb_ = nullptr, *R_ = nullptr, *mixed_ = nullptr, *bo_ = nullptr;
    float *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *xn_ = nullptr;
    uint8_t* xq_ = nullptr;                                   // T columns of q8_1
    uint8_t* sh_xq_ = nullptr;                                // T columns of q8_1 for shared expert branch
    float *qkv_L_ = nullptr, *h_L_ = nullptr, *gate_L_ = nullptr, *beta_L_ = nullptr;   // per GDN layer
    float *z_ = nullptr, *y_ = nullptr;
    float* gab_ = nullptr;                                    // a batch window's GDN gates: alpha [T][HV], then beta
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *idx_raw_L_ = nullptr;
    float *qidx_ = nullptr, *scores_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr, *attn_scratch_ = nullptr;
    float* tail_snap_ = nullptr;                              // per QSA layer
    int32_t* sel_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *hit_out_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr;
    int32_t* plan_ = nullptr;                                     // device copy of the plan block
    uint8_t* staging_ = nullptr;                                  // VRAM slots for the PCIe share of the misses
    static constexpr int64_t kStagingBlobs = 16;
    static constexpr int64_t kStagingHost = 48;                   // staging blobs the host-planned windows' bus share holds (the device tail's stay kStagingBlobs)
    static constexpr int64_t kPcieGroupRowsHost = 16;             // the host-planned windows' PCIe groups side by side
    static constexpr int64_t kPcieGroupRows = 4;                  // the PCIe call's groups side by side (of <= 16)
    uint8_t* hit_xq_ = nullptr;
    uint8_t* nat_xq_ = nullptr;   // q8_1 activations for a native pack's grouped experts
    uint16_t* xh16_ = nullptr;    // f16 (NVFP4) or bf16 (MXFP8) activation rows for the tensor-core experts (tile_type)
    // the format of layer l's routed experts when this card runs them on tensor cores (kernels/moe_ffn.hpp's tiles, 2048 x
    // 512), 0 when it does not: NVFP4 (40) in the zero-doorbell graph; MXFP8 (46) in every window, the tiles being its
    // decode kernels (the device-planned tail's and the host-planned windows' groups too)
    int tile_type(int64_t l) const;
    int tile_format(int64_t l) const;   // the layer's tile format whatever the residency (tile_type's, before the all-resident gate)
    // the zero-doorbell graph's routed experts of layer l on the tiles
    bool tile_layer(int64_t l) const { return ar_on() && tile_type(l) != 0; }
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    void* v8_descs_ = nullptr;    // Exl3ExpertDesc[n_layers * n_expert] for v8 per-expert PAIR1 layers (null when uniform)
    float *head_mixed_ = nullptr, *head_inj_ = nullptr, *head_logits_ = nullptr;
    // head split: CUDA0 computes rows [0, hs_rows_), the peer the rest; hs_rows_ 0 means no split
    int hs_rows_ = 0, hs_dev_ = -1;
    void* hs_w_ = nullptr;           // peer: head rows [hs_rows_, n_vocab_)
    void* hs_xq_ = nullptr;          // peer: the head's q8_1 input
    float* hs_y_ = nullptr;          // peer: its logits, T rows of n_vocab_ - hs_rows_
    float* hs_y0_ = nullptr;         // CUDA0: its logits, T rows of hs_rows_
    void* hs_hxq_ = nullptr;         // pinned staging of the input
    float* hs_hy_ = nullptr;         // pinned staging of the peer's logits
    cudaStream_t hs_s_ = nullptr;    // peer
    cudaEvent_t hs_in_ = nullptr;    // CUDA0: the input is staged
    cudaEvent_t hs_out_ = nullptr;   // peer: its logits are staged
    // the two-stage head's split (hs_two_): the peer screens its rows on its copy against CUDA0's published thresholds
    // and lists its scored entries; CUDA0 screens the rest and writes the list into its columns.  The cards meet in
    // host memory (the link, the input and the list blocks), the peer's part queued behind its persistent window.
    bool hs_two_ = false;
    int* hs_k_ = nullptr;             // peer: the list length fetched with the input
    void* hs_scr_ = nullptr;          // peer: its two-stage scratch
    void* hs_link_ = nullptr;         // pinned, both cards: the window number and each card's words
    void* hs_input_ = nullptr;        // pinned, both cards: CUDA0's q8_1 columns and list length
    void* hs_list_ = nullptr;         // pinned, both cards: the peer's listed entries
    // GDN mixer split by key head: CUDA0 owns key heads [0, gs_nk0_), the peer the rest; gs_nk0_ 0 means no split
    struct GsLayer {   // peer: one GDN layer's weights for its heads (gdn_head_split.hpp layout)
        void *wqkv = nullptr, *wz = nullptr, *wo = nullptr;
        void *wqkv0 = nullptr, *wz0 = nullptr, *wo0 = nullptr;   // CUDA0: its heads' packed qkv/z rows, out columns
        float *conv_w = nullptr, *dt = nullptr, *ssm_a = nullptr, *gamma = nullptr;
        uint16_t *wa = nullptr, *wb = nullptr;
        int tq = -1, tz = -1, to = -1;
    };
    int gs_nk0_ = 0, gs_dev_ = -1;
    std::vector<GsLayer> gs_layers_;   // by GDN layer index
    float* gs_state_ = nullptr;        // peer: its heads' recurrent state and conv history, per GDN layer
    // the mixer doorbell (DmPeerArgs::mix): mapped q8_1 rows per ring; peer: which rings have one, the rows' copy
    uint8_t *gs_h_xq_ = nullptr, *gs_m_xq_ = nullptr;
    uint8_t* gs_mix_ = nullptr;
    void* gs_pxq_ = nullptr;
    // mapped: the fp32 rows per ring and the peer's out-projection partial; peer: the layer table and its scratch;
    // CUDA0: its heads' packed qkv / z
    float *gs_h_x_ = nullptr, *gs_m_x_ = nullptr, *gs_h_part_ = nullptr, *gs_m_part_ = nullptr;
    basalt::kernels::DmMixLayer* gs_mixl_ = nullptr;
    float* gs_pscr_ = nullptr;
    float *gs_qkv0_ = nullptr, *gs_z0_ = nullptr;
    // the peer's commit of its heads (the window's rows in gs_pscr_); live: gs_state_ holds the truth of its heads for
    // session gs_ss_ (CUDA0's copies of them are stale); split: the last window ran split
    basalt::kernels::GdnCommitLayers gs_ca_;
    bool gs_live_ = false, gs_split_ = false;
    bool gs_commit_pending_ = false;
    cudaEvent_t gs_commit_done_ = nullptr;
    SessionState* gs_ss_ = nullptr;
    float *gs_h_full_ = nullptr, *gs_h_slice_ = nullptr;   // pinned staging for gs_move: CUDA0's whole layers, the slice
    uint8_t* vhead_scratch_ = nullptr;   // the two-stage head's histogram and row list (q6k_vhead, q80p_vhead)
    int32_t* head_from_d_ = nullptr;
    int32_t* head_keep_d_ = nullptr;     // q80p_vhead's list length, read by the captured head (null: no such head)
    int head_keep_set_ = 0;              // the value last written to head_keep_d_ (the arena starts it at 0)
    mutable bool head_screened_ = false;   // the last window's head was two-stage: only its top rows are exact
    float *sh_gate_ = nullptr, *sh_up_ = nullptr, *sh_g_ = nullptr;
    float* hist_snap_ = nullptr;                              // T * NG_HIST * hc_dim
    float* ple_win_ = nullptr;   // 2 * T * hc_dim
    float *ple_key_ = nullptr, *ple_val_ = nullptr;   // the PLE key / value projections: T * HC * N, T * N
    void* ple_q8_ = nullptr;     // a native PLE key's q8_1 rows: native_q8_1_bytes(N, T)
    struct PleAsync;
    PleAsync* ple_async_ = nullptr;
    void ple_async_start(basalt::kernels::PleTable* table, const uint32_t* rows, size_t T);
    bool ple_async_join(std::string& err);
    void ple_async_stop();
    int64_t cap_ = 0, max_blocks_ = 0, attn_scratch_floats_ = 0;
    // 2-GPU Tensor Parallelism state
    Verifier* tp_peer_ = nullptr;
    const basalt::kernels::TpSync* tp_sync_ = nullptr;
    int tp_rank_ = -1;
    const void* tp_head_w_ = nullptr;
    float* tp_head_logits_ = nullptr;
    float* tp_peer_logits_ = nullptr;
    int tp_peer_ld_ = 0;
    const float* tp_r1_rows_ = nullptr;
    int tp_r0_ = 0, tp_r1_ = 0;
