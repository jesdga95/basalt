// Verifier window and stage operations. Included in basalt::core after the class definition.
#pragma once

/// Bucketed graph row count for an R-row zero-doorbell batch window: exact up to 32, step 8 up to 64, step 16 past 64.
inline constexpr int Verifier::batch_graph_bucket(int R, int max_t) {
    if (R <= kBatchGraphDense) return R;
    const int step = R <= kBatchGraphMid ? kBatchGraphMidStep : kBatchGraphStep;
    const int rounded = ((R + step - 1) / step) * step;
    return rounded < max_t ? rounded : max_t;
}

/// Number of distinct bucketed batch graph row counts in [1, max_t].
inline constexpr int Verifier::batch_graph_count(int max_t) {
    if (max_t <= 0) return 0;
    int n = 0, prev = 0;
    for (int r = 1; r <= max_t; ++r) {
        const int b = batch_graph_bucket(r, max_t);
        if (b != prev) { ++n; prev = b; }
    }
    return n;
}

/// Zero-doorbell graphs mask padded rows to reuse buckets. CPU experts require exact row counts.
inline int Verifier::batch_graph_rows(int R) const {
    return ar_on() ? batch_graph_bucket(R, max_t_) : R;
}

/// Before init, assign the expert tier that the verifier drives through a persistent kernel and mapped rings.
inline void Verifier::set_peer(PeerExperts* peer, bool kv_loan_expected) {
    peer_ = peer;
    kv_loan_expected_ = kv_loan_expected;
}

// Without a peer, this path sends nonresident experts to the CPU. Residency-dependent routing is excluded.
// Solo windows of more rows than the tail holds plan on the host; segmented windows have a device row limit.
inline bool Verifier::loan_cpu_misses(int segmented_rows) const {
    return tail_on() && route_prior_ <= 0 && route_tail_skip_ <= 0 &&
           (segmented_rows == 0 ? dm_rows_ >= solo_max_t() : (batch_dm_ && segmented_rows <= dm_rows_));
}

/// The base model's R-row batch window's graphs (this doorbell variant) and its commit's are captured: such a window captures nothing.
inline bool Verifier::batch_rows_held(int R) const {
    const int rb = batch_graph_rows(R);
    const auto x = exec_bm_.find(bkey(rb) & ~1ull);
    const auto c = commit_bm_.find(rb);
    return x != exec_bm_.end() && x->second != nullptr && c != commit_bm_.end() && c->second != nullptr;
}

/// The sampling the verify window's head applies (temperature / top_p / top_k / seed).  Set per
/// request; greedy by default.  The sampling itself runs OUTSIDE the captured graph - its
/// parameters would otherwise be baked forever - so this can change between requests freely.
inline void Verifier::set_sampling(const basalt::kernels::SamplerParams& sp) {
    sampling_ = sp;   // row t of a window at pos0 draws Philox(seed, pos0 + t): see run()
    phase_.reset(sp.think_temperature, sp.think_close_id, sp.think_close_seq, sp.think_close_seq_n);
    if (next_) next_->set_sampling(sp);
}

/// The penalty histories for `sampling_.penalty_last_n`: ONE ROW PER WINDOW ROW, T rows of `history_len` int32
/// slots at that stride (`basalt::kernels::penalty_rows` builds them), most recent token LAST, unused front slots
/// -1 (the kernel reads only the tail window).  Row t follows the window's drafts 1..t.  Null disables the
/// penalties entirely - the neutral run's sampling call is byte-for-byte the plain one.  The engine re-uploads the
/// rows before every window; the buffer must hold kVerifyMaxT rows and stay alive across the request.
inline void Verifier::set_history(const int32_t* history, int history_len) {
    hist_d_ = history;
    hist_len_ = history_len;
    if (next_) next_->set_history(history, history_len);
}

/// LAYER SPLIT (multi-GPU): this verifier runs layers [layer_begin, layer_end) of every window.  A stage that
/// does not start at layer 0 takes its residual from `handoff_in` instead of embedding the tokens; a stage that
/// does not end at the last layer writes its residual to `handoff_out` and has no head.  The hand-off holds,
/// per token, the residual R (hc x n_embd), the last layer's pending write bo (n_embd) and inject (hc): the next
/// stage folds that write into its first read exactly as the unsplit window does, so the split is bit-exact.
/// Both pointers must be device-visible (mapped pinned memory, portable when the stages are on two devices).
/// Set before `init`.  Default: the whole model, no hand-off.
inline void Verifier::set_stage(int64_t layer_begin, int64_t layer_end, const float* handoff_in, float* handoff_out) {
    lb_ = layer_begin; le_ = layer_end; hand_in_ = handoff_in; hand_out_ = handoff_out;
}

/// 2-GPU Tensor Parallelism: configure Rank 0 (paired with Rank 1's Verifier) or Rank 1 before init().
inline void Verifier::set_tp_rank0(Verifier* peer, const basalt::kernels::TpSync* sync, int r0, int r1) {
    tp_peer_ = peer;
    tp_sync_ = sync;
    tp_rank_ = 0;
    tp_r0_ = r0;
    tp_r1_ = r1;
}

inline void Verifier::set_tp_rank1(const basalt::kernels::TpSync* sync, const void* head_w, float* head_logits, int r0, int r1) {
    tp_sync_ = sync;
    tp_rank_ = 1;
    tp_head_w_ = head_w;
    tp_head_logits_ = head_logits;
    tp_r0_ = r0;
    tp_r1_ = r1;
}

/// hands it over (empty if none) to run elsewhere: the next `run` no longer sees it
inline std::function<void()> Verifier::take_post_launch() {
    std::function<void()> f = std::move(post_launch_);
    post_launch_ = nullptr;
    return f;
}

/// A slot's sampling (temperature / top_p / top_k / min_p / seed / penalties, the histories by set_batch_history):
/// its row is drawn again on the last stage with Philox(seed, position), as a solo window draws it.  Greedy by
/// default.  Set on the first stage, it reaches the last.
/// A slot's rows of the image position table (mrope.hpp): its rows' rotary positions are staged as table rows
/// `offset + cell`, so slots with different image layouts rotate by their own table rows (0: the identity rows).
inline void Verifier::set_slot_rope_offset(int slot, int32_t offset) {
    if (slot >= 0) {
        if ((size_t) slot >= slot_rope_off_.size()) slot_rope_off_.resize((size_t) slot + 1, 0);
        slot_rope_off_[(size_t) slot] = offset;
    }
    if (next_) next_->set_slot_rope_offset(slot, offset);
    if (tp_peer_) tp_peer_->set_slot_rope_offset(slot, offset);
}

/// The solo windows' offset into the same table (the bound slot's): their rows rotate by table rows `offset + cell`.
inline void Verifier::set_solo_rope_offset(int32_t offset) {
    solo_rope_off_ = offset;
    if (next_) next_->set_solo_rope_offset(offset);
    if (tp_peer_) tp_peer_->set_solo_rope_offset(offset);
}

/// The adapter slot `slot`'s rows run with from its next batch window on (an index into the geometry's bank, -1: the base
/// model). A window's rows are all the base model's or all adapted; the solo windows are the base model's.
inline void Verifier::set_slot_adapter(int slot, int adapter) {
    if (slot >= 0 && slot < (int) slot_ad_.size()) slot_ad_[(size_t) slot] = adapter;
    if (next_) next_->set_slot_adapter(slot, adapter);
}

inline void Verifier::set_slot_sampling(int slot, const basalt::kernels::SamplerParams& sp) {
    basalt::models::qwen4exp::set_slot_params(slot_sp_, slot, sp);
    if (next_) next_->set_slot_sampling(slot, sp);
}

/// The next batch window's penalty histories: one row of `len` int32 per window row (penalty_rows), on the last
/// stage's device; a row of a slot with a penalty window is drawn with its tail.  Null: the window has no penalties.
inline void Verifier::set_batch_history(const int32_t* rows, int len) {
    bh_d_ = rows;
    bh_len_ = len;
    if (next_) next_->set_batch_history(rows, len);
}

/// Whether session `s` holds a set of solo graphs (bound now, or kept for it).
inline bool Verifier::has_solo_set(SessionState* s) const {
    if (s != ss_) return solo_sets_.count(s) > 0;
    for (int f = 0; f < 2; ++f)
        for (int b = 0; b < kCommitBuckets; ++b)
            if (commit_exec_[f][b] != nullptr) return true;
    return exec_[0][1] != nullptr || exec_[1][1] != nullptr;
}

/// The block drafter's taps: once the attention read of layer l + 1 has completed layer l (one of `layers`, slot k),
/// that read's mix of each window row, or the mean of its streams (hc_mean), goes to taps + r * ld + k * n_embd.  Set
/// before the windows are captured.  The last layer of `layers` (the model's last) reads the final norm's mix instead
/// (the head's read).
inline void Verifier::set_dflash2_taps(uint16_t* taps, int64_t ld, std::vector<int> layers, bool hc_mean) {
    df_taps_ = taps;
    df_ld_ = ld;
    df_layers_ = std::move(layers);
    df_hc_mean_ = hc_mean;
    if (lb_ == 0 && next_ == nullptr && df_taps_ev_ == nullptr)
        (void) cudaEventCreateWithFlags(&df_taps_ev_, cudaEventDisableTiming);
}

static_assert(Verifier::batch_graph_bucket(1, 256) == 1 && Verifier::batch_graph_bucket(32, 256) == 32);
static_assert(Verifier::batch_graph_bucket(33, 256) == 40 && Verifier::batch_graph_bucket(64, 256) == 64);
static_assert(Verifier::batch_graph_bucket(65, 256) == 80 && Verifier::batch_graph_bucket(255, 256) == 256);
static_assert(Verifier::batch_graph_bucket(65, 70) == 70 && Verifier::batch_graph_count(16) == 16);
static_assert(Verifier::batch_graph_count(64) == 36 && Verifier::batch_graph_count(128) == 40 && Verifier::batch_graph_count(256) == 48);
