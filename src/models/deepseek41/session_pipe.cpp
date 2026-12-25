// src/models/deepseek41/session_pipe.cpp - lab: LAB_PIPE=1: a lone chat on both cards at once: while the second card runs its layers for a token, the first runs its own for the one the drafter expects next.
#include "basalt/core/lab_clock.hpp"
#include "basalt/platform/compiler.hpp"
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

namespace {
using Clock = std::chrono::steady_clock;
double ms_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

/// Waits until `a` is no longer (or, `equal`, is) `v`: looks for a while before it sleeps, as a half ends within some milliseconds.
void until(const std::atomic<uint32_t>& a, uint32_t v, bool equal) {
    for (int spin = 0;; ++spin) {
        const uint32_t now = a.load(std::memory_order_acquire);
        if ((now == v) == equal) return;
        if (spin < 200000) platform::cpu_relax();
        else a.wait(now, std::memory_order_acquire);
    }
}
}  // namespace

bool Session::pipe_wanted() const {
    static const bool on = [] { const char* v = std::getenv("LAB_PIPE"); return v != nullptr && v[0] == '1'; }();
    return on && (lab::Alt::get().every == 0 || lab::Alt::get().now == 1) && split_ && lead_ == nullptr && drafter_ && drafter_card_ == head_ && feat_first_on_[0] < 0 && dump_dir_.empty() && m_.mirrored() < 0 && look_limit() <= 0.0f;
}

// The twin has this session's place on the first card: its streams, its rows and the caches, which only one of the two uses at a time. Its own are the word table's rows, the embedding and the graphs
// (a guessed row's differ: the compressor waits with it).
bool Session::pipe_open(std::string& err) {
    if (pipe_) return true;
    ToCard here(*this, 0);
    auto q = std::make_unique<Pipe>();
    q->twin = std::make_unique<Session>(m_);
    Session& t = *q->twin;
    t.lead_ = this;
    t.nc_ = nc_, t.split_ = split_, t.xcut_ = xcut_, t.head_ = head_, t.peer_ = peer_;
    t.drafter_card_ = drafter_card_, t.drafter_dev_ = drafter_dev_, t.drafter_ = drafter_, t.dwin_ = dwin_;
    t.feat_last_ = feat_last_, t.feat_first_on_[0] = feat_first_on_[0], t.feat_first_on_[1] = feat_first_on_[1], t.feat_layers_ = feat_layers_;
    t.cs_[0].dev = cs_[0].dev, t.cs_[1].dev = cs_[1].dev;
    t.stream_ = stream_, t.mix_st_ = mix_st_, t.row_st_ = row_st_, t.eng_st_ = eng_st_;
    t.eng_go_ = eng_go_, t.feat_ev_ = feat_ev_, t.feat_xfer_ev_ = feat_xfer_ev_, t.eng_ev_ = eng_ev_;
    std::copy(mix_ev_, mix_ev_ + 4, t.mix_ev_);
    std::copy(row_ev_, row_ev_ + 2, t.row_ev_);
    t.x_ = x_, t.x2_ = x2_, t.cur_ = cur_, t.normed_ = normed_, t.attn_out_ = attn_out_, t.moe_out_ = moe_out_, t.sh_out_ = sh_out_, t.ffn_sum_ = ffn_sum_;
    t.coef_a_ = coef_a_, t.coef_f_[0] = coef_f_[0], t.coef_f_[1] = coef_f_[1], t.hc_ws_ = hc_ws_, t.rlogits_ = rlogits_, t.rw_ = rw_, t.ids_ = ids_, t.q8_ = q8_;
    t.dfeat_ = dfeat_, t.ekv_ = ekv_, t.eq8_ = eq8_;
    t.rows_[0] = rows_[0], t.rows_[1] = rows_[1];
    t.head_g_.assign(head_g_.size(), nullptr);
    t.tail_g_.assign(tail_g_.size(), nullptr);
    for (Session* s : {this, &t}) s->pipe_head_g_.assign((size_t) g_.n_layers * 4, nullptr), s->pipe_tail_g_.assign((size_t) g_.n_layers, nullptr);
    t.eids_.resize(eids_.size()), t.erows_.resize(erows_.size()), t.eread_.resize(eread_.size()), t.efirst_ = efirst_;
    for (const auto& r : eraw_) t.eraw_.emplace_back(r.size());
    const size_t row = (size_t) m_.pack().engram.hash.n_cols() * 256 * kMaxWindow;
    for (size_t k = 0; k < eraw_.size(); ++k) {
        float *h = nullptr, *d = nullptr;
        if (cudaHostAlloc((void**) &h, row * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess) {
            err = "out of host memory for the pipe's rows of the word table";
            return false;
        }
        t.erow_h_.push_back(h);
        t.erow_d_.push_back(d);
    }
    if (cudaHostAlloc((void**) &t.h_emb_, (size_t) g_.n_embd * kMaxWindow * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {
        err = "out of pinned host memory for the pipe";
        return false;
    }
    for (int c = 0; c < nc_; ++c) t.op_[(size_t) c].reset(op_[(size_t) c].get());   // borrowed (~Session lets go of them)
    t.ops_ = t.op_[0].get();
    pipe_ = std::move(q);
    pipe_->thread = std::thread([this] { pipe_loop(); });
    basalt::log::info("basalt deepseek41", "lab pipe: the first card runs its layers for the token the drafter expects next while the second card is at the one before");
    return true;
}

void Session::pipe_loop() {
    Pipe& q = *pipe_;
    Session& t = *q.twin;
    cudaSetDevice(t.cs_[0].dev);
    for (uint32_t seen = 0;; ++seen) {
        until(q.given, seen, /*equal=*/false);
        if (q.quit) return;
        const auto t0 = Clock::now();
        q.ok = t.first_half(q.token, q.pos);
        q.first += ms_between(t0, Clock::now());
        q.ended.store(seen + 1, std::memory_order_release);
        q.ended.notify_all();
    }
}

// Gives the first card its layers of `token` at `pos`; the job before has ended. `before`: the token at pos - 1 when this session's history does not hold it yet (it is at that window).
void Session::pipe_start(int32_t token, int64_t pos, const int32_t* before) {
    Pipe& q = *pipe_;
    Session& t = *q.twin;
    const size_t known = (size_t) pos - (before != nullptr ? 1 : 0);   // of this session's own tokens
    bool same = q.same && t.hist_.size() >= known && hist_.size() >= known;
    for (size_t i = known > 32 ? known - 32 : 0; same && i < known; ++i) same = t.hist_[i] == hist_[i];
    if (!same) t.hist_.assign(hist_.begin(), hist_.begin() + (std::ptrdiff_t) std::min(known, hist_.size()));
    else t.hist_.resize(known);
    if (before != nullptr) t.hist_.push_back(*before);
    q.same = true;
    t.whole_from_ = whole_from_, t.reply_from_ = reply_from_;
    q.token = token, q.pos = pos, q.ok = false;
    q.stop.store(false, std::memory_order_relaxed);
    m_.piper() = this;
    q.given.fetch_add(1, std::memory_order_release);
    q.given.notify_all();
}

void Session::pipe_wait() { until(pipe_->ended, pipe_->given.load(std::memory_order_relaxed), /*equal=*/true); }

void Session::pipe_stop() {
    pipe_->stop.store(true, std::memory_order_relaxed);
    pipe_wait();
}

void Session::pipe_settle() {
    if (!pipe_) return;
    pipe_stop();
    pipe_->token = -1, pipe_->live = false, pipe_->same = false, pipe_->last = {};
    {
        const std::lock_guard<std::mutex> g(pipe_->mu);
        pipe_->names.clear();
    }
    if (m_.piper() == this) m_.piper() = nullptr;
}

// The twin's: layers 0 to the cut for one token, whose rows then wait in a hand-off slot. The caches take it as a window's row that may still be dropped.
bool Session::first_half(int32_t token, int64_t pos) {
    err_.clear();
    LossyWindow lossy(*this, 0, 1);
    if (lossy_ && (!wait_start().empty() || !care_ids().empty())) set_care(care_ids().empty() ? 0u : careful_tokens(&token, 1, pos), pos, 0, 1);
    op_[0]->set_as_window(true);
    const bool ok = step_impl(&token, 1, pos, false, nullptr, nullptr, Half::First);
    op_[0]->set_as_window(false);
    if (!ok) {   // given up, or failed: nothing of it may still run
        for (cudaStream_t s : {stream_, mix_st_, eng_st_, row_st_}) (void) cudaStreamSynchronize(s);
        drop_row0();
        op_[0]->end_window();
    }
    return ok;
}

// The names of the first card's map for layers of this card, left by the other thread: the window they are for comes after the one at work.
void Session::take_sent(int il) {
    std::vector<Foresee::Name> got;
    {
        const std::lock_guard<std::mutex> g(pipe_->mu);
        got.swap(pipe_->names);
    }
    if (got.empty()) return;
    (void) il;
    std::string err;
    core::ExpertTier* const tier = op_[(size_t) card_]->expert_tier(err);
    if (tier == nullptr) return;
    static const int most = [] { const char* v = std::getenv("LAB_FORESEE_MOST"); return v != nullptr ? std::clamp(std::atoi(v), 1, 32) : 8; }();
    int32_t pick[32];
    int k = 0;
    const int lo = m_.tier_lo(card_);
    for (const Foresee::Name& n : got) {
        const int l = n.id / g_.n_expert - lo, e = n.id % g_.n_expert;
        if (tier->at_hand_or_coming(l, e)) tier->keep_for_now(l, e, true, 2);
        else if (k < most) pick[k++] = n.id;
    }
    std::sort(pick, pick + k);
    for (int i = 0; i < k; ++i) {
        const int l = pick[i] / g_.n_expert - lo, e = pick[i] % g_.n_expert;
        seen_[2] += 1, seen_[3] += tier->early(l, e, nullptr, 0, 1);
        tier->keep_for_now(l, e, true, 2);
    }
}

model::Result Session::pipe_window(const model::DecodeRequest& r) {
    std::string err;
    const int32_t token = r.tokens[0];
    const int64_t pos = r.pos;
    if (m_.piper() != nullptr && m_.piper() != this) settle();
    if (!pipe_open(err)) return {model::Status::Error, err};
    Pipe& q = *pipe_;
    if (reply_from_ < 0 || pos < reply_from_) reply_from_ = pos;
    in_prompt_ = false;
    careful_pos_ = -1;
    const auto t0 = Clock::now();
    const double between = q.last != Clock::time_point{} ? ms_between(q.last, t0) : 0.0;
    q.between += between;
    if (q.token != token || q.pos != pos) {   // no draft came between, or this is the first window
        pipe_stop();
        pipe_start(token, pos, nullptr);
        ++q.none;
    }
    pipe_wait();
    if (!q.ok) {   // it was given up, or a guess found no room: now it counts
        pipe_start(token, pos, nullptr);
        pipe_wait();
        if (!q.ok) {
            err = q.twin->err_.empty() ? "deepseek41: the first card's half of a window failed" : q.twin->err_;
            pipe_settle();
            return {model::Status::Error, err};
        }
    }
    const auto t1 = Clock::now();
    q.wait += ms_between(t0, t1);
    q.live = true;
    Session& t = *q.twin;
    hand_x_ = t.hand_x_, hand_coef_ = t.hand_coef_, hand_m_ = t.hand_m_;
    if (!prepare_draw(r, err)) return {model::Status::Error, err};
    // the next token's first half, beside this one's second; LAB_PIPE_GUESS=c (0): when the drafter gives its guess a chance of c or more (2: never, for comparisons)
    static const float least = [] { const char* v = std::getenv("LAB_PIPE_GUESS"); return v != nullptr ? (float) std::atof(v) : 0.0f; }();
    if (const DsparkDraft& d = last_block_; d.n > q.chained && d.conf[q.chained] >= least && d.pos + q.chained == pos && (q.chained == 0 ? d.anchor : d.token[q.chained - 1]) == token && pos + 2 <= m_.context()) pipe_start(d.token[q.chained], pos + 1, &token);
    else q.token = -1;
    bool ok = false;
    {
        LossyWindow lossy(*this, head_, head_ + 1);
        ToCard there(*this, head_);
        if (lossy_ && (!wait_start().empty() || !care_ids().empty())) set_care(care_ids().empty() ? 0u : careful_tokens(&token, 1, pos), pos, head_, head_ + 1);
        err_.clear();
        ok = flush_features(pos, err_) && step_impl(r.tokens, 1, pos, true, r.next_token != nullptr ? r.next_token : r.row_tokens, r.logits, Half::Second);
    }
    if (!ok) {
        err = err_.empty() ? "deepseek41: the second card's half of a window failed" : err_;
        pipe_settle();
        ToCard there(*this, head_);
        for (cudaStream_t s : {stream_, mix_st_, eng_st_, row_st_}) (void) cudaStreamSynchronize(s);
        return {model::Status::Error, err};
    }
    feat_pos0_ = pos, feat_n_ = 1;
    q.last = Clock::now();
    q.second += ms_between(t1, q.last);
    double* const by = q.was_right ? q.hit : q.miss;
    by[0] += 1, by[1] += ms_between(t0, t1), by[2] += ms_between(t1, q.last), by[3] += between;
    q.was_right = false;
    if (++q.n % 200 == 0) {
        const double n = (double) q.n;
        basalt::log::info("basalt deepseek41", "lab pipe: %ld windows, the first half there for %.0f%%, another token's for %.0f%%, none begun for %.0f%%; ms a window: waited for it %.1f, the second half %.1f, between two windows %.1f (the drafter %.1f, waited for room %.1f); the first card worked %.1f; %.0f%% of the guesses without the drafter | it was there: %.1f + %.1f + %.1f, not: %.1f + %.1f + %.1f",
                          q.n, 100.0 * q.right / n, 100.0 * q.wrong / n, 100.0 * q.none / n, q.wait / n, q.second / n, q.between / n, q.draft / n, q.room / n, q.first / n, 100.0 * q.chains / n,
                          q.hit[1] / std::max(1.0, q.hit[0]), q.hit[2] / std::max(1.0, q.hit[0]), q.hit[3] / std::max(1.0, q.hit[0]), q.miss[1] / std::max(1.0, q.miss[0]), q.miss[2] / std::max(1.0, q.miss[0]), q.miss[3] / std::max(1.0, q.miss[0]));
    }
    return {};
}

}  // namespace basalt::models::deepseek41
