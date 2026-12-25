// src/models/deepseek41/session_pipe.cpp - lab: both cards at once. LAB_PIPE=1, a lone chat: while the second card runs its layers for a token, the first runs its own for the one the drafter expects next. LAB_PAIR, two chats: the first card runs its layers for one while the second is at the other's.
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
    return on && (lab::Alt::get().every == 0 || lab::Alt::get().now == 1) && halves_apart();
}

bool Session::halves_apart() const { return split_ && lead_ == nullptr && m_.adapters() == nullptr && drafter_ && drafter_card_ == head_ && feat_first_on_[0] < 0 && dump_dir_.empty() && m_.mirrored() < 0 && look_limit() <= 0.0f; }

bool Session::pairs() const {
    static const bool on = [] { const char* v = std::getenv("LAB_PAIR"); return v != nullptr && std::atoi(v) > 1; }();
    return on && halves_apart();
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
    for (Session* s : {this, &t}) s->half_graphs();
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

void Session::half_graphs() {
    if (!pipe_head_g_.empty()) return;
    pipe_head_g_.assign((size_t) g_.n_layers * 4, nullptr);
    pipe_tail_g_.assign((size_t) g_.n_layers, nullptr);
}

void Session::pipe_loop() {
    Pipe& q = *pipe_;
    Session& t = *q.twin;
    cudaSetDevice(t.cs_[0].dev);
    for (uint32_t seen = 0;; ++seen) {
        until(q.given, seen, /*equal=*/false);
        if (q.quit) return;
        const auto t0 = Clock::now();
        try {
            q.ok = t.first_half(q.token, q.n, q.pos, q.ahead);
        } catch (const std::exception& e) {
            t.err_ = e.what(), q.ok = false;
        }
        q.first += ms_between(t0, Clock::now());
        q.ended.store(seen + 1, std::memory_order_release);
        q.ended.notify_all();
    }
}

int Session::pipe_along(int64_t pos, int32_t token) const {
    const DsparkDraft& d = last_block_;
    const int64_t k = pos - d.pos;
    if (d.n < 1 || k < 0 || k > d.n) return -1;
    return (k == 0 ? d.anchor : d.token[k - 1]) == token ? (int) k : -1;
}

// Gives the first card its layers of a window of `n` tokens at `pos`; the job before has ended. `before`: the tokens at the positions right before `pos` that this session's history does not hold yet (it is at
// their window). `ahead`: some of them are still to be judged.
void Session::pipe_start(const int32_t* tokens, int n, int64_t pos, const int32_t* before, int n_before, bool ahead) {
    Pipe& q = *pipe_;
    Session& t = *q.twin;
    const size_t known = (size_t) (pos - n_before);   // of this session's own tokens
    bool same = q.same && t.hist_.size() >= known && hist_.size() >= known;
    for (size_t i = known > 32 ? known - 32 : 0; same && i < known; ++i) same = t.hist_[i] == hist_[i];
    if (!same) t.hist_.assign(hist_.begin(), hist_.begin() + (std::ptrdiff_t) std::min(known, hist_.size()));
    else t.hist_.resize(known);
    t.hist_.insert(t.hist_.end(), before, before + n_before);
    q.same = true;
    t.whole_from_ = whole_from_, t.reply_from_ = reply_from_;
    std::copy_n(tokens, n, q.token);
    q.n = n, q.pos = pos, q.ahead = ahead, q.ok = false;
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
    pipe_->n = 0, pipe_->live = false, pipe_->same = false, pipe_->last = {};
    if (SeeShared* const see = m_.see()) {
        const std::lock_guard<std::mutex> g(see->sent_mu);
        see->sent.clear();
    }
    if (m_.piper() == this) m_.piper() = nullptr;
}

// The twin's: layers 0 to the cut for a window, whose rows then wait in a hand-off slot. The caches take it as one whose rows may still be dropped, also when it is of one row.
bool Session::first_half(const int32_t* tokens, int n, int64_t pos, bool ahead) {
    err_.clear();
    LossyWindow lossy(*this, 0, 1);
    if (lossy_ && (!wait_start().empty() || !care_ids().empty())) set_care(care_ids().empty() ? 0u : careful_tokens(tokens, n, pos), pos, 0, 1);
    if (ahead && !op_[0]->commit_unjudged(stream_)) {
        lead_->pipe_->no_ahead = true;
        return false;
    }
    op_[0]->set_as_window(true);
    const bool ok = step_impl(tokens, n, pos, false, nullptr, nullptr, Half::First);
    op_[0]->set_as_window(false);
    if (!ok) {   // given up, or failed: nothing of it may still run
        for (cudaStream_t s : {stream_, mix_st_, eng_st_, row_st_}) (void) cudaStreamSynchronize(s);
        drop_row0();
        op_[0]->end_window();
    }
    return ok;
}

// lab: LAB_PAIR: a chat's window in two halves, beside another chat's. The first card's layers, on the serving thread: its rows then wait in a hand-off slot.
model::Result Session::lone_stage0(const model::DecodeRequest& r) {
    settle();
    const int T = r.n_tokens;
    if (T < 1 || T > kMaxWindow || (!r.row_tokens && T > 1)) return {model::Status::Error, "deepseek41: half a window of " + std::to_string(T) + " rows"};
    half_graphs();
    if (reply_from_ < 0 || r.pos < reply_from_) reply_from_ = r.pos;
    in_prompt_ = false;
    careful_pos_ = -1;
    ToCard here(*this, 0);
    if (void* const last = m_.half_stream(); last != nullptr && last != stream_) (void) cudaStreamSynchronize((cudaStream_t) last);   // the other chat's half: its rows have crossed, this costs nothing
    m_.half_stream() = stream_;
    err_.clear();
    LossyWindow lossy(*this, 0, 1);
    if (lossy_ && (!wait_start().empty() || !care_ids().empty())) set_care(care_ids().empty() ? 0u : careful_tokens(r.tokens, T, r.pos), r.pos, 0, 1);
    kv_valid_ = std::min(kv_valid_, r.pos);
    if (flush_features(r.pos, err_) && step_impl(r.tokens, T, r.pos, false, nullptr, nullptr, Half::First)) return {};
    for (cudaStream_t s : {stream_, mix_st_, eng_st_, row_st_}) (void) cudaStreamSynchronize(s);
    op_[0]->end_window();
    return {model::Status::Error, err_.empty() ? "deepseek41: the first card's half of a chat's window failed" : err_};
}

// ... and the second card's, on a thread of its own: from the hand-off slot to the picks.
model::Result Session::lone_stage1(const model::DecodeRequest& r) {
    const int T = r.n_tokens;
    if (cudaSetDevice(cs_[(size_t) card_].dev) != cudaSuccess) return {model::Status::Error, "deepseek41: the second card's half of a chat's window has no card"};
    std::string err;
    if (!prepare_draw(r, err)) return {model::Status::Error, err};
    bool ok = false;
    {
        LossyWindow lossy(*this, head_, head_ + 1);
        ToCard there(*this, head_);
        if (lossy_ && (!wait_start().empty() || !care_ids().empty())) set_care(care_ids().empty() ? 0u : careful_tokens(r.tokens, T, r.pos), r.pos, head_, head_ + 1);
        err_.clear();
        ok = step_impl(r.tokens, T, r.pos, true, T == 1 && r.next_token != nullptr ? r.next_token : r.row_tokens, r.logits, Half::Second);
    }
    if (!ok) {
        ToCard there(*this, head_);
        for (cudaStream_t s : {stream_, mix_st_, eng_st_, row_st_}) (void) cudaStreamSynchronize(s);
        return {model::Status::Error, err_.empty() ? "deepseek41: the second card's half of a chat's window failed" : err_};
    }
    feat_pos0_ = r.pos, feat_n_ = T;
    kv_valid_ = (int64_t) hist_.size();
    return {};
}

// The names of the first card's map for layers of this card, left by the other thread: the window they are for comes after the one at work.
void Session::take_sent(int il) {
    std::vector<Foresee::Name> got;
    {
        const std::lock_guard<std::mutex> g(m_.see()->sent_mu);
        got.swap(m_.see()->sent);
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

// The reader keeps the rows it has read, so a later window finds them there; the bytes that land here are not looked at. LAB_PIPE_SOON=0: off.
void Session::rows_soon(const DsparkDraft& d) {
    static const bool on = [] { const char* v = std::getenv("LAB_PIPE_SOON"); return v == nullptr || v[0] != '0'; }();
    const EngramInfo& en = m_.pack().engram;
    const int np = en.hash.n_gram - 1;
    if (!on || en.layers.empty() || d.n < 1 || np > 7 || d.pos < np || (int64_t) hist_.size() < d.pos) return;
    Pipe::Rows& r = pipe_->rows_soon[pipe_->rows_at];
    pipe_->rows_at = (pipe_->rows_at + 1) % 4;
    std::string e;
    for (const ngram::PleReader::Ticket& t : r.out) (void) m_.engram_reader().collect(t, e);
    r.out.clear();
    int32_t line[8 + kDsparkBlock];   // the tokens before the first guess, then the guesses
    for (int i = 0; i < np; ++i) line[i] = i + 1 == np ? d.anchor : hist_[(size_t) (d.pos - np + 1 + i)];
    std::copy_n(d.token, d.n, line + np);
    const size_t cols = (size_t) en.hash.n_cols(), rows = cols * (size_t) d.n;
    r.raw.resize(en.layers.size() * rows * en.row_bytes);
    std::vector<int32_t> ids(rows);
    std::vector<uint32_t> at(rows);
    for (size_t k = 0; k < en.layers.size(); ++k) {
        engram_hash(en.hash, (int) k, line + np, d.n, d.pos + 1, line, ids.data());
        std::copy(ids.begin(), ids.end(), at.begin());
        r.out.push_back(m_.engram_reader().issue(at.data(), rows, r.raw.data() + k * rows * en.row_bytes));
    }
}

model::Result Session::pipe_window(const model::DecodeRequest& r) {
    std::string err;
    const int32_t* const tokens = r.tokens;
    const int T = r.n_tokens;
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
    if (!q.holds(tokens, T, pos)) {   // no draft came between, or this is the first window
        pipe_stop();
        pipe_start(tokens, T, pos);
        ++q.none;
    }
    pipe_wait();
    if (!q.ok) {   // it was given up, or a guess found no room: now it counts
        pipe_start(tokens, T, pos);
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
    // A client that draws its tokens: a guess is kept with the chance min(1, p/q), else the token is drawn from the rest (kernels/sampler.hpp), also the guess behind this window's last row. Whatever its stated chance is: a
    // test that depended on the guess would bend the draw.
    const DsparkDraft& d = last_block_;
    const int along = pipe_along(pos, tokens[0]);
    last_drawn_.drawn = false;
    if (d.drawn && along >= 0 && along < d.n) {
        last_drawn_.drawn = true, last_drawn_.pos = pos, last_drawn_.anchor = tokens[0], last_drawn_.n = d.n - along;
        for (int i = 0; i < last_drawn_.n; ++i) {
            last_drawn_.token[i] = d.token[i + along];
            std::copy_n(d.q_ids[i + along], kDsparkQMax, last_drawn_.q_ids[i]);
            std::copy_n(d.q_p[i + along], kDsparkQMax, last_drawn_.q_p[i]);
        }
    }
    if (!prepare_draw(r, err, /*piped=*/true)) return {model::Status::Error, err};
    // The next window's first half, beside this one's second. LAB_PIPE_GUESS=c (0): when the drafter gives its first token a chance of c or more (2: never, for comparisons); a further one joins it from LAB_PIPE_SURE (0.7) on,
    // up to LAB_PIPE_ROWS (4) rows: it costs both halves the time of a row, and saves a window when it is right.
    static const float least = [] { const char* v = std::getenv("LAB_PIPE_GUESS"); return v != nullptr ? (float) std::atof(v) : 0.0f; }();
    static const float sure = [] { const char* v = std::getenv("LAB_PIPE_SURE"); return v != nullptr ? (float) std::atof(v) : 0.7f; }();
    static const int most = [] { const char* v = std::getenv("LAB_PIPE_ROWS"); return v != nullptr ? std::clamp(std::atoi(v), 1, kMaxWindow) : 4; }();
    const int first = along < 0 ? d.n : along + T - 1;   // the block's token for the position behind this window
    if (first < d.n && d.conf[first] >= least && pos + T + most + 1 <= m_.context() && (T == 1 || !q.no_ahead)) {
        int n = 1;
        while (n < most && !q.no_ahead && first + n < d.n && d.conf[first + n] >= sure) ++n;
        pipe_start(d.token + first, n, pos + T, tokens, T, T > 1);
    } else q.n = 0;
    bool ok = false;
    {
        LossyWindow lossy(*this, head_, head_ + 1);
        ToCard there(*this, head_);
        if (lossy_ && (!wait_start().empty() || !care_ids().empty())) set_care(care_ids().empty() ? 0u : careful_tokens(tokens, T, pos), pos, head_, head_ + 1);
        err_.clear();
        kv_valid_ = std::min(kv_valid_, pos);
        ok = flush_features(pos, err_) && step_impl(tokens, T, pos, true, T == 1 && r.next_token != nullptr ? r.next_token : r.row_tokens, r.logits, Half::Second);
    }
    if (!ok) {
        err = err_.empty() ? "deepseek41: the second card's half of a window failed" : err_;
        pipe_settle();
        ToCard there(*this, head_);
        for (cudaStream_t s : {stream_, mix_st_, eng_st_, row_st_}) (void) cudaStreamSynchronize(s);
        return {model::Status::Error, err};
    }
    feat_pos0_ = pos, feat_n_ = T;
    kv_valid_ = (int64_t) hist_.size();
    q.last = Clock::now();
    q.second += ms_between(t1, q.last);
    double* const by = q.was_right ? q.hit : q.miss;
    by[0] += 1, by[1] += ms_between(t0, t1), by[2] += ms_between(t1, q.last), by[3] += between;
    q.was_right = false;
    q.rows += T;
    if (++q.windows % 200 == 0) {
        const double n = (double) q.windows, h = std::max(1.0, q.hit[0]), m = std::max(1.0, q.miss[0]);
        basalt::log::info("basalt deepseek41", "lab pipe: %ld windows of %.2f rows, the first half there for %.0f%%, another token's for %.0f%%, none begun for %.0f%%; ms a window: waited for it %.1f, the second half %.1f, between two windows %.1f (the drafter %.1f, waited for room %.1f); the first card worked %.1f; %.0f%% of the guesses without the drafter | it was there: %.1f + %.1f + %.1f, not: %.1f + %.1f + %.1f",
                          q.windows, (double) q.rows / n, 100.0 * q.right / n, 100.0 * q.wrong / n, 100.0 * q.none / n, q.wait / n, q.second / n, q.between / n, q.draft / n, q.room / n, q.first / n, 100.0 * q.chains / n,
                          q.hit[1] / h, q.hit[2] / h, q.hit[3] / h, q.miss[1] / m, q.miss[2] / m, q.miss[3] / m);
    }
    return {};
}

}  // namespace basalt::models::deepseek41
