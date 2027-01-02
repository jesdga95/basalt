#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/send_stats.hpp"
#include "basalt/kernels/wait_abort_text.hpp"
#include "basalt/platform/clock.hpp"
#include "common.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <condition_variable>
#include <mutex>
#include <thread>

namespace basalt::core {
using namespace verify_detail;

// Persistent single-thread async collector for ple_early: overlaps layer 1 direct PLE gather_batch
// with Layer 0's GPU + 19-thread CPU expert execution (disjoint resources; joined in run_end / error / dtor).
struct Verifier::PleAsync {
    std::mutex mu;
    std::condition_variable cv_go;
    std::condition_variable cv_done;
    bool stop = false;
    bool busy = false;
    basalt::kernels::PleTable* table = nullptr;
    const uint32_t* rows = nullptr;
    size_t n_tokens = 0;
    float* out = nullptr;
    uint32_t* flag8 = nullptr;
    bool ok = true;
    double elapsed_ms = 0.0;
    std::string err;
    std::thread thr;

    PleAsync() {
        thr = std::thread([this] {
            std::unique_lock<std::mutex> lk(mu);
            for (;;) {
                cv_go.wait(lk, [&] { return stop || busy; });
                if (stop && !busy) return;
                basalt::kernels::PleTable* tb = table;
                const uint32_t* r = rows;
                const size_t nt = n_tokens;
                float* dst = out;
                uint32_t* f8 = flag8;
                lk.unlock();
                const Clock::time_point tp = Clock::now();
                std::string e;
                const bool res = tb->gather_batch(r, nt, dst, e, /*spin=*/false);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                basalt::platform::store_fence();
                // Always raise flag8 so ple_s_ never hangs; on failure run_end sees ok==false and discards window.
                Verifier::raise_flag(f8, 1);
                const double ms = ms_since(tp);
                lk.lock();
                ok = res;
                err = std::move(e);
                elapsed_ms = ms;
                busy = false;
                cv_done.notify_one();
            }
        });
    }
    ~PleAsync() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv_go.notify_one();
        if (thr.joinable()) thr.join();
    }
};

void Verifier::ple_async_start(basalt::kernels::PleTable* table, const uint32_t* rows, size_t T) {
    if (!ple_async_) ple_async_ = new PleAsync();
    {
        std::lock_guard<std::mutex> lk(ple_async_->mu);
        ple_async_->table = table;
        ple_async_->rows = rows;
        ple_async_->n_tokens = T;
        ple_async_->out = h_ple_;
        ple_async_->flag8 = h_flag_ + 8;
        ple_async_->ok = true;
        ple_async_->err.clear();
        ple_async_->elapsed_ms = 0.0;
        ple_async_->busy = true;
    }
    ple_async_->cv_go.notify_one();
}

bool Verifier::ple_async_join(std::string& err) {
    if (!ple_async_) return true;
    std::unique_lock<std::mutex> lk(ple_async_->mu);
    ple_async_->cv_done.wait(lk, [&] { return !ple_async_->busy; });
    ms_host += ple_async_->elapsed_ms;
    ple_async_->elapsed_ms = 0.0;
    if (!ple_async_->ok) {
        if (err.empty()) err = ple_async_->err;
        ple_async_->ok = true;
        return false;
    }
    return true;
}

void Verifier::ple_async_stop() {
    delete ple_async_; ple_async_ = nullptr;
}

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        const int logical = fork_row_ && t == T - 1 ? fork_row_ : t;
        if (fork_offsets(T)) h_tok_[T + t] = logical;
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + logical, s);
        // Only the append address is physical. Attention length, RoPE, n-grams
        // and the target sampler counter all follow the logical prefix.
        if (logical != t) h_step_[t * kStepCount + kStepPos] = (int32_t) (pos0 + t);
        const int32_t rope_pos = (int32_t) (pos0 + logical) + solo_rope_off_;
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = rope_pos;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = rope_pos;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = rope_pos;
    }
    if (ss_->adapter >= 0) {   // the window's rows, and the segment they are to an adapted recurrence
        std::fill_n(h_ad_, T, ss_->adapter);
        h_segf_[0] = SegRow{gdn_layer0(g, *ss_), 0, 0, T, T, 0, (int32_t) pos0, nullptr};
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) (h_flag_ + 8) = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

// One window through every stage: all of them launch first (a later stage's graph waits on the hand-off flag its
// predecessor's graph raises), then the host serves each stage's rings in turn.  Stages that share a card (a split's
// reference with both on CUDA0, --diag-gpu-same) launch each once the one before has ended: a later stage's wait for
// the hand-off would hold the card its predecessor's layers need, and the window would never reach its first ring.
bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err, int sibling) {
    struct ResetFork {
        int& row;
        ~ResetFork() { row = 0; }
    } reset{fork_row_};
    fork_row_ = sibling;
    const std::function<void()> served = std::move(served_hook_);
    served_hook_ = nullptr;
    if (tp_peer_ != nullptr) {
        {
            const OnDevice on0(device_);
            // the last window's deferred commit lands on both ranks before rank 1 takes this window's rows
            if (!commit_flush(err)) return false;
            if (!refresh_ar(err)) return false;
            if (!capture(T, err) || !capture_commit(T, err)) return false;
        }
        {
            const OnDevice on1(tp_peer_->device_);
            if (!tp_peer_->refresh_ar(err)) return false;
            if (!tp_peer_->capture(T, err) || !tp_peer_->capture_commit(T, err)) return false;
        }
        set_head_keep(T <= basalt::kernels::kQwenHeadKeepMaxT ? head_keep() : 0);
        if (!tp_peer_->run_begin(T, tokens, pos0, err)) {
            tp_peer_->release_gpu_waits(5000);
            return false;
        }
        if (!run_begin(T, tokens, pos0, err)) {
            release_gpu_waits(5000);
            tp_peer_->release_gpu_waits(5000);
            // the local measurement was invalidated by run_begin's own failure path; the peer's run_begin
            // succeeded, so the peer's measurement is still open - invalidate it here
            if (basalt::core::send_stats::enabled()) basalt::core::send_stats::exec_abort(tp_peer_->send_exec_);
            return false;
        }
        if (served) served();
        if (!commit_early(err)) {
            // both ranks launched: both measurements are open - neither run_end will run to resolve them
            if (basalt::core::send_stats::enabled()) {
                basalt::core::send_stats::exec_abort(send_exec_);
                basalt::core::send_stats::exec_abort(tp_peer_->send_exec_);
            }
            return false;
        }
        const bool ok0 = run_end(out, err);
        std::string err1;
        const bool ok1 = tp_peer_->run_end(nullptr, err1);
        // Both ranks passed every check: close the send-stats window once for the pair, committing the exec
        // samples both ranks staged.  Neither run_end closes a TP window - a rank whose peer failed must not
        // commit the window - so the close happens here, after both results are known.  If either rank failed,
        // the staged samples are discarded by the next window's exec_begin.
        if (basalt::core::send_stats::enabled() && ok0 && ok1) basalt::core::send_stats::window_end();
        if (!ok0) return false;
        if (!ok1) { err = err1; return false; }
        return true;
    }
    bool one_card = false;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (v->lb_ > 0 && v->h_flag_ != nullptr) *(volatile uint32_t*) (v->h_flag_ + 12) = 0;
        one_card = one_card || (v->next_ != nullptr && v->next_->device_ == device_);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    auto release_from = [](Verifier* first, Verifier* stop) {
        for (Verifier* s = first; s != stop; s = s->next_) {
            std::string pe;
            (void) s->ple_async_join(pe);
            s->release_gpu_waits(5000);
            (void) s->peer_released();
        }
    };
    for (Verifier* v = this; v != nullptr && !one_card; v = v->next_)
        if (!v->run_begin(T, tokens, pos0, err)) {
            release_from(this, v);
            // the stages before v launched but never reached run_end: their measurements are open too (v's own
            // was invalidated by run_begin's failure path)
            if (basalt::core::send_stats::enabled())
                for (Verifier* s = this; s != nullptr && s != v; s = s->next_)
                    basalt::core::send_stats::exec_abort(s->send_exec_);
            return false;
        }
    void* u = user;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (one_card && !v->run_begin(T, tokens, pos0, err)) return false;
        if (!v->run_serve(pool, u, err)) {
            release_from(v, one_card ? v->next_ : nullptr);
            // this stage launched but never reached run_end: its measurement is open
            if (basalt::core::send_stats::enabled()) basalt::core::send_stats::exec_abort(v->send_exec_);
            return false;
        }
        if (v->next_ == nullptr && served) served();
        if (v->next_ == nullptr && !v->commit_early(err)) {
            // this stage launched but never reached run_end: its measurement is open
            if (basalt::core::send_stats::enabled()) basalt::core::send_stats::exec_abort(v->send_exec_);
            return false;
        }
        if (!v->run_end(v->next_ == nullptr ? out : nullptr, err)) {
            release_from(v->next_, one_card ? v->next_ : nullptr);
            return false;
        }
        u = v->next_user_;
    }
    return true;
}

// The window's staging and launch, and the flags that need no host service.
bool Verifier::run_begin(int T, const int32_t* tokens, int64_t pos0, std::string& err, cudaEvent_t after) {
    using namespace basalt::kernels;
    fl_.on_taps = nullptr;
    { std::string pe; (void) ple_async_join(pe); }
    // diag() treats the "verify window" prefix as current ring state. Until
    // stage_inputs has run, the ring can still describe the preceding window.
    progress_at("preparing verify inputs at position", pos0);
    if (!commit_flush(err)) return false;
    if (early_) { err = "verify: commit_early committed a window the session never kept"; return false; }
    const OnDevice on_device(device_);
    last_batch_ = false;
    if (T < 1 || (T > solo_max_t(*ss_) && (T != series_rows_ || ss_->adapter >= 0))) { err = "verify: window size out of range"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU; restart the engine"; return false; }
    if (ss_ != nullptr && ss_->kv_disk != nullptr && ss_->kv_disk->has_error()) {
        err = "verify: kv_disk failed (" + ss_->kv_disk->last_error() + "); the window is discarded; restart the engine";
        return false;
    }
    if (wait_abort_code() != 0) { err = "verify: a device wait timed out in an earlier window; restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (ss.kv_disk != nullptr) {
        bool rewound = false;
        if (!ss.kv_disk->prepare_decode_pos(pos0, shapes_of(g).page_size, rewound, err)) return false;
        if (rewound) {
            for (int64_t j = 0; j < ss.qsa_alloc; ++j)
                kv_stream_reset(ss.qsa_states[ss.qsa_ord0 + j].map, cs_);
        }
    }
    // Make room before refresh_ar selects the variant. The loan can move experts out of VRAM.
    if (T == series_rows_ && !exec_[T] && !exec_nr_[T] && graph_room && !graph_room(kBatchGraphBytes, err)) return false;
    if (!refresh_ar(err) || !capture(T, err) || !capture_commit(T, err)) return false;
    DecodeGaps& gm = decode_gaps();
    gm.mark(11);
    const Clock::time_point t0 = Clock::now();
    decode_events().record(DecodeEvents::kRunEntry, cs_, 1);
    if (!staged_) stage_inputs(T, tokens, pos0);
    staged_ = false;
    progress_at("verify window: staging work at position", pos0);
    const bool ple_on = ss.ple.ready() && ple_stage();
    static const bool ple_check = basalt::core::exp_flag("ple_dev", 0) == 2;   // both gathers, compared at the end
    const bool do_ple = ple_on && tp_rank_ != 1 && (ple_dev_ == nullptr || ple_check);   // the host's gather
    if (ple_on && ple_dev_ != nullptr) {
        h_pprev_[0] = ss.ple_prev[0];
        h_pprev_[1] = ss.ple_prev[1];
    }
    fl_.ple_rows.resize((size_t) kVerifyMaxT * PLE_N_HEADS);
    uint32_t* const ple_rows = fl_.ple_rows.data();
    if (do_ple) {
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            if (fork_row_ && t == T - 1) {
                prev[0] = fork_row_ > 1 ? tokens[fork_row_ - 2] : ss.ple_prev[1];
                prev[1] = tokens[fork_row_ - 1];
            }
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        ss.ple.table->prefetch_batch(ple_rows, (size_t) T);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    gm.mark(12);
    const bool tail = tail_on() && T <= dm_rows_;   // the graph launched below runs the device-planned tail, for windows it holds
    gs_split_ = tail && gs_mixl_ != nullptr;
    if (gs_split_ && !gs_live_ && !gs_move(true, err)) return false;
    if (!gs_split_ && gs_live_ && !gs_move(false, err)) return false;   // the state comes back to this card
    if (tail) {   // this window's residency, then the peer window ahead of CUDA0's
        if (!dm_begin(err, &gm)) return false;
    }
    ms_host += ms_since(t0);
    if (prof_on_) decode_gaps().verify_end = 0;   // set again only by a collected window
    const Clock::time_point tl = Clock::now();
    DecodeEvents& dev = decode_events();
    dev.stamp(5);
    if (next_ == nullptr && dev.on) { dev.next_window(); dev.record(DecodeEvents::kVerifyPre, cs_); }
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    // an async commit still running: the window's first node waits for it once the commit's begin kernel has run (the
    // device then knows the epoch); if that does not happen within moments, the window follows the commit on the device
    // A host-planned window has no lazy node. A small graph also cannot claim the remaining
    // work of a wider commit. In either case drain it on the commit stream before this window.
    if (!tail || last_keep_ > std::max(solo_max_t(), T)) order_after_commit(false);
    else if (!finisher_on() || (commit_pending_ && !commit_begun()))
        order_after_commit(true);
    if (after != nullptr) cudaStreamWaitEvent(cs_, after, 0);   // behind another verifier's work on the same state
    if (wait_ev_ != nullptr) {
        cudaStreamWaitEvent(cs_, wait_ev_, 0);
        wait_ev_ = nullptr;
    }
    *(volatile int32_t*) h_head_from_ = head_sampling_ ? std::clamp(head_from_, 0, T) : T;
    head_from_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    // Match the recorded head. A wide series scores the whole vocabulary here, so it must
    // neither launch the peer screen nor wait for a list from the ordinary split graph.
    if (tp_sync_ == nullptr) set_head_keep(hs_two_ && T > solo_max_t() ? 0 : head_keep());
    if (!hs_launch(T, err)) {
        if (tail) { release_gpu_waits(5000); (void) peer_released(); }
        return false;
    }
    // --exp window_fill=N (a test's): N no-op memsets queued behind the window, as other work can fill the stream's
    // hardware queue; a launch then blocks in the driver until the window moves (window_fill_test.py)
    static const int fill = (int) basalt::core::exp_flag("window_fill", 0);
    static void* fill_word = nullptr;
    if (fill > 0 && fill_word == nullptr && cudaMalloc(&fill_word, 4) != cudaSuccess) {
        fill_word = nullptr;
        (void) cudaGetLastError();
        err = "verify: the window_fill word could not be allocated";
        if (tail) { release_gpu_waits(5000); (void) peer_released(); }
        return false;
    }
    progress_at("verify window: launching graph at position", pos0);
    // a layer-split window's first stage (layer 0) starts the window's staging; later stages keep what it staged
    if (basalt::core::send_stats::enabled()) basalt::core::send_stats::exec_begin(send_exec_, cs_, lb_ == 0);
    const cudaError_t le = cudaGraphLaunch(ar_off_ ? exec_nr_[T] : exec_[T], cs_);
    if (le == cudaSuccess) progress_at("verify window: post-launch work at position", pos0);
    for (int i = 0; le == cudaSuccess && i < fill; ++i) (void) cudaMemsetAsync(fill_word, 0, 4, cs_);
    in_place_run_ = T == 1 ? (ar_off_ ? 1 : 0) : -1;
    if (next_ == nullptr) dev.record(DecodeEvents::kVerifyPost, cs_);
    ms_launch += ms_since(tl);
    if (le != cudaSuccess) {
        if (tail) { release_gpu_waits(5000); (void) peer_released(); }
        // the window cannot run: invalidate the open measurement so the drop is counted here, not by the next
        // exec_begin's safety net (the same invalidation the failed-drain path runs)
        if (basalt::core::send_stats::enabled()) basalt::core::send_stats::exec_abort(send_exec_);
        err = std::string("verify: launch: ") + cudaGetErrorString(le);
        return false;
    }
    lz_pending_ = false;   // the window applies the lazy layers (lazy_on) before their GDN kernels
    // tensor mode raises the zero-doorbell hand-off right after the graph's launch (before any host-side launch such as
    // taps_hook_ or post_launch), so a lazy module load in those hooks cannot deadlock behind a rank spinning on m_flag_
    if (tp_sync_ != nullptr) (void) cudaStreamQuery(cs_);
    if (tp_sync_ != nullptr && ar_on() && tp_rank_ != 1) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                release_gpu_waits(5000);
                if (tp_peer_ != nullptr) tp_peer_->release_gpu_waits(5000);
                (void) peer_released();
                if (basalt::core::send_stats::enabled()) basalt::core::send_stats::exec_abort(send_exec_);
                return false;
            }
            if (tp_peer_ != nullptr)
                std::memcpy(tp_peer_->h_ple_, h_ple_, (size_t) T * (size_t) g.n_embd * sizeof(float));
            ms_host += ms_since(tp);
        }
        ar_handoff();
        if (tp_peer_ != nullptr) tp_peer_->ar_handoff();
    }
    // a sampled or penalized request's head sampling is queued behind the window once the host has served its rings
    // (run_end), not here: the window waits for this thread at its first ring, and a launch can block in the driver
    // until the stream moves (its hardware queue full) - the window would wait for the host and the host for the window
    const float phase_t = phase_.active() ? phase_.think_temperature : sampling_.temperature;
    const bool sampled = phase_t > 0.0f && (!sampling_.greedy || phase_.active());
    const bool biased = sampling_.logit_bias != nullptr;
    const bool early_sample = le_ >= g.n_layers && head_sampling_ && (sampled || hist_d_ != nullptr || biased);
    // the draft probe: row t asks for the probability of the window's token t + 1
    const bool probe = draft_probe_ && head_sampling_ && sampled && T > 1 && le_ >= g.n_layers;
    // the sampled rows' kept lists; the wide path keeps none
    top_valid_ = head_sampling_ && sampled && le_ >= g.n_layers &&
                 sampler_list_len(sampling_.top_k, (int) n_vocab_) <= kSamplerNarrowMax;
    if (probe)
        for (int t = 0; t + 1 < T; ++t) h_q_[t] = tokens[t + 1];
    if (tp_sync_ == nullptr) (void) cudaStreamQuery(cs_);
    std::function<void()> on_taps = std::exchange(taps_hook_, nullptr);
    if (df_taps_event() == nullptr) on_taps = nullptr;   // (set before refresh_ar chose the graph: this one may record no event)
    // the taps come after the layers: a zero-doorbell window fires the hook right after launch (and its PLE hand-off
    // on a single rank); a doorbell window defers it until run_end once every ring is served, so driver calls on the
    // drafter's stream cannot block behind an active doorbell wait
    const bool rows_first = ar_on() && tp_sync_ == nullptr;
    if (on_taps && ar_on() && !rows_first) on_taps();
    if (auto f = take_post_launch()) f();
    gm.mark(15);
    fl_.T = T;
    fl_.pos0 = pos0;
    fl_.k = 0;
    fl_.waiting = false;
    fl_.do_ple = do_ple;
    fl_.sampled = sampled;
    fl_.biased = biased;
    fl_.early_sample = early_sample;
    fl_.probe = probe;
    if (ar_on()) {
        if (tp_sync_ == nullptr) {
            if (do_ple) {
                const Clock::time_point tp = Clock::now();
                if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                    release_gpu_waits(5000);
                    (void) peer_released();
                    if (basalt::core::send_stats::enabled()) basalt::core::send_stats::exec_abort(send_exec_);
                    return false;
                }
                ms_host += ms_since(tp);
            }
            ar_handoff();
            if (on_taps) on_taps();
        }
    } else {
    fl_.on_taps = std::move(on_taps);
    // the side branch of layer 1's PLE projections (and a stage starting at layer 1) waits for the rows alone
    const bool ple_early = (ple_side_[ar_off_ ? 1 : 0][T] || lb_ == 1) && do_ple;
    if (ple_early) {
        ple_async_start(ss.ple.table, ple_rows, (size_t) T);
    }
    fl_.ple_early = ple_early;
    }
    return true;
}

// The host's side of the window: each layer's ring, served as the GPU reaches it.
bool Verifier::run_serve(PoolMultiFn pool, void* user, std::string& err) {
    for (;;) {
        const int r = serve_poll(pool, user, err);
        if (r != 0) return r > 0;
        basalt::platform::cpu_relax();
    }
}

int Verifier::serve_poll(PoolMultiFn pool, void* user, std::string& err) {
    using namespace basalt::kernels;
    if (ar_on()) return 1;   // the graph plans every layer on the device
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_.T;
    const bool do_ple = fl_.do_ple, ple_early = fl_.ple_early;
    const uint32_t* const ple_rows = fl_.ple_rows.data();
    std::atomic_ref<uint32_t> seq(*h_seq_);
    const int64_t steps = le_ - lb_;
    while (fl_.k < steps) {
        const int64_t k = fl_.k;
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        if (!fl_.waiting) {
            fl_.waiting = true;
            fl_.wait_t0 = fl_.last_flush = Clock::now();
            fl_.spins = 0;
            progress_at("verify window: waiting for the GPU to reach layer", l);
        }
        if (seq.load(std::memory_order_acquire) < want) {
            if ((++fl_.spins & 1023u) != 0) return 0;
            const auto now = Clock::now();
            if (now - fl_.last_flush > std::chrono::microseconds(2000)) {
                fl_.last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && seq.load(std::memory_order_acquire) < want) {
                    const cudaError_t release_status = release_gpu_waits(5000);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")" +
                          released_note(release_status) + peer_released();
                    return -1;
                }
            }
            if (now - fl_.wait_t0 > std::chrono::seconds(20)) {
                // the caller ends the engine; no spin kernel may outlive it
                const std::string words = dm_note();   // read before the release overwrites them
                const cudaError_t release_status = release_gpu_waits(5000);
                err = "verify: timed out at layer " + std::to_string(l) + words + released_note(release_status) + peer_released();
                return -1;
            }
            return 0;
        }
        basalt::platform::load_fence();   // the ring was seen: what it covers is read after it
        fl_.waiting = false;
        const Clock::time_point a = fl_.wait_t0;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot();
        const int n = T;
        progress_at("verify window: the CPU experts of layer", l);
        if (tail_on() && T <= dm_rows_) {   // the ring's own rows and tiers: the pool computes the CPU's entries only, for windows the tail holds
            const basalt::kernels::DmRing& R = dm_->h_ring[k];
            sink_.ext_kind = R.kind;
            if (pool != nullptr)
                pool(user, dm_->h_x + (size_t) k * dm_->x_stride, R.ids, n, ss.k, h_ymiss_, l);
            sink_.ext_kind = nullptr;
        } else if (pool != nullptr)
            pool(user, h_x_, h_ids_, n, ss.k,
                 h_ymiss_, l);
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        basalt::platform::store_fence();
        if (std::atomic_ref<uint32_t>(*h_flagA_).load(std::memory_order_acquire) < want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            raise_flag(h_flagA_, want);
            raise_flag(h_flagB_, want);
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple && !ple_early) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                release_gpu_waits(5000);
                (void) peer_released();
                return -1;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            basalt::platform::store_fence();
            ms_host += ms_since(tp);
        }
        raise_flag(h_flag_, want);
        if (basalt::core::send_stats::enabled()) {   // send side: the CPU's feed latency (ring -> flag) and this layer's plan volume
            basalt::core::send_stats::feed_layer(static_cast<int64_t> (ms_since(b) * 1e6));
            basalt::core::send_stats::expert_plan(sink_.counts[0], sink_.counts[1], sink_.counts[2]);
        }
        if (tail_on() && T <= dm_rows_ && dm_->warm != nullptr && l + 1 < le_) {   // the next layer's warm-up
            CpuWarm& w = *dm_->warm;
            warm_pool_->idle_stop();
            if ((size_t) (l + 1) < w.layer_has_cpu.size() && w.layer_has_cpu[(size_t) (l + 1)] != 0) {
                w.layer = (int) (l + 1);
                w.n_tok = std::min(n, (int) kVerifyMaxT);
                w.xq = dm_->h_xq + (size_t) k * dm_->xq_stride;
                w.res0 = dm_->shadow0.data() + (size_t) (l + 1) * g.n_expert;
                w.res1 = dm_->pdev >= 0 ? dm_->shadow1.data() + (size_t) (l + 1) * g.n_expert : nullptr;
                w.xres.clear();
                for (const DecMoe::XPeer& x : dm_->xp) w.xres.push_back(x.shadow.data() + (size_t) (l + 1) * g.n_expert);
                w.arrive.store(0, std::memory_order_relaxed);
                w.ready.store(0, std::memory_order_relaxed);
                w.blob = nullptr;
                warm_pool_->idle_start(&warm_job, &w, 2 * warm_pool_->active_workers());
            }
        }
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
        ++fl_.k;
    }
    if (tail_on() && T <= dm_rows_ && dm_->warm != nullptr) warm_pool_->idle_stop();
    return 1;
}

// The window's results are garbage when kv_disk failed or a bounded device wait timed out (wait_abort.hpp).
// Check kv_disk before the generic abort word so the caller keeps the real storage error instead of a timeout.
bool Verifier::window_intact(std::string& err) {
    if (ss_ != nullptr && ss_->kv_disk != nullptr && ss_->kv_disk->has_error()) {
        err = "verify: kv_disk failed (" + ss_->kv_disk->last_error() + "); the window is discarded; restart the engine";
        return false;
    }
    const unsigned long long code = basalt::kernels::wait_abort_code();
    if (code == 0) return true;
    err = "verify: a device wait timed out (" + basalt::kernels::wait_abort_text(code) + "); the window is discarded; restart the engine";
    return false;
}

// The zero-doorbell graph plans every layer on the device and never rings h_seq_: the host raises the hand-off once,
// after the window's PLE rows are in h_ple_, and then only waits for the window's end.
void Verifier::ar_handoff() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    basalt::platform::store_fence();
    raise_flag(h_flag_, 1);
    raise_flag(h_flag_ + 8, 1);
}

bool Verifier::ar_plan_intact(std::string& err) {
    if (!ar_on() || ar_forced_ || h_plan_err_ == nullptr || *(volatile uint32_t*) h_plan_err_ == 0) return true;
    *(volatile uint32_t*) h_plan_err_ = 0;   // the table changed under the window
    err = "verify: the zero-doorbell plan met an expert that is not in VRAM (the residency table changed during the window)";
    return false;
}

// The window's end: the GPU's finish, the profile, and on the last stage the head's picks.
bool Verifier::run_end(int32_t* out, std::string& err) {
    using namespace basalt::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    DecodeGaps& gm = decode_gaps();
    const int T = fl_.T;
    const int64_t pos0 = fl_.pos0;
    const bool sampled = fl_.sampled, biased = fl_.biased, early_sample = fl_.early_sample, probe = fl_.probe;
    std::string head_err;   // a failed head pass still waits for the window below, as every other failure does
    if (early_sample) {   // every ring is served: the picks' launches queue behind the window's tail, before the wait
        progress_at("verify window: queueing the head's sampling", (int64_t) T);
        SamplerParams sp = sampling_;
        if (phase_.active()) { sp.temperature = phase_.think_temperature; sp.greedy = false; }
        sp.counter = (uint64_t) pos0;
        if (fork_row_) sp.row_offsets = fork_offsets(T);
        if (sampled) { sp.top_ids = m_top_; sp.n_top = kTopIds; }
        if (!needs_exact_head(sp, (int) n_vocab_, sampled) || exact_head_rows(head_err))
            sample_tokens_probe(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_,
                                probe ? m_q_ : nullptr, probe ? T - 1 : 0, probe ? m_qp_ : nullptr, cs_);
    }
    if (std::function<void()> on_taps = std::exchange(fl_.on_taps, nullptr); on_taps && head_err.empty()) on_taps();
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall watchdog
    // then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no spin kernel
    // outlives the process - which could leave the GPU in a lost state.  The wait itself stays a blocking sync: polling
    // with cudaStreamQuery here would cost decode time (a core calling the driver beside the expert workers).
    if (basalt::core::send_stats::enabled()) basalt::core::send_stats::exec_end(send_exec_, cs_);
    const cudaError_t se = cudaStreamSynchronize(cs_);
    gm.mark(-1);
    // On a failed drain the terminal event never completes, so resolving would block on it (hang until the stall
    // watchdog) and record a bogus sample: a successful drain resolves the window's exec sample - staged now, but
    // committed by window_end only after the checks below - and a failed drain abandons the measurement, counting
    // it dropped so it is neither reported nor leaked into the next window.
    if (basalt::core::send_stats::enabled()) {
        if (se == cudaSuccess) basalt::core::send_stats::exec_resolve(send_exec_);
        else basalt::core::send_stats::exec_abort(send_exec_);
    }
    const bool ple_ok = ple_async_join(err);
    const bool dm_ok = dm_end(err);
    if (!ple_ok || !window_intact(err) || !dm_ok) return false;
    if (!head_err.empty()) { err = head_err; return false; }
    if (tp_sync_ != nullptr && basalt::kernels::tp_sync_timed_out(*tp_sync_)) {
        err = "tensor mode: an all-reduce between the cards timed out in this window; the link resets before the next one";
        return false;
    }
    if (hs_two_ && head_screened_ && basalt::kernels::q80p_vhead_link_failed(hs_link_)) {
        err = "verify: the peer's share of the head did not answer; the window is discarded; restart the engine";
        return false;
    }
    if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
    if (!basalt::core::cuda_drain_error("the verify window's end")) {
        err = "verify: an error latched at the window's end";
        return false;
    }
    if (!ar_plan_intact(err)) return false;
    // The send-stats window closes at a success return below - after every check, the head sampling included - so
    // a window that fails any of them is never committed.  A tensor-parallel window is closed by rank 0's run()
    // once both ranks' run_end pass, so run_end closes only a standalone verifier's (tp_rank_ < 0) own window - and
    // for a layer-split standalone verifier only its LAST stage reaches that return (earlier stages return above),
    // so the window closes once with every stage's samples staged on this thread.
    if (fl_.do_ple && ple_dev_ != nullptr) {   // --exp ple_dev=2: the device's rows against the host's
        const size_t nf = (size_t) T * (size_t) g.n_embd;
        std::vector<float> dv(nf);
        basalt::core::device_copy(dv.data(), ple_, nf * 4, cudaMemcpyDeviceToHost);
        size_t bad = 0, first = nf;
        for (size_t i = 0; i < nf; ++i)
            if (std::memcmp(&dv[i], &h_ple_[i], 4) != 0) { ++bad; if (first == nf) first = i; }
        if (bad > 0)
            basalt::log::warn("basalt ple", "check: T %d pos %lld prev %d %d tok0 %d: %zu of %zu differ, first %zu (%g vs %g)", T,
                              (long long) pos0, h_pprev_[0], h_pprev_[1], h_tok_[0], bad, nf, first, dv[first], h_ple_[first]);
    }
    constexpr int64_t wstat_every = 200;   // windows per report
    if (tail_on() && T <= dm_rows_ && dm_->wstat != nullptr && (dm_->wstat_t += T, ++dm_->wstat_windows == wstat_every)) {
        // --wait-stats: the last wstat_every windows' counters
        std::vector<unsigned long long> w((size_t) kDmStatWords);
        basalt::core::device_copy(w.data(), dm_->wstat, w.size() * 8, cudaMemcpyDeviceToHost);
        cudaMemset(dm_->wstat, 0, w.size() * 8);
        const double nw = (double) dm_->wstat_windows;
        basalt::log::raw("basalt verify: dm_wait over %lld windows (avg T %.2f):\n%s", (long long) dm_->wstat_windows,
                     dm_->wstat_t / nw, basalt::kernels::dec_moe_stats_text(w.data(), nw).c_str());
        dm_->wstat_windows = 0;
        dm_->wstat_t = 0;
    }
    // the window does not retire the commit: whoever reads the session from the host or another stream calls wait_commit(),
    // and a finished event is noticed here at no cost
    if (commit_pending_ && cudaEventQuery(commit_done_) == cudaSuccess) commit_pending_ = false;
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    gm.mark(0);
    if (prof_on_) collect_profile();   // the window's GPU stage stamps
    gm.mark(1);
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the position it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (le_ < g.n_layers || tp_rank_ == 1) {   // earlier stage or TP=2 rank 1: no host sampling or pick readback
        // An earlier stage of a layer-split window does not close it - its samples are staged for the window the LAST
        // stage (le_ == n_layers) closes at the success return below.  TP=2 rank 1 never closes a TP window (rank 0's
        // run() does, once both ranks pass), so neither case window_ends here.
        ++windows;
        return true;
    }
    if (head_sampling_ && (sampled || hist_d_ != nullptr || biased) && !early_sample) {
        SamplerParams sp = sampling_;
        if (phase_.active()) sp.temperature = phase_.think_temperature;
        sp.counter = (uint64_t) pos0;
        if (fork_row_) sp.row_offsets = fork_offsets(T);
        if (sampled) { sp.top_ids = m_top_; sp.n_top = kTopIds; }
        if (needs_exact_head(sp, (int) n_vocab_, sampled) && !exact_head_rows(err))
            return false;
        sample_tokens_probe(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, probe ? m_q_ : nullptr,
                            probe ? T - 1 : 0, probe ? m_qp_ : nullptr, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    }
    gm.mark(2);
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    if (phase_.enabled) phase_.observe(reinterpret_cast<const int32_t*>(out), T);
    gm.mark(3);
    // every check passed, the head sampling included: close the window, committing this window's staged samples.
    if (basalt::core::send_stats::enabled() && tp_rank_ < 0) basalt::core::send_stats::window_end();
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

void Verifier::set_plan_slot() {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    sink_.ext_kind = nullptr;   // the host-planned sink carries no device kind table
    sink_.staging_cap = kStagingHost;
}

// Never lower a flag after the watchdog releases the window.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) {
    std::atomic_ref<uint32_t> f(*flag);
    uint32_t cur = f.load();
    while (cur < value && !f.compare_exchange_strong(cur, value)) {}
}

// The PCIe groups are planned: raise flag B for the layer (the graph waits for it before staging them).
void Verifier::raise_flag_b(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    raise_flag(v->h_flagB_, v->cur_layer_ + 1);
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    basalt::platform::store_fence();
    raise_flag(v->h_flagA_, v->cur_layer_ + 1);
}

}  // namespace basalt::core
