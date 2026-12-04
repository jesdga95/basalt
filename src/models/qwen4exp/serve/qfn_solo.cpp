// src/models/qwen4exp/serve/qfn_solo.cpp - a start without slots (a KV format whose attention cannot run batch windows): the
// one conversation's windows run on the verifier's solo path, its kept rows commit at once, and the draft layer drafts from
// the window's rows, all behind the same session hooks as a slot.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

bool QfnEngine::solo_enter(int b, int64_t pos) {
    (void) pos;
    if (solo_off_ || bslot_ss.empty() || !stages.empty() || ((slots_running_ > 1 || read_others_) && !turns)) return false;
    std::string e;
    if (solo_bound_ != nullptr && solo_b_ == b) return true;
    if (!commit_settle(e) || !ver.wait_commit(e)) return false;
    // the slot's own state under the solo windows: a view carrying it, slot 0's too (bound to the solo session itself, a slot-0
    // window differs from the same window in a batch); the slots share one set of solo graphs, captured once and pointed at
    // the slot that runs alone now
    if (solo_bound_ != nullptr) solo_leave(e);
    make_view(rviews[(size_t) b], b);
    basalt::core::SessionState* view = &rviews[(size_t) b];
    if (solo_set_b_ < 0) {
        // the session's solo graphs take device memory: with the elastic KV they come out of the expert cache, as a batch window's do
        constexpr uint64_t kSoloGraphBytes = 48ull << 20;
        size_t fb = 0, tb = 0;
        basalt::core::gpu_mem_info(&fb, &tb);
        const bool room = kv_floor > 0 || (int64_t) fb >= ((int64_t) o.vram_reserve_mib << 20) + (int64_t) kSoloGraphBytes + (208ll << 20);
        if (!room || !graph_room(kSoloGraphBytes, e) || !ver.warm_session(view, e)) {
            if (!e.empty()) basalt::log::warn("basalt serve", "slot %d's solo windows: %s", b, e.c_str());
            return false;
        }
        solo_set_b_ = b;
    } else if (solo_set_b_ != b) {
        if (!ver.warm_session(view, e)) {
            basalt::log::warn("basalt serve", "slot %d's solo windows: %s", b, e.c_str());
            return false;
        }
        solo_set_b_ = b;
    }
    if (!ver.bind_session(view, e) || (mtp_on && batch_spec && !mtp.use_store(b, e))) return false;
    if (mtp_on) mtp.set_ple_session(view);
    solo_bound_ = view;
    solo_b_ = b;
    return true;
}

// the batch windows run again: the verifier on the stage's own session, the PLE window the solo commits advanced back in the slot
void QfnEngine::solo_leave(std::string& e) {
    if (solo_bound_ == nullptr) return;
    (void) ver.wait_commit(e);
    if (solo_bound_ != &ss) {
        basalt::core::SessionState& t = slot_state(solo_b_);
        t.ple_prev[0] = solo_bound_->ple_prev[0];
        t.ple_prev[1] = solo_bound_->ple_prev[1];
        t.ple_token = solo_bound_->ple_token;
    }
    (void) ver.bind_session(&ss, e);
    if (mtp_on) mtp.set_ple_session(&ss);
    solo_bound_ = nullptr;
    solo_b_ = -1;
}

Result QfnEngine::solo_window(int b, const basalt::model::DecodeRequest& r) {
    constexpr int MR = basalt::kernels::kVerifySegMaxT;
    std::string e;
    if (r.n_tokens < 1 || r.n_tokens > MR) return {Status::Error, "a window of " + std::to_string(r.n_tokens) + " rows"};
    if (r.pos == 0 && (!commit_settle(e) || !ver.wait_commit(e) || !zero_slot(b, e))) return {Status::Error, e};
    if (r.pos == 0 && solo_bound_ != nullptr && solo_bound_ != &ss) make_view(*solo_bound_, b);   // (zeroed: the view's PLE window too)
    if (bslot_ss.empty()) {   // a start without slots has no round to run these
        if (mtp_on && !mtp.use_main(e)) return {Status::Error, e};
        if (!round_begin(1, e)) return {Status::Error, e};
    } else if (solo_bound_ != &ss && solo_bound_ != &rviews[(size_t) b]) {
        return {Status::Error, "qwen4exp: a solo window of a slot that is not bound"};
    }
    basalt::kernels::SamplerParams sp;
    sp.greedy = true;
    if (r.sampling != nullptr) sp = *r.sampling;
    ver.set_sampling(sp);
    int drawn = 0;
    if (o.stochastic_mtp && r.drawn_drafts && sp.draw_drafts && !sp.greedy && sp.temperature > 0.0f &&
        solo_draw_pos_ == r.pos && solo_draw_anchor_ == r.tokens[0]) {
        const int limit = std::min(solo_n_, r.n_tokens - 1);
        while (drawn < limit && solo_draft_[drawn] == r.tokens[drawn + 1]) ++drawn;
    }
    solo_draw_pos_ = -1;
    ver.set_drawn_drafts(drawn > 0 ? mtp.q_ids_device() : nullptr,
                         drawn > 0 ? mtp.q_p_device() : nullptr, drawn > 0 ? mtp.q_n() : 0, drawn);
    solo_sampling_ = sp;
    // a list longer than the top_k kernels keep is sampled through sorted rows: their buffers before the window
    if (!sp.greedy && basalt::kernels::sampler_list_len(sp.top_k, (int) n_vocab) > basalt::kernels::kSamplerNarrowMax &&
        (!ver.reserve_wide_sampler(e) || (pipe_on && !ver_b.reserve_wide_sampler(e))))
        return {Status::Error, e};
    // the penalty histories: one row of hist_n per window row, -1 in front
    const int hn = r.history != nullptr ? r.history_len : 0;
    if (hn > 0) {
        const int rows = r.n_tokens;
        for (int j = 0; j < rows; ++j) {
            int32_t* row = hist_stage.data() + (size_t) j * (size_t) hn;
            std::copy(r.history + (size_t) j * hn, r.history + (size_t) (j + 1) * hn, row);
        }
        const basalt::core::OnDevice on_h(hist_dev);
        if (basalt::core::device_copy(d_hist, hist_stage.data(), (size_t) rows * (size_t) hn * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
            return {Status::Error, "the penalty histories could not be staged"};
    }
    ver.set_history(hn > 0 ? d_hist : nullptr, hn);
    if (turns && bias_any_ && bias_bound_ != b) {   // the slots share the verifier: its bias is the window's slot's
        static const std::vector<float> none;
        const std::vector<float>& v = (size_t) b < slot_bias_.size() ? slot_bias_[(size_t) b] : none;
        if (!ver.set_logit_bias(v, e)) return {Status::Error, e};
        bias_bound_ = b;
    }
    {   // the slot's rows of the image position table, as its batch windows read them; a solo request drafts on the
        // main sequence, which takes the same rows
        const int32_t ro = vis_rope_offset(b);
        ver.set_solo_rope_offset(ro);
        if (pipe_on) ver_b.set_solo_rope_offset(ro);
        if (mtp_on) mtp.set_rope_offset(mtp.main_store(), ro);
    }
    drive.d.layers = 0;
    drive.d.experts = 0;
    drive.d.failed = false;
    if (!ver.run(r.n_tokens, r.tokens, r.pos, win_pool_fn, win_pool_user, solo_out, e) || drive.d.failed) {
        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
        return {Status::Error, e};
    }
    solo_T_ = r.n_tokens;
    solo_pos_ = r.pos;
    solo_own_ = r.drawn_drafts;
    if (r.row_tokens != nullptr) std::copy(solo_out, solo_out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = solo_out[r.n_tokens - 1];
    if (r.logits != nullptr && !ver.copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// the rows the request keeps: the draft length rule learns from them, then they commit: the commit graph goes out once the
// drafts' kernels are launched (solo_draft), or before whatever needs it first, so the draft runs ahead of it
Result QfnEngine::solo_kept(int keep) {
    std::string e;
    solo_kept_ = keep;
    if (solo_T_ > 1 && solo_own_) solo_cum_.observe(solo_conf_, solo_T_ - 1, keep - 1);
    // the block drafter's context takes every window's kept rows, drafted after or not
    if (df_on && !dflash2.commit(0, solo_b_ >= 0 ? solo_b_ : 0, 0, keep, solo_pos_, ver.stream(), e)) return {Status::Error, e};
    if (!ver.commit_defer(keep, e)) return {Status::Error, e};
    return {};
}

// the draft layer takes the window's rows and drafts on from the last row kept
Result QfnEngine::solo_draft(int32_t anchor, int64_t pos, int n) {
    (void) n;
    std::string e;
    solo_n_ = 0;
    solo_draw_pos_ = -1;
    if (df_on) return solo_draft_block(anchor, pos);
    if (!mtp_on) return {Status::NotImplemented, "this model has no drafter"};
    const int a = solo_kept_ - 1;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    solo_out[a] = anchor;
    mtp.set_cum_th(solo_cum_.th());
    mtp.set_host_th(solo_cum_.th());
    const bool draw = o.stochastic_mtp && solo_sampling_.draw_drafts &&
        basalt::kernels::sampler_list_len(solo_sampling_.top_k, (int) n_vocab) <= basalt::kernels::kSamplerNarrowMax;
    mtp.set_draw_sampling(solo_sampling_, draw);
    if (const int32_t* top = ver.top_ids()) mtp.note_candidates(top, (a + 1) * basalt::core::Verifier::kTopIds);
    std::string ce;
    bool flushed = true;
    mtp.set_launch_hook([this, &ce, &flushed, hook = solo_hook_] {
        flushed = ver.commit_flush(ce);
        if (hook != nullptr) (*hook)();
    });
    const bool drafted = mtp.draft_from(ver.final_R_all(), solo_T_, solo_out, solo_pos_, a, solo_draft_, e, solo_conf_, &solo_chain_);
    mtp.set_launch_hook(nullptr);
    if (!drafted) return {Status::Error, e};
    if (!flushed || !ver.commit_flush(ce)) return {Status::Error, ce};
    solo_n_ = solo_chain_;
    if (mtp.stoch_enabled()) {
        solo_draw_pos_ = pos;
        solo_draw_anchor_ = anchor;
    }
    return {};
}

// the block drafter: the window's kept rows join its context, then one block from the anchor
Result QfnEngine::solo_draft_block(int32_t anchor, int64_t pos) {
    std::string e, ce;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    const int sess = solo_b_ >= 0 ? solo_b_ : 0;
    const cudaStream_t s = ver.stream();
    if (!dflash2.draft(sess, anchor, pos, s, e))
        return {Status::Error, e};
    const bool flushed = ver.commit_flush(ce);
    if (solo_hook_ != nullptr) (*solo_hook_)();
    if (!flushed) return {Status::Error, ce};
    solo_n_ = dflash2.take(s, solo_draft_, solo_conf_, basalt::core::kMtpChainMax);
    return {};
}

Result QfnEngine::solo_draft_end(int32_t* ids, float* conf, int max_n, int& n) {
    n = std::min(solo_n_, max_n);
    std::copy(solo_draft_, solo_draft_ + n, ids);
    std::copy(solo_conf_, solo_conf_ + n, conf);
    return {};
}

Result QfnEngine::slot_bias(int b, const float* bias) {
    if ((size_t) b >= slot_bias_.size()) slot_bias_.resize((size_t) b + 1);
    std::vector<float>& v = slot_bias_[(size_t) b];
    v.clear();
    if (bias != nullptr) {
        v.resize((size_t) n_vocab);
        if (cudaMemcpy(v.data(), bias, v.size() * sizeof(float), cudaMemcpyDefault) != cudaSuccess) {
            v.clear();
            return {Status::Error, "the logit bias could not be read"};
        }
        bias_any_ = true;
    }
    bias_bound_ = -2;   // the next window sets its slot's
    return {};
}

Result QfnEngine::solo_bias(const float* bias) {
    std::string e;
    std::vector<float> b;
    if (bias != nullptr) {
        b.resize((size_t) n_vocab);
        if (cudaMemcpy(b.data(), bias, b.size() * sizeof(float), cudaMemcpyDefault) != cudaSuccess)
            return {Status::Error, "the logit bias could not be read"};
    }
    if (!ver.set_logit_bias(b, e)) return {Status::Error, e};
    return {};
}

}  // namespace basalt::models::qwen4exp::serve
