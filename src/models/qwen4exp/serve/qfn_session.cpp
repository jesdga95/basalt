// src/models/qwen4exp/serve/qfn_session.cpp - a slot as a session of the shared engine: its windows on the verifier, its kept
// rows committed at once, its drafts from the drafter's store of the slot, its cells, state and prompt reads.
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

namespace {
// stable insertion sort for the few slots a window holds
template <class Less>
void sort_small(int* v, int n, Less less) {
    for (int i = 1; i < n; ++i) {
        const int x = v[i];
        int j = i;
        for (; j > 0 && less(x, v[j - 1]); --j) v[j] = v[j - 1];
        v[j] = x;
    }
}
// A batch slot's draft threshold (host and device) is its own times this (--exp batch_cum_scale): a batch window verifies
// every slot's rows in one round, so a row one slot adds delays them all; a lone slot's rounds keep their threshold
float batch_cum_scale() {
    static const float v = (float) basalt::core::exp_flag("batch_cum_scale", 1.4);
    return v;
}
}  // namespace

void QfnSession::reset() {
    cum_ = basalt::core::DraftCumAdapt(e_.draft_table());
    acc_ = 0.6;
    since_draft_ = 0;
    n_dr_ = 0;
    take_i_ = -1;
    drawn_pos_ = -1;
    drawn_anchor_ = -1;
    drawn_idx_ = -1;
}

// a start without slots (a KV format whose windows cannot batch) runs the verifier's solo windows: no batch rows
// A window of more rows than the device-planned expert tail holds plans its experts on the host, which costs a round more
// than its drafts return: drafts fill a round up to the device-planned rows, past them a slot takes one row.
// With every expert resident (the zero-doorbell graph) no row is host-planned: drafts fill the whole window, and slots whose
// whole draft windows fill two windows or more run as that many full windows a round (a window reads every expert once,
// so a draft row it holds costs little; one window would cut each slot to a few rows).
int QfnSession::round_rows(int slots) const {
    if (e_.ver.zero_doorbell()) {
        const int b = batch_rows(), want = slots * max_window();
        return b > 0 && want >= 2 * b ? want / b * b : b;
    }
    const int dm = e_.ver.dm_rows() > 0 ? e_.ver.dm_rows() : basalt::kernels::kVerifyDmMaxT;
    return std::min(batch_rows(), std::max(slots, dm));
}

// the batch windows' bucketed row counts captured at the start (Verifier::batch_graph_bucket): trim speculative
// drafts down to a warmed count so decode avoids padding, while un-trimmable windows (prompt folding, C > 32)
// pad up in Verifier::stage_batch with zero mid-run captures
int QfnSession::window_rows_class(int rows) const {
    if (!e_.batch_graphs_warm || rows <= basalt::core::Verifier::kBatchGraphDense) return rows;
    const int step = rows <= basalt::core::Verifier::kBatchGraphMid ? basalt::core::Verifier::kBatchGraphMidStep
                                                                    : basalt::core::Verifier::kBatchGraphStep;
    return rows / step * step;
}

std::pair<int, int> QfnSession::routed_experts() const {
    return e_.g.dense() ? std::pair<int, int>{0, 0} : std::pair<int, int>{(int) e_.g.n_expert, (int) e_.g.n_expert_used};
}

// a window whose experts the host plans holds at most kVerifyHostMaxT rows (the host dispatch's tables)
int QfnSession::batch_rows() const {
    if (e_.solo() || e_.turns) return 0;
    return std::min(e_.ver.zero_doorbell() ? basalt::kernels::kVerifyMaxT : basalt::kernels::kVerifyHostMaxT, e_.ver.max_t());
}
int QfnSession::max_window() const { return e_.solo() ? (e_.mtp_on || e_.df_on ? e_.S : 1) : e_.batch_spec ? e_.S : 1; }
// fold short prompts (<= kWindowReadMax) into batched decode windows when dflash2 handles the drafter context in
// decode_kept (mtp/dmtp require slot_read's prefill/begin_request path; solo, turns and --short-read 0 stay on slot_read)
int QfnSession::prompt_fold_window() const {
    return !e_.solo() && !e_.turns && e_.o.short_read > 0 && e_.df_on && !e_.mtp_on && e_.batch_spec ? e_.S : 1;
}
int64_t QfnSession::batch_context() const { return e_.slot_cap[(size_t) b_]; }
basalt::model::BatchShared& QfnSession::batch_shared() { return e_.slot_shared; }
cudaStream_t QfnSession::batch_stream() const { return e_.ver.stream(); }

// the last window's commit lands before this window's rows are staged
bool QfnSession::batch_reserve(const basalt::model::DecodeRequest& r, std::string& err) {
    if (!e_.commit_settle(err)) return false;
    return r.pos > 0 || e_.zero_slot(b_, err);
}

bool QfnSession::batch_forward(const basalt::model::BatchView& v, std::string& err) {
    QfnSession* ss[basalt::kernels::kVerifyMaxT] = {};
    if (v.n > basalt::kernels::kVerifyMaxT) { err = "a batch of more slots than the verifier's window"; return false; }
    for (int i = 0; i < v.n; ++i) {
        ss[i] = static_cast<QfnSession*>(v.ss[i]);   // the driver checked they are this model's
        ss[i]->solo_win_ = false;                    // (a slot that ran alone before runs in this window's rows now)
    }
    return e_.slot_windows(ss, v.reqs, v.n, err);
}

void QfnSession::batch_take(const basalt::model::BatchView& v, int i) {
    const basalt::model::DecodeRequest& r = v.reqs[i];
    if (r.logits != nullptr) e_.ver.copy_logits(r0_ + rows_ - 1, r.logits);
}

// the window's picks are on the host already (the verifier draws every row with the slot's sampling)
const int32_t* QfnSession::batch_draw(const basalt::model::BatchView& v, int i, std::string&) {
    return e_.win_out + r0_ + rows_ - v.head[i];
}

Result QfnSession::decode_window(const basalt::model::DecodeRequest& r) {
    QfnSession* self = this;
    std::string err;
    // a lone running slot takes the verifier's solo windows (captured graphs, no segment tables): faster than a batch window of one
    solo_win_ = e_.solo() || e_.solo_enter(b_, r.pos);
    if (solo_win_) return e_.solo_window(b_, r);
    if (e_.turns) return {Status::Error, "qwen4exp: the slot's solo windows could not start (no room for their graphs?)"};
    if (r.pos == 0 && !e_.commit_settle(err)) return {Status::Error, err};
    if (r.pos == 0 && !e_.zero_slot(b_, err)) return {Status::Error, err};
    if (!e_.slot_windows(&self, &r, 1, err)) return {Status::Error, err};
    if (r.row_tokens != nullptr) std::copy(e_.win_out, e_.win_out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = e_.win_out[r.n_tokens - 1];
    if (r.logits != nullptr && !e_.ver.copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// The rows each segment of the last window keeps: the drafter's length rule and draft share learn from them, then the
// commit, beside the drafts when they follow (draft_batch waits for it), else at once.
Result QfnSession::decode_kept(basalt::model::ModelSession* const* sessions, const int* kept, int n) {
    if (static_cast<QfnSession*>(sessions[0])->solo_now()) return e_.solo_kept(kept[0]);
    QfnEngine& rt = e_;
    if (n != rt.win_segs) return {Status::Error, "qwen4exp: the kept rows do not match the last window's segments"};
    int nk[basalt::kernels::kVerifyMaxT] = {};
    for (int i = 0; i < n; ++i) {
        QfnSession& s = *static_cast<QfnSession*>(sessions[i]);
        if (kept[i] < 1 || kept[i] > s.rows_) return {Status::Error, "qwen4exp: a kept row count out of range"};
        nk[i] = s.kept_ = kept[i];
        const int a = kept[i] - 1, Tw = s.rows_;
        if (Tw > 1 && s.own_) s.cum_.observe(s.dp_, Tw - 1, a);
        if (Tw > 1 && !s.reading_win_) s.acc_ = 0.8 * s.acc_ + 0.2 * ((double) a / (double) (Tw - 1));
        rt.bt_slotwin += 1;
        rt.bt_tokens += kept[i];
        if (!s.reading_win_) {
            rt.bt_dr_off += Tw - 1;
            rt.bt_dr_acc += a;
        }
        if (rt.logit_hash)
            for (int e = 0; e < kept[i]; ++e)
                basalt::log::raw("LH %d %lld %016llx\n", s.b_, (long long) (s.pos0_ + e), (unsigned long long) rt.row_hash(s.r0_ + e));
    }
    std::string err;
    if (rt.df_on) {   // the block drafter's context takes every window's kept rows, all slots in one pass
        int sb[basalt::kernels::kVerifyMaxT], r0[basalt::kernels::kVerifyMaxT], nn[basalt::kernels::kVerifyMaxT];
        int64_t p0[basalt::kernels::kVerifyMaxT];
        for (int i = 0; i < n; ++i) {
            const QfnSession& s = *static_cast<QfnSession*>(sessions[i]);
            sb[i] = s.b_; r0[i] = s.r0_; nn[i] = s.kept_; p0[i] = s.pos0_;
        }
        if (!rt.dflash2.commit_window(sb, r0, nn, p0, n, rt.ver.stream(), err)) return {Status::Error, err};
    }
    if (rt.dm_on) {   // the DMTP drafter's context: the same rows, all slots in one pass
        int sb[basalt::kernels::kVerifyMaxT], r0[basalt::kernels::kVerifyMaxT], nn[basalt::kernels::kVerifyMaxT];
        int64_t p0[basalt::kernels::kVerifyMaxT];
        for (int i = 0; i < n; ++i) {
            const QfnSession& s = *static_cast<QfnSession*>(sessions[i]);
            sb[i] = s.b_; r0[i] = s.r0_; nn[i] = s.kept_; p0[i] = s.pos0_;
        }
        if (!rt.dmtp.commit_window(sb, r0, nn, p0, n, rt.ver.stream(), err)) return {Status::Error, err};
    }
    const Clock::time_point c0 = Clock::now();
    if (rt.batch_spec) {
        if (!rt.ver.commit_slots_begin(nk, err)) return {Status::Error, err};
        rt.commit_open = true;
    } else if (!rt.ver.commit_slots(nk, err)) {
        return {Status::Error, err};
    }
    rt.bt_commit += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    return {};
}

Result QfnSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (solo_now()) return e_.solo_draft(anchor, pos, n);
    basalt::model::ModelSession* self = this;
    return draft_batch(&self, &anchor, &pos, &n, 1);
}

// The next windows' drafts of the slots that go on, one slot at a time on its own draft K/V, beside the last window's
// commit.  When not every slot can verify drafts (the window holds as many rows as slots), the slots likeliest to use
// them draft and the others only advance their draft K/V.
Result QfnSession::draft_batch(basalt::model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* want, int count) {
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    QfnEngine& rt = e_;
    if (count == 1 && static_cast<QfnSession*>(peers[0])->solo_now()) return rt.solo_draft(anchors[0], pos[0], 1);
    if (!rt.batch_spec) return {Status::NotImplemented, "qwen4exp: the slots draft nothing"};
    if (count < 1 || count > MR) return {Status::Error, "qwen4exp: drafts for more slots than a window holds"};
    QfnSession* ss[MR] = {};
    for (int i = 0; i < count; ++i) {
        ss[i] = static_cast<QfnSession*>(peers[i]);
        if (pos[i] != ss[i]->pos0_ + ss[i]->kept_)
            return {Status::Error, "qwen4exp: drafts after a window the slot did not keep (slot " + std::to_string(ss[i]->b_) + ", asked " + std::to_string((long long) pos[i]) + ", window " + std::to_string((long long) ss[i]->pos0_) + "+" + std::to_string(ss[i]->kept_) + ", " + std::to_string(i) + " of " + std::to_string(count) + ")"};
    }
    const Clock::time_point d0 = Clock::now();
    std::string err;
    int ord[MR];
    for (int i = 0; i < count; ++i) ord[i] = i;
    sort_small(ord, count, [&](int x1, int x2) {
        return ss[x1]->acc_ + 0.05 * (double) ss[x1]->since_draft_ > ss[x2]->acc_ + 0.05 * (double) ss[x2]->since_draft_;
    });
    const int nfull = std::min(count, MR - count);
    if (rt.dm_on) {   // the MTP proposes T1 per slot, the DMTP block drafts T2..T7 behind it: proposals [T1, d1..d6]
        const cudaStream_t st = rt.ver.stream();
        const float* Rw = rt.mtp.keep_rows(rt.ver.final_R_all(), rt.win_rows, err);
        if (Rw == nullptr) return {Status::Error, err};
        const int64_t HCN = (int64_t) rt.g.hc * rt.g.n_embd;
        for (int ci = 0; ci < count; ++ci) {
            QfnSession& s = *ss[ord[ci]];
            const float* rows = Rw + (size_t) s.r0_ * HCN;
            int32_t picks[MR] = {};
            for (int r = 0; r < s.rows_; ++r) picks[r] = rt.win_out[s.r0_ + r];
            if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks[s.kept_ - 1] = anchors[ord[ci]];
            rt.mtp.set_ple_session(rt.bslot_ss[0][(size_t) s.b_].get());
            s.n_dr_ = 0;
            if (ci < nfull) {
                rt.mtp.set_cum_th(0.0f);   // the first draft always runs; its chance joins the window's
                rt.mtp.set_async(true);   // fire-and-forget: the block's graph waits on the event, not the host
                if (!rt.mtp.draft_seq(s.b_, rows, s.rows_, picks, s.pos0_, s.kept_ - 1, s.dr_, err, nullptr, nullptr))
                    return {Status::Error, err};
                rt.mtp.set_async(false);
                s.since_draft_ = 0;
                if (cudaEvent_t ev = rt.mtp.done_event()) cudaStreamWaitEvent(st, ev, 0);   // the block reads the MTP's outputs
                if (!rt.dmtp.draft(s.b_, picks[s.kept_ - 1], pos[ord[ci]], st, err)) return {Status::Error, err};
                s.n_dr_ = rt.dmtp.take(st, s.dr_, s.dp_, MR);   // T1 first, then the block's drafts
            } else {
                ++s.since_draft_;
                if (!rt.mtp.defer_rows(s.b_, rows, picks, s.kept_, s.pos0_, err)) return {Status::Error, err};
            }
        }
        rt.mtp.set_ple_session(rt.rsp);
        if (!rt.mtp.idle(err)) return {Status::Error, err};   // (the kept rows are copied)
        rt.bt_draft += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
        if (!rt.commit_settle(err)) return {Status::Error, err};
        return {};
    }
    if (rt.df_on) {   // the block drafter: each slot's kept rows join its context, then a block from its anchor
        // Order the selected drafting slots canonically by slot id so the batch draft CUDA graph key depends
        // only on the active slot set, not their fluctuating acceptance-rate sort order.
        sort_small(ord, nfull, [&](int x1, int x2) { return ss[x1]->b_ < ss[x2]->b_; });
        const cudaStream_t st = rt.ver.stream();
        // every drafting slot's block in one call of the drafter (its passes)
        int sb[MR];
        int32_t an[MR];
        int64_t ps[MR];
        int nd = 0;
        bool deferred = false;
        for (int ci = 0; ci < count; ++ci) {
            QfnSession& s = *ss[ord[ci]];
            s.n_dr_ = 0;
            s.take_i_ = -1;
            if (ci < nfull) {
                sb[nd] = s.b_;
                an[nd] = anchors != nullptr ? anchors[ord[ci]] : rt.win_out[s.r0_ + s.kept_ - 1];
                ps[nd] = pos[ord[ci]];
                ++nd;
                s.since_draft_ = 0;
            } else {
                ++s.since_draft_;
            }
        }
        if (nd > 0) {
            const float draw_scale = (float) basalt::core::exp_flag("df2_draw_temp", 0.4);
            basalt::kernels::CandidateDraw dr_cfg[MR];
            bool any_draw = false;
            for (int ci = 0; ci < nd; ++ci) {
                QfnSession& s = *ss[ord[ci]];
                s.drawn_pos_ = -1;
                s.drawn_anchor_ = -1;
                s.drawn_idx_ = -1;
                dr_cfg[ci] = {};
                if (draw_scale > 0.0f && s.last_sp_.draw_drafts && !s.last_sp_.greedy && s.last_sp_.temperature > 0.0f) {
                    dr_cfg[ci].temperature = s.last_sp_.temperature * draw_scale;
                    dr_cfg[ci].seed = s.last_sp_.seed;
                    dr_cfg[ci].pos0 = ps[ci];
                    s.drawn_pos_ = ps[ci];
                    s.drawn_anchor_ = an[ci];
                    s.drawn_idx_ = ci;
                    any_draw = true;
                }
            }
            if (!rt.dflash2.draft_batch(sb, an, ps, nd, st, err, any_draw ? dr_cfg : nullptr)) return {Status::Error, err};
            // --exp dflash2_batch_check: each slot drafted again alone; the drafts that differ from the batch's, logged
            static const bool check = basalt::core::exp_flag("dflash2_batch_check", 0) != 0;
            // the drafts stay in the pinned buffer for draft_end to read (the first read waits for the GPU), so the
            // host's per-slot work between the windows runs while the drafter does
            for (int ci = 0; ci < nd; ++ci) {
                QfnSession& s = *ss[ord[ci]];
                if (check) s.n_dr_ = rt.dflash2.take_batch(ci, st, s.dr_, s.dp_, MR);
                else s.take_i_ = ci;
            }
            deferred = !check;
            if (check && nd > 1) {
                static int64_t seen = 0, differ = 0, slots = 0, slots_differ = 0;
                for (int ci = 0; ci < nd; ++ci) {
                    QfnSession& s = *ss[ord[ci]];
                    s.drawn_idx_ = -1;   // solo check reuses device draft buffers
                    int32_t ids[MR];
                    float conf[MR];
                    const basalt::kernels::CandidateDraw* solo_dr =
                        (any_draw && dr_cfg[ci].temperature > 0.0f) ? &dr_cfg[ci] : nullptr;
                    if (!rt.dflash2.draft(sb[ci], an[ci], ps[ci], st, err, solo_dr)) return {Status::Error, err};
                    const int n = rt.dflash2.take(st, ids, conf, MR);
                    int d = 0;
                    for (int k = 0; k < std::min(n, s.n_dr_); ++k) d += ids[k] != s.dr_[k];
                    seen += n;
                    differ += d;
                    ++slots;
                    slots_differ += d > 0;
                }
                if (slots % 256 < (int64_t) nd)
                    basalt::log::info("basalt batch", "dflash2 batch check: %lld of %lld drafts differ from the slot's own "
                                      "draft (%lld of %lld slots)", (long long) differ, (long long) seen,
                                      (long long) slots_differ, (long long) slots);
            }
        }
        rt.bt_draft += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
        if (!deferred && !rt.commit_settle(err)) return {Status::Error, err};   // (deferred: the first draft_end settles it)
        return {};
    }
    const float* Rw = rt.mtp.keep_rows(rt.ver.final_R_all(), rt.win_rows, err);
    if (Rw == nullptr) return {Status::Error, err};
    const int64_t HCN = (int64_t) rt.g.hc * rt.g.n_embd;
    const float bscale = batch_cum_scale();
    struct HostTh {   // the host threshold a lone slot set, scaled for this round's slots and restored after
        basalt::core::MtpDrafter& m;
        float th;
        ~HostTh() { m.set_host_th(th); }
    } host_back{rt.mtp, rt.mtp.host_th()};
    if (host_back.th >= 0.0f) rt.mtp.set_host_th(bscale * host_back.th);
    // the drafting slots' first drafts in one pass and their chains in passes over the slots still drafting, each in
    // its own store (MtpDrafter::draft_slots); slot by slot otherwise.  --exp mtp_slot_pass: 0 slot by slot; 2 the
    // passes checked against slot by slot, 3 with rounds on tier 1, 4-6 with a planted fault the check must count (a
    // slot's K/V appends; a slot's context limit; a chain step's input), 7 with a planted failure after a chain depth
    static const int pass_mode = (int) basalt::core::exp_flag("mtp_slot_pass", 1);
    bool one_pass = pass_mode != 0 && nfull >= 2;
    std::vector<basalt::core::MtpDrafter::SlotDraft> sd;
    std::vector<int32_t> pk;
    if (one_pass) {
        sd.resize((size_t) nfull);
        pk.assign((size_t) nfull * MR, 0);
        for (int ci = 0; ci < nfull; ++ci) {
            QfnSession& s = *ss[ord[ci]];
            int32_t* picks = pk.data() + (size_t) ci * MR;
            for (int r = 0; r < s.rows_; ++r) picks[r] = rt.win_out[s.r0_ + r];
            if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks[s.kept_ - 1] = anchors[ord[ci]];
            basalt::core::MtpDrafter::SlotDraft& d = sd[(size_t) ci];
            d.id = s.b_; d.R_rows = Rw + (size_t) s.r0_ * HCN; d.T = s.rows_; d.tokens = picks; d.p = s.pos0_;
            d.a = s.kept_ - 1; d.cap = want != nullptr ? want[ord[ci]] : 0; d.cum_th = bscale * s.cum_.th();
            d.ple = rt.bslot_ss[0][(size_t) s.b_].get();
            d.drafts = s.dr_; d.probs = s.dp_; d.n_drafts = &s.n_dr_;
        }
        one_pass = rt.mtp.slots_ok(sd.data(), nfull);
    }
    if (one_pass) {
        if (!rt.mtp.draft_slots(sd.data(), nfull, err, pass_mode >= 2 ? pass_mode - 1 : 0)) return {Status::Error, err};
        rt.mtp.set_cum_th(sd.back().cum_th);   // the setters as the loop below leaves them
        rt.mtp.set_draft_cap(0);
        for (int ci = 0; ci < nfull; ++ci) ss[ord[ci]]->since_draft_ = 0;
    }
    for (int ci = one_pass ? nfull : 0; ci < count; ++ci) {
        QfnSession& s = *ss[ord[ci]];
        const float* rows = Rw + (size_t) s.r0_ * HCN;
        int32_t picks[MR] = {};
        for (int r = 0; r < s.rows_; ++r) picks[r] = rt.win_out[s.r0_ + r];
        if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks[s.kept_ - 1] = anchors[ord[ci]];
        rt.mtp.set_ple_session(rt.bslot_ss[0][(size_t) s.b_].get());
        s.n_dr_ = 0;
        if (ci < nfull) {
            rt.mtp.set_cum_th(bscale * s.cum_.th());
            rt.mtp.set_draft_cap(want != nullptr ? want[ord[ci]] : 0);   // the drafts the next round can take
            int nd = 0;
            const bool ok = rt.mtp.draft_seq(s.b_, rows, s.rows_, picks, s.pos0_, s.kept_ - 1, s.dr_, err, s.dp_, &nd);
            rt.mtp.set_draft_cap(0);
            if (!ok) return {Status::Error, err};
            s.n_dr_ = nd;
            s.since_draft_ = 0;
        } else {
            ++s.since_draft_;
            if (!rt.mtp.defer_rows(s.b_, rows, picks, s.kept_, s.pos0_, err)) return {Status::Error, err};
        }
    }
    rt.mtp.set_ple_session(rt.rsp);
    if (!rt.mtp.idle(err)) return {Status::Error, err};   // (the kept rows are copied)
    rt.bt_draft += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
    if (!rt.commit_settle(err)) return {Status::Error, err};
    return {};
}

// every draft the chain made (a lookup proposal is matched against the first)
Result QfnSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    if (solo_now()) return e_.solo_draft_end(ids, conf, max_n, n);
    if (take_i_ >= 0) {   // the block drafter's pass: the first read waits for the GPU, then the last window's commit lands
        n_dr_ = e_.dflash2.take_batch(take_i_, e_.ver.stream(), dr_, dp_, basalt::kernels::kVerifyMaxT);
        take_i_ = -1;
        std::string err;
        if (!e_.commit_settle(err)) return {Status::Error, err};
    }
    n = std::min(n_dr_, max_n);
    std::copy(dr_, dr_ + n, ids);
    std::copy(dp_, dp_ + n, conf);
    return {};
}

// the drafts the draft-length rule keeps, as the chain applied it, within the drafter's windows
int QfnSession::own_window(const float* chance, int n) const {
    const int cap = (e_.df_on || e_.dm_on) ? e_.S : e_.S_mtp;
    if (solo_now() && e_.solo_rule_on_ && !e_.df_on && !e_.dm_on) return basalt::core::DraftRuleAdapt::window(e_.solo_rule_now_, chance, n, cap);
    int T = 1;
    const basalt::core::DraftCumAdapt& cum = solo_now() ? e_.solo_cum_ : cum_;
    // DMTP has already paid for both T1 and the parallel block. Keep more of
    // that block when the extra verification rows cost less than another round.
    const float th = solo_now() ? cum.th() : batch_cum_scale() * cum.th();
    const float threshold = e_.dm_on ? 0.65f * th : th;
    while (T < cap && T - 1 < n && basalt::core::draft_keep(cum.table, chance, T - 1, threshold)) ++T;
    return T;
}

Result QfnSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (solo_now()) return e_.ver.row_logprobs(row0, n, picks, top, out) ? Result{} : Result{Status::Error, "logprobs: the head logits read failed"};
    if (row0 < 0 || row0 + n > rows_) return {Status::Error, "qwen4exp: logprobs of rows outside the slot's window"};
    if (!e_.ver.row_logprobs(r0_ + row0, n, picks, top, out)) return {Status::Error, "logprobs: the head logits read failed"};
    return {};
}

Result QfnSession::copy_logits(int row, float* out) {
    if (solo_now()) return e_.ver.copy_logits(row, out) ? Result{} : Result{Status::Error, "qwen4exp: the logits read failed"};
    if (row < 0 || row >= rows_ || !e_.ver.copy_logits(r0_ + row, out)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

Result QfnSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    const size_t n_words = allow_mask != nullptr ? ((size_t) e_.n_vocab + 31u) / 32u : 0u;
    if (solo_now()) {
        std::string err;
        if (!e_.ver.resample_row(row, e_.solo_pos_, allow_mask, n_words, bias, token, err)) return {Status::Error, err};
        return {};
    }
    if (row < 0 || row >= rows_) return {Status::Error, "qwen4exp: a draw outside the slot's window"};
    std::string err;
    if (!e_.ver.resample_row(r0_ + row, pos0_, allow_mask, n_words, bias, token, err)) return {Status::Error, err};
    e_.win_out[r0_ + row] = token;
    return {};
}


Result QfnSession::set_logit_bias(const float* bias) {
    if (e_.turns) return e_.slot_bias(b_, bias);   // each slot's own bias, set before its window
    if (solo_now()) return e_.solo_bias(bias);
    // the verifier's bias is one for every row of a window, so a slot cannot take its own beside the others
    if (bias != nullptr) return {Status::NotImplemented, "this model takes no logit_bias"};
    return {};
}

// ---- the cells and the running state

Result QfnSession::kv_back(int64_t positions) { return e_.slot_kv_back(b_, positions); }

void QfnSession::kv_trim(int64_t positions) { e_.slot_kv_trim(b_, positions); }

std::string QfnSession::kv_pool_line() const { return e_.kv_line(b_); }

int64_t QfnSession::kv_bytes() const { return e_.slot_kv_bytes(b_); }

uint64_t QfnSession::kv_room_wanted(int64_t positions) { return e_.slot_room_wanted(b_, positions); }

uint64_t QfnSession::prompt_room_wanted(int64_t tokens) { return e_.read_room_wanted(tokens); }

void QfnSession::kv_room_take() { e_.room_take(); }

int64_t QfnSession::kv_ceiling() { return e_.kv_ceiling(); }
std::string QfnSession::take_vram_line() { return std::exchange(e_.vram_line_, std::string()); }

size_t QfnSession::running_bytes() const { return e_.running_bytes(b_); }

Result QfnSession::running_state(int64_t pos, bool save, basalt::core::RunningState& s) {
    std::string err;
    if (!e_.slot_running_state(b_, pos, save, s, err)) return {Status::Error, err};
    return {};
}

Result QfnSession::running_restored(int64_t pos, const uint8_t* head) {
    std::string err;
    if (!e_.slot_running_restored(b_, pos, head, err)) return {Status::Error, err};
    return {};
}

size_t QfnSession::cells_bytes(int64_t positions) const { return e_.slot_cells_bytes(b_, positions); }

size_t QfnSession::cells_capture_bytes(int64_t positions, const basalt::core::ConversationKvReuse* reuse) const {
    size_t bytes = cells_bytes(positions);
    if (!reuse) return bytes;
    size_t i = 0;
    for (size_t k = 0; k <= e_.stages.size(); ++k) {
        const auto& u = e_.stage_state(k, b_);
        for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i) {
            if (i >= reuse->kv.size()) return SIZE_MAX;
            const auto& st = u.qsa_states[u.qsa_ord0 + j];
            size_t peak = 0;
            std::string err;
            if (!basalt::core::conversation_kv_capture_bytes(reuse->kv[i], st, e_.g, positions, true, peak, err, reuse->unchanged_tokens > 0))
                return SIZE_MAX;
            const size_t fresh = basalt::core::conversation_kv_bytes(st, e_.g, positions, true);
            const size_t extra = peak > fresh ? peak - fresh : 0;
            if (extra > SIZE_MAX - bytes) return SIZE_MAX;
            bytes += extra;
        }
    }
    return bytes;
}

Result QfnSession::save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) {
    return save_park_cells(kv, positions, nullptr);
}

size_t QfnSession::park_cells_bytes(int64_t positions, size_t& full_segments) const {
    full_segments = 0;
    return e_.slot_cells_bytes(b_, positions, &full_segments);
}

std::vector<size_t> QfnSession::park_prefault_sizes(int64_t positions) const {
    std::vector<size_t> sizes;
    (void) e_.slot_cells_bytes(b_, positions, nullptr, &sizes);
    return sizes;
}

Result QfnSession::save_park_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions,
                                  basalt::core::ConversationSegmentPool* pool) {
    std::string err;
    if (!e_.slot_save_cells(b_, kv, positions, err, pool)) return {Status::Error, err};
    return {};
}

Result QfnSession::save_reusing_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions,
                                     basalt::core::ConversationKvReuse& reuse, size_t* reused_bytes) {
    std::string err;
    if (!e_.slot_save_cells(b_, kv, positions, err, nullptr, &reuse, reused_bytes)) return {Status::Error, err};
    return {};
}

Result QfnSession::restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) {
    std::string err;
    if (!e_.slot_restore_cells(b_, kv, positions, err)) return {Status::Error, err};
    return {};
}

bool QfnSession::copies_cells() const {
    return e_.o.batch > 1 && (!e_.draft_cells() || e_.batch_spec);
}

bool QfnSession::can_copy_cells_from(const basalt::model::ModelSession& from, int64_t positions) const {
    const auto* f = dynamic_cast<const QfnSession*>(&from);
    return f != nullptr && &f->e_ == &e_ && f->b_ != b_ && copies_cells() &&
           (!e_.draft_cells() || e_.mtp.can_copy_store(f->b_, positions));
}

Result QfnSession::copy_cells_from(basalt::model::ModelSession& from, int64_t positions) {
    const QfnSession* f = dynamic_cast<const QfnSession*>(&from);
    if (f == nullptr || &f->e_ != &e_) return {Status::Error, "cells copy only from another slot of this engine"};
    std::string err;
    if (!e_.slot_copy_cells(f->b_, b_, positions, err)) return {Status::Error, err};
    return {};
}

// a layer split's later stages hold cells these do not reach
bool QfnSession::streams_cells() const { return e_.n_stages <= 1; }

Result QfnSession::cells_source(std::vector<basalt::core::ConversationKvSource>& kv, int64_t positions) {
    std::string err;
    if (!streams_cells()) return {Status::NotImplemented, "a layer split's cells are copied"};
    if (!e_.slot_cells_source(b_, kv, positions, err)) return {Status::Error, err};
    return {};
}

Result QfnSession::restore_cells_read(const std::vector<basalt::core::ConversationKv>& shapes,
                                      basalt::core::ConversationKvRead& kv, int64_t positions) {
    std::string err;
    if (!streams_cells()) return {Status::NotImplemented, "a layer split's cells are copied"};
    if (!e_.slot_restore_cells_read(b_, shapes, kv, positions, err)) return {Status::Error, err};
    return {};
}

Result QfnSession::set_history(const int32_t* tokens, int64_t n) {
    e_.slot_set_history(b_, tokens, n);
    return {};
}

// ---- the prompt

// While other slots decode, a prompt reads in chunks on the serving thread and their windows run between the chunks (as
// deepseek41's past its grid), each chunk's loan going back before them (read_pause). The prompt path lends the expert
// cache's tail and the CPU pool the windows use, so a chunk never reads beside them on another thread. With a layer split,
// a peer card or a K/V format whose windows run solo, a read stays one part, and so does one of two chunks or less
// (prefill_between_min_rows): its stall is about a split read's longest anyway (measured: 1.3 s against ~1.8 s for 16K).
int QfnSession::prefill_window_rows() const {
    return e_.o.batch > 1 && e_.stages.empty() && !e_.turns && !e_.peer.valid() ? kBetweenRows : 0;
}

// Positions [pos, pos + n) read into the slot, on the main card (or across the cards): the prompt path's buffers are
// lent from the expert cache for the part and stay lent until end_prompt, while the read goes on in more parts.
Result QfnSession::prefill_chunk(const basalt::model::PrefillRequest& r) {
    std::string err;
    // any read that is not beside a round settles the last window's commit first: on a layer split the later stages commit at
    // the settle, and a commit that lands after a read writes the old window into the slot's state (at position 0 it zeroes it)
    if (!r.beside && !e_.commit_settle(err)) return {Status::Error, err};
    if (r.pos == 0 && !e_.zero_slot(b_, err)) return {Status::Error, err};
    if (!reading_ && !e_.drive.d.usage.empty() && e_.stages.empty()) e_.sp.route_hist_reset();   // counts this prompt's routing for the usage seed
    reading_ = true;
    const int64_t stopped = e_.slot_read(b_, r, err, this);
    if (stopped == 0) {
        // windows run before the next chunk on the whole expert cache: the loan goes back
        if (r.between && r.rows_after > 0 && !e_.read_pause(err)) return {Status::Error, err};
        return {};
    }
    if (stopped == 2) return {Status::Refused, err};
    if (r.stop && r.stop()) return {};   // the engine ends a cancelled read
    return {Status::Error, err};
}

void QfnSession::end_prompt() {
    if (!reading_) return;
    reading_ = false;
    std::string err;
    std::vector<uint32_t> hist;
    int64_t hist_tokens = 0;
    if (!e_.read_finish(b_, hist, hist_tokens, err)) basalt::log::warn("basalt serve", "the prompt path's buffers: %s", err.c_str());
    // the prompt's pictures are read: the slot's text cells rotate by the shifted identity rows, and its range of the
    // image position table is the next picture read's
    if (!e_.mrope_host.empty()) (void) e_.vis_set(b_, e_.vis_slot[(size_t) b_].imgs, false, err);
    // a request decoded alone starts its adaptation from the experts its own prompt routed to
    if (!hist.empty() && e_.slots_running_ <= 1)
        seed_usage_from_prompt(e_.drive.d.usage, hist, hist_tokens, e_.host_res, e_.loan_return_.state.protected_experts,
                               e_.g.n_expert, e_.peer);
}

Result QfnSession::round_begin(int running) {
    std::string err;
    if (!e_.round_begin(running, err)) return {Status::Error, err};
    e_.round_ran_ = true;
    return {};
}

basalt::core::DecodeHostTiming::AdaptStats QfnSession::decode_adapt_stats() const {
    return {e_.adapt_in_bytes.load(std::memory_order_relaxed), e_.adapt_out_bytes.load(std::memory_order_relaxed),
            e_.adapt_worker_ns.load(std::memory_order_relaxed)};
}

// ---- the engine's facts

Result QfnSession::probe_env(basalt::program::ProbeEnv& env) { return e_.probe_env(env); }

Result QfnSession::set_low_memory(bool low, int64_t& expert_slots) {
    std::string err;
    if (!e_.sleep_cache(low, expert_slots, err)) return {Status::Error, err};
    return {};
}

Result QfnSession::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    std::string err;
    if (!e_.vram_reserve(mib, expert_slots, err)) return {Status::Error, err};
    return {};
}

QfnSession::ExpertCounts QfnSession::expert_counts() const {
    const basalt::program::serve::LookupCounts c = e_.lookup_counts_now();
    ExpertCounts o;
    o.hits = c.hits;
    o.lookups = c.lookups;
    o.offloaded = c.offloaded;
    o.files = c.files;
    return o;
}

std::vector<QfnSession::CardExperts> QfnSession::experts_by_card() const { return e_.cards_experts(); }

bool QfnSession::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    return e_.expert_map(total, homes, routed);
}

std::string QfnSession::info_words() const { return e_.info_words(); }

}  // namespace basalt::models::qwen4exp::serve
