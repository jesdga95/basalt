// src/models/qwen4exp/decode/mtp/slots.cpp - draft_slots: each batch slot's first draft from one pass over every
// slot's window rows, then each further chain step from one pass over the slots still drafting (one row each).  The pass runs each kernel of the round graph either over up to eight rows of several slots
// where every row's result is the row's alone (the Q8_0 projections, the norms, the routed experts, the W8A8 head and
// its pick; tests/models/qwen4exp/kernels/mtp_rows_parity.cpp), or per slot with the slot's own rows as the round
// graph runs it (the hyper-connection reads, the K/V appends and attention into the slot's store, the shared expert).
#include "common.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"

namespace basalt::core {

using namespace mtp_detail;

namespace {
// the experts' and the head's per-pass buffers hold max_t rows; the multi-row kernels are checked up to eight
int pass_width(int max_t) { return std::min(max_t, 8); }
}  // namespace

bool MtpDrafter::pass_alloc(std::string& err) {
    const ModelGeometry& g = *g_;
    const uint64_t R = kPassRows, S = kPassSlots, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const int wide = (int) std::max<uint64_t>(N, NH * HD);
    auto carve = [&](Bump& b) {
        pb_.tok = b.take<int32_t>(R); pb_.step = b.take<int32_t>(R * 4); pb_.pos = b.take<int32_t>(R * NH);
        pb_.out = b.take<int32_t>(2 * S); pb_.prob = b.take<float>(2 * S);   // a tier's picks first apart, then in slot order
        pb_.Rin = b.take<float>(R * HC * N); pb_.R = b.take<float>(R * HC * N);
        pb_.emb = b.take<float>(R * N); pb_.en = b.take<float>(R * N); pb_.e2 = b.take<float>(R * N);
        pb_.hn = b.take<float>(R * HC * N); pb_.h2 = b.take<float>(R * HC * N);
        pb_.mixed = b.take<float>(R * N); pb_.inj = b.take<float>(R * HC); pb_.lo = b.take<float>(R * (uint64_t) g.hc_lr);
        pb_.rs = b.take<float>(R * HC); pb_.kcur = b.take<float>(R * NKV * HD); pb_.vcur = b.take<float>(R * NKV * HD);
        pb_.xq = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes(wide, 8));
        pb_.inj2 = b.take<float>(S * HC);
        pb_.mixedf = b.take<float>(S * N); pb_.qfull = b.take<float>(S * NH * 2 * HD); pb_.qcur = b.take<float>(S * NH * HD);
        pb_.attn = b.take<float>(S * NH * HD); pb_.attn32 = b.take<float>(S * NH * HD); pb_.bo = b.take<float>(S * N);
        pb_.shared = b.take<float>(S * N); pb_.y = b.take<float>(S * N); pb_.sample = b.take<float>(S * N);
        pb_.hs = b.take<float>(S * N);
        pb_.xqf = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes((int) (NH * HD), (int) S));
        pb_.carry = b.take<float>(S * HC * N);
        neg_ids_ = b.take<int32_t>((uint64_t) kDraftCtxRows);
    };
    Bump count;
    carve(count);
    Bump real;
    bool ok = cudaMalloc(&pass_arena_, count.used) == cudaSuccess;
    if (ok) {
        real.base = (uint8_t*) pass_arena_;
        carve(real);
    }
    ok = ok && cudaHostAlloc((void**) &h_pout_, (size_t) S * 8, cudaHostAllocDefault) == cudaSuccess &&
         cudaMemset(pass_arena_, 0, count.used) == cudaSuccess &&
         cudaMemset(neg_ids_, 0xff, (size_t) kDraftCtxRows * 4) == cudaSuccess;
    if (!ok) {   // the slots draft one by one
        cudaGetLastError();
        if (pass_arena_) cudaFree(pass_arena_);
        if (h_pout_) cudaFreeHost(h_pout_);
        pass_arena_ = nullptr;
        h_pout_ = nullptr;
        pb_ = PassBufs{};
        neg_ids_ = nullptr;
        err = "mtp: the slot pass's buffers do not fit";
        return false;
    }
    vram_ += count.used;
    basalt::log::info("basalt mtp", "slot drafts in one pass: up to %d slots and %d window rows, %llu bytes of buffers",
                      kPassSlots, kPassRows, (unsigned long long) count.used);
    return true;
}

bool MtpDrafter::chains_ok(const SlotDraft* s, int n) const {
    // the threshold rule (not the cost rule), a chain within the chain buffers
    const int max_steps = std::min(max_t_ - 1, max_drafts_);
    for (int i = 0; i < n; ++i) {
        const int cap = s[i].cap > 0 ? std::min(max_steps, s[i].cap) : max_steps;
        if (cap <= 1) continue;
        if (rule_.on > 0.5f || cap > kMtpChainMax) return false;
    }
    return true;
}

bool MtpDrafter::slots_ok(const SlotDraft* s, int n) {
    if (n < 2) return false;
    if (dead_) return false;
    const basalt::kernels::QsaShapes sh = shapes_of(*g_);
    // the round graph's paths this pass repeats: the per-row hyper-connection reads, the fused K/V and query posts,
    // the one-launch attention, and the W8A8 head over the subset's rows read through the map
    const bool layer = view_pages_ > 0 && !dec_draft_hcf() && st_.kv_int8 && !st_.kv_q4 && !st_.kv_rot &&
                       basalt::kernels::qsa_dec_fused_supported(sh) &&
                       basalt::kernels::qsa_dec_attn_supported(qsa_attn_pools(st_), sh) && head_ != nullptr &&
                       head_->i8p() != nullptr && head_->type() != 13 && dvocab_ != nullptr && rows_mapped_ &&
                       screen_ == nullptr && proxy_ == nullptr && q4_ == nullptr && diag_ == nullptr && !capture_h_ &&
                       gstamp_ == nullptr && !async_ && window_ == 0 && std::min(max_t_ - 1, max_drafts_) >= 1;
    if (!layer) { ++pass_count_[2]; return false; }
    for (int i = 0; i < n; ++i) {
        const SlotDraft& d = s[i];
        const int64_t lo = std::min(kept_end(d.id) >= 0 ? pend_cell0_[(size_t) d.id] : d.p, d.p);
        if (d.T < 1 || d.T > std::min(max_t_, basalt::kernels::kVerifySegMaxT) || d.a < 0 || d.a >= d.T ||
            !in_place(d.id) || work_holds(d.id) || !view_ok(d.id, lo, d.p + d.T + max_t_ + 1)) {
            ++pass_count_[3];
            return false;
        }
        for (int j = 0; j < i; ++j)
            if (s[j].id == d.id) { ++pass_count_[3]; return false; }
    }
    if (!chains_ok(s, n)) { ++pass_count_[4]; return false; }
    if (n > kPassSlots) { ++pass_count_[5]; return false; }   // one carried row and one head row per slot
    if (pass_arena_ == nullptr && !pass_tried_) {   // the buffers on the first round that can use them
        pass_tried_ = true;
        const OnDevice on_device(device_);
        std::string e;
        if (!pass_alloc(e)) basalt::log::warn("basalt mtp", "%s; slots draft one by one", e.c_str());
    }
    if (pass_arena_ == nullptr) { ++pass_count_[2]; return false; }
    return true;
}

void MtpDrafter::round_take(RoundState& r) const {
    r.view = view_; r.cur = cur_; r.dirty_lo = dirty_lo_; r.dirty_hi = dirty_hi_;
    r.store_hi = store_hi_; r.store_lo = store_lo_; r.pend_tok = pend_tok_; r.pend_cell0 = pend_cell0_;
    r.xlist = xlist_; r.xpend = xpend_; r.n_xused = n_xused_; r.tier = tier_; r.tier2_recent = tier2_recent_;
    std::memcpy(r.view_count, view_count_, sizeof view_count_);
    r.rounds = rounds;
    r.ms_draft = ms_draft;
    r.ms_prefill = ms_prefill;
}

bool MtpDrafter::round_same(const RoundState& a, const RoundState& b) {
    return a.view == b.view && a.cur == b.cur && a.dirty_lo == b.dirty_lo && a.dirty_hi == b.dirty_hi &&
           a.store_hi == b.store_hi && a.store_lo == b.store_lo && a.pend_tok == b.pend_tok && a.pend_cell0 == b.pend_cell0 &&
           a.xlist == b.xlist && a.xpend == b.xpend && a.n_xused == b.n_xused && a.tier == b.tier &&
           a.tier2_recent == b.tier2_recent && std::memcmp(a.view_count, b.view_count, sizeof a.view_count) == 0 &&
           a.rounds == b.rounds;
}

bool MtpDrafter::round_put(const RoundState& r) {
    // the context rows filled since: unfilled again (their ids -1), their tokens out of the subset
    for (size_t i = r.xlist.size(); i < xlist_.size(); ++i) in_sub_[(size_t) xlist_[i]] = 0;
    for (int32_t t : xpend_) in_sub_[(size_t) t] = 0;
    for (int32_t t : r.xpend) in_sub_[(size_t) t] = 1;
    bool ok = n_xused_ <= r.n_xused ||
              cudaMemsetAsync(dvocab_ + xbase_ + r.n_xused, 0xff, (size_t) (n_xused_ - r.n_xused) * 4, cs_) == cudaSuccess;
    // st_'s table: the store held in place, or the working K/V's own
    ok = ok && cudaMemcpyAsync(st_.page_table, view_tabs_ + (size_t) (r.view ? r.cur + 1 : 0) * (size_t) st_.n_pages,
                               (size_t) st_.n_pages * 4, cudaMemcpyDeviceToDevice, cs_) == cudaSuccess;
    ok = ok && cudaStreamSynchronize(cs_) == cudaSuccess;
    view_ = r.view; cur_ = r.cur; dirty_lo_ = r.dirty_lo; dirty_hi_ = r.dirty_hi;
    store_hi_ = r.store_hi; store_lo_ = r.store_lo; pend_tok_ = r.pend_tok; pend_cell0_ = r.pend_cell0;
    xlist_ = r.xlist; xpend_ = r.xpend; n_xused_ = r.n_xused; tier_ = r.tier; tier2_recent_ = r.tier2_recent;
    std::memcpy(view_count_, r.view_count, sizeof view_count_);
    rounds = r.rounds;
    ms_put_back_ += (ms_draft - r.ms_draft) + (ms_prefill - r.ms_prefill);   // the discarded work, apart
    ms_draft = r.ms_draft;
    ms_prefill = r.ms_prefill;
    return ok;
}

bool MtpDrafter::keep_draft(const float* pr, int j, float cum_th, bool host) const {
    const float th = cum_th >= 0.0f ? cum_th : draft_cum_base();
    return rule_.on > 0.5f ? draft_rule_keep(pr, j, rule_) : draft_keep(DraftCumTable::Mtp, pr, j, host && host_th_ >= 0.0f ? host_th_ : th);
}

bool MtpDrafter::slots_run(const SlotDraft* s, int n, int32_t* outs, float* probs, int* nd, int* nh, int64_t* lim,
                           int* tier, std::string& err, int fault, bool shadow) {
    constexpr int D = kMtpChainMax;
    const int max_steps = std::min(max_t_ - 1, max_drafts_);
    std::memset(run_shape_, 0, sizeof run_shape_);
    fault_planted_ = false;
    probe_used_.clear();
    // draft_seq's and draft_rows's host steps, slot by slot: the store in place and its deferred rows, the cells, the
    // head's context rows the slot's picks add (the slot sees those filled so far), the tier and the chain graph
    std::vector<uint8_t>& by_host = run_host_;
    by_host.assign((size_t) n, 0);
    // the check's forced capture failure (--exp mtp_cond_fail_slot=k): the chain graph fails at slot k of the first
    // checked round whose host threshold is not slot 0's, slot 0 having taken it
    static const int fail_at = (int) exp_flag("mtp_cond_fail_slot", 0);
    static bool failed = false;
    const bool fail_here = shadow && !failed && fail_at > 0 && fail_at < n && !cond_off_ && host_th_ >= 0.0f &&
                           std::memcmp(&host_th_, &s[0].cum_th, sizeof(float)) != 0;
    for (int i = 0; i < n; ++i) {
        const SlotDraft& d = s[i];
        ++view_count_[0];
        if (!enter_view(d.id, err) || !flush(d.id, err)) return false;
        note_cells(d.p, d.p + d.T + max_t_ + 1);
        if (n_xcap_ > 0) {
            for (int t = 0; t <= d.a; ++t) ctx_note(d.tokens[t]);
            ctx_flush(cs_);
        }
        lim[i] = n_xused_;
        if (!tier2_.empty()) {
            for (int t = 0; t < d.T; ++t)
                if (d.tokens[t] >= 0 && d.tokens[t] < (int32_t) tier2_.size() && tier2_[(size_t) d.tokens[t]]) tier2_recent_ = 32;
            tier_ = tier2_recent_ > 0 ? 1 : 0;
            if (tier2_recent_ > 0) --tier2_recent_;
        }
        tier[i] = tier_;
        // draft_rows' chain graph for the slot: its device stops the chain by the slot's threshold while the host takes
        // the drafts its own threshold keeps; without it the host runs each step and the chain stops by the host's
        if (fail_here && i == fail_at) {
            failed = true;
            cond_off_ = true;   // as capture_cond's failure leaves it
            basalt::log::warn("basalt mtp", "slot pass check: the chain graph fails at slot %d (forced)", i);
        }
        by_host[(size_t) i] = cond_off_ || max_steps < 2 || !capture_cond(d.T, max_steps);
    }
    if (fault == 4) lim[0] = 0;   // the check's planted fault: slot 0 sees no context row
    // the last slot's written range, as its own draft_rows leaves it (a lone chain's view switch clears it)
    const int64_t dirty_lo = dirty_lo_, dirty_hi = dirty_hi_;
    const Clock::time_point t0 = Clock::now();
    int32_t* out = h_pout_;
    float* prob = (float*) (h_pout_ + kPassSlots);
    const int per = std::max(1, std::min(pass_slots_, kPassSlots));
    std::vector<int> orig((size_t) n);
    for (int i = 0; i < n; ++i) orig[(size_t) i] = i;
    const int64_t HCN = (int64_t) g_->hc * g_->n_embd;
    bool probe = false;
    // passes over the slots in turn, within the buffers; their picks to depth j of outs and probs
    auto passes = [&](const SlotDraft* ps, const int* po, int m, const int64_t* pl, const int* pt, int j, int f) {
        int count = 0;
        for (int i0 = 0; i0 < m;) {
            int i1 = i0, rows = 0;
            while (i1 < m && i1 - i0 < per && rows + ps[i1].T <= kPassRows) rows += ps[i1++].T;
            if (i1 == i0) {
                err = "mtp: a slot's window does not fit a pass";
                return -1;
            }
            if (!slot_pass(ps + i0, i1 - i0, po + i0, pl + i0, pt + i0, out, prob, err, i0 == 0 ? f : 0)) return -1;
            if (j == 0 && i0 == 0 && !shadow) run_launch_hook();
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            if (probe && i0 == 0) {   // the check's fault 5: the hidden projection slot 0's step consumed (its row 0)
                probe = false;
                probe_used_.resize((size_t) HCN);
                if (cudaMemcpy(probe_used_.data(), pb_.h2, (size_t) HCN * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = "mtp: reading the consumed step input failed";
                    return -1;
                }
            }
            for (int i = i0; i < i1; ++i) {
                outs[(size_t) po[i] * D + j] = out[i - i0];
                probs[(size_t) po[i] * D + j] = prob[i - i0];
            }
            ++count;
            i0 = i1;
        }
        return count;
    };
    if (passes(s, orig.data(), n, lim, tier, 0, fault) < 0) return false;
    for (int i = 0; i < n; ++i) nd[i] = 1;
    // the chains: each slot goes on while its cap allows and the rule its chain stops by keeps its last draft, with the
    // context limit and tier of its first draft (a chain adds no context row); a depth of several slots in passes, a
    // single slot on its own step graphs
    auto cap_of = [&](int i) { return s[i].cap > 0 ? std::min(max_steps, s[i].cap) : max_steps; };
    auto goes_on = [&](int i, int j) { return keep_draft(probs + (size_t) i * D, j, s[i].cum_th, by_host[(size_t) i] != 0); };
    std::vector<int> live;
    for (int i = 0; i < n; ++i)
        if (cap_of(i) > 1 && goes_on(i, 0)) live.push_back(i);
    std::vector<SlotDraft> cs;
    std::vector<int64_t> cl;
    std::vector<int> ct;
    for (int j = 1; !live.empty(); ++j) {
        if (live.size() == 1) {
            const int i = live[0];
            if (!chain_on_steps(s[i], i, j, cap_of(i), tier[i], lim[i], by_host[(size_t) i] != 0, outs + (size_t) i * D,
                                probs + (size_t) i * D, nd[i], err))
                return false;
            ++run_shape_[1];
            if (i != n - 1) ++run_shape_[3];
            ++chain_count_[4];
            break;
        }
        const int m = (int) live.size();
        cs.assign((size_t) m, SlotDraft{});
        cl.resize((size_t) m);
        ct.resize((size_t) m);
        for (int k = 0; k < m; ++k) {
            const int i = live[(size_t) k];
            SlotDraft& c = cs[(size_t) k];
            c.id = s[i].id; c.T = 1; c.a = 0; c.tokens = outs + (size_t) i * D + (j - 1); c.p = s[i].p + s[i].a + j;
            c.R_rows = pb_.carry + (size_t) i * HCN;
            cl[(size_t) k] = lim[i];
            ct[(size_t) k] = tier[i];
        }
        if (fault == 5 && j == 1 && live[0] == 0) {
            // the check's planted fault: slot 0's step input another slot's residual, planted when the step's hidden
            // projection of it differs from that of slot 0's own; the projection the step consumes is read after it
            std::vector<float> sub((size_t) HCN);
            probe_own_.resize((size_t) HCN);
            auto hidden = [&](const float* R, std::vector<float>& h) {
                record_hidden(R, 1, xq2_, cs_);
                return cudaMemcpyAsync(h.data(), h2_, (size_t) HCN * 4, cudaMemcpyDeviceToHost, cs_) == cudaSuccess &&
                       cudaStreamSynchronize(cs_) == cudaSuccess;
            };
            if (!hidden(pb_.carry, probe_own_) || !hidden(pb_.carry + (size_t) live[1] * HCN, sub)) {
                err = "mtp: reading the step inputs failed";
                return false;
            }
            fault_planted_ = std::memcmp(probe_own_.data(), sub.data(), (size_t) HCN * 4) != 0;
            cs[0].R_rows = pb_.carry + (size_t) live[1] * HCN;
            probe = true;
        }
        const int np = passes(cs.data(), live.data(), m, cl.data(), ct.data(), j, 0);
        if (np < 0) return false;
        ++run_shape_[0];
        if (np > 1) ++run_shape_[2];
        ++chain_count_[m <= 2 ? 0 : m <= 4 ? 1 : m <= 8 ? 2 : 3];
        std::vector<int> next;
        for (int i : live) {
            nd[i] = j + 1;
            if (j + 1 < cap_of(i) && goes_on(i, j)) next.push_back(i);
        }
        if (fault == 6 && j == 1) {   // the planted failure, once two slots of different stores each hold two drafts
            int held = 0;
            for (int k = 0; k < m && held < 2; ++k)
                if (nd[live[(size_t) k]] >= 2 && (held == 0 || s[live[(size_t) k]].id != s[live[0]].id)) ++held;
            if (held >= 2) {
                err = "mtp: the check's planted failure after a chain depth";
                fault_planted_ = true;
                return false;
            }
        }
        live.swap(next);
    }
    // the drafts each slot's host takes: draft_rows' host goes on while its threshold keeps the last draft and the
    // device made the next (on the step graphs the device makes what the host asks for)
    for (int i = 0; i < n; ++i) {
        int h = 1;
        if (by_host[(size_t) i]) h = nd[i];
        else
            while (h < nd[i] && keep_draft(probs + (size_t) i * D, h - 1, s[i].cum_th, true)) ++h;
        nh[i] = h;
    }
    // the round ends as the last slot's draft_rows leaves it: its store in place and its tier
    if (!enter_view(s[n - 1].id, err)) return false;
    dirty_lo_ = dirty_lo;
    dirty_hi_ = dirty_hi;
    tier_ = tier[n - 1];
    ms_draft += ms_since(t0);
    rounds += n;
    return true;
}

bool MtpDrafter::chain_on_steps(const SlotDraft& d, int i, int j, int cap, int tier, int64_t lim, bool by_host, int32_t* dr,
                                float* pr, int& nd, std::string& err) {
    using namespace basalt::kernels;
    const int64_t HCN = (int64_t) g_->hc * g_->n_embd, NH = g_->n_head;
    // the carried rows, the step rows
    if (i < 0 || i >= kPassSlots || j < 1 || cap > std::min(max_t_ - 1, kMtpChainMax)) {
        err = "mtp: a chain's steps past their buffers";
        return false;
    }
    if (!enter_view(d.id, err)) return false;
    tier_ = tier;
    // the head reads every filled context row: the ones filled after this slot's turn unfilled for its steps
    const bool unfill = lim < n_xused_;
    if (unfill && cudaMemsetAsync(dvocab_ + xbase_ + lim, 0xff, (size_t) (n_xused_ - lim) * 4, cs_) != cudaSuccess) {
        err = "mtp: hiding the later context rows failed";
        return false;
    }
    // the step graphs' inputs: the hidden branch of the carried residual (what the previous step's fork computes),
    // the previous draft, the step row, the records of each step's cell
    record_hidden(pb_.carry + (size_t) i * HCN, 1, xq2_, cs_);
    if (cudaMemcpyAsync(tok_, &dr[j - 1], 4, cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
        cudaMemsetAsync(row_ + 1, 0, 4, cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "mtp: staging a chain's step failed";
        return false;
    }
    for (int k = j; k < cap; ++k) {
        const int row = max_t_ + k - 1;
        const int64_t cell = d.p + d.a + k;
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell + rope_off();
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int k = j; k < cap && keep_draft(pr, k - 1, d.cum_th, by_host); ++k) {
        if (!capture_step(k, err)) return false;
        ((volatile int32_t*) h_out_)[k] = -1;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (cudaGraphLaunch(step_exec_[tier_][k], cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        dr[k] = ((volatile int32_t*) h_out_)[k];
        basalt::platform::load_fence();
        pr[k] = ((volatile float*) h_prob_)[k];
        nd = k + 1;
    }
    if (unfill && (cudaMemcpyAsync(dvocab_ + xbase_ + lim, xlist_.data() + lim, (size_t) (n_xused_ - lim) * 4,
                                   cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
                   cudaStreamSynchronize(cs_) != cudaSuccess)) {
        err = "mtp: filling the later context rows again failed";
        return false;
    }
    return true;
}

bool MtpDrafter::slots_one_by_one(const SlotDraft* s, int n, int64_t* lim, int* tier, int* made, const uint8_t* host_mode,
                                   std::string& err) {
    // draft_seq per slot with the setters the session's loop gives it; they are left as that loop leaves them.  A
    // failure leaves the slots before it drafted.
    for (int i = 0; i < n; ++i) {
        const SlotDraft& d = s[i];
        cum_th_ = d.cum_th;
        draft_cap_ = d.cap;
        ple_ss_ = d.ple;
        int nd = 0;
        if (host_mode) cond_off_ = host_mode[i] != 0;
        const bool ok = draft_seq(d.id, d.R_rows, d.T, d.tokens, d.p, d.a, d.drafts, err, d.probs, d.n_drafts ? d.n_drafts : &nd);
        draft_cap_ = 0;
        if (!ok) return false;
        if (made) {   // the drafts the device made, once its chain has ended
            if (cs_busy_) {
                if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "mtp: its stream failed"; return false; }
                cs_busy_ = false;
            }
            const int max_steps = std::min(max_t_ - 1, max_drafts_);
            int k = 0;
            while (k < max_steps && ((volatile int32_t*) h_out_)[k] >= 0) ++k;
            made[i] = k;
        }
        if (lim) lim[i] = n_xused_;
        if (tier) tier[i] = tier_;
    }
    return true;
}

bool MtpDrafter::slots_publish(const SlotDraft* s, int n, const int32_t* outs, const float* probs, const int* nd,
                               const int* nh, std::string& err, bool shadow) {
    constexpr int D = kMtpChainMax;
    const int max_steps = std::min(max_t_ - 1, max_drafts_);
    const SlotDraft& z = s[n - 1];
    const int nz = nd[n - 1];
    const int32_t* zo = outs + (size_t) (n - 1) * D;
    const float* zp = probs + (size_t) (n - 1) * D;
    // the device copies first: nothing is published unless they land (the last slot's last step's pick)
    if (cudaMemcpyAsync(tok_, &zo[nz - 1], 4, cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
        cudaMemcpyAsync(out_ids_, &zo[nz - 1], 4, cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
        cudaMemcpyAsync(probs_, &zp[nz - 1], 4, cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
        cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "mtp: publishing the last slot's drafts failed";
        return false;
    }
    // per slot as its draft_rows: the drafts, then the PLE rows of its window pick, of each draft a further step
    // followed, and of its last draft when the rule keeps it (each slot's own two-token history); none for the check's
    // shadow run
    for (int i = 0; i < n; ++i) {
        const SlotDraft& d = s[i];
        const int32_t* o = outs + (size_t) i * D;
        const float* q = probs + (size_t) i * D;
        const int h = nh[i];
        for (int j = 0; j < max_t_ - 1; ++j) {
            d.drafts[j] = j < h ? o[j] : 0;
            if (d.probs) d.probs[j] = j < h ? q[j] : 0.0f;
        }
        if (d.n_drafts) *d.n_drafts = h;
        SessionState* const pss = d.ple ? d.ple : ss_;
        if (shadow || pss == nullptr || !pss->ple.ready() || pss->ple.table == nullptr) continue;
        int32_t prev[2] = {pss->ple_prev[0], pss->ple_prev[1]};
        auto prefetch = [&](int32_t tok) {
            if (tok < 0) return;
            uint32_t rows16[basalt::kernels::PLE_N_HEADS];
            basalt::kernels::ngram_rows(&tok, prev, 1, pss->ple.consts, rows16);
            prev[0] = prev[1];
            prev[1] = tok;
            pss->ple.table->prefetch_rows(rows16);
        };
        prefetch(d.tokens[d.a]);
        for (int j = 0; j + 1 < h; ++j) prefetch(o[j]);
        const int cap = d.cap > 0 ? std::min(max_steps, d.cap) : max_steps;
        const bool more = keep_draft(q, h - 1, d.cum_th, true);
        if (more && h == nd[i] && h < cap) prefetch(o[h - 1]);   // the host asked for a step the device did not make
        if (more) prefetch(o[h - 1]);
    }
    // what the last slot's draft_rows leaves for the readers of the drafter's outputs: its round records, its picks in
    // the mapped outputs (the later ones not made), a chain of its cap's steps
    h_row_[0] = z.a;
    h_row_[1] = 0;
    const float zth = z.cum_th >= 0.0f ? z.cum_th : draft_cum_base();
    std::memcpy(&h_row_[3], &zth, sizeof(float));
    std::memcpy(&h_row_[4], &rule_, sizeof(DraftRule));
    h_row_[4 + kDraftRuleWords] = z.cap > 0 ? z.cap : 0;
    for (int j = 0; j < max_steps; ++j) ((volatile int32_t*) h_out_)[j] = -1;
    for (int j = 0; j < nz; ++j) ((volatile float*) h_prob_)[j] = zp[j];
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int j = 0; j < nz; ++j) ((volatile int32_t*) h_out_)[j] = zo[j];
    chain_steps_ = z.cap > 0 ? std::min(max_steps, z.cap) : max_steps;
    return true;
}

bool MtpDrafter::die(const std::string& err) {
    if (!dead_) basalt::log::error("basalt mtp", "%s; the drafter stops", err.c_str());
    dead_ = true;
    return false;
}

bool MtpDrafter::draft_slots(const SlotDraft* s, int n, std::string& err, int check) {
    if (dead_) { err = kDeadMsg; return false; }
    const OnDevice on_device(device_);
    if (cs_busy_) {
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        cs_busy_ = false;
    }
    // what the passes, the steps or the check wrote is not known after a failure: no MTP store is read again
    try {
        if (check > 0) {
            if (slot_check(s, n, err, check)) return true;
            const bool planted = planted_failure_;
            die(err.empty() ? std::string("mtp: the slot pass check failed") : err);
            if (check == 6 && planted) refusal_line(s[0]);
            else if (check == 6) basalt::log::error("basalt mtp", "slot pass check: the failure was not the planted one");
            return false;
        }
        const size_t D = kMtpChainMax;
        std::vector<int32_t> outs((size_t) n * D);
        std::vector<float> probs((size_t) n * D);
        std::vector<int> nd((size_t) n), nh((size_t) n);
        std::vector<int64_t> lim((size_t) n);
        std::vector<int> tier((size_t) n);
        if (slots_run(s, n, outs.data(), probs.data(), nd.data(), nh.data(), lim.data(), tier.data(), err, 0, false) &&
            slots_publish(s, n, outs.data(), probs.data(), nd.data(), nh.data(), err, false)) {
            ++pass_count_[0];
            bool short_host = false;
            for (int i = 0; i < n; ++i) {
                pass_count_[1] += (uint64_t) nh[(size_t) i];
                pass_host_[1] += (uint64_t) (nd[(size_t) i] - nh[(size_t) i]);
                short_host = short_host || nh[(size_t) i] < nd[(size_t) i];
            }
            pass_host_[0] += short_host;
            return true;
        }
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
    }
    return die(err.empty() ? std::string("mtp: the slot pass failed") : err);
}

void MtpDrafter::refusal_line(const SlotDraft& d) {
    // after the check's planted failure: a later draft, store use, store copy and prefill of the slot are refused
    std::string e1, e2, e3, e4;
    std::vector<int32_t> drafts((size_t) max_t_);
    int nd = 0;
    const bool draft = draft_seq(d.id, d.R_rows, d.T, d.tokens, d.p, d.a, drafts.data(), e1, nullptr, &nd);
    const bool use = use_store(d.id, e2);
    const bool copy = can_copy_store(d.id, 1) || copy_store(d.id, d.id, 1, e3);   // from == to: nothing moves
    const bool fill = prefill_cur(d.R_rows, d.tokens, 1, d.p, e4);
    const bool refused = !draft && !use && !copy && !fill && e1 == kDeadMsg && e2 == kDeadMsg && e3 == kDeadMsg &&
                         e4 == kDeadMsg;
    if (refused)
        basalt::log::info("basalt mtp", "after the planted failure: a draft, a store use, a store copy and a prefill "
                          "refused");
    else
        basalt::log::error("basalt mtp", "after the planted failure: draft %d, store use %d, store copy %d, prefill %d "
                           "went on", (int) draft, (int) use, (int) copy, (int) fill);
}

bool MtpDrafter::slot_pass(const SlotDraft* s, int n, const int* orig, const int64_t* lim, const int* tier, int32_t* out,
                           float* prob, std::string& err, int fault) {
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const cudaStream_t cs = cs_;
    const int64_t N = g.n_embd, HC = g.hc, HCN = HC * N, K = ss.k, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes sh = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const int64_t np = st_.n_pages;
    const int P = pass_width(max_t_);
    const size_t qA = native_q8_1_bytes((int) (NH * HD), 1);
    std::vector<int> r0((size_t) n + 1, 0);
    for (int i = 0; i < n; ++i) r0[(size_t) i + 1] = r0[(size_t) i] + s[i].T;
    const int R = r0[(size_t) n];
    // the buffers hold kPassSlots slots, kPassRows rows and kPassSlots carried rows
    bool fits = n >= 1 && n <= kPassSlots && R <= kPassRows;
    for (int i = 0; fits && i < n; ++i)
        fits = s[i].T >= 1 && s[i].a >= 0 && s[i].a < s[i].T && orig[i] >= 0 && orig[i] < kPassSlots;
    if (!fits) {
        err = "mtp: a slot pass past its buffers";
        return false;
    }
    try {
        // ---- the rows' tokens, step records and positions (draft_rows's), and their residuals
        {
            std::vector<int32_t> rec((size_t) R * (size_t) (1 + 4 + NH));
            int32_t* tk = rec.data();
            int32_t* stp = tk + R;
            int32_t* ps = stp + 4 * (int64_t) R;
            for (int i = 0; i < n; ++i) {
                const int32_t off = (size_t) s[i].id < rope_off_.size() ? rope_off_[(size_t) s[i].id] : 0;
                for (int t = 0; t < s[i].T; ++t) {
                    const int r = r0[(size_t) i] + t;
                    const int64_t cell = s[i].p + t;
                    tk[r] = s[i].tokens[t];
                    stp[r * 4 + 0] = (int32_t) cell;
                    stp[r * 4 + 1] = (int32_t) (cell + 1);
                    stp[r * 4 + 2] = (int32_t) ((cell + 1) / 4);
                    stp[r * 4 + 3] = (int32_t) (cell + 1);
                    for (int64_t h = 0; h < NH; ++h) ps[r * NH + h] = (int32_t) cell + off;
                }
            }
            if (cudaMemcpyAsync(pb_.tok, tk, (size_t) R * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(pb_.step, stp, (size_t) R * 16, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(pb_.pos, ps, (size_t) (R * NH) * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                err = "mtp: the slot pass's records upload failed";
                return false;
            }
            for (int i = 0; i < n; ++i)
                if (cudaMemcpyAsync(pb_.Rin + (size_t) r0[(size_t) i] * HCN, s[i].R_rows, (size_t) s[i].T * HCN * sizeof(float),
                                    cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                    err = "mtp: staging the window rows failed";
                    return false;
                }
        }
        // ---- the two input branches over every row
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(pb_.tok, R, pb_.emb, cs);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, pb_.tok, R, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), pb_.emb, cs);
        }
        for (int c0 = 0; c0 < R; c0 += 8) {
            const int nc = std::min(8, R - c0);
            native_qsa_rms_norm_weighted(pb_.emb + (size_t) c0 * N, f32("pre_fc_norm_embedding.weight"), pb_.en + (size_t) c0 * N,
                                         (int) N, nc, EPS, cs);
            native_quantize_q8_1(pb_.en + (size_t) c0 * N, pb_.xq, (int) N, nc, cs);
            native_mmvq(GGML_Q8_0, q8("fc_embedding.weight"), pb_.xq, pb_.e2 + (size_t) c0 * N, (int) N, (int) N, nc, cs);
        }
        for (int c0 = 0; c0 < R; c0 += 8)   // the hidden branch (record_hidden), its norm per row of hc x n_embd
            native_qsa_rms_norm_weighted(pb_.Rin + (size_t) c0 * HCN, f32("pre_fc_norm_hidden.weight"), pb_.hn + (size_t) c0 * HCN,
                                         (int) HCN, std::min(8, R - c0), EPS, cs);
        for (int64_t c0 = 0; c0 < (int64_t) R * HC; c0 += 8) {
            const int nc = (int) std::min<int64_t>(8, (int64_t) R * HC - c0);
            native_quantize_q8_1(pb_.hn + (size_t) c0 * N, pb_.xq, (int) N, nc, cs);
            native_mmvq(GGML_Q8_0, q8("fc_hidden.weight"), pb_.xq, pb_.h2 + (size_t) c0 * N, (int) N, (int) N, nc, cs);
        }
        add_streams_broadcast(pb_.h2, pb_.e2, pb_.R, N, (int) HC, R, cs);
        // ---- the attention hyper-connection, per slot as its round reads it (one row: the per-row read)
        for (int i = 0; i < n; ++i) {
            const int a0 = r0[(size_t) i], T = s[i].T;
            std::vector<FusedGrArgs> fa((size_t) T);
            for (int t = 0; t < T; ++t) {
                const int r = a0 + t;
                fa[t].R = pb_.R + (size_t) r * HCN; fa[t].R_out = pb_.R + (size_t) r * HCN; fa[t].apply = false;
                fa[t].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                fa[t].w_down = hc("attn_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = hc("attn_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = pb_.lo + (size_t) r * g.hc_lr; fa[t].rs = pb_.rs + (size_t) r * HC;
                fa[t].inject_out = pb_.inj + (size_t) r * HC; fa[t].mixed = pb_.mixed + (size_t) r * N;
            }
            if (T == 1)
                gr_read(fa[0].R, fa[0].w_norm, fa[0].w_down, fa[0].w_up, fa[0].w_inject, EPS, gs, ss.block.gr, fa[0].mixed,
                        fa[0].inject_out, cs);
            else
                fused_gr_read_multi(fa.data(), T, xn_, cs);
        }
        // ---- K and V over every row, appended into each slot's store through its page table
        for (int c0 = 0; c0 < R; c0 += 8) {
            const int nc = std::min(8, R - c0);
            native_quantize_q8_1(pb_.mixed + (size_t) c0 * N, pb_.xq, (int) N, nc, cs);
            native_mmvq(GGML_Q8_0, q8("self_attn.k_proj.weight"), pb_.xq, pb_.kcur + (size_t) c0 * NKV * HD, (int) N,
                        (int) (NKV * HD), nc, cs);
            native_mmvq(GGML_Q8_0, q8("self_attn.v_proj.weight"), pb_.xq, pb_.vcur + (size_t) c0 * NKV * HD, (int) N,
                        (int) (NKV * HD), nc, cs);
        }
        for (int i = 0; i < n; ++i) {
            const int a0 = r0[(size_t) i];
            QsaDecKvPost kp;
            kp.kcur = pb_.kcur + (size_t) a0 * NKV * HD; kp.vcur = pb_.vcur + (size_t) a0 * NKV * HD;
            kp.pos_k = pb_.pos + (size_t) a0 * NH; kp.pos_stride = (int) NH;
            kp.k_norm = f32("self_attn.k_norm.weight"); kp.steps = pb_.step + (size_t) a0 * 4;
            kp.k_q = st_.k_q; kp.v_q = st_.v_q; kp.k_scale = st_.k_scale; kp.v_scale = st_.v_scale;
            kp.page_table = view_tabs_ + (size_t) (s[i].id + 1) * (size_t) np; kp.host = st_.host; kp.eps = EPS;
            if (fault == 3 && i == 0) continue;   // the check's planted fault: a slot's appends left out
            qsa_dec_kv_post(kp, s[i].T, sh, rope_scaling(), cs);
        }
        // ---- the draft rows: each slot's row a goes on in place (its residual and injection), its mixed row next to the
        // other slots' for the query projection
        auto Rd = [&](int i) { return pb_.R + (size_t) (r0[(size_t) i] + s[i].a) * HCN; };
        for (int i = 0; i < n; ++i) {
            const int r = r0[(size_t) i] + s[i].a;
            if (cudaMemcpyAsync(pb_.mixedf + (size_t) i * N, pb_.mixed + (size_t) r * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "mtp: taking the draft rows failed";
                return false;
            }
        }
        for (int c0 = 0; c0 < n; c0 += 8) {   // the query projection
            const int nc = std::min(8, n - c0);
            native_quantize_q8_1(pb_.mixedf + (size_t) c0 * N, pb_.xq, (int) N, nc, cs);
            native_mmvq(GGML_Q8_0, q8("self_attn.q_proj.weight"), pb_.xq, pb_.qfull + (size_t) c0 * NH * 2 * HD, (int) N,
                        (int) (NH * 2 * HD), nc, cs);
        }
        QsaAttnPools pools = qsa_attn_pools(st_);
        for (int i = 0; i < n; ++i) {   // the query's norm and RoPE, then attention over the slot's store
            const int r = r0[(size_t) i] + s[i].a;
            QsaDecQPost qp;
            qp.q_full = pb_.qfull + (size_t) i * NH * 2 * HD; qp.qcur = pb_.qcur + (size_t) i * NH * HD;
            qp.pos_q = pb_.pos + (size_t) r * NH; qp.q_norm = f32("self_attn.q_norm.weight"); qp.eps = EPS;
            qsa_dec_q_post(qp, 1, sh, rope_scaling(), cs);
            pools.page_table = view_tabs_ + (size_t) (s[i].id + 1) * (size_t) np;
            qsa_dec_attn(pb_.qcur + (size_t) i * NH * HD, pools, ident_, pb_.step + (size_t) r * 4, cap_, sh, attn_scratch_,
                         pb_.attn + (size_t) i * NH * HD, 1, cs, pb_.qfull + (size_t) i * NH * 2 * HD,
                         pb_.attn32 + (size_t) i * NH * HD, (void*) (pb_.xqf + (size_t) i * qA), nullptr, false);
        }
        for (int c0 = 0; c0 < n; c0 += 8)
            native_mmvq(GGML_Q8_0, q8("self_attn.o_proj.weight"), pb_.xqf + (size_t) c0 * qA, pb_.bo + (size_t) c0 * N,
                        (int) (NH * HD), (int) N, std::min(8, n - c0), cs);
        // ---- the MLP hyper-connection (the attention write, then the per-row read)
        for (int i = 0; i < n; ++i) {
            float* Rr = Rd(i);
            gr_write(Rr, pb_.bo + (size_t) i * N, pb_.inj + (size_t) (r0[(size_t) i] + s[i].a) * HC, gs, Rr, cs);
            gr_read(Rr, f32("mlp_hyper_connection.hc_norm.weight"), hc("mlp_hyper_connection.input_mix_weight_down.weight"),
                    hc("mlp_hyper_connection.input_mix_weight_up.weight"), bf16("mlp_hyper_connection.block_inject_weight.weight"),
                    EPS, gs, ss.block.gr, pb_.mixedf + (size_t) i * N, pb_.inj2 + (size_t) i * HC, cs);
        }
        // ---- MoE in passes of the experts' buffers: router per row, the resident experts, the shared expert, the
        // combine and the write
        NativeSharedWeights nsw;
        nsw.gate_type = GGML_Q8_0; nsw.gate_data = q8("mlp.shared_expert.gate_proj.weight");
        nsw.up_type = GGML_Q8_0; nsw.up_data = q8("mlp.shared_expert.up_proj.weight");
        nsw.down_type = GGML_Q8_0; nsw.down_data = q8("mlp.shared_expert.down_proj.weight");
        nsw.q8_1 = xq_;
        const SForm none{};
        for (int c0 = 0; c0 < n; c0 += P) {
            const int nc = std::min(P, n - c0);
            for (int t = 0; t < nc; ++t) {
                const float* x = pb_.mixedf + (size_t) (c0 + t) * N;
                bf16_gemv_fp32_mmvf(x, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N, (int) g.n_expert, cs);
                if (native_router_supported(g.n_expert, K) && g.norm_topk)
                    native_router(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, (int) g.n_expert, (int) K, cs);
                else
                    router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs, g.norm_topk);
            }
            moe_group_resident(ids_, (int) (nc * K), (int) K, experts_, (int64_t) basalt::kernels::cpu::q2_blob_bytes(g.n_embd, g.n_ff),
                               grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            quantize_q8_0_scaled(pb_.mixedf + (size_t) c0 * N, hit_xq_, hit_xs_, (int64_t) nc * N, cs);
            moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) nc * K, (int64_t) nc * K, hit_xq_,
                           hit_xs_, hit_scratch_, parts_, cs);
            for (int t = 0; t < nc; ++t) {
                const size_t i = (size_t) (c0 + t);
                shared_expert(nullptr, nullptr, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr, none,
                              nullptr, nullptr, nullptr, bf16("mlp.shared_expert_gate.weight"), sh_scratch_, pb_.shared + i * N,
                              N, g.n_ff, 32, cs, pb_.mixedf + i * N, &nsw);
                native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, pb_.shared + i * N, pb_.y + i * N, N, K, cs);
                gr_write(Rd((int) i), pb_.y + i * N, pb_.inj2 + i * HC, gs, Rd((int) i), cs);
            }
        }
        // ---- the final mixer per row; the draft row's final residual carried to the slot's next chain step
        for (int i = 0; i < n; ++i) {
            gr_read(Rd(i), f32("hyper_connection_mixer.hc_norm.weight"),
                    hc("hyper_connection_mixer.input_mix_weight_down.weight"),
                    hc("hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, EPS, gs, ss.block.gr,
                    pb_.sample + (size_t) i * N, dummy_inj_, cs);
            if (cudaMemcpyAsync(pb_.carry + (size_t) orig[i] * HCN, Rd(i), (size_t) HCN * 4, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "mtp: carrying the draft rows failed";
                return false;
            }
        }
        // ---- the head, per tier over that tier's rows: the subset's W8A8 rows, the context rows a slot does not see
        // yet masked as unfilled ones, the pick and its probability
        for (int k = 0; k < 2; ++k) {
            std::vector<int> rows;
            for (int i = 0; i < n; ++i)
                if (tier[i] == k) rows.push_back(i);
            if (rows.empty()) continue;
            const int64_t nv = k == 0 ? n_tier1_ : n_dvocab_;
            const bool all = (int) rows.size() == n;
            for (size_t j = 0; !all && j < rows.size(); ++j)
                if (cudaMemcpyAsync(pb_.hs + j * N, pb_.sample + (size_t) rows[j] * N, (size_t) N * 4, cudaMemcpyDeviceToDevice,
                                    cs) != cudaSuccess) {
                    err = "mtp: grouping the head rows failed";
                    return false;
                }
            const float* xs = all ? pb_.sample : pb_.hs;
            for (int c0 = 0; c0 < (int) rows.size(); c0 += P) {
                const int nc = std::min(P, (int) rows.size() - c0);
                w8a8_quantize(xs + (size_t) c0 * N, xq_, (int) N, nc, cs);
                i8p_head_rows(head_->i8p(), (int) N, (int) n_vocab_, dvocab_, (int) nv, xq_, nc, head_logits_, cs);
                if (n_xcap_ > 0)
                    for (int t = 0; t < nc; ++t) {
                        float* y = head_logits_ + (size_t) t * (size_t) nv + (size_t) xbase_;
                        q5k_head_mask_unmapped(y, dvocab_ + xbase_, (int) n_xcap_, cs);
                        const int row_slot = rows[(size_t) (c0 + t)];
                        const int64_t seen = lim[row_slot];
                        if (seen < n_xused_) q5k_head_mask_unmapped(y + seen, neg_ids_, (int) (n_xused_ - seen), cs);
                    }
                // one tier's picks (rows not in slot order) land past the slots and are put in place below
                int32_t* o = pb_.out + (all ? 0 : kPassSlots) + c0;
                float* q = pb_.prob + (all ? 0 : kPassSlots) + c0;
                if (!sample_greedy_top_prob(head_logits_, nc, (int) nv, dvocab_, (int*) o, q, cs)) {
                    SamplerParams sp;
                    sp.greedy = true;
                    sp.temperature = 0.0f;
                    sample_tokens(head_logits_, nc, (int) nv, nullptr, 0, sp, (int*) o, cs);
                    row_top_prob(head_logits_, nc, (int) nv, (int*) o, q, cs);
                    map_ids((int*) o, dvocab_, nc, cs);
                }
            }
            if (!all)
                for (size_t j = 0; j < rows.size(); ++j)
                    if (cudaMemcpyAsync(pb_.out + rows[j], pb_.out + kPassSlots + j, 4, cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
                        cudaMemcpyAsync(pb_.prob + rows[j], pb_.prob + kPassSlots + j, 4, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                        err = "mtp: the slot pass's picks failed";
                        return false;
                    }
        }
        if (cudaMemcpyAsync(out, pb_.out, (size_t) n * 4, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaMemcpyAsync(prob, pb_.prob, (size_t) n * 4, cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
            err = "mtp: reading the slot pass's drafts failed";
            return false;
        }
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

bool MtpDrafter::slot_check(const SlotDraft* s0, int n, std::string& err, int mode) {
    // The passes (the shadow: their outputs into copies, no PLE rows, no launch hook) from a start in which every cell
    // either path may write holds a pattern, then draft_seq slot by slot (the reference, which the run goes on from)
    // from the untouched start.  The shadow's pages must equal its start with the cells the reference wrote taken from
    // the reference (a cell one path leaves unwritten differs); the reference's must equal the untouched start outside
    // the cells it wrote.  mode 2: every other round on the head's tier 1 (forced before both paths); 3-6: a planted
    // fault, counted with the ones the check catches (5 and 6 with every slot's threshold 0, the host's the slots' and
    // every cap the chain's limit on both paths, so every slot reaches the first chain step; 6 stops the drafter).
    // Every third round the passes take three slots each.
    static uint64_t checked = 0;
    const uint64_t round_no = checked++;
    if (mode == 2 && (round_no & 1) != 0) tier2_recent_ = std::max(tier2_recent_, n);
    int fault = mode >= 3 ? mode : 0;
    check_mode_ = mode;
    planted_failure_ = false;
    const int max_steps = std::min(max_t_ - 1, max_drafts_);
    // a round in which the fault cannot be planted is counted and said once
    auto unplanted = [&](const char* why) {
        ++check_fault_[0];
        static bool said = false;
        if (!said) basalt::log::warn("basalt mtp", "slot pass check: fault %d not planted (%s)", fault, why);
        said = true;
    };
    std::vector<SlotDraft> sv(s0, s0 + n);
    if (fault >= 5) {
        for (SlotDraft& d : sv) { d.cum_th = 0.0f; d.cap = 0; }
        const char* why = max_steps < 2 ? "no chain step" : !chains_ok(sv.data(), n) ? "the passes do not take the chains" : nullptr;
        if (why != nullptr) {   // the round unfaulted
            unplanted(why);
            sv.assign(s0, s0 + n);
            fault = 0;
        }
    }
    // 5 and 6: the host waits by the slots' threshold too, so that both paths chain alike whichever graphs they run
    struct HostTh {
        float& th;
        const float was;
        ~HostTh() { th = was; }
    } host_back{host_th_, host_th_};
    if (fault >= 5) host_th_ = -1.0f;
    const SlotDraft* s = sv.data();
    const basalt::kernels::QsaShapes sh = shapes_of(*g_);
    const int64_t ps = sh.page_size, heads = sh.n_head_kv;
    struct Pg { int id; int64_t page; };   // a store's page by its cell index / ps
    struct Span { int id; int64_t lo, hi; };   // cells [lo, hi) either path may write
    std::vector<Pg> pgs;
    std::vector<Span> spans, deferred((size_t) n);
    for (int i = 0; i < n; ++i) {
        const SlotDraft& d = s[i];
        const int cap = d.cap > 0 ? std::min(max_steps, d.cap) : max_steps;
        const int64_t ke = kept_end(d.id), c0 = ke >= 0 ? pend_cell0_[(size_t) d.id] : d.p;
        deferred[(size_t) i] = {d.id, c0, ke >= 0 ? ke : c0};
        if (ke >= 0) spans.push_back({d.id, c0, ke});   // the deferred rows
        spans.push_back({d.id, d.p, d.p + d.T});        // the window
        if (cap > 1) spans.push_back({d.id, d.p + d.a + 1, d.p + d.a + cap});   // the chain's steps
        const int64_t hi = std::max({ke, d.p + d.T, d.p + d.a + cap});
        for (int64_t pg = std::min(c0, d.p) / ps; pg <= (hi - 1) / ps; ++pg) pgs.push_back({d.id, pg});
    }
    size_t pb = 0, at_arr[4] = {};
    for (int a = 0; a < 4; ++a) { at_arr[a] = pb; pb += (size_t) view_pb_[a]; }
    auto page_of = [&](int id, int64_t pg) {
        for (size_t k = 0; k < pgs.size(); ++k)
            if (pgs[k].id == id && pgs[k].page == pg) return k;
        return pgs.size();
    };
    auto pages = [&](std::vector<uint8_t>& img, bool write) {   // on cs_, drained before anything reads them
        img.resize(pgs.size() * pb);
        for (size_t k = 0; k < pgs.size(); ++k)
            for (int a = 0; a < 4; ++a) {
                uint8_t* dev = store_at(pgs[k].id, a, pgs[k].page % store_ring_[(size_t) pgs[k].id]);
                uint8_t* host = img.data() + k * pb + at_arr[a];
                if (cudaMemcpyAsync(write ? dev : host, write ? host : dev, (size_t) view_pb_[a],
                                    write ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, cs_) != cudaSuccess)
                    return false;
            }
        return cudaStreamSynchronize(cs_) == cudaSuccess;
    };
    // what a reader of the drafter sees after the round: the mapped picks and their probabilities, the round record
    // with its rule and cap, the chain's steps, where draft_more stops, the device's pick
    auto pub = [&](std::vector<int32_t>& v) {
        v.clear();
        int valid = 0;
        for (int j = 0; j < max_steps; ++j) {
            const int32_t t = ((volatile int32_t*) h_out_)[j];
            v.push_back(t);
            if (t >= 0 && valid == j) ++valid;
        }
        for (int j = 0; j < valid; ++j) {
            const float p = ((volatile float*) h_prob_)[j];
            int32_t w = 0;
            std::memcpy(&w, &p, 4);
            v.push_back(w);
        }
        for (int j = 0; j < 5 + kDraftRuleWords; ++j) v.push_back(h_row_[j]);
        v.push_back(chain_steps_);
        int32_t more[kMtpChainMax + 1] = {};
        float mp[kMtpChainMax + 1] = {};
        v.push_back(draft_more(1, more, mp));
        int32_t tok = 0;
        const bool ok = cudaMemcpyAsync(&tok, tok_, 4, cudaMemcpyDeviceToHost, cs_) == cudaSuccess &&
                        cudaStreamSynchronize(cs_) == cudaSuccess;
        v.push_back(tok);
        return ok;
    };
    auto each_cell = [&](const Span& sp, auto&& f) {   // f(byte offset in an image, bytes) per cell, head and array
        for (int64_t c = sp.lo; c < sp.hi; ++c) {
            const size_t k = page_of(sp.id, c / ps);
            for (int a = 0; a < 4; ++a) {
                const size_t per = (size_t) view_pb_[a] / (size_t) (heads * ps);
                for (int64_t h = 0; h < heads; ++h) f(k * pb + at_arr[a] + (size_t) (h * ps + c % ps) * per, per);
            }
        }
    };
    RoundState start;
    round_take(start);
    std::vector<uint8_t> p0, pp, pc, pr;
    if (!pages(p0, false)) { err = "mtp: reading the slots' K/V failed"; return false; }
    pp = p0;
    for (const Span& sp : spans) each_cell(sp, [&](size_t o, size_t b) { std::memset(pp.data() + o, 0x5a, b); });
    if (!pages(pp, true)) { err = "mtp: writing the slots' K/V failed"; return false; }
    // the shadow, into copies of the session's arrays
    const int Dm = max_t_;
    constexpr int D = kMtpChainMax;
    std::vector<SlotDraft> c(s, s + n);
    std::vector<int32_t> cd((size_t) n * Dm);
    std::vector<float> cp((size_t) n * Dm);
    std::vector<int> cn((size_t) n);
    for (int i = 0; i < n; ++i) { c[i].drafts = cd.data() + (size_t) i * Dm; c[i].probs = cp.data() + (size_t) i * Dm; c[i].n_drafts = &cn[i]; }
    std::vector<int32_t> outs((size_t) n * D), pub_c, pub_r;
    std::vector<float> probs((size_t) n * D);
    std::vector<int> nd((size_t) n), nh((size_t) n), made_r((size_t) n);
    std::vector<int64_t> lim_c((size_t) n), lim_r((size_t) n);
    std::vector<int> tier_c((size_t) n), tier_r((size_t) n);
    pass_slots_ = round_no % 3 == 2 ? 3 : kPassSlots;
    const bool ok_c = slots_run(c.data(), n, outs.data(), probs.data(), nd.data(), nh.data(), lim_c.data(), tier_c.data(), err,
                                fault, true) &&
                      slots_publish(c.data(), n, outs.data(), probs.data(), nd.data(), nh.data(), err, true) && pub(pub_c);
    pass_slots_ = kPassSlots;
    if (!ok_c || !pages(pc, false)) {   // the untouched start back before the drafter stops
        if (err.empty()) err = "mtp: the slot pass failed";
        planted_failure_ = !ok_c && fault == 6 && fault_planted_;
        if (round_put(start)) (void) pages(p0, true);
        return false;
    }
    if (fault == 6) unplanted("no two slots past a chain depth in a pass");
    const int shape[4] = {run_shape_[0], run_shape_[1], run_shape_[2], run_shape_[3]};
    // fault 5: planted when the substituted projection differs from slot 0's own and the step consumed one
    const bool planted5 = fault == 5 && fault_planted_ && !probe_used_.empty();
    if (fault == 5 && !planted5) unplanted("the substituted step input projects as slot 0's own");
    RoundState after_c;
    round_take(after_c);
    // back to the untouched start, then the reference (into the session's arrays, its counts kept)
    if (!round_put(start) || !pages(p0, true)) { err = "mtp: putting the slots' K/V back failed"; return false; }
    std::vector<SlotDraft> rs(s, s + n);
    std::vector<int> rn((size_t) n);
    for (int i = 0; i < n; ++i)
        if (rs[i].n_drafts == nullptr) rs[i].n_drafts = &rn[i];
    // each slot on the graphs its shadow turn took (a capture failure is sticky: a later slot's must not reach an earlier
    // one); fault 5: the reference's own step input for slot 0, read between its first draft and its first step (on the
    // step graphs, where the host sees that point)
    const bool cond_end = cond_off_;
    std::vector<uint8_t> mode_r(run_host_);
    if (planted5) {
        probe_ref_.assign(probe_used_.size(), 0.0f);
        probe_ok_ = false;
        probe_id_ = s[0].id;
        mode_r.assign((size_t) n, 1);
    }
    const bool ok_r = slots_one_by_one(rs.data(), n, lim_r.data(), tier_r.data(), made_r.data(), mode_r.data(), err);
    cond_off_ = cond_end;   // as the shadow left it: the reference's graphs were all captured by then
    probe_id_ = -1;
    if (!ok_r) return false;
    if (cs_busy_) {
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "mtp: its stream failed"; return false; }
        cs_busy_ = false;
    }
    RoundState after_r;
    round_take(after_r);
    if (!pub(pub_r) || !pages(pr, false)) { err = "mtp: reading the slots' K/V failed"; return false; }
    // the comparison: every valid draft and probability, the cells of every touched page, the state, the outputs
    int rows_all = 0;
    bool chain = false;
    for (int i = 0; i < n; ++i) rows_all += s[i].T;
    ++check_count_[0];
    check_count_[1] += (uint64_t) n;
    ++check_rows_[rows_all <= 4 ? 0 : rows_all <= 16 ? 1 : rows_all <= 31 ? 2 : 3];
    for (int k = 0; k < 4; ++k) check_shape_[k] += shape[k] > 0;
    uint64_t d_drafts = 0, d_probs = 0, d_cells = 0;
    bool state = round_same(after_c, after_r);
    // the drafts and probabilities with their zeroed tails, the chain the device made; the cells the reference wrote:
    // its deferred rows, window and the steps its device made
    std::vector<uint8_t> ec = pp, er = p0;
    for (int i = 0; i < n; ++i) {
        ++check_tier_[tier_r[i] != 0];
        const int nr = *rs[i].n_drafts, mr = made_r[(size_t) i];
        if (mr < 1) {   // the reference's device made no draft: nothing to compare its chain with
            ++check_nochain_;
            static bool said = false;
            if (!said) basalt::log::error("basalt mtp", "slot pass check: a reference chain made no draft");
            said = true;
        }
        chain = chain || mr > 1 || nd[(size_t) i] > 1;
        const size_t w = (size_t) (max_t_ - 1);
        d_drafts += cn[i] != nr || nd[(size_t) i] != mr || std::memcmp(c[i].drafts, s[i].drafts, w * 4) != 0;
        d_probs += s[i].probs && std::memcmp(c[i].probs, s[i].probs, w * 4) != 0;
        state = state && lim_c[i] == lim_r[i] && tier_c[i] == tier_r[i];
        const SlotDraft& d = s[i];
        const Span wr[3] = {deferred[(size_t) i], {d.id, d.p, d.p + d.T}, {d.id, d.p + d.a + 1, d.p + d.a + std::max(nr, mr)}};
        for (const Span& sp : wr)
            each_cell(sp, [&](size_t o, size_t b) {
                std::memcpy(ec.data() + o, pr.data() + o, b);
                std::memcpy(er.data() + o, pr.data() + o, b);
            });
    }
    check_count_[7] += chain;
    bool short_host = false;
    for (int i = 0; i < n; ++i) short_host = short_host || *rs[i].n_drafts < made_r[(size_t) i];
    check_short_ += short_host;
    for (size_t k = 0; k < pgs.size(); ++k)
        d_cells += std::memcmp(pc.data() + k * pb, ec.data() + k * pb, pb) != 0 ||
                   std::memcmp(pr.data() + k * pb, er.data() + k * pb, pb) != 0;
    const bool d_pub = pub_c != pub_r;
    check_count_[2] += d_drafts;
    check_count_[3] += d_probs;
    check_count_[4] += d_cells;
    check_count_[5] += !state;
    check_count_[6] += d_pub;
    const bool differs = d_drafts + d_probs + d_cells > 0 || !state || d_pub;
    // a planted fault: the appends always (their cells keep the pattern); the limit when the slot saw a context row;
    // the chain input when slot 0 and another slot with a different residual reached the first chain step
    // fault 5 is judged on the step input itself: the projection the batched step consumed against the reference
    // step's, with slot 0's own projection against the reference's as the control
    // a round without the reference's projection, or whose control differs, tests nothing: an error, not a catch
    bool caught5 = false;
    if (planted5) {
        const size_t b = probe_used_.size() * 4;
        const bool control = probe_ok_ && std::memcmp(probe_own_.data(), probe_ref_.data(), b) == 0;
        caught5 = control && std::memcmp(probe_used_.data(), probe_ref_.data(), b) != 0;
        if (!control) {
            ++check_fault_[1];
            static bool said = false;
            if (!said)
                basalt::log::error("basalt mtp", "slot pass check: fault 5 %s",
                                   probe_ok_ ? "control differs from the reference's" : "has no reference step input");
            said = true;
        }
    }
    const bool planted = fault == 3 || (fault == 4 && lim_r[0] > 0) || planted5;
    check_count_[8] += planted;
    check_count_[9] += planted && (fault == 5 ? caught5 : differs);
    static bool told = false;   // the first round that differs, then every 256 rounds
    if (check_count_[0] % 256 == 0 || (differs && !told && fault == 0)) {
        told = told || differs;
        slot_check_line();
    }
    return true;
}

void MtpDrafter::slot_check_line() const {
    basalt::log::info("basalt mtp", "slot pass check: %llu rounds, %llu slot drafts (tier 0 %llu, tier 1 %llu; rounds of "
                      "1-4 rows %llu, 5-16 %llu, 17-31 %llu, 32+ %llu; with a chain %llu, chain passes %llu, a chain on "
                      "the step graphs %llu (of a slot before the last %llu), a depth in several passes %llu): drafts "
                      "differ %llu, probabilities %llu, K/V cells %llu, drafter state %llu, published outputs %llu; "
                      "planted faults %llu, caught %llu, rounds the fault was not planted %llu, step-input checks in "
                      "error %llu; rounds where a slot's host took fewer drafts than its device made %llu; reference chains "
                      "without a draft %llu",
                      (unsigned long long) check_count_[0], (unsigned long long) check_count_[1],
                      (unsigned long long) check_tier_[0], (unsigned long long) check_tier_[1],
                      (unsigned long long) check_rows_[0], (unsigned long long) check_rows_[1],
                      (unsigned long long) check_rows_[2], (unsigned long long) check_rows_[3],
                      (unsigned long long) check_count_[7], (unsigned long long) check_shape_[0],
                      (unsigned long long) check_shape_[1], (unsigned long long) check_shape_[3],
                      (unsigned long long) check_shape_[2],
                      (unsigned long long) check_count_[2], (unsigned long long) check_count_[3],
                      (unsigned long long) check_count_[4], (unsigned long long) check_count_[5],
                      (unsigned long long) check_count_[6], (unsigned long long) check_count_[8],
                      (unsigned long long) check_count_[9], (unsigned long long) check_fault_[0],
                      (unsigned long long) check_fault_[1], (unsigned long long) check_short_,
                      (unsigned long long) check_nochain_);
}

}  // namespace basalt::core
