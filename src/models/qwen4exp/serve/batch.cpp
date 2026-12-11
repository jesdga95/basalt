// src/models/qwen4exp/serve/batch.cpp - the batch slots' rounds on Flash-Next: the shared rounds (batch_round.cpp) over
// the slots' sessions (slot_session.cpp), with the elastic KV and the adaptive tier between rounds.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"

namespace basalt::models::qwen4exp::serve {

uint64_t QfnEngine::row_hash(int t) {
    lh_buf.resize((size_t) n_vocab);
    if (!active_ver().copy_logits(t, lh_buf.data())) return 0;
    uint64_t h = 1469598103934665603ull;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(lh_buf.data());
    for (size_t i = 0; i < lh_buf.size(); ++i) { h ^= w[i]; h *= 1099511628211ull; }
    return h;
}

bool QfnEngine::spec_abort(std::string& e) {
    if (!spec_.active) return true;
    const bool was_kept = spec_.a_kept_full;
    const int ca = spec_.chain_a;
    const int cb = spec_.chain_b;
    const int ta = spec_.ta;
    spec_.active = false;
    spec_.a_kept_full = false;
    if (!chain_s0(cb).finish_batch_async(e)) return false;
    if (!chain_s0(ca).pl_restore_slot(e)) return false;
    if (was_kept) {
        int nk[1] = {ta};
        if (!chain_s0(ca).commit_slots_begin(nk, e) || !chain_s0(ca).wait_commit(e)) return false;
    }
    return true;
}

bool QfnEngine::spec_abort_async(std::string& e) {
    if (!spec_.active) return true;
    const int ca = spec_.chain_a;
    const int cb = spec_.chain_b;
    spec_.active = false;
    spec_.a_kept_full = false;
    if (!chain_s0(cb).record_commit_event(e)) return false;
    if (!chain_s0(ca).pl_restore_slot_async(chain_s0(cb).commit_opt_event(), e)) return false;
    spec_alt_check_ = true;
    spec_alt_chain_ = cb;
    return true;
}

bool QfnEngine::wait_all_commits(std::string& e) {
    if (!spec_abort(e)) return false;
    if (spec_alt_check_) {
        spec_alt_check_ = false;
        if (!chain_s0(spec_alt_chain_).finish_batch_async(e)) return false;
    }
    spec_s1_ev_pending_ = false;
    if (!ver.wait_commit(e)) return false;
    if (pipe_on && !ver_b.wait_commit(e)) return false;
    return true;
}

bool QfnEngine::spec_can_launch(const QfnSession& s, const basalt::model::DecodeRequest& r, int chain_cur, int chain_alt,
                                int32_t* tok_b, int& tb, int& n_rem, int32_t* dr_rem, float* dp_rem) {
    if (!df_pipe_on() || r.n_tokens < 1 || r.n_tokens > basalt::kernels::kVerifySegMaxT) return false;
    if (s.dr_pos_ != r.pos) return false;
    basalt::core::Verifier& cur0 = chain_s0(chain_cur);
    basalt::core::Verifier& cur1 = chain_s1(chain_cur);
    basalt::core::Verifier& alt0 = chain_s0(chain_alt);
    basalt::core::Verifier& alt1 = chain_s1(chain_alt);
    if (!cur0.zero_doorbell() || !cur1.zero_doorbell() || !alt0.zero_doorbell() || !alt1.zero_doorbell()) return false;
    const int ta = r.n_tokens;
    double p_hit = 1.0;
    if (s.n_dr_ >= ta) {
        for (int j = 1; j < ta; ++j)
            if (r.tokens[j] != s.dr_[j - 1]) return false;
        for (int j = 0; j < ta; ++j) p_hit *= (double) s.dp_[j];
        tok_b[0] = s.dr_[ta - 1];
        n_rem = std::min(s.n_dr_ - ta, basalt::kernels::kVerifySegMaxT - 1);
        for (int j = 0; j < n_rem; ++j) {
            dr_rem[j] = s.dr_[ta + j];
            dp_rem[j] = s.dp_[ta + j];
        }
    } else if (s.n_dr_ == ta - 1 && s.n_dr_tail_ >= 1) {
        for (int j = 1; j < ta; ++j)
            if (r.tokens[j] != s.dr_[j - 1]) return false;
        for (int j = 0; j < ta - 1; ++j) p_hit *= (double) s.dp_[j];
        p_hit *= (double) s.dp_tail_[0];
        tok_b[0] = s.dr_tail_[0];
        n_rem = std::min(s.n_dr_tail_ - 1, basalt::kernels::kVerifySegMaxT - 1);
        for (int j = 0; j < n_rem; ++j) {
            dr_rem[j] = s.dr_tail_[1 + j];
            dp_rem[j] = s.dp_tail_[1 + j];
        }
    } else {
        return false;
    }
    tb = std::min(s.own_window(dp_rem, n_rem), std::min(S, 1 + n_rem));
    static const int min_tb = basalt::core::exp_flag("split_df_pipe_mintb", 3);
    static const double min_dp = basalt::core::exp_flag("split_df_pipe_mindp", 12) * 0.01;
    while (tb < min_tb && tb < S && tb - 1 < n_rem && (double) dp_rem[tb - 1] >= min_dp) ++tb;
    if (tb < 1 || r.pos + ta + tb > slot_cap[(size_t) s.b_]) return false;
    for (int j = 1; j < tb; ++j) tok_b[j] = dr_rem[j - 1];
    static const double p_min = basalt::core::exp_flag("split_df_pipe_pmin", 4) * 0.01;
    static const double eff_min = basalt::core::exp_flag("split_df_pipe_eff", 50) * 0.01;
    // Estimate B's expected kept tokens conditioned on tok_b[0] matching (conditional probs are higher than raw marginals).
    const double p_anchor = std::max(0.20, (double) (s.n_dr_ >= ta ? s.dp_[ta - 1] : s.dp_tail_[0]));
    double e_b = 1.0, c = 1.0;
    for (int j = 0; j < tb - 1; ++j) {
        c *= std::min(0.95, (double) dp_rem[j] / p_anchor);
        e_b += c;
    }
    if (p_hit < p_min || e_b < eff_min * s.kept_ema_) return false;
    if (!cur0.has_batch_graph(ta) || !alt0.has_batch_graph(tb) || !alt1.has_batch_graph(tb)) return false;
    return true;
}

// Before each round of the shared engine: the adaptive tier follows what all the slots' rows route (a round every
// --adapt-every windows).  Its steps are taken once their copies are done; the copies out of the RAM tier (which may read the
// experts file) are queued from a worker thread beside the windows, so no window waits for one.
bool QfnEngine::round_begin(int running, std::string& e) {
    if (!keep_own_ && reading_.empty()) {   // the buffers a read kept for the admission that followed it
        release_kept_own();
    }
    const Clock::time_point rb0 = Clock::now();
    if (last_window_end_ != Clock::time_point{}) bt_gap += std::chrono::duration<double, std::milli>(rb0 - last_window_end_).count();
    if (bt_windows >= 256) {   // the engine's share of a round and the window's, over the last 256 windows
        const double w = (double) bt_windows;
        basalt::log::info("basalt batch", "%lld windows, %.2f rows each: window %.2f ms (commit %.2f, draft %.2f), between windows %.2f ms, "
                          "round upkeep %.2f ms", (long long) bt_windows, bt_rows / w, bt_run / w, bt_commit / w, bt_draft / w,
                          bt_gap / w, bt_up / w);
        {   // the windows' host side by section, and the experts the CPU served, a window and a layer
            const auto& d = drive.d;
            const DispSnap n1{ver.ms_wait, ver.ms_pool, ver.ms_host, d.ms_plan, d.ms_actq, d.ms_jobs, d.ms_run, d.multi_misses, d.multi_entries, d.cache_hits, d.pcie_experts, d.peer_entries};
            const double L = (double) g.n_layers;
            basalt::log::info("basalt batch", "per window: GPU-reach wait %.2f ms, host per layer %.2f ms (plan %.2f, activations %.2f, jobs %.2f, CPU run %.2f), stage %.2f; "
                              "per layer: %.2f CPU experts (%.2f entries), %.2f VRAM hits, %.2f over PCIe, %.2f on the peer GPU; staged copies %.1f GB/s measured",
                              (n1.wait - bt_ds.wait) / w, (n1.pool - bt_ds.pool) / w, (n1.plan - bt_ds.plan) / w, (n1.actq - bt_ds.actq) / w,
                              (n1.jobs - bt_ds.jobs) / w, (n1.run - bt_ds.run) / w, (n1.host - bt_ds.host) / w,
                              (double) (n1.misses - bt_ds.misses) / (w * L), (double) (n1.entries - bt_ds.entries) / (w * L),
                              (double) (n1.hits - bt_ds.hits) / (w * L), (double) (n1.pcie - bt_ds.pcie) / (w * L), (double) (n1.peer - bt_ds.peer) / (w * L), link_gbps_);
            bt_ds = n1;
        }
        const std::string pr = ver.profile_report();   // --profile: the window's GPU stages
        if (!pr.empty()) basalt::log::raw("basalt batch GPU stages (ms/window):%s\n", pr.c_str());
        basalt::log::info("basalt batch", "per window: %.2f slots, %.2f tokens kept, %.2f drafts offered, %.2f accepted%s",
                          (double) bt_slotwin / w, (double) bt_tokens / w, (double) bt_dr_off / w, (double) bt_dr_acc / w,
                          bt_pipe_try_ > 0
                              ? (", pipe " + std::to_string(bt_pipe_hit_) + "/" + std::to_string(bt_pipe_try_) + " hits").c_str()
                              : "");
        bt_slotwin = bt_tokens = bt_dr_off = bt_dr_acc = 0;
        bt_pipe_try_ = bt_pipe_hit_ = 0;
        bt_windows = bt_rows = 0;
        bt_run = bt_commit = bt_draft = bt_gap = bt_up = 0;
    }
    slots_running_ = running;
    kv_keep_routed = running > 1;   // a fit while slots decode keeps their routed experts
    room_take();
    apply_pending(o.reproducible);   // --reproducible: swaps in flight take their next phase at each round, not when their copies happen to be done
    if (batch_adapt) {
        const Clock::time_point ta = Clock::now();
        bool ok = true, acted = false;
        ++ba_win;
        // each step lands at its window count, whether or not the copies are done (the window waits for them): which
        // experts the GPU computes and which the CPU does round differently, so a swap landing when a copy happens to
        // finish would change a row's bits from run to run
        if (ba_job) ba_join();
        {
            if (xq_stage != 0) {
                const int was = xq_stage;
                ok = xq_advance(true);
                // the copies are taken here, on the windows' thread, so the next window's launch cannot reach
                // for them while the worker runs them
                if (ok && was == 1 && xq_stage == 2)
                    if (std::function<void()> copies = ver.take_post_launch()) {
                        ba_thr.run(std::move(copies));
                        ba_job = true;
                    }
                acted = true;
            } else if (ba_win % o.adapt_every == 0) {
                const int64_t np0 = xq_noplace;
                ok = xq_round();
                ba_swaps += (int64_t) xq.size();
                ba_noplace += xq_noplace - np0;
                ++ba_rounds;
                acted = true;
            }
        }
        std::string perr;
        if (ok && acted && !ver.dm_presync(perr)) basalt::log::warn("basalt serve", "%s", perr.c_str());
        if (!ok) { e = "an adaptive refill failed"; return false; }
        ba_ms += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
        if (ba_win % 2000 == 0 && ba_win > 0) {   // the swap rate and the hit rate over the last 2000 windows
            const int64_t h = drive.d.cache_hits, m = drive.d.multi_misses;
            basalt::log::info("basalt batch adapt", "window %lld: %lld swaps in %lld rounds, VRAM hits %.2f and CPU "
                                 "experts %.2f per layer-window", (long long) ba_win, (long long) (ba_swaps - ba_swaps_l),
                         (long long) (ba_rounds - ba_rounds_l), (double) (h - ba_h_l) / (2000.0 * g.n_layers),
                         (double) (m - ba_m_l) / (2000.0 * g.n_layers));
            ba_swaps_l = ba_swaps; ba_rounds_l = ba_rounds; ba_h_l = h; ba_m_l = m;
        }
    }
    bt_up += std::chrono::duration<double, std::milli>(Clock::now() - rb0).count();
    return true;
}

// One window of the slots' segments on the verifier: segment i is reqs[i] in slot ss[i]'s state.  The last window's
// commit lands first; each row's pick goes to win_out.
bool QfnEngine::slot_windows(QfnSession* const* ss, const basalt::model::DecodeRequest* reqs, int n, std::string& e) {
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    solo_leave(e);
    int slots[MR] = {}, lens[MR] = {};
    int64_t pos[MR] = {};
    int32_t tok[MR] = {};
    int R = 0, pen_h = 0;
    if (n < 1 || n > MR) { e = "a batch window of " + std::to_string(n) + " segments"; return false; }
    for (int i = 0; i < n; ++i)
        if (!df_rings(ss[i]->b_, e)) return false;
    for (int i = 0; i < n; ++i) {
        const basalt::model::DecodeRequest& r = reqs[i];
        if (r.n_tokens < 1 || R + r.n_tokens > MR) { e = "a batch window of more than " + std::to_string(MR) + " rows"; return false; }
        QfnSession& s = *ss[i];
        slots[i] = s.b_;
        lens[i] = r.n_tokens;
        pos[i] = r.pos;
        s.r0_ = R;
        s.rows_ = r.n_tokens;
        s.pos0_ = r.pos;
        s.own_ = r.drawn_drafts;
        std::copy(r.tokens, r.tokens + r.n_tokens, tok + R);
        R += r.n_tokens;
        if (r.history != nullptr) pen_h = std::max(pen_h, r.history_len);
    }
    const bool spec_hit =
        spec_.active && spec_.a_kept_full &&
        n == 1 &&
        slots[0] == spec_.slot &&
        pos[0] == spec_.pos_b &&
        lens[0] == spec_.tb &&
        std::equal(tok, tok + lens[0], spec_.tok_b);
    int prev_s1_chain = -1;
    if (spec_hit) {
        prev_s1_chain = spec_.chain_a;
        pipe_cur_ = spec_.chain_b;
        spec_.active = false;
        spec_.a_kept_full = false;
        ss[0]->pipe_hit_win_ = true;
        ++bt_pipe_hit_;
    } else {
        for (int i = 0; i < n; ++i) ss[i]->pipe_hit_win_ = false;
        if (!spec_abort(e)) return false;
        if (!commit_settle(e)) return false;
    }
    const int ch = pipe_on ? pipe_cur_ : 0;
    const int ch_alt = 1 - ch;
    basalt::core::Verifier& s0 = pipe_on ? chain_s0(ch) : ver;
    basalt::core::Verifier& last_ver = pipe_on ? chain_s1(ch) : stage_ver(n_stages - 1);
    for (int i = 0; i < n; ++i) {
        const basalt::model::DecodeRequest& r = reqs[i];
        basalt::kernels::SamplerParams sp;
        sp.greedy = true;
        if (r.sampling != nullptr) sp = *r.sampling;
        s0.set_slot_sampling(slots[i], sp);
    }
    // the penalty histories, one row of pen_h per window row: a segment's rows as its window gave them, -1 in front (the
    // sampler reads only a row's last penalty_last_n); a window without penalties hands the sampler no buffer
    if (pen_h > 0) {
        for (int i = 0; i < n; ++i) {
            const basalt::model::DecodeRequest& r = reqs[i];
            const int hl = r.history != nullptr ? r.history_len : 0;
            for (int j = 0; j < r.n_tokens; ++j) {
                int32_t* row = hist_stage.data() + (size_t) (ss[i]->r0_ + j) * (size_t) pen_h;
                std::fill(row, row + (pen_h - hl), -1);
                if (hl > 0) std::copy(r.history + (size_t) j * hl, r.history + (size_t) (j + 1) * hl, row + (pen_h - hl));
            }
        }
        const basalt::core::OnDevice on_h(hist_dev);
        if (basalt::core::device_copy(d_hist, hist_stage.data(), (size_t) R * (size_t) pen_h * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            e = "batch: the penalty histories could not be staged";
            return false;
        }
    }
    s0.set_batch_history(pen_h > 0 ? d_hist : nullptr, pen_h);
    drive.d.layers = 0;
    drive.d.experts = 0;
    drive.d.failed = false;
    // a 1-slot window on the last stage starts DFlash 2's tap commit beside the output head
    batch_early_ = false;
    batch_early_err_.clear();
    if (df_on && n == 1 && last_ver.df_taps_event() != nullptr) {
        const int sess = slots[0];
        const int64_t p0 = pos[0];
        const cudaEvent_t ev = last_ver.df_taps_event();
        last_ver.set_taps_hook([this, ev, sess, R, p0, ch] {
            batch_early_ = dflash2.commit_after(ev, sess, R, p0, df_stream(), batch_early_err_, ch);
            if (!batch_early_ && batch_early_err_.empty()) batch_early_err_ = "dflash2: the early commit failed";
        });
    }
    // Order Stage 1 behind any prior chain's async Stage 1 commit on the GPU.
    if (spec_s1_ev_pending_) {
        if (spec_s1_ev_chain_ != ch) last_ver.set_wait_event(chain_s1(spec_s1_ev_chain_).commit_opt_event());
        spec_s1_ev_pending_ = false;
    }
    // Speculative Stage 0 prefetch for the next window B while Stage 1 runs this window A.
    int32_t tok_b[basalt::kernels::kVerifySegMaxT] = {};
    int32_t dr_rem[basalt::kernels::kVerifySegMaxT] = {};
    float dp_rem[basalt::kernels::kVerifySegMaxT] = {};
    int tb = 0, n_rem = 0;
    const bool want_spec = (n == 1) && spec_can_launch(*ss[0], reqs[0], ch, ch_alt, tok_b, tb, n_rem, dr_rem, dp_rem);
    if (want_spec) {
        ++bt_pipe_try_;
        const int slot0 = slots[0];
        const int64_t p0 = pos[0];
        const int64_t pos_b = p0 + R;
        last_ver.set_overlap_hook([this, ch, ch_alt, slot0, p0, R, pos_b, tb, n_rem, tok_b, dr_rem, dp_rem](std::string& oe) -> bool {
            basalt::core::Verifier& cur0 = chain_s0(ch);
            basalt::core::Verifier& alt0 = chain_s0(ch_alt);
            if (!cur0.pl_save_slot(slot0, p0, oe)) return false;
            if (!cur0.commit_slots_opt_begin(R, oe)) return false;
            const int lens_b[1] = {tb};
            const int slots_b[1] = {slot0};
            const int64_t pos_bv[1] = {pos_b};
            if (!alt0.stage_and_launch_batch_async(slots_b, lens_b, 1, tok_b, pos_bv, cur0.commit_opt_event(), oe))
                return false;
            spec_.active = true;
            spec_.a_kept_full = false;
            spec_.chain_a = ch;
            spec_.chain_b = ch_alt;
            spec_.slot = slot0;
            spec_.ta = R;
            spec_.pos_b = pos_b;
            spec_.tb = tb;
            std::copy(tok_b, tok_b + tb, spec_.tok_b);
            spec_.n_rem = n_rem;
            std::copy(dr_rem, dr_rem + n_rem, spec_.dr_rem);
            std::copy(dp_rem, dp_rem + n_rem, spec_.dp_rem);
            return true;
        });
    }
    const Clock::time_point w0 = Clock::now();
    void* const pool_u = (pipe_on && ch == 1) ? (void*) &split_drive_b : win_pool_user;
    bool ran = false;
    if (spec_hit) {
        // Stage 0 already completed on s0 (in parallel with previous window's Stage 1): run Stage 1 only!
        ran = last_ver.run_slot_segs(slots, lens, n, tok, pos, win_pool_fn, pool_u, win_out, e);
        if (ran) ran = s0.finish_batch_async(e);
        if (ran && prev_s1_chain >= 0) ran = chain_s1(prev_s1_chain).wait_commit(e);
    } else {
        ran = s0.run_slot_segs(slots, lens, n, tok, pos, win_pool_fn, pool_u, win_out, e);
    }
    last_ver.set_taps_hook(nullptr);
    last_ver.set_overlap_hook(nullptr);
    if (!ran || drive.d.failed) {
        std::string ae;
        (void) spec_abort(ae);
        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
        return false;
    }
    if (!batch_early_err_.empty()) {
        std::string ae;
        (void) spec_abort(ae);
        e = batch_early_err_;
        return false;
    }
    win_rows = R;
    win_segs = n;
    measure_link();
    bt_run += std::chrono::duration<double, std::milli>(Clock::now() - w0).count();
    ++bt_windows;
    bt_rows += R;
    last_window_end_ = Clock::now();
    return true;
}

void QfnEngine::measure_link() {
    const std::vector<int32_t>& fg = drive.d.fetch_groups;
    if (o.reproducible || fg.empty() || win_rows <= (ver.dm_rows() > 0 ? ver.dm_rows() : basalt::kernels::kVerifyDmMaxT)) return;   // only the host-planned windows copy inline
    std::vector<unsigned long long> st;
    if (!ver.link_stamps(st)) return;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    double bytes = 0.0, ns = 0.0;
    for (size_t l = 0; l < fg.size() && 2 * l + 1 < st.size(); ++l) {
        if (fg[l] <= 0 || st[2 * l] == 0 || st[2 * l + 1] <= st[2 * l]) continue;
        bytes += (double) fg[l] * (double) lay.blob_bytes((int64_t) l);
        ns += (double) (st[2 * l + 1] - st[2 * l]);
    }
    if (bytes < 24e6 || ns <= 0.0) return;   // a few blobs: the copy's launch is most of its time
    const double rate = bytes / ns;           // bytes a ns = GB/s
    link_gbps_ = link_n_ == 0 ? rate : link_gbps_ + 0.05 * (rate - link_gbps_);
    ++link_n_;
    drive.d.bus_gbps = link_gbps_;
    if (link_n_ % 64 == 0) ver.set_staged_link(link_gbps_);
}

// The last window's commit, when it ran beside the drafts, lands (once).
bool QfnEngine::commit_settle(std::string& e) {
    if (!commit_open) return true;
    commit_open = false;
    const Clock::time_point c0 = Clock::now();
    bool ok = active_ver().commit_slots_end(e);
    if (ok && spec_alt_check_) {
        spec_alt_check_ = false;
        ok = chain_s0(spec_alt_chain_).finish_batch_async(e);
    }
    bt_commit += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    return ok;
}

bool QfnEngine::window_parts(basalt::core::WindowParts& p) const {
    // both chains' stages: the dedup guards against the two chains overlapping or a chain cycling (ver_same can be
    // its own next with split_same), so no Verifier is summed twice and a cycle stops the walk instead of looping
    const basalt::core::Verifier* seen[16];
    int n_seen = 0;
    const auto add = [&](const basalt::core::Verifier* v) {
        for (int i = 0; i < n_seen; ++i) {
            if (seen[i] == v) return false;
        }
        if (n_seen == 16) return false;
        seen[n_seen++] = v;
        p.gpu_wait_ms += v->ms_wait;
        p.cpu_offload_ms += v->ms_pool;
        p.host_ms += v->ms_host;
        p.launch_ms += v->ms_launch;
        return true;
    };
    for (const basalt::core::Verifier* v = &ver; v != nullptr && add(v); v = v->next_stage()) {}
    for (const basalt::core::Verifier* v = &ver_b; v != nullptr && add(v); v = v->next_stage()) {}
    // the side time is not the verifier chains' own: take it from the shared clock's side totals so the gap lines
    // show measured side time instead of 0
    const basalt::core::window_clock::Totals w = basalt::core::window_clock::read();
    p.side_gpu_wait_ms = (double) w.side_gpu_wait / 1e6;
    p.side_cpu_ms = (double) w.side_cpu / 1e6;
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
