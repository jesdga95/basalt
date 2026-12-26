// src/models/qwen4exp/serve/slot_read.cpp - prompt reads a slot's session asks of the engine (batched and short-window
// reads, pause and loan release).
#include "prompt_read.hpp"
#include "session.hpp"
#include "slot_read.hpp"

#include <algorithm>
#include <vector>

namespace basalt::models::qwen4exp::serve {

int Engine::mtp_store_for_slot(int b) const {
    return prompt_store(batch_spec, b, mtp.main_store());
}

// Slot b holds cells for `positions` on every stage before a prompt read writes them.
bool Engine::read_back(int b, int64_t positions, std::string& e) {
    kv_short = false;
    if (!slot_kv_usable_all(b, e)) return false;
    if (kv_floor <= 0) return true;
    bool lent = false;
    for (const PfPart& p : pf_parts) lent = lent || !p.lent.empty();
    return read_backed(positions, lent,
        [&](int64_t want) {
            for (size_t k = 0; k <= stages.size(); ++k) {
                const basalt::core::SessionState& u = stage_state(k, b);
                if (basalt::core::session_kv_cells(u) < cells_needed(u, want)) return false;
            }
            return true;
        },
        [&] {
            kv_short = false;
            return read_release({}, false, e);
        },
        [&](int64_t want) {
            const basalt::model::Result r = slot_kv_back(b, want);
            if (!r.ok()) {
                kv_short = r.status == basalt::model::Status::Refused;
                e = r.message;
            }
            return r.ok();
        });
}

// Positions [r.pos, r.pos + r.n_tokens) of the slot's prompt.  `r.tokens - r.pos` is the prompt from its first token (the
// engine reads parts of one vector).  0: read; else an error in `e` (or a stop the caller found).
int64_t Engine::slot_read(int b, const basalt::model::PrefillRequest& r, std::string& e, Session* self) {
    solo_leave(e);
    // tensor mode: both ranks' open commits land before the read binds the slot on either card
    if (tp.active && (!pipe_land(e) || !commit_settle(e) || !ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e)))) return 1;
    // claim the slot before anything the read can touch: the serving round reclaims the kept regions only while no read
    // is open, and a failure on the way down rolls the claim back (the Guard leaves it to read_finish on success)
    const bool claimed = reading_claims.claim(b);
    ReadingClaims::Guard claim_guard{reading_claims, b, claimed};
    if (!finish_loan_return(true, e)) return 1;   // the new read may reuse the same slots
    if (const auto pr = privatize_slot(b, r.pos); !pr.ok()) {
        e = pr.message;
        return pr.status == basalt::model::Status::Refused ? 2 : 1;
    }
    if (!read_back(b, read_positions(r.pos, r.n_tokens, r.total_tokens), e)) return kv_short ? 2 : 1;
    if (const cudaError_t pending = cudaGetLastError(); pending != cudaSuccess)
        basalt::log::warn("basalt serve", "a CUDA error was pending before slot %d's read: %s", b, cudaGetErrorString(pending));
    basalt::core::SessionState& slot = slot_state(b);
    basalt::core::SessionState& view = rview(b);
    (void) cudaGetLastError();   // a non-sticky error an earlier call left (the encoder's) is its own, not this read's
    const int32_t* ids32 = r.tokens - r.pos;
    const int64_t last = r.pos + r.total_tokens;   // the prompt's last token: its first window feeds it
    apply_pending(true);
    if (!xq_drain()) { e = "an adaptive refill failed"; return 1; }
    // The residency invariant, log-only and one host pass per chunk (a split read re-enters slot_read per chunk):
    // every entry is home (a slot below its card's live count) or kNotResident, each side's rows checked against
    // its own card's live count (host_res is one table; a side holds rows [lb, le) x n_expert).  Below
    // apply_pending/xq_drain: pending adaptive swaps publish into host_res, and the check must see what they
    // write.  One summary line, not one per entry.
    size_t bad = 0, first_bad = 0;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const KvSide sd = kv_side(k);
        const int64_t live = sd.cache->slots();
        for (size_t i = (size_t) (sd.lb * g.n_expert), hi = std::min<size_t>((size_t) (sd.le * g.n_expert), host_res.size()); i < hi; ++i)
            if (host_res[i] != basalt::core::kNotResident && host_res[i] >= live) {
                if (bad == 0) first_bad = i;
                ++bad;
            }
    }
    if (bad > 0)
        basalt::log::warn("basalt serve", "residency: %zu entries at or past their side's live count, first is entry %zu (%d)",
                          bad, first_bad, (int) host_res[first_bad]);
    const bool has_mixed_images = r.images != nullptr && r.n_images > 0;
    if (has_mixed_images && mrope_host.empty()) {
        e = "qwen4exp: started without --vision";
        return 1;
    }
    std::vector<VisImg> prev_imgs;
    bool prev_rows = false;
    bool restore_vis = false;
    if (!mrope_host.empty()) {   // a read from an earlier position drops the pictures at or past it
        std::vector<VisImg> imgs = vis_slot[(size_t) b].imgs;
        const size_t had = imgs.size();
        imgs.erase(std::remove_if(imgs.begin(), imgs.end(), [&](const VisImg& im) {
            return im.start >= r.pos && !(embedding_read_ && im.start == r.pos);
        }), imgs.end());
        if (has_mixed_images) {
            prev_imgs = imgs;
            prev_rows = vis_slot[(size_t) b].range != 0;
            if ((int64_t) imgs.size() + r.n_images > kVisMaxImages) {
                e = "the conversation holds " + std::to_string(kVisMaxImages) + " pictures already";
                return 2;
            }
            for (int k = 0; k < r.n_images; ++k) {
                const basalt::model::PrefillImageSpan& spn = r.images[k];
                if (spn.n_rows <= 0) continue;
                if (spn.pos < r.pos || spn.pos + spn.n_rows > r.pos + r.n_tokens || spn.pos + spn.n_rows > o.max_context) {
                    e = "qwen4exp: the picture passes the context";
                    return 1;
                }
                imgs.push_back({(int32_t) spn.pos, spn.n_rows, spn.grid.nx, spn.grid.ny});
            }
            if (!vis_set(b, std::move(imgs), true, e)) return 2;
            restore_vis = true;
        } else if (imgs.size() != had && !vis_set(b, std::move(imgs), vis_slot[(size_t) b].range != 0, e)) {
            return 2;
        }
    }
    bool committed = false;
    struct VisRollback {
        Engine& eng;
        int slot;
        bool& active;
        bool& done;
        std::vector<VisImg>& imgs;
        bool rows;
        std::string& err;
        ~VisRollback() {
            if (active && !done) {
                std::string restore_error;
                if (!eng.vis_set(slot, std::move(imgs), rows, restore_error))
                    err += "; restoring image state failed: " + restore_error;
            }
        }
    } vis_rollback{*this, b, restore_vis, committed, prev_imgs, prev_rows, e};
    if (has_mixed_images) {
        const int64_t need_rows = r.pos + r.n_tokens;
        if ((int64_t) row_ptr.size() < need_rows) row_ptr.resize((size_t) need_rows, nullptr);
        for (int k = 0; k < r.n_images; ++k) {
            const basalt::model::PrefillImageSpan& spn = r.images[k];
            for (int j = 0; j < spn.n_rows; ++j)
                row_ptr[(size_t) (spn.pos + j)] = spn.rows + (size_t) j * (size_t) g.n_embd;
        }
        sp.embd_rows = row_ptr.data();
    }
    struct MixedRowsGuard {
        Engine& eng;
        const basalt::model::PrefillRequest& req;
        bool active;
        ~MixedRowsGuard() {
            if (!active) return;
            for (int k = 0; k < req.n_images; ++k) {
                const basalt::model::PrefillImageSpan& spn = req.images[k];
                for (int j = 0; j < spn.n_rows; ++j)
                    eng.row_ptr[(size_t) (spn.pos + j)] = nullptr;
            }
            eng.sp.embd_rows = nullptr;
        }
    } mixed_rows_guard{*this, r, has_mixed_images};
    const bool own_table = vis_rope_offset(b) != 0;
    if (mtp_on) mtp.set_rope_offset(mtp.main_store(), vis_rope_offset(b));   // vis_set sets the slot store's offset
    read_no_split_ = own_table || sp.embd_rows != nullptr;
    make_view(view, b);
    sp.set_adapter(adapter_of(b));
    for (auto& st : stages) st->sp.set_adapter(adapter_of(b));
    for (auto& st : pstages) st->sp.set_adapter(adapter_of(b));
    sp.set_session(view);   // (it waits for the last read's warm-up of the PLE rows: the tokens below may go)
    if (tp.active) {
        make_tp_view(tp_rviews[(size_t) b], b);
        tp.sp.set_session(tp_rviews[(size_t) b]);
    }
    // a layer split's later stages read into the slot's own state on their cards too, not their solo session
    for (size_t k = 0; k < stages.size(); ++k) {
        make_view(sviews[k][(size_t) b], b, k + 1);
        stages[k]->sp.set_session(sviews[k][(size_t) b]);
    }
    read_ids_.resize((size_t) last + 1);
    for (size_t i = 0; i < read_ids_.size(); ++i) read_ids_[i] = ids32[i];
    const int64_t* ids = read_ids_.data();
    if (mtp_on) {
        mtp.set_ple_session(&view);
        if (batch_spec && !mtp.use_store(b, e)) return 1;
        const bool mtp_first = claimed;   // the slot's first admission is this read's part
        if (mtp_first) {   // the request's first part: the drafter's row subset learns the prompt
            mtp.set_prompt_len(last + 1);
            mtp.begin_request(ids, last + 1);
        }
    }
    if (df_on && claimed) dflash2.note_prompt(ids32, last + 1);   // its words the draft list lacks
    if (dm_on && claimed) dmtp.note_prompt(ids32, last + 1);
    if (!df_rings(b, e)) return 1;
    df_read_sess = b;
    sp.should_stop = [&] { return r.stop && r.stop(); };
    sp.set_ple_warm(ids, r.pos, r.pos + r.n_tokens, last);
    struct Others {
        std::atomic<bool>& f;
        ~Others() { f = false; }
    } others{read_others_};
    read_others_ = r.others;
    // a short part (the new message of a chat that continues from a checkpoint, the assistant header) goes through the verify
    // windows, S tokens at a time: the batched path has a high fixed cost per run however few tokens it has, and lends slots it must
    // refill after. A part with picture rows needs the batched path, and so does one read while other slots decode in batch windows.
    const bool window = self != nullptr && !has_mixed_images && r.n_tokens <= o.short_read &&
                        read_windows_ok(r.pos, r.pos + r.n_tokens);
    if (!mrope_host.empty() && vis_slot[(size_t) b].range != 0 &&
        !vis_ensure(b, r.pos + r.n_tokens, window, e)) {
        sp.should_stop = nullptr;
        read_no_split_ = false;
        return 1;
    }
    const auto read_window = [&] {
        // The last batched part is done: hand its loan back before these forced verifier windows. The
        // CPU-backed path can use the cache a batch at a time as the returned slots become resident.
        // The prompt's routes stay with the read for its usage seed, so this return goes in profile order.
        PromptRead back(*this, nullptr, nullptr, 0, b);
        return back.finish({}, e) && read_windows(*self, ids, r.pos, r.pos + r.n_tokens, r, e);
    };
    const auto read_prompt = [&] {
        PromptRead rd(*this, &view, ids, last, b);
        loan_part_complete_ = false;
        const bool ok = rd.read(r.pos, r.pos + r.n_tokens, [&](int64_t done) { if (r.progress) r.progress((int) (done - r.pos)); }, e);
        loan_part_complete_ = ok;
        // the read advanced the PLE hash's token window on the view: it is the slot's
        slot.ple_prev[0] = view.ple_prev[0];
        slot.ple_prev[1] = view.ple_prev[1];
        slot.ple_token = view.ple_token;
        if (tp.active) {
            basalt::core::SessionState& tp_slot = tp_slot_state(b);
            const basalt::core::SessionState& tp_view = tp_rviews[(size_t) b];
            tp_slot.ple_prev[0] = tp_view.ple_prev[0];
            tp_slot.ple_prev[1] = tp_view.ple_prev[1];
            tp_slot.ple_token = tp_view.ple_token;
        }
        return ok;
    };
    const bool ok = slot_read_with_mrope(window, own_table, [&](bool select) {
        if (select) vis_select(b); else vis_unselect();
    }, read_window, read_prompt);
    sp.should_stop = nullptr;
    read_no_split_ = false;
    committed = ok;
    claim_guard.set_keep(ok);   // a completed read's claim stays for read_finish; a failed read rolls it back
    return ok ? 0 : 1;
}

bool Engine::read_windows_ok(int64_t a, int64_t b) const {
    if (sp.embd_rows != nullptr)
        for (int64_t i = a; i < b; ++i)
            if (sp.embd_rows[i] != nullptr) return false;
    return true;
}

// tokens [a, b) of the slot through its session's windows (solo when it runs alone, else one-segment batch windows: no loan
// of the cache and no stall of a window's worth of other slots): every token is committed and the picks are discarded, then the
// draft layer takes the windows' residuals
bool Engine::read_windows(Session& self, const int64_t* ids, int64_t a, int64_t b, const basalt::model::PrefillRequest& r, std::string& e) {
    basalt::model::ModelSession* ms = &self;
    // without a drafter S is 1, so a read alone would take one token a window: it takes the solo windows' full width, whose
    // graphs warm_graphs captured. A row's bits do not depend on its window's width.
    int W = mtp_on || df_on || read_others_ ? S : std::max(S, ver.solo_max_t());
    if (W > basalt::kernels::kSegMaxT && !solo())
        W = solo_enter(self.slot(), a) ? ver.solo_max_t(rview(self.slot())) : basalt::kernels::kSegMaxT;
    std::vector<int32_t> win((size_t) W), nxt((size_t) W);
    for (int64_t q = a; q < b;) {
        if (r.stop && r.stop()) { e = "cancelled"; return false; }
        const int T = (int) std::min<int64_t>(W, b - q);
        for (int t = 0; t < T; ++t) {
            win[(size_t) t] = (int32_t) ids[q + t];
            nxt[(size_t) t] = (int32_t) ids[q + t + 1];
        }
        int32_t pick = 0;
        basalt::model::DecodeRequest d;
        d.tokens = win.data();
        d.n_tokens = T;
        d.pos = q;
        d.next_token = &pick;
        int keep = T;
        drive.d.prompt = true;   // the pool's tuning counts decode windows only
        basalt::model::Result res = self.decode_window(d);
        if (res.ok()) res = self.decode_kept(&ms, &keep, 1);
        drive.d.prompt = false;
        if (!res.ok()) { e = res.message; return false; }
        if (!commit_settle(e)) return false;
        if (mtp_on) {
            // The slot owns its draft K/V even when its short read runs alone. Only a batch window switches the PLE session.
            const bool own = !self.solo_now();
            if (own) mtp.set_ple_session(bslot_ss[0][(size_t) self.slot()].get());
            const bool ok = mtp.prefill_store(mtp_store_for_slot(self.slot()), ver.final_R_all(), nxt.data(), T, q, e,
                                              batch_spec ? 0 : mtp.first_needed());
            if (own) mtp.set_ple_session(&rview(self.slot()));
            if (!ok) return false;
        }
        q += T;
        if (r.progress) r.progress((int) (q - a));
    }
    return ver.wait_commit(e);
}

bool Engine::read_finish(int b, std::vector<uint32_t>& hist, int64_t& hist_tokens, std::string& e) {
    reading_claims.finish(b);
    sp.set_ple_warm(nullptr, 0, 0, 0);
    if (!drive.d.usage.empty() && stages.empty() && !sp.route_hist_take(hist, hist_tokens)) hist.clear();
    return read_release(hist, true, e);
}

// Between two chunks of a read with other slots' windows between them: the chunk's loan goes back and the prompt path lets go
// of the slot's view, as at the read's end, but the read stays open: the next chunk's slot_read takes the view again, the
// drafters keep the prompt they learned at its first part, and the read keeps its buffers of its own for that chunk.
bool Engine::read_pause(std::string& e) {
    sp.set_ple_warm(nullptr, 0, 0, 0);
    return read_release({}, false, e);
}

bool Engine::read_release(const std::vector<uint32_t>& hist, bool release_own, std::string& e) {
    PromptRead rd(*this, nullptr, nullptr, 0, -1);
    const bool ok = rd.finish(hist, e, release_own);
    // A failed serving read already ends the engine through the error path; this check is the loan-return path's
    // own: a failed loan return with a device error still latched after every card's sync ends the engine too
    // (the first chunk's checkpoint exits the same way, run.cpp) - the context is poisoned and the server
    // restarts it on the next request.  A clean sync leaves the ordinary failure to its caller.
    // cudaDeviceSynchronize covers the current device only: each stage card is synchronised under its own
    // device, and CUDA0 - a -1 part's card, not a stage - is made current and synchronised too (the thread may
    // sit on a stage's device, kv_drain's note), so no card a read's parts can run on is missed.
    if (!ok) {
        cudaError_t dev = cudaDeviceSynchronize();
        const basalt::core::OnDevice on_home(home_dev());
        if (dev == cudaSuccess) dev = cudaDeviceSynchronize();
        for (auto& st : stages) {
            if (dev != cudaSuccess) break;
            const basalt::core::OnDevice on(st->dev);
            dev = cudaDeviceSynchronize();
        }
        if (dev != cudaSuccess) {
            basalt::log::error("basalt serve", "the loan return failed (%s) and the sync surfaces a device error: %s",
                               e.c_str(), cudaGetErrorString(dev));
            basalt::core::end_engine(1);
        }
    }
    sp.set_session(ss);
    if (tp.active) tp.sp.set_session(tp.ss);
    for (auto& st : stages) st->sp.set_session(st->ss);
    if (mtp_on) mtp.set_ple_session(&ss);
    return ok;
}

}  // namespace basalt::models::qwen4exp::serve
