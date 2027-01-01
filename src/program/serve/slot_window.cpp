// src/program/serve/slot_window.cpp - a batch slot's window: its begin, finish, accept, emit and end, and the slot's end and drop.
#include "slot_window.hpp"
#include "batch_plan.hpp"
#include "err_line.hpp"
#include "logprobs.hpp"
#include "prompt_parts.hpp"
#include "state.hpp"
#include "slot_forecast.hpp"
#include "window_guards.hpp"

#include "basalt/core/diag_names.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/log_text.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/protocol.hpp"

namespace basalt::program::serve {

// The slot's next window: its anchor and the drafts its drafter left (as many as the draft policy takes, as its drafter's
// own length rule keeps, or in a confident window as many as the limit).
void Runtime::slot_window_begin(int b, SlotWin& w, int limit) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = slot_session(b);
    w.sampled_forecast = false;
    w.reading = !sl.pend.empty();
    if (sl.gate) {   // a quality gate's forced rows: the gate's tokens at the slot's position, scored as they are fed
        const int64_t remaining = sl.gate->end() - sl.p;
        w.reading = true;
        w.from_sfx = false;
        w.from_grammar = false;
        w.n_neural = 0;
        w.match = 0;
        w.T = (int) std::min<int64_t>({(int64_t) sl.gate_t, remaining, (int64_t) s.max_window(),
                                       (int64_t) (slot_context(b) - sl.p)});
        if (w.T < 1) w.T = 1;
        w.win.assign((size_t) w.T, 0);
        w.out.assign((size_t) w.T, -1);
        for (int i = 0; i < w.T; ++i) w.win[(size_t) i] = sl.gate->token(sl.p + i);
        w.history.clear();
        w.d = {};
        w.d.tokens = w.win.data();
        w.d.n_tokens = w.T;
        w.d.pos = sl.p;
        w.d.next_token = &w.out[(size_t) w.T - 1];
        return;
    }
    w.headless = w.reading && s.prompt_fold_headless();
    if (w.reading) {   // forced rows as the solo request reads them (SessionRequest::read_windows): the anchor and the next ones
        w.T = slot_window_reserve_rows(sl, s);
        w.from_sfx = false;
        w.from_grammar = false;
        w.n_neural = 0;
        w.match = 0;
        w.win.assign((size_t) w.T, 0);
        w.out.assign((size_t) w.T, -1);
        w.win[0] = sl.x;
        std::copy(sl.pend.begin(), sl.pend.begin() + (w.T - 1), w.win.begin() + 1);
        w.history.clear();
        w.d = {};
        w.d.tokens = w.win.data();
        w.d.n_tokens = w.T;
        w.d.pos = sl.p;
        w.d.next_token = w.headless ? nullptr : &w.out[(size_t) w.T - 1];   // a forced row's pick is never used
        return;
    }
    basalt::kernels::SamplerParams& sp = slot_sampling[(size_t) b];
    const int own_limit = s.window_limit(sl.p);
    const int room = (int) std::min<int64_t>({slot_context(b) - sl.p, limit, own_limit > 0 ? own_limit : INT64_MAX});
    const int most = std::min({s.max_window(), room, (int) std::size(sl.dr) + 1});
    const int own = s.own_window(sl.dprob, sl.n_dr);
    const bool is_tree = sl.n_dr > 0 && sl.dprob[0] > 1.5f;
    const bool sampled_req = !(sp.greedy || sp.temperature <= 0.0f);
    const int policy_w = w.packed_rows ? w.packed_rows
                         : sampled_req ? bpolicy->window_with_tail(sl.dprob, sl.n_dr_neural, sl.n_dr)
                                       : bpolicy->window(sl.dprob, sl.n_dr);
    w.T = std::max(1, std::min(is_tree || w.cost_planned ? sl.n_dr + 1 : own > 0 ? own : w.confident ? sl.n_dr + 1 : policy_w, most));
    w.from_sfx = false;
    w.from_grammar = false;
    w.n_neural = 0;
    w.match = 0;
    // A full series can use the model's lookup window. Only the short copy extensions use WideVerify.
    const int64_t remaining = std::min<int64_t>(room, sl.max_new - sl.produced);
    const int copy_cap = (int) std::min<int64_t>({remaining, s.max_lookup_window(), WideVerify::kRows});
    const bool greedy = sp.greedy || sp.temperature <= 0.0f;
    const bool guarded = sl.guard && sl.guard->on();
    const bool sampled = sampled_copies(b);
    const int widest =
        greedy && !guarded && !sl.script_guard.on ? s.max_greedy_lookup_window() : s.max_lookup_window();
    const auto rows_for = [&](int cap) {
        return basalt::spec::SuffixDrafter::lookup_rows(most, widest, remaining, greedy, guarded, cap);
    };
    const int lookup = rows_for(0);
    const bool solo_copy = o.gpus.cards.size() == 1 && lone_round && bs.size() == 1 && !o.reproducible && !w.confident &&
                           plain_copy(sl, s) && verify_plain_ids(sl, sp);
    const bool forecast = solo_copy && !sl.n_dr && sl.produced >= 24 && copy_cap >= 8;
    bool forecast_copy = false;
    if (sl.sfx && most >= 2) {
        const bool adaptive = (sampled || guarded) && widest > most && remaining > most;
        // With no drafter, keep the slot's full record forecast, including its grammar pruning.
        const int series_rows = adaptive && !forecast ? rows_for(sl.wide_copy.series_cap(s.max_window(), widest)) : lookup;
        const int extra = lone_round && greedy && !guarded
            ? s.solo_series_rows({sl.windows, sl.solo_windows, sl.drafts_offered, sl.drafts_accepted}) : 0;
        const int rows = extra > series_rows && extra <= remaining ? extra : series_rows;
        const int probe = adaptive ? rows_for(widest) : lookup;
        const size_t need = (size_t) std::max(rows, probe);
        if (need > sl.sbuf.size()) sl.sbuf.resize(need);
        const bool fields = lone_round && !w.confident && sl.imgs.empty() && sl.lp_top < 0 && !sl.script_guard.on && sl.bias.empty();
        int series = rows > most ? series_window(*sl.sfx, (size_t) sl.produced, rows, sl.sbuf.data(),
                                                 greedy ? sl.dr : nullptr, greedy ? sl.n_dr : 0, fields) : 0;
        // Only the full borrowed shape is worth capturing. A partial match leaves the ordinary lookup policy intact.
        if (rows > series_rows && series + 1 != rows) series = 0;
        if (series > 0) {
            w.T = series + 1;
            w.from_sfx = true;
        } else {
            const int got = sl.sfx->propose(probe - 1, sl.sbuf.data());
            w.match = sl.sfx->last_match();
            // Price the original four rows for an already trusted full copy. Other matches use the request's earned width.
            const bool trusted = solo_copy && sampled && !guarded && !sl.n_dr && lookup == most && copy_cap >= 16 &&
                                 w.match >= 24 && got >= 15 && bpolicy->lookup_rate(w.match, sampled) >= 0.90;
            const int offered = adaptive && !trusted ? rows_for(sl.wide_copy.cap(s.max_window(), widest, w.match)) : lookup;
            const int k = std::min(got, offered - 1);
            const bool allow_override = lone_round && w.match >= basalt::spec::SuffixDrafter::LONG_ORDER &&
                                        (is_tree || sl.n_dr == 0 || sl.dprob[0] < 0.85f);
            if (k > 0 && basalt::spec::SuffixDrafter::lookup_adopt_allowed(
                             sl.n_dr, sl.sbuf[0], sl.n_dr > 0 ? sl.dr[0] : -1, allow_override, !greedy)) {
                const bool parts = greedy && is_tree && !std::equal(sl.sbuf.begin(), sl.sbuf.begin() + std::min(k, sl.n_dr), sl.dr);
                const int neural_n = std::min(sampled_req ? std::min(sl.n_dr_neural, sl.n_dr) : sl.n_dr, most - 1);
                const basalt::spec::DraftPolicy::Pick pk = own > 0 || is_tree
                    ? bpolicy->choose(w.T, k, w.match, sampled, parts)
                    : bpolicy->choose_window(sl.dprob, neural_n, k, w.match, sampled, sampled_req);
                if (pk.lookup && (!(w.cost_planned && own > 0) || pk.t >= w.T)) {
                    w.T = std::min(pk.t, offered);
                    w.from_sfx = true;
                    forecast_copy = adaptive && !trusted && w.T > lookup;
                    if (trusted && w.T == 4)
                        w.T = w.match >= 32 && got >= WideVerify::kRows - 1 ? WideVerify::kRows : 16;
                }
            }
        }
    }
    int T = w.T;
    std::copy(sl.dprob, sl.dprob + std::min(T - 1, sl.n_dr), w.chance);
    w.win.assign((size_t) std::max(T, most), 0);
    w.win[0] = sl.x;
    std::copy_n(w.from_sfx ? sl.sbuf.data() : sl.dr, T - 1, w.win.begin() + 1);
    bool grammar_added = false;
    w.n_neural = w.from_sfx ? 0 : (T - 1);
    if (sl.guard != nullptr && sl.guard->on() && most >= 2 && !(is_tree && !w.from_sfx)) {
        const int n_in = T - 1;
        // a copy wider than the drafter's window keeps its own rows: every token the grammar takes stays in it
        const int width = w.from_sfx && T > s.max_window() ? std::min(T, s.max_lookup_window()) : most;
        const int cap = (int) std::min<int64_t>((int64_t) (width - 1), std::max<int64_t>(0, sl.max_new - sl.produced - 1));
        const bool allow_extend = w.from_sfx || sp.greedy || sp.temperature <= 0.0f;
        int max_extend_kept = 0;
        if (allow_extend) {
            double joint = 1.0;
            for (; max_extend_kept < n_in; ++max_extend_kept) {
                joint *= w.from_sfx ? bpolicy->lookup_rate(w.match, sampled) : bpolicy->chance_rate(w.chance[max_extend_kept]);
                if (joint < 0.60) break;
            }
        }
        // Sessions returning copy_drafts() == false are pruning-only under grammars by design (no forced appends).
        const auto gr = sl.guard->refine_drafts(w.win.data() + 1, n_in, cap, s.copy_drafts(), allow_extend, false, max_extend_kept);
        if (gr.pruned || gr.added) {
            const bool sampled_neural = !(sp.greedy || sp.temperature <= 0.0f) && !w.from_sfx;
            T = w.T = basalt::program::grammar::Guard::window_drafts(gr, most - 1, sampled_neural) + 1;
            w.from_grammar = true;
            grammar_added = gr.added;
            if (!w.from_sfx) w.n_neural = gr.kept;
        }
    }
    // The greedy target checks the entire chain and stops at the first
    // mismatch. Keep MTP's probability calibration separate from the tail.
    bool appended = false;
    // At width three, match the committed anchor plus both neural picks.
    const bool pair = T == 3 && sl.n_dr >= 2 && sl.n_dr <= 3;
    if (solo_copy && sp.greedy && !w.from_sfx && !w.from_grammar && !is_tree &&
        (pair || (T == 4 && sl.n_dr == 3)) &&
        (pair ? sl.dprob[0] * sl.dprob[1] >= 0.90f : sl.dprob[0] * sl.dprob[1] * sl.dprob[2] >= 0.80f)) {
        const int cap = std::min(16, copy_cap);
        int n = record_tail(*this, sl.ids, sl.produced, w.win.data() + T - 3, cap - T, sl.sbuf.data(), pair);
        if (n && sl.guard && sl.guard->on()) {
            // Prune the complete speculative chain on a copy of the grammar state.
            // Never add forced tokens here. The normal scan and masked redraw
            // still check each emitted row against the live guard.
            int32_t chain[15];
            const int neural = T - 1;
            std::copy_n(sl.dr, neural, chain);
            std::copy_n(sl.sbuf.data(), n, chain + neural);
            const int offered = neural + n;
            const auto legal = sl.guard->refine_drafts(chain, offered, offered, false, false, false);
            const int rows = 1 + legal.kept;
            n = rows >= 16 ? 16 - T : rows >= 12 ? 12 - T : rows >= 8 ? 8 - T : rows >= 6 ? 6 - T : 0;
        }
        if (n) {
            // The policy can choose three while the allocated window still holds four.
            w.win.resize((size_t) T);
            w.win.insert(w.win.end(), sl.sbuf.begin(), sl.sbuf.begin() + n);
            std::fill_n(w.chance + T - 1, n, 0.0f);
            w.T = T += n;
            appended = true;
        }
    }
    // Only unmasked single-slot requests can extend the neural chain.
    // Preserve the original picks for calibration and log no confidence for
    // the suffix. The target draws at the original absolute token counters.
    if (solo_copy && !appended && !guarded && (T == 3 || T == 4) && w.n_neural == T - 1 &&
        sl.n_dr >= T - 1 && !w.from_sfx && !w.from_grammar && !is_tree) {
        const int cap = std::min(16, copy_cap);
        const int n = rejoin_tail(*this, *sl.sfx, w.win.data() + 1, sl.dprob, T, cap, sl.sbuf.data(), sampled);
        if (n) {
            w.win.resize((size_t) T);
            w.win.insert(w.win.end(), sl.sbuf.begin(), sl.sbuf.begin() + n);
            std::fill_n(w.chance + T - 1, n, 0.0f);
            w.T = T += n;
            appended = true;
        }
    }
    if (forecast && (T < 8 || (forecast_copy && T < copy_cap))) {
        const int proposed = row_forecast(*this, sl, copy_cap, sl.sbuf.data(), lookup > most);
        const int n = sampled ? sl.wide_verify.forecast_drafts(proposed) : proposed;
        if (n >= T) {
            w.sampled_forecast = sampled;
            w.win.resize(1);
            w.win.insert(w.win.end(), sl.sbuf.begin(), sl.sbuf.begin() + n);
            w.T = T = 1 + n;
            w.n_neural = 0;
            w.from_sfx = false;
            std::fill_n(w.chance, n, 0.0f);
            appended = true;
        }
    }
    // A series can stop anywhere between 16 and 32. Trim only its suffix,
    // before building the sampler history, request and accounting.
    if (o.gpus.cards.size() == 1 && T > WideVerify::kRows / 2 && T <= WideVerify::kRows && s.max_window() == 4 && !o.reproducible) {
        const bool low_ram = basalt::platform::ram_guard_level() != basalt::platform::RamLevel::Ok;
        w.T = T = std::min(T, sl.wide_verify.rows(sl.windows, low_ram));
    }
    w.win.resize((size_t) T);
    w.out.assign((size_t) T, -1);
    w.d = {};
    w.d.tokens = w.win.data();
    w.d.n_tokens = T;
    w.d.pos = sl.p;
    w.d.output_remaining = sl.max_new - sl.produced;
    (T > 1 ? w.d.row_tokens : w.d.next_token) = w.out.data();
    w.tree_acc = -1;
    if (T > 1 && !w.from_sfx && !w.from_grammar && !appended) w.d.tree_accepted = &w.tree_acc;
    w.d.sampling = &sp;
    // Permission for the next drafter only. Leave deterministic, constrained
    // and batched workloads on their original uninterrupted graph.
    w.d.probe_first_draft = lone_round && bs.size() == 1 && !w.confident && !o.reproducible &&
        !sp.greedy && sp.temperature > 0.0f && sp.think_temperature < 0.0f && !is_tree &&
        !w.from_grammar && (!sl.guard || !sl.guard->on()) && sl.imgs.empty() &&
        sl.lp_top < 0 && !sl.script_guard.on && sl.bias.empty() && s.batch_rows() == 0 &&
        s.max_window() == 4 && s.max_lookup_window() >= WideVerify::kRows && s.measured_rounds() && s.copy_drafts();
    w.d.drawn_drafts = !w.from_sfx && !grammar_added && !appended && T > 1;
    if (sl.pen_n > 0) {
        w.history.resize((size_t) T * sl.pen_n);
        basalt::kernels::penalty_rows(sl.ids.data(), (int64_t) sl.ids.size(), w.win.data(), T, sl.pen_n, w.history.data());
        w.d.history = w.history.data();
        w.d.history_len = sl.pen_n;
    }
    sp.counter = (uint64_t) (sl.drawn0 + sl.produced);
    if (sample_proposals(w.d, w.n_neural)) w.d.proposal_rows = &w.T;
}

// The slot's window is drawn: the accepted drafts, the grammar's mask, the logprobs, the tokens out, the rows it keeps, the
// slot's next drafts (made while the tokens go out), and its end.
bool Runtime::slot_window_finish(int b, SlotWin& w) {
    if (!slot_window_accept(b, w)) return false;
    basalt::model::ModelSession* s = &slot_session(b);
    const Clock::time_point kept0 = Clock::now();
    if (const basalt::model::Result r = s->decode_kept(&s, &w.kept, 1); !r.ok()) {
        emit_err("%s", r.message.c_str());
        return false;
    }
    gap_work_ms += std::chrono::duration<double, std::milli>(Clock::now() - kept0).count();
    if (w.want > 0) {
        const Clock::time_point draft0 = Clock::now();
        const basalt::model::Result r = s->draft_begin(bs[(size_t) b].x, bs[(size_t) b].p, w.want);
        gap_work_ms += std::chrono::duration<double, std::milli>(Clock::now() - draft0).count();
        if (!r.ok() && r.status != basalt::model::Status::NotImplemented) {
            emit_err("%s", r.message.c_str());
            return false;
        }
        w.drafting = r.ok();
    }
    return slot_window_end(b, w);
}

// The window's accepted drafts, grammar, logprobs and tokens; the rows it keeps (w.kept); whether drafts follow (w.want).
bool Runtime::slot_window_accept(int b, SlotWin& w) {
    {
        BSlot& sl = bs[(size_t) b];
        if (sl.gate) {   // every fed row stays; scored rows go to the gate before the position moves
            basalt::model::ModelSession& s = slot_session(b);
            const int T = w.T;
            if (sl.gate_score) {
                std::vector<float> lg((size_t) n_vocab);
                for (int t = 0; t < T; ++t) {
                    if (const basalt::model::Result r = s.copy_logits(t, lg.data()); !r.ok()) {
                        emit_err("%s", r.message.c_str());
                        return false;
                    }
                    std::string gerr;
                    if (!sl.gate->score(sl.p + t, std::vector<float>(lg), gerr)) {
                        emit_err("%s", gerr.c_str());
                        return false;
                    }
                }
            }
            sl.ids.insert(sl.ids.end(), w.win.begin(), w.win.end());
            sl.p += T;
            sl.produced += T;
            sl.x = sl.p < sl.gate->end() ? sl.gate->token(sl.p) : w.win.back();
            w.kept = T;
            w.a = 0;
            w.line.clear();
            w.fin = nullptr;
            w.want = 0;
            w.drafting = false;
            return true;
        }
    }
    if (w.reading) {   // every row stays; the slot's next token is the prompt's next one
        BSlot& sl = bs[(size_t) b];
        const int T = w.T;
        sl.ids.insert(sl.ids.end(), w.win.begin(), w.win.end());
        if (sl.sfx)
            for (int i = 0; i < T; ++i) sl.sfx->append(sl.pend[(size_t) i]);
        sl.p += T;
        sl.x = sl.pend[(size_t) T - 1];
        sl.pend.erase(sl.pend.begin(), sl.pend.begin() + T);
        w.kept = T;
        w.a = 0;
        w.line.clear();
        w.fin = nullptr;
        w.want = 0;
        w.drafting = false;
        return true;
    }
    std::vector<float> lp_rows;   // a logprobs slot's kept rows (row_logprobs)
    bool grammar_dead = false;    // the grammar allowed no token: the slot ends as an error after this window
    const auto failed = [&](const std::string& m) {
        emit_err("%s", m.c_str());
        return false;
    };
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = slot_session(b);
    const int T = w.T;
    std::vector<int32_t>& win_ = w.win;
    std::vector<int32_t>& out_ = w.out;
    int a = 0;
    if (w.tree_acc >= 0) a = w.tree_acc;
    else while (a < T - 1 && win_[(size_t) a + 1] == out_[(size_t) a]) ++a;
    const int64_t ctx = slot_context(b);
    int emit_a = a;   // last row whose pick is emitted (-1 if grammar hits a dead end on row 0)
    {
        const int max_emit = sl.stop
            ? 1
            : (int) std::min<int64_t>(std::max<int64_t>(0, sl.max_new - sl.produced),
                                      std::max<int64_t>(1, ctx - sl.p - 1));
        const basalt::kernels::SamplerParams& sp = slot_sampling[(size_t) b];
        const bool cont_ok = w.tree_acc < 0 && (!w.d.drawn_drafts || sp.greedy || sp.temperature <= 0.0f);
        std::string why;
        const WindowGuardStatus wgs = check_window_guards(
            sl.script_guard, script_vocab.get(), sl.guard.get(), win_.data(), out_.data(), T, 0, emit_a, a, max_emit,
            o.eos_ids, sl.bias, n_vocab, grammar_dead, sl.grammar_resamples,
            [&](int scan_from, int cur_a) {
                int scan_rows = scan_from;
                for (int i = scan_from; i <= cur_a; ++i) {
                    ++scan_rows;
                    const int32_t y = out_[(size_t) i];
                    const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
                    if (eos || sl.stop || sl.produced + scan_rows >= sl.max_new || sl.p + scan_rows + 2 > ctx) break;
                }
                return scan_rows;
            },
            [&](int miss, int32_t y) {
                // If the masked pick equals the next already-verified linear draft token, rows miss+1.. ran on the
                // exact same prefix, KV state, penalty history, and RNG counter; keep accepting and scanning them.
                const bool y_eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
                return cont_ok && miss + 1 < T && win_[(size_t) miss + 1] == y && !y_eos && !sl.stop &&
                       sl.produced + (miss + 1) < sl.max_new && sl.p + (miss + 1) + 2 <= ctx;
            },
            [&](int row, const uint32_t* allow_mask, size_t, const float* bias, int32_t& t) {
                const basalt::model::Result r = s.resample_row(row, allow_mask, bias, t);
                if (!r.ok()) why = r.message;
                return r.ok();
            },
            [&](int row, std::vector<float>& lg) {
                const basalt::model::Result r = s.copy_logits(row, lg.data());
                if (!r.ok()) why = r.message;
                return r.ok();
            });
        if (wgs != WindowGuardStatus::ok) {
            const char* fallback_err = wgs == WindowGuardStatus::script_failed ? "the script filter draw failed"
                                                                               : "the masked draw failed";
            return failed(why.empty() ? fallback_err : why);
        }
    }
    sl.drafts_offered += T - 1;
    sl.drafts_accepted += std::max(0, emit_a);
    ++sl.windows;
    // A short tail after a shared round cannot amortize a new solo graph.
    sl.solo_windows = lone_round ? sl.solo_windows + 1 : 0;
    std::string line = emit_a >= 0 ? ("BT " + std::to_string(b)) : std::string();
    const char* fin = nullptr;
    const int64_t sent0 = sl.produced;
    if (sl.lp_top >= 0 && emit_a >= 0) {   // the kept rows' logprobs, read before the drafts touch the head
        lp_rows.resize((size_t) (emit_a + 1) * basalt::kernels::kLogprobStride);
        if (const basalt::model::Result r = s.row_logprobs(0, emit_a + 1, out_.data(), sl.lp_top, lp_rows.data()); !r.ok())
            return failed(r.message);
    }
    for (int i = 0; i <= emit_a && fin == nullptr; ++i) {
        const int32_t y = out_[(size_t) i];
        if (sl.lp_top >= 0)   // ahead of the BT line
            basalt::protocol::emit_text("BP " + std::to_string(b) +
                                        logprob_fields(lp_rows.data() + (size_t) i * basalt::kernels::kLogprobStride, y, sl.lp_top) + "\n");
        sl.ids.push_back(i == 0 ? win_[0] : (w.tree_acc >= 0 ? out_[(size_t) i - 1] : win_[(size_t) i]));
        ++sl.produced;
        ++sl.p;
        sl.x = y;
        if (sl.sfx) sl.sfx->append(y);
        line += " " + std::to_string(y);
        const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
        fin = eos ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new || sl.p + 2 > ctx ? "length" : nullptr;
    }
    if (grammar_dead && fin == nullptr) fin = "error";
    const int emitted = (int) (sl.produced - sent0);
    w.kept = emitted;
    if (w.kept == 0) {
        // Grammar dead-ended on row 0: commit row 0 (the previously emitted token) without emitting the forbidden pick.
        sl.ids.push_back(win_[0]);
        ++sl.p;
        w.kept = 1;
    }
    stats_window(b, T - 1, std::max(0, emit_a), emitted);
    sl.n_dr = 0;
    sl.n_dr_neural = 0;
    w.a = a;
    w.line = line;
    w.fin = fin;
    w.want = fin == nullptr && s.max_window() > 1 ? drafts_ahead(T, s.max_window()) : 0;
    // A fully matched short window may offer a third step. The drafter
    // decides whether to use it after seeing the second pick.
    if (w.want == 2 && T == 2 && a == 1 && w.d.probe_first_draft && ctx - sl.p >= 4 &&
        sl.max_new - sl.produced >= 4 && s.max_window() == 4) {
        const int bound = s.window_limit(sl.p);
        if ((bound <= 0 || bound >= 4) && s.next_drafts(2, T, a) == 3) w.want = 3;
    }
    // a lone slot as the solo loop: no drafter pass when prompt lookup already holds a long, reliable match at the new tail
    // (the token test is the window's own room up to the drafter's fill cap: a lookup proposal never holds more than
    // max_window() - 1 tokens, so a window of 8 skips on the 7 it can carry; above that the cap decides)
    if (w.want > 0 && sl.sfx && lone_round) {
        const int k = sl.sfx->propose(s.max_window() - 1, sl.sbuf.data());
        const int m = sl.sfx->last_match();
        // a request whose grammar is on never skips: refine_drafts may prune every lookup proposal, and the launch is
        // what leaves the neural drafts behind them
        const bool grammar_window = sl.guard != nullptr && sl.guard->on();
        if (sl.sfx->replaces_launch(m, k, s.max_window(), bpolicy->lookup_rate(m, sampled_copies(b)) >= 0.90, grammar_window)) {
            w.want = 0;
            w.sfx_skip = m;
            w.sfx_skip_k = k;
        } else if (w.from_sfx && !w.match && !grammar_window && w.kept == T && s.skip_draft_for_series(T) &&
                   series_continues(s, *sl.sfx, (size_t) sl.produced, T, sl.p,
                                    std::min<int64_t>(ctx - sl.p, sl.max_new - sl.produced), sl.sbuf.data())) {
            w.want = 0;
        }
    }
    if (w.want > 0 && o.gpus.cards.size() == 1 && lone_round && bs.size() == 1 && !o.reproducible && sl.produced >= 24 &&
        plain_copy(sl, s) && verify_plain_ids(sl, slot_sampling[(size_t) b])) {
        const int bound = s.window_limit(sl.p);
        const int cap =
            (int)std::min<int64_t>({32, bound > 0 ? bound : 32, slot_context(b) - sl.p, sl.max_new - sl.produced, s.max_lookup_window()});
        if (row_forecast(*this, sl, cap, sl.sbuf.data())) w.want = 0;
    }
    w.drafting = false;
    return true;
}

// The tokens go out: the write itself is timed for the gap warning's emit.
void Runtime::slot_window_emit(int b, SlotWin& w) {
    if (w.reading || w.emitted) return;
    w.emitted = true;
    double emit_ms_w = 0;
    {
        const basalt::core::trace::Scope es(basalt::core::trace::Site::emit, &emit_ms_w);
        if (!w.line.empty()) basalt::protocol::emit_text(w.line + "\n");
    }
    gap_emit_ms += emit_ms_w;
    if (auto& timing = bs[(size_t)b].decode_timing) timing->emit_ms += emit_ms_w;
    if (auto& first = bs[(size_t) b].first_token_timing; first && !first->emitted && !w.line.empty()) {
        // the time before this window's round is the wait for a batch round
        if (w.round0 >= first->last) first->mark(FirstTokenTiming::Other, w.round0);
        first->first_token(Clock::now());
    }
}

// The tokens go out while the drafts run; then the drafts are read, and the slot ends or goes on.
bool Runtime::slot_window_end(int b, SlotWin& w) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = slot_session(b);
    const int T = w.T, a = w.a;
    const char* fin = w.fin;
    if (w.reading) {   // the prompt read: its turn checkpoint, as the solo request takes it
        if (sl.gate && (sl.p >= sl.gate->end() || sl.p >= slot_context(b))) {   // the gate's stream is fed whole, or the slot's context ends it as a solo gate's does: flush its rows and end the slot
            std::string gerr;
            const bool ok = sl.gate->finish(gerr);
            sl.gate.reset();
            if (!ok) {
                emit_err("%s", gerr.c_str());
                return false;
            }
            sl.gap_armed = false;
            end_slot(b, "length");
            return true;
        }
        auto& first = sl.first_token_timing;
        if (first && !first->emitted) {
            if (w.round0 >= first->last) first->mark(FirstTokenTiming::Other, w.round0);
            first->mark(FirstTokenTiming::Windows, Clock::now());
            ++first->windows;
        }
        if (sl.p == sl.pend_check) {
            if (!slot_turn_checkpoint(b)) {
                emit_err("saving a conversation checkpoint failed: %s", err.c_str());
                return false;
            }
            // The reply header can advance the same state on a different stream. Let the snapshot land first.
            if (!sl.pend.empty()) ckd_finish();
            if (first && !first->emitted) first->mark(FirstTokenTiming::Checkpoint, Clock::now());
        }
        sl.gap_armed = false;   // the first window after a read is not judged
        return true;
    }
    slot_window_emit(b, w);
    if (T == WideVerify::kRows && s.max_window() == 4 && !s.window_cold() && s.window_capture_ms() == 0) {
        // Expert counts can trail the router by a window. Use the request's
        // observed misses, including work on a separate expert thread.
        if (const auto* tally = stats.slot(b)) {
            const auto& look = tally->look;
            sl.wide_verify.observe(sl.windows, w.win_ms, look.lookups > look.hits || look.files > 0);
        }
    }
    if (auto& timing = sl.decode_timing) {
        timing->rows += w.T;
        timing->verify_ms += w.win_ms;
        timing->launch_ms += w.parts.launch_ms;
        timing->host_ms += w.parts.host_ms;
    }
    {   // the decode gap warnings: judge this window's gap since the slot's previous emit, and keep its baselines
        const Clock::time_point now = Clock::now();
        WindowRecord rec;
        rec.slot = b;
        rec.site = "batch_window";
        rec.emitted = now;
        rec.emit_ms = gap_emit_ms - sl.emit0;
        rec.gap_ms = sl.gap_armed ? std::chrono::duration<double, std::milli>(now - sl.last_emit).count() : -1;
        rec.window_ms = w.win_ms;
        rec.round_ms = std::max(0.0, gap_work_ms - sl.work0 - w.win_ms);
        // the same difference of the offload total, without this window's own offload as it went into it: the other
        // decode work inside round_ms that computed CPU experts instead of waiting for the GPU
        const double own_off_ms = w.have_parts ? std::min(w.win_ms, std::max(0.0, w.parts.cpu_offload_ms)) : 0;
        rec.round_offload_ms = std::max(0.0, gap_offload_ms - sl.off0 - own_off_ms);
        rec.kv_ms = 0;
        rec.idle_ms = gap_idle_ms - sl.idle0;
        // the between-rounds span holds the idle wait too: the command time is what is left of it
        rec.command_ms = std::max(0.0, (gap_between_ms - sl.between0) - rec.idle_ms);
        rec.have_parts = w.have_parts;
        rec.parts = w.parts;
        rec.excluded = s.window_cold();
        if (gaps.on_window(rec)) basalt::core::trace::mark(basalt::core::trace::Site::gap_over_bar, (int64_t) rec.gap_ms);
        trace_on_gap(rec);   // --trace-gap-ms: a gap this long dumps the flight recorder
        sl.last_emit = now;
        sl.idle0 = gap_idle_ms;
        sl.between0 = gap_between_ms;
        sl.work0 = gap_work_ms;
        sl.off0 = gap_offload_ms;
        sl.emit0 = gap_emit_ms;
        sl.gap_armed = true;
        if (!w.line.empty()) decode_tokens += w.kept;   // an empty line: the grammar's dead end on row 0 sent no token
    }
    basalt::core::progress_beat();
    if (w.drafting) {
        const int max_n = std::min(s.max_window() - 1, (int) std::size(sl.dr));
        const auto need = [&](const float* c, int j, int m) { return (j == 0 && sl.sfx) || w.confident || bpolicy->may_verify(c, j, m); };
        const Clock::time_point draft0 = Clock::now();
        if (const basalt::model::Result r = s.draft_end(sl.dr, sl.dprob, max_n, sl.n_dr, need); !r.ok()) {
            emit_err("%s", r.message.c_str());
            return false;
        }
        sl.n_dr_neural = sl.n_dr;
        gap_work_ms += std::chrono::duration<double, std::milli>(Clock::now() - draft0).count();
        // a lone slot as the solo loop: confident drafts that re-enter text the conversation holds go on from it (prompt lookup)
        if (lone_round && sl.sfx && sl.n_dr >= 4 && sl.n_dr < max_n) {
            double joint = 1.0;
            for (int i = 0; i < sl.n_dr; ++i) joint *= (double) sl.dprob[i];
            const basalt::kernels::SamplerParams& ssp = slot_sampling[(size_t) b];
            const bool sampled_req = !(ssp.greedy || ssp.temperature <= 0.0f);
            const bool allow_tail = !sampled_req ||
                                    bpolicy->window(sl.dprob, sl.n_dr_neural, /*causal=*/true) >=
                                        std::min(sl.n_dr_neural + 1, bpolicy->max_t());
            if (joint >= 0.60 && allow_tail) {
                int tail_match = 0;
                const int ext = sl.sfx->propose_after(sl.dr, (size_t) sl.n_dr, max_n - sl.n_dr, sl.dr + sl.n_dr, &tail_match);
                if (ext > 0 && tail_match >= 6) {
                    const float q = (float) bpolicy->lookup_rate(tail_match, sampled_copies(b));
                    for (int j = 0; j < ext; ++j) sl.dprob[sl.n_dr + j] = q;
                    sl.n_dr += ext;
                }
            }
        }
    } else {
        sl.n_dr = 0;   // drafts are the next window's only: a round that drafted nothing leaves none behind
        sl.n_dr_neural = 0;
    }
    // The policy's lesson for this window, as the solo loop's observe_policy takes it. A window whose launch the lookup
    // skipped is a lookup window too and must reach the rate, or the rate freezes at the value that started the skipping
    // and a bad decision can never be unlearned. (w.sfx_skip is the NEXT window's match, never this one's.)
    if (fin == nullptr) {
        const bool sampled = sampled_copies(b);
        if (w.sampled_forecast) sl.wide_verify.observe_forecast(a);
        if (sampled || (sl.guard && sl.guard->on()))
            sl.wide_copy.observe(s.max_window(), s.max_lookup_window(), w.from_sfx, w.match, T, a);
        const bool mixed = w.from_grammar || (!w.from_sfx && w.n_neural < T - 1);
        if (w.solo || !w.drafting) {
            const double ms = s.window_cold() ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - w.round0).count() - s.window_capture_ms();
            if (!mixed) {
                if (w.from_sfx) bpolicy->observe(true, T, a, w.match, ms, sampled);
                else bpolicy->observe_window(w.chance, T, a, ms);
            } else {
                if (T <= basalt::spec::DraftPolicy::kMaxT) bpolicy->observe_cost(T, ms);
                if (!w.from_sfx && w.n_neural > 0) bpolicy->observe_chances(w.chance, w.n_neural + 1, std::min(a, w.n_neural));
            }
        } else if (!w.from_sfx) {
            if (!mixed) bpolicy->observe_chances(w.chance, T, a);
            else if (w.n_neural > 0) bpolicy->observe_chances(w.chance, w.n_neural + 1, std::min(a, w.n_neural));
        }
    }
    if (!basalt::core::diagnostic_names().draft_log.empty()) {
        FILE* const f = draft_log();
        if (f != nullptr) {
            const auto msd = [](Clock::time_point x, Clock::time_point y) {
                return std::chrono::duration<double, std::milli>(y - x).count();
            };
            const Clock::time_point tw0 = w.tw0 != Clock::time_point{} ? w.tw0 : w.round0;
            const Clock::time_point tw1 = w.tw1 != Clock::time_point{} ? w.tw1 : Clock::now();
            std::fprintf(f, "W %d %d %d %.3f %.3f %.3f", T, a, w.from_sfx ? 1 : 0, msd(w.round0, tw0), msd(tw0, tw1),
                         msd(tw1, Clock::now()));
            for (int i = 0; i < T - 1; ++i)
                std::fprintf(f, " %.4f", i < (int) std::size(w.chance) ? (double) w.chance[i] : 0.0);
            std::fputc('\n', f);
            // one line per skipped drafter launch (the K counter)
            if (w.sfx_skip > 0) std::fprintf(f, "K %d %d %d\n", w.sfx_skip, w.sfx_skip_k, s.max_window());
            if (fin != nullptr) std::fflush(f);
        }
    }
    if (fin != nullptr) end_slot(b, fin);
    std::fflush(stdout);
    return true;
}

void Runtime::end_slot(int b, const char* fin) {
    BSlot& sl = bs[(size_t) b];
    if (sl.gate) sl.gate.reset();   // a gate stream that did not finish whole (cancelled): its scored rows are already written
    for (const std::string& l : gaps.take_lines()) basalt::log::raw_text(l);   // the last gap warning lines first
    if (const std::string sum = gaps.take_request_summary(b); !sum.empty()) basalt::log::raw_text(sum);
    // the request's expert lookups (hits, lookups, offloaded): the windows it ran in, shared ones counted for each slot
    const SlotTally* tl = stats.slot(b);
    const LookupCounts lc = tl != nullptr ? tl->look : LookupCounts{};
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
    std::printf("BDONE %d %lld %s %.1f %lld %lld %lld %lld %lld %lld %lld\n", b, (long long) sl.produced, fin, ms,
                (long long) sl.drafts_accepted, (long long) sl.drafts_offered, (long long) sl.windows,
                (long long) lc.hits, (long long) lc.lookups, (long long) lc.offloaded, (long long) lc.files);
    if (sl.decode_timing && sl.windows > 0) {
        const auto& timing = *sl.decode_timing;
        const auto adapt = slot_session(b).decode_adapt_stats();
        const double w = (double) sl.windows;
        basalt::log::info("basalt decode timing", "%lld windows, slot %d, avg T %.2f, %.2f tokens/window, "
                          "%.2f ms/window: shared verify %.2f", (long long) sl.windows, b, timing.rows / w,
                          (sl.produced - timing.first_tokens) / w, ms / w, timing.verify_ms / w);
        basalt::log::info("basalt decode host", "ms/window: shared graph launch %.3f, shared verify host %.3f, "
                          "emit %.3f; shared adapt thread %.3f; shared swaps copied %.1f MiB in, %.1f MiB out",
                          timing.launch_ms / w, timing.host_ms / w, timing.emit_ms / w,
                          (double) (adapt.worker_ns - timing.adapt0.worker_ns) / (w * 1e6),
                          (double) (adapt.in_bytes - timing.adapt0.in_bytes) / 1048576.0,
                          (double) (adapt.out_bytes - timing.adapt0.out_bytes) / 1048576.0);
    }
    if (sl.decode_timing && sl.decode_timing->kv_parks)
        basalt::log::info("basalt decode timing", "slot %d: KV pool parks %d, %.1f ms of %.1f ms elapsed",
                          b, sl.decode_timing->kv_parks, sl.decode_timing->kv_park_ms, ms);
    if (!sl.sum_prompt.empty()) {   // the request's summary, as a solo request prints it
        if (sl.first_token_timing && sl.first_token_timing->emitted)
            basalt::log::info("basalt serve", "%s", sl.first_token_timing->line().c_str());
        const double all_ms = sl.sum_ms + ms;
        basalt::log::info("basalt serve", "%s, %lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld, %zu checkpoints%s",
                          sl.sum_prompt.c_str(), (long long) sl.produced, all_ms, all_ms > 0 ? 1000.0 * sl.produced / all_ms : 0.0,
                          (long long) (sl.sum_drafts_accepted + sl.drafts_accepted), (long long) (sl.sum_drafts_offered + sl.drafts_offered),
                          sl.checks.size(), std::strcmp(fin, "cancel") == 0 ? " (cancelled)" : "");
        log_expert_counts(sl.sum_hits + lc.hits, sl.sum_lookups + lc.lookups, sl.sum_offloaded + lc.offloaded);
    }
    const bool was_swapped = sl.swapped;
    // A swapped slot's cells are in RAM already: keep its conversation in the RAM tier so a request ended with `room`
    // (or cancelled while preempted) continues on the next turn instead of reading its prompt again.
    // A decode-only slot's swapped cells hold steered live state, never parked under adapter 0.
    if (was_swapped && !sl.decode_only && o.prompt_cache > 0 && !sl.ids.empty() && conversations.has_value() && conversations->enabled()) {
        basalt::core::SavedConversation image;
        image.live.ids = std::move(sl.ids);
        image.live.imgs = std::move(sl.imgs);
        image.live.state_a.assign(sl.swap_state.begin(), sl.swap_state.end());
        image.kv = std::move(sl.swap);
        image.checkpoints = std::move(sl.checks);
        image.adapter = sl.adapter;
        const size_t bytes = image.bytes();
        const size_t tokens = image.live.ids.size();
        if (conversations->put(std::move(image), 0)) {
            basalt::log::info("basalt serve", "conversation cache: the swapped conversation of %zu tokens went to RAM (%.0f MiB)",
                              tokens, (double) bytes / 1048576.0);
            report_conversations();
        }
    }
    sl.swapped = false;
    sl.swap.clear();
    sl.swap_state.clear();
    sl.active = false;
    sl.gap_armed = false;   // the slot's next request starts its gaps afresh (its first window is never judged)
    if (sl.decode_only) {
        slot_session(b).set_adapter(0);
        if (!was_swapped && o.prompt_cache > 0 && sl.neutral_snap.has_value()) {
            ckd_finish();
            if (restore_slot_checkpoint(b, *sl.neutral_snap)) {
                sl.ids = std::move(sl.neutral_snap->ids);
                sl.imgs = std::move(sl.neutral_snap->imgs);
                sl.p = (int64_t) sl.ids.size();
                sl.x = -1;
                sl.adapter = 0;
                sl.cached = true;
                sl.checks.erase(std::remove_if(sl.checks.begin(), sl.checks.end(), [&](const ConvCheckpoint& c) {
                                    return c.ids.size() > sl.ids.size();
                                }),
                                sl.checks.end());
            } else {
                basalt::log::warn("basalt serve", "slot %d: restoring decode-only prompt snapshot failed (%s); slot dropped",
                                  b, err.c_str());
                err.clear();
                sl.cached = false;
                drop_slot(b);
            }
        } else {
            sl.cached = false;
            drop_slot(b);
        }
        sl.decode_adapter = 0;
        sl.decode_only = false;
        sl.neutral_snap.reset();
    } else {
        sl.cached = !was_swapped && o.prompt_cache > 0;
        if (!sl.cached) drop_slot(b);
    }
    sl.idle_busy = busy_now();
    sl.idle_decode_busy = decode_busy_s;
    sl.idle_wall = Clock::now();
    if (sl.guard != nullptr) log_grammar_counts(*sl.guard, sl.grammar_resamples);
    sl.guard.reset();
    sl.grammar_resamples = 0;
    sl.decode_timing.reset();
    sl.first_token_timing.reset();
}

void Runtime::drop_slot(int b) {
    BSlot& sl = bs[(size_t) b];
    sl.ids.clear();
    sl.imgs.clear();
    sl.checks.clear();
    sl.decode_adapter = 0;
    sl.decode_only = false;
    sl.neutral_snap.reset();
    slot_session(b).set_adapter(0);
    slot_session(b).kv_trim(0);
    if (b == 0 && slot0_solo()) clear_solo_book();
}

void Runtime::release_unheld_slots() {
    for (int b = 0; b < (int) bs.size(); ++b) {
        const BSlot& sl = bs[(size_t) b];
        if (sl.active || sl.cached || (b == 0 && slot0_solo() && (live_ok || !checks.empty()))) continue;
        drop_slot(b);
    }
}

void Runtime::log_grammar_counts(const basalt::program::grammar::Guard& g, int64_t resamples) {
    basalt::log::info("basalt grammar",
                      "%lld windows checked, %lld masked resamples, %lld drafts pruned, %lld forced, %.3f ms in grammar code (%.2f us/window)",
                      (long long) g.windows(), (long long) resamples,
                      (long long) g.drafts_pruned(), (long long) g.drafts_proposed(), g.ms(),
                      g.windows() > 0 ? g.ms() * 1000.0 / (double) g.windows() : 0.0);
}

}  // namespace basalt::program::serve
