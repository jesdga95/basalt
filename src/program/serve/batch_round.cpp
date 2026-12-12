// src/program/serve/batch_round.cpp - the batch slots' rounds, for every model (docs/architecture/batching.md): each active slot's
// window, the rows the windows share, the groups that run as one batch through the model's sessions, then each slot's
// accepted drafts, grammar, logprobs, tokens out and next drafts.
#include "batch_plan.hpp"
#include "logprobs.hpp"
#include "prompt_parts.hpp"
#include "state.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/protocol.hpp"

#include <cstdlib>
#include <iterator>

namespace basalt::program::serve {

// A/B switch while the draft cost model is measured: BASALT_EXP_DRAFT_COST=1 prices a round's draft rows (DraftCost)
static bool draft_cost_on() {
    static const bool on = [] {
        const char* v = std::getenv("BASALT_EXP_DRAFT_COST");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

// A slot's window of one round: what it feeds, what it drew, and the penalty history rows of its draws.
struct SlotWin {
    int T = 1;
    bool from_sfx = false;   // the drafts are a lookup proposal behind a match of `match` tokens
    bool from_grammar = false;   // the drafts were pruned or extended by the request's grammar
    int n_neural = 0;            // leading drafts in win[1..n_neural] that came from the neural drafter
    int match = 0;
    std::vector<int32_t> win, out, history;
    float chance[basalt::spec::DraftPolicy::kMaxT] = {};
    Clock::time_point round0, tw0, tw1;
    basalt::model::DecodeRequest d;
    // set by slot_window_accept: the accepted drafts, the rows the slot keeps, the tokens' line, the finish reason, the
    // drafts to start next
    int a = 0;
    int kept = 0;
    int tree_acc = -1;
    std::string line;
    const char* fin = nullptr;
    int want = 0;
    int sfx_skip = 0;        // the lookup match that skipped this round's drafter launch (0: not skipped)
    int sfx_skip_k = 0;      // and the proposals it held
    bool drafting = false;
    bool solo = true;
    bool reading = false;    // the rows are prompt tokens the slot reads (BSlot::pend)
    bool emitted = false;    // the window's tokens are written (slot_window_emit)
    bool confident = false;   // a batch round's window of stated-chance drafts: the rows batch_confident_shares gave it
    // the decode gap warnings: the window's Scope time and the model's parts over it
    double win_ms = 0;
    bool have_parts = false;
    basalt::core::WindowParts parts{};
};

// The slot's next window: its anchor and the drafts its drafter left (as many as the draft policy takes, as its drafter's
// own length rule keeps, or in a confident window as many as the limit).
void Runtime::slot_window_begin(int b, SlotWin& w, int limit) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = slot_session(b);
    w.reading = !sl.pend.empty();
    if (w.reading) {   // forced rows as the solo request reads them (SessionRequest::read_windows): the anchor and the next ones
        w.T = folded_prompt_rows(sl.p, (int64_t) sl.pend.size(), sl.pend_check, s.max_window());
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
        w.d.next_token = &w.out[(size_t) w.T - 1];
        return;
    }
    const int own_limit = s.window_limit(sl.p);
    const int most = (int) std::min<int64_t>({(int64_t) s.max_window(), slot_context(b) - sl.p, (int64_t) std::size(sl.dr) + 1, (int64_t) limit,
                                              own_limit > 0 ? (int64_t) own_limit : INT64_MAX});
    const int own = s.own_window(sl.dprob, sl.n_dr);
    const bool is_tree = sl.n_dr > 0 && sl.dprob[0] > 1.5f;
    w.T = std::max(1, std::min(is_tree ? sl.n_dr + 1 : own > 0 ? own : w.confident ? sl.n_dr + 1 : bpolicy->window(sl.dprob, sl.n_dr), most));
    w.from_sfx = false;
    w.from_grammar = false;
    w.n_neural = 0;
    w.match = 0;
    if (sl.sfx && most >= 2) {   // a lookup proposal, as in the solo loop; a lone slot's long match may take the window from the drafts
        const int k = sl.sfx->propose(most - 1, sl.sbuf);
        w.match = sl.sfx->last_match();
        const bool allow_override = lone_round && w.match >= basalt::spec::SuffixDrafter::LONG_ORDER && (is_tree || sl.n_dr == 0 || sl.dprob[0] < 0.85f);
        if (k > 0 && (sl.n_dr == 0 || sl.sbuf[0] == sl.dr[0] || allow_override)) {
            const basalt::spec::DraftPolicy::Pick pk = own > 0 || is_tree ? bpolicy->choose(w.T, k, w.match)
                                                           : bpolicy->choose_window(sl.dprob, std::min(sl.n_dr, most - 1), k, w.match);
            if (pk.lookup) {
                w.T = std::min(pk.t, most);
                w.from_sfx = true;
            }
        }
    }
    int T = w.T;
    std::copy(sl.dprob, sl.dprob + std::min(T - 1, sl.n_dr), w.chance);
    w.win.assign((size_t) std::max(T, most), 0);
    w.win[0] = sl.x;
    std::copy(w.from_sfx ? sl.sbuf : sl.dr, (w.from_sfx ? sl.sbuf : sl.dr) + (T - 1), w.win.begin() + 1);
    basalt::kernels::SamplerParams& sp = slot_sampling[(size_t) b];
    bool grammar_added = false;
    w.n_neural = w.from_sfx ? 0 : (T - 1);
    if (sl.guard != nullptr && sl.guard->on() && most >= 2 && !(is_tree && !w.from_sfx)) {
        const int n_in = T - 1;
        const int cap = (int) std::min<int64_t>((int64_t) (most - 1), std::max<int64_t>(0, sl.max_new - sl.produced - 1));
        const bool allow_extend = w.from_sfx || sp.greedy || sp.temperature <= 0.0f;
        int max_extend_kept = 0;
        if (allow_extend) {
            double joint = 1.0;
            for (; max_extend_kept < n_in; ++max_extend_kept) {
                joint *= w.from_sfx ? bpolicy->lookup_rate(w.match) : bpolicy->chance_rate(w.chance[max_extend_kept]);
                if (joint < 0.60) break;
            }
        }
        // Sessions returning copy_drafts() == false are pruning-only under grammars by design (no forced appends).
        const auto gr = sl.guard->refine_drafts(w.win.data() + 1, n_in, cap, s.copy_drafts(), allow_extend, false, max_extend_kept);
        if (gr.pruned || gr.added) {
            T = w.T = gr.n + 1;
            w.from_grammar = true;
            grammar_added = gr.added;
            if (!w.from_sfx) w.n_neural = gr.kept;
        }
    }
    w.win.resize((size_t) T);
    w.out.assign((size_t) T, -1);
    w.d = {};
    w.d.tokens = w.win.data();
    w.d.n_tokens = T;
    w.d.pos = sl.p;
    (T > 1 ? w.d.row_tokens : w.d.next_token) = w.out.data();
    w.tree_acc = -1;
    if (T > 1 && !w.from_sfx && !w.from_grammar) w.d.tree_accepted = &w.tree_acc;
    w.d.sampling = &sp;
    w.d.drawn_drafts = !w.from_sfx && !grammar_added && T > 1;
    if (sl.pen_n > 0) {
        w.history.resize((size_t) T * sl.pen_n);
        basalt::kernels::penalty_rows(sl.ids.data(), (int64_t) sl.ids.size(), w.win.data(), T, sl.pen_n, w.history.data());
        w.d.history = w.history.data();
        w.d.history_len = sl.pen_n;
    }
    sp.counter = (uint64_t) (sl.drawn0 + sl.produced);
}

// The slot's window is drawn: the accepted drafts, the grammar's mask, the logprobs, the tokens out, the rows it keeps, the
// slot's next drafts (made while the tokens go out), and its end.
bool Runtime::slot_window_finish(int b, SlotWin& w) {
    if (!slot_window_accept(b, w)) return false;
    basalt::model::ModelSession* s = &slot_session(b);
    const Clock::time_point kept0 = Clock::now();
    if (const basalt::model::Result r = s->decode_kept(&s, &w.kept, 1); !r.ok()) {
        std::printf("ERR %s\n", r.message.c_str());
        return false;
    }
    gap_work_ms += std::chrono::duration<double, std::milli>(Clock::now() - kept0).count();
    if (w.want > 0) {
        const Clock::time_point draft0 = Clock::now();
        const basalt::model::Result r = s->draft_begin(bs[(size_t) b].x, bs[(size_t) b].p, w.want);
        gap_work_ms += std::chrono::duration<double, std::milli>(Clock::now() - draft0).count();
        if (!r.ok() && r.status != basalt::model::Status::NotImplemented) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        w.drafting = r.ok();
    }
    return slot_window_end(b, w);
}

// The window's accepted drafts, grammar, logprobs and tokens; the rows it keeps (w.kept); whether drafts follow (w.want).
bool Runtime::slot_window_accept(int b, SlotWin& w) {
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
        std::printf("ERR %s\n", m.c_str());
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
    if (sl.script_guard.on && script_vocab) {
        const int max_emit = (int) std::min<int64_t>(std::max<int64_t>(0, sl.max_new - sl.produced),
                                                     std::max<int64_t>(1, ctx - sl.p - 1));
        std::string why;
        if (!sl.script_guard.check_window(
                script_vocab.get(), out_.data(), 0, emit_a, a, max_emit, o.eos_ids, sl.bias,
                [&](int miss, const std::vector<float>& bias, int32_t& t) {
                    const basalt::model::Result r = s.resample_row(miss, nullptr, bias.data(), t);
                    if (!r.ok()) why = r.message;
                    return r.ok();
                }))
            return failed(why.empty() ? "the script filter draw failed" : why);
    }
    if (sl.guard != nullptr && sl.guard->on()) {
        std::shared_ptr<const std::vector<float>> g_sb;
        std::vector<float> g_comb;
        const std::vector<float>* g_bias_ptr = &sl.bias;
        const bool script_bias_on = sl.script_guard.on && script_vocab;
        if (script_bias_on) {
            if (sl.bias.empty()) {
                g_sb = script_vocab->bias(sl.script_guard.banned_mask, sl.script_guard.hard_ban);
                g_bias_ptr = g_sb.get();
            } else {
                script_vocab->combined_bias(sl.bias, sl.script_guard.banned_mask, sl.script_guard.hard_ban, g_comb);
                g_bias_ptr = &g_comb;
            }
        }
        const float* redraw_bias = (script_bias_on && g_bias_ptr->size() == (size_t) n_vocab)
                                       ? g_bias_ptr->data()
                                       : nullptr;
        const basalt::kernels::SamplerParams& sp = slot_sampling[(size_t) b];
        const bool cont_ok = w.tree_acc < 0 && (!w.d.drawn_drafts || sp.greedy || sp.temperature <= 0.0f);
        int scan_from = 0;
        bool first_scan = true;
        while (scan_from <= a) {
            // Only scan picks this window would actually emit (stop at EOS, cancel, max_new, or context limit).
            int scan_rows = scan_from;
            for (int i = scan_from; i <= a; ++i) {
                ++scan_rows;
                const int32_t y = out_[(size_t) i];
                const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
                if (eos || sl.stop || sl.produced + scan_rows >= sl.max_new || sl.p + scan_rows + 2 > ctx) break;
            }
            // the first pick the grammar refuses is drawn again under its mask, and the window ends there; with no token
            // allowed at all the slot ends after the valid picks before it, as an error
            const int miss = sl.guard->scan(out_.data(), scan_rows, scan_from, first_scan);
            first_scan = false;
            if (miss < 0) break;
            int32_t y = -1;
            std::string why;
            const basalt::program::grammar::Redraw verdict = sl.guard->redraw(
                *g_bias_ptr,
                [&](const uint32_t* allow_mask, size_t, int32_t& t) {
                    const basalt::model::Result r = s.resample_row(miss, allow_mask, redraw_bias, t);
                    if (!r.ok()) why = r.message;
                    return r.ok();
                },
                [&](std::vector<float>& lg) {
                    lg.resize((size_t) n_vocab);
                    const basalt::model::Result r = s.copy_logits(miss, lg.data());
                    if (!r.ok()) why = r.message;
                    return r.ok();
                },
                y);
            if (verdict == basalt::program::grammar::Redraw::failed) return failed(why.empty() ? "the masked draw failed" : why);
            if (verdict == basalt::program::grammar::Redraw::dead) {
                grammar_dead = true;
                emit_a = miss - 1;
                a = std::max(0, miss - 1);
                break;
            }
            out_[(size_t) miss] = y;
            emit_a = a = miss;
            // If the masked pick equals the next already-verified linear draft token, rows miss+1.. ran on the exact
            // same prefix, KV state, penalty history, and RNG counter; keep accepting and scanning them in this pass.
            const bool y_eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
            if (!cont_ok || miss + 1 >= T || win_[(size_t) miss + 1] != y || y_eos || sl.stop ||
                sl.produced + (miss + 1) >= sl.max_new || sl.p + (miss + 1) + 2 > ctx)
                break;
            a = miss + 1;
            while (a < T - 1 && win_[(size_t) a + 1] == out_[(size_t) a]) ++a;
            emit_a = a;
            scan_from = miss + 1;
        }
    }
    sl.drafts_offered += T - 1;
    sl.drafts_accepted += std::max(0, emit_a);
    ++sl.windows;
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
    w.a = a;
    w.line = line;
    w.fin = fin;
    w.want = fin == nullptr && s.max_window() > 1 ? drafts_ahead(T, s.max_window()) : 0;
    // a lone slot as the solo loop: no drafter pass when prompt lookup already holds a long, reliable match at the new tail
    // (the token test is the window's own room, not LONG_ORDER: a lookup proposal never holds more than max_window() - 1
    // tokens, so a fixed LONG_ORDER test could only pass from a window of 9 up, never in a window of 8)
    if (w.want > 0 && sl.sfx && lone_round) {
        const int k = sl.sfx->propose(s.max_window() - 1, sl.sbuf);
        const int m = sl.sfx->last_match();
        // a request whose grammar is on never skips: refine_drafts may prune every lookup proposal, and the launch is
        // what leaves the neural drafts behind them
        const bool grammar_window = sl.guard != nullptr && sl.guard->on();
        if (basalt::spec::SuffixDrafter::replaces_launch(m, k, s.max_window(), bpolicy->lookup_rate(m) >= 0.90, grammar_window)) {
            w.want = 0;
            w.sfx_skip = m;
            w.sfx_skip_k = k;
        }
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
    if (auto& timing = bs[(size_t) b].decode_timing) timing->emit_ms += emit_ms_w;
}

// The tokens go out while the drafts run; then the drafts are read, and the slot ends or goes on.
bool Runtime::slot_window_end(int b, SlotWin& w) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = slot_session(b);
    const int T = w.T, a = w.a;
    const char* fin = w.fin;
    if (w.reading) {   // the prompt read: its turn checkpoint, as the solo request takes it
        if (sl.p == sl.pend_check) {
            if (!slot_turn_checkpoint(b)) {
                std::printf("ERR saving a conversation checkpoint failed: %s\n", err.c_str());
                return false;
            }
            // The reply header can advance the same state on a different stream. Let the snapshot land first.
            if (!sl.pend.empty()) ckd_finish();
        }
        sl.gap_armed = false;   // the first window after a read is not judged
        return true;
    }
    slot_window_emit(b, w);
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
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        gap_work_ms += std::chrono::duration<double, std::milli>(Clock::now() - draft0).count();
        // a lone slot as the solo loop: confident drafts that re-enter text the conversation holds go on from it (prompt lookup)
        if (lone_round && sl.sfx && sl.n_dr >= 4 && sl.n_dr < max_n) {
            double joint = 1.0;
            for (int i = 0; i < sl.n_dr; ++i) joint *= (double) sl.dprob[i];
            if (joint >= 0.60) {
                int tail_match = 0;
                const int ext = sl.sfx->propose_after(sl.dr, (size_t) sl.n_dr, max_n - sl.n_dr, sl.dr + sl.n_dr, &tail_match);
                if (ext > 0 && tail_match >= 6) {
                    const float q = (float) bpolicy->lookup_rate(tail_match);
                    for (int j = 0; j < ext; ++j) sl.dprob[sl.n_dr + j] = q;
                    sl.n_dr += ext;
                }
            }
        }
    } else {
        sl.n_dr = 0;   // drafts are the next window's only: a round that drafted nothing leaves none behind
    }
    // The policy's lesson for this window, as the solo loop's observe_policy takes it. A window whose launch the lookup
    // skipped is a lookup window too and must reach the rate, or the rate freezes at the value that started the skipping
    // and a bad decision can never be unlearned. (w.sfx_skip is the NEXT window's match, never this one's.)
    if (fin == nullptr) {
        if (w.solo || !w.drafting) {
            const double ms = s.window_cold() ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - w.round0).count() - s.window_capture_ms();
            if (!w.from_grammar) {
                if (w.from_sfx) bpolicy->observe(true, T, a, w.match, ms);
                else bpolicy->observe_window(w.chance, T, a, ms);
            } else {
                bpolicy->observe_cost(T, ms);
                if (!w.from_sfx && w.n_neural > 0) bpolicy->observe_chances(w.chance, w.n_neural + 1, std::min(a, w.n_neural));
            }
        } else if (!w.from_sfx) {
            if (!w.from_grammar) bpolicy->observe_chances(w.chance, T, a);
            else if (w.n_neural > 0) bpolicy->observe_chances(w.chance, w.n_neural + 1, std::min(a, w.n_neural));
        }
    }
    if (!basalt::core::diagnostics().draft_log.empty()) {
        static FILE* const f = basalt::platform::open_file_utf8(basalt::core::diagnostics().draft_log, "a");
        if (f != nullptr) {
            const auto msd = [](Clock::time_point x, Clock::time_point y) {
                return std::chrono::duration<double, std::milli>(y - x).count();
            };
            const Clock::time_point tw0 = w.tw0 != Clock::time_point{} ? w.tw0 : w.round0;
            const Clock::time_point tw1 = w.tw1 != Clock::time_point{} ? w.tw1 : Clock::now();
            std::fprintf(f, "W %d %d %d %.3f %.3f %.3f", T, a, w.from_sfx ? 1 : 0, msd(w.round0, tw0), msd(tw0, tw1),
                         msd(tw1, Clock::now()));
            for (int i = 0; i < T - 1; ++i) std::fprintf(f, " %.4f", (double) w.chance[i]);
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
    for (const std::string& l : gaps.take_lines()) basalt::log::raw_text(l);   // the last gap warning lines first
    if (const std::string sum = gaps.take_request_summary(b); !sum.empty()) basalt::log::raw_text(sum);
    // the request's expert lookups (hits, lookups, offloaded): the windows it ran in, shared ones counted for each slot
    const SlotTally* tl = stats.slot(b);
    const LookupCounts lc = tl != nullptr ? tl->look : LookupCounts{};
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
    std::printf("BDONE %d %lld %s %.1f %lld %lld %lld %lld %lld %lld\n", b, (long long) sl.produced, fin, ms,
                (long long) sl.drafts_accepted, (long long) sl.drafts_offered, (long long) sl.windows,
                (long long) lc.hits, (long long) lc.lookups, (long long) lc.offloaded);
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
    if (!sl.sum_prompt.empty()) {   // the request's summary, as a solo request prints it
        const double all_ms = sl.sum_ms + ms;
        basalt::log::info("basalt serve", "%s, %lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld, %zu checkpoints%s",
                          sl.sum_prompt.c_str(), (long long) sl.produced, all_ms, all_ms > 0 ? 1000.0 * sl.produced / all_ms : 0.0,
                          (long long) (sl.sum_drafts_accepted + sl.drafts_accepted), (long long) (sl.sum_drafts_offered + sl.drafts_offered),
                          sl.checks.size(), std::strcmp(fin, "cancel") == 0 ? " (cancelled)" : "");
        log_expert_counts(sl.sum_hits + lc.hits, sl.sum_lookups + lc.lookups, sl.sum_offloaded + lc.offloaded);
    }
    const bool was_swapped = sl.swapped;
    sl.swapped = false;
    sl.swap.clear();
    sl.swap_state.clear();
    sl.active = false;
    sl.gap_armed = false;   // the slot's next request starts its gaps afresh (its first window is never judged)
    sl.cached = !was_swapped && o.prompt_cache > 0;
    if (!sl.cached) drop_slot(b);
    sl.idle_busy = busy_now();
    sl.guard.reset();
    sl.decode_timing.reset();
}

void Runtime::drop_slot(int b) {
    BSlot& sl = bs[(size_t) b];
    sl.ids.clear();
    sl.imgs.clear();
    sl.checks.clear();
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

namespace {

// One microbatch in flight across a 2-card split pipeline: card 0 has finished decode_batch_stage0, and the
// background worker runs decode_batch_stage1 on card 1 concurrently with the other microbatch's card-0 work.
struct SplitPipeJob {
    std::vector<int> slots;
    std::vector<SlotWin> wins;
    std::vector<basalt::model::ModelSession*> ss;
    std::vector<basalt::model::DecodeRequest> rq;
    Clock::time_point t0{};
    int spec_cap = 0;
    int per_slot_cap = 0;
    int n_act = 0;
    int share = 0;   // the slots that share the job's rows (pipeline_share_slots): its drafts' cap, not n_act
    bool confident = false;
    basalt::model::Result res{};
};

void rebind_win_ptrs(SlotWin& w) {
    w.d.tokens = w.win.data();
    if (w.reading) {
        w.d.row_tokens = nullptr;
        w.d.next_token = &w.out[(size_t) w.T - 1];
    } else if (w.T > 1) {
        w.d.row_tokens = w.out.data();
        w.d.next_token = nullptr;
    } else {
        w.d.row_tokens = nullptr;
        w.d.next_token = w.out.data();
    }
    w.d.history = w.history.empty() ? nullptr : w.history.data();
}

}  // namespace

struct Runtime::SplitPipe {
    std::mutex mu;
    std::condition_variable cv;
    std::thread worker;
    bool stop = false;
    bool pending = false;
    bool done = false;
    std::unique_ptr<SplitPipeJob> cur;

    ~SplitPipe() { shutdown(); }

    bool has_inflight() const { return cur != nullptr; }

    bool slot_inflight(int b) const {
        if (!cur) return false;
        return std::find(cur->slots.begin(), cur->slots.end(), b) != cur->slots.end();
    }

    void ensure_worker() {
        if (worker.joinable()) return;
        stop = false;
        worker = std::thread([this] {
            for (;;) {
                SplitPipeJob* job = nullptr;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return pending || stop; });
                    if (stop && !pending) return;
                    pending = false;
                    job = cur.get();
                }
                job->res = job->ss[0]->decode_batch_stage1(job->ss.data(), job->rq.data(), (int) job->ss.size());
                {
                    std::lock_guard<std::mutex> lk(mu);
                    done = true;
                }
                cv.notify_one();
            }
        });
    }

    void launch(std::unique_ptr<SplitPipeJob> job) {
        ensure_worker();
        {
            std::lock_guard<std::mutex> lk(mu);
            cur = std::move(job);
            done = false;
            pending = true;
        }
        cv.notify_one();
    }

    std::unique_ptr<SplitPipeJob> wait_stage1() {
        std::unique_ptr<SplitPipeJob> out;
        {
            std::unique_lock<std::mutex> lk(mu);
            if (!cur) return nullptr;
            cv.wait(lk, [this] { return done; });
            out = std::move(cur);
            done = false;
        }
        return out;
    }

    void shutdown() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        worker.join();
    }
};

void Runtime::SplitPipeDeleter::operator()(SplitPipe* p) const { delete p; }

bool Runtime::pipeline_slot_inflight(int b) const {
    return split_pipe_ && split_pipe_->slot_inflight(b);
}

void Runtime::stop_split_pipeline() {
    if (split_pipe_) {
        split_pipe_->shutdown();
        split_pipe_.reset();
    }
}

namespace {

struct DraftPlan {
    std::vector<basalt::model::ModelSession*> ds;
    std::vector<int32_t> anchors;
    std::vector<int64_t> dpos;
    std::vector<int> dn;
};

}  // namespace

bool Runtime::drain_split_pipeline() {
    if (!split_pipe_ || !split_pipe_->has_inflight()) return true;
    std::unique_ptr<SplitPipeJob> job = split_pipe_->wait_stage1();
    if (!job) return true;
    if (!job->res.ok()) {
        std::printf("ERR %s\n", job->res.message.c_str());
        return false;
    }
    std::vector<int> kept;
    DraftPlan dp;
    kept.reserve(job->slots.size());
    for (size_t k = 0; k < job->slots.size(); ++k) {
        const int b = job->slots[k];
        job->wins[k].round0 = job->t0;
        job->wins[k].solo = job->n_act == 1;
        if (!slot_window_accept(b, job->wins[k])) return false;
        kept.push_back(job->wins[k].kept);
        if (job->confident && job->wins[k].want > 0) job->wins[k].want = kSpecMax;
        else
            job->wins[k].want =
                std::min(job->wins[k].want, std::min(job->per_slot_cap - 1, std::max(0, (job->spec_cap + job->share - 1) / job->share - 1)));
        if (job->wins[k].want > 0) {
            const BSlot& sl = bs[(size_t) b];
            dp.ds.push_back(&slot_session(b));
            dp.anchors.push_back(sl.x);
            dp.dpos.push_back(sl.p);
            dp.dn.push_back(job->wins[k].want);
        }
    }
    if (const basalt::model::Result r = job->ss[0]->decode_kept(job->ss.data(), kept.data(), (int) job->ss.size()); !r.ok()) {
        std::printf("ERR %s\n", r.message.c_str());
        return false;
    }
    if (!dp.ds.empty()) {
        const basalt::model::Result r =
            dp.ds[0]->draft_batch(dp.ds.data(), dp.anchors.data(), dp.dpos.data(), dp.dn.data(), (int) dp.ds.size());
        if (!r.ok() && r.status != basalt::model::Status::NotImplemented) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        for (size_t k = 0; k < job->slots.size(); ++k) job->wins[k].drafting = r.ok() && job->wins[k].want > 0;
    }
    stats_lookups_end();
    for (size_t k = 0; k < job->slots.size(); ++k)
        if (!slot_window_end(job->slots[k], job->wins[k])) return false;
    return true;
}

// One window of every ready active slot.  A model that does not batch decodes them one session at a time: the slot's drafts
// as a solo window takes them, then the drafts of its next window, which run while its tokens go out.  A model that does
// packs the windows into groups of at most batch_rows() rows (first fit); a group of several runs as one batch through the
// weights, a lone window as a solo one; each group's sessions learn the rows they keep, then draft as one pass, and every
// slot then finishes as above.  On a 2-card split model that supports stage0/stage1 pipelining, >= 2 active decoding slots
// split into two balanced microbatches so card 0 (stage 0 + drafting) overlaps card 1 (stage 1) continuously across rounds.
bool Runtime::batch_round() {
    if (o.conversation_cache_prefault_mib > 0) {
        int largest = -1;
        for (int b = 0; b < (int) bs.size(); ++b)
            if (bs[(size_t) b].active && !bs[(size_t) b].swapped &&
                (largest < 0 || bs[(size_t) b].p > bs[(size_t) largest].p)) largest = b;
        if (largest >= 0) set_park_prefault_target(bs[(size_t) largest].p, false, largest);
    }
    // the command thread's work between two rounds (decode_gaps.hpp): the span from the last round's end to here;
    // counted here rather than in dispatch(), so the prompt reads' next_batch_window rounds are counted too
    if (round_end_.time_since_epoch().count() != 0)
        gap_between_ms += std::chrono::duration<double, std::milli>(Clock::now() - round_end_).count();
    struct RoundOut {
        Runtime& rt;
        ~RoundOut() { rt.round_end_ = Clock::now(); }   // the round ends on the way out, at any return point
    } const round_out{*this};
    const auto failed = [&](const std::string& m) {
        std::printf("ERR %s\n", m.c_str());
        return false;
    };
    const auto use_draft_cost = [&](const basalt::model::ModelSession& s) {
        if (o.reproducible || s.max_window() <= 1 || s.split_pipeline_capable()) return false;
        if (s.full_draft_windows()) return draft_cost_on();
        return s.measured_rounds() && s.routed_experts().first > 0;
    };
    const auto plan_windows = [&](const std::vector<int>& slots_in, int total_act, int cap, std::vector<SlotWin>& wins,
                                  std::vector<int>& rows, int& spec_cap, int& per_slot_cap, bool& confident, int share_slots) {
        constexpr int kShortSpecCap = 16;
        constexpr int kLongSpecCap = 96;
        const int n_local = (int) slots_in.size();
        const int slot_cap_by_n = total_act >= 24 ? 2 : total_act >= 6 ? 3 : total_act >= 2 ? 5 : cap;
        spec_cap = cap;
        per_slot_cap = std::min(cap, slot_cap_by_n);
        wins.resize(slots_in.size());
        rows.resize(slots_in.size());
        confident = false;
        const BSlot& s0 = bs[(size_t) slots_in[0]];
        if (use_draft_cost(slot_session(slots_in[0])) && total_act > 1) {
            // the draft rows the windows' cost model prices best, taken in order of their chance
            const int most = std::max(1, slot_session(slots_in[0]).max_window());
            std::vector<std::vector<double>> joint(slots_in.size());
            for (int i = 0; i < n_local; ++i) {
                const BSlot& sl = bs[(size_t) slots_in[(size_t) i]];
                double all = 1.0;
                for (int k = 0; k < std::min(sl.n_dr, most - 1); ++k) joint[(size_t) i].push_back(all *= bpolicy->chance_rate(sl.dprob[k]));
            }
            const std::vector<int> share = dcost.shares(joint, most, cap);
            per_slot_cap = most;
            for (int i = 0; i < n_local; ++i) {
                wins[(size_t) i].confident = true;
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], share[(size_t) i]);
                rows[(size_t) i] = wins[(size_t) i].T;
            }
        } else if (slot_session(slots_in[0]).full_draft_windows()) {   // every slot its whole window, within the round's rows
            per_slot_cap = full_window_rows(cap, share_slots);
            for (int i = 0; i < n_local; ++i) {
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], per_slot_cap);
                rows[(size_t) i] = wins[(size_t) i].T;
            }
            const std::vector<int> share = batch_fair_shares(rows, std::max(n_local, cap * n_local / std::max(1, total_act)));
            for (int i = 0; i < n_local; ++i)
                if (share[(size_t) i] < rows[(size_t) i]) {
                    slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], share[(size_t) i]);
                    rows[(size_t) i] = wins[(size_t) i].T;
                }
        } else if (slot_session(slots_in[0]).own_window(s0.dprob, s0.n_dr) > 0) {
            int64_t max_pos = 0;
            for (int i = 0; i < n_local; ++i) max_pos = std::max(max_pos, bs[(size_t) slots_in[(size_t) i]].p);
            spec_cap = max_pos >= 4096 ? std::min(cap, kLongSpecCap) : std::min(cap, kShortSpecCap);
            const int row_cap = std::min(cap, std::max(n_local, spec_cap));
            per_slot_cap = std::min(row_cap, slot_cap_by_n);
            for (int i = 0; i < n_local; ++i) {
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], per_slot_cap);
                rows[(size_t) i] = wins[(size_t) i].T;
            }
            const std::vector<int> share = batch_fair_shares(rows, row_cap);
            for (int i = 0; i < n_local; ++i)
                if (share[(size_t) i] < rows[(size_t) i]) {
                    slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], share[(size_t) i]);
                    rows[(size_t) i] = wins[(size_t) i].T;
                }
        } else {
            confident = total_act > 1;
            if (confident) per_slot_cap = std::min(cap, kSpecMax + 1);
            std::vector<std::vector<double>> joint(slots_in.size());
            for (int i = 0; i < n_local; ++i) {
                const BSlot& sl = bs[(size_t) slots_in[(size_t) i]];
                double all = 1.0;
                const int max_k = std::min(sl.n_dr, std::max(0, per_slot_cap - 1));
                for (int k = 0; k < max_k; ++k) joint[(size_t) i].push_back(all *= bpolicy->chance_rate(sl.dprob[k]));
            }
            const std::vector<int> share =
                confident ? batch_confident_shares(joint, (int) bs.size(), cap, total_act) : batch_shares(joint, cap);
            for (int i = 0; i < n_local; ++i) {
                wins[(size_t) i].confident = confident;
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], std::min(share[(size_t) i], per_slot_cap));
                rows[(size_t) i] = wins[(size_t) i].T;
            }
        }
    };
    const auto make_job = [&](const std::vector<int>& slots_in, std::vector<SlotWin>& wins_in, const std::vector<size_t>& group,
                              int spec_cap, int per_slot_cap, int n_act, bool confident) {
        auto job = std::make_unique<SplitPipeJob>();
        job->t0 = Clock::now();
        job->spec_cap = spec_cap;
        job->per_slot_cap = per_slot_cap;
        job->n_act = n_act;
        job->share = n_act;
        job->confident = confident;
        job->slots.reserve(group.size());
        job->wins.reserve(group.size());
        job->ss.reserve(group.size());
        job->rq.reserve(group.size());
        for (const size_t i : group) {
            job->slots.push_back(slots_in[i]);
            job->wins.push_back(std::move(wins_in[i]));
            job->ss.push_back(&slot_session(slots_in[i]));
        }
        for (size_t k = 0; k < job->wins.size(); ++k) {
            rebind_win_ptrs(job->wins[k]);
            job->rq.push_back(job->wins[k].d);
        }
        return job;
    };
    // Phase A of completing a finished stage-1 job (runs while card 1 is idle, so grammar/logprobs/decode_kept are race-free).
    const auto accept_job = [&](SplitPipeJob& job, DraftPlan& dp) -> bool {
        if (!job.res.ok()) return failed(job.res.message);
        std::vector<int> kept;
        kept.reserve(job.slots.size());
        for (size_t k = 0; k < job.slots.size(); ++k) {
            const int b = job.slots[k];
            job.wins[k].round0 = job.t0;
            job.wins[k].solo = job.n_act == 1;
            if (!slot_window_accept(b, job.wins[k])) return false;
            kept.push_back(job.wins[k].kept);
            if (job.confident && job.wins[k].want > 0) job.wins[k].want = kSpecMax;
            else
                job.wins[k].want =
                    std::min(job.wins[k].want, std::min(job.per_slot_cap - 1, std::max(0, (job.spec_cap + job.share - 1) / job.share - 1)));
            if (job.wins[k].want > 0) {
                const BSlot& sl = bs[(size_t) b];
                dp.ds.push_back(&slot_session(b));
                dp.anchors.push_back(sl.x);
                dp.dpos.push_back(sl.p);
                dp.dn.push_back(job.wins[k].want);
            }
        }
        if (const basalt::model::Result r = job.ss[0]->decode_kept(job.ss.data(), kept.data(), (int) job.ss.size()); !r.ok())
            return failed(r.message);
        stats_lookups_end();
        return true;
    };
    // Phase B of completing a finished stage-1 job (runs on card 0 concurrently with the next microbatch's card-1 stage 1).
    const auto draft_and_end_job = [&](SplitPipeJob& job, DraftPlan& dp, bool card1_busy) -> bool {
        if (!dp.ds.empty()) {
            for (basalt::model::ModelSession* s : dp.ds) s->set_split_pipeline_overlap(card1_busy);
            const basalt::model::Result r =
                dp.ds[0]->draft_batch(dp.ds.data(), dp.anchors.data(), dp.dpos.data(), dp.dn.data(), (int) dp.ds.size());
            for (basalt::model::ModelSession* s : dp.ds) s->set_split_pipeline_overlap(false);
            if (!r.ok() && r.status != basalt::model::Status::NotImplemented) return failed(r.message);
            for (size_t k = 0; k < job.slots.size(); ++k) job.wins[k].drafting = r.ok() && job.wins[k].want > 0;
        }
        for (size_t k = 0; k < job.slots.size(); ++k)
            if (!slot_window_end(job.slots[k], job.wins[k])) return false;
        return true;
    };

    // Steady-state split-pipeline continuation: an earlier microbatch is already running stage 1 on card 1.
    if (split_pipe_ && split_pipe_->has_inflight()) {
        std::vector<int> avail;
        bool any_reading = false;
        for (int b = 0; b < (int) bs.size(); ++b) {
            if (split_pipe_->slot_inflight(b)) continue;
            if (bs[(size_t) b].active && bs[(size_t) b].stop) {
                end_slot(b, "cancel");
                std::fflush(stdout);
                continue;
            }
            if (bs[(size_t) b].active && slot_ready(b)) {
                avail.push_back(b);
                if (!bs[(size_t) b].pend.empty()) any_reading = true;
            }
        }
        const auto all_pipe_ok = [&](const std::vector<int>& ss) {
            return !ss.empty() && std::all_of(ss.begin(), ss.end(), [&](int b) { return slot_session(b).split_pipeline_capable(); });
        };
        const int cap = !avail.empty() ? slot_session(avail[0]).batch_rows() : 0;
        if (!avail.empty() && !any_reading && all_pipe_ok(avail)) {
            if (cap <= 0) {
                // Non-batching split model: pick the next slot round-robin after the in-flight one.
                const int prev_slot = split_pipe_->cur->slots[0];
                int next_b = avail[0];
                for (int b : avail)
                    if (b > prev_slot) {
                        next_b = b;
                        break;
                    }
                std::vector<int> one_slot{next_b};
                std::vector<SlotWin> one_win(1);
                slot_window_begin(next_b, one_win[0], 1 << 20);
                auto next_job = make_job(one_slot, one_win, {0}, 1 << 20, 1 << 20, 1, false);
                const basalt::model::Result r0 =
                    next_job->ss[0]->decode_batch_stage0(next_job->ss.data(), next_job->rq.data(), 1);
                std::unique_ptr<SplitPipeJob> prev = split_pipe_->wait_stage1();
                if (!r0.ok()) return failed(r0.message);
                DraftPlan dp;
                if (!accept_job(*prev, dp)) return false;
                if (prev->ss[0]->split_pipeline_draft_on_stage1()) {
                    if (!draft_and_end_job(*prev, dp, /*card1_busy=*/false)) return false;
                    stats_lookups_begin();
                    split_pipe_->launch(std::move(next_job));
                    return true;
                }
                stats_lookups_begin();
                split_pipe_->launch(std::move(next_job));
                return draft_and_end_job(*prev, dp, /*card1_busy=*/true);
            }
            const int total_act = (int) avail.size() + (int) split_pipe_->cur->slots.size();
            std::vector<SlotWin> wins;
            std::vector<int> rows;
            int spec_cap = 0, per_slot_cap = 0;
            bool confident = false;
            const bool full = slot_session(avail[0]).full_draft_windows();
            const int micro_cap = pipeline_job_cap(cap, (int) avail.size(), total_act, full);
            const int share = pipeline_share_slots((int) avail.size(), total_act, full);
            plan_windows(avail, total_act, micro_cap, wins, rows, spec_cap, per_slot_cap, confident, share);
            const std::vector<std::vector<size_t>> groups = batch_groups(rows, cap);
            if (groups.size() == 1) {
                auto next_job = make_job(avail, wins, groups[0], spec_cap, per_slot_cap, total_act, confident);
                next_job->share = share;
                // Run stage 0 of `avail` on card 0 concurrently with the in-flight stage 1 on card 1.
                const basalt::model::Result r0 =
                    next_job->ss[0]->decode_batch_stage0(next_job->ss.data(), next_job->rq.data(), (int) next_job->ss.size());
                std::unique_ptr<SplitPipeJob> prev = split_pipe_->wait_stage1();
                if (!r0.ok()) return failed(r0.message);
                DraftPlan dp;
                if (!accept_job(*prev, dp)) return false;
                if (prev->ss[0]->split_pipeline_draft_on_stage1()) {
                    if (!draft_and_end_job(*prev, dp, /*card1_busy=*/false)) return false;
                    stats_lookups_begin();
                    split_pipe_->launch(std::move(next_job));
                    return true;
                }
                stats_lookups_begin();
                split_pipe_->launch(std::move(next_job));
                return draft_and_end_job(*prev, dp, /*card1_busy=*/true);
            }
        }
        // Fallback / drain: finish the in-flight microbatch cleanly, then handle remaining slots normally below.
        if (!drain_split_pipeline()) return false;
    }

    std::vector<int> act;
    bool any_reading = false;
    for (int b = 0; b < (int) bs.size(); ++b) {
        // a stopped request ends before another window feeds a token: the solo loop ends at the window boundary the same
        // way, so what the slot keeps is the tokens its client saw (the client continues the conversation from there)
        if (bs[(size_t) b].active && bs[(size_t) b].stop) {
            end_slot(b, "cancel");
            std::fflush(stdout);
            continue;
        }
        if (bs[(size_t) b].active) {
            if (slot_ready(b)) {
                act.push_back(b);
                if (!bs[(size_t) b].pend.empty()) any_reading = true;
            } else {
                bs[(size_t) b].gap_armed = false;   // a KV wait is not a judged gap: its next window starts fresh
            }
        }
    }
    if (act.empty()) return true;
    lone_round = act.size() == 1;
    const auto all_act_pipe_ok = [&] {
        return std::all_of(act.begin(), act.end(), [&](int b) { return slot_session(b).split_pipeline_capable(); });
    };
    const auto ms_since = [](const Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    const int batch_cap = slot_session(act[0]).batch_rows();
    if (batch_cap <= 0) {
        if (act.size() >= 2 && !any_reading && all_act_pipe_ok()) {
            if (!split_pipe_) split_pipe_.reset(new SplitPipe());
            std::vector<int> sa{act[0]}, sb{act[1]};
            std::vector<SlotWin> wa(1), wb(1);
            slot_window_begin(act[0], wa[0], 1 << 20);
            slot_window_begin(act[1], wb[0], 1 << 20);
            auto job_a = make_job(sa, wa, {0}, 1 << 20, 1 << 20, 1, false);
            auto job_b = make_job(sb, wb, {0}, 1 << 20, 1 << 20, 1, false);
            stats_lookups_begin();
            if (const basalt::model::Result r0 = job_a->ss[0]->decode_batch_stage0(job_a->ss.data(), job_a->rq.data(), 1); !r0.ok())
                return failed(r0.message);
            split_pipe_->launch(std::move(job_a));
            const basalt::model::Result r0b = job_b->ss[0]->decode_batch_stage0(job_b->ss.data(), job_b->rq.data(), 1);
            std::unique_ptr<SplitPipeJob> done_a = split_pipe_->wait_stage1();
            if (!r0b.ok()) return failed(r0b.message);
            DraftPlan dp;
            if (!accept_job(*done_a, dp)) return false;
            if (done_a->ss[0]->split_pipeline_draft_on_stage1()) {
                if (!draft_and_end_job(*done_a, dp, /*card1_busy=*/false)) return false;
                stats_lookups_begin();
                split_pipe_->launch(std::move(job_b));
                return true;
            }
            stats_lookups_begin();
            split_pipe_->launch(std::move(job_b));
            return draft_and_end_job(*done_a, dp, /*card1_busy=*/true);
        }
        // the model's work between rounds (an adaptive tier follows what the slots route), as before a batch round's windows
        if (const basalt::model::Result r = slot_session(act[0]).round_begin((int) act.size()); !r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        for (const int b : act) {
            SlotWin w;   // each slot's own record: a window's marks (its emit, its reading) are not the next slot's
            w.round0 = Clock::now();
            slot_window_begin(b, w, 1 << 20);
            stats_lookups_begin();
            basalt::core::WindowParts wp0{}, wp1{};
            w.have_parts = slot_session(b).window_parts(wp0);
            double win_ms = 0;
            w.tw0 = Clock::now();
            {
                const basalt::core::window_clock::Owner owner;   // this thread owns the window: its timers fill the parts
                {
                    const basalt::core::trace::Scope ws(basalt::core::trace::Site::batch_window, &win_ms);
                    if (const basalt::model::Result r = slot_session(b).decode_window(w.d); !r.ok()) return failed(r.message);
                }
                w.tw1 = Clock::now();
                if (w.have_parts) slot_session(b).window_parts(wp1);   // while the window is still owned: the parts are this thread's own
            }
            if (!w.reading) decode_busy_s += win_ms / 1000;
            gap_work_ms += win_ms;   // once per decode_window call
            w.win_ms = win_ms;
            if (w.have_parts) {
                w.parts = parts_diff(wp1, wp0);
                gap_offload_ms += std::min(win_ms, std::max(0.0, w.parts.cpu_offload_ms));   // the offload inside gap_work_ms
            }
            if (!slot_window_finish(b, w)) return false;
            stats_lookups_end();
        }
        return true;
    }
    const int n_act = (int) act.size();
    if (const basalt::model::Result r = slot_session(act[0]).round_begin(n_act); !r.ok()) {
        std::printf("ERR %s\n", r.message.c_str());
        return false;
    }
    const Clock::time_point round0 = Clock::now();
    // `cap`: the drafts' rows (round_rows, past batch_cap when the round runs several full windows), or one row a slot when
    // the rounds measured more without drafts; the groups take up to batch_cap rows, so a slot reading its prompt's forced
    // rows is not held to a draft share
    const bool measured = slot_session(act[0]).measured_rounds() && !o.reproducible;   // --reproducible: the fixed rules
    const bool dcost_on = use_draft_cost(slot_session(act[0]));
    if (dcost_on) {
        const std::pair<int, int> ex = slot_session(act[0]).routed_experts();
        dcost.set_experts(ex.first, ex.second);
    }
    // DraftCost prices each draft row against a single-window t(R) = a + b R + c U(R) model (pruning down to 1 row/slot
    // whenever drafts do not pay), so it supersedes both the coarse SpecPolicy on/off switch and GroupPolicy splitting.
    const bool bandits = measured && !dcost_on;
    const bool spec = !bandits || slot_session(act[0]).full_draft_windows() || spolicy.draft(n_act);
    const int cap = spec ? slot_session(act[0]).round_rows(n_act) : std::min(batch_cap, n_act);
    std::vector<SlotWin> wins;
    std::vector<int> rows;
    int spec_cap = 0, per_slot_cap = 0;
    bool confident = false;
    plan_windows(act, n_act, cap, wins, rows, spec_cap, per_slot_cap, confident, n_act);

    // Prime the 2-card split pipeline when >= 2 decoding slots can split into two balanced microbatches.
    if (n_act >= 2 && !any_reading && all_act_pipe_ok()) {
        const std::vector<std::vector<size_t>> pgroups = split_pipeline_groups(rows, batch_cap);
        if (pgroups.size() == 2) {
            if (!split_pipe_) split_pipe_.reset(new SplitPipe());
            auto job_a = make_job(act, wins, pgroups[0], spec_cap, per_slot_cap, n_act, confident);
            auto job_b = make_job(act, wins, pgroups[1], spec_cap, per_slot_cap, n_act, confident);
            stats_lookups_begin();
            if (const basalt::model::Result r0 =
                    job_a->ss[0]->decode_batch_stage0(job_a->ss.data(), job_a->rq.data(), (int) job_a->ss.size());
                !r0.ok())
                return failed(r0.message);
            split_pipe_->launch(std::move(job_a));
            const basalt::model::Result r0b =
                job_b->ss[0]->decode_batch_stage0(job_b->ss.data(), job_b->rq.data(), (int) job_b->ss.size());
            std::unique_ptr<SplitPipeJob> done_a = split_pipe_->wait_stage1();
            if (!r0b.ok()) return failed(r0b.message);
            DraftPlan dp;
            if (!accept_job(*done_a, dp)) return false;
            if (done_a->ss[0]->split_pipeline_draft_on_stage1()) {
                if (!draft_and_end_job(*done_a, dp, /*card1_busy=*/false)) return false;
                stats_lookups_begin();
                split_pipe_->launch(std::move(job_b));
                return true;
            }
            stats_lookups_begin();
            split_pipe_->launch(std::move(job_b));
            return draft_and_end_job(*done_a, dp, /*card1_busy=*/true);
        }
    }

    std::vector<std::vector<size_t>> groups =
        bandits ? gpolicy.groups(rows, batch_cap, basalt::kernels::kWindowSegsMax) : batch_groups(rows, batch_cap);
    if (any_reading) {
        // Forced rows ignore draft shares. Above the model's preferred width the expert plan can change.
        const int prefix_cap = slot_session(act[0]).round_rows(1);
        if (prefix_cap < batch_cap)
            limit_turn_groups(groups, rows, prefix_cap, [&](size_t i) -> const BSlot& { return bs[(size_t) act[i]]; });
    }
    // each group's rows down to a count whose graphs the model captured ahead: the longest decoding windows give up their
    // last draft rows first (a slot keeps its row; a slot reading its prompt is not trimmed)
    for (const std::vector<size_t>& group : groups) {
        int total = 0;
        for (const size_t i : group) total += rows[i];
        const int target = slot_session(act[0]).window_rows_class(total);
        if (target >= total) continue;
        std::vector<int> want(rows);
        for (int over = total - target; over > 0; --over) {
            size_t best = SIZE_MAX;
            for (const size_t i : group)
                if (want[i] > 1 && bs[(size_t) act[i]].pend.empty() && (best == SIZE_MAX || want[i] >= want[best])) best = i;
            if (best == SIZE_MAX) break;
            --want[best];
        }
        for (const size_t i : group)
            if (want[i] < rows[i]) {
                slot_window_begin(act[i], wins[i], want[i]);
                rows[i] = wins[i].T;
            }
    }
    last_round_rows = 0;
    for (const int r : rows) last_round_rows += r;
    if (bandits && n_act > 1 && ++gp_rounds_ % 256 == 0)
        basalt::log::info("basalt batch", "round groups: %s; tokens a ms by slot class with drafts and without:%s",
                          gpolicy.describe().c_str(), spolicy.describe().c_str());
    if (dcost_on && n_act > 1 && ++dc_rounds_ % 256 == 0)
        basalt::log::info("basalt batch", "draft cost: %s", dcost.describe().c_str());
    int round_tokens = 0;
    double round_win_ms = 0.0, round_draft_ms = 0.0;
    int round_win_rows = 0;
    const auto group_busy_reading = [&](const std::vector<size_t>& group) {
        for (const size_t i : group)
            if (wins[i].reading) return true;
        return false;
    };
    for (const std::vector<size_t>& group : groups) {
        const Clock::time_point t0 = Clock::now();
        stats_lookups_begin();
        std::vector<basalt::model::ModelSession*> ss;
        for (const size_t i : group) ss.push_back(&slot_session(act[i]));
        basalt::core::WindowParts wp0{}, wp1{};
        const bool have_parts = ss[0]->window_parts(wp0);
        double win_ms = 0;
        int group_rows = 0;
        for (const size_t i : group) group_rows += rows[i];
        const Clock::time_point tw0 = Clock::now();
        Clock::time_point tw1;   // set inside the Owner block below: the per-slot loop after it reads it
        {
            const basalt::core::window_clock::Owner owner;   // this thread owns the group's window: its timers fill the parts
            {
                if (group.size() == 1) {
                    const basalt::core::trace::Scope ws(basalt::core::trace::Site::batch_window, &win_ms);
                    if (const basalt::model::Result r = ss[0]->decode_window(wins[group[0]].d); !r.ok()) return failed(r.message);
                } else {
                    std::vector<basalt::model::DecodeRequest> rq;
                    for (const size_t i : group) rq.push_back(wins[i].d);
                    const basalt::core::trace::Scope ws(basalt::core::trace::Site::batch_window, &win_ms);
                    if (const basalt::model::Result r = ss[0]->decode_batch(ss.data(), rq.data(), (int) group.size()); !r.ok()) return failed(r.message);
                }
            }
            tw1 = Clock::now();
            if (have_parts) ss[0]->window_parts(wp1);   // while the window is still owned: the parts are this thread's own
        }
        bool group_busy = false;
        for (const size_t i : group) group_busy = group_busy || !wins[i].reading;
        if (group_busy) decode_busy_s += win_ms / 1000;
        gap_work_ms += win_ms;   // once per call: a group counts once, not once per slot
        basalt::core::WindowParts gp{};   // the group's parts: one difference for all of its slots
        if (have_parts) gp = parts_diff(wp1, wp0);
        for (const size_t i : group) {
            wins[i].win_ms = win_ms;
            wins[i].have_parts = have_parts;
            if (have_parts) wins[i].parts = gp;
        }
        // the group's offload, clamped to its window as pick_cause clamps it: it sits inside gap_work_ms too
        if (have_parts) gap_offload_ms += std::min(win_ms, std::max(0.0, gp.cpu_offload_ms));
        round_win_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        round_win_rows += group_rows;
        if (dcost_on && n_act > 1 && group.size() > 1 && !group_busy_reading(group) && !ss[0]->window_cold()) {
            const double obs_ms = win_ms - ss[0]->window_capture_ms();
            if (obs_ms > 0.0) dcost.observe(group_rows, obs_ms);
        }
        // every slot's tokens and the rows each keeps, then the group's drafts as one pass, then each slot's tokens out
        // and drafts read
        std::vector<int> kept;
        std::vector<basalt::model::ModelSession*> ds;
        std::vector<int32_t> anchors;
        std::vector<int64_t> dpos;
        std::vector<int> dn;
        for (const size_t i : group) {
            wins[i].round0 = t0;
            wins[i].tw0 = tw0;
            wins[i].tw1 = tw1;
            wins[i].solo = group.size() == 1;
            if (!slot_window_accept(act[i], wins[i])) return false;
            kept.push_back(wins[i].kept);
            if (!wins[i].reading) round_tokens += wins[i].kept;
            // bound drafted tokens to what a slot's share of the batch window can verify next round; a confident round's
            // slots draft the most the rule may take, or, when every slot's least drafts pass the cap, the even share
            // batch_confident_shares leaves each
            if (confident && wins[i].want > 0)
                wins[i].want = n_act * (kSpecMin + 1) > cap ? std::max(0, (cap + n_act - 1) / n_act - 1) : kSpecMax;
            else wins[i].want = std::min(wins[i].want, std::min(per_slot_cap - 1, std::max(0, (spec_cap + n_act - 1) / n_act - 1)));
            if (wins[i].want > 0) {
                const BSlot& sl = bs[(size_t) act[i]];
                ds.push_back(&slot_session(act[i]));
                anchors.push_back(sl.x);
                dpos.push_back(sl.p);
                dn.push_back(wins[i].want);
            }
        }
        const Clock::time_point kept0 = Clock::now();
        if (const basalt::model::Result r = ss[0]->decode_kept(ss.data(), kept.data(), (int) ss.size()); !r.ok()) return failed(r.message);
        gap_work_ms += ms_since(kept0);
        // the drafts and their reads are many short launches: a prompt chunk reading beside holds its next layers meanwhile
        basalt::model::beside_yield().store(true, std::memory_order_release);
        struct Resume {
            ~Resume() { basalt::model::beside_yield().store(false, std::memory_order_release); }
        } resume;
        // the tokens go out while the drafter runs (a model whose drafts are read lazily leaves it running to here)
        for (const size_t i : group) slot_window_emit(act[i], wins[i]);
        if (!ds.empty()) {
            const Clock::time_point draft0 = Clock::now();
            const basalt::model::Result r = ds[0]->draft_batch(ds.data(), anchors.data(), dpos.data(), dn.data(), (int) ds.size());
            const double draft_ms = ms_since(draft0);
            gap_work_ms += draft_ms;
            round_draft_ms += draft_ms;
            if (!r.ok() && r.status != basalt::model::Status::NotImplemented) return failed(r.message);
            for (const size_t i : group) wins[i].drafting = r.ok() && wins[i].want > 0;
        }
        stats_lookups_end();
        for (const size_t i : group)
            if (!slot_window_end(act[i], wins[i])) return false;
        basalt::model::beside_yield().store(false, std::memory_order_release);
    }
    // (a round that reads prompt rows is not the steady state the group means follow: they stay out of them)
    if (bandits && n_act > 1 && !any_reading) gpolicy.observe_round(round_win_rows, round_win_ms);
    const double round_ms = std::chrono::duration<double, std::milli>(Clock::now() - round0).count();
    if (bandits) spolicy.observe(round_tokens, round_ms);
    if (dcost_on && n_act > 1 && round_draft_ms > 0.0) dcost.observe_draft(round_draft_ms);
    return true;
}

}  // namespace basalt::program::serve
