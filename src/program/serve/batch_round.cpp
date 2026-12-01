// src/program/serve/batch_round.cpp - the batch slots' rounds, for every model (docs/architecture/batching.md): each active slot's
// window, the rows the windows share, the groups that run as one batch through the model's sessions, then each slot's
// accepted drafts, grammar, logprobs, tokens out and next drafts.
#include "batch_plan.hpp"
#include "logprobs.hpp"
#include "state.hpp"

#include "basalt/core/trace.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/protocol.hpp"

#include <iterator>

namespace basalt::program::serve {

// A slot's window of one round: what it feeds, what it drew, and the penalty history rows of its draws.
struct SlotWin {
    int T = 1;
    bool from_sfx = false;   // the drafts are a lookup proposal behind a match of `match` tokens
    int match = 0;
    std::vector<int32_t> win, out, history;
    float chance[basalt::spec::DraftPolicy::kMaxT] = {};
    Clock::time_point round0;
    basalt::model::DecodeRequest d;
    // set by slot_window_accept: the accepted drafts, the rows the slot keeps, the tokens' line, the finish reason, the
    // drafts to start next
    int a = 0;
    int kept = 0;
    std::string line;
    const char* fin = nullptr;
    int want = 0;
    bool drafting = false;
    bool solo = true;
    bool reading = false;    // the rows are prompt tokens the slot reads (BSlot::pend)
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
        w.T = (int) std::min<int64_t>((int64_t) s.max_window(), (int64_t) sl.pend.size());
        w.from_sfx = false;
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
    w.T = std::max(1, std::min(own > 0 ? own : w.confident ? sl.n_dr + 1 : bpolicy->window(sl.dprob, sl.n_dr), most));
    w.from_sfx = false;
    w.match = 0;
    if (sl.sfx && most >= 2) {   // a lookup proposal, as in the solo loop
        const int k = sl.sfx->propose(most - 1, sl.sbuf);
        w.match = sl.sfx->last_match();
        if (k > 0 && (sl.n_dr == 0 || sl.sbuf[0] == sl.dr[0])) {
            const basalt::spec::DraftPolicy::Pick pk = own > 0 ? bpolicy->choose(w.T, k, w.match)
                                                           : bpolicy->choose_window(sl.dprob, std::min(sl.n_dr, most - 1), k, w.match);
            if (pk.lookup) {
                w.T = std::min(pk.t, most);
                w.from_sfx = true;
            }
        }
    }
    const int T = w.T;
    std::copy(sl.dprob, sl.dprob + (T - 1), w.chance);
    w.win.assign((size_t) T, 0);
    w.out.assign((size_t) T, -1);
    w.win[0] = sl.x;
    std::copy(w.from_sfx ? sl.sbuf : sl.dr, (w.from_sfx ? sl.sbuf : sl.dr) + (T - 1), w.win.begin() + 1);
    basalt::kernels::SamplerParams& sp = slot_sampling[(size_t) b];
    w.d = {};
    w.d.tokens = w.win.data();
    w.d.n_tokens = T;
    w.d.pos = sl.p;
    (T > 1 ? w.d.row_tokens : w.d.next_token) = w.out.data();
    w.d.sampling = &sp;
    w.d.drawn_drafts = !w.from_sfx && T > 1;
    if (sl.pen_n > 0) {
        w.history.resize((size_t) T * sl.pen_n);
        basalt::kernels::penalty_rows(sl.ids.data(), (int64_t) sl.ids.size(), w.win.data(), T, sl.pen_n, w.history.data());
        w.d.history = w.history.data();
        w.d.history_len = sl.pen_n;
    }
    sp.counter = (uint64_t) sl.produced;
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
    while (a < T - 1 && win_[(size_t) a + 1] == out_[(size_t) a]) ++a;
    const int64_t ctx = slot_context(b);
    int emit_a = a;   // last row whose pick is emitted (-1 if grammar hits a dead end on row 0)
    if (sl.guard != nullptr && sl.guard->on()) {
        // Only scan picks this window would actually emit (stop at EOS, cancel, max_new, or context limit).
        int scan_rows = 0;
        for (int i = 0; i <= a; ++i) {
            ++scan_rows;
            const int32_t y = out_[(size_t) i];
            const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
            if (eos || sl.stop || sl.produced + scan_rows >= sl.max_new || sl.p + scan_rows + 2 > ctx) break;
        }
        // the first pick the grammar refuses is drawn again under its mask, and the window ends there; with no token
        // allowed at all the slot ends after the valid picks before it, as an error
        const int miss = sl.guard->scan(out_.data(), scan_rows, 0);
        if (miss >= 0) {
            int32_t y = -1;
            std::string why;
            const basalt::program::grammar::Redraw verdict = sl.guard->redraw(
                {},
                [&](const std::vector<float>& bias, int32_t& t) {
                    const basalt::model::Result r = s.resample_row(miss, bias.data(), t);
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
            } else {
                out_[(size_t) miss] = y;
                emit_a = a = miss;
            }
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
        sl.ids.push_back(win_[(size_t) i]);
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
    w.drafting = false;
    return true;
}

// The tokens go out while the drafts run; then the drafts are read, and the slot ends or goes on.
bool Runtime::slot_window_end(int b, SlotWin& w) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = slot_session(b);
    const int T = w.T, a = w.a;
    const char* fin = w.fin;
    if (w.reading) {   // the prompt read: its turn checkpoint, as the solo request takes it
        if (sl.pend.empty() && sl.pend_check && !slot_turn_checkpoint(b)) {
            std::printf("ERR saving a conversation checkpoint failed: %s\n", err.c_str());
            return false;
        }
        sl.gap_armed = false;   // the first window after a read is not judged
        return true;
    }
    double emit_ms_w = 0;   // the write itself, the gap warning's emit
    {
        const basalt::core::trace::Scope es(basalt::core::trace::Site::emit, &emit_ms_w);
        if (!w.line.empty()) basalt::protocol::emit_text(w.line + "\n");
    }
    gap_emit_ms += emit_ms_w;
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
        if (w.solo) {
            const double ms = s.window_cold() ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - w.round0).count();
            if (w.from_sfx) bpolicy->observe(true, T, a, w.match, ms);
            else bpolicy->observe_window(w.chance, T, a, ms);
        } else if (!w.from_sfx) {
            bpolicy->observe_chances(w.chance, T, a);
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
    std::printf("BDONE %d %lld %s %.1f %lld %lld %lld\n", b, (long long) sl.produced, fin,
                std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count(),
                (long long) sl.drafts_accepted, (long long) sl.drafts_offered, (long long) sl.windows);
    sl.active = false;
    sl.gap_armed = false;   // the slot's next request starts its gaps afresh (its first window is never judged)
    sl.cached = o.prompt_cache > 0;
    sl.idle_busy = busy_now();
    sl.guard.reset();
}

// One window of every ready active slot.  A model that does not batch decodes them one session at a time: the slot's drafts
// as a solo window takes them, then the drafts of its next window, which run while its tokens go out.  A model that does
// packs the windows into groups of at most batch_rows() rows (first fit); a group of several runs as one batch through the
// weights, a lone window as a solo one; each group's sessions learn the rows they keep, then draft as one pass, and every
// slot then finishes as above.
bool Runtime::batch_round() {
    // the command thread's work between two rounds (decode_gaps.hpp): the span from the last round's end to here;
    // counted here rather than in dispatch(), so the prompt reads' next_batch_window rounds are counted too
    if (round_end_.time_since_epoch().count() != 0)
        gap_between_ms += std::chrono::duration<double, std::milli>(Clock::now() - round_end_).count();
    struct RoundOut {
        Runtime& rt;
        ~RoundOut() { rt.round_end_ = Clock::now(); }   // the round ends on the way out, at any return point
    } const round_out{*this};
    std::vector<int> act;
    for (int b = 0; b < (int) bs.size(); ++b) {
        // a stopped request ends before another window feeds a token: the solo loop ends at the window boundary the same
        // way, so what the slot keeps is the tokens its client saw (the client continues the conversation from there)
        if (bs[(size_t) b].active && bs[(size_t) b].stop) {
            end_slot(b, "cancel");
            std::fflush(stdout);
            continue;
        }
        if (bs[(size_t) b].active) {
            if (slot_ready(b)) act.push_back(b);
            else bs[(size_t) b].gap_armed = false;   // a KV wait is not a judged gap: its next window starts fresh
        }
    }
    if (act.empty()) return true;
    const auto failed = [&](const std::string& m) {
        std::printf("ERR %s\n", m.c_str());
        return false;
    };
    const auto ms_since = [](const Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    const int cap = slot_session(act[0]).batch_rows();
    if (cap <= 0) {
        SlotWin w;
        for (const int b : act) {
            w.round0 = Clock::now();
            slot_window_begin(b, w, 1 << 20);
            stats_lookups_begin();
            basalt::core::WindowParts wp0{}, wp1{};
            w.have_parts = slot_session(b).window_parts(wp0);
            double win_ms = 0;
            {
                const basalt::core::window_clock::Owner owner;   // this thread owns the window: its timers fill the parts
                {
                    const basalt::core::trace::Scope ws(basalt::core::trace::Site::batch_window, &win_ms);
                    if (const basalt::model::Result r = slot_session(b).decode_window(w.d); !r.ok()) return failed(r.message);
                }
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
    // the windows of a round share the batch's rows.  Drafts with stated chances: each slot its leading drafts by
    // batch_confident_shares (one slot: the policy's window).  Drafters that set their own length: each window as it would run alone, shared max-min fairly when
    // they do not fit (a window held to fewer takes its drafts again within its share)
    constexpr int kShortSpecCap = 16;
    constexpr int kLongSpecCap = 96;
    const int n_act = (int) act.size();
    const int slot_cap_by_n = n_act >= 24 ? 2 : n_act >= 6 ? 3 : n_act >= 2 ? 5 : cap;
    int spec_cap = cap, per_slot_cap = std::min(cap, slot_cap_by_n);
    std::vector<SlotWin> wins(act.size());
    bool confident = false;
    std::vector<int> rows(act.size());
    const BSlot& s0 = bs[(size_t) act[0]];
    if (slot_session(act[0]).own_window(s0.dprob, s0.n_dr) > 0) {
        int64_t max_pos = 0;
        for (int i = 0; i < n_act; ++i) max_pos = std::max(max_pos, bs[(size_t) act[(size_t) i]].p);
        spec_cap = max_pos >= 4096 ? std::min(cap, kLongSpecCap) : std::min(cap, kShortSpecCap);
        const int row_cap = std::min(cap, std::max(n_act, spec_cap));
        per_slot_cap = std::min(row_cap, slot_cap_by_n);
        for (int i = 0; i < n_act; ++i) {
            slot_window_begin(act[(size_t) i], wins[(size_t) i], per_slot_cap);
            rows[(size_t) i] = wins[(size_t) i].T;
        }
        const std::vector<int> share = batch_fair_shares(rows, row_cap);
        for (int i = 0; i < n_act; ++i)
            if (share[(size_t) i] < rows[(size_t) i]) {
                slot_window_begin(act[(size_t) i], wins[(size_t) i], share[(size_t) i]);
                rows[(size_t) i] = wins[(size_t) i].T;
            }
    } else {
        confident = n_act > 1;
        if (confident) per_slot_cap = std::min(cap, kSpecMax + 1);
        std::vector<std::vector<double>> joint(act.size());
        for (int i = 0; i < n_act; ++i) {
            const BSlot& sl = bs[(size_t) act[(size_t) i]];
            double all = 1.0;
            const int max_k = std::min(sl.n_dr, std::max(0, per_slot_cap - 1));
            for (int k = 0; k < max_k; ++k) joint[(size_t) i].push_back(all *= bpolicy->chance_rate(sl.dprob[k]));
        }
        const std::vector<int> share = confident ? batch_confident_shares(joint, (int) bs.size(), cap) : batch_shares(joint, cap);
        for (int i = 0; i < n_act; ++i) {
            wins[(size_t) i].confident = confident;
            slot_window_begin(act[(size_t) i], wins[(size_t) i], std::min(share[(size_t) i], per_slot_cap));
            rows[(size_t) i] = wins[(size_t) i].T;
        }
    }
    const std::vector<std::vector<size_t>> groups = batch_groups(rows, cap);
    for (const std::vector<size_t>& group : groups) {
        const Clock::time_point t0 = Clock::now();
        stats_lookups_begin();
        std::vector<basalt::model::ModelSession*> ss;
        for (const size_t i : group) ss.push_back(&slot_session(act[i]));
        basalt::core::WindowParts wp0{}, wp1{};
        const bool have_parts = ss[0]->window_parts(wp0);
        double win_ms = 0;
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
        // every slot's tokens and the rows each keeps, then the group's drafts as one pass, then each slot's tokens out
        // and drafts read
        std::vector<int> kept;
        std::vector<basalt::model::ModelSession*> ds;
        std::vector<int32_t> anchors;
        std::vector<int64_t> dpos;
        std::vector<int> dn;
        for (const size_t i : group) {
            wins[i].round0 = t0;
            wins[i].solo = group.size() == 1;
            if (!slot_window_accept(act[i], wins[i])) return false;
            kept.push_back(wins[i].kept);
            // bound drafted tokens to what a slot's share of the batch window can verify next round; a confident round's
            // slots draft the most the rule may take
            if (confident && wins[i].want > 0) wins[i].want = kSpecMax;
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
        if (!ds.empty()) {
            const Clock::time_point draft0 = Clock::now();
            const basalt::model::Result r = ds[0]->draft_batch(ds.data(), anchors.data(), dpos.data(), dn.data(), (int) ds.size());
            gap_work_ms += ms_since(draft0);
            if (!r.ok() && r.status != basalt::model::Status::NotImplemented) return failed(r.message);
            for (const size_t i : group) wins[i].drafting = r.ok() && wins[i].want > 0;
        }
        stats_lookups_end();
        for (const size_t i : group)
            if (!slot_window_end(act[i], wins[i])) return false;
    }
    return true;
}

}  // namespace basalt::program::serve
