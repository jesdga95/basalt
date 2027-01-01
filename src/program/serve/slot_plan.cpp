// src/program/serve/slot_plan.cpp - choose the proposals and bind the rows the target will verify.
#include "slot_window.hpp"
#include "batch_lookup.hpp"
#include "prompt_parts.hpp"

#include <algorithm>
#include <iterator>
#include <span>

namespace basalt::program::serve {
namespace {

using basalt::spec::SuffixDrafter;

// A proposal stays in its slot's buffer until the planner has priced every slot. A series has no suffix match.
struct Copy {
    int rows = 0;
    int match = 0;
};

Copy borrowed_copy(Runtime& rt, int b, int neural, int limit, bool fields) {
    if (limit <= neural) return {};
    auto& sl = rt.bs[(size_t) b];
    const bool sampled = rt.sampled_copies(b);
    const int trial = sl.wide_copy.borrowed_rows(neural, limit, limit, 0);
    // A series needs LONG_ORDER proposals as evidence even when the first trial uses one fewer draft.
    const int probe = std::max(trial, SuffixDrafter::LONG_ORDER + 1);
    const size_t size = (size_t) std::max(limit, probe);
    if (sl.sbuf.size() < size) sl.sbuf.resize(size);
    // An inferred pattern must not hide a longer exact continuation or substitute its untested acceptance rate.
    const int k = sl.sfx->propose(limit - 1, sl.sbuf.data());
    const int match = sl.sfx->last_match();
    const int rows = sl.wide_copy.borrowed_rows(neural, limit, k + 1, match);
    const bool allow_override = !sl.n_dr || sl.dprob[0] < 0.85f;
    if (rows > neural && SuffixDrafter::lookup_adopt_allowed(
                             sl.n_dr, sl.sbuf[0], sl.n_dr ? sl.dr[0] : -1, allow_override, sampled)) return {rows, match};
    if (trial <= neural) return {};
    const int series = rt.series_window(*sl.sfx, (size_t) sl.produced, probe, sl.sbuf.data(),
                                        sampled ? nullptr : sl.dr, sampled ? 0 : sl.n_dr, fields);
    const int width = sl.wide_copy.borrowed_rows(neural, limit, series + 1, 0);
    return width > neural ? Copy{width, 0} : Copy{};
}

// Price the ordinary window and all available neural prefixes, including drafts that did not win a row
// in the first allocation. Never extend a guarded window past the prefix the grammar has checked.
void price_window(const Runtime& rt, int b, const SlotWin& w, int available, LookupOffer& o) {
    o.rows = w.T;
    if (w.from_grammar) {
        o.tokens = w.T;
        return;
    }
    const auto& sl = rt.bs[(size_t) b];
    const int limit = sl.guard && sl.guard->on() ? w.n_neural + 1 : std::min(available, sl.n_dr + 1);
    double joint = 1.0;
    o.prefix[1] = 1.0;
    for (int t = 2; t <= limit; ++t) {
        joint *= rt.bpolicy->chance_rate(sl.dprob[t - 2]);
        o.prefix[t] = o.prefix[t - 1] + joint;
    }
    if (w.from_sfx) {
        const double q = rt.bpolicy->lookup_rate(w.match, rt.sampled_copies(b));
        o.tokens = 1.0;
        for (int t = 2; t <= w.T; ++t) o.tokens = 1.0 + q * o.tokens;
    } else {
        // The last window can contain more neural rows than the remaining output budget.
        o.tokens = o.prefix[std::min(w.T, available)];
    }
}

}  // namespace

void Runtime::plan_shared_lookups(const std::vector<int>& slots, std::vector<SlotWin>& wins, std::vector<int>& rows, int cap) {
    const auto& model = slot_session(slots.front());
    const int neural = model.max_window();
    if (model.batch_lookup_window(std::nullopt) <= model.max_lookup_window()) return;
    LookupOffer offers[basalt::kernels::kWindowSegsMax]{};
    int matches[basalt::kernels::kWindowSegsMax];
    for (size_t i = 0; i < slots.size(); ++i) {
        const int b = slots[i];
        BSlot& sl = bs[(size_t) b];
        const SlotWin& w = wins[i];
        if (w.reading) return;
        const auto& session = slot_session(b);
        const int boundary = session.window_limit(sl.p);
        const int64_t room = std::min({slot_context(b) - sl.p - 1, sl.max_new - sl.produced,
                                       boundary > 0 ? int64_t{boundary} : INT64_MAX});
        price_window(*this, b, w, (int) std::clamp<int64_t>(room, 1, neural), offers[i]);
        if (!sl.sfx || room <= neural) continue;
        const int mapped = session.batch_lookup_window(sl.p);
        const int limit = (int) std::min<int64_t>(room, mapped);
        Copy offer = borrowed_copy(*this, b, neural, limit, false);
        if (!offer.rows) continue;
        if (sl.guard && sl.guard->on()) {
            const int n = offer.rows - 1;
            const auto gr = sl.guard->refine_drafts(sl.sbuf.data(), n, n, false, false, false);
            offer.rows = sl.wide_copy.borrowed_rows(neural, limit, gr.kept + 1, offer.match);
            if (offer.rows <= neural) continue;
        }
        matches[i] = offer.match;
        offers[i].limit = offer.rows;
        offers[i].chance = offer.match ? bpolicy->lookup_rate(offer.match, sampled_copies(b)) : sl.wide_copy.series_rate();
    }
    if (!plan_lookups(dcost, std::span(offers, slots.size()), neural, cap, (size_t) dc_rounds_)) return;
    for (size_t i = 0; i < slots.size(); ++i) {
        const LookupOffer& o = offers[i];
        SlotWin& w = wins[i];
        if (!o.copy && o.rows == rows[i] && !(w.from_sfx && o.prefix[o.rows] > o.tokens)) continue;
        w.T = rows[i] = o.rows;
        w.from_sfx = o.copy;
        w.from_grammar = false;
        w.match = o.copy ? matches[i] : 0;
        // The grammar has already checked any guarded prefix. Rebind even at equal width if the source changed.
        slot_window_bind(slots[i], w, 0);
    }
}

// The slot's next window: its anchor and the drafts its drafter left (as many as the draft policy takes, as its drafter's
// own length rule keeps, or in a confident window as many as the limit).
void Runtime::slot_window_begin(int b, SlotWin& w, int limit) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = slot_session(b);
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
        const int fold_rows = s.prompt_fold_rows() > 0 ? s.prompt_fold_rows() : s.max_window();
        w.T = folded_prompt_rows(sl.p, (int64_t) sl.pend.size(), sl.pend_check, fold_rows);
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
    const bool greedy = sp.greedy || sp.temperature <= 0.0f;
    int width = sl.n_dr + 1;
    if (!is_tree && !w.cost_planned) {
        if (own > 0) width = own;
        else if (!w.confident && w.packed_rows) width = w.packed_rows;
        else if (!w.confident) width = greedy ? bpolicy->window(sl.dprob, sl.n_dr)
                                              : bpolicy->window_with_tail(sl.dprob, sl.n_dr_neural, sl.n_dr);
    }
    w.T = std::max(1, std::min(width, most));
    w.from_sfx = false;
    w.from_grammar = false;
    w.n_neural = 0;
    w.match = 0;
    if (sl.sfx && most >= 2) {
        const bool constrained = sl.guard && sl.guard->on();
        const bool fields = lone_round && !w.confident && sl.imgs.empty() && sl.lp_top < 0 && !sl.script_guard.on && sl.bias.empty();
        const int64_t available = std::min<int64_t>(room, sl.max_new - sl.produced);
        const int batch = lone_round ? s.batch_lookup_window(sl.p) : s.max_lookup_window();
        const bool borrowing = batch > s.max_lookup_window();
        const int widest = !borrowing && greedy && !constrained && !sl.script_guard.on ? s.max_greedy_lookup_window() : batch;
        Copy copy;
        if (borrowing && available > s.max_window())
            copy = borrowed_copy(*this, b, s.max_window(), (int) std::min<int64_t>(widest, available), fields);
        if (!copy.rows) {
            int copy_cap = 0, series_cap = 0;
            if (!borrowing && (!greedy || constrained) && widest > most && available > most) {
                int32_t next = 0;
                if (sl.sfx->propose(1, &next) > 0) copy_cap = sl.wide_copy.cap(s.max_window(), widest, sl.sfx->last_match());
                series_cap = sl.wide_copy.series_cap(s.max_window(), widest);
            }
            const int lookup = borrowing ? most : SuffixDrafter::lookup_rows(most, widest, available, greedy, constrained, copy_cap);
            const int series_rows = borrowing ? most : SuffixDrafter::lookup_rows(most, widest, available, greedy, constrained, series_cap);
            const int extra = lone_round && greedy && !constrained
                ? s.solo_series_rows({sl.windows, sl.solo_windows, sl.drafts_offered, sl.drafts_accepted}) : 0;
            const int rows = extra > series_rows && extra <= available ? extra : series_rows;
            if ((size_t) std::max(rows, lookup) > sl.sbuf.size()) sl.sbuf.resize((size_t) std::max(rows, lookup));
            const int series = rows > most ? series_window(*sl.sfx, (size_t) sl.produced, rows, sl.sbuf.data(),
                                                           greedy ? sl.dr : nullptr, greedy ? sl.n_dr : 0, fields) : 0;
            if (series > 0 && (rows <= series_rows || series + 1 == rows)) copy = {series + 1, 0};
            else {
                const int k = sl.sfx->propose(lookup - 1, sl.sbuf.data());
                copy = {k + 1, sl.sfx->last_match()};
            }
        }
        w.match = copy.match;
        const bool allow_override = lone_round && w.match >= SuffixDrafter::LONG_ORDER && (is_tree || sl.n_dr == 0 || sl.dprob[0] < 0.85f);
        if (copy.rows > 1 && (!w.match || (w.cost_planned && !sl.n_dr && w.match >= 2 * SuffixDrafter::LONG_ORDER))) {
            w.T = copy.rows;
            w.from_sfx = true;
        } else if (copy.rows > 1 && SuffixDrafter::lookup_adopt_allowed(
                                       sl.n_dr, sl.sbuf[0], sl.n_dr ? sl.dr[0] : -1, allow_override, !greedy)) {
            const int k = copy.rows - 1;
            const bool parts = greedy && is_tree && !std::equal(sl.sbuf.begin(), sl.sbuf.begin() + std::min(k, sl.n_dr), sl.dr);
            const int neural_n = std::min(greedy ? sl.n_dr : std::min(sl.n_dr_neural, sl.n_dr), most - 1);
            const bool sampled = sampled_copies(b);
            const auto pk = own > 0 || is_tree
                ? bpolicy->choose(w.T, k, w.match, sampled, parts)
                : bpolicy->choose_window(sl.dprob, neural_n, k, w.match, sampled, !greedy);
            if (pk.lookup && (!(w.cost_planned && own > 0) || pk.t >= w.T)) {
                w.T = pk.t;
                w.from_sfx = true;
            }
        }
    }
    slot_window_bind(b, w, most);
}

// Binding also rebuilds the draw pointers, counter and penalty history when a costed copy replaces a neural window.
void Runtime::slot_window_bind(int b, SlotWin& w, int most) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = slot_session(b);
    auto& sp = slot_sampling[(size_t) b];
    const bool sampled = sampled_copies(b);
    const bool is_tree = sl.n_dr > 0 && sl.dprob[0] > 1.5f;
    int T = w.T;
    std::copy(sl.dprob, sl.dprob + std::min(T - 1, sl.n_dr), w.chance);
    w.win.assign((size_t) std::max(T, most), 0);
    w.win[0] = sl.x;
    std::copy_n(w.from_sfx ? sl.sbuf.data() : sl.dr, T - 1, w.win.begin() + 1);
    bool grammar_added = false;
    w.n_neural = w.from_sfx ? 0 : (T - 1);
    if (most >= 2 && sl.guard && sl.guard->on() && !(is_tree && !w.from_sfx)) {
        const int n_in = T - 1;
        // a copy wider than the drafter's window keeps its own rows: every token the grammar takes stays in it
        const int width = w.from_sfx && T > s.max_window() ? T : most;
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
    w.win.resize((size_t) T);
    w.out.assign((size_t) T, -1);
    w.d = {};
    w.d.tokens = w.win.data();
    w.d.n_tokens = T;
    w.d.pos = sl.p;
    w.d.output_remaining = sl.max_new - sl.produced;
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

}  // namespace basalt::program::serve
