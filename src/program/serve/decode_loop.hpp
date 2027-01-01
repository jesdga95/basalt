// src/program/serve/decode_loop.hpp - the window loop of a request, one instance per model backend.
//
// `B` is the model's request class: every call on it is inline, so a window pays no indirect call.  `B::kSpeculates`
// adds drafted windows, prompt lookup and pipelined windows; without it every window holds one token.
#pragma once

#include "request.hpp"
#include "err_line.hpp"
#include "logprobs.hpp"
#include "reply_rows.hpp"
#include "window_guards.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/core/window_clock.hpp"

namespace basalt::program::serve {

template <class B>
Flow Request::decode_loop(B& b) {
    using Host = basalt::core::DecodeHostTiming;
    constexpr bool kSpec = B::kSpeculates;
    mark_first_phase(FirstTokenTiming::Other);
    if (const Flow flow = b.decode_begin(); flow != Flow::proceed) return flow;
    const bool ppl_forced = ppl != nullptr && req_ppl_force != 0;   // a fixed-text replay: draft as decode does, judge against the base
    p = fold_p0;
    x = (int32_t) ids[(size_t) fold_p0];
    b.seed_tiers();
    first_window = true;
    produced_n = 0;
    draft_offered = 0;
    draft_accepted = 0;
    windows = 0;
    const int64_t row_cap =
        ppl != nullptr ? b.max_verify_window() : std::max(b.max_lookup_window(), b.max_greedy_lookup_window());
    const size_t win_cap = (size_t) std::max<int64_t>(row_cap, n - fold_p0);
    window = std::vector<int32_t>(win_cap);
    outv = std::vector<int32_t>(win_cap);
    consumed.reserve((size_t) (n + max_new + row_cap));
    for (int64_t i = 0; i < fold_p0; ++i) consumed.push_back((int32_t) ids[(size_t) i]);
    finish = "length";
    b.decode_state_begin();
    d0 = Clock::now();
    if (first_token_timing && !first_token_timing->emitted) first_token_timing->mark(FirstTokenTiming::Setup, d0);
    b.decode_stats_begin();
    if (cancelled) finish = "cancel";

    const std::vector<int64_t>& eos_ids = runtime_.o.eos_ids;
    std::vector<float> lp_rows;             // logprobs=K: the picks' rows (row_logprobs)
    std::vector<std::string> lp_fields;     // and each pick's P line fields, sent ahead of its T line
    // the decode gap warnings (decode_gaps.hpp): the window record, and this slot's baselines it is judged against
    Clock::time_point prev_emit{};
    double idle0 = runtime_.gap_idle_ms;
    bool armed = false;
    basalt::core::WindowParts wp0{}, wp1{};
    WindowRecord rec;
    while (!cancelled && produced_n < max_new && !batch_first) {   // (a batch slot's first token comes from the batch window)
        Host::mark(-1);
        rec = WindowRecord{};   // this window's record, filled at its end
        int T = 1;
        if constexpr (kSpec) T = b.draft_window();
        if (first_window) T = (int) (n - fold_p0);
        const int e0 = first_window ? T - 1 : 0;   // rows before it are prompt tokens: forced, not emitted
        if (ppl != nullptr) {
            if (p >= ppl->end()) break;
            T = (int) std::min<int64_t>(ppl_forced ? T : req_ppl_t, ppl->end() - p);
        }
        bool from_sfx = false;
        int sfx_match = 0;
        if constexpr (kSpec) b.lookup_window(T, from_sfx, sfx_match);
        if (ppl_forced) T = (int) std::min<int64_t>(T, ppl->end() - p);   // a lookup window ends at the base's last token too
        const bool timed_round = !first_window;
        const bool first_win = first_window;   // the gap warning's exclusion: the first window of this request (it is cleared below)
        const Clock::time_point round0 = Clock::now();
        if (p + T > runtime_.o.max_context) break;
        window[0] = x;
        if constexpr (kSpec) b.fill_drafts(T, from_sfx);
        bool from_grammar = false;
        int n_neural = from_sfx ? 0 : (T - 1);
        if constexpr (kSpec) {
            if (gguard != nullptr && gguard->on() && !first_window && ppl == nullptr && !b.window_held() &&
                !(b.is_tree_draft() && !from_sfx)) {
                // a copy wider than the drafter's window keeps its own rows: every token the grammar takes stays in it
                const int width = from_sfx && T > b.max_window() ? std::min(T, b.max_lookup_window()) : b.max_window();
                const int most = (int) std::min<int64_t>({(int64_t) width, b.most_rows(), runtime_.o.max_context - p});
                if (most >= 2) {
                    const int n_in = T - 1;
                    const int cap = (int) std::min<int64_t>((int64_t) (most - 1), std::max<int64_t>(0, max_new - produced_n - 1));
                    const bool allow_extend = from_sfx || req_sp.greedy || req_temperature <= 0.0f;
                    const int max_extend_kept = allow_extend ? b.grammar_extend_limit(n_in, from_sfx, sfx_match) : 0;
                    const auto gr = gguard->refine_drafts(window.data() + 1, n_in, cap, b.can_grammar_draft(),
                                                          allow_extend, true, max_extend_kept);
                    if (gr.pruned || gr.added) {
                        const bool sampled_neural = !(req_sp.greedy || req_temperature <= 0.0f) && !from_sfx;
                        T = basalt::program::grammar::Guard::window_drafts(gr, most - 1, sampled_neural) + 1;
                        from_grammar = true;
                        if (!from_sfx) n_neural = gr.kept;
                        b.note_grammar_draft(gr.pruned, gr.added);
                    }
                }
            }
        }
        if (e0 > 0)
            for (int i = 1; i < T; ++i) window[(size_t) i] = (int32_t) ids[(size_t) (p + i)];
        if (ppl != nullptr && !ppl_forced)
            for (int i = 0; i < T; ++i) window[(size_t) i] = ppl->token(p + i);
        int TB = 0;
        basalt::core::progress_at("decode window at position", p);   // a stall here is not the prompt's
        const Clock::time_point kv0 = Clock::now();
        const int room_verdict = b.before_window(T, p);   // 0 go on, 1 the reply ends here (kv_stop), 2 failed
        const double kv_ms = std::chrono::duration<double, std::milli>(Clock::now() - kv0).count();
        if (room_verdict == 1) break;
        if (room_verdict == 2) { emit_err("%s", runtime_.err.c_str()); return Flow::error; }
        if (hist_n > 0) {
            // the tails the penalties count over, one per row: the tokens the state has consumed, the fed-back
            // head `x` (it joins `consumed` only after this window commits), then the drafts before that row -
            // what plain decode would have counted there
            basalt::kernels::penalty_rows(consumed.data(), (int64_t) consumed.size(), window.data(), T,
                                          hist_n, b.history_stage());
            b.upload_history(T);
        }
        Host::mark(Host::kWindowSetup);
        b.mark_before_run();
        runtime_.stats_lookups_begin();
        typename B::TierStep tier(b);
        tier.before_window(T, e0, from_sfx || from_grammar);
        const Clock::time_point tw0 = Clock::now();
        const bool have_parts = b.window_parts(wp0);
        bool ran;
        {
            const basalt::core::window_clock::Owner owner;   // this thread owns the window: its timers fill the parts
            {
                const basalt::core::trace::Scope ts(basalt::core::trace::Site::decode_window, &rec.window_ms);
                ran = b.run_window(T, e0, TB);
            }
            if (have_parts) b.window_parts(wp1);   // while the window is still owned: the parts are this thread's own
        }
        const bool paired = TB > 0;
        bool held_run = false;
        if constexpr (kSpec) held_run = b.take_held(T);
        if (!ran || b.window_failed()) {
            if (b.window_refused()) {   // the session already logged the refusal as a warning
                std::printf("ERR %s\n", b.window_error());
                return Flow::next;
            }
            emit_err("%s", b.window_error());
            return Flow::error;
        }
        if (ppl_forced)   // the chunk's tokens stand in for the target's picks
            for (int t = 0; t < T; ++t) outv[(size_t) t] = ppl->token(p + t + 1);
        int a = 0;
        if (e0 > 0) {
            for (int i = 0; i < e0; ++i) outv[(size_t) i] = window[(size_t) i + 1];
            a = T - 1;
            if constexpr (kSpec) b.relax_note_forced(a);
        } else if constexpr (kSpec) {
            a = b.accept_drafts(T);
        }
        int emit_a = a;   // last row whose pick is emitted (< e0 if grammar hits a dead end on row e0)
        if (ppl == nullptr) {
            const int max_emit = e0 + (int) std::max<int64_t>(0, max_new - produced_n);
            bool cont_ok = false;
            if constexpr (kSpec) cont_ok = e0 == 0 && b.can_continue_after_redraw(req_sp.greedy || req_temperature <= 0.0f);
            const WindowGuardStatus wgs = check_window_guards(
                script_guard, runtime_.script_vocab.get(), gguard.get(), window.data(), outv.data(), T, e0, emit_a, a,
                max_emit, eos_ids, req_bias, runtime_.n_vocab, grammar_dead, grammar_resamples,
                [&](int, int cur_a) {
                    const ReplyRows pre = reply_rows(outv.data(), e0, cur_a, produced_n, max_new, eos_ids, false);
                    return e0 + pre.emit;
                },
                [&](int miss, int32_t gtok) {
                    const ReplyRows cur_rr = reply_rows(outv.data(), e0, miss, produced_n, max_new, eos_ids, false);
                    return cont_ok && miss + 1 < T && window[(size_t) miss + 1] == gtok && !cur_rr.ends &&
                           produced_n + cur_rr.emit < max_new;
                },
                [&](int row, const uint32_t* allow_mask, size_t n_words, const float* bias, int32_t& t) {
                    return b.resample_row(row, p, allow_mask, n_words, bias, t, runtime_.err);
                },
                [&](int row, std::vector<float>& lg) { return b.copy_logits(row, lg.data()); });
            if (wgs != WindowGuardStatus::ok) {
                const char* fallback_err = wgs == WindowGuardStatus::script_failed ? "the script filter draw failed"
                                                                                   : "the masked draw failed";
                emit_err("%s", runtime_.err.empty() ? fallback_err : runtime_.err.c_str());
                return Flow::error;
            }
        }
        if (req_logprobs >= 0 && ppl == nullptr && emit_a >= e0) {   // the picks are final: read their rows before the commit
            constexpr int S = basalt::kernels::kLogprobStride;
            lp_rows.resize((size_t) (emit_a + 1 - e0) * S);
            lp_fields.assign((size_t) emit_a + 1, std::string());
            if (!b.row_logprobs(e0, emit_a + 1 - e0, outv.data() + e0, req_logprobs, lp_rows.data())) {
                emit_err("logprobs: the head logits read failed");
                return Flow::error;
            }
            for (int i = e0; i <= emit_a; ++i)
                lp_fields[(size_t) i] = logprob_fields(lp_rows.data() + (size_t) (i - e0) * S, outv[(size_t) i], req_logprobs);
        }
        if (ppl != nullptr && !ppl_forced) {   // every row scored (unless ppl_score=0) and committed
            emit_a = a = T - 1;
            for (int t = 0; t < T; ++t) {
                if (req_ppl_score != 0) {
                    std::vector<float> lg((size_t) runtime_.n_vocab);
                    if (!b.copy_logits(t, lg.data()) || !ppl->score(p + t, std::move(lg), runtime_.err)) {
                        emit_err("ppl: %s", runtime_.err.empty() ? "the head logits copy failed" : runtime_.err.c_str());
                        return Flow::error;
                    }
                }
                outv[(size_t) t] = ppl->token(p + t + 1);   // as if every draft were accepted: x, the MTP
            }
        }
        static const bool forced_rows = std::getenv("LAB_FORCE_SCORE") != nullptr;   // lab: a fixed text's drafted replay is scored too (the rows that count)
        if (ppl_forced && forced_rows && e0 == 0) {
            for (int t = 0; t <= emit_a; ++t) {
                std::vector<float> lg((size_t) runtime_.n_vocab);
                if (!b.copy_logits(t, lg.data()) || !ppl->score(p + t, std::move(lg), runtime_.err)) {
                    std::printf("ERR ppl: %s\n", runtime_.err.empty() ? "the head logits copy failed" : runtime_.err.c_str());
                    return Flow::error;
                }
            }
        }
        bool hold = false;
        if constexpr (kSpec) {
            if (!b.after_accept(T, a, e0, from_sfx, from_grammar, held_run, paired, hold)) {
                emit_err("%s", runtime_.err.c_str());
                return Flow::error;
            }
        }
        const Clock::time_point tw1 = Clock::now();
        Host::mark(-1);
        // the picks this window sends and the rows it keeps: a window that ends the reply keeps no row past its
        // last pick, and that pick is the next token, as at any window's end
        const ReplyRows rr = reply_rows(outv.data(), e0, emit_a, produced_n, max_new, eos_ids, ppl != nullptr);
        const int keep = grammar_dead ? std::max(e0 + 1, rr.keep) : rr.keep;
        // the draft launches first; the commit, the adaptive round and the output go in its shadow
        const bool will_draft = !grammar_dead && !rr.ends && produced_n + rr.emit < max_new;
        if constexpr (kSpec) b.note_draft_probs(from_sfx, n_neural);
        b.stamp_before_commit();
        if (!hold && !b.commit(keep, runtime_.err, 2)) {
            emit_err("%s", runtime_.err.c_str());
            return Flow::error;
        }
        Host::mark(Host::kCommit);
        for (int i = 0; i < keep; ++i) consumed.push_back(window[(size_t) i]);
        draft_offered += T - 1 - e0;
        draft_accepted += std::max(0, emit_a - e0);
        ++windows;
        first_window = false;
        bool commit_ok = true, after_ran = false, eos = false;
        std::string cerr;
        Clock::time_point emitted{};   // when the token line was out (the gap warning's gap point)
        double emit_ms_w = 0;          // the write itself, the gap warning's emit
        auto after_launch = [&] {
            after_ran = true;
            commit_ok = hold ? true : b.commit(keep, cerr, 1);
            if (!hold) tier.after_commit();
            Host::mark(-1);
            const basalt::core::trace::Scope es(basalt::core::trace::Site::emit, &emit_ms_w);
            for (int i = e0; i <= emit_a && produced_n < max_new && !eos; ++i) {
                if (req_logprobs >= 0 && ppl == nullptr) std::printf("P%s\n", lp_fields[(size_t) i].c_str());
                std::printf("T %d\n", (int) outv[(size_t) i]);
                basalt::core::progress_beat();
                ++produced_n;
                b.on_token(outv[(size_t) i]);
                eos = ppl == nullptr &&
                      std::find(eos_ids.begin(), eos_ids.end(), (int64_t) outv[(size_t) i]) != eos_ids.end();
            }
            std::fflush(stdout);
            emitted = Clock::now();
            if (first_token_timing && produced_n > 0) first_token_timing->first_token(emitted);
            Host::mark(Host::kEmit);
        };
        b.count_round();
        const int64_t sent0 = produced_n;
        const Clock::time_point tw2 = Clock::now();
        bool drafted = true;
        if constexpr (kSpec) {
            const bool grammar_window = gguard != nullptr && gguard->on();
            const bool seed_slot = first_win && !grammar_dead && !grammar_window && a == e0 && runtime_.admit_slot == 0 &&
                                   runtime_.o.batch == 1 && rr.can_seed_slot(runtime_.admit_max_new);
            drafted = b.draft_next(T, a, e0, from_sfx && sfx_match == 0, grammar_window, will_draft, seed_slot, after_launch);
            if (!drafted && b.draft_fatal()) return Flow::error;
        }
        if (!after_ran) after_launch();
        b.window_timing(T, a, from_sfx || from_grammar, round0, tw0, tw1, tw2);
        // the decode gap warnings: judge this window's gap since the last emit, and keep this slot's baselines
        rec.slot = slot_b < 0 ? 0 : slot_b;   // a plain solo GEN has no slot: the ConsoleStats mapping
        rec.site = "decode_window";
        rec.emitted = emitted;
        rec.emit_ms = emit_ms_w;
        rec.gap_ms = armed ? std::chrono::duration<double, std::milli>(emitted - prev_emit).count() : -1;
        rec.kv_ms = kv_ms;
        rec.idle_ms = runtime_.gap_idle_ms - idle0;
        rec.command_ms = 0;   // the solo request owns the command thread between its windows: nothing else ran
        rec.have_parts = have_parts;
        if (have_parts) rec.parts = parts_diff(wp1, wp0);
        rec.excluded = first_win || b.window_cold();
        if (runtime_.gaps.on_window(rec)) basalt::core::trace::mark(basalt::core::trace::Site::gap_over_bar, (int64_t) rec.gap_ms);
        runtime_.trace_on_gap(rec);   // --trace-gap-ms: a gap this long dumps the flight recorder
        prev_emit = emitted;
        idle0 = runtime_.gap_idle_ms;
        armed = true;
        if (!first_win) {
            runtime_.decode_busy_s += rec.window_ms / 1000;
            runtime_.decode_tokens += produced_n - sent0;
        }
        tier.finish();
        runtime_.stats_window(slot_b, T - 1 - e0, std::max(0, emit_a - e0), (int) (produced_n - sent0));
        runtime_.stats_lookups_end();
        runtime_.stats_tick();
        b.mark_after_window();
        if (!commit_ok) {
            emit_err("%s", cerr.c_str());
            return Flow::error;
        }
        if (!tier.ok()) {
            emit_err("an adaptive refill failed");
            return Flow::error;
        }
        if (!drafted) {
            emit_err("%s", runtime_.err.c_str());
            return Flow::error;
        }
        Host::mark(-1);
        if constexpr (kSpec) {
            if (timed_round && !eos && !grammar_dead) b.observe_policy(from_sfx, from_grammar, n_neural, T, a, sfx_match, round0);
        }
        Host::mark(Host::kObserve);
        b.mark_loop_end();
        if (eos) { finish = "stop"; break; }
        if (grammar_dead) { finish = "error"; break; }
        b.shed_low();
        if (runtime_.halted()) { finish = "cancel"; break; }
        x = outv[(size_t) keep - 1];
        p += keep;
        b.stamp_loop_end();
    }
    b.decode_end();
    if (ppl != nullptr && !ppl->finish(runtime_.err)) {
        emit_err("%s", runtime_.err.c_str());
        return Flow::error;
    }
    return Flow::proceed;
}

}  // namespace basalt::program::serve
