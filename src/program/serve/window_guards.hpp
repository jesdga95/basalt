// src/program/serve/window_guards.hpp - per-window script-guard and grammar-guard verification shared by solo and slot paths.
#pragma once

#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/script_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace basalt::program::serve {

enum class WindowGuardStatus : uint8_t {
    ok = 0,
    script_failed,
    grammar_failed,
    no_scores,
};

/// Whether a row of logits is no answer: it holds a NaN, or its finite scores are all equal or none.  A NaN ahead of the
/// head gives either (a head that reads a quantized input can answer all zeros); -inf is an unused or banned row's.
inline bool row_without_scores(const std::vector<float>& lg) {
    float lo = INFINITY, hi = -INFINITY;
    for (const float v : lg) {
        if (std::isnan(v)) return true;
        if (std::isfinite(v)) { lo = std::min(lo, v); hi = std::max(hi, v); }
    }
    return lo >= hi;
}

/// The error of a request with such a row.
inline constexpr const char* kNoScores =
    "the model gave no usable scores for the next token (a computation on the GPU went wrong)";

/// Verifies `out[e0 .. a]` against `script_guard` and `gguard` (either or both may be inactive), updating `out`,
/// `emit_a`, `a`, `grammar_dead`, `grammar_resamples`, and both guards' states strictly along the accepted prefix.
///
/// When both guards are active:
/// - `script_guard` is probed on a copy before `gguard->scan` so `gguard` never advances past a script-rejected pick
///   and `script_guard` never advances past a grammar-rejected pick.
/// - Grammar redraw builds its bias from `script_guard` at the accepted prefix `out[e0 .. miss - 1]` (using
///   `pending_utf8_bias` when `utf8_len > 0`) and advances `script_guard` across the committed redraw token.
/// - If grammar redraw resumes a speculative suffix (`window[miss + 1] == gtok`), subsequent iterations verify the
///   resumed rows with both `script_guard` and `gguard`.
///
/// Before either: a greedy pick is token 0 for a row without scores (row_without_scores), so a pick of 0 has its row
/// read.  Among equal scores a sampled pick, or one with a logit bias or a penalty, can be any token, which goes unseen.
/// The accepted rows are looked at again after the guards, which can redraw a pick as 0 or accept more rows.
template <typename ScanEndFn, typename CanContinueFn, typename ResampleFn, typename CopyLogitsFn>
WindowGuardStatus check_window_guards(
    ScriptGuard& script_guard,
    const ScriptVocab* script_vocab,
    basalt::program::grammar::Guard* gguard,
    const int32_t* window,
    int32_t* out,
    int T,
    int e0,
    int& emit_a,
    int& a,
    int max_emit_no_grammar,
    const std::vector<int64_t>& eos_ids,
    const std::vector<float>& req_bias,
    int64_t n_vocab,
    bool& grammar_dead,
    int64_t& grammar_resamples,
    ScanEndFn&& scan_end,
    CanContinueFn&& can_continue,
    ResampleFn&& resample_row,
    CopyLogitsFn&& copy_logits) {
    std::vector<float> lg;
    const auto lacks_scores = [&] {   // rows [e0, emit_a]
        for (int i = e0; i <= emit_a; ++i) {
            if (out[i] != 0) continue;
            lg.resize((size_t) n_vocab);
            if (copy_logits(i, lg) && row_without_scores(lg)) return true;
        }
        return false;
    };
    if (lacks_scores()) return WindowGuardStatus::no_scores;
    const bool has_grammar = gguard != nullptr && gguard->on();
    if (!has_grammar) {
        if (script_guard.on && script_vocab != nullptr) {
            if (!script_guard.check_window(
                    script_vocab, out, e0, emit_a, a, max_emit_no_grammar, eos_ids, req_bias,
                    [&](int miss, const std::vector<float>& bias, int32_t& t) {
                        return resample_row(miss, nullptr, 0, bias.data(), t);
                    })) {
                return WindowGuardStatus::script_failed;
            }
            if (lacks_scores()) return WindowGuardStatus::no_scores;
        }
        return WindowGuardStatus::ok;
    }

    int scan_from = e0;
    bool first_scan = true;
    while (scan_from <= a) {
        const int scan_rows = scan_end(scan_from, a);
        if (scan_from >= scan_rows) break;

        const bool sg_active = script_guard.on && script_guard.banned_mask != 0 &&
                               script_vocab != nullptr && !script_vocab->empty();
        int smiss = -1;
        ScriptGuard sg_next = script_guard;
        if (sg_active) {
            for (int i = scan_from; i < scan_rows; ++i) {
                if (!sg_next.accept_token(script_vocab, out[i])) {
                    smiss = i;
                    break;
                }
            }
        }

        const int g_limit = smiss >= 0 ? smiss : scan_rows;
        int miss = -1;
        if (g_limit > scan_from) {
            miss = gguard->scan(out, g_limit, scan_from, first_scan);
            first_scan = false;
        }

        if (miss < 0 && smiss < 0) {
            if (sg_active) script_guard = sg_next;
            break;
        }

        bool script_advanced_to_miss = false;
        if (miss < 0 && smiss >= 0) {
            // Grammar accepted out[scan_from .. smiss - 1]; resample out[smiss] under ScriptGuard's accepted-prefix
            // state, then verify the replacement against the grammar before advancing ScriptGuard past `smiss`.
            script_guard = sg_next;
            script_advanced_to_miss = true;
            std::shared_ptr<const std::vector<float>> sb;
            std::vector<float> comb;
            const std::vector<float>* bias_ptr = nullptr;
            int32_t new_tok = out[smiss];
            if (script_guard.redraw_bias(script_vocab, req_bias, sb, comb, bias_ptr)) {
                if (!resample_row(smiss, nullptr, 0, bias_ptr->data(), new_tok))
                    return WindowGuardStatus::script_failed;
            }
            out[smiss] = new_tok;
            emit_a = a = smiss;
            miss = gguard->scan(out, smiss + 1, smiss, first_scan);
            first_scan = false;
            if (miss < 0) {
                script_guard.advance_token(script_vocab, new_tok);
                break;
            }
            // Grammar rejected the script-resampled pick: fall through to grammar redraw at `miss == smiss`
            // with both guards still positioned at the accepted prefix `out[e0 .. smiss - 1]`.
        }

        // Grammar rejected out[miss]: advance ScriptGuard strictly across the grammar-accepted prefix
        // `out[scan_from .. miss - 1]` so redraw bias reflects only accepted picks.
        if (sg_active && !script_advanced_to_miss) {
            for (int i = scan_from; i < miss; ++i) {
                (void) script_guard.accept_token(script_vocab, out[i]);
            }
        }

        std::shared_ptr<const std::vector<float>> g_sb;
        std::vector<float> g_comb;
        const std::vector<float>* g_bias_ptr = &req_bias;
        const bool script_bias_on = script_guard.redraw_bias(script_vocab, req_bias, g_sb, g_comb, g_bias_ptr);
        const float* redraw_bias = (script_bias_on && g_bias_ptr->size() == (size_t) n_vocab)
                                       ? g_bias_ptr->data()
                                       : nullptr;
        int32_t gtok = 0;
        const basalt::program::grammar::Redraw verdict = gguard->redraw(
            *g_bias_ptr,
            [&](const uint32_t* allow_mask, size_t n_words, int32_t& t) {
                return resample_row(miss, allow_mask, n_words, redraw_bias, t);
            },
            [&](std::vector<float>& lg) {
                lg.resize((size_t) n_vocab);
                return copy_logits(miss, lg);
            },
            gtok);
        if (verdict == basalt::program::grammar::Redraw::failed) return WindowGuardStatus::grammar_failed;
        if (verdict == basalt::program::grammar::Redraw::dead) {
            grammar_dead = true;
            emit_a = miss - 1;
            a = std::max(e0, miss - 1);
            break;
        }
        out[miss] = gtok;
        emit_a = a = miss;
        ++grammar_resamples;
        if (script_guard.on && script_vocab != nullptr && !script_vocab->empty()) {
            script_guard.advance_token(script_vocab, gtok);
        }
        if (!can_continue(miss, gtok)) break;
        a = miss + 1;
        while (a < T - 1 && window[a + 1] == out[a]) ++a;
        emit_a = a;
        scan_from = miss + 1;
        if (lacks_scores()) return WindowGuardStatus::no_scores;   // before a redraw hides a resumed row's 0
    }
    return lacks_scores() ? WindowGuardStatus::no_scores : WindowGuardStatus::ok;
}

}  // namespace basalt::program::serve
