// src/program/grammar/guard.cpp - the pack's vocabulary and the per-request window check.
#include "basalt/program/grammar/guard.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdio>

#include "basalt/program/grammar/schema.hpp"
#include "basalt/program/json_scan.hpp"
#include "basalt/log.hpp"

namespace basalt::program::grammar {

#include "guard_vocab.inc"

bool Guard::begin(const std::string& grammar_json, const int64_t* prompt, size_t n_prompt, std::string& err) {
    err.clear();
    on_ = false;
    close_string_ = false;
    windows_ = misses_ = fallbacks_ = drafts_pruned_ = drafts_proposed_ = ns_ = 0;
    state_ = {};
    RequestGrammar rg = grammar_from_request(grammar_json, err);
    if (!err.empty()) return false;
    // A reply that may not think, outside a grammar that holds the block structure: the guard only keeps the thinking
    // block from opening.
    ban_think_ = (pv_.block_header >= 0 || pv_.think_open >= 0) && !rg.think;
    call_names_ = rg.call_names;
    must_call_ = rg.must_call;
    first_mask_.clear();
    state_.after_header = n_prompt > 0 && prompt[n_prompt - 1] == pv_.block_header;
    has_grammar_ = (bool) rg.grammar;
    if (rg.grammar) state_.st = GrammarState(rg.grammar, rg.triggers);
    unique_keys_ = has_grammar_ && rg.unique_json_keys;
    hold_calls_ = has_grammar_ && !tool_form().call_start.empty() && pv_.header_end >= 0 && !call_names_.empty();
    header_open_ = -1;
    role_.clear();
    head_.clear();
    track_messages_ = hold_calls_ || (has_grammar_ && pv_.header_end >= 0 && !tool_form().think_to.empty() &&
                                     !reply_form().answer_header.empty());
    if (track_messages_) {
        size_t last = 0;
        for (int32_t t : pv_.framing)
            if (const size_t at = tool_form().call_join.rfind(pv_.vocab->bytes(t)); at != std::string::npos && at >= last) header_open_ = t, last = at;
        if (header_open_ >= 0) {   // <start>role to=: the role
            std::string_view join = tool_form().call_join;
            join.remove_prefix(last + pv_.vocab->bytes(header_open_).size());
            if (join.ends_with(tool_form().call_head)) join.remove_suffix(tool_form().call_head.size());
            role_ = trim(join);
            head_ = role_ + tool_form().call_head;
        }
        // Replay the whole current turn. A thought can follow an update that already addressed the user.
        size_t at = n_prompt;
        while (at > 0 && !is_end((int32_t) prompt[at - 1])) --at;
        for (; at < n_prompt; ++at) {
            const int32_t token = (int32_t) prompt[at];
            if (token < 0 || (size_t) token >= pv_.vocab->size()) continue;
            const bool recap = token == pv_.header_end && state_.draft != Draft::none;
            if (token == pv_.header_end && (!state_.header || trim(state_.said).starts_with(role_)))
                note_recipient(state_, state_.header ? recipient(state_.said, role_) : bare_recipient(state_.said));
            note_said(state_, token, pv_.vocab->bytes(token));
            if (recap) state_.opens = false;
        }
    }
    if (!rg.grammar) {
        if (!ban_think_) return true;
        state_.blocks = state_.thinking = false;
        text_only_ = !rg.calls && pv_.answer_open >= 0;
        state_.phase = Phase::answer;
        on_ = true;
        return true;
    }
    // A reply of blocks under a grammar from the first answer token: thinking blocks, then the answer block. A lazy
    // grammar (tool calls) finds its own start.
    state_.blocks = pv_.block_header >= 0 && !rg.triggers.lazy();
    const bool has_header_text = pv_.block_header >= 0 && (size_t) pv_.block_header < pv_.vocab->size() &&
                                 !pv_.vocab->bytes(pv_.block_header).empty();
    if (state_.blocks && has_header_text && state_.st.allows(pv_.vocab->bytes(pv_.block_header), pv_.block_header)) {
        state_.header_starts_call = true;
    } else if (!state_.blocks && state_.after_header && has_header_text) {
        state_.st.accept(pv_.vocab->bytes(pv_.block_header), pv_.block_header);
    }
    allow_think_ = rg.think;
    ban_think_ = ban_think_ && !state_.blocks;   // a grammar of blocks bans thinking through its phases
    state_.phase = state_.blocks ? Phase::between : Phase::answer;
    // generation starts inside a thinking block when the prompt's last think tag opens one (a reply of blocks: after
    // the prompt's last block marker), unless thinking is off: then the grammar holds the reply from its first token
    state_.thinking = false;
    for (size_t i = n_prompt; i-- > 0;) {
        const int64_t t = prompt[i];
        if (t == pv_.think_close) break;
        if (t == pv_.think_open) { state_.thinking = rg.think; break; }
        if (state_.blocks && t == pv_.block_header) { state_.phase = Phase::opened; break; }
        if (state_.blocks && t == pv_.answer_open) { state_.phase = Phase::answer; break; }
    }
    const bool closed_at_end = n_prompt > 0 && prompt[n_prompt - 1] == pv_.think_close;
    state_.can_open_think = !state_.blocks && !state_.thinking && allow_think_ && pv_.reply_opens_think &&
                            pv_.think_open >= 0 && !closed_at_end;
    on_ = true;
    return true;
}

bool Guard::is_end(int32_t token) const {
    const auto& ends = pv_.vocab->end_ids();
    return token != pv_.think_close && std::find(ends.begin(), ends.end(), token) != ends.end();
}

void Guard::build_first_mask() {
    if (!first_mask_.empty()) return;
    const size_t n = pv_.vocab->size();
    first_mask_.assign(n, (uint8_t) 0);
    for (size_t i = 0; i < n; ++i) {
        const std::string& b = pv_.vocab->bytes((int32_t) i);
        if (b.empty()) continue;
        for (const std::string& name : call_names_)
            if (name.compare(0, b.size(), b) == 0) { first_mask_[i] = 1; break; }
    }
}

// the first token of a block that is not a text block: the start of a tool call's name
bool Guard::opens_block(int32_t token) const {
    if (text_only_ || call_names_.empty()) return !text_only_;
    if (!first_mask_.empty())
        return token >= 0 && (size_t) token < first_mask_.size() && first_mask_[(size_t) token];
    if (token < 0 || (size_t) token >= pv_.vocab->size()) return false;
    const std::string& b = pv_.vocab->bytes(token);
    if (b.empty()) return false;
    for (const std::string& name : call_names_)
        if (name.compare(0, b.size(), b) == 0) return true;
    return false;
}

bool Guard::is_framing(int32_t token) const {
    return std::find(pv_.framing.begin(), pv_.framing.end(), token) != pv_.framing.end();
}

// JSON calls without a message header still have control tokens. Once the grammar
// starts, keep those tokens out of strings just as for calls held from a header.
bool Guard::guard_call_tokens(const State& s) const {
    return hold_calls_ || (pv_.block_header < 0 && !call_names_.empty() && tool_form().json_args &&
                           !pv_.framing.empty() && s.st.active());
}

// A thought can recap a recipient header. Only a request tool can interrupt it without a message boundary.
const std::string* Guard::note_recipient(State& s, std::string_view to) const {
    const auto& text = tool_form().text_recipients;
    const bool reserved = to == tool_form().think_to || std::find(text.begin(), text.end(), to) != text.end();
    const auto tool = reserved ? call_names_.end() : std::find(call_names_.begin(), call_names_.end(), to);
    if (s.draft != Draft::none && tool == call_names_.end()) {
        s.draft = Draft::text;
        return nullptr;
    }
    if (says(to)) s.addressed = true;
    if (!to.empty()) s.draft = to == tool_form().think_to ? Draft::text : Draft::none;
    return tool == call_names_.end() ? nullptr : &*tool;
}

Guard::Hold Guard::hold_call(State& s, int32_t token, const std::string& b) const {
    const ToolForm& form = tool_form();
    const bool framing = is_framing(token);
    if (s.st.active()) return framing && takes_text(s.st) ? Hold::refused : Hold::pass;
    if (token == pv_.header_end) {
        if (unnamed(s)) return Hold::refused;
        if (std::string_view(s.said).ends_with(form.call_start)) return Hold::refused;   // the tag broke off
        const std::string_view to = s.header ? recipient(s.said, role_) : bare_recipient(s.said);
        const auto* tool = note_recipient(s, to);
        return tool && s.st.start(form.call_head + *tool + form.call_join_end) ? Hold::started : Hold::pass;
    }
    if (s.header && (framing || begin_header(s.begun, b) == std::string::npos)) return Hold::refused;   // only its own end ends a header
    if (framing) return Hold::pass;
    if (tag_after_draft(s, b)) return Hold::refused;
    if (!s.opens) return Hold::pass;
    const std::string body = s.said + b;
    const std::string_view text = skip_blank(body);
    if (!text.starts_with(form.call_start)) return Hold::pass;
    return s.st.start(text) ? Hold::started : Hold::refused;
}

bool Guard::unnamed(const State& s) const { return !s.st.active() && s.header && recipient(s.said, role_).empty(); }

bool Guard::unsaid(const State& s) const { return hold_calls_ && !s.st.active() && (s.header || !s.addressed); }

size_t Guard::begin_header(size_t begun, std::string_view b) const {
    const size_t n = std::min(b.size(), head_.size() - begun);   // what follows is the recipient's own text
    return b.substr(0, n) == std::string_view(head_).substr(begun, n) ? begun + n : std::string::npos;
}

bool Guard::tag_after_draft(const State& s, const std::string& b) const {
    if (s.draft == Draft::closed) return skip_blank(b).starts_with('<');
    // One token can finish the draft and start the next tag (`></`).
    if (s.draft != Draft::open || b.find('>') == std::string::npos || b.find('<') == std::string::npos) return false;
    const std::string text = s.said + b;
    const size_t end = tag_end(text, s.said.size(), tool_form().call_close);
    return end != std::string::npos && skip_blank(std::string_view(text).substr(end)).starts_with('<');
}

void Guard::note_said(State& s, int32_t token, const std::string& b) const {
    if (s.st.active() || is_framing(token)) {
        s.said.clear();
        s.opens = !s.st.active() && token == pv_.header_end;
        s.header = !s.st.active() && token == header_open_ && s.draft == Draft::none;
        if (!s.opens && token != header_open_) s.draft = Draft::none;
        s.begun = 0;
        return;
    }
    if (s.header) s.begun = std::min(begin_header(s.begun, b), head_.size());
    constexpr size_t kKeep = 256;   // a header's recipient or call_start: a tool's name is at most 64 characters in the APIs
    const size_t from = s.said.size();
    s.said += b;
    if (s.draft == Draft::closed && !skip_blank(b).empty()) s.draft = Draft::text;
    if (s.draft != Draft::none && b.find('>') != std::string::npos) {
        const ToolForm& form = tool_form();
        if (s.draft == Draft::text && tag_end(s.said, from, form.trigger) != std::string::npos) s.draft = Draft::open;
        if (s.draft == Draft::open) {
            const size_t end = tag_end(s.said, from, form.call_close);
            if (end != std::string::npos)
                s.draft = skip_blank(std::string_view(s.said).substr(end)).empty() ? Draft::closed : Draft::text;
        }
    }
    if (s.opens) s.opens = s.said.size() <= kKeep && tool_form().call_start.starts_with(skip_blank(s.said));
    if (s.said.size() > 2 * kKeep) s.said.erase(0, s.said.size() - kKeep);
}

// Takes the tokens hold_call() refuses out of a mask.
void Guard::forbid_held(size_t n_words, const uint32_t*& bits) {
    const std::string& start = tool_form().call_start;
    const bool text = state_.st.active() && takes_text(state_.st);
    const bool cut = !state_.st.active() && std::string_view(state_.said).ends_with(start);
    const bool opens = !state_.st.active() && state_.opens;
    const bool nobody = unnamed(state_);
    const bool header = !state_.st.active() && state_.header;
    const bool draft = state_.draft == Draft::open || state_.draft == Draft::closed;
    const bool silent = unsaid(state_);
    if (!text && !cut && !opens && !header && !draft && !silent) return;
    if (bits != mask_bits_.data()) mask_bits_.assign(bits, bits + n_words);
    const auto forbid = [&](size_t t) { mask_bits_[t >> 5] &= ~(1u << (unsigned) (t & 31u)); };
    if (text)
        for (int32_t t : pv_.framing) forbid((size_t) t);
    if (cut || nobody) forbid((size_t) pv_.header_end);
    if (silent)
        for (int32_t t : pv_.vocab->end_ids())
            if (t >= 0 && (size_t) t < pv_.vocab->size()) forbid((size_t) t);
    if (header) {
        for (int32_t t : pv_.framing)
            if (t != pv_.header_end) forbid((size_t) t);
        for (size_t t = 0; state_.begun < head_.size() && t < pv_.vocab->size(); ++t)
            if (begin_header(state_.begun, pv_.vocab->bytes((int32_t) t)) == std::string::npos) forbid(t);
    }
    if (opens) {
        const std::string body(skip_blank(state_.said));
        for (size_t t = 0; t < pv_.vocab->size(); ++t) {
            const std::string& b = pv_.vocab->bytes((int32_t) t);
            const std::string_view more = body.empty() ? skip_blank(b) : std::string_view(b);
            if (more.size() + body.size() <= start.size() || !more.starts_with(std::string_view(start).substr(body.size()))) continue;
            GrammarState st = state_.st.clone();
            if (!st.start(body + std::string(more))) forbid(t);
        }
    }
    if (draft) {
        for (size_t t = 0; t < pv_.vocab->size(); ++t) {
            const int32_t token = (int32_t) t;
            if (tag_after_draft(state_, pv_.vocab->bytes(token)) && !is_framing(token) && !is_end(token)) forbid(t);
        }
    }
    bits = mask_bits_.data();
}

bool Guard::feed_state(State& s, int32_t token) const {
    const bool next_after = token == pv_.block_header;
    if (ban_think_) {
        if (token == pv_.think_open) return false;
        if (s.after_header && !(token == pv_.answer_open && !must_call_) && !opens_block(token)) return false;
        if (!has_grammar_) {
            s.after_header = next_after;
            return true;
        }
    }
    auto accept_ok = [&]() {
        if (ban_think_) s.after_header = next_after;
        return true;
    };
    if (s.thinking) {
        if (token == pv_.think_close) {
            s.thinking = false;
            if (s.blocks) s.phase = Phase::between;
            return accept_ok();
        }
        if (!s.blocks) return accept_ok();
        if (token == pv_.block_header) {   // the next block opened without closing this one
            s.thinking = false;
            s.phase = Phase::opened;
            return accept_ok();
        }
        return !is_end(token) ? accept_ok() : false;   // the reply does not end before its answer
    }
    if (s.blocks) {
        if (s.phase == Phase::between) {
            if (token != pv_.block_header) return false;
            s.phase = Phase::opened;
            return accept_ok();
        }
        if (s.phase == Phase::done) return is_end(token) ? accept_ok() : false;
        if (s.phase == Phase::opened) {
            if (token == pv_.think_open && allow_think_) { s.thinking = true; return accept_ok(); }
            if (token == pv_.answer_open) { s.phase = Phase::answer; return accept_ok(); }
            // else the answer's first text, or a tool call starting right after the header
        }
        if (token == pv_.block_header) return false;
        if (token == pv_.think_close) {
            if (s.st.active() && !s.st.allows_end()) return false;
            s.phase = Phase::done;   // the answer block ended
            return accept_ok();
        }
    }
    if (s.can_open_think && token == pv_.think_open) {
        s.thinking = true;
        s.can_open_think = false;
        return accept_ok();
    }
    const auto& ends = pv_.vocab->end_ids();
    if (std::find(ends.begin(), ends.end(), token) != ends.end()) {
        if (s.st.active() ? !s.st.allows_end() : unsaid(s)) return false;
        if (s.blocks && token == pv_.think_close) s.phase = Phase::done;   // the answer block ended
        return accept_ok();
    }
    if (token < 0 || (size_t) token >= pv_.vocab->size()) return !s.st.active() ? accept_ok() : false;
    const std::string& b = pv_.vocab->bytes(token);
    if (b.empty()) {
        if (s.st.active()) return false;   // a control token is not text
        // A non-text control token (such as a block content tag) breaks any partial trigger prefix in tail_.
        s.st.reset();
        return accept_ok();
    }
    const bool recap = track_messages_ && !s.st.active() && token == pv_.header_end && s.draft != Draft::none;
    if (track_messages_ && !hold_calls_ && !s.st.active() && token == pv_.header_end)
        note_recipient(s, s.header ? recipient(s.said, role_) : bare_recipient(s.said));
    if (guard_call_tokens(s)) {
        const Hold held = hold_call(s, token, b);
        if (held == Hold::refused) return false;
        if (held == Hold::started) {
            note_said(s, token, b);
            s.can_open_think = false;
            return accept_ok();
        }
    }
    if (recap) {
        // A quoted header neither starts a JSON answer nor arms the next tag as a call.
        s.st.reset();
        note_said(s, token, b);
        s.opens = false;
        return accept_ok();
    }
    const bool accepted = unique_keys_ ? accept_with_keys(s, token, b) : s.st.accept(b, token);
    if (accepted) {
        if (track_messages_) note_said(s, token, b);
        if (s.blocks) s.phase = Phase::answer;
        s.can_open_think = false;
        return accept_ok();
    }
    if (s.blocks && s.phase == Phase::opened && s.header_starts_call) {
        if (unique_keys_ ? accept_header_call_with_keys(s, token, b) : [&] {
                GrammarState cs = s.st.clone();
                if (cs.accept(pv_.vocab->bytes(pv_.block_header), pv_.block_header) && cs.accept(b, token)) {
                    s.st = std::move(cs);
                    return true;
                }
                return false;
            }()) {
            s.blocks = false;
            s.header_starts_call = false;
            s.phase = Phase::answer;
            return accept_ok();
        }
    }
    return false;
}

int Guard::propose_from(State& cur, int max_add, int32_t* out) const {
    if (!on_ || max_add <= 0 || out == nullptr || !pv_.vocab) return 0;
    int added = 0;
    while (added < max_add) {
        if (cur.thinking || cur.can_open_think) break;
        if (cur.blocks) {
            if (cur.phase == Phase::between) {
                if (pv_.block_header < 0 || !feed_state(cur, pv_.block_header)) break;
                out[added++] = pv_.block_header;
                continue;
            }
            if (cur.phase != Phase::answer) break;
        }
        if (!has_grammar_ || !cur.st.active() || cur.st.dead() || cur.st.accepting()) break;
        int32_t tok = -1;
        if (cur.st.forced_token(tok)) {
            if (!feed_state(cur, tok)) break;
            out[added++] = tok;
            continue;
        }
        const size_t max_bytes = (size_t) (max_add - added) * 32;
        const std::string forced = cur.st.forced_prefix(max_bytes);
        if (forced.empty()) break;
        size_t off = 0;
        bool progress = false;
        while (added < max_add && off < forced.size()) {
            size_t len = 0;
            const int32_t id = pv_.vocab->longest_match(std::string_view(forced).substr(off), len);
            if (id < 0 || len == 0) break;
            if (!feed_state(cur, id)) break;
            out[added++] = id;
            off += len;
            progress = true;
        }
        if (!progress || off < forced.size()) break;
    }
    return added;
}

int Guard::propose_drafts(int max_k, int32_t* out) const {
    if (!on_ || max_k <= 0 || out == nullptr || state_.thinking || state_.can_open_think) return 0;
    const bool block_hdr = state_.blocks && state_.phase == Phase::between;
    if (!block_hdr && (!has_grammar_ || !state_.st.active() || state_.st.dead() || state_.st.accepting())) return 0;
    State cur = state_;
    return propose_from(cur, max_k, out);
}

Guard::DraftRefinement Guard::refine_drafts(int32_t* drafts, int n_in, int max_k, bool allow_append,
                                            bool allow_extend, bool record_stats, int max_extend_kept) {
    if (n_in < 0) n_in = 0;
    if (max_k < 0) max_k = 0;
    DraftRefinement res{n_in, n_in, false, false};
    if (!on_ || drafts == nullptr || (n_in == 0 && max_k == 0)) return res;
    auto check_ban_only = [&]() -> int {
        bool after = state_.after_header;
        int kept = 0;
        for (; kept < n_in; ++kept) {
            const int32_t tok = drafts[kept];
            if (tok == pv_.think_open) break;
            if (after && !(tok == pv_.answer_open && !must_call_) && !opens_block(tok)) break;
            after = tok == pv_.block_header;
        }
        return kept;
    };
    // Fast paths that avoid cloning GrammarState (whose inactive trigger tail/pieces can be large):
    // 1. ban_think_-only (no grammar attached)
    if (!has_grammar_) {
        if (!ban_think_ || n_in == 0) return res;
        const int kept = check_ban_only();
        res.n = res.kept = kept;
        res.pruned = kept < n_in;
        if (record_stats && res.pruned) drafts_pruned_ += (int64_t) (n_in - kept);
        return res;
    }
    // 2. Inside a thinking block: unless a draft closes the block (or opens a new block / ends the reply), every
    //    draft passes untouched and no grammar token can be forced.
    if (state_.thinking) {
        if (n_in == 0) return res;
        bool need_full = false;
        if (ban_think_) {
            need_full = true;
        } else {
            for (int i = 0; i < n_in; ++i) {
                const int32_t tok = drafts[i];
                if (tok == pv_.think_close || (state_.blocks && (tok == pv_.block_header || is_end(tok)))) {
                    need_full = true;
                    break;
                }
            }
        }
        if (!need_full) return res;
    }
    // 3. Inactive lazy grammar: nothing can be proposed while inactive, and copying unbounded regex trigger tails
    //    on every free-text window would scale with generated length.
    if (!state_.st.active() && !state_.blocks) {
        if (n_in == 0) return res;
        if (state_.st.has_patterns() || state_.st.tail_size() > 64) {
            if (!ban_think_) return res;
            const int kept = check_ban_only();
            res.n = res.kept = kept;
            res.pruned = kept < n_in;
            if (record_stats && res.pruned) drafts_pruned_ += (int64_t) (n_in - kept);
            return res;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    State cur = state_;
    int kept = 0;
    while (kept < n_in && feed_state(cur, drafts[kept])) ++kept;
    res.kept = kept;
    res.pruned = kept < n_in;
    if (record_stats && res.pruned) drafts_pruned_ += (int64_t) (n_in - kept);
    int added = 0;
    const bool can_extend = allow_extend && (max_extend_kept < 0 || kept <= max_extend_kept);
    if (allow_append && kept < max_k && (kept == 0 || can_extend)) {
        added = propose_from(cur, max_k - kept, drafts + kept);
        if (added > 0) {
            res.added = true;
            if (record_stats) drafts_proposed_ += (int64_t) added;
        }
    }
    res.n = kept + added;
    if (record_stats)
        ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

int Guard::scan(const int32_t* out, int rows, int first, bool count_window) {
    const auto t0 = std::chrono::steady_clock::now();
    int miss = -1;
    for (int t = first; t < rows; ++t)
        if (!feed(out[t])) { miss = t; break; }
    // A control token interrupted a free-text JSON argument. Let the redraw close it if the schema allows.
    close_string_ = miss >= 0 && !hold_calls_ && guard_call_tokens(state_) &&
                    (is_framing(out[miss]) || is_end(out[miss])) && takes_text(state_.st);
    if (count_window) ++windows_;
    if (miss >= 0) ++misses_;
    ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    return miss;
}

bool Guard::mask_bits(const std::vector<float>& user_bias, bool use_cache, const uint32_t*& bits, size_t& n_words) {
    const size_t n = pv_.vocab->size();
    n_words = GrammarState::bitmask_words(n);
    auto fill_all = [&] {
        mask_bits_.assign(n_words, ~0u);
        if ((n & 31u) != 0u) mask_bits_.back() &= (1u << (unsigned) (n & 31u)) - 1u;
    };
    auto copy_st_bits = [&] {
        const uint32_t* p = state_.st.fill_bitmask_view(*pv_.vocab, mask_bits_, use_cache);
        if (p != mask_bits_.data()) mask_bits_.assign(p, p + n_words);
    };
    auto allow = [&](int32_t t) {
        if (t >= 0 && (size_t) t < n) mask_bits_[(size_t) t >> 5] |= 1u << (unsigned) ((uint32_t) t & 31u);
    };
    auto forbid = [&](int32_t t) {
        if (t >= 0 && (size_t) t < n) mask_bits_[(size_t) t >> 5] &= ~(1u << (unsigned) ((uint32_t) t & 31u));
    };

    if (!ban_think_ && !state_.blocks) {
        if (state_.can_open_think) {
            copy_st_bits();
            allow(pv_.think_open);
            bits = mask_bits_.data();
        } else {
            bits = state_.st.fill_bitmask_view(*pv_.vocab, mask_bits_, use_cache);
        }
    } else if (ban_think_) {
        if (has_grammar_) copy_st_bits();
        else fill_all();
        if (state_.after_header && (text_only_ || !call_names_.empty()) && !(has_grammar_ && state_.st.active())) {
            mask_bits_.assign(n_words, 0u);
            if (!must_call_) allow(pv_.answer_open);
            if (!text_only_) {
                build_first_mask();
                for (size_t i = 0; i < n; ++i)
                    if (first_mask_[i]) mask_bits_[i >> 5] |= 1u << (unsigned) (i & 31u);
            }
        }
        forbid(pv_.think_open);
        bits = mask_bits_.data();
    } else if (state_.blocks && state_.thinking) {
        fill_all();
        for (int32_t e : pv_.vocab->end_ids())
            if (is_end(e)) forbid(e);
        bits = mask_bits_.data();
    } else if (state_.blocks && state_.phase == Phase::between) {
        mask_bits_.assign(n_words, 0u);
        allow(pv_.block_header);
        bits = mask_bits_.data();
    } else if (state_.blocks && state_.phase == Phase::done) {
        mask_bits_.assign(n_words, 0u);
        for (int32_t e : pv_.vocab->end_ids())
            if (is_end(e)) allow(e);
        bits = mask_bits_.data();
    } else {
        copy_st_bits();
        if (state_.blocks && state_.phase == Phase::opened && state_.header_starts_call) {
            GrammarState cs = state_.st.clone();
            if (cs.accept(pv_.vocab->bytes(pv_.block_header), pv_.block_header)) {
                std::vector<uint32_t> call_scratch;
                const uint32_t* call_bits = cs.fill_bitmask_view(*pv_.vocab, call_scratch, use_cache);
                for (size_t w = 0; w < n_words; ++w) mask_bits_[w] |= call_bits[w];
            }
        }
        if (state_.blocks) {
            forbid(pv_.block_header);
            if (state_.st.allows_end()) allow(pv_.think_close);
            else forbid(pv_.think_close);
            if (state_.phase == Phase::opened) {   // the grammar's first text, or a block's tag
                allow(pv_.answer_open);
                if (allow_think_) allow(pv_.think_open);
            }
        }
        bits = mask_bits_.data();
    }

    if (guard_call_tokens(state_)) forbid_held(n_words, bits);

    if (unique_keys_ && has_grammar_ && !state_.thinking &&
        (!state_.blocks || (state_.phase != Phase::between && state_.phase != Phase::done))) {
        forbid_dup_keys(n_words, bits);
    }

    if (user_bias.size() == n) {
        for (size_t w = 0; w < n_words; ++w) {
            uint32_t m = bits[w];
            while (m) {
                const unsigned b = (unsigned) std::countr_zero(m);
                m &= m - 1u;
                const size_t id = (w << 5) | b;
                if (id < n && user_bias[id] > -INFINITY) return true;
            }
        }
        return false;
    }
    for (size_t w = 0; w < n_words; ++w) {
        if (bits[w] != 0u) return true;
    }
    return false;
}

std::string Guard::describe() const {
    char buf[160];
    std::snprintf(buf, sizeof buf, "%zu live stacks, %s, %s", state_.st.stack_elements().size(),
                  state_.st.accepting() ? "complete" : "incomplete", state_.st.dead() ? "dead end" : "open");
    return buf;
}

Redraw Guard::redraw(const std::vector<float>& user_bias, const DrawFn& draw, const LogitsFn& logits, int32_t& token) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto done = [&](Redraw r) {
        ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        return r;
    };
    const auto dead = [&] {
        basalt::log::error("basalt grammar", "no token is allowed here (%s); the reply ends", describe().c_str());
        on_ = false;
        return done(Redraw::dead);
    };
    const uint32_t* bits = nullptr;
    size_t n_words = 0;
    const bool close_string = close_string_;
    close_string_ = false;
    std::vector<int32_t> prefs;
    std::vector<uint32_t> fp_buf;
    auto cap_forced_prefix = [&](const uint32_t*& bits_ptr, std::vector<uint32_t>& buf) {
        // Before a reply may open its own thinking, the grammar's forced prefix is only one legal continuation.
        if (!has_grammar_ || state_.thinking || state_.can_open_think ||
            (state_.blocks && state_.phase != Phase::answer)) return;
        const size_t n = pv_.vocab->size();
        if (close_string) {
            // Include pieces that close the object too. Keep the original mask if bias rules out every quote.
            prefs.clear();
            for (size_t w = 0; w < n_words; ++w) {
                for (uint32_t m = bits_ptr[w]; m; m &= m - 1u) {
                    const size_t id = (w << 5) | (unsigned) std::countr_zero(m);
                    if (id < n && pv_.vocab->bytes((int32_t) id).starts_with('"')) prefs.push_back((int32_t) id);
                }
            }
        } else {
            const std::string fp = state_.st.forced_prefix(64);
            if (fp.empty()) return;
            pv_.vocab->prefix_matches(fp, prefs);
        }
        const bool has_user = user_bias.size() == n;
        buf.assign(n_words, 0u);
        bool any = false;
        for (int32_t id : prefs) {
            if (id < 0 || (size_t) id >= n) continue;
            const size_t uid = (size_t) id;
            if (((bits_ptr[uid >> 5] >> (unsigned) (uid & 31u)) & 1u) == 0u) continue;
            if (has_user && !(user_bias[uid] > -INFINITY)) continue;
            buf[uid >> 5] |= 1u << (unsigned) (uid & 31u);
            any = true;
        }
        if (any) bits_ptr = buf.data();
    };
    if (!mask_bits(user_bias, true, bits, n_words)) return dead();
    cap_forced_prefix(bits, fp_buf);
    int32_t t = 0;
    if (!draw(bits, n_words, t)) return done(Redraw::failed);
    if (feed(t)) { token = t; return done(Redraw::drawn); }
    basalt::log::warn("basalt grammar", "a masked draw was refused by the grammar (token %d, %s); drawing again", (int) t,
                      describe().c_str());
    if (!mask_bits(user_bias, false, bits, n_words)) return dead();
    cap_forced_prefix(bits, fp_buf);
    if (!draw(bits, n_words, t)) return done(Redraw::failed);
    if (feed(t)) { token = t; return done(Redraw::drawn); }
    // still refused: the likeliest token the grammar accepts, tried best first (a few, in case the mask and accept differ)
    const size_t n = pv_.vocab->size();
    std::vector<float> lg;
    if (!logits(lg) || lg.size() != n) return done(Redraw::failed);
    const bool has_user = user_bias.size() == n;
    std::vector<uint32_t> cand;
    for (size_t w = 0; w < n_words; ++w) {
        uint32_t m = bits[w];
        while (m) {
            const unsigned b = (unsigned) std::countr_zero(m);
            m &= m - 1u;
            const size_t id = (w << 5) | b;
            if (id >= n) break;
            if (has_user) lg[id] += user_bias[id];
            if (lg[id] > -INFINITY) cand.push_back((uint32_t) id);   // finite or +inf (not -inf, not nan)
        }
    }
    if (cand.empty()) {
        basalt::log::error("basalt grammar", "every allowed token has a non-finite logit (%s); the reply ends",
                           describe().c_str());
        on_ = false;
        return done(Redraw::dead);
    }
    const size_t k = std::min<size_t>(cand.size(), 8);
    std::partial_sort(cand.begin(), cand.begin() + (std::ptrdiff_t) k, cand.end(),
                      [&](uint32_t a, uint32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    for (size_t i = 0; i < k; ++i) {
        if (!feed((int32_t) cand[i])) continue;
        token = (int32_t) cand[i];
        ++fallbacks_;
        basalt::log::warn("basalt grammar", "the draw was refused again; token %d is the likeliest the grammar accepts", (int) token);
        return done(Redraw::fallback);
    }
    return dead();
}

}  // namespace basalt::program::grammar
