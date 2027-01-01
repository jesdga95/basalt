// src/program/serve/prompt_parts.hpp - where a prompt's read stops for a checkpoint (header-only, no GPU).
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/program/conv_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace basalt::program::serve {

/// Number of text tokens after one complete picture that may join its read. A checkpoint can land exactly at
/// the start of the next picture, or past all its rows. A cut inside either the text or the next picture declines.
inline int image_gap_tokens(int64_t first_end, int64_t next, int rows, int64_t to) {
    if (first_end < 0 || next <= first_end || rows <= 0 || next > to || (next < to && rows > to - next)) return 0;
    const int64_t gap = next - first_end;
    return gap <= std::numeric_limits<int>::max() ? (int) gap : 0;
}

/// Start of the native prompt span that reaches `before`, after every checkpoint the server already planned. A
/// partial/yieldable read or one whose media blocks are capped into groups has no stable whole-span partition here.
inline std::optional<int64_t> fixed_prefix_span_start(int64_t at, int64_t before,
                                                      const std::vector<int64_t>& stops, size_t media_blocks,
                                                      bool partial, bool yieldable) {
    if (at < 0 || before <= at || media_blocks == 0 || media_blocks > 64 || partial || yieldable)
        return std::nullopt;
    int64_t from = at;
    for (const int64_t stop : stops) {
        if (stop == before) return std::nullopt;
        if (stop > from && stop < before) from = stop;
    }
    return from;
}

/// Defer both parts only when another request can share the windows and the first stop of a fresh
/// prompt is its turn checkpoint. A root, a media checkpoint or a restored prefix stays on the admission path.
inline bool fold_turn_prefix(int64_t at, int64_t to, int64_t turn, int64_t limit, size_t slots, bool another_request) {
    return slots > 1 && another_request && at == 0 && to == turn && to > 0 && to <= limit;
}

/// Whether a part that would stop at `turn` reads on to the prompt's last token `last` with the checkpoint saved at `turn`
/// afterwards: the model's running state stays valid at `turn` up to `lag` rows past it, so the rows after it need no part
/// of their own (a short one runs the prompt path on its own).
inline bool lag_turn_checkpoint(int64_t to, int64_t turn, int64_t last, int64_t lag) {
    return to == turn && turn > 0 && turn < last && last - turn <= lag;
}

/// Save behind a completed read only while the model still holds that state. Staying on the
/// absolute chunk grid lets a shortened edit use the same prompt arithmetic as a fresh read.
inline int64_t late_edit_boundary(int64_t from, int64_t at, int64_t turn, int64_t chunk, int64_t lag) {
    if (chunk <= 0 || lag <= 0 || from < 0 || turn <= from || at < turn) return -1;
    const int64_t pos = (turn - 1) / chunk * chunk;
    return pos - from >= 8192 && at - pos <= lag ? pos : -1;
}

/// Forced rows stop exactly at the turn checkpoint, then go on up to the last prompt token.
inline int folded_prompt_rows(int64_t pos, int64_t pending, int64_t checkpoint, int width) {
    if (checkpoint > pos) pending = std::min(pending, checkpoint - pos);
    return (int) std::min<int64_t>(width, pending);
}

/// Reserve the rows the slot will actually feed. A forced read can be wider than the decode window.
template <class Slot, class Session>
int slot_window_reserve_rows(const Slot& sl, const Session& s) {
    if (sl.pend.empty()) return s.max_window();
    const int width = s.prompt_fold_rows();
    return folded_prompt_rows(sl.p, (int64_t) sl.pend.size(), sl.pend_check, width > 0 ? width : s.max_window());
}

/// Keep folded prompt-reading slots on the model's single-window plan. Split only groups that include
/// a slot flagged by `limited(i)`, in their original order, without shortening any slot's forced window.
template <class Limited>
void limit_folded_groups(std::vector<std::vector<size_t>>& groups, const std::vector<int>& rows, int cap, Limited limited) {
    for (size_t g = 0; g < groups.size(); ++g) {
        auto& group = groups[g];
        int total = 0;
        bool capped = false;
        for (size_t j = 0; j < group.size(); ++j) {
            const size_t i = group[j];
            capped = capped || limited(i);
            total += rows[i];
            if (!capped || total <= cap || j == 0) continue;
            std::vector<size_t> tail(group.begin() + j, group.end());
            group.resize(j);
            groups.insert(groups.begin() + g + 1, std::move(tail));
            break;
        }
    }
}

/// Keep a folded turn prefix on the model's single-window plan. Split only groups that include
/// such a prefix, in their original order, without shortening any slot's forced window.
template <class SlotAt>
void limit_turn_groups(std::vector<std::vector<size_t>>& groups, const std::vector<int>& rows, int cap, SlotAt slot_at) {
    limit_folded_groups(groups, rows, cap, [&](size_t i) {
        const auto& sl = slot_at(i);
        return sl.pend_check > sl.p && sl.pend_check - sl.p < (int64_t) sl.pend.size();
    });
}

/// The last complete part of a stopped prompt. The session may have advanced past it, so its running state
/// must be mounted before its tokens can become a live conversation again.
template <class Checkpoint>
const Checkpoint* stopped_prompt_checkpoint(const std::vector<Checkpoint>& checks) {
    const Checkpoint* best = nullptr;
    for (const Checkpoint& c : checks)
        if (!c.ids.empty() && (best == nullptr || c.ids.size() > best->ids.size())) best = &c;
    return best;
}

/// Where a prompt read from `resume` stops for its turn checkpoint (-1: none), the checkpoint the chat's next turn resumes
/// from: before the last `turn_token` in (resume, end) that opens the reply's own header (`reply_role`), which the next
/// turn's rendering may write differently. A template whose turn token opens no reply (`reply_role` -1: the user's turn
/// only, with no reply header in the prompt) writes the next turn's history through the prompt's last token, so
/// with `at_last_token` (a session model, which reads that token apart) the checkpoint is before it; without, before the
/// last turn token.
inline int64_t turn_boundary(const std::vector<int64_t>& ids, int64_t end, int64_t resume, int64_t turn_token,
                             int64_t reply_role, bool at_last_token) {
    int64_t at = -1;
    if (turn_token >= 0)
        for (int64_t i = end - 1; i > resume; --i)
            if (ids[(size_t) i] == turn_token) { at = i; break; }
    const bool opens_reply = at >= 0 && reply_role >= 0 && at + 1 < (int64_t) ids.size() && ids[(size_t) at + 1] == reply_role;
    if (at_last_token && !opens_reply && end - 1 > resume) at = end - 1;
    return at;
}

/// Start of the last non-reply turn immediately before `turn_at` (e.g. the last user or tool message),
/// strictly past `floor`; -1 for none.  A client that appends or strips an ephemeral tail inside that
/// message invalidates the checkpoint at `turn_at`, so keeping this point prevents falling back to root.
inline int64_t user_turn_boundary(const std::vector<int64_t>& ids, int64_t turn_at, int64_t floor,
                                  int64_t turn_token, int64_t reply_role) {
    if (turn_token < 0 || reply_role < 0 || turn_at <= floor) return -1;
    // As in root_boundary, a turn marker just after BOS opens the prompt, not a reusable history.
    for (int64_t i = turn_at - 1; i > std::max<int64_t>(floor, 1); --i)
        if (ids[(size_t) i] == turn_token) {
            if (i + 1 < (int64_t) ids.size() && ids[(size_t) i + 1] == reply_role) return -1;
            return i;
        }
    return -1;
}

/// Source for the checkpoint a prompt read saves at `to`: the declared root is kRoot; the prompt's turn end,
/// the non-reply turn before it, and the document/media boundaries are turn checkpoints; every other stop (a
/// stride inside a long part, a shared-prompt cut) is periodic.
inline basalt::core::ConversationCheckpoint::Source checkpoint_source(
    int64_t to, int64_t root_at, int64_t turn_at, int64_t user_at, int64_t document_at, int64_t media_at,
    int64_t media_prefix_at) {
    if (to == root_at) return basalt::core::ConversationCheckpoint::kRoot;
    if (to == turn_at || to == user_at || to == document_at || to == media_at || to == media_prefix_at)
        return basalt::core::ConversationCheckpoint::kTurnEnd;
    return basalt::core::ConversationCheckpoint::kPeriodic;
}

/// The chain's root of a prompt read from token 0: its first turn boundary below `below` (the end of the system prompt,
/// with the tools), when at least `min_tokens` precede it; -1 for none.  A boundary whose role is `reply_role` opens
/// the model's own reply: that is the new turn's header (a prompt with no system turn), which no other chat shares, so
/// it is no root and the read is not cut there.  `reply_role` -1: the template's turn token opens no reply.
/// A turn token that also opens the reply opens every turn, so one at 1, after a token that opens the prompt (a BOS),
/// opens the first turn and is no boundary.  A turn token that opens the user turn only ends the system prompt there.
/// `system_role` (-1: none): a boundary that opens another system turn does not end the system prompt, so a run of
/// leading system turns (Qwen4's reasoning-effort turn before the client's own system prompt) is one system prompt and
/// the root sits at the end of the last of them.
inline int64_t root_boundary(const std::vector<int64_t>& ids, int64_t below, int64_t turn_token, int64_t reply_role,
                             int64_t min_tokens, int64_t system_role = -1) {
    if (turn_token < 0 || min_tokens <= 0) return -1;
    const int64_t from = reply_role >= 0 && ids.size() > 1 && ids[1] == turn_token ? 2 : 1;
    for (int64_t i = from; i < below && i < (int64_t) ids.size(); ++i)
        if (ids[(size_t) i] == turn_token) {
            if (system_role >= 0 && i + 1 < (int64_t) ids.size() && ids[(size_t) i + 1] == system_role) continue;
            const bool reply = reply_role >= 0 && i + 1 < (int64_t) ids.size() && ids[(size_t) i + 1] == reply_role;
            return i >= min_tokens && !reply ? i : -1;
        }
    return -1;
}

/// A parked pass would count against the next conversation's space even if it fits now.
/// Keep it only in the single-session cache with room beyond the regular checkpoints.
inline bool document_pass_room(size_t pool, int64_t regular, bool ram_tier, bool disk_tier) {
    return !ram_tier && !disk_tier && pool > (size_t) regular;
}

/// Keep one completed pass near the end of a long document. Leave a substantial suffix for a late edit,
/// and skip early boundaries where most of the document would still need reading.
inline bool document_pass(int64_t pos, int64_t end) {
    return pos >= 32768 && end - pos >= 8192 && end - pos <= 49152;
}

/// A short question or labeled request on the last line of a long first user turn. Only suggest where to save fresh state.
/// Restore still compares every token of the prefix, including the token that ends the preceding line.
template <class Bytes>
int64_t document_question(const std::vector<int32_t>& ids, int64_t turn, int64_t marker, Bytes bytes, int64_t from = 0, bool creating = true) {
    constexpr int64_t prefix = 384, shortest = 4, longest = 64;
    if (marker < 0 || from < 0 || (!creating && turn > 8192) || turn < prefix + shortest || turn != (int64_t) ids.size() - 1) return -1;
    bool question = false;
    for (int64_t i = turn - 1; i >= turn - longest - 1 && i >= prefix - 1; --i) {
        const std::string_view text = bytes(ids[(size_t) i]);
        if (text.empty()) return -1;
        if (text.find('\n') != std::string_view::npos) {
            const int64_t split = i + 1;
            if (split <= from || text.back() != '\n' || turn - split < shortest) return -1;
            if (!question && creating) {
                // A label can span tokens. Include the first byte after its space.
                constexpr size_t limit = 10;  // "Request: " plus one
                std::string lead;
                for (int64_t j = split; j < turn && lead.size() < limit; ++j)
                    lead.append(std::string_view(bytes(ids[(size_t) j])).substr(0, limit - lead.size()));
                for (std::string_view label : {"Task: ", "Query: ", "Request: "})
                    if (lead.starts_with(label) && lead.find_first_not_of(" \t\r", label.size()) == label.size())
                        question = true;
            }
            if (!question) return -1;
            const auto end = ids.begin() + turn;
            const auto user = std::find(ids.begin(), end, marker);
            if (user == end || (!creating && from && user - ids.begin() != from) || split - (user - ids.begin()) < prefix) return -1;
            if (std::find(user + 1, end, marker) != end) return -1;
            return split;
        }
        question |= text.find('?') != std::string_view::npos;
    }
    return -1;
}

// A long single user message may end in a new multi-line request on each read.
// A label only proposes where to save newly computed state. It never permits a hit.
inline bool packet_label(std::string_view text) {
    // A delimited request after a long document can use the same checkpoint
    // as a heading. Only propose a split. Restore still compares the tokens.
    if (text.starts_with("<")) {
        for (std::string_view tag : {"<question>", "<query>", "<task>", "<request>", "<instructions>"})
            if (text.starts_with(tag)) return true;
        return false;
    }
    for (std::string_view h : {"### ", "## ", "# "})
        if (text.starts_with(h)) { text.remove_prefix(h.size()); break; }
    for (std::string_view word : {"Task", "Question", "Request", "Query", "Instructions"}) {
        if (!text.starts_with(word)) continue;
        const auto rest = text.substr(word.size());
        return rest.starts_with(": ") || rest.starts_with(":\n") || rest.starts_with("\n") ||
               rest.starts_with("\r\n") || rest.starts_with(":\r\n");
    }
    return false;
}

inline bool packet_size(int64_t prefix, int64_t tail) {
    return prefix >= 8192 && tail >= 4 && tail <= (prefix >= 32768 ? 2048 : 320);
}

/// A prior turn only locates the split. The checkpoint comes from reading the current prompt.
inline int64_t shared_document_root(const std::vector<int32_t>& previous, const std::vector<int32_t>& prompt,
                                    int64_t turn, int64_t minimum, int64_t origin, bool packets) {
    if (minimum <= 0 || turn <= minimum || turn > (int64_t) prompt.size()) return -1;
    const int64_t limit = std::min<int64_t>(turn, previous.size());
    if (limit <= minimum) return -1;
    const int64_t same = std::mismatch(previous.begin(), previous.begin() + limit, prompt.begin()).first - previous.begin();
    if (same < minimum || same == limit) return -1;
    if (turn - same > 128 && !(packets && packet_size(same - origin, turn - same))) return -1;
    return same;
}

/// Keep the restored system root pinned and save the repeated document in an ordinary slot.
inline int64_t repeated_document_boundary(const std::vector<int32_t>& previous, const std::vector<int32_t>& prompt,
                                          int64_t root, int64_t turn, bool packets = false) {
    if (root < 256 || turn <= root || turn - root <= 256) return -1;
    return shared_document_root(previous, prompt, turn, root + 256, root, packets);
}

// Also recognize a closed data section with an unlabeled instruction.
// Match a complete line across token boundaries, without a prompt-sized
// string. Only the checkpoint position is a hint, never the cache key.
template<class Bytes>
bool closed_section(const std::vector<int32_t>& ids, int64_t start, int64_t end, Bytes bytes) {
    char tail[24];
    size_t off = sizeof tail;
    for (int64_t j = end; j >= start && off; --j) {
        const std::string_view t = bytes(ids[(size_t) j]);
        if (t.empty()) return false;
        const size_t count = std::min(off, t.size());
        off -= count;
        t.copy(tail + off, count, t.size() - count);
        if (j == end && t.find_last_not_of("\r\n") == std::string_view::npos && t.size() > 4) return false;
    }
    std::string_view text(tail + off, sizeof tail - off);
    for (int line = 0; line < 2 && text.ends_with('\n'); ++line) {
        text.remove_suffix(1);
        if (text.ends_with('\r')) text.remove_suffix(1);
    }
    for (std::string_view mark : {"\n</document>", "\n</context>", "\n</source>", "\n</reference>", "\n</data>", "\n```"})
        if (text.ends_with(mark)) return true;
    return false;
}

// A short question and its answer instructions can occupy different lines.
// Only suggest a save point after a blank line, never a cache hit.
template<class Bytes>
bool paragraph_request(const std::vector<int32_t>& ids, int64_t end, int64_t turn, Bytes bytes) {
    if (turn - end - 1 > 96 || end < 3) return false;
    char prefix[4];
    size_t offset = sizeof prefix;
    for (int64_t i = end; i >= end - 3 && offset; --i) {
        const std::string_view piece = bytes(ids[(size_t) i]);
        if (piece.empty()) return false;
        const size_t len = std::min(offset, piece.size());
        offset -= len;
        piece.copy(prefix + offset, len, piece.size() - len);
    }
    const std::string_view before(prefix + offset, sizeof prefix - offset);
    if (!before.ends_with("\n\n") && !before.ends_with("\r\n\r\n")) return false;
    char body[512];
    size_t used = 0;
    for (int64_t i = end + 1; i < turn; ++i) {
        const std::string_view piece = bytes(ids[(size_t) i]);
        if (piece.empty() || piece.size() > sizeof body - used) return false;
        used += piece.copy(body + used, piece.size());
    }
    const std::string_view text(body, used);
    const auto line = text.find('\n');
    if (line == text.npos || line < 8 || line + 8 >= text.size() || text.find('\n', line + 1) != text.npos) return false;
    const auto last = text.substr(line + 1);
    return text.substr(0, line).find('?') != text.npos || last.starts_with("Return ") ||
           last.starts_with("Respond ") || last.starts_with("Answer ") || last.starts_with("Output ");
}

template<class Bytes>
int64_t document_packet(const std::vector<int32_t>& ids, int64_t turn, int64_t start, int64_t marker, Bytes bytes) {
    if (start < 0 || marker < 0 || turn <= start || turn - start < 2052 || turn >= (int64_t) ids.size()) return -1;
    for (int64_t i = turn - 1; i >= start + 2047 && i >= turn - 2049; --i) {
        const std::string_view piece = bytes(ids[(size_t) i]);
        if (piece.empty()) return -1;
        if (piece.back() != '\n' || !packet_size(i + 1 - start, turn - i - 1)) continue;
        std::string_view next = bytes(ids[(size_t) i + 1]);
        if (next.empty()) continue;
        bool labeled = false;
        if (std::string_view("#TQRI<").find(next.front()) != std::string_view::npos) {
            char buffer[20];
            size_t n = 0;
            for (int64_t j = i + 1; j < turn && n < sizeof buffer; ++j)
                n += std::string_view(bytes(ids[(size_t) j])).copy(buffer + n, sizeof buffer - n);
            labeled = packet_label({buffer, n});
        }
        if (!labeled && (next.front() < 'A' || next.front() > 'Z' ||
                         (!closed_section(ids, start, i, bytes) && !paragraph_request(ids, i, turn, bytes)))) continue;
        const auto first = std::find(ids.begin(), ids.begin() + turn, marker);
        if (first > ids.begin() + i - 2047 || (start && first != ids.begin() + start)) return -1;
        if (!packet_size(i + 1 - (first - ids.begin()), turn - i - 1)) return -1;
        if (std::find(first + 1, ids.begin() + turn, marker) != ids.begin() + turn) return -1;
        return i + 1;
    }
    return -1;
}

// A long new user message may end with a different request in any language.
// This position is only a proposal for the new read. Restore still compares
// every token, including the part of the last line within the prefix.
inline int64_t unsplit_prefix(const std::vector<int32_t>& ids, int64_t turn, int64_t marker,
                              bool extended = false, int64_t limit = 262144) {
    if (turn < 4096 || turn > (extended ? limit : 49152) || turn >= (int64_t) ids.size() || marker < 0) return -1;
    const auto first = std::find(ids.begin(), ids.begin() + 256, marker);
    if (first == ids.begin() + 256 || std::find(first + 1, ids.begin() + turn, marker) != ids.begin() + turn)
        return -1;
    return (turn - 128) / 16 * 16;
}

// Place a fallback inside the same final pass for edits to the last few lines.
// Allow a longer re-read when there is more to salvage. Leave room for the
// question within an 832-token restored read. Restore checks the entire prefix.
constexpr int64_t prior_document_point(int64_t pos, int64_t end, int64_t limit = 262144) {
    if (end < 4096 || end > limit || pos >= end || pos < end - 160) return -1;
    const int64_t tail = std::clamp<int64_t>(end / 48, 192, 704);
    return std::min(end - tail, pos - 96) / 32 * 32;
}

// Save a closer point for the last few lines without displacing the
// existing fallback. It leaves at least two full windows on either side.
constexpr int64_t near_document_point(int64_t earlier, int64_t line, int64_t limit = 262144) {
    if (earlier < 1024 || line <= earlier || line > limit) return -1;
    const int64_t point = (line - 64) / 32 * 32;
    return point - earlier >= 64 ? point : -1;
}

// Use a whole number of 32-row windows before the new root. This keeps
// a late edit from adding an extra window to the suffix that will be read.
constexpr int64_t renewed_document_point(int64_t from, int64_t end, int64_t hint) {
    if (end < 4096 || end > 262144 || from < 1024 || from >= end || end - from > 832 ||
        hint >= end || hint < from + (end - from <= 256 ? 64 : 96)) return -1;
    return from + (hint - from) / 32 * 32;
}

// A recent complete line can avoid replaying most of the tail. Keep a few
// tokens of context when the last line is just a short formatting hint.
template <class Bytes>
int64_t document_prefix(const std::vector<int32_t>& ids, int64_t turn, int64_t marker, const Bytes& bytes,
                        bool extended = false, int64_t limit = 262144) {
    const int64_t fallback = unsplit_prefix(ids, turn, marker, extended, limit);
    if (fallback < 0) return -1;
    // After a long document retain a final instruction as short as four
    // tokens. Even an imprecise hint must pass a full token comparison.
    for (int64_t i = turn - (extended ? 5 : 13); i >= turn - 129; --i) {
        const std::string_view word = bytes(ids[(size_t) i]);
        if (!word.empty() && word.back() == '\n') {
            const int64_t pos = i + 1;
            // Stay clear of a boundary with too few rows for convolution.
            return pos % 16 < 8 ? pos / 16 * 16 : pos;
        }
    }
    return fallback;
}

// Cover edits inside a single staged text read. A midpoint maximizes
// expected saved rows under a uniform edit position. Round down so that a
// prefix remains eligible even when an edit touches a nearby chunk boundary.
constexpr int64_t interior_document_point(int64_t end, int64_t prior, size_t held, int capacity) {
    if (end < 8192 || end > 49152 || capacity < 6 || held > (size_t) capacity - 5 ||
        prior <= 0 || prior >= end) return -1;
    const int64_t mid = end / 2048 * 1024;
    return mid + 1024 <= prior ? mid : -1;
}

// A long document may already have a separate aligned beginning. Put
// the middle of its remaining gap on a chunk boundary. Leave room for
// two later captures, the document end and the end of this turn.
constexpr int64_t final_document_point(int64_t from, int64_t end, int64_t prior, size_t held, int capacity) {
    if (from < 32768 || from % 16384 || end <= from || end > 262144 || end - from > 49152 ||
        prior >= end || prior < from + 16384 || capacity < 6 || held > (size_t) capacity - 5) return -1;
    const int64_t point = from + (prior - from + 8192) / 16384 * 8192;
    return point + 8192 <= prior ? point : -1;
}

// An unsplit first message can also save the last complete line on a
// smaller staged read. Require a real line ending, a substantial prefix
// and a single turn. The next request still compares every token.
template<class Bytes>
int64_t short_document_point(const std::vector<int32_t>& ids, int64_t turn, int64_t marker, const Bytes& bytes,
                             size_t held, int capacity) {
    if (turn < 644 || turn >= 4096 || turn >= (int64_t) ids.size() || marker < 0 ||
        capacity < 6 || held > (size_t) capacity - 2) return -1;
    const auto first = std::find(ids.begin(), ids.begin() + 256, marker);
    if (first == ids.begin() + 256 || std::find(first + 1, ids.begin() + turn, marker) != ids.begin() + turn)
        return -1;
    for (int64_t i = turn - 5; i >= 639 && i >= turn - 129; --i) {
        const std::string_view word = bytes(ids[(size_t) i]);
        if (!word.empty() && word.back() == '\n') {
            const int64_t pos = i + 1;
            return pos % 16 < 8 ? pos / 16 * 16 : pos;
        }
    }
    return -1;
}

// A deep first user message keeps its original pass boundaries. Capture only
// within the final staged pass, ahead of the ordinary root if the read splits.
// A repeated branch must still match all tokens through the selected position.
constexpr int64_t kDeepDocumentLimit = 1 << 20;
template <class Bytes>
int64_t deep_document_point(const std::vector<int32_t>& ids, int64_t turn, int64_t marker,
                            int64_t split, const Bytes& bytes) {
    if (turn <= 262144 || turn > kDeepDocumentLimit) return -1;
    if (split > 0) {
        if (unsplit_prefix(ids, turn, marker, true, kDeepDocumentLimit) < 0) return -1;
        return prior_document_point(split, turn, kDeepDocumentLimit);
    }
    return document_prefix(ids, turn, marker, bytes, true, kDeepDocumentLimit);
}

// Only the final staged pass can save a prefix. Its normal running-state
// check rejects an intermediate pass or a final tail read as windows.
// For a long extension let the usual cache eviction policy rotate an
// older leaf. Retain the spare slots rule on short reads.
constexpr bool append_checkpoint(int64_t from, int64_t turn, size_t held, int capacity) {
    if (from < 1024 || turn > kDeepDocumentLimit || turn <= from || turn - from <= 832 ||
        capacity < 6 || held > (size_t) capacity) return false;
    return turn - from > 4096 || held + 2 <= (size_t) capacity;
}

// With a spare slot retain part of the new section in case it gets
// edited. A point before the final pass is automatically ignored.
constexpr int64_t append_fallback(int64_t from, int64_t point) {
    if (point <= from || from < 1024 || point > kDeepDocumentLimit) return -1;
    const int64_t back = std::min<int64_t>((point - from) / 64, 256) * 32;
    return back >= 64 ? point - back : -1;
}

// A document hint never grants permission to reuse a prefix on its own.
template<class Bytes>
int64_t appended_document_point(const std::vector<int32_t>& ids, int64_t from, int64_t turn, int64_t marker,
                                const Bytes& bytes, size_t held, int capacity) {
    if (!append_checkpoint(from, turn, held, capacity)) return -1;
    const int64_t at = document_prefix(ids, turn, marker, bytes, true, kDeepDocumentLimit);
    if (at < from + 3 || at >= turn) return -1;
    // Full prompt chunks start at multiples of 16 relative to the
    // restored state. Leave a complete convolution history at the cut.
    return turn - from <= 4096 ? at : from + (at - from) / 16 * 16;
}

/// The exact edge of the final projected media block, using the same pad run as prefill.
template <class ImageKey, class Token>
int64_t media_end_boundary(const std::vector<ImageKey>& imgs, const std::vector<Token>& ids,
                           int64_t image_pad, int64_t video_pad) {
    if (imgs.empty()) return -1;
    int64_t end = imgs.back().start;
    if (end < 0 || end >= (int64_t) ids.size()) return -1;
    const int64_t start = end;
    while (end < (int64_t) ids.size() &&
           (ids[(size_t) end] == image_pad || (video_pad >= 0 && ids[(size_t) end] == video_pad))) ++end;
    return end > start ? end : -1;
}

/// Keep the unchanged pictures before the final media block. Image identity includes its position; a cut at
/// its start excludes that block from the checkpoint's image keys and never splits its rows.
template <class ImageKey>
int64_t media_prefix_boundary(const std::vector<ImageKey>& imgs, int64_t floor, int64_t below) {
    if (imgs.size() < 2) return -1;
    const int64_t at = imgs.back().start;
    return at > floor && at < below ? at : -1;
}

/// Where a text read of [at, end) also stops for a stride checkpoint: the deepest `most` multiples of `stride`,
/// ascending. Multiples of the position, not of the read's start, so a prompt resumed at one stops where its fresh read
/// does. None within half a stride of either end of the read or of the root at `root` (-1: none).
inline std::vector<int64_t> stride_stops(int64_t at, int64_t end, int64_t root, int64_t stride, size_t most) {
    std::vector<int64_t> out;
    if (stride <= 0 || stride > end) return out;
    const int64_t half = stride / 2 + stride % 2;
    for (int64_t p = (end - half) / stride * stride; p > 0 && p - at >= half && out.size() < most; p -= stride)
        if (root < 0 || std::max(p, root) - std::min(p, root) >= half) out.push_back(p);
    std::reverse(out.begin(), out.end());
    return out;
}

/// A long system prompt may have aligned edit points before its root. Keep these with the optional
/// strides so that the first ordinary checkpoint, pinned during turn rotation, is the whole system.
/// An edit point in the user's document has no turn marker at its synthetic root.
inline core::ConversationCheckpoint::Source part_checkpoint_source(const std::vector<int64_t>& ids, int64_t to,
                                                                  int64_t root, int64_t turn_token, bool stride, bool edit) {
    using Ck = core::ConversationCheckpoint;
    if (to == root) return Ck::kRoot;
    const bool system_edit = edit && turn_token >= 0 && to >= 0 && to < root && root < (int64_t) ids.size() &&
                             ids[(size_t) root] == turn_token;
    return stride || system_edit ? Ck::kPeriodic : Ck::kTurnEnd;
}

/// A checkpoint inside a long prompt part, beside the root and the turn ends.
template <class Checkpoint>
bool is_stride(const Checkpoint& c) {
    if constexpr (requires { c.source; Checkpoint::kPeriodic; }) return c.source == Checkpoint::kPeriodic;
    else if constexpr (requires { c.source; }) return c.source == basalt::core::ConversationCheckpoint::kPeriodic;
    else return false;
}

/// A declared system boundary remains the root even when an earlier checkpoint exists.
/// Strides (kPeriodic) are never selected as the root; untagged checkpoints keep the shortest-prefix policy.
template <class Checkpoint>
size_t checkpoint_root(const std::vector<Checkpoint>& checks) {
    size_t root = checks.size();
    bool declared = false;
    for (size_t i = 0; i < checks.size(); ++i) {
        if (is_stride(checks[i])) continue;
        bool semantic = false;
        if constexpr (requires { checks[i].source; Checkpoint::kRoot; })
            semantic = checks[i].source == Checkpoint::kRoot;
        else if constexpr (requires { checks[i].source; })
            semantic = checks[i].source == basalt::core::ConversationCheckpoint::kRoot;
        if (root == checks.size() || (semantic && !declared) ||
            (semantic == declared && (semantic ? checks[i].ids.size() > checks[root].ids.size()
                                              : checks[i].ids.size() < checks[root].ids.size()))) {
            root = i;
            declared = semantic;
        }
    }
    return root;
}

template <class Checkpoint>
size_t checkpoint_anchor(const std::vector<Checkpoint>& checks) {
    size_t anchor = checks.size();
    for (size_t i = 0; i < checks.size(); ++i)
        if (!is_stride(checks[i]) && (anchor == checks.size() || checks[i].ids.size() < checks[anchor].ids.size())) anchor = i;
    return anchor;
}

/// Moves `chain`'s strides to `to`, behind what it holds.
template <class Checkpoint>
void take_strides(std::vector<Checkpoint>& chain, std::vector<Checkpoint>& to) {
    const auto first = std::stable_partition(chain.begin(), chain.end(), [](const Checkpoint& c) { return !is_stride(c); });
    to.insert(to.end(), std::make_move_iterator(first), std::make_move_iterator(chain.end()));
    chain.erase(first, chain.end());
}

/// `from`'s checkpoints for a second holder of its conversation: the strides move there, so no more of them are held at
/// any time; the others are copied. Shortest first.
template <class Checkpoint>
std::vector<Checkpoint> share_chain(std::vector<Checkpoint>& from) {
    std::vector<Checkpoint> strides;
    take_strides(from, strides);
    std::vector<Checkpoint> out = from;
    take_strides(strides, out);
    std::stable_sort(out.begin(), out.end(), [](const Checkpoint& a, const Checkpoint& b) { return a.ids.size() < b.ids.size(); });
    return out;
}

/// A chain without its strides while this lives.
template <class Checkpoint>
struct StridesAside {
    std::vector<Checkpoint>& chain;
    std::vector<Checkpoint> strides{};
    explicit StridesAside(std::vector<Checkpoint>& c) : chain(c) { take_strides(chain, strides); }
    StridesAside(const StridesAside&) = delete;
    StridesAside& operator=(const StridesAside&) = delete;
    ~StridesAside() { put_back(); }
    size_t bytes() const {
        size_t n = 0;
        for (const Checkpoint& c : strides) n += c.bytes();
        return n;
    }
    void put_back() {
        if (strides.empty()) return;
        take_strides(strides, chain);
        std::stable_sort(chain.begin(), chain.end(), [](const Checkpoint& a, const Checkpoint& b) { return a.ids.size() < b.ids.size(); });
    }
};

/// The stride a chain drops once it holds more than conv_cache::kStrides: its shallowest; checks.size() for none.
template <class Checkpoint>
size_t chain_stride_victim(const std::vector<Checkpoint>& checks) {
    size_t held = 0, victim = checks.size();
    for (size_t i = 0; i < checks.size(); ++i)
        if (is_stride(checks[i])) {
            ++held;
            if (victim == checks.size() || checks[i].ids.size() < checks[victim].ids.size()) victim = i;
        }
    return held > basalt::program::conv_cache::kStrides ? victim : checks.size();
}

/// The stride the shared pool drops before any root or turn end: the least recently used of every chain's, as
/// {chain, index}; {chains.size(), 0} for none.
template <class Checkpoint>
std::pair<size_t, size_t> pool_stride_victim(const std::vector<std::vector<Checkpoint>*>& chains) {
    std::pair<size_t, size_t> victim{chains.size(), 0};
    for (size_t c = 0; c < chains.size(); ++c)
        for (size_t i = 0; i < chains[c]->size(); ++i) {
            const Checkpoint& k = (*chains[c])[i];
            if (is_stride(k) && (victim.first == chains.size() || k.used < (*chains[victim.first])[victim.second].used))
                victim = {c, i};
        }
    return victim;
}

/// The oldest non-root checkpoint, leaving strides, retained media boundaries and the chain's anchor (the turn end the
/// next user turn resumes from, ConversationCheckpoint::anchor) in place while turn ends rotate.  With nothing else left, the
/// oldest that is neither the root nor a stride.
template <class Checkpoint>
size_t slot_checkpoint_victim(const std::vector<Checkpoint>& checks, int64_t media_a = -1, int64_t media_b = -1) {
    const size_t root = checkpoint_root(checks);
    size_t oldest = checks.size(), any = checks.size();
    for (size_t i = 0; i < checks.size(); ++i) {
        if (i == root || is_stride(checks[i])) continue;
        if (any == checks.size() || checks[i].ids.size() < checks[any].ids.size()) any = i;
        if ((int64_t) checks[i].ids.size() != media_a && (int64_t) checks[i].ids.size() != media_b && !checks[i].anchor &&
            (oldest == checks.size() || checks[i].ids.size() < checks[oldest].ids.size())) oldest = i;
    }
    return oldest < checks.size() ? oldest : any;
}

/// The turn checkpoint at `to` becomes the chain's anchor (ConversationCheckpoint::anchor), the only one: its request did
/// not continue the conversation the chain holds token for token, so a run of exact continuations (tool calls) starts at
/// it.  A request that continues the held conversation exactly leaves the anchor where it is.
template <class Checkpoint>
void mark_turn_anchor(std::vector<Checkpoint>& checks, int64_t to) {
    for (Checkpoint& c : checks) c.anchor = (int64_t) c.ids.size() == to && c.source == Checkpoint::kTurnEnd;
}

/// The checkpoints a batch slot keeps at admission, moved out of `checks`: the conversation's shortest (the system prompt,
/// which other requests may share) and its longest ones, conv_cache::kSlotCheckpoints in all (its next turn, and the
/// turn before it, where the next turn resumes when a side request ran in between), and the anchor (one more), where
/// the next user turn resumes after tool calls whose reasoning its history drops.  Includes a checkpoint whose length
/// equals `live.size()`, which is where `in_slot` admissions leave `live` when the turn checkpoint sits at `n - 1`
/// before any decode step runs.  `out` takes them shortest first, as a chain holds them (conv_cache.hpp); the others
/// stay in `checks`, in their order. Optional media boundaries and the strides share the existing pool budget.
template <class Checkpoint, class IdsEqual>
void select_slot_checkpoints(std::vector<Checkpoint>& checks, const std::vector<int32_t>& live, IdsEqual ids_equal,
                             std::vector<Checkpoint>& out, int64_t media_a = -1, int64_t media_b = -1,
                             size_t slot_limit = basalt::program::conv_cache::kSlotCheckpoints) {
    std::vector<size_t> on, strides;   // the checkpoints on live's path, the strides apart
    for (size_t i = 0; i < checks.size(); ++i) {
        const Checkpoint& c = checks[i];
        if (!c.ids.empty() && c.ids.size() <= live.size() && ids_equal(c.ids.data(), c.ids.size(), live.data()))
            (is_stride(c) ? strides : on).push_back(i);
    }
    if (on.empty() && strides.empty()) return;
    const auto shorter = [&](size_t a, size_t b) { return checks[a].ids.size() < checks[b].ids.size(); };
    std::stable_sort(on.begin(), on.end(), shorter);
    std::stable_sort(strides.begin(), strides.end(), shorter);
    // the root and the longest ones; with an anchor past the root, one more
    const bool anchored = !on.empty() && std::any_of(on.begin() + 1, on.end(), [&](size_t i) { return checks[i].anchor; });
    const size_t most = std::max<size_t>(slot_limit, 1) + (anchored ? 1 : 0);
    std::vector<size_t> keep;
    if (!on.empty()) {
        keep.push_back(on.front());
        const size_t root = checkpoint_root(checks);
        if (std::find(on.begin(), on.end(), root) != on.end() && root != on.front()) keep.push_back(root);
        for (auto k = on.rbegin(); k != on.rend() && keep.size() < most; ++k)
            if (std::find(keep.begin(), keep.end(), *k) == keep.end()) keep.push_back(*k);
    }
    // Optional media anchors share the existing checkpoint pool; pressure may evict them as usual.
    for (const size_t i : on)
        if (((int64_t) checks[i].ids.size() == media_a || (int64_t) checks[i].ids.size() == media_b) &&
            std::find(keep.begin(), keep.end(), i) == keep.end())
            keep.push_back(i);
    // the anchor too: the next user turn resumes from it once the tool calls past it are dropped from the history
    for (const size_t i : on)
        if (checks[i].anchor && std::find(keep.begin(), keep.end(), i) == keep.end()) keep.push_back(i);
    // the deepest strides: where a long message that changes before its end resumes
    const size_t deep = std::min(strides.size(), basalt::program::conv_cache::kStrides);
    keep.insert(keep.end(), strides.end() - (std::ptrdiff_t) deep, strides.end());
    std::sort(keep.begin(), keep.end(), shorter);
    for (const size_t i : keep) out.push_back(std::move(checks[i]));
    std::sort(keep.begin(), keep.end());
    for (auto i = keep.rbegin(); i != keep.rend(); ++i)   // the later ones first: the earlier stay put
        checks.erase(checks.begin() + (std::ptrdiff_t) *i);
}

/// Another slot's start of a prompt: `slot` -1 for none; `at` the slot's checkpoint, null for its whole conversation;
/// `chain` the checkpoints it comes from (the slot's root is looked up there).
template <class Checkpoint>
struct SlotStart {
    int slot = -1;
    int64_t tokens = 0;
    const Checkpoint* at = nullptr;
    const std::vector<Checkpoint>* chain = nullptr;
};

/// (opt-in) a short turn of `--tail-role-token`'s role right before `turn_at` stays out of the checkpoint.
/// Two-token opener templates (`reply_role_token >= 0`) match `<turn_token><tail_role_token>`; single-token opener
/// templates (`reply_role_token < 0`) match `<tail_role_token>` within 64 tokens before `turn_at`.
inline int64_t tail_role_boundary(const std::vector<int64_t>& ids, int64_t turn_at, int64_t resume,
                                  int64_t turn_token, int64_t reply_role_token, int64_t tail_role_token) {
    if (turn_at <= 0 || tail_role_token < 0) return turn_at;
    const int64_t lim = std::min<int64_t>(turn_at, (int64_t) ids.size());
    const int64_t floor = std::max<int64_t>(0, resume);
    if (turn_token >= 0 && reply_role_token >= 0) {
        for (int64_t i = lim - 1; i > floor; --i) {
            if (ids[(size_t) i] == turn_token) {
                if (i + 1 < lim && ids[(size_t) i + 1] == tail_role_token) return i;
                break;
            }
        }
        return turn_at;
    }
    const int64_t min_single = std::max<int64_t>(floor + 1, lim - 64);
    for (int64_t i = lim - 1; i >= min_single; --i) {
        if (turn_token >= 0 && ids[(size_t) i] == turn_token) break;
        if (ids[(size_t) i] == tail_role_token) return i;
    }
    return turn_at;
}

/// The longest start of the prompt past `floor` tokens that a slot other than `own` holds with the request's
/// `adapter`: a checkpoint of a slot that decodes or keeps its conversation (the cells below a checkpoint never
/// change), or with `live_ends` an idle slot's whole conversation. `eligible(slot, ids, imgs)` checks the prompt match
/// and whether the source can be copied. The first eligible slot wins a tie.
template <class Slot, class Eligible>
auto slot_start(const std::vector<Slot>& slots, int own, uint64_t adapter, int64_t floor, bool live_ends, Eligible eligible) {
    using Checkpoint = typename std::decay_t<decltype(std::declval<const Slot&>().checks)>::value_type;
    SlotStart<Checkpoint> best;
    for (int b = 0; b < (int) slots.size(); ++b) {
        const Slot& sl = slots[(size_t) b];
        if (b == own || (!sl.active && !sl.cached) || sl.adapter != adapter) continue;
        if (live_ends && !sl.active && (int64_t) sl.ids.size() > std::max(floor, best.tokens) && eligible(b, sl.ids, sl.imgs))
            best = {b, (int64_t) sl.ids.size(), nullptr, &sl.checks};
        for (const Checkpoint& c : sl.checks)
            if ((int64_t) c.ids.size() > std::max(floor, best.tokens) && eligible(b, c.ids, c.imgs))
                best = {b, (int64_t) c.ids.size(), &c, &sl.checks};
    }
    return best;
}

/// Extend a selected checkpoint only through a finished text reply. Keep the normal path when the original suffix
/// might use a batched prompt kernel instead of decode windows: the two computations round differently.
/// The draft layer pairs the last committed position with the following pick, which must match too.
template <class Slot, class Eligible>
bool idle_tail(const Slot& sl, int b, int64_t checkpoint, const std::vector<int32_t>& ids, int64_t limit, Eligible eligible) {
    const int64_t end = (int64_t) sl.ids.size();
    return checkpoint > 0 && limit > 0 && (int64_t) ids.size() - 1 - checkpoint <= limit &&
           sl.cached && !sl.active && !sl.partial && !sl.swapped && !sl.stop && sl.imgs.empty() && sl.pend.empty() &&
           sl.p == end && end > checkpoint && sl.ids.size() < ids.size() && ids[sl.ids.size()] == sl.x &&
           eligible(b, sl.ids, sl.imgs);
}

/// The longest checkpoint of a chain past `floor` tokens that begins the prompt (`starts(ids, imgs)`), the first of
/// equals; null when none.
template <class Checkpoint, class Starts>
const Checkpoint* chain_start(const std::vector<Checkpoint>& checks, int64_t floor, Starts starts) {
    const Checkpoint* best = nullptr;
    for (const Checkpoint& c : checks)
        if ((int64_t) c.ids.size() > floor && starts(c.ids, c.imgs)) {
            best = &c;
            floor = (int64_t) c.ids.size();
        }
    return best;
}

/// `best`, or the longest checkpoint of `checks` past it and `floor` as slot `slot`'s, with `checks` as its chain (the
/// solo chain is slot 0's conversation, kept apart from slot 0's own chain).
template <class Checkpoint, class Eligible>
SlotStart<Checkpoint> chain_or_slot(SlotStart<Checkpoint> best, int slot, const std::vector<Checkpoint>& checks,
                                    int64_t floor, Eligible eligible) {
    const auto starts = [&](const auto& ids, const auto& imgs) { return eligible(slot, ids, imgs); };
    if (const Checkpoint* c = chain_start(checks, std::max(floor, best.tokens), starts))
        best = {slot, (int64_t) c->ids.size(), c, &checks};
    return best;
}

/// Moves an idle slot's checkpoints back into the solo chain without duplicating checkpoints already held there, and
/// keeps the chain shortest first, as conv_cache.hpp has it: the evictors pin a chain's first checkpoint as its root.
/// Appended, the slot's root would sit behind the turn ends its admission left in the chain, unpinned and with the
/// stalest stamp of all (a turn that continues the conversation never mounts it): the first to leave once the chain
/// passes --prompt-cache, and a new chat would read the whole system prompt again.
template <class Checkpoint, class IdsEqual>
void merge_slot_checkpoints(std::vector<Checkpoint>& src, std::vector<Checkpoint>& dst, IdsEqual ids_equal) {
    for (Checkpoint& c : src) {
        const bool have = std::any_of(dst.begin(), dst.end(), [&](const Checkpoint& k) {
            return k.ids.size() == c.ids.size() && k.imgs == c.imgs &&
                   ids_equal(k.ids.data(), k.ids.size(), c.ids.data());
        });
        if (!have) dst.push_back(std::move(c));
    }
    src.clear();
    std::stable_sort(dst.begin(), dst.end(),
                     [](const Checkpoint& a, const Checkpoint& b) { return a.ids.size() < b.ids.size(); });
}

/// Moves checkpoints from `src` that are valid prefixes of (`live`, `live_imgs`) into `dst`, skipping duplicates,
/// and clears `src`. Used when slot 0 is parked so middle turn checkpoints kept in the solo chain travel with the
/// parked conversation and never outlive slot 0's KV cells as stale checkpoints.
template <class Checkpoint, class ImgKey, class ImgsBelow, class IdsEqual>
void merge_prefix_checkpoints(std::vector<Checkpoint>& src, std::vector<Checkpoint>& dst,
                              const std::vector<int32_t>& live, const std::vector<ImgKey>& live_imgs,
                              ImgsBelow imgs_below, IdsEqual ids_equal) {
    for (Checkpoint& c : src) {
        if (c.ids.empty() || c.ids.size() > live.size()) continue;
        if (!ids_equal(c.ids.data(), c.ids.size(), live.data())) continue;
        if (c.imgs != imgs_below(live_imgs, (int64_t) c.ids.size())) continue;
        const bool have = std::any_of(dst.begin(), dst.end(), [&](const Checkpoint& k) {
            return k.ids.size() == c.ids.size() && k.imgs == c.imgs &&
                   ids_equal(k.ids.data(), k.ids.size(), c.ids.data());
        });
        if (!have) dst.push_back(std::move(c));
    }
    src.clear();
}

/// The root a conversation taken back from a batch slot keeps: of the slot's checkpoints, the shortest that the resumed
/// tokens (`resumed`, `resumed_imgs`) extend, other than `from` (the checkpoint the resume starts at, which the caller
/// keeps anyway; nullptr when it starts at the slot's last token).  In practice the end of the system prompt, which the
/// evictors pin (conv_cache.hpp).  Without it the chain held only the point it resumed from: the root was gone from then
/// on, and the next prompt that shared only the system prompt with the conversation - a client that rewrote its
/// history, a new chat - was read from token 0.  Returns `checks.size()` for none.
template <class Checkpoint, class ImgKey, class ImgsBelow, class IdsEqual>
size_t slot_root_checkpoint(const std::vector<Checkpoint>& checks, const Checkpoint* from,
                            const std::vector<int32_t>& resumed, const std::vector<ImgKey>& resumed_imgs,
                            ImgsBelow imgs_below, IdsEqual ids_equal) {
    size_t root = checks.size();
    const size_t declared = checkpoint_root(checks);
    for (size_t i = 0; i < checks.size(); ++i) {
        const Checkpoint& c = checks[i];
        if (&c == from || is_stride(c) || c.ids.empty() || c.ids.size() >= resumed.size()) continue;
        if (!ids_equal(c.ids.data(), c.ids.size(), resumed.data())) continue;
        if (c.imgs != imgs_below(resumed_imgs, (int64_t) c.ids.size())) continue;
        if (i == declared) return i;
        if (root == checks.size() || c.ids.size() < checks[root].ids.size()) root = i;
    }
    return root;
}

}  // namespace basalt::program::serve
