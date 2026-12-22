// include/basalt/spec/suffix_drafter.hpp - the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// Index: every trigram of the history (prompt + accepted output) maps to its WAYS most recent end positions in an
// open-addressing table, and so does every LONG_ORDER-gram in a second one: a common trigram's few slots
// fill with recent repeats, while the longer key still finds an old source of the text being quoted. The tables double as
// the history grows, up to 128 to 256 bytes per token of capacity (8 more per token used); appends are amortized O(1).
// A proposal checks the candidates of both, extends each match backwards up to `max_match`, and takes the longest
// (most recent on ties). Matches shorter than `min_match` propose nothing.
// A generation that quotes its input follows one source position for hundreds of tokens, so the drafter also keeps
// the position its last proposal read from and reads on from it while the history keeps reproducing it: a cursor
// hit needs no search and cannot answer with another occurrence of the same suffix. The cursor is state like
// last_match, and every rebuild of the history clears it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

namespace basalt::spec {

inline constexpr size_t kVoteHistory = 512;

/// A greedy verifier may try a repeated successor when the drafter is unsure.
/// Use only the request's consumed tokens for votes. A prefix inside the proposed
/// window supplies the query, so the first disagreement still ends the window.
inline bool repeated_successors(const int32_t* history, size_t count, int32_t* window, int width, const float* confidence) {
    if (count < 4 || width < 2) return false;
    const size_t start = count > kVoteHistory ? count - kVoteHistory : 0;
    int32_t a = history[count - 2], b = history[count - 1];
    bool changed = false;
    for (int j = 1; j < width; ++j) {
        const int32_t c = window[j - 1];
        if (confidence[j - 1] < 0.95f) {
            unsigned matches = 0;
            int32_t next = 0;
            for (size_t i = start + 3; i < count; ++i) {
                if (history[i - 1] != c || history[i - 2] != b || history[i - 3] != a) continue;
                if (matches && next != history[i]) {
                    matches = 0;
                    break;
                }
                next = history[i];
                ++matches;
            }
            if (matches >= 2 && next != window[j]) {
                window[j] = next;
                changed = true;
            }
        }
        a = b;
        b = c;
    }
    return changed;
}

/// Copy a complete continuation only if at least two earlier occurrences of
/// the triple agree on all positions. Ignore occurrences with an incomplete tail.
inline bool repeated_window(const int32_t* history, size_t count, int32_t anchor, int32_t* out, int n) {
    if (n <= 0 || count < 3 + (size_t) n) return false;
    const size_t start = count > kVoteHistory ? count - kVoteHistory : 0;
    const int32_t a = history[count - 2], b = history[count - 1];
    const int32_t* vote = nullptr;
    unsigned matches = 0;
    for (size_t i = start + 3; i <= count - (size_t) n; ++i) {
        if (history[i - 1] != anchor || history[i - 2] != b || history[i - 3] != a) continue;
        if (vote && !std::equal(vote, vote + n, history + i)) return false;
        vote = history + i;
        ++matches;
    }
    if (matches < 2) return false;
    std::copy(vote, vote + n, out);
    return true;
}

class SuffixDrafter {
public:
    static constexpr int WAYS = 8;
    static constexpr int LONG_ORDER = 8;

    /// Only extend greedy copies. A sampled continuation tends to diverge early, leaving most of
    /// a wide verification unused. Keep the regular window at a short tail or under a grammar.
    static constexpr int lookup_rows(int neural, int lookup, int64_t room, bool greedy, bool constrained) {
        if (!greedy || constrained || room <= neural) return neural;
        return room < lookup ? (int) room : lookup;
    }

    /// The proposals that let a lookup window replace a drafter's launch: the window's own room (window - 1 tokens) up
    /// to the drafter's fill cap. The cap is LONG_ORDER unless the model raises it (ModelSession::lookup_fill_cap): a
    /// model with a per-token side table fills its window's whole room, every other model asks at most LONG_ORDER's.
    int fill_tokens(int window) const { return window - 1 < fill_cap_ ? window - 1 : fill_cap_; }

    /// Whether a lookup proposal may replace this round's drafter launch: a long match behind the tail, proposals that
    /// fill the window (fill_tokens), and a policy that trusts the lookup. A request whose grammar is on never skips:
    /// the grammar may prune every lookup proposal, and the launch is what leaves the neural drafts behind them.
    bool replaces_launch(int match, int proposals, int window, bool policy_trusts, bool grammar) const {
        return window >= 2 && !grammar && policy_trusts && match >= 2 * LONG_ORDER && proposals >= fill_tokens(window);
    }

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19,
                           int fill_cap = LONG_ORDER);

    void reset();
    /// Synchronize the history to `tokens[0..n)`: extends incrementally if the current history is a prefix, else resets.
    void sync(const int32_t* tokens, size_t n);
    /// Sync then append the first pick. Returns true when a prepared index replaces a rebuild.
    bool sync_and_append(const int32_t* tokens, size_t n, int32_t pick, const SuffixDrafter* prepared);
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    /// Idempotent: repeated calls without an append() in between return the same proposals.
    int propose(int max_k, int32_t* out);
    /// Propose next tokens as if `extra[0..extra_n)` were appended to the history, without mutating the index.
    int propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out = nullptr) const;

    /// A periodic continuation from the last generated tokens. Only a proposal, every row needs verification.
    /// With prompt_numbers, one irregular numeric field may follow an unambiguous list in the prompt.
    int propose_series(size_t generated, int cap, int32_t* out, const std::function<std::string_view(int32_t)>& bytes,
                       const std::function<int32_t(std::string_view)>& piece, bool prompt_numbers = false) const;

    /// Length of the match behind the last proposal (0 if none).
    int last_match() const { return last_match_; }
    size_t size() const { return hist_.size(); }

private:
    struct Slot {
        uint64_t key = 0;             // trigram hash + 1 (0 = empty)
        uint32_t pos[WAYS] = {};      // end positions, most recent first
        uint8_t n = 0;
    };
    Slot* find_slot(std::vector<Slot>& table, uint64_t key, bool insert);
    const Slot* find_slot_ro(const std::vector<Slot>& table, uint64_t key) const;
    static void push(Slot* s, size_t end);
    uint64_t key_at(size_t end) const;
    uint64_t long_key_at(size_t end) const;
    void grow();   // both tables twice as wide, the keys in again
    bool is_prefix_of(const int32_t* tokens, size_t n) const;
    void sync_prefix(const int32_t* tokens, size_t n, bool extend);

    int min_match_, max_match_, fill_cap_;
    std::vector<int32_t> hist_;
    static constexpr uint32_t kLongBit = 1u << 31;
    std::vector<Slot> table_, long_;
    std::vector<uint32_t> dirty_;   // the slots in use (long table flagged), so a reset clears only those
    size_t mask_ = 0;
    static constexpr size_t kFirstCap = 1u << 13;   // the tables start this wide and double with the history
    size_t max_cap_ = 1;
    size_t used_[2] = {0, 0};   // the slots in use in table_ and long_
    int last_match_ = 0;
    /// Where the last proposal read from: the index in hist_ of the next expected continuation token, advanced one
    /// per accepted token by append() and re-verified backwards by every proposal. 0 means no active cursor, which
    /// is a safe sentinel: a search locks only a source min_match_ deep or deeper, and that leaves next >= min_match_.
    size_t cursor_next_ = 0;
};

}  // namespace basalt::spec
