// include/basalt/spec/suffix_drafter.hpp - the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// Index: every trigram of the history (prompt + accepted output) maps to its WAYS most recent end positions in an
// open-addressing table, and so does every LONG_ORDER-gram in a second one: a common trigram's few slots
// fill with recent repeats, while the longer key still finds an old source of the text being quoted. A slot holds the
// latest position itself; only a repeated key takes an entry in older_ for the others. The tables double as the history
// grows; appends are amortized O(1).
// A proposal checks the candidates of both, extends each match backwards up to `max_match`, and takes the longest
// (most recent on ties). Matches shorter than `min_match` propose nothing.
// A generation that quotes its input follows one source position for hundreds of tokens, so the drafter also keeps
// the position its last proposal read from and reads on from it while the history keeps reproducing it: a cursor
// hit needs no search and cannot answer with another occurrence of the same suffix. The cursor is state like
// last_match, and every rebuild of the history clears it.
// A reply that renames something leaves its source at every place the old name stands. The tokens the source has there and
// the ones the reply wrote instead are a rename: the next such place is proposed with the new name, and the cursor
// crosses it. Only a source in the prompt has renames: where a reply copies its own rows, the difference is content.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

namespace basalt::spec {

class SuffixDrafter {
public:
    static constexpr int WAYS = 8;
    static constexpr int LONG_ORDER = 8;

    /// The rows a copy may fill. A greedy, unconstrained one takes the verifier's whole width. A sampled continuation, or
    /// one under a grammar, tends to diverge earlier, leaving most of a wide verification unused: it goes as wide as
    /// `wide_cap`, the width its own copies have earned (WideCopy, draft_policy.hpp; 0: the regular window). Keep the
    /// regular window at a short tail.
    static constexpr int lookup_rows(int neural, int lookup, int64_t room, bool greedy, bool constrained, int wide_cap = 0) {
        if (room <= neural) return neural;
        if (!greedy || constrained) {
            if (wide_cap <= neural || lookup <= neural) return neural;
            if (wide_cap < lookup) lookup = wide_cap;
        }
        return room < lookup ? (int) room : lookup;
    }

    /// Whether equality-conditioned lookup adoption must be blocked for this request and draft batch.
    /// The guard is only needed when sampling with drawn drafts enabled and the draft producer either
    /// reported drawn drafts or left their origin unknown.
    static constexpr bool lookup_needs_guard(bool sampled, bool draw_drafts, bool origin_known,
                                             bool origin_drawn) noexcept {
        return sampled && draw_drafts && (!origin_known || origin_drawn);
    }

    /// Whether a lookup proposal may replace neural drafts when `allow_override` is false.
    /// Under sampling with drawn drafts, conditioning adoption on `lookup0 == draft0` changes whether row 0 uses
    /// the p/q check or a direct draw from p, biasing the marginal away from `lookup0`.
    static constexpr bool lookup_adopt_allowed(int n_draft, int32_t lookup0, int32_t draft0,
                                               bool allow_override, bool sampled) noexcept {
        if (n_draft <= 0 || allow_override) return true;
        if (sampled) return false;
        return lookup0 == draft0;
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

    /// Reordered fields from the prompt, when three completed reply rows agree on one mapping.
    /// A control token has no bytes. The encoder uses only immutable tables and local scratch.
    int propose_fields(size_t generated, int cap, int32_t* out, const std::function<std::string_view(int32_t)>& bytes,
                       const std::function<bool(std::string_view, std::vector<int32_t>&)>& encode) const;

    /// Length of the match behind the last proposal (0 if none).
    int last_match() const { return last_match_; }
    size_t size() const { return hist_.size(); }

private:
    struct Slot {
        uint64_t key = 0;             // trigram hash + 1 (0 = empty)
        uint32_t latest = 0;          // most recent end position (0 = none: the first trigram ends at 2)
        uint32_t older = 0;           // index + 1 into older_ (0 = the key was seen once)
    };
    Slot* find_slot(std::vector<Slot>& table, uint64_t key, bool insert);
    const Slot* find_slot_ro(const std::vector<Slot>& table, uint64_t key) const;
    void push(Slot* s, size_t end);
    uint64_t key_at(size_t end) const;
    uint64_t long_key_at(size_t end) const;
    void grow();   // both tables twice as wide, the keys in again
    bool is_prefix_of(const int32_t* tokens, size_t n) const;
    void clear_history(size_t next_tokens);
    void sync_prefix(const int32_t* tokens, size_t n, bool extend);

    int min_match_, max_match_, fill_cap_;
    std::vector<int32_t> hist_;
    static constexpr uint32_t kLongBit = 1u << 31;
    std::vector<Slot> table_, long_;
    struct Older {
        uint32_t pos[WAYS - 1] = {};  // the end positions before latest, most recent first (0 = none)
    };
    std::vector<Older> older_;
    std::vector<uint32_t> dirty_;   // the slots in use (long table flagged), so a reset clears only those
    size_t mask_ = 0;
    static constexpr size_t kFirstCap = 1u << 13;   // the tables start this wide and double with the history
    size_t max_cap_ = 1;
    size_t used_[2] = {0, 0};   // the slots in use in table_ and long_
    int last_match_ = 0;
    /// Where the last proposal read from, advanced by append() for every accepted token the source reproduces.
    struct Cursor {
        /// The index in hist_ of the next expected continuation token. 0 means no active cursor, which is a safe
        /// sentinel: a search locks only a source min_match_ deep or deeper, and that leaves next >= min_match_.
        size_t next = 0;
        int match = 0;               // the tokens reproduced up to here, a rename's included
        int rename = -1, written = 0;   // inside a rename: which one, and how many of its new tokens have come
    };
    Cursor cursor_;
    static constexpr int kRenames = 8, kRenameLen = 8;   // how many are kept, and the most tokens on either side of one
    struct Rename {
        int32_t from[kRenameLen] = {}, to[kRenameLen] = {};
        int n_from = 0, n_to = 0;    // n_from 0: none
    };
    struct Renames {
        Rename kept[kRenames];
        int evict = 0;               // the one a new rename replaces when none is free
        size_t prompt = 0;           // the history's tokens that are the prompt
        size_t source = 0, reply = 0;   // the last break: where the source stood (0: none open), where the reply went on
    };
    Renames renames_;
    /// The token the cursor expects; enters the rename that stands there. `at` reads the history, `end` is its size.
    template <class At> static int32_t expect(Cursor& c, const Renames& r, const At& at, size_t end);
    /// False: `token` is not the one expected. The cursor stays, inside the rename if it entered one.
    template <class At> static bool follow(Cursor& c, const Renames& r, int32_t token, const At& at, size_t end);
    template <class At> static int read(Cursor c, const Renames& r, const At& at, size_t end, int max_k, int32_t* out);
    /// One more token of the history, the one at `end`: append() on the drafter's own state, propose_after() on a copy.
    template <class At> static void advance(Cursor& c, Renames& r, const At& at, size_t end);
    /// After a break: has the reply come back to its source?
    template <class At> static void learn_rename(Cursor& c, Renames& r, const At& at, size_t end);
};

}  // namespace basalt::spec
