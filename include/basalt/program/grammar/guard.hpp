// include/basalt/program/grammar/guard.hpp - one request's grammar, checked against the tokens a verify window produced.
//
// vocab_from_pack builds token id -> bytes from the pack's tokenizer files. A Guard holds the request's GrammarState and,
// after each window, scans the sampled tokens in order: the first one the grammar does not allow is reported, and the
// caller hands redraw() two callbacks to draw that row again under the grammar's mask and to read its logits. The guard
// never switches itself off over a refused draw: it redraws under a fresh mask, then picks the likeliest token the
// grammar accepts, and only a state with no allowed token at all ends the request. Nothing here knows a GPU or an OS.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "basalt/platform/clock.hpp"
#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/reply_form.hpp"

namespace basalt::program::grammar {

struct PackVocab {
    std::shared_ptr<const Vocab> vocab;
    int32_t think_open = -1;          ///< the token that opens a thinking block, or -1
    int32_t think_close = -1;         ///< the token that closes it (a reply of blocks: that ends any block), or -1
    int32_t block_header = -1;        ///< a reply of blocks: the token that opens a block, else -1
    int32_t answer_open = -1;         ///< a reply of blocks: the tag of the answer block, or -1
    bool reply_opens_think = false;   ///< non-block reply: the model may emit think_open as its first token
    std::vector<int32_t> framing;     ///< the control tokens the tool form spells out
    int32_t header_end = -1;          ///< the one of them that ends a message's header (ToolForm::call_join_end), or -1
};

/// `vocab_json` is tokenizer/vocab.json ({"token text": id}, byte-level BPE spelling), `types_json` is
/// tokenizer/token_type.json (one type per id: 3 control, 4 user-defined added token, 5 unused, 6 byte). Ids from
/// 0 to n_vocab - 1; an id without an entry has no text. `end_ids` are the tokens that finish generation. The thinking
/// tokens are reply_form()'s: the default form's are added tokens, a reply of blocks' may be control tokens, and its
/// block end joins the end tokens (the answer block ends only where the grammar can).
bool decode_pack_bytes(std::string_view vocab_json, std::string_view types_json, size_t n_vocab,
                       const std::vector<int32_t>& end_ids, std::vector<std::string>& bytes_out,
                       PackVocab& markers_out, std::string& err);

bool vocab_from_pack(std::string_view vocab_json, std::string_view types_json, size_t n_vocab,
                     const std::vector<int32_t>& end_ids, PackVocab& out, std::string& err);

/// Draws the refused row again under the grammar's packed allow bitmask (`GrammarState::bitmask_words(n_vocab)` words;
/// bit `id & 31` of word `id >> 5` is 1 iff `id` is allowed) and returns the token; false on a failure.
using DrawFn = std::function<bool(const uint32_t* allow_mask, size_t n_words, int32_t& token)>;
/// Reads the refused row's logits (n_vocab floats); false on a failure.
using LogitsFn = std::function<bool(std::vector<float>& logits)>;

/// What redraw() settled on.
enum class Redraw {
    drawn,      ///< the draw under the mask was allowed
    fallback,   ///< it was refused twice: the token is the likeliest one the grammar accepts
    dead,       ///< no token is allowed (a grammar dead end, or the request's bias rules every allowed one out): end the request
    failed,     ///< a callback failed
};

class Guard {
public:
    Guard(PackVocab vocab) : pv_(std::move(vocab)) {}

    /// Starts a request. `grammar_json` is the request's "grammar" object. `prompt` ends where generation starts: an
    /// open thinking block there defers the grammar until the block is closed. False with `err` on an unusable grammar.
    /// A request whose grammar is null (tool_choice "none") leaves the guard off. With a reply of blocks and a grammar
    /// from the first answer token, the reply's thinking blocks pass (unless the request says "think": false) and the
    /// grammar holds the answer block.
    bool begin(const std::string& grammar_json, const int64_t* prompt, size_t n_prompt, std::string& err);
    bool on() const { return on_; }

    /// Feeds out[first..rows) in order and returns the first row the grammar does not allow, or -1. The state has then
    /// advanced over every row from `first` before it. Rows before `first` are not generated (a window's prompt
    /// tokens) and are skipped. Pass `count_window = false` when continuing the scan of the same window after redraw().
    int scan(const int32_t* out, int rows, int first, bool count_window = true);
    /// After a miss from scan(): draws the row again under the grammar's packed bitmask (`user_bias` may be empty; when
    /// non-empty, allowed tokens whose user_bias is -inf or NaN are ruled out). A draw that is still refused is drawn
    /// once more under a mask built without the cache, then the token is the highest logit (plus user_bias) the grammar
    /// accepts. On drawn and fallback `token` is fed to the grammar; on dead the guard turns itself off and `token` is
    /// untouched.
    Redraw redraw(const std::vector<float>& user_bias, const DrawFn& draw, const LogitsFn& logits, int32_t& token);

    /// Result of refining a window's speculative drafts against the current grammar state.
    struct DraftRefinement {
        int n = 0;            ///< resulting draft count in drafts[0..n)
        int kept = 0;         ///< surviving input drafts before any grammar-forced appends
        bool pruned = false;  ///< at least one illegal draft was dropped
        bool added = false;   ///< grammar-forced tokens were appended
    };

    /// Validates drafts[0..n_in) against a lightweight copy of the current parse state without mutating it:
    /// truncates before the first token the grammar refuses, and when `allow_append` is true (and either no draft
    /// survived or `allow_extend` is true with `max_extend_kept < 0 || kept <= max_extend_kept`) appends uniquely
    /// forced grammar tokens while total drafts < `max_k`. Set `record_stats` false when calling speculatively for
    /// row-budget sizing that may rerun for the same window.
    DraftRefinement refine_drafts(int32_t* drafts, int n_in, int max_k, bool allow_append = true,
                                  bool allow_extend = true, bool record_stats = true, int max_extend_kept = -1);

    /// Drafts to keep in the verify window after refine_drafts(). For a sampled neural draft that was pruned with
    /// nothing appended, keep the first refused draft in the window so its acceptance test and masked redraw stay
    /// unbiased; scan() still refuses it and never emits it.
    static int window_drafts(const DraftRefinement& r, int max_n, bool sampled_neural) noexcept {
        if (sampled_neural && r.pruned && !r.added) return r.kept + 1 < max_n ? r.kept + 1 : max_n;
        return r.n;
    }

    /// Tokenizes uniquely forced grammar continuations from the current state into out[0..max_k) without mutating
    /// *this; returns the number of tokens written.
    int propose_drafts(int max_k, int32_t* out) const;

    int64_t windows() const { return windows_; }
    int64_t fallbacks() const { return fallbacks_; }
    int64_t misses() const { return misses_; }
    int64_t drafts_pruned() const { return drafts_pruned_; }
    int64_t drafts_proposed() const { return drafts_proposed_; }
    double ms() const { return (double) ns_ / 1e6; }

private:
    friend struct JsonKeyAccess;
    // a reply of blocks, outside a thinking block: where it is before (and after) the answer
    enum class Phase { answer, between, opened, done };   // in the answer; a block may open; after a header; answered

    enum class Draft { none, text, open, closed };   // outside the thinking, plain thinking, in a drafted call, just after it

    // Per-object key tracker for JSON tool arguments and JSON schemas: rejects repeated keys within an object and
    // checks that post-comma / partial-key continuations still admit at least one unused key.
    struct JsonKeyState {
        enum class Mode : uint8_t { Idle, TopString, KeyWait, KeyStr, AfterKey, ValWait, ValStr, ValAtom, AfterVal };
        enum class KeyEsc : uint8_t { None, Backslash, Hex };
        struct Frame {
            uint32_t key_begin = 0;
            bool is_object = false;
        };
        std::vector<Frame> stack;
        std::vector<std::string> keys;
        std::string cur_key;
        Mode mode = Mode::Idle;
        KeyEsc key_esc = KeyEsc::None;
        bool str_esc = false;
        bool after_comma = false;
        bool surr_slash = false;
        uint8_t hex_left = 0;
        uint16_t hex_val = 0;
        uint16_t high_surr = 0;

        void reset();
        bool fast_unaffected(std::string_view bytes) const;
        bool step_bytes(std::string_view bytes, bool& need_lookahead);
        bool cur_seen_nonempty() const { return !stack.empty() && stack.back().is_object && keys.size() > stack.back().key_begin; }
    };

    // Mutable parse state of the request (small and cheap to copy for speculative lookahead, separate from mask buffer).
    struct State {
        GrammarState st;
        JsonKeyState jk;
        bool thinking = false;
        bool can_open_think = false;      // non-block reply: think_open is allowed before the answer starts
        bool blocks = false;              // this request's reply is read as blocks
        bool after_header = false;        // the last token opened a block
        bool header_starts_call = false;  // a grammar of blocks also allows tool calls opening with block_header
        Phase phase = Phase::answer;
        // hold_calls_, before a call: the text since the last framing token (the end of a long one), and whether it is a
        // message's whole body so far, still blank or a part of ToolForm::call_start
        std::string said;
        bool opens = false;
        bool header = false;       // in a message's header, which has to name its recipient (call_head) before it ends
        size_t begun = 0;          // in a header: how much of head_ stands there
        bool addressed = false;    // the reply has begun a message to somebody else than its thinking: before that it may not end
        Draft draft = Draft::none;
    };
    enum class Hold { pass, refused, started };

    // 1: fed, 0: not allowed
    bool feed(int32_t token) { return feed_state(state_, token); }
    bool feed_state(State& s, int32_t token) const;
    bool guard_call_tokens(const State& s) const;
    // A form with call_start: what a token does before the grammar's own trigger sees it, and the text it leaves behind.
    Hold hold_call(State& s, int32_t token, const std::string& b) const;
    const std::string* note_recipient(State& s, std::string_view to) const;
    void note_said(State& s, int32_t token, const std::string& b) const;
    void forbid_held(size_t n_words, const uint32_t*& bits);
    // In a header that names nobody so far: it may not end here.
    bool unnamed(const State& s) const;
    // hold_calls_: the reply may not end here, in an open header (the model announced a call and stopped there) or with nothing said
    // yet but its thinking.
    bool unsaid(const State& s) const;
    // How much of head_ a header holds once `b` follows `begun` characters of it; npos when b does not go on with it. Not even a
    // blank of its own may stand there: behind one the model went on with blanks until its token cap.
    size_t begin_header(size_t begun, std::string_view b) const;
    bool tag_after_draft(const State& s, const std::string& b) const;
    bool is_framing(int32_t token) const;
    int propose_from(State& cur, int max_add, int32_t* out) const;
    void build_first_mask();
    bool opens_block(int32_t token) const;
    bool mask_bits(const std::vector<float>& user_bias, bool use_cache, const uint32_t*& bits, size_t& n_words);
    std::string describe() const;
    bool is_end(int32_t token) const;   // a token that ends the reply (not the block end)
    bool accept_with_keys(State& s, int32_t token, const std::string& b) const;
    bool accept_header_call_with_keys(State& s, int32_t token, const std::string& b) const;
    void forbid_dup_keys(size_t n_words, const uint32_t*& bits);

    PackVocab pv_;
    State state_;
    std::vector<uint32_t> mask_bits_;
    bool on_ = false;
    bool ban_think_ = false;     // a reply of blocks that may not think, outside a grammar of blocks: no thinking block opens
    bool has_grammar_ = false;
    bool unique_keys_ = false;   // reject duplicate keys within each JSON object
    std::vector<std::string> call_names_;   // the tools a reply may call, when known
    std::vector<uint8_t> first_mask_;       // the tokens that start one of their names
    bool must_call_ = false;                // every block that opens is a call
    int32_t header_open_ = -1;              // hold_calls_: the control token a header follows (the last one of call_join)
    std::string role_;                      // hold_calls_: what a header starts with before its recipient (<start>role to=)
    std::string head_;                      // hold_calls_: what every header begins with, role_ and call_head (role to=)
    bool track_messages_ = false;   // track thought boundaries for lazy answer and call triggers
    bool hold_calls_ = false;               // the form has a call_start: a call is held from its message's start
    bool text_only_ = false;     // no grammar and no calls: every block of a reply of blocks is a text block
    bool allow_think_ = true;    // a reply of blocks may think
    bool close_string_ = false;  // the last scan() refused a call marker or EOS inside a headerless JSON tool string
    int64_t windows_ = 0, misses_ = 0, fallbacks_ = 0, drafts_pruned_ = 0, drafts_proposed_ = 0, ns_ = 0;
};

}  // namespace basalt::program::grammar
