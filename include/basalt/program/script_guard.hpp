// include/basalt/program/script_guard.hpp - prompt-aware Unicode script leakage guard for --serve.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "basalt/program/options.hpp"

namespace basalt::program {

namespace grammar {
class Vocab;
}

enum ScriptMask : uint16_t {
    kScriptCJK        = 1u << 0,  // CJK Unified Ideographs + Ext + Compat + CJK Punctuation + Fullwidth
    kScriptHangul     = 1u << 1,  // Hangul Syllables + Jamo
    kScriptKana       = 1u << 2,  // Hiragana + Katakana
    kScriptCyrillic   = 1u << 3,  // Cyrillic + Supplement
    kScriptThai       = 1u << 4,  // Thai
    kScriptArabic     = 1u << 5,  // Arabic
    kScriptHebrew     = 1u << 6,  // Hebrew
    kScriptDevanagari = 1u << 7,  // Devanagari
    kScriptGreek      = 1u << 8,  // Greek + Coptic + Extended
    kScriptLatin      = 1u << 9,  // ASCII letters, Latin-1 letters, Latin Extended-A/B
};

inline constexpr int kNumGuardedScripts = 10;
inline constexpr uint16_t kAllGuardedScripts =
    kScriptCJK | kScriptHangul | kScriptKana | kScriptCyrillic | kScriptThai | kScriptArabic |
    kScriptHebrew | kScriptDevanagari;   // kScriptGreek excluded from default auto-ban to avoid math/formula
                                         // false positives; kScriptLatin is guarded alone by ban-latin

/// Returns the ScriptMask bits present in UTF-8 `text` (including unambiguous split multi-byte prefixes).
uint16_t classify_utf8_scripts(std::string_view text);

/// Requested target script of a leading English translation directive. The turn starts after the opener.
uint16_t translation_script(const int64_t* turn, size_t n, bool has_role,
                            const std::function<std::string_view(int32_t)>& token_bytes);

/// Per-vocabulary script bitmask + bounded, thread-safe bias vector cache (shared across slots).
class ScriptVocab {
public:
    void build(const std::vector<std::string>& token_bytes, const std::vector<int32_t>& end_ids);
    void build(const grammar::Vocab& vocab);

    bool empty() const { return scripts_.empty(); }
    size_t size() const { return scripts_.size(); }

    /// Bit 0: the token carries a code fence (```), bit 1: it carries a single backtick. The ban-latin
    /// mode keeps its code-span state from these, so Latin inside code is not penalised.
    enum TokenMark : uint8_t { kMarkFence = 1u << 0, kMarkTick = 1u << 1 };

    /// Bit 0: starts with a UTF-8 continuation byte (0x80..0xBF); bit 1: ends with an incomplete UTF-8 prefix.
    enum Utf8Flag : uint8_t { kUtf8StartsCont = 1u << 0, kUtf8EndsIncomplete = 1u << 1 };

    uint8_t token_marks(int32_t id) const {
        return (id >= 0 && (size_t) id < marks_.size()) ? marks_[(size_t) id] : 0;
    }

    uint16_t token_script(int32_t id) const {
        return (id >= 0 && (size_t) id < scripts_.size()) ? scripts_[(size_t) id] : 0;
    }

    uint8_t utf8_flags(int32_t id) const {
        return (id >= 0 && (size_t) id < utf8_flags_.size()) ? utf8_flags_[(size_t) id] : 0;
    }

    std::string_view token_bytes(int32_t id) const {
        if (id < 0 || (size_t) id + 1 >= byte_offsets_.size()) return {};
        const uint32_t lo = byte_offsets_[(size_t) id];
        const uint32_t hi = byte_offsets_[(size_t) id + 1];
        return std::string_view(byte_pool_.data() + lo, hi - lo);
    }

    /// Evaluates `pending[0..pending_len) + token_bytes(id)`: writes script mask bits of the combined bytes to
    /// `script_out` and sets `broken_utf8` if `id` fails to validly continue the pending UTF-8 lead sequence.
    void eval_pending_token(const uint8_t* pending, uint8_t pending_len, int32_t id, uint16_t& script_out,
                            bool& broken_utf8) const;

    /// Advances the trailing incomplete UTF-8 buffer `pending[0..pending_len)` across `token_bytes(id)`.
    void advance_pending_utf8(uint8_t pending[4], uint8_t& pending_len, int32_t id) const;

    /// Bitwise OR of ScriptMask bits across `ids[0..n)`.
    uint16_t prompt_scripts(const int64_t* ids, size_t n) const;

    /// Cached n_vocab bias vector (-inf for hard_ban, -10.0f for soft penalty on `banned_mask`; 0.0f elsewhere).
    std::shared_ptr<const std::vector<float>> bias(uint16_t banned_mask, bool hard_ban) const;

    /// Combines `req_bias` (if non-empty) with `bias(banned_mask, hard_ban)` into `out`.
    void combined_bias(const std::vector<float>& req_bias, uint16_t banned_mask, bool hard_ban,
                       std::vector<float>& out) const;

    /// Continuation-aware bias vector for resampling a token while `pending[0..pending_len)` holds an incomplete
    /// UTF-8 lead prefix. Bans continuations that complete/narrow to `banned_mask` or break UTF-8.
    void pending_utf8_bias(const uint8_t* pending, uint8_t pending_len, const std::vector<float>& req_bias,
                           uint16_t banned_mask, bool hard_ban, std::vector<float>& out) const;

private:
    static constexpr size_t kMaxCachedBiases = 64;
    std::vector<uint16_t> scripts_;
    std::vector<uint8_t> marks_;
    std::vector<uint8_t> utf8_flags_;
    std::string byte_pool_;
    std::vector<uint32_t> byte_offsets_;
    mutable std::mutex mu_;
    mutable std::unordered_map<uint32_t, std::shared_ptr<const std::vector<float>>> bias_cache_;
};

/// Per-request script leakage state; 2-byte check per emitted token on the hot path, resample_row only on a hit.
struct ScriptGuard {
    static constexpr int kUnlockWindowTokens = 16;

    bool on = false;
    bool hard_ban = false;
    bool latin_mode = false;   ///< ban-latin: Latin inside inline code and fences is allowed
    bool fence_open = false;
    bool inline_open = false;
    uint16_t banned_mask = 0;
    int emitted_pos = 0;
    uint8_t utf8_len = 0;
    uint8_t utf8_buf[4]{};
    std::array<int, kNumGuardedScripts> last_hit_pos{};

    void begin(CommonOptions::ScriptFilter mode, const ScriptVocab* sv, const int64_t* prompt, size_t n_prompt,
               uint16_t extra_allowed = 0);

    /// Evaluates one proposed token `tok` against the guard. Returns true if `tok` is accepted (advancing code-span,
    /// pending UTF-8, unlock, and emitted_pos state). Returns false when `tok` must be resampled; in soft mode
    /// `last_hit_pos` is updated for the hit, while code-span, pending UTF-8, and emitted_pos stay at the accepted
    /// prefix state before `tok`.
    bool accept_token(const ScriptVocab* sv, int32_t tok) {
        if (!on || banned_mask == 0 || sv == nullptr || sv->empty()) return true;
        bool in_code = false;
        if (latin_mode) {
            const uint8_t mk = sv->token_marks(tok);
            if ((mk & ScriptVocab::kMarkFence) != 0) {
                fence_open = !fence_open;
                in_code = true;   // the info string after ``` is code too
            } else if ((mk & ScriptVocab::kMarkTick) != 0) {
                inline_open = !inline_open;
                in_code = true;
            } else {
                in_code = fence_open || inline_open;
            }
        }
        uint16_t orig_bits = 0;
        bool broken_pending = false;
        if (!in_code) {
            if (utf8_len == 0) {
                orig_bits = (uint16_t) (sv->token_script(tok) & banned_mask);
            } else {
                uint16_t comb_script = 0;
                sv->eval_pending_token(utf8_buf, utf8_len, tok, comb_script, broken_pending);
                orig_bits = (uint16_t) (comb_script & banned_mask);
            }
        }
        if (orig_bits != 0 || (hard_ban && utf8_len > 0 && broken_pending)) {
            const int hit_pos = emitted_pos;
            if (!hard_ban && orig_bits != 0) {
                bool unlocked_here = false;
                for (int b = 0; b < kNumGuardedScripts; ++b) {
                    const uint16_t bit = (uint16_t) (1u << b);
                    if ((orig_bits & bit) == 0) continue;
                    if (last_hit_pos[(size_t) b] >= 0 && (hit_pos - last_hit_pos[(size_t) b]) <= kUnlockWindowTokens) {
                        banned_mask &= (uint16_t) ~bit;
                        last_hit_pos[(size_t) b] = -1;
                        unlocked_here = true;
                    } else {
                        last_hit_pos[(size_t) b] = hit_pos;
                    }
                }
                if (banned_mask == 0) on = false;
                if (unlocked_here && (orig_bits & banned_mask) == 0) {
                    if (utf8_len > 0 || (sv->utf8_flags(tok) & ScriptVocab::kUtf8EndsIncomplete) != 0)
                        sv->advance_pending_utf8(utf8_buf, utf8_len, tok);
                    ++emitted_pos;
                    return true;
                }
            }
            return false;
        }
        if (utf8_len > 0 || (sv->utf8_flags(tok) & ScriptVocab::kUtf8EndsIncomplete) != 0)
            sv->advance_pending_utf8(utf8_buf, utf8_len, tok);
        ++emitted_pos;
        return true;
    }

    /// Advances accepted-token tracking (code-span markers, pending UTF-8 buffer, emitted_pos) after a token chosen
    /// by a script or grammar redraw is committed.
    void advance_token(const ScriptVocab* sv, int32_t tok) {
        if (!on || sv == nullptr || sv->empty()) return;
        if (latin_mode) {
            const uint8_t mk = sv->token_marks(tok);
            if ((mk & ScriptVocab::kMarkFence) != 0) fence_open = !fence_open;
            else if ((mk & ScriptVocab::kMarkTick) != 0) inline_open = !inline_open;
        }
        if (utf8_len > 0 || (sv->utf8_flags(tok) & ScriptVocab::kUtf8EndsIncomplete) != 0)
            sv->advance_pending_utf8(utf8_buf, utf8_len, tok);
        ++emitted_pos;
    }

    /// Builds the bias vector for redrawing the next token at the current accepted-prefix state.
    /// Sets `bias_out` to `&req_bias`, `shared_out.get()`, or `&scratch_out`, and returns true when a script-guard
    /// bias override is active (false when off/unlocked or inside a code span under `ban-latin`).
    bool redraw_bias(const ScriptVocab* sv, const std::vector<float>& req_bias,
                     std::shared_ptr<const std::vector<float>>& shared_out, std::vector<float>& scratch_out,
                     const std::vector<float>*& bias_out) const {
        if (!on || banned_mask == 0 || sv == nullptr || sv->empty() ||
            (latin_mode && (fence_open || inline_open))) {
            bias_out = &req_bias;
            return false;
        }
        if (utf8_len > 0) {
            sv->pending_utf8_bias(utf8_buf, utf8_len, req_bias, banned_mask, hard_ban, scratch_out);
            bias_out = &scratch_out;
            return true;
        }
        if (req_bias.empty()) {
            shared_out = sv->bias(banned_mask, hard_ban);
            bias_out = shared_out.get();
            return true;
        }
        sv->combined_bias(req_bias, banned_mask, hard_ban, scratch_out);
        bias_out = &scratch_out;
        return true;
    }

    /// Scans `out[first .. emit_a]` (stopping at `max_emit` or any id in `eos_ids`). If a banned script token is
    /// found at `miss`, in soft (`auto`) mode unlocks that script if the model's original pick already hit the same
    /// script within `kUnlockWindowTokens` (continuing to scan remaining tokens in the window); otherwise invokes
    /// `resample(miss, bias_vec, new_tok)`, writes `out[miss] = new_tok`, and truncates `emit_a = a = miss`.
    template<typename ResampleFn>
    bool check_window(const ScriptVocab* sv, int32_t* out, int first, int& emit_a, int& a, int max_emit,
                      const std::vector<int64_t>& eos_ids, const std::vector<float>& req_bias,
                      ResampleFn&& resample) {
        if (!on || banned_mask == 0 || sv == nullptr || sv->empty()) return true;
        const int limit = std::min(emit_a, max_emit - 1);
        int miss = -1;
        for (int i = first; i <= limit; ++i) {
            const int32_t tok = out[i];
            if (!accept_token(sv, tok)) {
                miss = i;
                break;
            }
            if (std::find(eos_ids.begin(), eos_ids.end(), (int64_t) tok) != eos_ids.end()) break;
        }
        if (miss < 0) return true;

        int32_t new_tok = out[miss];
        std::shared_ptr<const std::vector<float>> sb;
        std::vector<float> comb;
        const std::vector<float>* bias_ptr = nullptr;
        if (redraw_bias(sv, req_bias, sb, comb, bias_ptr)) {
            if (!resample(miss, *bias_ptr, new_tok)) return false;
        }
        out[miss] = new_tok;
        advance_token(sv, new_tok);
        emit_a = miss;
        a = miss;
        return true;
    }
};

}  // namespace basalt::program
