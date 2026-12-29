// src/program/script_guard.cpp - Unicode script classification and leakage guard for --serve.
#include "basalt/program/script_guard.hpp"

#include <cstring>
#include <limits>

#include "basalt/program/grammar/grammar.hpp"

namespace basalt::program {

namespace {

struct ScriptRange {
    uint32_t lo;
    uint32_t hi;
    uint16_t mask;
};

constexpr ScriptRange kScriptRanges[] = {
    {0x0041u, 0x005Au, kScriptLatin},       // A-Z
    {0x0061u, 0x007Au, kScriptLatin},       // a-z
    {0x00AAu, 0x00AAu, kScriptLatin},       // feminine ordinal
    {0x00BAu, 0x00BAu, kScriptLatin},       // masculine ordinal
    {0x00C0u, 0x00D6u, kScriptLatin},       // Latin-1 letters
    {0x00D8u, 0x00F6u, kScriptLatin},       // Latin-1 letters, around the multiplication sign
    {0x00F8u, 0x024Fu, kScriptLatin},       // Latin-1 remainder, Extended-A and -B
    {0x0370u, 0x03FFu, kScriptGreek},       // Greek and Coptic
    {0x1F00u, 0x1FFFu, kScriptGreek},       // Greek Extended
    {0x0400u, 0x052Fu, kScriptCyrillic},    // Cyrillic + Supplement
    {0x0590u, 0x05FFu, kScriptHebrew},      // Hebrew
    {0xFB1Du, 0xFB4Fu, kScriptHebrew},      // Hebrew Presentation Forms
    {0x0600u, 0x06FFu, kScriptArabic},      // Arabic
    {0x0750u, 0x077Fu, kScriptArabic},      // Arabic Supplement
    {0x08A0u, 0x08FFu, kScriptArabic},      // Arabic Extended-A
    {0x0900u, 0x097Fu, kScriptDevanagari},  // Devanagari
    {0xA8E0u, 0xA8FFu, kScriptDevanagari},  // Devanagari Extended
    {0x0E00u, 0x0E7Fu, kScriptThai},        // Thai
    {0x1100u, 0x11FFu, kScriptHangul},      // Hangul Jamo
    {0x3130u, 0x318Fu, kScriptHangul},      // Hangul Compatibility Jamo
    {0xA960u, 0xA97Fu, kScriptHangul},      // Hangul Jamo Extended-A
    {0xAC00u, 0xD7AFu, kScriptHangul},      // Hangul Syllables
    {0xD7B0u, 0xD7FFu, kScriptHangul},      // Hangul Jamo Extended-B
    {0x3040u, 0x30FFu, kScriptKana},        // Hiragana + Katakana
    {0x31F0u, 0x31FFu, kScriptKana},        // Katakana Phonetic Extensions
    {0xFF65u, 0xFF9Fu, kScriptKana},        // Halfwidth Katakana
    {0x3000u, 0x303Fu, kScriptCJK},         // CJK Symbols and Punctuation
    {0x3100u, 0x312Fu, kScriptCJK},         // Bopomofo
    {0x3190u, 0x31EFu, kScriptCJK},         // Kanbun + Bopomofo Extended + CJK Strokes
    {0x3400u, 0x4DBFu, kScriptCJK},         // CJK Extension A
    {0x4E00u, 0x9FFFu, kScriptCJK},         // CJK Unified Ideographs
    {0xF900u, 0xFAFFu, kScriptCJK},         // CJK Compatibility Ideographs
    {0xFF01u, 0xFF60u, kScriptCJK},         // Fullwidth ASCII / Punctuation
    {0xFF61u, 0xFF64u, kScriptCJK},         // Halfwidth CJK Punctuation
    {0x20000u, 0x2EBEFu, kScriptCJK},       // CJK Extensions B-F
};

constexpr float kAutoPenalty = -10.0f;

inline bool is_utf8_cont(uint8_t b) { return (b & 0xC0u) == 0x80u; }

inline int utf8_lead_len(uint8_t lead) {
    if (lead < 0x80u) return 1;
    if (lead >= 0xC2u && lead <= 0xDFu) return 2;
    if (lead >= 0xE0u && lead <= 0xEFu) return 3;
    if (lead >= 0xF0u && lead <= 0xF4u) return 4;
    return 0;
}

// RFC 3629 second-byte validity for 3- and 4-byte UTF-8 sequences.
inline bool valid_utf8_second(uint8_t lead, uint8_t b1) {
    if (!is_utf8_cont(b1)) return false;
    if (lead == 0xE0u) return b1 >= 0xA0u;
    if (lead == 0xEDu) return b1 <= 0x9Fu;
    if (lead == 0xF0u) return b1 >= 0x90u;
    if (lead == 0xF4u) return b1 <= 0x8Fu;
    return true;
}

// A split prefix is decisive only if every possible completion lies in one script range.
uint16_t classify_codepoint(uint32_t prefix, int missing = 0) {
    const int shift = 6 * missing;
    const uint32_t lo = prefix << shift;
    const uint32_t hi = lo | ((1u << shift) - 1u);
    for (const ScriptRange& r : kScriptRanges) {
        if (lo >= r.lo && hi <= r.hi) return r.mask;
    }
    return 0;
}

uint8_t extract_trailing_incomplete_utf8(std::string_view text, uint8_t out[4]) {
    if (text.empty()) return 0;
    const size_t n = text.size();
    const uint8_t last = (uint8_t) text[n - 1];
    if (last < 0x80u) return 0;
    // Walk back at most 3 bytes to locate the lead byte of a trailing sequence.
    size_t pos = n - 1;
    size_t steps = 0;
    while (pos > 0 && is_utf8_cont((uint8_t) text[pos]) && steps < 3) {
        --pos;
        ++steps;
    }
    const uint8_t lead = (uint8_t) text[pos];
    const int need = utf8_lead_len(lead);
    const size_t have = n - pos;
    if (need <= 1 || have >= (size_t) need) return 0;
    if (have >= 2 && !valid_utf8_second(lead, (uint8_t) text[pos + 1])) return 0;
    for (size_t k = 2; k < have; ++k) {
        if (!is_utf8_cont((uint8_t) text[pos + k])) return 0;
    }
    for (size_t k = 0; k < have; ++k) out[k] = (uint8_t) text[pos + k];
    return (uint8_t) have;
}

// Checks whether `cont` starts by validly continuing `pending[0..pending_len)`.
bool continues_pending_utf8(const uint8_t* pending, uint8_t pending_len, std::string_view cont) {
    if (pending_len == 0) return true;
    if (cont.empty()) return false;
    const uint8_t lead = pending[0];
    const int need = utf8_lead_len(lead);
    if (need <= 1 || pending_len >= (uint8_t) need) return false;
    const int rem = need - (int) pending_len;
    const size_t check = std::min<size_t>((size_t) rem, cont.size());
    for (size_t k = 0; k < check; ++k) {
        const uint8_t b = (uint8_t) cont[k];
        if (pending_len + (uint8_t) k == 1u) {
            if (!valid_utf8_second(lead, b)) return false;
        } else if (!is_utf8_cont(b)) {
            return false;
        }
    }
    return true;
}

void mark_token(const std::string& b, uint8_t& mark, uint8_t& uflag) {
    if (b.find("```") != std::string::npos) mark |= ScriptVocab::kMarkFence;
    else if (b.find('`') != std::string::npos) mark |= ScriptVocab::kMarkTick;
    if (!b.empty()) {
        if (is_utf8_cont((uint8_t) b[0])) uflag |= ScriptVocab::kUtf8StartsCont;
        uint8_t tmp[4]{};
        if (extract_trailing_incomplete_utf8(b, tmp) > 0) uflag |= ScriptVocab::kUtf8EndsIncomplete;
    }
}

// Recognise one complete instruction. A language mentioned as the source, in a quote, or in
// ordinary prose is not evidence that its script should be allowed throughout the answer.
uint16_t target_script(std::string_view line) {
    auto next = [&] {
        const size_t end = line.find(' ');
        const auto word = line.substr(0, end);
        line.remove_prefix(end == std::string_view::npos ? line.size() : end + 1);
        return word;
    };
    auto word = next();
    if (word == "please") word = next();
    if (word != "translate") return 0;
    word = next();
    if (word == "the" || word == "this") word = next();
    if (word == "following") word = next();
    if (word == "english") word = next();
    if (word == "text" || word == "sentence" || word == "phrase" || word == "word") word = next();
    if (word != "into" && word != "to") return 0;
    word = next();
    if (word == "natural" || word == "polite" || word == "formal" || word == "informal") word = next();
    if (!line.empty()) return 0;
    if (word == "japanese") return kScriptKana;  // begin also allows Kanji for Kana
    if (word == "chinese") return kScriptCJK;
    if (word == "korean") return kScriptHangul;
    if (word == "russian") return kScriptCyrillic;
    if (word == "thai") return kScriptThai;
    if (word == "arabic") return kScriptArabic;
    if (word == "hebrew") return kScriptHebrew;
    if (word == "hindi") return kScriptDevanagari;
    return 0;
}

// Recognise one complete instruction. A language mentioned as the source, in a quote, or in
// ordinary prose is not evidence that its script should be allowed throughout the answer.
uint16_t target_script(std::string_view line) {
    auto next = [&] {
        const size_t end = line.find(' ');
        const auto word = line.substr(0, end);
        line.remove_prefix(end == std::string_view::npos ? line.size() : end + 1);
        return word;
    };
    auto word = next();
    if (word == "please") word = next();
    if (word != "translate") return 0;
    word = next();
    if (word == "the" || word == "this") word = next();
    if (word == "following") word = next();
    if (word == "english") word = next();
    if (word == "text" || word == "sentence" || word == "phrase" || word == "word") word = next();
    if (word != "into" && word != "to") return 0;
    word = next();
    if (word == "natural" || word == "polite" || word == "formal" || word == "informal") word = next();
    if (!line.empty()) return 0;
    if (word == "japanese") return kScriptKana;  // begin also allows Kanji for Kana
    if (word == "chinese") return kScriptCJK;
    if (word == "korean") return kScriptHangul;
    if (word == "russian") return kScriptCyrillic;
    if (word == "thai") return kScriptThai;
    if (word == "arabic") return kScriptArabic;
    if (word == "hebrew") return kScriptHebrew;
    if (word == "hindi") return kScriptDevanagari;
    return 0;
}

}  // namespace

uint16_t translation_script(const int64_t* turn, size_t n, bool has_role,
                            const std::function<std::string_view(int32_t)>& token_bytes) {
    // Tokens need not line up with words. Never cross a control token or infer a target from a cut-off prefix.
    char line[128];
    size_t len = 0, seen = 0;
    char boundary = 0;
    if (has_role && (n == 0 || token_bytes((int32_t) turn[0]) != "user")) return 0;
    for (size_t i = has_role ? 1 : 0; i < n; ++i) {
        const auto part = token_bytes((int32_t) turn[i]);
        if (part.empty()) break;
        for (char c : part) {
            if (++seen > sizeof(line)) return 0;
            if (c == '\t' || c == '\r') c = ' ';
            if (boundary == '.') return c == ' ' || c == '\n' ? target_script({line, len}) : 0;
            if (boundary == '(') return (unsigned char) c >= 0x80 ? target_script({line, len}) : 0;
            if (c == '\n' && !len) continue;
            if (c == ':' || c == '!' || c == '\n') return target_script({line, len});
            if (c == '.' || (c == '(' && len && line[len - 1] == ' ')) {
                boundary = c;
                continue;
            }
            if (c == ' ' && (!len || line[len - 1] == ' ')) continue;
            if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
            if (!len && c != 'p' && c != 't') return 0;
            if (c != ' ' && (c < 'a' || c > 'z')) return 0;
            line[len++] = c;
        }
    }
    return boundary == '(' ? 0 : target_script({line, len});
}

uint16_t classify_utf8_scripts(std::string_view text) {
    uint16_t mask = 0;
    const size_t n = text.size();
    for (size_t i = 0; i < n;) {
        const uint8_t lead = (uint8_t) text[i];
        if (lead < 0x80u) {
            mask |= classify_codepoint(lead);
            ++i;
            continue;
        }
        const int need = utf8_lead_len(lead);
        if (need <= 1) {
            ++i;
            continue;
        }
        int have = 1;
        while (have < need && (i + (size_t) have) < n) {
            const uint8_t b = (uint8_t) text[i + (size_t) have];
            if (have == 1 ? !valid_utf8_second(lead, b) : !is_utf8_cont(b)) break;
            ++have;
        }
        if (have == need || i + (size_t) have == n) {
            uint32_t cp = (need == 2) ? (lead & 0x1Fu) : (need == 3) ? (lead & 0x0Fu) : (lead & 0x07u);
            for (int k = 1; k < have; ++k) cp = (cp << 6) | ((uint8_t) text[i + (size_t) k] & 0x3Fu);
            mask |= classify_codepoint(cp, need - have);
        }
        i += (size_t) have;
    }
    return mask;
}

void ScriptVocab::build(const std::vector<std::string>& token_bytes, const std::vector<int32_t>& end_ids) {
    const size_t n = token_bytes.size();
    scripts_.assign(n, 0);
    marks_.assign(n, 0);
    utf8_flags_.assign(n, 0);
    std::vector<uint8_t> is_end(n, 0);
    for (int32_t e : end_ids) {
        if (e >= 0 && (size_t) e < n) is_end[(size_t) e] = 1;
    }
    size_t total_bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!is_end[i]) total_bytes += token_bytes[i].size();
    }
    byte_pool_.clear();
    byte_pool_.reserve(total_bytes);
    byte_offsets_.resize(n + 1);
    for (size_t i = 0; i < n; ++i) {
        byte_offsets_[i] = (uint32_t) byte_pool_.size();
        if (is_end[i]) continue;
        const std::string& b = token_bytes[i];
        if (!b.empty()) {
            scripts_[i] = classify_utf8_scripts(b);
            byte_pool_.append(b);
        }
        mark_token(b, marks_[i], utf8_flags_[i]);
    }
    byte_offsets_[n] = (uint32_t) byte_pool_.size();
}

void ScriptVocab::build(const grammar::Vocab& vocab) {
    const size_t n = vocab.size();
    scripts_.assign(n, 0);
    marks_.assign(n, 0);
    utf8_flags_.assign(n, 0);
    std::vector<uint8_t> is_end(n, 0);
    for (int32_t e : vocab.end_ids()) {
        if (e >= 0 && (size_t) e < n) is_end[(size_t) e] = 1;
    }
    size_t total_bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!is_end[i]) total_bytes += vocab.bytes((int32_t) i).size();
    }
    byte_pool_.clear();
    byte_pool_.reserve(total_bytes);
    byte_offsets_.resize(n + 1);
    for (size_t i = 0; i < n; ++i) {
        byte_offsets_[i] = (uint32_t) byte_pool_.size();
        if (is_end[i]) continue;
        const std::string& b = vocab.bytes((int32_t) i);
        if (!b.empty()) {
            scripts_[i] = classify_utf8_scripts(b);
            byte_pool_.append(b);
        }
        mark_token(b, marks_[i], utf8_flags_[i]);
    }
    byte_offsets_[n] = (uint32_t) byte_pool_.size();
}

void ScriptVocab::eval_pending_token(const uint8_t* pending, uint8_t pending_len, int32_t id, uint16_t& script_out,
                                     bool& broken_utf8) const {
    const std::string_view tb = token_bytes(id);
    if (pending_len == 0) {
        script_out = token_script(id);
        broken_utf8 = false;
        return;
    }
    broken_utf8 = !continues_pending_utf8(pending, pending_len, tb);
    if (tb.empty()) {
        script_out = 0;
        return;
    }
    if (tb.size() <= 60) {
        char buf[64];
        std::memcpy(buf, pending, pending_len);
        std::memcpy(buf + pending_len, tb.data(), tb.size());
        script_out = classify_utf8_scripts(std::string_view(buf, (size_t) pending_len + tb.size()));
    } else {
        std::string tmp;
        tmp.reserve((size_t) pending_len + tb.size());
        tmp.append((const char*) pending, pending_len);
        tmp.append(tb.data(), tb.size());
        script_out = classify_utf8_scripts(tmp);
    }
}

void ScriptVocab::advance_pending_utf8(uint8_t pending[4], uint8_t& pending_len, int32_t id) const {
    const std::string_view tb = token_bytes(id);
    if (tb.empty()) {
        pending_len = 0;
        return;
    }
    if (pending_len == 0) {
        pending_len = extract_trailing_incomplete_utf8(tb, pending);
        return;
    }
    if (tb.size() <= 60) {
        char buf[64];
        std::memcpy(buf, pending, pending_len);
        std::memcpy(buf + pending_len, tb.data(), tb.size());
        pending_len = extract_trailing_incomplete_utf8(std::string_view(buf, (size_t) pending_len + tb.size()), pending);
    } else {
        std::string tmp;
        tmp.reserve((size_t) pending_len + tb.size());
        tmp.append((const char*) pending, pending_len);
        tmp.append(tb.data(), tb.size());
        pending_len = extract_trailing_incomplete_utf8(tmp, pending);
    }
}

uint16_t ScriptVocab::prompt_scripts(const int64_t* ids, size_t n) const {
    if (ids == nullptr || scripts_.empty()) return 0;
    uint16_t mask = 0;
    uint8_t pending[4]{};
    uint8_t len = 0;
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || (size_t) ids[i] >= scripts_.size()) {
            len = 0;
            continue;
        }
        const int32_t id = (int32_t) ids[i];
        if (len == 0) {
            mask |= scripts_[(size_t) id];
            if ((utf8_flags_[(size_t) id] & kUtf8EndsIncomplete) == 0) continue;
        } else {
            uint16_t bits = 0;
            bool broken = false;
            eval_pending_token(pending, len, id, bits, broken);
            mask |= bits;
        }
        advance_pending_utf8(pending, len, id);
    }
    return mask;
}

std::shared_ptr<const std::vector<float>> ScriptVocab::bias(uint16_t banned_mask, bool hard_ban) const {
    const uint32_t key = (uint32_t) banned_mask | (hard_ban ? 0x10000u : 0u);
    std::lock_guard<std::mutex> lock(mu_);
    auto it = bias_cache_.find(key);
    if (it != bias_cache_.end()) return it->second;
    if (bias_cache_.size() >= kMaxCachedBiases) bias_cache_.clear();
    auto dst = std::make_shared<std::vector<float>>(scripts_.size(), 0.0f);
    const float val = hard_ban ? -std::numeric_limits<float>::infinity() : kAutoPenalty;
    for (size_t i = 0; i < scripts_.size(); ++i) {
        if ((scripts_[i] & banned_mask) != 0) (*dst)[i] = val;
    }
    bias_cache_.emplace(key, dst);
    return dst;
}

void ScriptVocab::combined_bias(const std::vector<float>& req_bias, uint16_t banned_mask, bool hard_ban,
                                std::vector<float>& out) const {
    const auto sb = bias(banned_mask, hard_ban);
    out = req_bias;
    if (out.size() < sb->size()) out.resize(sb->size(), 0.0f);
    for (size_t i = 0; i < sb->size(); ++i) {
        if ((*sb)[i] != 0.0f) out[i] += (*sb)[i];
    }
}

void ScriptVocab::pending_utf8_bias(const uint8_t* pending, uint8_t pending_len, const std::vector<float>& req_bias,
                                    uint16_t banned_mask, bool hard_ban, std::vector<float>& out) const {
    if (pending_len == 0) {
        combined_bias(req_bias, banned_mask, hard_ban, out);
        return;
    }
    const size_t n = scripts_.size();
    out = req_bias;
    if (out.size() < n) out.resize(n, 0.0f);
    const float val = hard_ban ? -std::numeric_limits<float>::infinity() : kAutoPenalty;
    size_t allowed_count = 0;
    for (size_t i = 0; i < n; ++i) {
        bool forbid = false;
        if ((utf8_flags_[i] & kUtf8StartsCont) == 0) {
            // Non-continuation tokens always break a pending UTF-8 lead sequence; under soft penalty,
            // classify_utf8_scripts(pending + tb) skips the incomplete prefix and matches scripts_[i].
            forbid = hard_ban || ((scripts_[i] & banned_mask) != 0);
        } else {
            uint16_t comb_script = 0;
            bool broken = false;
            eval_pending_token(pending, pending_len, (int32_t) i, comb_script, broken);
            forbid = ((comb_script & banned_mask) != 0) || (hard_ban && broken);
        }
        if (forbid) out[i] += val;
        if (out[i] > -std::numeric_limits<float>::infinity()) ++allowed_count;
    }
    if (hard_ban && allowed_count == 0) {
        // Start a fresh sequence if none can continue this prefix. A continuation may look
        // harmless by itself but complete a banned character with the pending bytes.
        for (size_t i = 0; i < n; ++i) {
            if ((utf8_flags_[i] & kUtf8StartsCont) == 0 && (scripts_[i] & banned_mask) == 0)
                out[i] = i < req_bias.size() ? req_bias[i] : 0.0f;
        }
    }
}

void ScriptGuard::begin(CommonOptions::ScriptFilter mode, const ScriptVocab* sv, const int64_t* prompt, size_t n_prompt,
                        uint16_t extra_allowed) {
    on = false;
    hard_ban = false;
    latin_mode = false;
    fence_open = false;
    inline_open = false;
    banned_mask = 0;
    emitted_pos = 0;
    utf8_len = 0;
    std::memset(utf8_buf, 0, sizeof(utf8_buf));
    last_hit_pos.fill(-1);
    if (mode == CommonOptions::ScriptFilter::off || sv == nullptr || sv->empty()) return;
    if (mode == CommonOptions::ScriptFilter::ban_cjk) {
        on = true;
        hard_ban = true;
        banned_mask = kScriptCJK | kScriptHangul;
        return;
    }
    if (mode == CommonOptions::ScriptFilter::ban_latin) {
        // Latin is not in kAllGuardedScripts: auto must never punish it. This mode bans it alone, and
        // only when the last user turn has no Latin to keep (an English system turn does not count).
        if ((sv->prompt_scripts(prompt, n_prompt) & kScriptLatin) != 0) return;
        on = true;
        hard_ban = false;
        latin_mode = true;
        banned_mask = kScriptLatin;
        return;
    }
    const uint16_t pmask = (uint16_t) (sv->prompt_scripts(prompt, n_prompt) | extra_allowed);
    uint16_t allowed = pmask & kAllGuardedScripts;
    if ((pmask & kScriptKana) != 0) allowed |= kScriptCJK;  // Japanese uses Kanji alongside Kana
    banned_mask = (uint16_t) (kAllGuardedScripts & ~allowed);
    on = banned_mask != 0;
}

std::string_view ScriptVocab::token_bytes(int32_t id) const {
    if (id < 0 || (size_t) id + 1 >= byte_offsets_.size()) return {};
    const uint32_t lo = byte_offsets_[(size_t) id];
    const uint32_t hi = byte_offsets_[(size_t) id + 1];
    return std::string_view(byte_pool_.data() + lo, hi - lo);
}

bool ScriptGuard::accept_token(const ScriptVocab* sv, int32_t tok) {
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

void ScriptGuard::advance_token(const ScriptVocab* sv, int32_t tok) {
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

bool ScriptGuard::redraw_bias(const ScriptVocab* sv, const std::vector<float>& req_bias,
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

}  // namespace basalt::program
