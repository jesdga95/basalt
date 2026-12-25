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

uint16_t classify_codepoint(uint32_t cp) {
    for (const ScriptRange& r : kScriptRanges) {
        if (cp >= r.lo && cp <= r.hi) return r.mask;
    }
    return 0;
}

// Classifies an unambiguous incomplete UTF-8 prefix (1..3 bytes where have < need).
uint16_t classify_incomplete_utf8(uint8_t lead, int need, int have, uint8_t b1) {
    if (need == 2 && have == 1) {
        if (lead >= 0xD0u && lead <= 0xD3u) return kScriptCyrillic;  // U+0400..U+04FF
        if (lead == 0xD7u) return kScriptHebrew;                     // U+05C0..U+05FF
        if (lead >= 0xD8u && lead <= 0xDBu) return kScriptArabic;    // U+0600..U+06FF
        return 0;
    }
    if (need == 3) {
        // 0xE4..0xE9 is strictly U+4000..U+9FFF (CJK Ext-A / Unified Ideographs).
        if (lead >= 0xE4u && lead <= 0xE9u) return kScriptCJK;
        // 0xEB..0xEC is strictly U+B000..U+CFFF (Hangul Syllables).
        if (lead >= 0xEBu && lead <= 0xECu) return kScriptHangul;
        if (have >= 2) {
            if (lead == 0xE0u) {
                if (b1 >= 0xA4u && b1 <= 0xA5u) return kScriptDevanagari;  // U+0900..U+097F
                if (b1 >= 0xB8u && b1 <= 0xB9u) return kScriptThai;        // U+0E00..U+0E7F
            } else if (lead == 0xE1u) {
                if (b1 >= 0x84u && b1 <= 0x87u) return kScriptHangul;      // U+1100..U+11FF
            } else if (lead == 0xE3u) {
                if (b1 == 0x80u) return kScriptCJK;                        // U+3000..U+303F
                if (b1 >= 0x81u && b1 <= 0x83u) return kScriptKana;        // U+3040..U+30FF
                if (b1 == 0x85u) return kScriptHangul;                     // U+3140..U+317F (Hangul Jamo)
                if (b1 >= 0x90u && b1 <= 0xBFu) return kScriptCJK;         // U+3400..U+3FFF (CJK Ext-A)
            } else if (lead == 0xEAu) {
                if (b1 >= 0xB0u) return kScriptHangul;                     // U+AC00..U+AFFF (not Yi U+A000..U+A4CF)
            } else if (lead == 0xEDu) {
                if (b1 >= 0x80u && b1 <= 0x9Fu) return kScriptHangul;      // U+D000..U+D7FF (Hangul Syllables + Jamo B)
            } else if (lead == 0xEFu) {
                if (b1 >= 0xA4u && b1 <= 0xABu) return kScriptCJK;         // U+F900..U+FAFF (CJK Compat)
                if (b1 == 0xBCu) return kScriptCJK;                        // U+FF00..U+FF3F (Fullwidth)
            }
        }
        return 0;
    }
    if (need == 4 && have >= 2) {
        if (lead == 0xF0u && b1 >= 0xA0u && b1 <= 0xAEu) return kScriptCJK;  // U+20000..U+2EFFF (CJK Ext B-F)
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

}  // namespace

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
        if (have == need) {
            uint32_t cp = (need == 2) ? (lead & 0x1Fu) : (need == 3) ? (lead & 0x0Fu) : (lead & 0x07u);
            for (int k = 1; k < need; ++k) cp = (cp << 6) | ((uint8_t) text[i + (size_t) k] & 0x3Fu);
            mask |= classify_codepoint(cp);
        } else if (i + (size_t) have == n) {
            // Only classify an incomplete sequence when it reaches the end of the token (a split BPE boundary).
            const uint8_t b1 = have >= 2 ? (uint8_t) text[i + 1] : 0u;
            mask |= classify_incomplete_utf8(lead, need, have, b1);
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
    for (size_t i = 0; i < n; ++i) {
        const int64_t id = ids[i];
        if (id >= 0 && (size_t) id < scripts_.size()) mask |= scripts_[(size_t) id];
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
        // Fallback so an uncompletable pending prefix can never collapse all logits to -inf.
        combined_bias(req_bias, banned_mask, hard_ban, out);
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

}  // namespace basalt::program
