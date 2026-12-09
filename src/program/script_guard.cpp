// src/program/script_guard.cpp - Unicode script classification and leakage guard for --serve.
#include "basalt/program/script_guard.hpp"

#include <limits>

#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/json_scan.hpp"

namespace basalt::program {

namespace {

struct ScriptRange {
    uint32_t lo;
    uint32_t hi;
    uint16_t mask;
};

constexpr ScriptRange kScriptRanges[] = {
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
    {0xAC00u, 0xD7AFu, kScriptHangul},      // Hangul Syllables
    {0x3040u, 0x30FFu, kScriptKana},        // Hiragana + Katakana
    {0xFF65u, 0xFF9Fu, kScriptKana},        // Halfwidth Katakana
    {0x3000u, 0x303Fu, kScriptCJK},         // CJK Symbols and Punctuation
    {0x3400u, 0x4DBFu, kScriptCJK},         // CJK Extension A
    {0x4E00u, 0x9FFFu, kScriptCJK},         // CJK Unified Ideographs
    {0xF900u, 0xFAFFu, kScriptCJK},         // CJK Compatibility Ideographs
    {0xFF01u, 0xFF60u, kScriptCJK},         // Fullwidth ASCII / Punctuation
    {0x20000u, 0x2EBEFu, kScriptCJK},       // CJK Extensions B-F
};

constexpr float kAutoPenalty = -10.0f;

}  // namespace

uint16_t classify_utf8_scripts(std::string_view text) {
    uint16_t mask = 0;
    for (size_t i = 0; i < text.size();) {
        const size_t start = i;
        const uint8_t lead = (uint8_t) text[start];
        const uint32_t cp = json::next_cp(text, i);
        // Incomplete UTF-8 3-byte lead byte split across BPE tokens: 0xE4..0xE9 is strictly U+4000..U+9FFF (CJK).
        // Avoid guessing 0xEA..0xED since that range also covers Yi (U+A000..U+A4CF) unless second byte >= 0xB0.
        if (lead >= 0xE4u && lead <= 0xE9u && (i - start) < 3) {
            mask |= kScriptCJK;
            continue;
        }
        if (lead == 0xEAu && (i - start) < 3 && (start + 1) < text.size() && (uint8_t) text[start + 1] >= 0xB0u) {
            mask |= kScriptHangul;
            continue;
        }
        if (lead >= 0xEBu && lead <= 0xECu && (i - start) < 3) {
            mask |= kScriptHangul;
            continue;
        }
        for (const ScriptRange& r : kScriptRanges) {
            if (cp >= r.lo && cp <= r.hi) {
                mask |= r.mask;
                break;
            }
        }
    }
    return mask;
}

void ScriptVocab::build(const std::vector<std::string>& token_bytes, const std::vector<int32_t>& end_ids) {
    scripts_.assign(token_bytes.size(), 0);
    for (size_t i = 0; i < token_bytes.size(); ++i) {
        if (!token_bytes[i].empty()) scripts_[i] = classify_utf8_scripts(token_bytes[i]);
    }
    for (int32_t e : end_ids) {
        if (e >= 0 && (size_t) e < scripts_.size()) scripts_[(size_t) e] = 0;
    }
}

void ScriptVocab::build(const grammar::Vocab& vocab) {
    const size_t n = vocab.size();
    scripts_.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const std::string& b = vocab.bytes((int32_t) i);
        if (!b.empty()) scripts_[i] = classify_utf8_scripts(b);
    }
    for (int32_t e : vocab.end_ids()) {
        if (e >= 0 && (size_t) e < scripts_.size()) scripts_[(size_t) e] = 0;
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

void ScriptGuard::begin(CommonOptions::ScriptFilter mode, const ScriptVocab* sv, const int64_t* prompt, size_t n_prompt,
                        uint16_t extra_allowed) {
    on = false;
    hard_ban = false;
    banned_mask = 0;
    emitted_pos = 0;
    last_hit_pos.fill(-1);
    if (mode == CommonOptions::ScriptFilter::off || sv == nullptr || sv->empty()) return;
    if (mode == CommonOptions::ScriptFilter::ban_cjk) {
        on = true;
        hard_ban = true;
        banned_mask = kScriptCJK | kScriptHangul;
        return;
    }
    const uint16_t pmask = (uint16_t) (sv->prompt_scripts(prompt, n_prompt) | extra_allowed);
    uint16_t allowed = pmask & kAllGuardedScripts;
    if ((pmask & kScriptKana) != 0) allowed |= kScriptCJK;  // Japanese uses Kanji alongside Kana
    banned_mask = (uint16_t) (kAllGuardedScripts & ~allowed);
    on = banned_mask != 0;
}

}  // namespace basalt::program
