// src/program/script_guard.cpp - Unicode script classification and leakage guard for --serve.
#include "basalt/program/script_guard.hpp"

#include <limits>

#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/json_scan.hpp"

namespace basalt::program {

namespace {

bool is_cjk(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FFFu) ||   // CJK Unified Ideographs
           (cp >= 0x3400u && cp <= 0x4DBFu) ||   // CJK Extension A
           (cp >= 0xF900u && cp <= 0xFAFFu) ||   // CJK Compatibility Ideographs
           (cp >= 0x20000u && cp <= 0x2EBEFu) || // CJK Extensions B-F
           (cp >= 0x3000u && cp <= 0x303Fu) ||   // CJK Symbols and Punctuation
           (cp >= 0xFF01u && cp <= 0xFF60u);     // Fullwidth ASCII / Punctuation
}

bool is_hangul(uint32_t cp) {
    return (cp >= 0xAC00u && cp <= 0xD7AFu) ||
           (cp >= 0x1100u && cp <= 0x11FFu) ||
           (cp >= 0x3130u && cp <= 0x318Fu);
}

bool is_kana(uint32_t cp) {
    return (cp >= 0x3040u && cp <= 0x30FFu) ||
           (cp >= 0xFF65u && cp <= 0xFF9Fu);
}

bool is_cyrillic(uint32_t cp) {
    return (cp >= 0x0400u && cp <= 0x052Fu);
}

bool is_thai(uint32_t cp) {
    return (cp >= 0x0E00u && cp <= 0x0E7Fu);
}

bool is_arabic(uint32_t cp) {
    return (cp >= 0x0600u && cp <= 0x06FFu) ||
           (cp >= 0x0750u && cp <= 0x077Fu) ||
           (cp >= 0x08A0u && cp <= 0x08FFu);
}

constexpr float kAutoPenalty = -10.0f;

}  // namespace

uint8_t classify_utf8_scripts(std::string_view text) {
    uint8_t mask = 0;
    for (size_t i = 0; i < text.size();) {
        const size_t start = i;
        const uint8_t lead = (uint8_t) text[start];
        const uint32_t cp = json::next_cp(text, i);
        // Incomplete UTF-8 3-byte lead byte split across BPE tokens: 0xE4..0xE9 is strictly U+4000..U+9FFF (CJK),
        // 0xEA..0xED is U+A000..U+D7FF (Hangul/Yi). Valid 3-byte sequences advance `i` by 3.
        if (lead >= 0xE4u && lead <= 0xE9u && (i - start) < 3) {
            mask |= kScriptCJK;
            continue;
        }
        if (lead >= 0xEAu && lead <= 0xEDu && (i - start) < 3) {
            mask |= kScriptHangul;
            continue;
        }
        if (is_cjk(cp)) mask |= kScriptCJK;
        else if (is_hangul(cp)) mask |= kScriptHangul;
        else if (is_kana(cp)) mask |= kScriptKana;
        else if (is_cyrillic(cp)) mask |= kScriptCyrillic;
        else if (is_thai(cp)) mask |= kScriptThai;
        else if (is_arabic(cp)) mask |= kScriptArabic;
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

uint8_t ScriptVocab::prompt_scripts(const int64_t* ids, size_t n) const {
    if (ids == nullptr || scripts_.empty()) return 0;
    uint8_t mask = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t id = ids[i];
        if (id >= 0 && (size_t) id < scripts_.size()) mask |= scripts_[(size_t) id];
    }
    return mask;
}

std::shared_ptr<const std::vector<float>> ScriptVocab::bias(uint8_t banned_mask, bool hard_ban) const {
    const uint16_t key = (uint16_t) banned_mask | (hard_ban ? 0x100u : 0u);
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

void ScriptVocab::combined_bias(const std::vector<float>& req_bias, uint8_t banned_mask, bool hard_ban,
                                std::vector<float>& out) const {
    const auto sb = bias(banned_mask, hard_ban);
    out = req_bias;
    if (out.size() < sb->size()) out.resize(sb->size(), 0.0f);
    for (size_t i = 0; i < sb->size(); ++i) {
        if ((*sb)[i] != 0.0f) out[i] += (*sb)[i];
    }
}

void ScriptGuard::begin(CommonOptions::ScriptFilter mode, const ScriptVocab* sv, const int64_t* prompt, size_t n_prompt) {
    on = false;
    hard_ban = false;
    banned_mask = 0;
    streak.fill(0);
    if (mode == CommonOptions::ScriptFilter::off || sv == nullptr || sv->empty()) return;
    if (mode == CommonOptions::ScriptFilter::ban_cjk) {
        on = true;
        hard_ban = true;
        banned_mask = kScriptCJK | kScriptHangul;
        return;
    }
    const uint8_t pmask = sv->prompt_scripts(prompt, n_prompt);
    uint8_t allowed = pmask & kAllGuardedScripts;
    if ((pmask & kScriptKana) != 0) allowed |= kScriptCJK;  // Japanese uses Kanji alongside Kana
    banned_mask = (uint8_t) (kAllGuardedScripts & ~allowed);
    on = banned_mask != 0;
}

}  // namespace basalt::program
