// src/program/script_guard.cpp - Unicode script classification and leakage guard for --serve.
#include "basalt/program/script_guard.hpp"

#include <limits>

#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/json_scan.hpp"

namespace basalt::program {

namespace {

bool is_cjk_ideograph(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FFFu) ||
           (cp >= 0x3400u && cp <= 0x4DBFu) ||
           (cp >= 0xF900u && cp <= 0xFAFFu) ||
           (cp >= 0x20000u && cp <= 0x2EBEFu);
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

constexpr float kAutoPenalty = -10.0f;

}  // namespace

uint8_t classify_utf8_scripts(std::string_view text) {
    uint8_t mask = 0;
    for (size_t i = 0; i < text.size();) {
        const uint32_t cp = json::next_cp(text, i);
        if (is_cjk_ideograph(cp)) mask |= kScriptCJK;
        else if (is_hangul(cp)) mask |= kScriptHangul;
        else if (is_kana(cp)) mask |= kScriptKana;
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

bool ScriptVocab::prompt_has_cjk(const int64_t* ids, size_t n) const {
    if (ids == nullptr || scripts_.empty()) return false;
    constexpr uint8_t kAnyCJK = kScriptCJK | kScriptHangul | kScriptKana;
    for (size_t i = 0; i < n; ++i) {
        const int64_t id = ids[i];
        if (id >= 0 && (size_t) id < scripts_.size() && (scripts_[(size_t) id] & kAnyCJK) != 0) return true;
    }
    return false;
}

const std::vector<float>& ScriptVocab::bias(bool hard_ban) const {
    auto fill = [&](std::vector<float>& dst, float val) {
        dst.assign(scripts_.size(), 0.0f);
        constexpr uint8_t kLeak = kScriptCJK | kScriptHangul;
        for (size_t i = 0; i < scripts_.size(); ++i) {
            if ((scripts_[i] & kLeak) != 0) dst[i] = val;
        }
    };
    if (hard_ban) {
        std::call_once(hard_once_, [&] { fill(hard_bias_, -std::numeric_limits<float>::infinity()); });
        return hard_bias_;
    }
    std::call_once(soft_once_, [&] { fill(soft_bias_, kAutoPenalty); });
    return soft_bias_;
}

void ScriptVocab::combined_bias(const std::vector<float>& req_bias, bool hard_ban, std::vector<float>& out) const {
    const std::vector<float>& sb = bias(hard_ban);
    out = req_bias;
    if (out.size() < sb.size()) out.resize(sb.size(), 0.0f);
    for (size_t i = 0; i < sb.size(); ++i) {
        if (sb[i] != 0.0f) out[i] += sb[i];
    }
}

void ScriptGuard::begin(CommonOptions::ScriptFilter mode, const ScriptVocab* sv, const int64_t* prompt, size_t n_prompt) {
    on = false;
    hard_ban = false;
    banned_mask = 0;
    if (mode == CommonOptions::ScriptFilter::off || sv == nullptr || sv->empty()) return;
    if (mode == CommonOptions::ScriptFilter::auto_mode && sv->prompt_has_cjk(prompt, n_prompt)) return;
    on = true;
    hard_ban = (mode == CommonOptions::ScriptFilter::ban_cjk);
    banned_mask = kScriptCJK | kScriptHangul;
}

}  // namespace basalt::program
