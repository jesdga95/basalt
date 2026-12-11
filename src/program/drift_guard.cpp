// src/program/drift_guard.cpp - Red-Zone classifier, vocabulary builder, and CLI spec parser for --drift-guard.
#include "basalt/program/drift_guard.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "basalt/program/grammar/grammar.hpp"

namespace basalt::program {
namespace {

bool is_ascii_op(unsigned char b) {
    switch (b) {
        case '+': case '-': case '*': case '/': case '=': case '<': case '>': case '!':
        case '%': case '^': case '&': case '|': case '~': case '(': case ')': case '[':
        case ']': case '{': case '}': case ':': case '\\': case '\'': case '"': case '`':
        case '#': case '$': case '@':
            return true;
        default:
            return false;
    }
}

bool is_red_keyword(std::string_view low) {
    static constexpr std::string_view kKeywords[] = {
        "not", "no", "never", "none", "false", "true", "null", "nil", "nan", "inf",
        "neither", "nor", "without", "except", "unless", "if", "elif", "else", "for",
        "while", "return", "def", "class", "break", "continue", "pass", "yield", "raise",
        "assert",
    };
    for (std::string_view kw : kKeywords)
        if (low == kw) return true;
    return false;
}

bool contains_red_cjk(std::string_view s) {
    // Fullwidth digits (U+FF10..U+FF19), CJK negations (U+4E0D, U+6CA1, U+975E, U+65E0, U+5426, U+672A, U+522B,
    // U+52FF), and CJK numerals (U+96F6, U+4E00..U+4EBF).
    static constexpr std::string_view kCjk[] = {
        "\xef\xbc\x90", "\xef\xbc\x91", "\xef\xbc\x92", "\xef\xbc\x93", "\xef\xbc\x94",
        "\xef\xbc\x95", "\xef\xbc\x96", "\xef\xbc\x97", "\xef\xbc\x98", "\xef\xbc\x99",
        "\xe4\xb8\x8d", "\xe6\xb2\xa1", "\xe9\x9d\x9e", "\xe6\x97\xa0", "\xe5\x90\xa6",
        "\xe6\x9c\xaa", "\xe5\x88\xab", "\xe5\x8b\xbf",
        "\xe9\x9b\xb6", "\xe4\xb8\x80", "\xe4\xba\x8c", "\xe4\xb8\x89", "\xe5\x9b\x9b",
        "\xe4\xba\x94", "\xe5\x85\xad", "\xe4\xb8\x83", "\xe5\x85\xab", "\xe4\xb9\x9d",
        "\xe5\x8d\x81", "\xe7\x99\xbe", "\xe5\x8d\x83", "\xe4\xb8\x87", "\xe4\xba\xbf",
    };
    for (std::string_view ch : kCjk)
        if (s.find(ch) != std::string_view::npos) return true;
    return false;
}

std::string_view trim_nl(std::string_view s) {
    while (!s.empty() && (s.front() == '\n' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

}  // namespace

bool DriftGuardConfig::parse_spec(const char* s, DriftGuardConfig& out) {
    if (s == nullptr || s[0] == '\0') return false;
    if (std::strcmp(s, "off") == 0) {
        out = DriftGuardConfig{};
        return true;
    }
    if (std::strcmp(s, "default") == 0 || std::strcmp(s, "d30") == 0) {
        out = preset_d30();
        return true;
    }
    if (std::strcmp(s, "d55") == 0) {
        out = preset_d55();
        return true;
    }
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(v) || !(v > 0.0f && v <= 16.0f)) return false;
    out = preset_d30();
    out.d_max = v;
    return true;
}

bool is_red_zone_token(std::string_view token_bytes) {
    if (token_bytes.empty()) return true;
    size_t lead_sp = 0;
    while (lead_sp < token_bytes.size() && token_bytes[lead_sp] == ' ') ++lead_sp;
    if (lead_sp >= 2) return true;

    for (unsigned char b : token_bytes) {
        if (b < 0x20u || b == 0x7Fu) return true;
        if (b >= '0' && b <= '9') return true;
        if (is_ascii_op(b)) return true;
    }

    std::string_view core = (!token_bytes.empty() && token_bytes.front() == ' ') ? token_bytes.substr(1) : token_bytes;
    if (!core.empty() && core.size() <= 12) {
        bool all_alpha = true;
        char low_buf[16];
        for (size_t i = 0; i < core.size(); ++i) {
            const unsigned char c = (unsigned char) core[i];
            if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'))) {
                all_alpha = false;
                break;
            }
            low_buf[i] = (char) std::tolower(c);
        }
        if (all_alpha && is_red_keyword(std::string_view(low_buf, core.size()))) return true;
    }

    return contains_red_cjk(token_bytes);
}

void DriftGuardVocab::build(const std::vector<std::string>& token_bytes, const std::vector<int32_t>& end_ids,
                            std::string_view tool_open, std::string_view tool_close) {
    const size_t n = token_bytes.size();
    red_.assign(n, 0);
    red_count_ = 0;
    tool_open_id_ = -1;
    tool_close_id_ = -1;
    const std::string_view open_t = trim_nl(tool_open);
    const std::string_view close_t = trim_nl(tool_close);

    for (size_t i = 0; i < n; ++i) {
        const std::string& b = token_bytes[i];
        if (!open_t.empty() && tool_open_id_ < 0 && (b == tool_open || b == open_t)) tool_open_id_ = (int32_t) i;
        if (!close_t.empty() && tool_close_id_ < 0 && (b == tool_close || b == close_t)) tool_close_id_ = (int32_t) i;
        if (is_red_zone_token(b)) {
            red_[i] = 1;
            ++red_count_;
        }
    }
    for (int32_t e : end_ids) {
        if (e >= 0 && (size_t) e < n && red_[(size_t) e] == 0) {
            red_[(size_t) e] = 1;
            ++red_count_;
        }
    }
    if (tool_open_id_ >= 0 && red_[(size_t) tool_open_id_] == 0) {
        red_[(size_t) tool_open_id_] = 1;
        ++red_count_;
    }
    if (tool_close_id_ >= 0 && red_[(size_t) tool_close_id_] == 0) {
        red_[(size_t) tool_close_id_] = 1;
        ++red_count_;
    }
}

void DriftGuardVocab::build(const grammar::Vocab& vocab, std::string_view tool_open, std::string_view tool_close) {
    const size_t n = vocab.size();
    std::vector<std::string> bytes(n);
    for (size_t i = 0; i < n; ++i) bytes[i] = vocab.bytes((int32_t) i);
    build(bytes, vocab.end_ids(), tool_open, tool_close);
}

std::string DriftGuard::summary() const {
    if (!on || (relaxed_accepted == 0 && probes == 0 && blk_redzone == 0)) return {};
    char b[240];
    std::snprintf(b, sizeof b,
                  "drift-guard D_max=%g: relaxed=%llu strict=%llu probes=%llu max_L=%.3f "
                  "(blk red=%llu sharp=%llu prob=%llu consec=%llu ledger=%llu)",
                  (double) cfg.d_max, (unsigned long long) relaxed_accepted, (unsigned long long) strict_accepted,
                  (unsigned long long) probes, (double) max_ledger, (unsigned long long) blk_redzone,
                  (unsigned long long) blk_sharp, (unsigned long long) blk_prob, (unsigned long long) blk_consec,
                  (unsigned long long) blk_ledger);
    return b;
}

}  // namespace basalt::program
