// src/program/grammar/grammar_pattern_set.hpp - the compiled trigger patterns of a grammar state.
#pragma once

#include "basalt/program/grammar/grammar.hpp"

#include <cstddef>
#include <cstdint>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::program::grammar {

inline bool read_pattern_literal_char(std::string_view p, size_t i, char& ch, size_t& next) {
    if (i >= p.size()) return false;
    const char c = p[i];
    if (c == '\\') {
        if (i + 1 >= p.size()) return false;
        const char e = p[i + 1];
        next = i + 2;
        if (e == 'n') ch = '\n';
        else if (e == 'r') ch = '\r';
        else if (e == 't') ch = '\t';
        else if (e == 'f') ch = '\f';
        else if (e == 'v') ch = '\v';
        else if ((e >= 'a' && e <= 'z') || (e >= 'A' && e <= 'Z') || (e >= '0' && e <= '9')) return false;
        else ch = e;
        return true;
    }
    if (c == '.' || c == '[' || c == ']' || c == '(' || c == ')' || c == '{' || c == '}' ||
        c == '*' || c == '+' || c == '?' || c == '^' || c == '$' || c == '|') {
        return false;
    }
    ch = c;
    next = i + 1;
    return true;
}

// Longest leading literal byte prefix required at the start of every match of `p`, or empty if none is guaranteed
// (e.g. top-level alternation, leading character class, or optional first byte).
inline std::string pattern_literal_prefix(std::string_view p) {
    int depth = 0;
    bool in_cls = false;
    for (size_t i = 0; i < p.size(); ++i) {
        const char c = p[i];
        if (c == '\\') {
            if (i + 1 >= p.size()) return {};
            ++i;
            continue;
        }
        if (in_cls) {
            if (c == ']') in_cls = false;
            continue;
        }
        if (c == '[') in_cls = true;
        else if (c == '(') ++depth;
        else if (c == ')') {
            if (depth > 0) --depth;
        } else if (c == '|' && depth == 0) {
            return {};
        }
    }
    std::string out;
    size_t i = (!p.empty() && p.front() == '^') ? 1 : 0;
    char ch = 0;
    size_t next = 0;
    while (read_pattern_literal_char(p, i, ch, next)) {
        if (next < p.size()) {
            const char q = p[next];
            if (q == '?' || q == '*' || q == '{') break;
        }
        out.push_back(ch);
        i = next;
    }
    return out;
}

struct PatternPostLiteral {
    bool valid = false;
    bool opt_nl = false;
    std::string post_literal;
};

// Parses `<literal_prefix>\n?(<fixed_literal>)` (capturing or non-capturing group, or bare literal after `\n?`).
// Any other pattern shape returns valid=false so the mask path keeps the full-vocab fallback.
inline PatternPostLiteral pattern_post_literal(std::string_view p, std::string_view literal_prefix) {
    PatternPostLiteral res;
    if (p.empty() || literal_prefix.empty() || p.front() == '^') return res;
    size_t i = 0;
    std::string prefix;
    char ch = 0;
    size_t next = 0;
    while (read_pattern_literal_char(p, i, ch, next)) {
        if (next < p.size()) {
            const char q = p[next];
            if (q == '?' || q == '*' || q == '{') break;
        }
        prefix.push_back(ch);
        i = next;
    }
    if (prefix != literal_prefix || i >= p.size()) return res;
    if (i + 1 < p.size() && p[i] == '\n' && p[i + 1] == '?') {
        res.opt_nl = true;
        i += 2;
    } else if (i + 2 < p.size() && p[i] == '\\' && p[i + 1] == 'n' && p[i + 2] == '?') {
        res.opt_nl = true;
        i += 3;
    }
    if (i >= p.size()) return PatternPostLiteral{};
    bool has_group = false;
    if (p[i] == '(') {
        has_group = true;
        ++i;
        if (i + 1 < p.size() && p[i] == '?' && p[i + 1] == ':') i += 2;
    }
    while (read_pattern_literal_char(p, i, ch, next)) {
        if (next < p.size()) {
            const char q = p[next];
            if (q == '?' || q == '*' || q == '+' || q == '{') return PatternPostLiteral{};
        }
        res.post_literal.push_back(ch);
        i = next;
    }
    if (res.post_literal.empty()) return PatternPostLiteral{};
    if (has_group) {
        if (i >= p.size() || p[i] != ')') return PatternPostLiteral{};
        ++i;
    }
    if (i != p.size()) return PatternPostLiteral{};
    res.valid = true;
    return res;
}

struct GrammarState::PatternSet {
    std::vector<std::regex> re;
    std::vector<std::string> src;
    std::vector<std::string> literal_prefix;
    std::vector<uint8_t> opt_nl;             ///< 1 if `\n?` follows literal_prefix before post_literal
    std::vector<std::string> post_literal;   ///< non-empty for exact `<literal_prefix>\n?(<fixed_literal>)`
    std::vector<size_t> max_bytes;   ///< 0: unbounded; else any match has length <= max_bytes[i]
    bool all_bounded = true;
    bool all_have_prefix = true;
    size_t max_keep = 0;             ///< max(max_bytes[i] - 1) across bounded patterns

    // Where the grammar starts in `input` for pattern i: the first non-empty capture group, else the match itself.
    size_t find(size_t i, const std::string& input, size_t lo) const {
        auto start_of = [lo](const std::smatch& m) {
            for (size_t g = 1; g < m.size(); ++g) {
                if (m.length(g) > 0) return lo + (size_t) m.position(g);
            }
            return lo + (size_t) m.position(0);
        };
        const std::string& p = src[i];
        std::smatch m;
        if (lo == 0 && !p.empty() && p.front() == '^' && p.back() == '$' && std::regex_match(input, m, re[i]))
            return start_of(m);
        if (std::regex_search(input.cbegin() + (std::ptrdiff_t) lo, input.cend(), m, re[i]))
            return start_of(m);
        return std::string::npos;
    }
};

}  // namespace basalt::program::grammar
