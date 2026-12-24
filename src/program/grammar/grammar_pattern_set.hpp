// src/program/grammar/grammar_pattern_set.hpp - the compiled trigger patterns of a grammar state.
#pragma once

#include "basalt/program/grammar/grammar.hpp"

#include <cstddef>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::program::grammar {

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
    while (i < p.size()) {
        char ch = 0;
        size_t next = i + 1;
        const char c = p[i];
        if (c == '\\') {
            if (i + 1 >= p.size()) break;
            const char e = p[i + 1];
            next = i + 2;
            if (e == 'n') ch = '\n';
            else if (e == 'r') ch = '\r';
            else if (e == 't') ch = '\t';
            else if (e == 'f') ch = '\f';
            else if (e == 'v') ch = '\v';
            else if ((e >= 'a' && e <= 'z') || (e >= 'A' && e <= 'Z') || (e >= '0' && e <= '9')) break;
            else ch = e;
        } else if (c == '.' || c == '[' || c == ']' || c == '(' || c == ')' || c == '{' || c == '}' ||
                   c == '*' || c == '+' || c == '?' || c == '^' || c == '$' || c == '|') {
            break;
        } else {
            ch = c;
        }
        if (next < p.size()) {
            const char q = p[next];
            if (q == '?' || q == '*' || q == '{') break;
        }
        out.push_back(ch);
        i = next;
    }
    return out;
}

struct GrammarState::PatternSet {
    std::vector<std::regex> re;
    std::vector<std::string> src;
    std::vector<std::string> literal_prefix;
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
