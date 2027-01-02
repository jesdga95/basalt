// src/program/serve/command_parse.hpp - pure helpers for BGEN/SGEN option and GENT handle parsing, so every
// edge case can be tested without a device or the full Runtime header.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace basalt::program::serve {

/// Parses a GENT `@<seq>` token handle as the final whole space-delimited token in `tail` (matching how
/// protocol.cpp appends `" @" + std::to_string(seq)` and how request_parse.cpp splits the final token).
/// Returns false when `tail` ends with a path, option token, malformed handle, zero, or uint64 overflow.
inline bool parse_gent_ref(const char* tail, uint64_t& seq_out) {
    if (tail == nullptr) return false;
    const char* end = tail + std::strlen(tail);
    while (end > tail && end[-1] == ' ') --end;
    const char* start = end;
    while (start > tail && start[-1] != ' ') --start;
    if (start == tail || start[-1] != ' ' || end - start < 2 || *start != '@') return false;
    uint64_t seq = 0;
    for (const char* p = start + 1; p < end; ++p) {
        if (*p < '0' || *p > '9') return false;
        const uint64_t digit = (uint64_t) (*p - '0');
        if (seq > (UINT64_MAX - digit) / 10) return false;
        seq = seq * 10 + digit;
    }
    if (seq == 0) return false;
    seq_out = seq;
    return true;
}

/// Truncates `line` at the first NUL at or after `body`, removes every space-delimited `more=1` option token
/// before the first non-option token (ids, `@<seq>`, `#<handle>`, or embedding path - matching the option loop
/// in request_parse.cpp), and returns true if at least one `more=1` option token was found.
inline bool take_bgen_more_option(std::string& line, size_t body) {
    if (body >= line.size()) return false;
    const size_t nul = line.find('\0', body);
    if (nul != std::string::npos) line.resize(nul);
    bool found = false;
    size_t p = body;
    while (p < line.size()) {
        if (line[p] != ' ') break;
        while (p < line.size() && line[p] == ' ') ++p;
        if (p >= line.size()) break;
        const size_t start = p;
        const size_t eq = line.find_first_of(" =", start);
        // Stop at the first non-option token (payload ids, @<seq>, #<handle>, or embedding path).
        // Requiring eq > start avoids skipping a token that begins with '='.
        if (eq == std::string::npos || eq == start || line[eq] != '=') break;
        size_t end = line.find(' ', eq + 1);
        if (end == std::string::npos) end = line.size();
        if (end - start == 6 && line.compare(start, 6, "more=1") == 0) {
            found = true;
            // Erase one preceding space with `more=1` so adjacent options stay single-spaced.
            const size_t erase_from = start - 1;
            line.erase(erase_from, end - erase_from);
            p = erase_from;
        } else {
            p = end;
        }
    }
    return found;
}

}  // namespace basalt::program::serve
