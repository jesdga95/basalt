// src/program/grammar/schema_convert_charset.cpp - code-point sets for pattern character classes and their
// JSON-escape-aware GBNF rendering: a pattern atom matches the JSON encoding of one decoded character, so a
// pattern string rule can never cross the closing quote or admit a raw control byte (invalid JSON).
#include "schema_convert_internal.hpp"

namespace basalt::program::grammar {
namespace schema_convert_detail {

namespace {

// One code point as GBNF character-class text.
std::string class_cp(uint32_t cp) {
    switch (cp) {
        case '"': return "\\\"";
        case '\\': return "\\\\";
        case '[': return "\\[";
        case ']': return "\\]";
        case '-': return "\\-";
        case '^': return "\\x5e";
        default: return gbnf_escape_ctl(cpt_to_utf8(cp));
    }
}

std::string class_text(const std::vector<std::pair<uint32_t, uint32_t>>& ranges, bool negated) {
    std::string out = negated ? "[^" : "[";
    for (const auto& r : ranges) {
        out += class_cp(r.first);
        if (r.second != r.first) {
            out += "-";
            out += class_cp(r.second);
        }
    }
    return out + "]";
}

// The complement of a range list over [0, 0x10FFFF].
std::vector<std::pair<uint32_t, uint32_t>> complement_ranges(const std::vector<std::pair<uint32_t, uint32_t>>& ranges) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    uint32_t next = 0;
    for (const auto& r : ranges) {
        if (r.first > next) out.emplace_back(next, r.first - 1);
        next = r.second + 1;
    }
    if (next <= 0x10FFFF) out.emplace_back(next, 0x10FFFF);
    return out;
}

// A hex digit value set as GBNF class text over 0-9a-fA-F (both cases).
std::string hex_digit_class(uint32_t mask) {
    CharSet digits;
    for (uint32_t v = 0; v < 16; ++v) {
        if (!(mask & (1u << v))) continue;
        if (v < 10) digits.add('0' + v, '0' + v);
        else {
            digits.add('a' + v - 10, 'a' + v - 10);
            digits.add('A' + v - 10, 'A' + v - 10);
        }
    }
    return class_text(digits.ranges, false);
}

// \u00XX encodings of the control range [lo, hi] (both hex cases), as GBNF alternatives.
std::vector<std::string> u00_alternatives(uint32_t lo, uint32_t hi) {
    std::vector<std::string> out;
    for (uint32_t nib = 0; nib <= 1; ++nib) {
        uint32_t mask = 0;
        for (uint32_t d = 0; d < 16; ++d) {
            uint32_t cp = (nib << 4) | d;
            if (cp >= lo && cp <= hi) mask |= 1u << d;
        }
        if (mask) out.push_back("\"\\\\u00" + std::string(1, char('0' + nib)) + "\" " + hex_digit_class(mask));
    }
    return out;
}

}  // namespace

void CharSet::add(uint32_t lo, uint32_t hi) {
    if (lo > hi || hi > 0x10FFFF) return;
    ranges.emplace_back(lo, hi);
    std::sort(ranges.begin(), ranges.end());
    std::vector<std::pair<uint32_t, uint32_t>> merged;
    for (const auto& r : ranges) {
        if (!merged.empty() && r.first <= merged.back().second + 1) {
            merged.back().second = (std::max)(merged.back().second, r.second);
        } else {
            merged.push_back(r);
        }
    }
    ranges = std::move(merged);
}

void CharSet::unite(const CharSet& o) {
    for (const auto& r : o.ranges) add(r.first, r.second);
}

void CharSet::negate() { ranges = complement_ranges(ranges); }

bool CharSet::contains(uint32_t cp) const {
    for (const auto& r : ranges) if (cp >= r.first && cp <= r.second) return true;
    return false;
}

bool CharSet::empty() const { return ranges.empty(); }

bool CharSet::has_json_specials() const {
    for (const auto& r : ranges) {
        if (r.first < 0x20 || (r.first <= '"' && r.second >= '"') || (r.first <= '\\' && r.second >= '\\')) return true;
    }
    return false;
}

CharSet shorthand_set(char c, bool negated) {
    CharSet s;
    switch (c) {
        case 'd': s.add('0', '9'); break;
        case 'w':
            s.add('A', 'Z');
            s.add('a', 'z');
            s.add('0', '9');
            s.add('_', '_');
            break;
        case 's':
            s.add(' ', ' ');
            s.add(0x09, 0x0D);
            break;
        default: break;
    }
    if (negated) s.negate();
    return s;
}

// The JSON encoding of one decoded character as GBNF string content: raw UTF-8 for printable characters
// other than the quote and backslash, the short escapes, and \u00XX for the remaining control bytes.
std::string json_encode_literal(uint32_t cp) {
    switch (cp) {
        case '"': return "\\\\\\\"";
        case '\\': return "\\\\\\\\";
        case 0x08: return "\\\\b";
        case 0x09: return "\\\\t";
        case 0x0A: return "\\\\n";
        case 0x0C: return "\\\\f";
        case 0x0D: return "\\\\r";
        default: break;
    }
    if (cp < 0x20) {
        static const char* hexd = "0123456789abcdef";
        return std::string("\\\\u00") + hexd[cp >> 4] + hexd[cp & 0xF];
    }
    return cpt_to_utf8(cp);
}

// One atom matching the JSON encoding of one character of the set. A set without JSON specials keeps the
// plain class form; otherwise the raw class is joined with the escape alternatives it needs.
std::string charset_to_gbnf(const CharSet& s, bool text) {
    if (text) return class_text(s.ranges, false);
    CharSet raw;
    for (const auto& r : s.ranges) {
        // the printable pieces of the range: without the control bytes, the quote, or the backslash
        for (const auto& piece : std::vector<std::pair<uint32_t, uint32_t>>{
                 {(std::max)(r.first, 0x20u), (std::min)(r.second, 0x21u)},
                 {(std::max)(r.first, 0x23u), (std::min)(r.second, 0x5Bu)},
                 {(std::max)(r.first, 0x5Du), r.second}}) {
            if (piece.first <= piece.second) raw.add(piece.first, piece.second);
        }
    }
    std::vector<std::string> parts;
    if (!raw.empty()) {
        auto excl = complement_ranges(raw.ranges);
        parts.push_back(excl.size() <= raw.ranges.size() ? class_text(excl, true) : class_text(raw.ranges, false));
    }
    static const std::pair<uint32_t, char> shorts[] = {
        {0x08, 'b'}, {0x09, 't'}, {0x0A, 'n'}, {0x0C, 'f'}, {0x0D, 'r'}, {'"', '"'}, {'\\', '\\'}};
    std::string letters;
    for (const auto& sc : shorts) if (s.contains(sc.first)) letters += class_cp(sc.second);
    if (!letters.empty()) parts.push_back("\"\\\\\" [" + letters + "]");
    // the control bytes without a short escape, as \u00XX ranges
    CharSet ctl;
    for (const auto& r : s.ranges) {
        uint32_t lo = (std::max)(r.first, 0u), hi = (std::min)(r.second, 0x1Fu);
        if (lo <= hi) ctl.add(lo, hi);
    }
    for (uint32_t cp : {0x08u, 0x09u, 0x0Au, 0x0Cu, 0x0Du}) {
        // remove the short-escape control bytes: split around each
        std::vector<std::pair<uint32_t, uint32_t>> kept;
        for (const auto& r : ctl.ranges) {
            if (cp < r.first || cp > r.second) kept.push_back(r);
            else {
                if (r.first < cp) kept.emplace_back(r.first, cp - 1);
                if (cp < r.second) kept.emplace_back(cp + 1, r.second);
            }
        }
        ctl.ranges = std::move(kept);
    }
    for (const auto& r : ctl.ranges) {
        auto alts = u00_alternatives(r.first, r.second);
        parts.insert(parts.end(), alts.begin(), alts.end());
    }
    if (parts.empty()) return "[]";
    // only a bare class is one atom; a lone escape alternative is a sequence and keeps its grouping
    // so a following quantifier binds to the whole encoded character
    if (parts.size() == 1 && !raw.empty()) return parts[0];
    return "(" + join(parts, " | ") + ")";
}

}  // namespace schema_convert_detail
}  // namespace basalt::program::grammar