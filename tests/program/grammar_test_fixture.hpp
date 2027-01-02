// tests/program/grammar_test_fixture.hpp - what the split grammar_test translation units share.
#pragma once

#include "tool_form_fixture.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/schema.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace grammar_test {
using namespace basalt::program::grammar;

inline int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

inline std::shared_ptr<const Grammar> parse(const std::string& g) {
    std::string err;
    auto p = Grammar::parse(g, err);
    if (!p) std::printf("parse error: %s\n", err.c_str());
    return p;
}

// A complete sentence of the grammar, fed byte by byte.
inline bool full(const std::shared_ptr<const Grammar>& g, const std::string& text) {
    GrammarState s(g);
    for (char c : text) if (!s.accept(std::string_view(&c, 1))) return false;
    return s.accepting();
}
// Every byte is accepted (a prefix of some sentence).
inline bool prefix(const std::shared_ptr<const Grammar>& g, const std::string& text) {
    GrammarState s(g);
    for (char c : text) if (!s.accept(std::string_view(&c, 1))) return false;
    return true;
}

inline const char* kJson = R"(
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
array  ::= "[" ws ( value ("," ws value)* )? "]" ws
string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}) )* "\"" ws
number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws
ws     ::= | " " | "\n" [ \t]{0,20}
)";

// A small vocabulary with multi-byte, partial and JSON-shaped pieces.
inline Vocab test_vocab(int32_t& eos) {
    std::vector<std::string> v;
    for (int i = 0; i < 256; ++i) v.push_back(std::string(1, (char) i));
    for (const char* t : {"{\"", "\":", "\": ", "\",", "\"}", "true", "false", "null", "[]", "{}", ", ", "\\n", "\\u00",
                          "abc", " abc", "123", "-1", "0.5", "e+", "\xC3\xA9", "\xE4\xB8", "\xE4\xB8\xAD", "\xF0\x9F",
                          "\xF0\x9F\x98\x80", "}\n", "\n  ", "  ", "\"\"", "[1", "]]"})
        v.push_back(t);
    eos = (int32_t) v.size();
    v.push_back("");                           // the end token has no text
    v.push_back("");                           // a special token
    return Vocab(v, {eos});
}

inline std::vector<uint8_t> unpack_bits(const uint32_t* bits, size_t n_vocab) {
    std::vector<uint8_t> out(n_vocab);
    for (size_t i = 0; i < n_vocab; ++i) out[i] = (uint8_t) ((bits[i >> 5] >> (i & 31u)) & 1u);
    if ((n_vocab & 31u) != 0u) {
        const uint32_t tail_mask = (1u << (n_vocab & 31u)) - 1u;
        CHECK((bits[n_vocab >> 5] & ~tail_mask) == 0u);
    }
    return out;
}

inline void unpack_mask(const GrammarState& s, const Vocab& voc, std::vector<uint8_t>& out, bool use_cache = true) {
    std::vector<uint32_t> scratch;
    out = unpack_bits(s.fill_bitmask_view(voc, scratch, use_cache), voc.size());
}

void test_partial_utf8();
void test_utf8_walk_parity();
void test_lazy_word_bitmask_parity();
void test_self_loop_subtree_parity();
}  // namespace grammar_test
