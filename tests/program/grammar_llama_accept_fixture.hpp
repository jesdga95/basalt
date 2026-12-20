// tests/program/grammar_llama_accept_fixture.hpp - what the split grammar_llama_accept_test translation units share.
#pragma once

#ifdef NDEBUG
#undef NDEBUG
#endif

#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/schema.hpp"

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace grammar_llama_accept_test {
using namespace basalt::program::grammar;

typedef int32_t llama_token;

inline int g_grammars = 0;
inline int g_strings = 0;

inline std::shared_ptr<const Grammar> build_grammar_with_root(const std::string & grammar_str, const char * grammar_root) {
    std::string err;
    ParseOptions opt;
    opt.root = grammar_root;
    return Grammar::parse(grammar_str, err, opt);
}

inline std::shared_ptr<const Grammar> build_grammar(const std::string & grammar_str) {
    return build_grammar_with_root(grammar_str, "root");
}

inline bool test_build_grammar_fails(const std::string & grammar_str) {
    fprintf(stderr, "Testing failure for grammar: %s\n", grammar_str.c_str());
    ++g_grammars;
    return build_grammar(grammar_str) == nullptr;
}

struct token_and_piece {
    llama_token token;
    std::string piece;
};

// token() encodes a 32-bit ID as 5 bytes: a 0xff marker followed by the ID in big-endian order.
inline std::string token(llama_token id) {
    return std::string{
        static_cast<char>(0xff),
        static_cast<char>((id >> 24) & 0xff),
        static_cast<char>((id >> 16) & 0xff),
        static_cast<char>((id >> 8) & 0xff),
        static_cast<char>(id & 0xff)
    };
}

inline std::string cpt_to_utf8(uint32_t c) {
    std::string o;
    if (c < 0x80) { o += (char) c; }
    else if (c < 0x800) { o += (char) (0xC0 | (c >> 6)); o += (char) (0x80 | (c & 0x3F)); }
    else if (c < 0x10000) { o += (char) (0xE0 | (c >> 12)); o += (char) (0x80 | ((c >> 6) & 0x3F)); o += (char) (0x80 | (c & 0x3F)); }
    else { o += (char) (0xF0 | (c >> 18)); o += (char) (0x80 | ((c >> 12) & 0x3F)); o += (char) (0x80 | ((c >> 6) & 0x3F)); o += (char) (0x80 | (c & 0x3F)); }
    return o;
}

// One code point at input[offset], advancing offset; invalid_argument on malformed UTF-8.
inline uint32_t cpt_from_utf8(const std::string & s, size_t & offset) {
    unsigned char c = (unsigned char) s[offset];
    int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (len == 0 || offset + (size_t) len > s.size()) throw std::invalid_argument("invalid UTF-8");
    uint32_t v = len == 1 ? c : c & (0xFFu >> (len + 1));
    for (int k = 1; k < len; ++k) {
        unsigned char d = (unsigned char) s[offset + (size_t) k];
        if ((d & 0xC0) != 0x80) throw std::invalid_argument("invalid UTF-8");
        v = (v << 6) | (d & 0x3F);
    }
    offset += (size_t) len;
    return v;
}

// parse_tokens() parses the token encodes above and UTF-8 text.
inline std::vector<token_and_piece> parse_tokens(const std::string & input) {
    std::vector<token_and_piece> result;
    result.reserve(input.size());
    size_t offset = 0;
    while (offset < input.size()) {
        try {
            if (static_cast<unsigned char>(input[offset]) == 0xff) {
                if (offset + 5 > input.size()) {
                    throw std::runtime_error("not enough bytes for token id");
                }
                uint32_t val =
                    (static_cast<unsigned char>(input[offset + 1]) << 24) |
                    (static_cast<unsigned char>(input[offset + 2]) << 16) |
                    (static_cast<unsigned char>(input[offset + 3]) << 8)  |
                    (static_cast<unsigned char>(input[offset + 4]));
                auto piece = "<[" + std::to_string(val) + "]>";
                result.push_back({static_cast<llama_token>(val), piece});
                offset += 5;
            } else {
                uint32_t cpt = cpt_from_utf8(input, offset);
                result.push_back({0, cpt_to_utf8(cpt)});
            }
        } catch (const std::invalid_argument & /*ex*/) {
            // Silently ignore invalid UTF-8 input
            ++offset;
            result.push_back({0, cpt_to_utf8(0xFFFD)}); // replacement character
        }
    }
    return result;
}

inline bool match_string(const std::string & input, const std::shared_ptr<const Grammar> & grammar) {
    const auto parsed = parse_tokens(input);
    GrammarState state(grammar);
    for (const auto & in : parsed) {
        if (!state.accept(in.piece, in.token)) {
            return false;
        }
    }
    return state.accepting();
}

inline void test(const std::string & test_desc, const std::string & grammar_str, const std::vector<std::string> & passing_strings, const std::vector<std::string> & failing_strings) {
    fprintf(stderr, "Testing %s\n%s\n", test_desc.c_str(), grammar_str.c_str());
    fflush(stderr);
    ++g_grammars;

    auto grammar = build_grammar(grammar_str);
    assert(grammar != nullptr);

    for (const auto & test_string : passing_strings) {
        bool matched = match_string(test_string, grammar);
        if (!matched) fprintf(stderr, "    \"%s\" failed to match\n", test_string.c_str());
        assert(matched);
        ++g_strings;
    }
    for (const auto & test_string : failing_strings) {
        bool matched = match_string(test_string, grammar);
        if (matched) fprintf(stderr, "    \"%s\" incorrectly matched\n", test_string.c_str());
        assert(!matched);
        ++g_strings;
    }
}
inline void test_grammar(const std::string & test_desc, const std::string & grammar_str, const std::vector<std::string> & passing_strings, const std::vector<std::string> & failing_strings) {
    test(test_desc + ". Grammar: " + grammar_str, grammar_str, passing_strings, failing_strings);
}
inline void test_schema(const std::string & test_desc, const std::string & schema_str, const std::vector<std::string> & passing_strings, const std::vector<std::string> & failing_strings) {
    std::string err;
    std::string grammar = json_schema_to_gbnf(schema_str, err);
    assert(err.empty());
    test(test_desc + ". Schema: " + schema_str, grammar, passing_strings, failing_strings);
}


void test_json_schema();
}  // namespace grammar_llama_accept_test
