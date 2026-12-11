// tests/program/grammar_test.cpp - GBNF parse, accept/reject, UTF-8 across tokens, clone/rewind, lazy triggers, and
// the vocabulary mask against a token-by-token check. Ends with a timing line for allows() and fill_bitmask_view().
#include "tool_form_fixture.hpp"
#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/schema.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using namespace basalt::program::grammar;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

static std::shared_ptr<const Grammar> parse(const std::string& g) {
    std::string err;
    auto p = Grammar::parse(g, err);
    if (!p) std::printf("parse error: %s\n", err.c_str());
    return p;
}

// A complete sentence of the grammar, fed byte by byte.
static bool full(const std::shared_ptr<const Grammar>& g, const std::string& text) {
    GrammarState s(g);
    for (char c : text) if (!s.accept(std::string_view(&c, 1))) return false;
    return s.accepting();
}
// Every byte is accepted (a prefix of some sentence).
static bool prefix(const std::shared_ptr<const Grammar>& g, const std::string& text) {
    GrammarState s(g);
    for (char c : text) if (!s.accept(std::string_view(&c, 1))) return false;
    return true;
}

static const char* kJson = R"(
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
array  ::= "[" ws ( value ("," ws value)* )? "]" ws
string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}) )* "\"" ws
number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws
ws     ::= | " " | "\n" [ \t]{0,20}
)";

static void test_parse() {
    std::string err;
    CHECK(!Grammar::parse("root ::= a", err) && err.find("undefined") != std::string::npos);
    CHECK(!Grammar::parse("x ::= \"a\"", err) && err.find("root") != std::string::npos);
    CHECK(!Grammar::parse("root ::= root \"a\" | \"b\"", err) && err.find("left recursion") != std::string::npos);
    CHECK(!Grammar::parse("root ::= \"a", err));
    CHECK(!Grammar::parse("root ::= [a-", err));
    CHECK(!Grammar::parse("root ::= *", err));
    CHECK(!Grammar::parse("root ::= \"a\"{3", err));
    CHECK(Grammar::parse("# comment\nroot ::= \"a\" # tail\n", err));
}

static void test_left_recursion_and_utf8() {
    std::string err;
    // Diamond DAG of 34 levels must be checked in linear time (not 2^34 DFS)
    {
        std::string gbnf = "root ::= r0\n";
        for (int i = 0; i < 34; ++i) {
            gbnf += "r" + std::to_string(i) + " ::= r" + std::to_string(i + 1) + " | r" + std::to_string(i + 1) + "\n";
        }
        gbnf += "r34 ::= \"a\"\n";
        auto g = Grammar::parse(gbnf, err);
        CHECK(g && full(g, "a") && !full(g, "b"));
    }
    // Transitive nullability indirect left recursion must be rejected
    CHECK(!Grammar::parse("root ::= a\na ::= b a \"d\" | \"x\"\nb ::= c\nc ::= | \"y\"\n", err) &&
          err.find("left recursion") != std::string::npos);
    CHECK(!Grammar::parse("root ::= a\na ::= b c a \"d\" | \"x\"\nb ::= \"1\"?\nc ::= \"2\"?\n", err) &&
          err.find("left recursion") != std::string::npos);
    // Direct unguarded cycles must be rejected
    CHECK(!Grammar::parse("root ::= root\n", err) && err.find("left recursion") != std::string::npos);
    CHECK(!Grammar::parse("root ::= a\na ::= b\nb ::= a\n", err) && err.find("left recursion") != std::string::npos);
    // Tail-recursive nullable loops (([x]*)* and ("" | "a")*) still parse and match
    {
        auto g1 = parse("root ::= ([x]*)*");
        CHECK(g1 && full(g1, "") && full(g1, "x") && full(g1, "xx") && !full(g1, "y"));
        auto g2 = parse("root ::= (\"\" | \"a\")*");
        CHECK(g2 && full(g2, "") && full(g2, "a") && full(g2, "aa") && !full(g2, "b"));
    }
    // Inverted repetition bounds must be rejected without underflow/OOM
    CHECK(!Grammar::parse("root ::= \"a\"{5,2}", err) && err.find("minimum") != std::string::npos);
    CHECK(!Grammar::parse("root ::= [0-9]{16,15}", err));
    // Optional and unbounded quantifiers (?, *, +) on large parenthesized groups must succeed
    for (const char* expr : {
             "root ::= (\"a\"{0,2000})?",
             "root ::= (\"a\"{0,2000})*",
             "root ::= (\"a\"{0,2000})+",
         }) {
        err.clear();
        auto g = Grammar::parse(expr, err);
        CHECK(g && err.empty());
        if (g) {
            CHECK(full(g, "a"));
            CHECK(full(g, "aa"));
            CHECK(!full(g, "b"));
        }
    }
    {
        auto gq = Grammar::parse("root ::= (\"a\"{0,2000})?", err);
        CHECK(gq && full(gq, ""));
        auto gs_rep = Grammar::parse("root ::= (\"a\"{0,2000})*", err);
        CHECK(gs_rep && full(gs_rep, ""));
    }
    // Chained bounded repetitions that exceed kMaxRepetition must still be rejected
    for (const char* bad_rep : {
             "root ::= (\"a\"{0,2000}){2}",
             "root ::= (\"a\"{0,2000})?{2}",
             "root ::= (\"a\"{0,50}){50}",
         }) {
        err.clear();
        CHECK(!Grammar::parse(bad_rep, err) && err.find("repetition is too large") != std::string::npos);
    }

    // Overlong, surrogate, and >U+10FFFF UTF-8 must be rejected in Grammar::parse literals & classes
    for (const char* bad : {"\xC0\xAF", "\xC1\xBF", "\xE0\x80\xAF", "\xE0\x9F\xBF", "\xED\xA0\x80", "\xED\xBF\xBF",
                            "\xF0\x80\x80\xAF", "\xF0\x8F\xBF\xBF", "\xF4\x90\x80\x80"}) {
        CHECK(!Grammar::parse(std::string("root ::= \"") + bad + "\"", err));
        CHECK(!Grammar::parse(std::string("root ::= [") + bad + "]", err));
    }
    // Valid UTF-8 boundary sequences must parse and match
    for (const char* good : {"\xC2\x80", "\xE0\xA0\x80", "\xED\x9F\xBF", "\xEE\x80\x80", "\xF0\x90\x80\x80", "\xF4\x8F\xBF\xBF"}) {
        auto g = parse(std::string("root ::= \"") + good + "\"");
        CHECK(g && full(g, good));
    }
    // Overlong UTF-8 sequences must be rejected by GrammarState::feed() (both whole and byte-by-byte)
    auto any = parse("root ::= .+");
    CHECK(any);
    if (any) {
        for (const char* bad : {"\xC0\xAF", "\xC1\xBF", "\xE0\x80\xAF", "\xE0\x9F\xBF", "\xED\xA0\x80", "\xED\xBF\xBF",
                                "\xF0\x80\x80\xAF", "\xF0\x8F\xBF\xBF", "\xF4\x90\x80\x80"}) {
            GrammarState s(any);
            CHECK(!s.allows(bad));
            CHECK(!full(any, bad));
        }
        // Partial overlong/surrogate/>U+10FFFF prefixes must fail immediately on the 2nd byte
        {
            GrammarState s(any);
            CHECK(s.accept("\xE0") && !s.allows("\x80") && !s.allows("\x9F") && s.accept("\xA0") && s.accept("\x80") && s.accepting());
        }
        {
            GrammarState s(any);
            CHECK(s.accept("\xED") && !s.allows("\xA0") && !s.allows("\xBF") && s.accept("\x9F") && s.accept("\xBF") && s.accepting());
        }
        {
            GrammarState s(any);
            CHECK(s.accept("\xF0") && !s.allows("\x80") && !s.allows("\x8F") && s.accept("\x90") && s.accept("\x80") &&
                  s.accept("\x80") && s.accepting());
        }
        {
            GrammarState s(any);
            CHECK(s.accept("\xF4") && !s.allows("\x90") && !s.allows("\xBF") && s.accept("\x8F") && s.accept("\xBF") &&
                  s.accept("\xBF") && s.accepting());
        }
        for (const char* good : {"\xC2\x80", "\xE0\xA0\x80", "\xED\x9F\xBF", "\xEE\x80\x80", "\xF0\x90\x80\x80", "\xF4\x8F\xBF\xBF"}) {
            CHECK(full(any, good));
        }
    }
}

static void test_basic() {
    auto g = parse("root ::= \"ab\" [0-9]+ (\"x\" | \"yz\")? \"!\"");
    CHECK(g);
    CHECK(full(g, "ab1!"));
    CHECK(full(g, "ab123x!"));
    CHECK(full(g, "ab9yz!"));
    CHECK(!full(g, "ab!"));
    CHECK(!prefix(g, "ac"));
    CHECK(prefix(g, "ab12y") && !full(g, "ab12y"));
    auto r = parse("root ::= \"a\"{2,3} \"b\"{2}");
    CHECK(full(r, "aabb") && full(r, "aaabb") && !full(r, "abb") && !prefix(r, "aaaa") && !full(r, "aab"));
    auto n = parse("root ::= [^a-c]+ .");
    CHECK(full(n, "xyzq") && !prefix(n, "a") && full(n, "dd\xC3\xA9"));
    auto esc = parse("root ::= \"\\x41\\u00e9\\n\"");
    CHECK(full(esc, "A\xC3\xA9\n"));
}

static void test_json() {
    auto g = parse(kJson);
    CHECK(g);
    CHECK(full(g, "{}"));
    CHECK(full(g, "{\"a\": 1, \"b\": [1, 2.5, -3e+2, true, null], \"c\": {\"d\": \"x\"}}"));
    CHECK(full(g, "{\"s\": \"a\\\"b\\n\\u00e9\"}"));
    CHECK(full(g, "{\"u\": \"\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x98\x80\"}"));
    CHECK(full(g, "[[[[]]], [], {\"k\": []}]") == false);   // root is an object
    CHECK(full(g, "{\"k\": [[[[]]], [], {\"k\": []}]}"));
    CHECK(!prefix(g, "{\"a\": 01"));
    CHECK(!prefix(g, "{\"a\": True"));
    CHECK(!prefix(g, "{\"a\": \"x\ny\"}"));
    CHECK(!prefix(g, "{'a': 1}"));
    CHECK(prefix(g, "{\"a\": 1.") && !full(g, "{\"a\": 1."));
    CHECK(!full(g, "{\"a\": 1,}"));
}

static void test_utf8_tokens() {
    auto g = parse(kJson);
    GrammarState s(g);
    CHECK(s.accept("{\"k\": \""));
    // a three-byte character split over three tokens, and one that stops mid-way
    CHECK(s.allows("\xE4"));
    CHECK(s.accept("\xE4"));
    CHECK(s.accept("\xB8"));
    CHECK(!s.accepting());
    CHECK(s.accept("\xAD\"}"));
    CHECK(s.accepting());
    GrammarState t(g);
    CHECK(!t.allows("\xC3"));                 // not inside a string
    CHECK(t.accept("{\"") && !t.allows("\xC0\x80") && !t.allows("\xFF") && !t.allows("\x80"));
    CHECK(t.allows("\xC3\xA9") && t.allows("\xF0\x9F\x98"));
    CHECK(!t.allows("\xED\xA0\x80"));         // a surrogate
    // a class that excludes the range stops a partial early
    auto ascii = parse("root ::= [a-z]+");
    GrammarState a(ascii);
    CHECK(!a.allows("\xC3"));
    auto latin = parse("root ::= [\\u00e0-\\u00ff]+");
    GrammarState l(latin);
    CHECK(l.allows("\xC3") && !l.allows("\xE4"));
}

static void test_clone_rewind() {
    auto g = parse(kJson);
    GrammarState s(g);
    CHECK(s.accept("{\"a\": "));
    GrammarState mark = s.clone();
    CHECK(s.accept("[1, 2"));
    CHECK(!s.accept("}"));                    // a failed accept leaves the state as it was
    CHECK(s.accept("]}"));
    CHECK(s.accepting());
    CHECK(!mark.accepting());
    CHECK(mark.accept("7}"));
    CHECK(mark.accepting());
    s = mark.clone();
    CHECK(s.accepting());
    s.reset();
    CHECK(!s.accepting() && s.accept("{}") && s.accepting());
}

// A small vocabulary with multi-byte, partial and JSON-shaped pieces.
static Vocab test_vocab(int32_t& eos) {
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

static std::vector<uint8_t> unpack_bits(const uint32_t* bits, size_t n_vocab) {
    std::vector<uint8_t> out(n_vocab);
    for (size_t i = 0; i < n_vocab; ++i) out[i] = (uint8_t) ((bits[i >> 5] >> (i & 31u)) & 1u);
    if ((n_vocab & 31u) != 0u) {
        const uint32_t tail_mask = (1u << (n_vocab & 31u)) - 1u;
        CHECK((bits[n_vocab >> 5] & ~tail_mask) == 0u);
    }
    return out;
}

static void unpack_mask(const GrammarState& s, const Vocab& voc, std::vector<uint8_t>& out, bool use_cache = true) {
    std::vector<uint32_t> scratch;
    out = unpack_bits(s.fill_bitmask_view(voc, scratch, use_cache), voc.size());
}

static void test_mask() {
    auto g = parse(kJson);
    int32_t eos;
    Vocab voc = test_vocab(eos);
    const char* prefixes[] = {"", "{", "{\"a\"", "{\"a\": ", "{\"a\": 1", "{\"a\": \"x", "{\"a\": \"\xE4", "{\"a\": [1,",
                              "{\"a\": tr", "{\"a\": 1.", "{}", "{\"a\": \"x\\", "{\"a\": \"x\\u0"};
    for (const char* p : prefixes) {
        GrammarState s(g);
        CHECK(s.accept(p));
        std::vector<uint8_t> mask;
        unpack_mask(s, voc, mask);
        std::vector<uint8_t> again;
        unpack_mask(s, voc, again);                  // the second call comes from the cache
        CHECK(again == mask);
        unpack_mask(s, voc, again, false);
        CHECK(again == mask);
        CHECK(mask.size() == voc.size());
        int bad = 0, allowed = 0;
        for (size_t t = 0; t < voc.size(); ++t) {
            bool want = (int32_t) t == eos ? s.accepting() : (!voc.bytes((int32_t) t).empty() && s.allows(voc.bytes((int32_t) t)));
            if ((mask[t] != 0) != want) ++bad;
            allowed += mask[t];
        }
        if (bad) std::printf("mask mismatch after '%s': %d\n", p, bad);
        CHECK(bad == 0);
        CHECK(allowed > 0);
    }
    GrammarState s(g);
    std::vector<uint8_t> mask;
    unpack_mask(s, voc, mask);
    CHECK(mask['{'] && !mask['['] && !mask['a'] && !mask[(size_t) eos]);
    CHECK(s.accept("{}"));
    unpack_mask(s, voc, mask);
    CHECK(mask[(size_t) eos] && mask[' ']);
}

// Lossless parity between cached and uncached fill_bitmask_view(), wide_uniform walk(), and allows(), plus LRU cache eviction.
static void test_mask_view_and_wide_uniform() {
    std::vector<std::string> toks;
    for (int i = 0; i < 256; ++i) toks.push_back(std::string(1, (char) i));
    for (int b = 0x80; b <= 0x9F; ++b) toks.push_back(std::string("\xE0") + (char) b);
    for (int b = 0xA0; b <= 0xBF; ++b) toks.push_back(std::string("\xED") + (char) b);
    for (int b = 0x80; b <= 0x8F; ++b) toks.push_back(std::string("\xF0") + (char) b);
    for (int b = 0x90; b <= 0xBF; ++b) toks.push_back(std::string("\xF4") + (char) b);
    for (const char* s : {"\xC0\x80", "\xC0\xAF", "\xC1\xBF", "\xE0\x80\x80", "\xE0\x82\x80", "\xE0\x9F\xBF",
                          "\xED\xA0\x80", "\xED\xBF\xBF", "\xF0\x80\x80\xAF", "\xF0\x80\x82\x80", "\xF0\x8F\xBF\xBF",
                          "\xF4\x90\x80\x80", "\xF5\x80\x80\x80",
                          "\xC2\x80", "\xC3\xA9", "\xE0\xA0", "\xE0\xA0\x80", "\xED\x9F", "\xED\x9F\xBF",
                          "\xEE\x80\x80", "\xE4\xB8", "\xE4\xB8\xAD", "\xF0\x90", "\xF0\x90\x80", "\xF0\x90\x80\x80",
                          "\xF4\x8F", "\xF4\x8F\xBF\xBF", "\xF0\x9F\x98\x80", "abc", "\"x\"", "{", "}"}) {
        toks.push_back(s);
    }
    const int32_t eos = (int32_t) toks.size();
    toks.push_back("");
    Vocab voc(toks, {eos});

    auto check_view = [&](const GrammarState& s, bool check_allows, const char* label) {
        std::vector<uint32_t> scratch1, scratch2;
        const uint32_t* v_nc = s.fill_bitmask_view(voc, scratch2, false);
        const uint32_t* v_hit = s.fill_bitmask_view(voc, scratch1, true);
        std::vector<uint8_t> m_nocache = unpack_bits(v_nc, voc.size());
        CHECK(unpack_bits(v_hit, voc.size()) == m_nocache);
        if (!check_allows) return;
        int bad = 0;
        for (size_t t = 0; t < voc.size(); ++t) {
            const bool want = (int32_t) t == eos ? s.accepting() : (!voc.bytes((int32_t) t).empty() && s.allows(voc.bytes((int32_t) t)));
            if ((m_nocache[t] != 0) != want) ++bad;
        }
        if (bad) std::printf("mask_view wide_uniform mismatch (%s): %d\n", label, bad);
        CHECK(bad == 0);
    };

    // wide_uniform == true grammars: bit-exact parity against allows() across all valid & illegal UTF-8 tokens
    auto g_any = parse("root ::= .+");
    auto g_json = parse(kJson);
    CHECK(g_any && g_any->wide_uniform());
    CHECK(g_json && g_json->wide_uniform());
    for (const char* pre : {"", "\xE0", "\xED", "\xF0", "\xF4", "\xF0\x90", "\xE4\xB8"}) {
        GrammarState s(g_any);
        CHECK(s.accept(pre));
        check_view(s, true, "wide_uniform .+");
    }
    for (const char* pre : {"", "{", "{\"a\": \"", "{\"a\": \"\xE0", "{\"a\": \"\xED", "{\"a\": \"\xF0", "{\"a\": \"\xF4"}) {
        GrammarState s(g_json);
        CHECK(s.accept(pre));
        check_view(s, true, "wide_uniform json");
    }

    // wide_uniform == false grammars: cached and uncached fill_bitmask_view match identically
    auto g_not_e = parse("root ::= [^\\u00e9]+");
    auto g_non_ascii = parse("root ::= [\\u0080-\\u08ff\\U00010000-\\U00010fff]+");
    CHECK(g_not_e && !g_not_e->wide_uniform());
    CHECK(g_non_ascii && !g_non_ascii->wide_uniform());
    for (const char* pre : {"", "\xE0", "\xC3"}) {
        GrammarState s(g_not_e);
        CHECK(s.accept(pre));
        check_view(s, false, "non_uniform not_e");
    }
    for (const char* pre : {"", "\xE0", "\xF0\x90"}) {
        GrammarState s(g_non_ascii);
        CHECK(s.accept(pre));
        check_view(s, false, "non_uniform range");
    }

    // Cache-hit view returns direct cache pointer (not scratch) and survives >32 LRU evictions
    auto g_chain = parse("root ::= [a-z]{40}");
    CHECK(g_chain);
    GrammarState st(g_chain);
    for (int step = 0; step < 40; ++step) {
        std::vector<uint32_t> sc1, sc2;
        std::vector<uint8_t> nc;
        const uint32_t* p1 = st.fill_bitmask_view(voc, sc1, true);
        const uint32_t* p2 = st.fill_bitmask_view(voc, sc2, true);
        CHECK(p1 == p2 && sc2.empty());   // second call hit cache without touching sc2
        unpack_mask(st, voc, nc, false);
        CHECK(unpack_bits(p2, voc.size()) == nc);
        CHECK(st.accept("a"));
    }
}

static void test_lazy() {
    auto g = parse("root ::= \"<c>\" [a-z]+ \"</c>\"");
    Triggers tr;
    tr.words = {"<c>"};
    GrammarState s(g, tr);
    CHECK(!s.active() && s.accepting());
    CHECK(s.accept("Hello, 123 <b"));            // free text, not a trigger
    CHECK(!s.active());
    CHECK(s.allows("anything at all"));
    CHECK(s.accept("><"));                        // "<b><": no trigger yet
    CHECK(!s.active());
    CHECK(s.accept("c"));                         // "<" "c" is still short of "<c>"
    CHECK(!s.active());
    CHECK(s.accept(">"));                         // "<c>" completes across tokens
    CHECK(s.active() && !s.accepting());
    CHECK(!s.allows("1"));
    CHECK(s.accept("abc") && s.accept("</c>"));
    CHECK(!s.active() && s.accepting());          // complete: waiting for the next trigger
    CHECK(s.accept("more text <c>x</c>"));        // a whole call inside one token
    CHECK(!s.active());
    // a trigger followed by a violation in the same token is refused
    CHECK(!s.allows("<c>1"));
    CHECK(s.accept("<c>q") && s.active());
    // a trigger token
    Triggers tt;
    tt.tokens = {42};
    GrammarState k(g, tt);
    CHECK(k.accept("<c>", 7) == true && !k.active());   // not the trigger token: the text is just text
    CHECK(k.accept("<c>", 42) && k.active());
    int32_t eos;
    Vocab voc = test_vocab(eos);
    GrammarState f(g, tr);
    std::vector<uint8_t> mask;
    unpack_mask(f, voc, mask);
    size_t sum = 0;
    for (uint8_t m : mask) sum += m;
    CHECK(sum == voc.size());                     // inactive: nothing is masked
    // Inactive lazy mask must reject tokens that fire a trigger and immediately violate the grammar.
    std::vector<std::string> lv = {"<c>1", "<c>a", ">1", ">a", "<c", "hello", ""};
    Vocab lvoc(lv, {6});
    GrammarState lw(g, tr);
    unpack_mask(lw, lvoc, mask);
    CHECK(!mask[0] && mask[1] && mask[2] && mask[3] && mask[5]);
    for (size_t id = 0; id < lvoc.size(); ++id) {
        if (id == 6) continue;
        CHECK((mask[id] != 0) == lw.allows(lvoc.bytes((int32_t) id), (int32_t) id));
    }
    CHECK(lw.accept("<c", 4) && !lw.active());
    unpack_mask(lw, lvoc, mask);
    CHECK(!mask[0] && mask[1] && !mask[2] && mask[3] && mask[5]);
    for (size_t id = 0; id < lvoc.size(); ++id) {
        if (id == 6) continue;
        CHECK((mask[id] != 0) == lw.allows(lvoc.bytes((int32_t) id), (int32_t) id));
    }
    Triggers lt;
    lt.tokens = {0, 1};
    GrammarState lts(g, lt);
    unpack_mask(lts, lvoc, mask);
    CHECK(!mask[0] && mask[1] && mask[2] && mask[5]);
}

// <[id]> / !<[id]> references: matched by token id, in the mask and in accept.
static void test_token_refs() {
    auto g = parse("root ::= <[300]> content <[301]>\ncontent ::= (!<[301]>)*");
    CHECK(g && g->elements().size() > 0);
    int32_t eos;
    std::vector<std::string> v;
    for (int i = 0; i < 256; ++i) v.push_back(std::string(1, (char) i));
    v.push_back("ab");          // 256
    while (v.size() < 300) v.push_back("x" + std::to_string(v.size()));
    v.push_back("");            // 300: a special token with no text
    v.push_back("");            // 301: another
    v.push_back("zz");          // 302
    eos = (int32_t) v.size();
    v.push_back("");
    Vocab voc(v, {eos});
    GrammarState s(g);
    std::vector<uint8_t> mask;
    unpack_mask(s, voc, mask);
    size_t n = 0;
    for (uint8_t m : mask) n += m;
    CHECK(n == 1 && mask[300]);                     // only the opener, though it has no text
    CHECK(!s.accept("<[300]>", 1) && s.accept("", 300));
    unpack_mask(s, voc, mask);
    CHECK(mask[301]);                               // the closer is allowed
    CHECK(mask[0] && mask[256] && mask[302] && !mask[(size_t) eos]);
    // every id: the mask agrees with accept (empty-text ids only count when a reference names them)
    for (size_t id = 0; id < voc.size(); ++id) {
        if ((int32_t) id == eos) continue;
        bool want = mask[id] != 0;
        bool got = s.allows(voc.bytes((int32_t) id), (int32_t) id);
        if (voc.bytes((int32_t) id).empty() && id != 301) continue;
        CHECK(want == got);
    }
    CHECK(s.accept("ab", 256) && s.accept("zz", 302) && s.accept("", 301));
    CHECK(s.accepting() && !s.accept("a", 5));
    // a token that is not the named id does not take a reference's place, whatever its text says
    GrammarState t(g);
    CHECK(!t.accept("<[300]>", 5) && !t.accept("a", 5));
    // <name> needs a resolver
    std::string err;
    CHECK(!Grammar::parse("root ::= <think> \"a\"", err) && !err.empty());
    ParseOptions opt;
    opt.token = [](std::string_view name, uint32_t& id) { if (name == "<think>") { id = 77; return true; } return false; };
    auto named = Grammar::parse("root ::= <think> \"a\"", err, opt);
    CHECK(named != nullptr);
    GrammarState u(named);
    CHECK(!u.accept("a", 5) && u.accept("<think>", 77) && u.accept("a") && u.accepting());
    CHECK(!Grammar::parse("root ::= <nope> \"a\"", err, opt));
}

// A regex trigger: the grammar starts at the first non-empty capture group (else the match), over tokens.
static void test_patterns() {
    auto g = parse("root ::= \"<c>\" [a-z]+ \"</c>\"");
    Triggers tr;
    tr.patterns = {"[\\s\\S]*?(<c>)"};
    GrammarState s(g, tr);
    CHECK(!s.active());
    CHECK(s.accept("say ", 1) && s.accept("<", 2) && !s.active());
    CHECK(s.accept("c>ab", 3) && s.active());     // the group starts at "<c>"; the text from there is replayed
    CHECK(!s.allows("1") && s.accept("c") && s.accept("</c>") && s.accepting() && !s.active());
    // no group: the match itself is where the grammar starts
    Triggers m;
    m.patterns = {"<c>"};
    GrammarState a(g, m);
    CHECK(a.accept("zz<c>q", 1) && a.active());
    // a whole-output pattern
    Triggers w;
    w.patterns = {"^hi (<c>)$"};
    GrammarState b(g, w);
    CHECK(b.accept("hi ", 1) && !b.active());
    CHECK(b.accept("<c>", 2) && b.active());
    // a bad pattern is refused up front
    Triggers bad;
    bad.patterns = {"(["};
    std::string err;
    CHECK(!bad.valid(err) && !err.empty());
    bool threw = false;
    try { GrammarState x(g, bad); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    // a token reference inside a replayed trigger sees the token ids
    auto r = parse("root ::= <[5]> \"x\"");
    Triggers rt;
    rt.patterns = {"(g)"};
    GrammarState c(r, rt);
    CHECK(!c.accept("g", 1) && !c.active());      // the trigger fires, the grammar wants token 5: refused, unchanged
    CHECK(c.accept("g", 5) && c.active() && c.accept("x") && c.accepting());
    // bounded pattern after a long inactive prefix (past tail trim) still matches across token boundaries,
    // preserves capture-group offsets and replayed token ids, and rolls back cleanly on failed fire
    auto mg = parse("root ::= \"<|message_model|>\" [a-z]+ \"<|end|>\"");
    Triggers mt;
    mt.patterns = {"<\\|message_model\\|>[^<]"};
    GrammarState ms(mg, mt);
    for (int i = 0; i < 2000; ++i) CHECK(ms.accept("hello world ", 10) && !ms.active());
    CHECK(ms.accept("<|message_model|>", 20) && !ms.active());
    CHECK(!ms.accept("1", 21) && !ms.active());   // fires on "<|message_model|>1", grammar rejects '1', rolls back
    CHECK(ms.accept("ab", 22) && ms.active());    // previous header piece survived rollback and matches now
    CHECK(ms.accept("c<|end|>", 23) && !ms.active() && ms.accepting());
    // capture group inside a bounded pattern after tail trim (lo > 0)
    Triggers cap;
    cap.patterns = {"pre_(<c>)"};
    GrammarState cs(g, cap);
    for (int i = 0; i < 400; ++i) CHECK(cs.accept("padding ", 1) && !cs.active());
    CHECK(cs.accept("pre_<", 2) && !cs.active());
    CHECK(cs.accept("c>xy", 3) && cs.active());
    CHECK(cs.accept("</c>", 4) && !cs.active());
    // token reference inside a bounded multi-token trigger after tail trim
    auto rg = parse("root ::= <[5]> <[6]> \"z\"");
    Triggers rgt;
    rgt.patterns = {"ab"};
    GrammarState rs(rg, rgt);
    for (int i = 0; i < 400; ++i) CHECK(rs.accept("----", 1) && !rs.active());
    CHECK(rs.accept("a", 5) && !rs.active());
    CHECK(!rs.accept("b", 9) && !rs.active());    // wrong id for 'b': rolls back keeping token 5's 'a'
    CHECK(rs.accept("b", 6) && rs.active() && rs.accept("z", 7) && !rs.active());
    // word-boundary pattern stays unbounded (falls back to full scan)
    auto cg = parse("root ::= \"call\" [a-z]+ \"!\"");
    Triggers wb;
    wb.patterns = {"\\bcall"};
    GrammarState ws(cg, wb);
    CHECK(ws.accept("xcall", 1) && !ws.active());
    CHECK(ws.accept(" callq", 2) && ws.active() && ws.accept("!", 3) && !ws.active());
}

// A byte sequence split across tokens: a prefix is fine while some completion can match.
static void test_partial_utf8() {
    auto g = parse("root ::= \"\xC3\xA9\" \"a\"");
    std::vector<std::string> v;
    for (int i = 0; i < 256; ++i) v.push_back(std::string(1, (char) i));
    v.push_back("\xC3\xA9");   // 256
    v.push_back("\xE2\x82");   // 257: a prefix of a euro sign
    v.push_back("\xC3\xA9" "a");
    Vocab voc(v, {});
    GrammarState s(g);
    std::vector<uint8_t> mask;
    unpack_mask(s, voc, mask);
    CHECK(mask[0xC3] && mask[256] && mask[258] && !mask[0xA9] && !mask[0xE2] && !mask[257] && !mask['a']);
    CHECK(s.accept("\xC3") && !s.accepting());
    unpack_mask(s, voc, mask);
    CHECK(mask[0xA9] && !mask[0xC3] && !mask['a']);
    CHECK(s.accept("\xA9") && s.accept("a") && s.accepting());
    // a class that takes any code point takes any lead byte; a negated class too
    auto any = parse("root ::= . [^a]");
    GrammarState t(any);
    unpack_mask(t, voc, mask);
    CHECK(mask[0xE2] && mask[257] && mask['a'] && !mask[0xA9] && !mask[0xFF]);
    CHECK(t.accept("\xE2\x82") && t.accept("\xAC") && t.accept("\xF0\x9F") && t.accept("\x98\x80") && t.accepting());
    // the same stacks with a character half read give another mask, and the cached one for the whole state is not served
    GrammarState w(any);
    unpack_mask(w, voc, mask);
    CHECK(mask['a'] && mask[0xE2] && !mask[0xA9]);
    CHECK(w.accept("\xE2"));
    unpack_mask(w, voc, mask);
    CHECK(mask[0xA9] && !mask['a'] && !mask[0xE2]);
    // a continuation byte after a finished character, or a bad lead, is refused
    GrammarState u(any);
    CHECK(!u.accept("\x80") && !u.accept("\xC0\x80") && !u.accept("\xFF"));
    // partial UTF-8 prefixes whose only completions are surrogates (0xED 0xA0..0xBF) or > U+10FFFF (0xF4 0x90..0xBF)
    // must be rejected before the dead continuation byte so masked sampling cannot deadlock
    CHECK(!u.allows("\xED\xA0") && !u.allows("\xED\xBF") && u.allows("\xED\x9F"));
    CHECK(!u.allows("\xF4\x90") && !u.allows("\xF4\xBF") && u.allows("\xF4\x8F"));
    // negated character class excluding a single non-ASCII code point (or a sub-range): lead bytes that still have
    // valid unexcluded completions must be allowed across token boundaries and in fill_bitmask_view()
    auto not_e = parse("root ::= [^\\u00e9]");
    GrammarState ne(not_e);
    CHECK(ne.allows("\xC3\xA0") && !ne.allows("\xC3\xA9"));
    CHECK(ne.allows("\xC3"));
    unpack_mask(ne, voc, mask);
    CHECK(mask[0xC3] && !mask[256]);
    CHECK(ne.accept("\xC3") && !ne.allows("\xA9") && ne.accept("\xA0") && ne.accepting());
    // negated class excluding C1 controls (0x80..0x9F): lead byte 0xC2 still allows 0xA0..0xBF
    auto not_c1 = parse("root ::= [^\\x7f-\\u009f]");
    GrammarState nc1(not_c1);
    CHECK(nc1.allows("\xC2") && nc1.accept("\xC2") && !nc1.allows("\x80") && nc1.accept("\xA0") && nc1.accepting());
    // negated class covering the entire range of lead byte 0xC3 (U+00C0..U+00FF) across two adjacent ranges must reject 0xC3
    auto not_c3 = parse("root ::= [^\\u00c0-\\u00df\\u00e0-\\u00ff]");
    GrammarState nc3(not_c3);
    CHECK(!nc3.allows("\xC3") && nc3.allows("\xC2"));
}

// Bit-exact parity between walk() / fill_bitmask_view() and allows() across all 46 illegal UTF-8 continuation prefixes,
// overlong, surrogate, >U+10FFFF, and boundary UTF-8 tokens on both wide_uniform and non-wide_uniform grammars.
static void test_utf8_walk_parity() {
    std::vector<std::string> toks;
    for (int i = 0; i < 256; ++i) toks.push_back(std::string(1, (char) i));
    // All 46 illegal 2-byte continuation prefixes & full overlong/surrogate/>U+10FFFF sequences
    for (int b = 0x80; b <= 0x9F; ++b) toks.push_back(std::string("\xE0") + (char) b);
    for (int b = 0xA0; b <= 0xBF; ++b) toks.push_back(std::string("\xED") + (char) b);
    for (int b = 0x80; b <= 0x8F; ++b) toks.push_back(std::string("\xF0") + (char) b);
    for (int b = 0x90; b <= 0xBF; ++b) toks.push_back(std::string("\xF4") + (char) b);
    for (const char* s : {"\xC0\x80", "\xC0\xAF", "\xC1\xBF", "\xE0\x80\x80", "\xE0\x82\x80", "\xE0\x9F\xBF",
                          "\xED\xA0\x80", "\xED\xBF\xBF", "\xF0\x80\x80\xAF", "\xF0\x80\x82\x80", "\xF0\x8F\xBF\xBF",
                          "\xF4\x90\x80\x80", "\xF5\x80\x80\x80",
                          "\xC2\x80", "\xC3\xA9", "\xE0\xA0", "\xE0\xA0\x80", "\xED\x9F", "\xED\x9F\xBF",
                          "\xEE\x80\x80", "\xE4\xB8", "\xE4\xB8\xAD", "\xF0\x90", "\xF0\x90\x80", "\xF0\x90\x80\x80",
                          "\xF4\x8F", "\xF4\x8F\xBF\xBF", "\xF0\x9F\x98\x80", "abc", "\"x\"", "{", "}"}) {
        toks.push_back(s);
    }
    const int32_t eos = (int32_t) toks.size();
    toks.push_back("");
    Vocab voc(toks, {eos});

    auto check_state = [&](const GrammarState& s, const char* label) {
        std::vector<uint8_t> m_nocache, m_cache;
        unpack_mask(s, voc, m_nocache, false);
        unpack_mask(s, voc, m_cache, true);
        CHECK(m_cache == m_nocache);
        int bad = 0;
        for (size_t t = 0; t < voc.size(); ++t) {
            const bool want = (int32_t) t == eos ? s.accepting() : (!voc.bytes((int32_t) t).empty() && s.allows(voc.bytes((int32_t) t)));
            if ((m_nocache[t] != 0) != want) ++bad;
        }
        if (bad) std::printf("utf8 walk parity mismatch (%s): %d\n", label, bad);
        CHECK(bad == 0);
    };

    // wide_uniform == true grammars
    auto g_any = parse("root ::= .+");
    auto g_json = parse(kJson);
    CHECK(g_any && g_any->wide_uniform());
    CHECK(g_json && g_json->wide_uniform());
    for (const char* pre : {"", "\xE0", "\xED", "\xF0", "\xF4", "\xF0\x90", "\xE4\xB8"}) {
        GrammarState s(g_any);
        CHECK(s.accept(pre));
        check_state(s, "wide_uniform .+");
    }
    for (const char* pre : {"", "{", "{\"a\": \"", "{\"a\": \"\xE0", "{\"a\": \"\xED", "{\"a\": \"\xF0", "{\"a\": \"\xF4"}) {
        GrammarState s(g_json);
        CHECK(s.accept(pre));
        check_state(s, "wide_uniform json");
    }

    // wide_uniform == false grammars (distinct non-ASCII classes)
    auto g_not_e = parse("root ::= [^\\u00e9]+");
    auto g_non_ascii = parse("root ::= [\\u0080-\\u08ff\\U00010000-\\U00010fff]+");
    CHECK(g_not_e && !g_not_e->wide_uniform());
    CHECK(g_non_ascii && !g_non_ascii->wide_uniform());
    for (const char* pre : {"", "\xE0", "\xED", "\xF0", "\xF4", "\xC3"}) {
        GrammarState s(g_not_e);
        CHECK(s.accept(pre));
        check_state(s, "non_uniform not_e");
    }
    for (const char* pre : {"", "\xE0", "\xF0", "\xF0\x90"}) {
        GrammarState s(g_non_ascii);
        CHECK(s.accept(pre));
        check_state(s, "non_uniform range");
    }

    // Grammar with >256 character equivalence classes (max_flat_sets == 0 overflow path in walk_range)
    {
        std::string gbnf = "root ::= (";
        for (int k = 0; k < 260; ++k) {
            if (k > 0) gbnf += " | ";
            char buf[32];
            std::snprintf(buf, sizeof buf, "\"\\u%04x\"", 0x0100 + k * 2);
            gbnf += buf;
        }
        gbnf += " | [a-z])+";
        auto g_many = parse(gbnf);
        CHECK(g_many && g_many->class_count() > 256);
        GrammarState s(g_many);
        check_state(s, "overflow_classes root");
        CHECK(s.accept("a"));
        check_state(s, "overflow_classes after a");
    }
}

// Bit-exact parity between the inactive lazy word-trigger fast-path and token-by-token allows() across
// multi-token boundary overlaps, self-containing tokens, nested/repeated prefixes, UTF-8 triggers,
// combined word+token triggers, duplicate-text tokens, non-empty end_ids, and LRU cache eviction.
static void test_lazy_word_bitmask_parity() {
    auto check_inactive_parity = [](const GrammarState& s, const Vocab& voc, const char* label) {
        CHECK(!s.active());
        std::vector<uint32_t> sc1, sc2, sc_nc;
        const uint32_t* p1 = s.fill_bitmask_view(voc, sc1, true);
        const uint32_t* p2 = s.fill_bitmask_view(voc, sc2, true);
        const uint32_t* pnc = s.fill_bitmask_view(voc, sc_nc, false);
        const std::vector<uint8_t> m1 = unpack_bits(p1, voc.size());
        const std::vector<uint8_t> m2 = unpack_bits(p2, voc.size());
        const std::vector<uint8_t> mnc = unpack_bits(pnc, voc.size());
        CHECK(m1 == m2);
        CHECK(m1 == mnc);
        int bad = 0;
        for (size_t id = 0; id < voc.size(); ++id) {
            const bool want = s.allows(voc.bytes((int32_t) id), (int32_t) id);
            if ((m1[id] != 0) != want) {
                ++bad;
                if (bad <= 5) {
                    std::printf("lazy word parity mismatch (%s) id=%zu got=%u want=%d\n",
                                label, id, (unsigned) m1[id], (int) want);
                }
            }
        }
        CHECK(bad == 0);
    };

    // 1. Case A boundary match overriding Case B self-contained match in BOTH directions:
    //    - "><c>a" fails self-contained ("<c>a") but succeeds with tail "<c" ("<c><c>a")
    //    - "><c>ok" succeeds self-contained ("<c>ok") but fails with tail "<c" ("<c><c>ok")
    {
        auto g = parse("root ::= \"<c><c>a\" | \"<c>ok\"");
        Triggers tr;
        tr.words = {"<c>"};
        std::vector<std::string> toks = {
            "<", "c", ">", "<c", "c>", "<c>", "><c>a", "><c>ok", ">ok", ">1", "<c>a", "<c>ok",
            "<c><c>a", "<c><c>ok", "hello", ""
        };
        Vocab voc(toks, {15});
        GrammarState s(g, tr);
        check_inactive_parity(s, voc, "caseA_vs_caseB empty");
        // Verify zero-overlap cache hit returns direct pointer without populating scratch
        {
            std::vector<uint32_t> sc_a, sc_b;
            const uint32_t* pa = s.fill_bitmask_view(voc, sc_a, true);
            const uint32_t* pb = s.fill_bitmask_view(voc, sc_b, true);
            CHECK(pa == pb && sc_b.empty());
        }
        CHECK(s.accept("hi <") && !s.active());
        check_inactive_parity(s, voc, "caseA_vs_caseB <");
        CHECK(s.accept("c") && !s.active());
        check_inactive_parity(s, voc, "caseA_vs_caseB <c");
        std::vector<uint8_t> m;
        unpack_mask(s, voc, m);
        CHECK(m[6] && !m[7]);   // "><c>a" allowed via boundary; "><c>ok" rejected via boundary
    }

    // 2. Repeated-prefix & overlapping/nested multi-word triggers (including empty word)
    {
        auto g = parse("root ::= \"aaa\" [0-9]+ | \"abcd\" [x-z]+ | \"ab\" [A-Z]+ | \"bc\" [0-9]+");
        Triggers tr;
        tr.words = {"", "aaa", "ab", "abc", "abcd", "bc"};
        std::vector<std::string> toks = {
            "a", "aa", "aaa", "a1", "aa1", "aX", "aaX", "b", "b1", "bX", "bc", "bc1", "bcX",
            "bcd", "bcd1", "bcdx", "c", "c1", "cX", "cd", "cd1", "cdx", "d", "d1", "dx",
            "ab", "ab1", "abX", "abc", "abc1", "abcd", "abcdx", "abcd1", "xab", "xbc1", "xaaa1", ""
        };
        Vocab voc(toks, {(int32_t) (toks.size() - 1)});
        for (const char* tail : {"", "a", "aa", "b", "xa", "xaa", "xb", "z"}) {
            GrammarState s(g, tr);
            if (*tail) CHECK(s.accept(tail) && !s.active());
            check_inactive_parity(s, voc, tail);
        }
        // Multi-word with overlapping nested suffixes without premature activation:
        // tail "ab" matches "abcd" (p=0, rem="cd") and "bc" (p=1, rem="c"); tail "abc" matches "abcd" (p=0, rem="d")
        // and "bcd" (p=1, rem="d") when "bc" is not a trigger.
        auto g2 = parse("root ::= \"abcd\" [x-z]+ | \"bcd\" [0-9]+ | \"aaa\" [0-9]+");
        Triggers tr2;
        tr2.words = {"abcd", "bcd", "aaa"};
        for (const char* tail : {"", "a", "aa", "ab", "abc", "b", "xab", "xabc"}) {
            GrammarState s(g2, tr2);
            if (*tail) CHECK(s.accept(tail) && !s.active());
            check_inactive_parity(s, voc, tail);
        }
        auto g3 = parse("root ::= \"abcd\" [x-z]+ | \"bc\" [0-9]+");
        Triggers tr3;
        tr3.words = {"abcd", "bc"};
        for (const char* tail : {"", "a", "ab", "b", "xab"}) {
            GrammarState s(g3, tr3);
            if (*tail) CHECK(s.accept(tail) && !s.active());
            check_inactive_parity(s, voc, tail);
        }
    }

    // 3. Single-byte trigger mixed with multi-byte trigger
    {
        auto g = parse("root ::= \"{\" [0-9]+ \"}\" | \"<go>\" [a-z]+");
        Triggers tr;
        tr.words = {"{", "<go>"};
        std::vector<std::string> toks = {
            "{", "{1", "{a", "<", "g", "o", ">", "o>a", "o>1", "o>{1", "o>{a", ">a", ">1",
            "<go>a", "<go>1", "<go>{1", "x{1", "x{a", ""
        };
        Vocab voc(toks, {(int32_t) (toks.size() - 1)});
        for (const char* tail : {"", "<", "<g", "<go", "xx<g", "hello"}) {
            GrammarState s(g, tr);
            if (*tail) CHECK(s.accept(tail) && !s.active());
            check_inactive_parity(s, voc, tail);
        }
    }

    // 4. UTF-8 trigger word split mid-codepoint + valid/partial/illegal UTF-8 suffixes (wide_uniform & non-wide_uniform)
    {
        auto g_uni = parse("root ::= \"<tag>\" [^\"]+");
        auto g_non = parse("root ::= \"<tag>\" [^\\u00e9]+");
        CHECK(g_uni && g_uni->wide_uniform());
        CHECK(g_non && !g_non->wide_uniform());
        Triggers tr_ascii;
        tr_ascii.words = {"<tag>"};
        std::vector<std::string> utoks = {
            "ag>a", "ag>\"", "ag>\xC3\xA9", "ag>\xE4\xB8\xAD", "ag>\xE4\xB8",
            "ag>\xED\xA0\x80", "ag>\xF4\x90\x80\x80", "ag>\xC0\xAF", "ag>\xF0\x9F\x98\x80",
            ">a", ">\"", ">\xC3\xA9", ">\xC3", ">\xE4\xB8\xAD", ">\xED\xA0", ">\xF0\x9F",
            "<tag>a", "<tag>\"", "<tag>\xC3\xA9", "<tag>\xED\xA0\x80", "plain", ""
        };
        Vocab uvoc(utoks, {(int32_t) (utoks.size() - 1)});
        for (const char* tail : {"", "<", "<t", "<ta", "<tag"}) {
            GrammarState s1(g_uni, tr_ascii);
            if (*tail) CHECK(s1.accept(tail) && !s1.active());
            check_inactive_parity(s1, uvoc, "utf8_uni");
            GrammarState s2(g_non, tr_ascii);
            if (*tail) CHECK(s2.accept(tail) && !s2.active());
            check_inactive_parity(s2, uvoc, "utf8_non");
        }

        const std::string w = "<\xEF\xBD\x9C" "DSML>";
        auto g_dsml = parse("root ::= \"" + w + "\" [^\"]+");
        auto g_dsml_non = parse("root ::= \"" + w + "\" [^\\u00e9]+");
        CHECK(g_dsml && g_dsml_non);
        Triggers tr;
        tr.words = {w};
        std::vector<std::string> toks = {
            "\x9C" "DSML>a", "\x9C" "DSML>\"", "\x9C" "DSML>\xC3\xA9", "\x9C" "DSML>\xE4\xB8\xAD",
            "\x9C" "DSML>\xE4\xB8", "\x9C" "DSML>\xED\xA0\x80", "\x9C" "DSML>\xF4\x90\x80\x80",
            "\x9C" "DSML>\xC0\xAF", "\x9C" "DSML>\xF0\x9F\x98\x80",
            ">a", ">\"", ">\xC3\xA9", ">\xC3", ">\xE4\xB8\xAD", ">\xED\xA0", ">\xF0\x9F",
            w + "a", w + "\"", w + "\xC3\xA9", w + "\xED\xA0\x80", "plain", ""
        };
        Vocab voc(toks, {(int32_t) (toks.size() - 1)});
        const std::string tails[] = {"", "<", "<\xEF", "<\xEF\xBD", "<\xEF\xBD\x9C", "<\xEF\xBD\x9C" "DSML"};
        for (const std::string& tail : tails) {
            GrammarState s1(g_dsml, tr);
            if (!tail.empty()) CHECK(s1.accept(tail) && !s1.active());
            check_inactive_parity(s1, voc, "utf8_dsml");
            GrammarState s2(g_dsml_non, tr);
            if (!tail.empty()) CHECK(s2.accept(tail) && !s2.active());
            check_inactive_parity(s2, voc, "utf8_dsml_non");
        }
        // Trigger word itself ending mid-UTF-8 code point
        auto g_mid = parse("root ::= \"<\xE4\xB8\xAD\" [a-z]+");
        Triggers tr_mid;
        tr_mid.words = {"<\xE4\xB8"};
        std::vector<std::string> mtoks = {
            "\xB8", "\xB8\xAD", "\xB8\xAD" "a", "\xB8\xAD" "1", "\xB8\x80", "\xB8" "a",
            "<\xE4\xB8\xAD" "a", "<\xE4\xB8\xAD" "1", "<\xE4\xB8\x80", ""
        };
        Vocab mvoc(mtoks, {(int32_t) (mtoks.size() - 1)});
        for (const char* tail : {"", "<", "<\xE4"}) {
            GrammarState sm(g_mid, tr_mid);
            if (*tail) CHECK(sm.accept(tail) && !sm.active());
            check_inactive_parity(sm, mvoc, "utf8_mid_word");
        }
    }

    // 5. Combined word+token triggers, duplicate-text tokens, non-empty end_ids, and Token elements in root_set()
    {
        auto g_mix = parse("root ::= <[0]> | \"<c>\" [a-z]+");
        auto g_tok_only = parse("root ::= <[0]>");
        Triggers tr;
        tr.words = {"<c>"};
        tr.tokens = {0, 2};   // id 0 allowed by <[0]> (even though bytes ">1" fail "<c>>1"); id 2 fails <[0]> (even though ">a" passes "<c>>a")
        std::vector<std::string> toks = {
            ">1",      // 0: trigger token (allowed via <[0]>)
            ">1",      // 1: duplicate text, NOT trigger token (word-triggered -> fails)
            ">a",      // 2: trigger token (rejected by root)
            ">a",      // 3: duplicate text, NOT trigger token (word-triggered -> allowed)
            ">1",      // 4: non-empty end_id (omitted from Vocab::nodes_, must still be boundary-checked!)
            "><c>a",   // 5: non-empty end_id (Case B fails, Case A with "<c" fails)
            "<c>1",    // 6: non-empty end_id (Case B fails)
            "<c>a",    // 7: normal self-passing
            "hello",   // 8
            ""         // 9: normal empty eos
        };
        Vocab voc(toks, {4, 5, 6, 9});
        for (const auto& gr : {g_mix, g_tok_only}) {
            GrammarState s(gr, tr);
            check_inactive_parity(s, voc, "mix_empty");
            CHECK(s.accept("<c") && !s.active());
            check_inactive_parity(s, voc, "mix_boundary");
        }
        // Non-empty end_id is the ONLY token matching boundary suffix (sub_root == 0 in trie)
        std::vector<std::string> end_only_toks = {">1", ">a", "hello", ""};
        Vocab end_only_voc(end_only_toks, {0, 1, 3});
        Triggers tr_w;
        tr_w.words = {"<c>"};
        GrammarState se(parse("root ::= \"<c>\" [a-z]+"), tr_w);
        CHECK(se.accept("<c") && !se.active());
        check_inactive_parity(se, end_only_voc, "non_empty_end_only");
    }

    // 6. Empty Vocab and LRU eviction across >4 distinct Vocabs sharing one Arena
    {
        auto g = parse("root ::= \"<c>\" [a-z]+");
        Triggers tr;
        tr.words = {"<c>"};
        GrammarState s(g, tr);
        Vocab empty_voc({}, {});
        std::vector<uint32_t> sc;
        (void) s.fill_bitmask_view(empty_voc, sc, true);
        CHECK(sc.empty());
        std::vector<Vocab> vocs;
        for (int k = 0; k < 6; ++k) {
            std::vector<std::string> tv = {
                "<c>a", "<c>" + std::to_string(k), ">a", ">" + std::to_string(k), "x" + std::to_string(k), ""
            };
            vocs.emplace_back(std::move(tv), std::vector<int32_t>{5});
        }
        for (int k = 0; k < 6; ++k) check_inactive_parity(s, vocs[(size_t) k], "lru_empty");
        CHECK(s.accept("<c") && !s.active());
        for (int k = 5; k >= 0; --k) check_inactive_parity(s, vocs[(size_t) k], "lru_boundary");
    }
}

static double now_us() {
    using namespace std::chrono;
    return (double) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1000.0;
}

// A synthetic vocabulary of the real size: byte tokens, words with and without a leading space, digits, punctuation
// runs and multi-byte characters.
static std::vector<std::string> bench_vocab(size_t n) {
    std::vector<std::string> v;
    for (int i = 0; i < 256; ++i) v.push_back(std::string(1, (char) i));
    uint64_t x = 88172645463325252ull;
    auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
    const char* punct[] = {"\"", "\":", "\",", "{\"", "\"}", "},", "],", "\\n", "\\\"", "://", "=>", "();", "\n\n", "  ", "    "};
    while (v.size() < n) {
        std::string t;
        uint64_t k = rnd() % 100;
        if (k < 60) {
            if (rnd() % 2) t += ' ';
            size_t len = 2 + rnd() % 8;
            for (size_t i = 0; i < len; ++i) t += (char) ('a' + rnd() % 26);
        } else if (k < 70) {
            size_t len = 1 + rnd() % 4;
            for (size_t i = 0; i < len; ++i) t += (char) ('0' + rnd() % 10);
        } else if (k < 85) {
            t = punct[rnd() % 15];
        } else {
            size_t len = 1 + rnd() % 3;
            for (size_t i = 0; i < len; ++i) {
                uint32_t cp = 0x4E00 + (uint32_t) (rnd() % 20000);
                t += (char) (0xE0 | (cp >> 12));
                t += (char) (0x80 | ((cp >> 6) & 0x3F));
                t += (char) (0x80 | (cp & 0x3F));
            }
        }
        v.push_back(t);
    }
    return v;
}

// BASALT_GRAMMAR_VOCAB names a file of (u32 length, bytes) records, one per token id, for a run on the real vocabulary;
// BASALT_GRAMMAR_END is the end token's id.
static bool load_vocab(const char* path, std::vector<std::string>& out) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    uint32_t n;
    while (std::fread(&n, sizeof n, 1, f) == 1) {
        std::string t(n, '\0');
        if (n && std::fread(&t[0], 1, n, f) != n) break;
        out.push_back(std::move(t));
    }
    std::fclose(f);
    return !out.empty();
}

static void bench() {
    std::vector<std::string> tokens;
    const char* vpath = std::getenv("BASALT_GRAMMAR_VOCAB");
    const char* eos = std::getenv("BASALT_GRAMMAR_END");
    bool real = vpath && load_vocab(vpath, tokens);
    if (!real) tokens = bench_vocab(248320);
    const size_t N = tokens.size();
    std::printf("bench grammar: %s vocabulary, %zu tokens\n", real ? "real" : "synthetic", N);
    Vocab voc(std::move(tokens), {eos ? std::atoi(eos) : 0});
    auto g = parse(kJson);
    std::string err;
    auto tools = Grammar::parse(tool_call_gbnf(R"([{"name":"f","parameters":{"properties":{"text":{"type":"string"},"n":{"type":"integer"},"obj":{"type":"object","properties":{"k":{"type":"string"}}}},"required":["text"]}}])", {}, err), err);
    struct Case { const char* where; std::shared_ptr<const Grammar> g; const char* text; } cases[] = {
        {"json, start of an object", g, "{"},
        {"json, inside a string value", g, "{\"key\": \"some text"},
        {"json, inside a nested array of objects", g, "{\"a\": [{\"b\": [1, 2, {\"c\": \"x"},
        {"tool call, inside a string parameter", tools, "<tool_call>\n<function=f>\n<parameter=text>\nhello wor"},
        {"tool call, inside an integer parameter", tools, "<tool_call>\n<function=f>\n<parameter=text>\nhi\n</parameter>\n<parameter=n>\n12"},
        {"tool call, between parameters", tools, "<tool_call>\n<function=f>\n<parameter=text>\nhi\n</parameter>\n"},
    };
    for (const Case& c : cases) {
        GrammarState s(c.g);
        s.accept(c.text);
        const int reps = 2000;
        double t0 = now_us();
        int ok = 0;
        for (int i = 0; i < reps; ++i) ok += s.allows(" the") ? 1 : 0;
        double allows_us = (now_us() - t0) / reps;
        std::vector<uint32_t> scratch;
        s.fill_bitmask_view(voc, scratch, false);     // first call builds the memo tables
        double best = 1e18, cached = 1e18;
        size_t allowed = 0;
        const size_t n_words = GrammarState::bitmask_words(N);
        const uint32_t* bits = nullptr;
        for (int i = 0; i < 5; ++i) {
            double a = now_us();
            bits = s.fill_bitmask_view(voc, scratch, false);
            best = (std::min)(best, now_us() - a);
        }
        s.fill_bitmask_view(voc, scratch, true);
        for (int i = 0; i < 5; ++i) {
            double a = now_us();
            bits = s.fill_bitmask_view(voc, scratch, true);
            cached = (std::min)(cached, now_us() - a);
        }
        for (size_t w = 0; w < n_words; ++w) {
            uint32_t m = bits[w];
            while (m) { m &= m - 1u; ++allowed; }
        }
        std::printf("bench grammar: %-40s allows(1 token) %.2f us (%d/%d)  fill_bitmask(%zu tokens) %.2f ms, repeated position %.3f ms  allowed %zu\n",
                    c.where, allows_us, ok, reps, N, best / 1000.0, cached / 1000.0, allowed);
    }
}

static void test_forced_prefix_and_longest_match() {
    // Vocab::longest_match: greedy longest match over DFS-preorder trie, excluding end tokens
    {
        std::vector<std::string> toks = {"a", "ab", "abcd", "c", "\xC3\xA9", ""};
        Vocab voc(toks, {5});
        size_t len = 99;
        CHECK(voc.longest_match("", len) == -1 && len == 0);
        CHECK(voc.longest_match("z", len) == -1 && len == 0);
        CHECK(voc.longest_match("a", len) == 0 && len == 1);
        CHECK(voc.longest_match("abc", len) == 1 && len == 2);     // "abcd" does not match; falls back to "ab"
        CHECK(voc.longest_match("abcdx", len) == 2 && len == 4);
        CHECK(voc.longest_match("\xC3\xA9z", len) == 4 && len == 2);
    }
    // Literal prefix, branch point, accepting stop, and immutability
    {
        auto g = parse(R"(root ::= "{\"key\":" [0-9]+ "}")");
        GrammarState s(g);
        CHECK(s.forced_prefix() == "{\"key\":");
        CHECK(s.forced_prefix(3) == "{\"k");                       // respects max_bytes
        CHECK(s.forced_prefix() == "{\"key\":");                   // state unchanged
        CHECK(s.accept("{\"key\":"));
        CHECK(s.forced_prefix().empty());                          // [0-9]+ is not a single codepoint
        CHECK(s.accept("42"));
        CHECK(s.forced_prefix().empty());                          // can continue with [0-9] OR "}"
        CHECK(s.accept("}"));
        CHECK(s.accepting() && s.forced_prefix().empty());         // accepting state stops immediately
    }
    // Common prefix across multiple alternatives (compressed FSM factoring)
    {
        auto g = parse(R"(root ::= "<function=search_web>" | "<function=search_docs>")");
        GrammarState s(g);
        CHECK(s.forced_prefix() == "<function=search_");
        CHECK(s.accept("<function=search_w"));
        CHECK(s.forced_prefix() == "eb>");
    }
    // Multi-byte UTF-8: never splits a codepoint at max_bytes; empty while mid-codepoint
    {
        auto g = parse("root ::= \"caf\xC3\xA9\" [0-9]");
        GrammarState s(g);
        CHECK(s.forced_prefix() == "caf\xC3\xA9");
        CHECK(s.forced_prefix(4) == "caf");                        // 3 + 2 > 4: stops before U+00E9
        CHECK(s.forced_prefix(5) == "caf\xC3\xA9");
        CHECK(s.accept("caf\xC3"));
        CHECK(s.forced_prefix().empty());                          // mid-UTF-8 codepoint
        CHECK(s.accept("\xA9"));
        CHECK(s.forced_prefix().empty());
    }
    // Infinite cyclic grammar is strictly bounded by max_bytes
    {
        auto g = parse("root ::= \"ab\" root");
        GrammarState s(g);
        CHECK(s.forced_prefix(7) == "abababa");
    }
    // Wildcard, negated class, optional, lazy inactive, and dead states return empty
    {
        CHECK(GrammarState(parse("root ::= . \"a\"")).forced_prefix().empty());
        CHECK(GrammarState(parse("root ::= [^a] \"b\"")).forced_prefix().empty());
        CHECK(GrammarState(parse("root ::= \"a\"?")).forced_prefix().empty());
        Triggers tr;
        tr.words = {"<go>"};
        GrammarState lazy(parse("root ::= \"<go>ok\""), tr);
        CHECK(!lazy.active() && lazy.forced_prefix().empty());
        CHECK(lazy.accept("<go>") && lazy.active() && lazy.forced_prefix() == "ok");
    }
    // forced_token: exact <[id]> requirement (including shared token across alternatives)
    {
        auto g = parse("root ::= (<[42]> \"a\" | <[42]> \"b\") (<[7]> | <[8]>) !<[9]>");
        GrammarState s(g);
        int32_t tid = -1;
        CHECK(s.forced_token(tid) && tid == 42);
        CHECK(s.forced_prefix().empty());
        CHECK(s.accept("", 42));
        CHECK(!s.forced_token(tid));
        CHECK(s.accept("a"));
        CHECK(!s.forced_token(tid));                               // choice between 7 and 8
        CHECK(s.accept("", 7));
        CHECK(!s.forced_token(tid));                               // TokenNot is not uniquely forced
        auto opt = parse("root ::= <[42]>?");
        CHECK(!GrammarState(opt).forced_token(tid));               // accepting state is not forced
    }
}

int run_grammar_test() {
    set_test_tool_form();
    test_parse();
    test_left_recursion_and_utf8();
    test_basic();
    test_json();
    test_utf8_tokens();
    test_clone_rewind();
    test_mask();
    test_mask_view_and_wide_uniform();
    test_lazy();
    test_token_refs();
    test_patterns();
    test_partial_utf8();
    test_utf8_walk_parity();
    test_lazy_word_bitmask_parity();
    test_forced_prefix_and_longest_match();
    if (std::getenv("BASALT_GRAMMAR_BENCH")) bench();
    if (g_fail) { std::printf("grammar_test: %d failures\n", g_fail); return 1; }
    std::printf("grammar_test: ok\n");
    return 0;
}
