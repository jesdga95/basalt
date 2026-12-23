// tests/program/grammar_schema_pattern_test.cpp - grammar_schema_test cases: the Perl shorthand pattern
// classes (\d \D \w \W \s \S), inside and outside a character class, the negated-class forms, and the
// JSON-escape-aware string rules (a pattern matches the JSON encoding of the decoded value).
#include "grammar_schema_fixture.hpp"

namespace grammar_schema_test {
// Perl shorthand character classes, inside and outside a class, and negated classes are enforced by the
// grammar. A word boundary (\b) is a zero-width assertion GBNF cannot express, so it degrades to any
// string (and warns) rather than failing.
void test_pattern_shorthand_classes() {
    // \d: digits only
    auto d = build(R"({"type":"string","pattern":"^\\d+$"})");
    CHECK(d && ok(d, "\"123\"") && ok(d, "\"0\"") && !ok(d, "\"12a\"") && !ok(d, "\"\"") && !ok(d, "\"1 2\""));
    CHECK(pre(d, "\"12"));

    // \w: word characters [A-Za-z0-9_]
    auto w = build(R"({"type":"string","pattern":"^\\w+$"})");
    CHECK(w && ok(w, "\"abc_123\"") && !ok(w, "\"abc-123\"") && !ok(w, "\"abc 123\"") && !ok(w, "\"\""));

    // \s: ASCII whitespace (space, tab, LF, VT, FF, CR); the control members match as JSON escapes
    auto s = build(R"({"type":"string","pattern":"^\\s+$"})");
    CHECK(s && ok(s, "\" \"") && ok(s, "\"\\t\"") && ok(s, "\" \\t\\n\"") &&
          !ok(s, std::string("\"") + "\t" + "\"") && !ok(s, "\"a\"") && !ok(s, "\"\""));

    // \S: non-whitespace
    auto S = build(R"({"type":"string","pattern":"^\\S+$"})");
    CHECK(S && ok(S, "\"abc\"") && ok(S, "\"a-b\"") && !ok(S, "\"a b\"") && !ok(S, "\"\""));

    // \D: non-digit; \W: non-word
    auto D = build(R"({"type":"string","pattern":"^\\D+$"})");
    CHECK(D && ok(D, "\"abc\"") && !ok(D, "\"123\"") && !ok(D, "\"a1\""));
    auto W = build(R"({"type":"string","pattern":"^\\W+$"})");
    CHECK(W && ok(W, "\"!@#\"") && !ok(W, "\"a\"") && !ok(W, "\"a!\""));

    // a shorthand inside a character class contributes its members
    auto din = build(R"({"type":"string","pattern":"^[\\d]+$"})");
    CHECK(din && ok(din, "\"123\"") && !ok(din, "\"abc\"") && !ok(din, "\"1a\""));
    auto win = build(R"({"type":"string","pattern":"^[a\\w]+$"})");
    CHECK(win && ok(win, "\"ab1_\"") && !ok(win, "\"a-\""));

    // a hyphen beside a shorthand is a literal hyphen, not a range endpoint
    auto dash_word = build(R"({"type":"string","pattern":"^[\\w-.]+$"})");
    CHECK(dash_word && ok(dash_word, "\"foo-bar.txt\"") && ok(dash_word, "\"a_b\"") && !ok(dash_word, "\"a b\""));
    auto sign_digit = build(R"({"type":"string","pattern":"^[+-\\d]+$"})");
    CHECK(sign_digit && ok(sign_digit, "\"+\"") && ok(sign_digit, "\"-\"") && ok(sign_digit, "\"5\"") &&
          !ok(sign_digit, "\",\"") && !ok(sign_digit, "\"a\""));
    auto ws_dash = build(R"({"type":"string","pattern":"^[\\s-z]+$"})");
    CHECK(ws_dash && ok(ws_dash, "\" \"") && ok(ws_dash, "\"-\"") && !ok(ws_dash, "\"!\"") && !ok(ws_dash, "\"a\""));

    // a negated class with a shorthand inside
    auto nd = build(R"({"type":"string","pattern":"^[^\\d]+$"})");
    CHECK(nd && ok(nd, "\"abc\"") && !ok(nd, "\"1\"") && !ok(nd, "\"a1\""));

    // shorthands compose with repetition, literals and groups
    auto combo = build(R"({"type":"string","pattern":"^[0-9]{3}\\w$"})");
    // \w includes digits, so a 4th digit counts; the pattern is exactly three digits then one word character
    CHECK(combo && ok(combo, "\"123a\"") && ok(combo, "\"1234\"") && ok(combo, "\"123_\"") &&
          !ok(combo, "\"12a\"") && !ok(combo, "\"123\"") && !ok(combo, "\"12345\""));
    auto phone = build(R"({"type":"string","pattern":"^\\d{3}-\\d{4}$"})");
    CHECK(phone && ok(phone, "\"123-4567\"") && !ok(phone, "\"1234567\"") && !ok(phone, "\"12-4567\""));
    auto grp = build(R"({"type":"string","pattern":"^(abc|\\d{2})$"})");
    CHECK(grp && ok(grp, "\"abc\"") && ok(grp, "\"42\"") && !ok(grp, "\"f\"") && !ok(grp, "\"4\""));

    // two whitespace-separated words
    auto two = build(R"({"type":"string","pattern":"^\\S+\\s+\\S+$"})");
    CHECK(two && ok(two, "\"hello world\"") && !ok(two, "\"prompt\"") && !ok(two, "\"two words extra\""));

    // JSON soundness: a pattern string rule matches the JSON encoding of the decoded value, so it can
    // never cross the closing quote or admit a raw control byte (invalid JSON).
    auto items = build(R"({"type":"object","properties":{"items":{"type":"array","items":{"type":"string","pattern":"^\\S(.*\\S)?$"}}},"required":["items"],"additionalProperties":false})");
    CHECK(items && ok(items, R"({"items":["a","b"]})") && !ok(items, R"({"items":["a ","b"]})") &&
          !ok(items, R"({"items":["a ","b ","c"]})"));
    // the quote and backslash are members of \S only as their JSON escapes
    CHECK(S && ok(S, "\"a\\\"b\"") && ok(S, "\"a\\\\b\"") && !ok(S, "\"a\"b\""));
    // a raw control byte inside the string is invalid JSON and unreachable; VT matches as \u000b
    CHECK(s && !ok(s, std::string("\"") + "\n" + "\"") && ok(s, "\"\\u000b\""));
    // a negated class admits the quote as an escape, never raw
    auto neg = build(R"({"type":"string","pattern":"^[^a]+$"})");
    CHECK(neg && ok(neg, "\"\\\"\"") && ok(neg, "\"b\"") && !ok(neg, "\"a\"") && !ok(neg, "\"a\\\"\""));
    // a literal control point in the pattern matches only its JSON escape form
    auto lf = build(R"({"type":"string","pattern":"^a\u000Ab$"})");
    CHECK(lf && ok(lf, "\"a\\nb\"") && !ok(lf, std::string("\"a") + "\n" + "b\""));
    // dot is one decoded character: an escaped quote counts, a raw quote or a newline cannot appear
    auto one = build(R"({"type":"string","pattern":"^.$"})");
    CHECK(one && ok(one, "\"\\\"\"") && ok(one, "\"a\"") && !ok(one, "\"ab\"") && !ok(one, "\"\"") &&
          !ok(one, "\"\\n\""));

    // a literal backslash matches as the JSON escape \\ (two backslash bytes): the valid encoding is
    // accepted and a lone raw backslash (malformed JSON) is rejected, in every escape spelling
    auto bs = build(R"({"type":"string","pattern":"^\\\\$"})");
    CHECK(bs && ok(bs, "\"\\\\\"") && !ok(bs, "\"\\\""));
    auto bsx = build(R"({"type":"string","pattern":"^\\x5C$"})");
    CHECK(bsx && ok(bsx, "\"\\\\\"") && !ok(bsx, "\"\\\""));
    auto bsu = build(R"({"type":"string","pattern":"^\\u005C$"})");
    CHECK(bsu && ok(bsu, "\"\\\\\"") && !ok(bsu, "\"\\\""));
    // backslash followed by n is two decoded characters, not the JSON escape for a newline
    auto bsn = build(R"({"type":"string","pattern":"^\\\\n$"})");
    CHECK(bsn && ok(bsn, "\"\\\\n\"") && !ok(bsn, "\"\\n\""));

    // a class whose only members are escape-encoded keeps its grouping under a quantifier: the
    // quantifier binds to the whole encoded character, not to the final class of the escape sequence
    auto nls = build(R"({"type":"string","pattern":"^[\\n]+$"})");
    CHECK(nls && ok(nls, "\"\\n\\n\"") && !ok(nls, "\"\\nn\""));
    auto bsc = build(R"({"type":"string","pattern":"^[\\\\]*$"})");
    CHECK(bsc && ok(bsc, "\"\"") && ok(bsc, "\"\\\\\"") && !ok(bsc, "\"\\\""));
    auto c1 = build(R"({"type":"string","pattern":"^[\\x01]?$"})");
    CHECK(c1 && ok(c1, "\"\"") && ok(c1, "\"\\u0001\"") && !ok(c1, "\"\\u000\""));

    // a word boundary is unsupported: the field degrades to any string rather than fail
    auto wb = build(R"({"type":"string","pattern":"^\\bfoo\\b$"})");
    CHECK(wb && ok(wb, "\"anything\"") && ok(wb, "\"foo\"") && ok(wb, "\"bar\""));

    // a negated shorthand inside a character class has no member spelling: it degrades too
    auto ndin = build(R"({"type":"string","pattern":"^[\\D]+$"})");
    CHECK(ndin && ok(ndin, "\"123\"") && ok(ndin, "\"abc\""));
}
}  // namespace grammar_schema_test