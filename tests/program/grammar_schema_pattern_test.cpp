// tests/program/grammar_schema_pattern_test.cpp - grammar_schema_test cases: the Perl shorthand pattern
// classes (\d \D \w \W \s \S), inside and outside a character class, the negated-class forms, and the
// JSON-escape-aware string rules (a pattern matches the JSON encoding of the decoded value).
#include "grammar_schema_fixture.hpp"

namespace grammar_schema_test {
// Perl shorthand character classes, including negated forms inside classes, are enforced by the grammar.
// A word boundary (\b) is a zero-width assertion GBNF cannot express, so it degrades to any string (and warns).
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

    // Negated shorthand inside a class is a set complement, including when the class itself is negated.
    auto ndin = build(R"({"type":"string","pattern":"^[\\D]+$"})");
    CHECK(ndin && ok(ndin, "\"abc\"") && !ok(ndin, "\"123\"") && !ok(ndin, "\"a1\""));
    auto ndin_negated = build(R"({"type":"string","pattern":"^[^\\D]+$"})");
    CHECK(ndin_negated && ok(ndin_negated, "\"123\"") && !ok(ndin_negated, "\"abc\"") &&
          !ok(ndin_negated, "\"a1\""));
    auto nwin = build(R"({"type":"string","pattern":"^[\\W]+$"})");
    CHECK(nwin && ok(nwin, "\"!@#\"") && !ok(nwin, "\"abc\"") && !ok(nwin, "\"a!\""));
    auto nsin = build(R"({"type":"string","pattern":"^[\\S]+$"})");
    CHECK(nsin && ok(nsin, "\"abc\"") && !ok(nsin, "\"a b\""));
    auto any = build(R"({"type":"string","pattern":"^[\\s\\S]+$"})");
    CHECK(any && ok(any, "\"a\"") && ok(any, "\" \"") && ok(any, "\"\\t\"") && !ok(any, "\"\""));

    // Fully anchored alternatives keep their own full-string semantics, including an empty alternative.
    auto alternatives = build(R"({"type":"string","pattern":"^foo$|^bar$|^$"})");
    CHECK(alternatives && ok(alternatives, "\"foo\"") && ok(alternatives, "\"bar\"") &&
          ok(alternatives, "\"\"") && !ok(alternatives, "\"foobar\"") && !ok(alternatives, "\"baz\""));

    // The URL shape emitted by the T3 tools: empty, one non-whitespace character, or non-whitespace at both ends.
    auto t3_url = build(R"({"type":"string","pattern":"^\\S[\\s\\S]*\\S$|^\\S$|^$"})");
    CHECK(t3_url && ok(t3_url, "\"\"") && ok(t3_url, "\"a\"") && ok(t3_url, "\"ab\"") &&
          ok(t3_url, "\"a b\"") && ok(t3_url, "\"a\\nb\"") && !ok(t3_url, "\" \"") &&
          !ok(t3_url, "\" a\"") && !ok(t3_url, "\"a \"") && !ok(t3_url, "\"  \""));

    std::string err;
    const std::string tools = R"([{"name":"preview_open","parameters":{"type":"object","properties":{"url":{"type":"string","pattern":"^\\S[\\s\\S]*\\S$|^\\S$|^$"}},"required":["url"]} }])";
    const ToolForm saved = tool_form();
    ToolForm json_form;
    json_form.call_open = "[TOOL_CALLS]";
    json_form.fn_mid = "[ARGS]";
    json_form.json_args = true;
    json_form.trigger = "[TOOL_CALLS]";
    set_tool_form(json_form);
    const std::string tool_gbnf = tool_call_gbnf(tools, ToolGrammarOptions{}, err);
    auto tool = Grammar::parse(tool_gbnf, err);
    set_tool_form(saved);
    const std::string head = "[TOOL_CALLS]preview_open[ARGS]";
    CHECK(tool && call_ok(tool, head + "{\"url\":\"https://example.com\"}") &&
          !call_ok(tool, head + "{\"url\":\" \"}"));

    // ECMA-262 escapes supported outside and inside character classes.
    auto slash = build(R"({"type":"string","pattern":"^https?:\\/\\/\\S+$"})");
    CHECK(slash && ok(slash, "\"https://example.com\"") && !ok(slash, "\"http:example.com\""));
    auto cls_meta = build(R"({"type":"string","pattern":"^[\\w\\.\\-\\/\\^]+$"})");
    CHECK(cls_meta && ok(cls_meta, "\"a_1.-/^\"") && !ok(cls_meta, "\"a b\""));
    auto ctrl_esc = build(R"({"type":"string","pattern":"^\\f\\v\\0$"})");
    CHECK(ctrl_esc && ok(ctrl_esc, "\"\\f\\u000b\\u0000\"") && !ok(ctrl_esc, "\"fv0\""));
    auto cls_bs = build(R"({"type":"string","pattern":"^[\\b\\f\\v]+$"})");
    CHECK(cls_bs && ok(cls_bs, "\"\\b\\f\\u000b\"") && !ok(cls_bs, "\"bfv\""));
    // \0 followed by a digit is octal (unsupported) and degrades rather than misparsing.
    auto oct = build(R"({"type":"string","pattern":"^\\01$"})");
    CHECK(oct && ok(oct, "\"anything\""));

    // Unanchored and partially anchored patterns follow JSON Schema (ECMA-262) substring semantics
    // while keeping JSON string soundness (raw quotes and control bytes are never reachable).
    auto sub = build(R"({"type":"string","pattern":"[0-9]+"})");
    CHECK(sub && ok(sub, "\"123\"") && ok(sub, "\"abc123def\"") && ok(sub, "\"a\\\"1b\"") &&
          !ok(sub, "\"abc\"") && !ok(sub, "\"\"") && !ok(sub, std::string("\"a") + "\n" + "1\""));
    auto sub_ws = build(R"({"type":"string","pattern":"\\S"})");
    CHECK(sub_ws && ok(sub_ws, "\"a\"") && ok(sub_ws, "\"  a  \"") && !ok(sub_ws, "\"\"") && !ok(sub_ws, "\"   \""));
    auto start_only = build(R"({"type":"string","pattern":"^foo"})");
    CHECK(start_only && ok(start_only, "\"foo\"") && ok(start_only, "\"foobar\"") && !ok(start_only, "\"barfoo\""));
    auto prefix_ses = build(R"({"type":"string","pattern":"^ses"})");
    CHECK(prefix_ses && ok(prefix_ses, "\"ses012\"") && !ok(prefix_ses, "\"xses\"") &&
          ok(prefix_ses, "\"ses\\n1\"") && !ok(prefix_ses, std::string("\"ses") + "\n" + "1\""));
    auto prefix_art = build(R"({"type":"string","pattern":"^art_"})");
    CHECK(prefix_art && ok(prefix_art, "\"art_012\"") && !ok(prefix_art, "\"zart_\"") &&
          ok(prefix_art, "\"art_\\n1\"") && !ok(prefix_art, std::string("\"art_") + "\n" + "1\""));
    auto end_only = build(R"({"type":"string","pattern":"bar$"})");
    CHECK(end_only && ok(end_only, "\"bar\"") && ok(end_only, "\"foobar\"") && !ok(end_only, "\"barfoo\""));
    auto mixed_alt = build(R"({"type":"string","pattern":"^foo|bar$"})");
    // Both outer anchors without internal anchors keep llama.cpp's outer-anchored alternation (^A|B|C|D$).
    CHECK(mixed_alt && ok(mixed_alt, "\"foo\"") && ok(mixed_alt, "\"bar\"") && !ok(mixed_alt, "\"foox\""));
    auto per_alt = build(R"({"type":"string","pattern":"^foo|^bar$"})");
    CHECK(per_alt && ok(per_alt, "\"foox\"") && ok(per_alt, "\"bar\"") && !ok(per_alt, "\"xfoo\"") &&
          !ok(per_alt, "\"barx\""));
    auto partial_alt = build(R"({"type":"string","pattern":"^foo|bar"})");
    CHECK(partial_alt && ok(partial_alt, "\"foox\"") && ok(partial_alt, "\"xbarx\"") && !ok(partial_alt, "\"xfoo\""));
    auto unanchored_alt = build(R"({"type":"string","pattern":"foo|bar"})");
    CHECK(unanchored_alt && ok(unanchored_alt, "\"xfooy\"") && ok(unanchored_alt, "\"xbary\"") &&
          !ok(unanchored_alt, "\"xbaz\""));
    auto esc_end = build(R"({"type":"string","pattern":"^foo\\$"})");
    CHECK(esc_end && ok(esc_end, "\"foo$\"") && ok(esc_end, "\"foo$x\"") && !ok(esc_end, "\"xfoo$\""));
    auto esc_start = build(R"({"type":"string","pattern":"\\^bar$"})");
    CHECK(esc_start && ok(esc_start, "\"^bar\"") && ok(esc_start, "\"x^bar\"") && !ok(esc_start, "\"^barx\""));
    auto solo_start = build(R"({"type":"string","pattern":"^"})");
    CHECK(solo_start && ok(solo_start, "\"\"") && ok(solo_start, "\"anything\""));
    auto solo_end = build(R"({"type":"string","pattern":"$"})");
    CHECK(solo_end && ok(solo_end, "\"\"") && ok(solo_end, "\"anything\""));
    // Long string under an unanchored pattern stays responsive and exact.
    const std::string long_ok = "\"" + std::string(2000, ' ') + "x" + std::string(2000, ' ') + "\"";
    const std::string long_bad = "\"" + std::string(2000, ' ') + "\"";
    CHECK(sub_ws && ok(sub_ws, long_ok) && !ok(sub_ws, long_bad));
    // Internal anchor inside a group still degrades rather than misparsing.
    auto bad_internal = build(R"({"type":"string","pattern":"^(?:^a$|^b$)$"})");
    CHECK(bad_internal && ok(bad_internal, "\"anything\""));
    auto bad_double = build(R"({"type":"string","pattern":"^^a$"})");
    CHECK(bad_double && ok(bad_double, "\"anything\""));
    // Swapped or doubled endpoints must not be stripped as ^...$ anchors.
    auto swapped_start = build(R"({"type":"string","pattern":"$foo"})");
    CHECK(swapped_start && ok(swapped_start, "\"anything\""));
    auto swapped_end = build(R"({"type":"string","pattern":"foo^"})");
    CHECK(swapped_end && ok(swapped_end, "\"anything\""));
    auto swapped_both = build(R"({"type":"string","pattern":"$foo^"})");
    CHECK(swapped_both && ok(swapped_both, "\"anything\""));
    auto swapped_alt = build(R"({"type":"string","pattern":"$foo|bar^"})");
    CHECK(swapped_alt && ok(swapped_alt, "\"anything\""));
    auto double_start = build(R"({"type":"string","pattern":"^^"})");
    CHECK(double_start && ok(double_start, "\"anything\""));
    auto double_end = build(R"({"type":"string","pattern":"$$"})");
    CHECK(double_end && ok(double_end, "\"anything\""));
    // Empty first alternative and atomic JSON escapes in char* prefix.
    auto empty_first = build(R"({"type":"string","pattern":"^$|^a$"})");
    CHECK(empty_first && ok(empty_first, "\"\"") && ok(empty_first, "\"a\"") && !ok(empty_first, "\"b\""));
    auto esc_n = build(R"({"type":"string","pattern":"n"})");
    CHECK(esc_n && ok(esc_n, "\"n\"") && ok(esc_n, "\"\\nn\"") && !ok(esc_n, "\"\\n\""));
    auto sub_rep = build(R"({"type":"string","pattern":"a\\d{2}b"})");
    CHECK(sub_rep && ok(sub_rep, "\"xxa12byy\"") && !ok(sub_rep, "\"xxa1byy\""));

    // Malformed patterns must report invalid_pattern consistently regardless of leading/per-branch anchors.
    auto check_invalid = [](const std::string& schema_json, const char* expected_substr) {
        std::string conv_err;
        const std::string gbnf = json_schema_to_gbnf(schema_json, conv_err);
        CHECK(gbnf.empty() && conv_err.find(expected_substr) != std::string::npos);
    };
    check_invalid(R"({"type":"string","pattern":"a["})", "unterminated character class");
    check_invalid(R"({"type":"string","pattern":"^a["})", "unterminated character class");
    check_invalid(R"({"type":"string","pattern":"a$|b["})", "unterminated character class");
    check_invalid(R"({"type":"string","pattern":"^foo|^a["})", "unterminated character class");
    check_invalid(R"({"type":"string","pattern":"^(a"})", "unbalanced parentheses");
    check_invalid(R"({"type":"string","pattern":"^a\\"})", "trailing backslash");
}
}  // namespace grammar_schema_test
