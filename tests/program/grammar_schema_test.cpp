// tests/program/grammar_schema_test.cpp - schema-to-GBNF and the tool-call grammar, checked by running JSON text and
// tool-call text through the parsed grammar.
#include "grammar_schema_fixture.hpp"
#include "tool_form_fixture.hpp"
#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/schema.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

namespace grammar_schema_test {


static void test_scalars() {
    auto b = build(R"({"type":"boolean"})");
    CHECK(b && ok(b, "true") && ok(b, "false") && !pre(b, "True") && !pre(b, "tru e"));
    auto n = build(R"({"type":"null"})");
    CHECK(n && ok(n, "null") && !pre(n, "None"));
    auto i = build(R"({"type":"integer"})");
    CHECK(i && ok(i, "-12") && ok(i, "0") && !pre(i, "1.") && !pre(i, "01"));
    auto f = build(R"({"type":"number"})");
    CHECK(f && ok(f, "1.5e-3") && ok(f, "-0.25") && !pre(f, "1,5"));
    CHECK(f && ok(f, "1e-05") && ok(f, "2.5E+08") && !ok(f, "1e-") && !pre(f, "01"));
    auto s = build(R"({"type":"string"})");
    CHECK(s && ok(s, "\"a b\\n\\u00e9\"") && !pre(s, "\"a\nb") && !pre(s, "a"));
    auto sl = build(R"({"type":"string","minLength":2,"maxLength":3})");
    CHECK(sl && !ok(sl, "\"a\"") && ok(sl, "\"ab\"") && ok(sl, "\"abc\"") && !pre(sl, "\"abcd"));
    auto d = build(R"({"type":"string","format":"date"})");
    CHECK(d && ok(d, "\"2026-10-21\"") && !pre(d, "\"2026-13"));
    auto u = build(R"({"type":"string","format":"uuid"})");
    CHECK(u && ok(u, "\"123e4567-e89b-12d3-a456-426614174000\"") && !pre(u, "\"123g"));
}

static void test_enum_const() {
    auto e = build(R"({"enum":["red","green",3,null,true]})");
    CHECK(e && ok(e, "\"red\"") && ok(e, "3") && ok(e, "null") && ok(e, "true") && !pre(e, "\"blue") && !pre(e, "4"));
    auto c = build(R"({"const":{"a":[1,"x"]}})");
    CHECK(c && ok(c, "{\"a\":[1,\"x\"]}") && !pre(c, "{\"a\": ["));
    auto t = build(R"({"type":["string","null"]})");
    CHECK(t && ok(t, "null") && ok(t, "\"x\"") && !pre(t, "1"));
    auto a = build(R"({"anyOf":[{"type":"integer"},{"type":"boolean"}]})");
    CHECK(a && ok(a, "5") && ok(a, "false") && !pre(a, "\"x"));
}

static void test_object() {
    auto g = build(R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},"tag":{"type":"string"}},"required":["name","age"]})");
    CHECK(g);
    CHECK(ok(g, R"({"name":"a","age":3})"));
    CHECK(ok(g, R"({"name":"a","age":3,"tag":"x"})"));
    CHECK(!ok(g, R"({"name":"a"})"));                                   // age is required
    CHECK(!pre(g, R"({"age":3)"));                                      // order follows the schema
    CHECK(!pre(g, R"({"name":"a","age":"3")"));                         // wrong type
    CHECK(!pre(g, R"({"name":"a","age":3,"extra":1)"));                 // no additional properties
    auto only_opt = build(R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}}})");
    CHECK(only_opt && ok(only_opt, "{}") && ok(only_opt, R"({"a":1})") && ok(only_opt, R"({"b":2})") &&
          ok(only_opt, R"({"a":1,"b":2})") && !pre(only_opt, R"({"b":2,"a")"));
    auto open = build(R"({"type":"object","additionalProperties":{"type":"integer"}})");
    CHECK(open && ok(open, R"({"x":1,"y":2})") && !pre(open, R"({"x":"1")"));
    auto any = build(R"({"type":"object"})");
    CHECK(any && ok(any, R"({"x":[1,{"y":null}]})"));
}

static void test_array_nested() {
    auto a = build(R"({"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":3})");
    CHECK(a && ok(a, "[1]") && ok(a, "[1,2,3]") && !ok(a, "[]") && !pre(a, "[1,2,3,4") && !pre(a, "[\"x\""));
    auto free = build(R"({"type":"array"})");
    CHECK(free && ok(free, "[]") && ok(free, "[1,\"a\",[null]]"));
    auto tup = build(R"({"type":"array","prefixItems":[{"type":"integer"},{"type":"string"}]})");
    CHECK(tup && ok(tup, "[1,\"a\"]") && !pre(tup, "[\"a\""));
    auto nested = build(R"({"type":"object","properties":{"items":{"type":"array","items":{"type":"object","properties":{"id":{"type":"integer"},"ok":{"type":"boolean"}},"required":["id"]}}},"required":["items"]})");
    CHECK(nested && ok(nested, R"({"items":[{"id":1},{"id":2,"ok":true}]})") && !pre(nested, R"({"items":[{"id":1,"ok":1)"));
}

static void test_ref() {
    auto r = build(R"({"$defs":{"pt":{"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"integer"}},"required":["x","y"]}},
        "type":"object","properties":{"a":{"$ref":"#/$defs/pt"},"b":{"$ref":"#/$defs/pt"}},"required":["a"]})");
    CHECK(r && ok(r, R"({"a":{"x":1,"y":2}})") && ok(r, R"({"a":{"x":1,"y":2},"b":{"x":3,"y":4}})") &&
          !pre(r, R"({"a":{"x":1,"y":"2")"));
    // a recursive reference
    auto tree = build(R"({"$ref":"#/definitions/node","definitions":{"node":{"type":"object","properties":{"v":{"type":"integer"},"kids":{"type":"array","items":{"$ref":"#/definitions/node"}}},"required":["v"]}}})");
    CHECK(tree && ok(tree, R"({"v":1,"kids":[{"v":2},{"v":3,"kids":[{"v":4}]}]})") && !pre(tree, R"({"v":1,"kids":[{"kids")"));
    // "#" is the document itself, "#name" an anchor
    auto root = build(R"({"type":"object","properties":{"v":{"type":"integer"},"kids":{"type":"array","items":{"$ref":"#"}}},"required":["v"]})");
    CHECK(root && ok(root, R"({"v":1,"kids":[{"v":2},{"v":3,"kids":[{"v":4}]}]})") && !pre(root, R"({"v":1,"kids":[{"kids")"));
    std::string err;
    CHECK(json_schema_to_gbnf(R"({"$ref":"#/nope"})", err).empty() && !err.empty());
    CHECK(json_schema_to_gbnf(R"({"type":"object","properties":{"a":{"$ref":"#name"}}})", err).empty() && !err.empty());
    CHECK(json_schema_to_gbnf("{", err).empty());
}

static const char* kTools = R"([
  {"name":"get_weather","description":"x","parameters":{"type":"object","properties":{
      "city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"},
      "unit":{"type":"string","enum":["c","f"]},"tags":{"type":"array","items":{"type":"string"}}},
    "required":["city","metric"]}},
  {"name":"ping","parameters":{"type":"object","properties":{}}},
  {"type":"function","function":{"name":"set_flag","parameters":{"type":"object","properties":{"on":{"type":"boolean"},"note":{}},"required":["on"]}}}
])";

static void test_section_lengths() {
    const auto saved = tool_form();
    auto form = saved;
    form.text_end = "]]>";
    form.text_reopen = "<![CDATA[";
    set_tool_form(form);
    auto compile = [](const std::string& bounds) {
        std::string err;
        auto rules = tool_call_gbnf(
            R"([{"name":"f","parameters":{"type":"object","properties":{"x":{"type":"string",)" +
            bounds + R"(}},"required":["x"]}}])", ToolGrammarOptions{}, err);
        CHECK(!rules.empty());
        CHECK(std::count(rules.begin(), rules.end(), '\n') < 5000);
        auto g = Grammar::parse(rules, err);
        CHECK(g);
        return g;
    };
    auto accepts = [](const auto& g, const std::string& x) {
        return g && ok(g, "<tool_call>\n<function=f>\n<parameter=x>\n" + x +
                          "\n</parameter>\n</function>\n</tool_call>");
    };
    for (int limit : {4096, 32768}) {
        const auto g = compile("\"maxLength\":" + std::to_string(limit));
        const std::string prefix(limit - 3, 'x');
        CHECK(accepts(g, "") && accepts(g, prefix + "abc") && !accepts(g, prefix + "abcd"));
        CHECK(!accepts(g, prefix + "]]>") && accepts(g, prefix + "]]é"));
        CHECK(accepts(g, "<![CDATA[" + prefix + "]]]]><![CDATA[>]]>"));
        CHECK(!accepts(g, "<![CDATA[" + prefix + "]]]]><![CDATA[>x]]>"));
    }
    const auto range = compile(R"("minLength":65,"maxLength":131)");
    const std::string before(62, 'x');
    CHECK(!accepts(range, before + "]]") && !accepts(range, before + "]]>"));
    CHECK(accepts(range, "<![CDATA[" + before + "]]]]><![CDATA[>]]>"));
    CHECK(accepts(range, std::string(131, 'x')) && !accepts(range, std::string(132, 'x')));
    const auto minimum = compile(R"("minLength":65)");
    CHECK(!accepts(minimum, std::string(64, 'x')) && accepts(minimum, std::string(200, 'x')));
    const auto empty = compile(R"("maxLength":0)");
    CHECK(accepts(empty, "") && accepts(empty, "<![CDATA[]]>") && !accepts(empty, "x"));
    set_tool_form(saved);
}

static void test_tools() {
    std::string err;
    std::string gbnf = tool_call_gbnf(kTools, ToolGrammarOptions{}, err);
    CHECK(!gbnf.empty());
    auto g = Grammar::parse(gbnf, err);
    if (!g) std::printf("%s\n%s\n", err.c_str(), gbnf.c_str());
    CHECK(g);
    if (!g) return;
    const std::string head = "<tool_call>\n<function=get_weather>\n";
    const std::string city = "<parameter=city>\nParis\n</parameter>\n";
    const std::string metric = "<parameter=metric>\ntrue\n</parameter>\n";
    CHECK(call_ok(g, head + city + metric + "</function>\n</tool_call>"));
    CHECK(call_ok(g, head + city + metric + "<parameter=days>\n-3\n</parameter>\n</function>\n</tool_call>"));
    CHECK(call_ok(g, head + city + metric + "<parameter=unit>\nc\n</parameter>\n</function>\n</tool_call>"));
    CHECK(call_ok(g, head + city + metric + "<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call>"));
    // newlines and angle brackets are valid text
    CHECK(call_ok(g, head + "<parameter=city>\nline 1\nline <2> </param </parameter\n</parameter>\n" + metric + "</function>\n</tool_call>"));
    // A closing tag is literal unless followed by the next parameter or function close.
    CHECK(pre(g, head + "<parameter=city>\nab</parameter>"));
    CHECK(call_ok(g, head + "<parameter=city>\nab</parameter> x\n</parameter>\n" + metric + "</function>\n</tool_call>"));
    CHECK(call_ok(g, head + "<parameter=city>\na\n</parameter>\nb\n</parameter>\n" + metric + "</function>\n</tool_call>"));
    // while a required parameter is missing, a close on its own line followed by "</", or a value ending in the close,
    // is never text
    CHECK(!pre(g, head + "<parameter=city>\n<parameter=x>\n</parameter>\n</pre>"));
    CHECK(!call_ok(g, head + "<parameter=city>\nends with the tag\n</parameter>\n</parameter>\n" + metric + "</function>\n</tool_call>"));
    CHECK(call_ok(g, head + "<parameter=city>\n<parameter=x>\n</parameter>\n<pre>\n</parameter>\n" + metric + "</function>\n</tool_call>"));
    CHECK(call_ok(g, head + "<parameter=city>\n  </parameter>\n</pre>\n</parameter>\n" + metric + "</function>\n</tool_call>"));
    CHECK(!pre(g, head + "<parameter=city>\nParis\n</parameter>\n</function >"));      // the call still needs metric
    CHECK(!pre(g, head + "<parameter=city>\nParis\n</parameter>\n</"));                 // ... so "/" is refused after "<"
    CHECK(pre(g, head + "<parameter=city>\nParis\n</parameter>\n<parameter=metric>"));  // and the model is led to it
    // where the call may end after the value (the last required parameter), the tag lines are text
    CHECK(call_ok(g, head + metric + "<parameter=city>\nends with the tag\n</parameter>\n</parameter>\n</function>\n</tool_call>"));
    CHECK(call_ok(g, head + metric + "<parameter=city>\n<parameter=x>\n</parameter>\n</pre>\n</parameter>\n</function>\n</tool_call>"));
    CHECK(call_ok(g, head + metric + "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"));
    CHECK(call_ok(g, head + metric + "<parameter=city>\nx\n</parameter>\nmore\n</parameter>\n</function>\n</tool_call>"));
    // the two sequences that really end a value stay structure: the next parameter must be a declared one
    CHECK(!pre(g, head + "<parameter=city>\na\n</parameter>\n<parameter=nope>"));
    CHECK(!pre(g, head + "<parameter=city>\na</parameter><parameter=nope>"));
    CHECK(!pre(g, head + "<parameter=city>\na</parameter> \t\n<parameter=nope>"));
    CHECK(call_ok(g, head + "<parameter=city>\na</parameter> \t\nb\n</parameter>\n" + metric + "</function>\n</tool_call>"));
    // a boolean must be JSON
    CHECK(!pre(g, head + city + "<parameter=metric>\nTrue"));
    CHECK(!pre(g, head + city + "<parameter=metric>\nyes"));
    CHECK(pre(g, head + city + "<parameter=metric>\ntrue"));
    // an integer must be a number
    CHECK(!pre(g, head + city + "<parameter=days>\n\"3\""));
    // enum values are the listed ones
    CHECK(!pre(g, head + city + metric + "<parameter=unit>\nk"));
    // unknown function and unknown parameter
    CHECK(!pre(g, "<tool_call>\n<function=get_wether>"));
    CHECK(pre(g, "<tool_call>\n<function=get_w"));
    CHECK(!pre(g, head + "<parameter=zip>"));
    // required parameters in any order, each once; optional ones after them, any order, repeatable
    CHECK(call_ok(g, head + metric + city + "</function>\n</tool_call>"));
    CHECK(call_ok(g, head + metric + city + "<parameter=days>\n2\n</parameter>\n<parameter=unit>\nc\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"));
    CHECK(!call_ok(g, head + city + "</function>\n</tool_call>"));                    // metric is required
    CHECK(!pre(g, head + city + "<parameter=city>"));                                // a required one is written once
    CHECK(!pre(g, head + "<parameter=days>"));                                       // optional ones follow the required
    CHECK(!pre(g, head + city + metric + city));
    // no parameters, wrapper form, untyped parameter takes free text
    CHECK(call_ok(g, "<tool_call>\n<function=ping>\n</function>\n</tool_call>"));
    CHECK(call_ok(g, "<tool_call>\n<function=set_flag>\n<parameter=on>\nfalse\n</parameter>\n<parameter=note>\nhi there\n</parameter>\n</function>\n</tool_call>"));
    // two calls
    CHECK(call_ok(g, "<tool_call>\n<function=ping>\n</function>\n</tool_call>\n<tool_call>\n<function=ping>\n</function>\n</tool_call>"));
    // stays inactive until the trigger
    Triggers tr;
    tr.words = {basalt::program::grammar::tool_form().trigger};
    GrammarState s(g, tr);
    CHECK(!s.active());
    CHECK(s.accept("I will check the weather. Let me <call"));
    CHECK(!s.active());
    CHECK(s.accept("<tool_call>"));
    CHECK(s.active());
    CHECK(s.accept("\n<function=ping>\n</function>\n</tool_call>"));
    CHECK(s.accepting());
    // one call only
    ToolGrammarOptions one;
    one.multiple_calls = false;
    auto g1 = Grammar::parse(tool_call_gbnf(kTools, one, err), err);
    CHECK(g1 && ok(g1, "<tool_call>\n<function=ping>\n</function>\n</tool_call>") &&
          !pre(g1, "<tool_call>\n<function=ping>\n</function>\n</tool_call>\n<"));
    // past max_permute the required parameters keep the declared order
    ToolGrammarOptions big;
    big.max_permute = 1;
    auto gb = Grammar::parse(tool_call_gbnf(kTools, big, err), err);
    CHECK(gb && ok(gb, head + city + metric + "</function>\n</tool_call>") && !pre(gb, head + metric));
    CHECK(tool_call_gbnf("[]", ToolGrammarOptions{}, err).empty());
    CHECK(tool_call_gbnf("[{\"parameters\":{}}]", ToolGrammarOptions{}, err).empty());
}

// A union of bare types is the type list it spells: the same raw values pass or fail in both spellings, so a raw date
// passes when one of the types is "string". A constrained branch keeps the union a JSON value, also in a tool open to
// other parameters, whose extra-parameter rule must not take a declared name (#2206).
static void test_bare_type_unions() {
    std::string err;
    auto tool = [&](const std::string& params) {
        return Grammar::parse(tool_call_gbnf(R"([{"name":"log","parameters":)" + params + "}]", ToolGrammarOptions{}, err), err);
    };
    auto closed = [&](const std::string& p) {
        return tool(R"({"type":"object","properties":{"day":)" + p + R"(},"required":["day"]})");
    };
    auto open = [&](const std::string& p) {
        return tool(R"({"type":"object","properties":{"day":)" + p +
                    R"(,"note":{"type":"string"}},"additionalProperties":true})");
    };
    const std::string head = "<tool_call>\n<function=log>\n";
    const std::string tail = "</function>\n</tool_call>";
    auto par = [](const std::string& k, const std::string& v) {
        return "<parameter=" + k + ">\n" + v + "\n</parameter>\n";
    };
    const std::pair<const char*, const char*> spellings[] = {
        {R"({"anyOf":[{"type":"number"},{"type":"string"}],"description":"YYYY-MM-DD"})", R"({"type":["number","string"]})"},
        {R"({"oneOf":[{"type":"string"},{"type":"integer"}]})", R"({"type":["string","integer"]})"},
        {R"({"anyOf":[{"type":"boolean"},{"type":"string","title":"text"}]})", R"({"type":["boolean","string"]})"},
        {R"({"anyOf":[{"type":"number"},{"type":["string","null"]}]})", R"({"type":["number","string","null"]})"},
        {R"({"anyOf":[{"type":"number"},{"type":"integer"}]})", R"({"type":["number","integer"]})"},
    };
    for (const auto& [u, l] : spellings) {
        auto gu = closed(u), gl = closed(l), ou = open(u), ol = open(l);
        CHECK(gu && gl && ou && ol);
        if (!gu || !gl || !ou || !ol) continue;
        for (const char* v : {"2026-12-10", "2026", "1.5", "true", "\"x\"", "null"}) {
            const std::string call = head + par("day", v) + tail;
            CHECK(call_ok(gu, call) == call_ok(gl, call));
            CHECK(call_ok(ou, call) == call_ok(ol, call));
        }
    }
    auto date = closed(spellings[0].first);
    CHECK(date && call_ok(date, head + par("day", "2026-12-10") + tail));
    for (const char* p : {R"({"anyOf":[{"type":"number"},{"type":"string","enum":["today","yesterday"]}]})",
                          R"({"anyOf":[{"type":"number"},{"type":"string","maxLength":4}]})"}) {
        for (const auto& g : {closed(p), open(p)}) {
            CHECK(g);
            if (!g) continue;
            CHECK(!pre(g, head + "<parameter=day>\n2026-12-10"));
            CHECK(call_ok(g, head + par("day", "2026") + tail));
        }
    }
}

static void test_text_unions() {
    std::string err;
    auto tool = [&](const std::string& param) {
        return Grammar::parse(tool_call_gbnf(R"([{"name":"w","parameters":{"type":"object","properties":{"p":)" + param +
                                                 R"(},"required":["p"]}}])", ToolGrammarOptions{}, err), err);
    };
    const std::string head = "<tool_call>\n<function=w>\n<parameter=p>\n";
    const std::string tail = "\n</parameter>\n</function>\n</tool_call>";
    // anyOf/oneOf of a string and null (a nullable string): raw text, `null` and constraints included
    for (const char* form : {R"({"anyOf":[{"type":"string","minLength":1,"maxLength":1000},{"type":"null"}],"title":"P"})",
                             R"({"oneOf":[{"type":"string"},{"type":"null"}]})",
                             R"({"anyOf":[{"type":"null"},{"type":"string"}]})",
                             R"({"anyOf":[{"type":"string"}]})",
                             R"({"anyOf":[{"type":"string"},{"type":["string","null"]}]})",
                             R"({"allOf":[{"type":"string"}]})"}) {
        auto g = tool(form);
        CHECK(g);
        if (!g) continue;
        CHECK(call_ok(g, head + "notes/diagnostics/x.txt" + tail));
        CHECK(call_ok(g, head + "null" + tail));
        CHECK(call_ok(g, head + "123" + tail));
        CHECK(call_ok(g, head + "nope\nline 2 <b>" + tail));
        CHECK(!pre(g, head + "a</parameter>\n<parameter=q>"));    // a close followed by a parameter ends the value
        CHECK(call_ok(g, head + "a</parameter>\nb" + tail));                // a literal tag is text
    }
    // A finite union of text choices uses the same raw literals as a string enum, not free text.
    for (const char* form : {
             R"({"anyOf":[{"type":"string","enum":["pending","completed"]},{"type":"string","const":"deleted"}]})",
             R"({"oneOf":[{"enum":["pending","completed"]},{"const":"deleted"}]})"}) {
        auto choices = tool(form);
        CHECK(choices && call_ok(choices, head + "pending" + tail) && call_ok(choices, head + "deleted" + tail) &&
              !call_ok(choices, head + "\"deleted\"" + tail) && !call_ok(choices, head + "other" + tail));
    }
    // not a plain string: stays the JSON value (a union of bare types naming a string is raw text like its type list:
    // test_bare_type_unions)
    for (const char* form : {R"({"anyOf":[{"type":"integer"},{"type":"null"}]})",
                             R"({"anyOf":[{"type":"string","enum":["a","b"]},{"type":"null"}]})",
                             R"({"anyOf":[{"type":"string"},{"type":"array","items":{"type":"string"}}]})",
                             R"({"anyOf":[{"const":7},{"const":"notes/x.txt"}]})",
                             R"({"oneOf":[{"const":"notes/x.txt"},{"enum":["notes/x.txt","x"]}]})",
                             R"({"allOf":[{"type":"string"},{"minLength":1}]})"}) {
        auto g = tool(form);
        CHECK(g);
        if (!g) continue;
        CHECK(!pre(g, head + "notes/x.txt"));
    }
    // Shared text/JSON separator: multiline text and the declared objects both work. '{' followed by '"' or '}'
    // (whitespace aside) selects the object grammar; strings starting that way can still use their quoted form.
    auto either = tool(R"({"anyOf":[{"type":"string"},{"oneOf":[{"type":"object","properties":{"type":{"const":"stop"},"reason":{"type":"string"}},"required":["type","reason"],"additionalProperties":false},{"type":"object","properties":{"type":{"const":"approve"}},"required":["type"],"additionalProperties":false}]}]})");
    CHECK(either);
    if (either) {
        for (const char* value : {"intro\n\n## heading", "  <b>hello</b>\nworld", "true", "42", "null", "[1]", "",
                                  "\"{text}\"", "text with {braces}", "{", "{draft} update", "{ label}", "{{name}}",
                                  "{ and } are\nbraces", " \n{\n<b>", "{</param", "{</parameter>\nb"})
            CHECK(call_ok(either, head + value + tail));
        CHECK(call_ok(either, head + R"({"type":"stop","reason":"x"})" + tail));
        CHECK(call_ok(either, head + R"({"type":"approve"})" + tail));
        for (const char* value : {"{ \t}", "{ \n\"type\":\"bogus\"}", R"({"type":"bogus"})",
                                  " \n" R"({"type":"bogus"})", R"({"type":"stop"})", R"({"type":"approve")",
                                  R"({"type")", R"({"\u0074ype":"bogus"})"})
            CHECK(!call_ok(either, head + value + tail));
        CHECK(!pre(either, head + "a</parameter>\n<parameter=q>"));
        CHECK(!pre(either, head + "{draft}</parameter>\n<parameter=q>"));
        CHECK(!pre(either, head + "{</parameter>\n<parameter=q>"));
        CHECK(!pre(either, head + "{\n</parameter>\n<parameter=q>"));
    }
    auto object_ref = Grammar::parse(tool_call_gbnf(R"([{"name":"w","parameters":{"type":"object","properties":{"p":{"anyOf":[{"type":"string"},{"$ref":"#/$defs/obj"}]}},
        "required":["p"],"$defs":{"obj":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}}}}])",
        ToolGrammarOptions{}, err), err);
    CHECK(object_ref && call_ok(object_ref, head + "text" + tail) && call_ok(object_ref, head + R"({"a":"x"})" + tail) &&
          !call_ok(object_ref, head + R"({"b":"x"})" + tail));
    auto mixed = tool(R"({"anyOf":[{"type":"string"},{"type":"integer"}]})");
    CHECK(mixed && call_ok(mixed, head + "\"x\"" + tail) && call_ok(mixed, head + "5" + tail));
    auto num = tool(R"({"anyOf":[{"type":"integer"},{"type":"null"}]})");
    CHECK(num && call_ok(num, head + "null" + tail) && call_ok(num, head + "7" + tail) && !pre(num, head + "x"));
    // the type-list forms are unchanged
    auto lst = tool(R"({"type":["string","null"]})");
    CHECK(lst && call_ok(lst, head + "notes/x.txt" + tail) && call_ok(lst, head + "null" + tail));
    auto plain = tool(R"({"type":"string"})");
    CHECK(plain && call_ok(plain, head + "notes/x.txt" + tail));
    // a $ref to a nullable string
    auto ref = Grammar::parse(tool_call_gbnf(R"([{"name":"w","parameters":{"type":"object","properties":{"p":{"$ref":"#/$defs/s"}},
        "required":["p"],"$defs":{"s":{"type":"string"}}}}])", ToolGrammarOptions{}, err), err);
    CHECK(ref && call_ok(ref, head + "notes/x.txt" + tail));
    // a $ref into a $defs the schema does not carry (a client dropped it): the branch is any JSON value, so the
    // tool stays callable and the other parameters keep their constraints
    auto dangling = tool(R"({"anyOf":[{"$ref":"#/$defs/s"},{"type":"null"}]})");
    CHECK(dangling);
    if (dangling) {
        CHECK(call_ok(dangling, head + "\"png\"" + tail));
        CHECK(call_ok(dangling, head + "null" + tail));
        CHECK(!pre(dangling, head + "png"));
    }
}

// Parameters sent as a union of objects ({"properties":{},"oneOf":[...]}): the parameters of every variant are allowed,
// the discriminator takes every variant's value, and only what all the variants require stays required.
static void test_union_parameters() {
    std::string err;
    auto g = Grammar::parse(tool_call_gbnf(R"([{"name":"automation","parameters":{"type":"object","properties":{},
        "oneOf":[{"$ref":"#/$defs/view"},{"$ref":"#/$defs/write"}],
        "$defs":{"id":{"type":"string"},
                 "view":{"type":"object","properties":{"mode":{"type":"string","enum":["view"]},
                                                       "id":{"$ref":"#/$defs/id"}},
                         "required":["mode","id"],"additionalProperties":false},
                 "write":{"oneOf":[{"$ref":"#/$defs/create"},{"$ref":"#/$defs/delete"}]},
                 "create":{"type":"object","properties":{"mode":{"type":"string","enum":["create"]},
                                                         "name":{"type":"string"},"every":{"type":"integer"}},
                           "required":["mode","name"],"additionalProperties":false},
                 "delete":{"type":"object","properties":{"mode":{"type":"string","enum":["delete"]},
                                                         "id":{"$ref":"#/$defs/id"}},
                           "required":["mode","id"],"additionalProperties":false}}}}])",
                                           ToolGrammarOptions{}, err), err);
    if (!g) std::printf("union tool grammar error: %s\n", err.c_str());
    CHECK(g);
    if (!g) return;
    const std::string head = "<tool_call>\n<function=automation>\n";
    const std::string tail = "</function>\n</tool_call>";
    auto par = [](const std::string& k, const std::string& v) {
        return "<parameter=" + k + ">\n" + v + "\n</parameter>\n";
    };
    CHECK(call_ok(g, head + par("mode", "create") + par("name", "Disk check") + par("every", "8") + tail));
    CHECK(call_ok(g, head + par("mode", "view") + par("id", "abc") + tail));
    CHECK(call_ok(g, head + par("mode", "delete") + par("id", "abc") + tail));
    CHECK(!pre(g, head + par("mode", "explode")));          // the discriminator is the union of the variants' values
    CHECK(!pre(g, head + tail));                            // every variant requires mode
    CHECK(!pre(g, head + par("mode", "view") + "<parameter=bogus>"));
    CHECK(!pre(g, head + par("mode", "create") + par("every", "x")));   // a merged parameter keeps its type
}

static void test_request() {
    std::string err;
    auto r = grammar_from_request(R"({"kind":"tools","tool_choice":"auto","tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}},{"type":"function","function":{"name":"pong","parameters":{"type":"object","properties":{}}}}]})", err);
    CHECK(r.grammar && err.empty() && r.triggers.words.size() == 1);
    GrammarState s(r.grammar, r.triggers);
    CHECK(!s.active() && s.accept("ok <tool_call>\n<function=ping>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>") && s.accepting());
    CHECK(!s.allows("<tool_call>\n<function=pong>\n<parameter=n>"));
    auto named = grammar_from_request(R"({"kind":"tools","tool_choice":{"type":"function","function":{"name":"pong"}},"tools":[{"type":"function","function":{"name":"ping"}},{"type":"function","function":{"name":"pong"}}]})", err);
    GrammarState n(named.grammar, named.triggers);
    CHECK(named.grammar && !n.allows("<tool_call>\n<function=ping>") && n.allows("<tool_call>\n<function=pong>"));
    const std::string call = "<tool_call>\n<function=pong>\n</function>\n</tool_call>";
    const char* pong = R"("tools":[{"type":"function","function":{"name":"pong","parameters":{"type":"object","properties":{}}}}]})";
    auto many = grammar_from_request(std::string(R"({"kind":"tools","tool_choice":"auto",)") + pong, err);
    auto solo = grammar_from_request(std::string(R"({"kind":"tools","tool_choice":"auto","parallel":false,)") + pong, err);
    GrammarState m2(many.grammar, many.triggers), s2(solo.grammar, solo.triggers);
    CHECK(many.grammar && solo.grammar && m2.accept(call + "\n" + call) && m2.accepting());   // parallel_tool_calls false: one call
    CHECK(many.triggers.once == false && solo.triggers.once);
    CHECK(s2.accept(call) && s2.active() && s2.accepting() && !s2.allows("<tool_call>"));   // a second call has no trigger to start it
    auto none = grammar_from_request(R"({"kind":"tools","tool_choice":"none","tools":[{"type":"function","function":{"name":"ping"}}]})", err);
    CHECK(!none.grammar && err.empty());
    auto js = grammar_from_request(R"({"kind":"json_schema","schema":{"type":"object","properties":{"a":{"type":"boolean"}},"required":["a"]}})", err);
    GrammarState j(js.grammar, js.triggers);
    CHECK(js.grammar && j.active() && j.accept("{\"a\":true}") && j.accepting());
    GrammarState j2(js.grammar, js.triggers);
    CHECK(!j2.allows("{\"a\":True"));
    auto jo = grammar_from_request(R"({"kind":"json_object"})", err);
    GrammarState o(jo.grammar, jo.triggers);
    CHECK(jo.grammar && o.accept("{\"x\":[1,{\"y\":null}]}") && o.accepting() && !o.allows("[1]"));
    CHECK(!grammar_from_request(R"({"kind":"nope"})", err).grammar && !err.empty());
    // a JSON format with tools: from the first answer token, tool calls or the JSON value
    err.clear();
    auto both = grammar_from_request(R"({"kind":"json_schema","schema":{"type":"object","properties":{"title":{"type":"string"}},"required":["title"],"additionalProperties":false},"tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}}]})", err);
    CHECK(both.grammar && err.empty() && !both.triggers.lazy());
    GrammarState b1(both.grammar, both.triggers);
    CHECK(b1.active() && b1.accept("{\"title\":\"Fix the build\"}") && b1.accepting());
    GrammarState b2(both.grammar, both.triggers);
    CHECK(b2.accept("<tool_call>\n<function=ping>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>") && b2.accepting());
    GrammarState b3(both.grammar, both.triggers);
    CHECK(!b3.allows("Sure: {") && !b3.allows("{\"name\":") && !b3.allows("<tool_call>\n<function=pong>"));
    GrammarState b4(both.grammar, both.triggers);
    CHECK(!b4.allows("<tool_call>\n<function=ping>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>{"));
    err.clear();
    auto obj = grammar_from_request(R"({"kind":"json_object","tools":[{"type":"function","function":{"name":"ping"}}]})", err);
    GrammarState o2(obj.grammar, obj.triggers);
    CHECK(obj.grammar && err.empty() && o2.accept("{\"x\":1}") && o2.accepting() && !o2.allows("[1]"));
    CHECK(!grammar_from_request(R"({"kind":"json_object","tools":{}})", err).grammar && !err.empty());
}

// A pattern or an enum string can decode (a "\u0000" JSON escape) to raw control bytes. They must reach the
// grammar text as \xNN escapes: the parser walks the text as a C string, so a raw NUL ends it mid-rule.
static void test_control_escapes() {
    std::string err;
    // a nested-object parameter whose string property has a control-byte character class (pi's interactive_shell)
    std::string gbnf = tool_call_gbnf(R"([
      {"name":"send","parameters":{"type":"object","properties":{
          "cfg":{"type":"object","properties":{
              "input":{"type":"string","pattern":"^[^\u0000-\u001f\u007f;&|`$<>]+$"},
              "k":{"type":"string","enum":["a\u0000b","c"]}},
            "required":["input"]}},
        "required":["cfg"]}}
    ])", ToolGrammarOptions{}, err);
    CHECK(!gbnf.empty() && err.empty());
    CHECK(gbnf.find('\0') == std::string::npos);
    auto g = Grammar::parse(gbnf, err);
    if (!g) std::printf("%s\n--- grammar ---\n%s\n", err.c_str(), gbnf.c_str());
    CHECK(g);
    if (g) {
        const std::string head = "<tool_call>\n<function=send>\n<parameter=cfg>\n";
        CHECK(ok(g, head + R"({"input":"hello world","k":"c"})" + "\n</parameter>\n</function>\n</tool_call>"));
        CHECK(!pre(g, head + R"({"input":"bad|pipe")"));   // the pattern excludes |
    }
    // a schema pattern naming raw control points directly: the value matches only the JSON escape form
    auto p = build(R"({"type":"string","pattern":"^[A\u0000]+$"})");
    CHECK(p);
    if (p) {
        const std::string nul = std::string(1, '\0');
        CHECK(ok(p, "\"\\u0000A\"") && ok(p, "\"A\"") && !ok(p, "\"" + nul + "A\"") && !pre(p, "\"x\""));
    }
    // Grammar::parse says what a raw NUL is instead of "unexpected end of input"
    err.clear();
    CHECK(!Grammar::parse("root ::= \"" + std::string(1, '\0') + "\"", err) && err.find("NUL") != std::string::npos);
}

// A form whose text end has characters of several bytes: the free text is checked by character.
static void test_multibyte_text_end() {
    const std::string bar = "\xef\xbd\x9c";
    ToolForm f = tool_form();
    const ToolForm saved = f;
    f.param_mid_text = f.param_mid_value = ">";
    f.param_close = "</" + bar + "p>\n";
    f.text_end = "</" + bar + "p>";
    set_tool_form(f);
    std::string err;
    auto g = Grammar::parse(tool_call_gbnf(R"([{"name":"w","parameters":{"type":"object","properties":{"c":{"type":"string"}},"required":["c"]}}])",
                                           ToolGrammarOptions{}, err), err);
    set_tool_form(saved);
    if (!g) std::printf("%s\n", err.c_str());
    CHECK(g);
    if (!g) return;
    const std::string head = "<tool_call>\n<function=w>\n<parameter=c>";
    const std::string end = "</" + bar + "p>\n</function>\n</tool_call>";
    CHECK(call_ok(g, head + "Paris" + end));
    CHECK(call_ok(g, head + "a " + bar + " </ </\xef\xbd\x9d" + end));   // a near match and a neighbour character stay text
}

// Boolean schemas: `true` is the empty schema (any value), `false` has no valid value.
static void test_boolean_schemas() {
    std::string err;
    // the nested `true`, as a client writes it for an any-typed value
    const char* kFilters = R"([{"type":"function","function":{"name":"search_metadata","parameters":{"type":"object","properties":{
        "filters":{"type":"array","items":{"type":"object","properties":{"field":{"type":"string"},"value":true},"required":["field","value"]}}},
        "required":["filters"]}}}])";
    std::string gbnf = tool_call_gbnf(kFilters, ToolGrammarOptions{}, err);
    CHECK(!gbnf.empty());
    auto g = Grammar::parse(gbnf, err);
    CHECK(g);
    const std::string head = "<tool_call>\n<function=search_metadata>\n<parameter=filters>\n";
    const std::string tail = "\n</parameter>\n</function>\n</tool_call>";
    for (const char* v : {"\"text\"", "12", "-1.5e3", "{\"a\":[1,{\"b\":null}]}", "[1,\"x\",false]", "null", "true", "false"}) {
        CHECK(g && call_ok(g, head + "[{\"field\":\"f\",\"value\":" + v + "}]" + tail));
    }
    CHECK(g && !pre(g, head + "[{\"field\":1"));

    // the same through response_format's grammar request, and with `true` through a $ref
    auto req = grammar_from_request(R"({"kind":"json_schema","schema":{"type":"object","properties":{"v":{"type":"array","items":{"type":"object","properties":{"value":true},"required":["value"]}}},"required":["v"]}})", err);
    CHECK(req.grammar && ok(req.grammar, R"({"v":[{"value":{"x":[null]}},{"value":"s"},{"value":3}]})") && !pre(req.grammar, R"({"v":[{"x")"));
    auto ref = build(R"({"type":"object","properties":{"a":{"$ref":"#/$defs/any"}},"required":["a"],"$defs":{"any":true}})");
    CHECK(ref && ok(ref, R"({"a":[1,"x"]})") && ok(ref, R"({"a":null})"));

    // true at every position, equal to {}
    auto top = build("true");
    CHECK(top && ok(top, "1") && ok(top, "{\"a\":[]}") && ok(top, "\"s\"") && ok(top, "null"));
    auto items = build(R"({"type":"array","items":true})");
    CHECK(items && ok(items, "[1,\"a\",null,{}]") && ok(items, "[]"));
    auto tuple = build(R"({"type":"array","prefixItems":[true,{"type":"integer"}]})");
    CHECK(tuple && ok(tuple, "[\"x\",1]") && !pre(tuple, "[\"x\",\"y"));
    auto addl = build(R"({"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":true})");
    CHECK(addl && ok(addl, R"({"a":1,"z":[1,2]})"));
    auto addl_schema = build(R"({"type":"object","additionalProperties":{"type":"integer"}})");
    CHECK(addl_schema && ok(addl_schema, R"({"z":1})") && !pre(addl_schema, R"({"z":"s)"));
    auto alt = build(R"({"anyOf":[true,{"type":"integer"}]})");
    CHECK(alt && ok(alt, "\"x\"") && ok(alt, "3"));
    auto all = build(R"({"allOf":[true,{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}]})");
    CHECK(all && ok(all, R"({"a":1})"));

    // false: an optional property is never written, additionalProperties false is unchanged, items false is the empty array
    auto opt = build(R"({"type":"object","properties":{"a":{"type":"integer"},"b":false},"required":["a"]})");
    CHECK(opt && ok(opt, R"({"a":1})") && !pre(opt, R"({"a":1,"b")"));
    auto none = build(R"({"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":false})");
    CHECK(none && ok(none, R"({"a":1})") && !pre(none, R"({"a":1,"z")"));
    auto empty = build(R"({"type":"array","items":false})");
    CHECK(empty && ok(empty, "[]") && !pre(empty, "[1"));
    auto closed = build(R"({"type":"array","prefixItems":[{"type":"integer"}],"items":false})");
    CHECK(closed && ok(closed, "[1]") && !pre(closed, "[1,2"));
    auto alt_false = build(R"({"anyOf":[false,{"type":"integer"}]})");
    CHECK(alt_false && ok(alt_false, "3") && !pre(alt_false, "\"x"));
    auto ref_false = build(R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"$ref":"#/$defs/no"}},"required":["a"],"$defs":{"no":false}})");
    CHECK(ref_false && ok(ref_false, R"({"a":1})") && !pre(ref_false, R"({"a":1,"b")"));

    // a false that nothing can satisfy is a clear error
    for (const char* bad : {"false",
                            R"({"type":"object","properties":{"a":false},"required":["a"]})",
                            R"({"type":"object","properties":{"a":{"$ref":"#/$defs/no"}},"required":["a"],"$defs":{"no":false}})",
                            R"({"type":"array","items":false,"minItems":1})",
                            R"({"type":"array","prefixItems":[false]})",
                            R"({"anyOf":[false,false]})",
                            R"({"allOf":[{"type":"integer"},false]})"}) {
        std::string e;
        CHECK(json_schema_to_gbnf(bad, e).empty() && e.find("false") != std::string::npos);
    }
    // as a tool parameter: an optional `false` is dropped, a required one is refused
    auto param = Grammar::parse(tool_call_gbnf(R"([{"name":"w","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":false},"required":["a"]}}])",
                                               ToolGrammarOptions{}, err), err);
    CHECK(param && call_ok(param, "<tool_call>\n<function=w>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>") &&
          !pre(param, "<tool_call>\n<function=w>\n<parameter=a>\n1\n</parameter>\n<parameter=b>"));
    CHECK(tool_call_gbnf(R"([{"name":"w","parameters":{"type":"object","properties":{"b":false},"required":["b"]}}])", ToolGrammarOptions{}, err).empty() &&
          err.find("false") != std::string::npos);
}


static void test_schema_regressions() {
    std::string err;

    // R8-10: pattern_to_rule multi-byte UTF-8, escape/quote quantifier binding, lazy quantifiers, bounds validation
    {
        auto u2 = build(std::string(R"({"type":"string","pattern":"^)") + "\xC3\xA9" + R"(+$"})");
        CHECK(u2 && ok(u2, std::string("\"") + "\xC3\xA9" + "\"") &&
              ok(u2, std::string("\"") + "\xC3\xA9\xC3\xA9\xC3\xA9" + "\"") &&
              !ok(u2, "\"\"") && !pre(u2, "\"a"));
        auto u3 = build(std::string(R"({"type":"string","pattern":"^)") + "\xE4\xB8\xAD" + R"({2,3}$"})");
        CHECK(u3 && ok(u3, std::string("\"") + "\xE4\xB8\xAD\xE4\xB8\xAD" + "\"") &&
              ok(u3, std::string("\"") + "\xE4\xB8\xAD\xE4\xB8\xAD\xE4\xB8\xAD" + "\"") &&
              !ok(u3, std::string("\"") + "\xE4\xB8\xAD" + "\"") &&
              !ok(u3, std::string("\"") + "\xE4\xB8\xAD\xE4\xB8\xAD\xE4\xB8\xAD\xE4\xB8\xAD" + "\""));

        auto esc = build(R"({"type":"string","pattern":"^foo\\.+$"})");
        CHECK(esc && ok(esc, "\"foo.\"") && ok(esc, "\"foo...\"") && !ok(esc, "\"foo.foo.\"") && !ok(esc, "\"foo\""));

        auto qt = build(R"({"type":"string","pattern":"^a\"+$"})");
        CHECK(qt && ok(qt, "\"a\\\"\"") && ok(qt, "\"a\\\"\\\"\"") && !ok(qt, "\"a\"\"") && !ok(qt, "\"a\\\"a\""));

        auto lp = build(R"({"type":"string","pattern":"^a+?$"})");
        CHECK(lp && ok(lp, "\"a\"") && ok(lp, "\"aaa\"") && !ok(lp, "\"\""));
        auto lb = build(R"({"type":"string","pattern":"^a{2,4}?$"})");
        CHECK(lb && ok(lb, "\"aa\"") && ok(lb, "\"aaaa\"") && !ok(lb, "\"\"") && !ok(lb, "\"a\"") && !ok(lb, "\"aaaaa\""));
        auto ls = build(R"({"type":"string","pattern":"^a*?$"})");
        CHECK(ls && ok(ls, "\"\"") && ok(ls, "\"aa\""));
        auto lq = build(R"({"type":"string","pattern":"^a??$"})");
        CHECK(lq && ok(lq, "\"\"") && ok(lq, "\"a\"") && !ok(lq, "\"aa\""));

        // Negative/malformed curly bounds degrade safely; inverted bounds and stacked quantifiers fail cleanly
        auto neg = build(R"({"type":"string","pattern":"^a{-1,3}$"})");
        CHECK(neg && ok(neg, "\"any\""));
        auto open_min = build(R"({"type":"string","pattern":"^a{,3}$"})");
        CHECK(open_min && ok(open_min, "\"any\""));
        CHECK(json_schema_to_gbnf(R"({"type":"string","pattern":"^a{5,2}$"})", err).empty() && !err.empty());
        CHECK(json_schema_to_gbnf(R"({"type":"string","pattern":"^a++$"})", err).empty() && !err.empty());
        CHECK(json_schema_to_gbnf(R"({"type":"string","pattern":"^a???$"})", err).empty() && !err.empty());
    }

    // R8-11 & R2C-2: visit_all_of cyclic $ref, prop.required, duplicate keys, single-branch & non-object allOf
    {
        CHECK(json_schema_to_gbnf(R"({"$defs":{"a":{"$ref":"#/$defs/a"}},"allOf":[{"$ref":"#/$defs/a"}]})", err).empty() && !err.empty());
        CHECK(json_schema_to_gbnf(R"({"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"allOf":[{"$ref":"#/$defs/a"},{"type":"object","properties":{"x":{"type":"integer"}}}]})", err).empty() && !err.empty());
        CHECK(json_schema_to_gbnf(R"({"$defs":{"a":{"allOf":[{"$ref":"#/$defs/a"}]}},"$ref":"#/$defs/a"})", err).empty() && !err.empty());

        auto req_opt = build(R"({"allOf":[{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"integer"}},"required":["a"]},{"type":"object","properties":{"c":{"type":"boolean"}}}]})");
        CHECK(req_opt && ok(req_opt, R"({"a":"hi"})") && ok(req_opt, R"({"a":"hi","b":1,"c":true})") && !ok(req_opt, "{}"));

        auto dedup = build(R"({"allOf":[{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}]})");
        CHECK(dedup && ok(dedup, R"({"a":1})") && !ok(dedup, R"({"a":1,"a":2})"));

        // Pydantic single-branch allOf wrapper over non-object and recursive object
        auto wrap_s = build(R"({"allOf":[{"$ref":"#/$defs/s"}],"$defs":{"s":{"type":"string","minLength":2}}})");
        CHECK(wrap_s && ok(wrap_s, "\"ab\"") && !ok(wrap_s, "\"a\"") && !ok(wrap_s, "{}"));

        auto wrap_rec = build(R"({"$defs":{"Node":{"type":"object","properties":{"v":{"type":"integer"},"next":{"allOf":[{"$ref":"#/$defs/Node"}]}},"required":["v"]}},"$ref":"#/$defs/Node"})");
        CHECK(wrap_rec && ok(wrap_rec, R"({"v":1})") && ok(wrap_rec, R"({"v":1,"next":{"v":2}})"));

        // Multi-branch non-object allOf
        auto str_all = build(R"({"allOf":[{"type":"string"},{"minLength":2}]})");
        CHECK(str_all && ok(str_all, "\"ab\"") && !ok(str_all, "\"a\"") && !ok(str_all, "{}"));
        auto int_all = build(R"({"allOf":[{"type":"integer","minimum":5},{"type":"integer","maximum":10}]})");
        CHECK(int_all && ok(int_all, "5") && ok(int_all, "10") && !ok(int_all, "4") && !ok(int_all, "11") && !ok(int_all, "{}"));
        CHECK(json_schema_to_gbnf(R"({"allOf":[{"enum":["a"]},{"enum":["b"]}]})", err).empty() && !err.empty());
        // integer + number (Home Assistant's HassFanSetSpeed.percentage): an integer under the number's bounds
        auto int_num = build(R"({"allOf":[{"type":"integer"},{"type":"number","minimum":0,"maximum":100}]})");
        CHECK(int_num && ok(int_num, "0") && ok(int_num, "100") && !ok(int_num, "101") && !ok(int_num, "-1") && !ok(int_num, "1.5"));
        auto num_frac = build(R"({"allOf":[{"type":"number","minimum":0.5,"exclusiveMaximum":10},{"type":"integer"}]})");
        CHECK(num_frac && !ok(num_frac, "0") && ok(num_frac, "1") && ok(num_frac, "9") && !ok(num_frac, "10"));
        auto num_huge = build(R"({"allOf":[{"type":"integer"},{"type":"number","maximum":1e300}]})");
        CHECK(num_huge && ok(num_huge, "123456789"));
        // bounds at the int64 limits: in-range values keep their exact bound
        auto near_max = build(R"({"allOf":[{"type":"integer"},{"type":"number","minimum":9.21e18}]})");
        CHECK(near_max && ok(near_max, "9210000000000000000") && !ok(near_max, "9209999999999999999"));
        auto exmin_last = build(R"({"type":"integer","exclusiveMinimum":9223372036854775806})");
        CHECK(exmin_last && ok(exmin_last, "9223372036854775807") && !ok(exmin_last, "9223372036854775806"));
        auto exmax_last = build(R"({"type":"integer","exclusiveMaximum":-9223372036854775807})");
        CHECK(exmax_last && ok(exmax_last, "-9223372036854775808") && !ok(exmax_last, "-9223372036854775807"));
        // a bound past the int64 range on its open side is no limit: the same grammar as no bound at all
        // (not an exclusive bound stepped off the int64 endpoint)
        const std::string plain_int = json_schema_to_gbnf(R"({"type":"integer"})", err);
        const std::string plain_all = json_schema_to_gbnf(R"({"allOf":[{"type":"integer"},{"type":"number"}]})", err);
        CHECK(!plain_int.empty() && !plain_all.empty());
        for (const char* open_side : {
                 R"({"type":"integer","exclusiveMinimum":-9223372036854775809})",
                 R"({"type":"integer","exclusiveMaximum":9223372036854775808})",
                 R"({"type":"integer","exclusiveMinimum":-1e300})",
                 R"({"type":"integer","exclusiveMaximum":1e300})"}) {
            CHECK(json_schema_to_gbnf(open_side, err) == plain_int);
        }
        for (const char* open_side : {
                 R"({"allOf":[{"type":"integer"},{"type":"number","exclusiveMinimum":-1e300}]})",
                 R"({"allOf":[{"type":"integer"},{"type":"number","exclusiveMaximum":1e300}]})"}) {
            CHECK(json_schema_to_gbnf(open_side, err) == plain_all);
        }
        // ...and on its closed side admits no int64, so the schema is rejected rather than admitting the endpoint
        for (const char* none : {
                 R"({"type":"integer","exclusiveMinimum":9223372036854775807})",
                 R"({"type":"integer","exclusiveMaximum":-9223372036854775808})",
                 R"({"type":"integer","minimum":9223372036854775808})",
                 R"({"type":"integer","maximum":-9223372036854775809})",
                 R"({"type":"integer","exclusiveMinimum":1e300})",
                 R"({"type":"integer","maximum":-1e300})",
                 R"({"allOf":[{"type":"integer"},{"type":"number","exclusiveMinimum":1e300}]})",
                 R"({"allOf":[{"type":"integer"},{"type":"number","minimum":1e300}]})",
                 R"({"allOf":[{"type":"integer"},{"type":"number","exclusiveMaximum":-1e300}]})",
                 R"({"allOf":[{"type":"number","exclusiveMaximum":-9.223372036854775808e18},{"type":"integer"}]})"}) {
            err.clear();
            CHECK(json_schema_to_gbnf(none, err).empty() && !err.empty());
        }
        // a number schema keeps ignoring its bounds: it has non-int64 values past them
        auto num_past = build(R"({"type":"number","exclusiveMinimum":1e300})");
        CHECK(num_past && ok(num_past, "1e301"));
        auto num_only_huge = build(R"({"type":"number","minimum":-1e300,"maximum":1e300})");
        CHECK(num_only_huge && ok(num_only_huge, "1.5") && ok(num_only_huge, "-1e100"));
        auto int_min_num = build(R"({"allOf":[{"type":"integer","minimum":-9223372036854775808},{"type":"number","maximum":5}]})");
        CHECK(int_min_num && ok(int_min_num, "-9223372036854775808") && ok(int_min_num, "5") && !ok(int_min_num, "6") && !ok(int_min_num, "-9223372036854775809"));
    }

    // R2C-1: number_text overflow, ULLONG_MAX, and malformed JSON numbers
    {
        auto inf_pos = build(R"({"const":1e309})");
        CHECK(inf_pos && ok(inf_pos, "1e309"));
        auto inf_neg = build(R"({"const":-1e309})");
        CHECK(inf_neg && ok(inf_neg, "-1e309"));
        auto umax = build(R"({"const":18446744073709551615})");
        CHECK(umax && ok(umax, "18446744073709551615"));
        for (const char* bad_num : {R"({"const":-})", R"({"const":01})", R"({"const":1.})", R"({"const":1e+})", R"({"const":1--2})"}) {
            CHECK(json_schema_to_gbnf(bad_num, err).empty() && !err.empty());
        }
    }

    // R2C-3: 16+ digit integer bounds, leading zeros, INT64_MIN safety, inverted bounds
    {
        auto big_min = build(R"({"type":"integer","minimum":2000000000000000})");
        CHECK(big_min && ok(big_min, "2000000000000000") && ok(big_min, "10000000000000000") && !ok(big_min, "1999999999999999"));

        auto min100 = build(R"({"type":"integer","minimum":100})");
        CHECK(min100 && ok(min100, "100") && ok(min100, "105") && ok(min100, "1000") && !ok(min100, "10") && !ok(min100, "19") && !ok(min100, "99"));

        auto min105 = build(R"({"type":"integer","minimum":105})");
        CHECK(min105 && ok(min105, "105") && ok(min105, "110") && ok(min105, "1000") && !ok(min105, "15") && !ok(min105, "104"));

        auto min215 = build(R"({"type":"integer","minimum":215})");
        CHECK(min215 && ok(min215, "215") && ok(min215, "2000") && !ok(min215, "214") && !ok(min215, "209"));

        auto min_i64p1 = build(R"({"type":"integer","minimum":-9223372036854775807})");
        CHECK(min_i64p1 && ok(min_i64p1, "-9223372036854775807") && ok(min_i64p1, "0") && !ok(min_i64p1, "-9223372036854775808"));

        auto max_i64min = build(R"({"type":"integer","maximum":-9223372036854775808})");
        CHECK(max_i64min && ok(max_i64min, "-9223372036854775808") && !ok(max_i64min, "-9223372036854775807"));

        CHECK(json_schema_to_gbnf(R"({"type":"integer","minimum":10,"maximum":5})", err).empty() && !err.empty());
        CHECK(json_schema_to_gbnf(R"({"type":"string","minLength":5,"maxLength":2})", err).empty() && !err.empty());
        CHECK(json_schema_to_gbnf(R"({"type":"array","items":{"type":"integer"},"minItems":3,"maxItems":1})", err).empty() && !err.empty());
    }

    // R2C-4: not_strings escaping, proper prefixes, control bytes, empty-only key
    {
        auto pref = build(R"({"type":"object","properties":{"name":{"type":"string"}},"additionalProperties":{"type":"integer"}})");
        CHECK(pref && ok(pref, R"({"n":1})") && ok(pref, R"({"na":2})") && ok(pref, R"({"nam":3})") && ok(pref, R"({"names":4})") &&
              !ok(pref, R"({"name":5})") && ok(pref, R"({"name":"ok","na":1})"));
        // Reject raw control bytes and invalid escapes in additional keys; accept valid JSON escapes
        const std::string raw_nl = "{\"x\ny\":1}";
        const std::string bad_esc = "{\"x\\zy\":1}";
        const std::string good_esc = "{\"x\\ny\":1}";
        CHECK(pref && !ok(pref, raw_nl) && !ok(pref, bad_esc) && ok(pref, good_esc));

        auto meta = build(R"({"type":"object","properties":{"a]b":{"type":"string"},"a-b":{"type":"string"},"^k":{"type":"string"},"a\\b":{"type":"string"},"a\"b":{"type":"string"}},"additionalProperties":{"type":"integer"}})");
        const std::string k_tab = "{\"a\\tb\":1}";
        const std::string k_bs = "{\"a\\\\b\":1}";
        const std::string k_qt = "{\"a\\\"b\":1}";
        CHECK(meta && ok(meta, R"({"a":1})") && ok(meta, R"({"a]":1})") && ok(meta, R"({"a-":1})") && ok(meta, R"({"^":1})") &&
              ok(meta, R"({"a_b":1})") && ok(meta, k_tab) &&
              !ok(meta, R"({"a]b":1})") && !ok(meta, R"({"a-b":1})") && !ok(meta, R"({"^k":1})") &&
              !ok(meta, k_bs) && !ok(meta, k_qt));

        auto empty_only = build(R"({"type":"object","properties":{"obj":{"type":"object","properties":{"":{"type":"integer"}},"additionalProperties":{"type":"string"}}},"required":["obj"]})");
        CHECK(empty_only && ok(empty_only, R"({"obj":{"":1,"k":"v"}})") && !ok(empty_only, R"({"obj":{"":"v"}})"));
    }

    // R2C-5: resolve_ref aliasing, multi-tool $defs isolation, deref stoul overflow, tool_call_gbnf dedup, "*" sentinel
    {
        auto alias = build(R"({"$defs":{"user_id":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]},"user-id":{"type":"object","properties":{"s":{"type":"string"}},"required":["s"]}},"type":"object","properties":{"a":{"$ref":"#/$defs/user_id"},"b":{"$ref":"#/$defs/user-id"}},"required":["a","b"]})");
        CHECK(alias && ok(alias, R"({"a":{"n":1},"b":{"s":"x"}})") && !ok(alias, R"({"a":{"n":1},"b":{"n":2}})"));

        auto non_ascii = build(std::string(R"({"$defs":{")") + "\xE5\x90\x8D" + R"(":{"type":"object","properties":{"s":{"type":"string"}},"required":["s"]},")" +
                               "\xE5\xB9\xB4" + R"(":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}},"type":"object","properties":{"a":{"$ref":"#/$defs/)" +
                               "\xE5\x90\x8D" + R"("},"b":{"$ref":"#/$defs/)" + "\xE5\xB9\xB4" + R"("}},"required":["a","b"]})");
        CHECK(non_ascii && ok(non_ascii, R"({"a":{"s":"x"},"b":{"n":1}})") && !ok(non_ascii, R"({"a":{"s":"x"},"b":{"s":"y"}})"));

        // Two tools with colliding #/$defs/item names must not alias across documents
        ToolForm saved = tool_form();
        ToolForm jf;
        jf.call_open = "<c>";
        jf.fn_mid = ":";
        jf.fn_close = "";
        jf.call_close = "</c>";
        jf.json_args = true;
        set_tool_form(jf);
        std::string tg = tool_call_gbnf(R"([
            {"name":"t1","parameters":{"$defs":{"item":{"type":"object","properties":{"s":{"type":"string"}},"required":["s"]}},"type":"object","properties":{"x":{"$ref":"#/$defs/item"}},"required":["x"]}},
            {"name":"t2","parameters":{"$defs":{"item":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}},"type":"object","properties":{"x":{"$ref":"#/$defs/item"}},"required":["x"]}}
        ])", ToolGrammarOptions{}, err);
        set_tool_form(saved);
        auto tgg = Grammar::parse(tg, err);
        CHECK(tgg && ok(tgg, R"(<c>t1:{"x":{"s":"ok"}}</c>)") && ok(tgg, R"(<c>t2:{"x":{"n":7}}</c>)") &&
              !ok(tgg, R"(<c>t2:{"x":{"s":"bad"}}</c>)"));

        // Overflowing array index in $ref must not throw uncaught std::out_of_range
        err.clear();
        std::string big_ref = tool_call_gbnf(R"([{"name":"f","parameters":{"items":[{"type":"string"}],"type":"object","properties":{"p":{"$ref":"#/items/999999999999999999999999999"}}}}])",
                                             ToolGrammarOptions{}, err);
        CHECK(!big_ref.empty() && err.empty());

        // Tool parameter named "req1" must not collide with fn0-req1 permutation rule
        std::string req_col = tool_call_gbnf(R"([{"name":"f","parameters":{"type":"object","properties":{"req1":{"type":"integer"},"b":{"type":"integer"}},"required":["req1","b"]}}])",
                                             ToolGrammarOptions{}, err);
        auto rg = Grammar::parse(req_col, err);
        CHECK(rg && ok(rg, "<tool_call>\n<function=f>\n<parameter=b>\n2\n</parameter>\n<parameter=req1>\n1\n</parameter>\n</function>\n</tool_call>"));

        // Property literally named "*" must not collide with additionalProperties sentinel
        auto star_only = build(R"({"type":"object","properties":{"*":{"type":"integer"}},"additionalProperties":false})");
        CHECK(star_only && ok(star_only, R"({"*":1})") && !ok(star_only, R"({"*":1,"*":2})"));

        auto star_req_addl = build(R"({"type":"object","properties":{"*":{"type":"integer"}},"required":["*"],"additionalProperties":{"type":"string"}})");
        CHECK(star_req_addl && ok(star_req_addl, R"({"*":1})") && ok(star_req_addl, R"({"*":1,"k":"v"})") &&
              !ok(star_req_addl, R"({"*":"v"})") && !ok(star_req_addl, R"({"*":1,"*":"v"})"));
    }

    // Strict count parsing, simultaneous minimum+exclusiveMinimum / maximum+exclusiveMaximum, exact INT64_MIN/INT64_MAX bounds
    {
        // get_count 32-bit truncation, negative wrap, and ERANGE overflow must fail
        for (const char* bad_cnt : {
                 R"({"type":"string","minLength":4294967296})",
                 R"({"type":"string","minLength":4294967297})",
                 R"({"type":"string","maxLength":2147483648})",
                 R"({"type":"string","minLength":99999999999999999999999})",
                 R"({"type":"array","items":{"type":"integer"},"minItems":4294967296})",
                 R"({"type":"array","items":{"type":"integer"},"maxItems":-1})",
             }) {
            err.clear();
            CHECK(json_schema_to_gbnf(bad_cnt, err).empty() && !err.empty());
        }
        // Simultaneous minimum + exclusiveMinimum / maximum + exclusiveMaximum keep the tighter bound
        auto both_min = build(R"({"type":"integer","minimum":0,"exclusiveMinimum":5})");
        CHECK(both_min && ok(both_min, "6") && ok(both_min, "100") && !ok(both_min, "5") && !ok(both_min, "0"));
        auto both_min2 = build(R"({"type":"integer","minimum":10,"exclusiveMinimum":5})");
        CHECK(both_min2 && ok(both_min2, "10") && !ok(both_min2, "9"));
        auto both_max = build(R"({"type":"integer","maximum":10,"exclusiveMaximum":5})");
        CHECK(both_max && ok(both_max, "4") && ok(both_max, "-5") && !ok(both_max, "5") && !ok(both_max, "10"));
        auto both_max2 = build(R"({"type":"integer","maximum":3,"exclusiveMaximum":5})");
        CHECK(both_max2 && ok(both_max2, "3") && !ok(both_max2, "4"));
        err.clear();
        CHECK(json_schema_to_gbnf(R"({"type":"integer","minimum":0,"exclusiveMinimum":9223372036854775807})", err).empty() && !err.empty());
        // Fractional bounds round inwards
        auto frac = build(R"({"type":"integer","minimum":0.5,"maximum":2.5})");
        CHECK(frac && ok(frac, "1") && ok(frac, "2") && !ok(frac, "0") && !ok(frac, "3"));
        auto frac_ex = build(R"({"type":"integer","exclusiveMinimum":1.5,"exclusiveMaximum":2.5})");
        CHECK(frac_ex && ok(frac_ex, "2") && !ok(frac_ex, "1") && !ok(frac_ex, "3"));
        // Exact INT64_MIN / INT64_MAX stay bounded (not erased as unbounded sentinel)
        auto min_i64 = build(R"({"type":"integer","minimum":-9223372036854775808})");
        CHECK(min_i64 && ok(min_i64, "-9223372036854775808") && ok(min_i64, "0") && !ok(min_i64, "-9223372036854775809"));
        auto max_i64 = build(R"({"type":"integer","maximum":9223372036854775807})");
        CHECK(max_i64 && ok(max_i64, "9223372036854775807") && ok(max_i64, "-1") && !ok(max_i64, "9223372036854775808"));
        auto exact_i64min = build(R"({"type":"integer","minimum":-9223372036854775808,"maximum":-9223372036854775808})");
        CHECK(exact_i64min && ok(exact_i64min, "-9223372036854775808") && !ok(exact_i64min, "-9223372036854775809") && !ok(exact_i64min, "-9223372036854775807"));
        auto up_to_i64max = build(R"({"type":"integer","minimum":5,"maximum":9223372036854775807})");
        CHECK(up_to_i64max && ok(up_to_i64max, "5") && ok(up_to_i64max, "9223372036854775807") && !ok(up_to_i64max, "4") && !ok(up_to_i64max, "9223372036854775808"));
        // Overflowing double bounds on the closed side fail cleanly
        for (const char* bad_bnd : {
                 R"({"type":"integer","minimum":1e309})",
                 R"({"type":"integer","maximum":-1e309})",
             }) {
            err.clear();
            CHECK(json_schema_to_gbnf(bad_bnd, err).empty() && !err.empty());
        }
    }

    // Reject "type": null / "" / non-string array elements; strict array index & RFC 6901 unescaping in $ref
    {
        for (const char* bad_type : {
                 R"({"type":null})",
                 R"({"type":""})",
                 R"({"type":["string",null]})",
                 R"({"type":[["string"]]})",
                 R"({"type":[123]})",
             }) {
            err.clear();
            CHECK(json_schema_to_gbnf(bad_type, err).empty() && !err.empty());
        }
        // RFC 6901 unescaping (~1 -> /, ~0 -> ~, ~01 -> ~1, ~10 -> /0) in resolve_ref()
        auto ptr = build(R"({
            "$defs": {
                "a/b": {"type": "integer"},
                "a~b": {"type": "boolean"},
                "~1": {"type": "string"},
                "/0": {"type": "null"}
            },
            "type": "object",
            "properties": {
                "p1": {"$ref": "#/$defs/a~1b"},
                "p2": {"$ref": "#/$defs/a~0b"},
                "p3": {"$ref": "#/$defs/~01"},
                "p4": {"$ref": "#/$defs/~10"}
            },
            "required": ["p1", "p2", "p3", "p4"],
            "additionalProperties": false
        })");
        CHECK(ptr && ok(ptr, R"({"p1":7,"p2":true,"p3":"ok","p4":null})") &&
              !ok(ptr, R"({"p1":"no","p2":true,"p3":"ok","p4":null})"));
        // Invalid JSON Pointer escape or malformed array index in resolve_ref() must fail
        for (const char* bad_ref : {
                 R"({"$defs":{"a~2b":{"type":"integer"}},"$ref":"#/$defs/a~2b"})",
                 R"({"$defs":{"a~":{"type":"integer"}},"$ref":"#/$defs/a~"})",
                 R"({"prefixItems":[{"type":"integer"}],"$ref":"#/prefixItems/0foo"})",
                 R"({"prefixItems":[{"type":"integer"}],"$ref":"#/prefixItems/+0"})",
                 R"({"prefixItems":[{"type":"integer"}],"$ref":"#/prefixItems/ 0"})",
                 R"({"prefixItems":[{"type":"integer"}],"$ref":"#/prefixItems/01"})",
                 R"({"prefixItems":[{"type":"integer"}],"$ref":"#/prefixItems/-0"})",
             }) {
            err.clear();
            CHECK(json_schema_to_gbnf(bad_ref, err).empty() && !err.empty());
        }
        // RFC 6901 unescaping in schema_tool_params.cpp deref() (tool parameter $ref to key with '/' and '~')
        std::string dg = tool_call_gbnf(R"([{
            "name": "f",
            "parameters": {
                "type": "object",
                "$defs": {"num/int~v": {"type": "integer"}},
                "properties": {"x": {"$ref": "#/$defs/num~1int~0v"}},
                "required": ["x"]
            }
        }])", ToolGrammarOptions{}, err);
        auto dgg = Grammar::parse(dg, err);
        CHECK(dgg && ok(dgg, "<tool_call>\n<function=f>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>") &&
              !pre(dgg, "<tool_call>\n<function=f>\n<parameter=x>\nhello"));
    }

    // Large array maxItems wraps a >kMaxRepetition group in (...)? and must parse cleanly
    for (const char* schema_json : {
             R"({"type":"array","items":{"type":"string"},"maxItems":2000})",
             R"({"type":"array","items":{"type":"string"},"maxItems":2001})",
         }) {
        auto arr = build(schema_json);
        CHECK(arr && ok(arr, "[]") && ok(arr, R"(["a"])") && ok(arr, R"(["a","b"])") && !ok(arr, "[1]"));
    }
}

// Strict free text applies only to a parameter whose value is free text; an enum keeps its listed values.
static void test_strict_keeps_required_enum() {
    std::string err;
    auto g = Grammar::parse(tool_call_gbnf(R"([{"name":"f","parameters":{"type":"object","properties":{"unit":{"type":"string","enum":["c","f"]},"city":{"type":"string"}},"required":["unit","city"]}}])",
                                           ToolGrammarOptions{}, err), err);
    CHECK(g);
    if (!g) return;
    const std::string head = "<tool_call>\n<function=f>\n";
    const std::string tail = "</function>\n</tool_call>";
    auto par = [](const std::string& k, const std::string& v) {
        return "<parameter=" + k + ">\n" + v + "\n</parameter>\n";
    };
    CHECK(call_ok(g, head + par("unit", "c") + par("city", "Paris") + tail));
    CHECK(call_ok(g, head + par("city", "Paris") + par("unit", "f") + tail));
    CHECK(!pre(g, head + par("unit", "k")));
    CHECK(!pre(g, head + par("city", "Paris") + par("unit", "k")));
}

// The reserved leading object branch must survive both the strict and the final relaxed text rules.
static void test_required_text_or_object() {
    std::string err;
    auto g = Grammar::parse(tool_call_gbnf(R"([{"name":"f","parameters":{"type":"object","properties":{"p":{"anyOf":[{"type":"string"},{"type":"object","properties":{"type":{"const":"stop"}},"required":["type"],"additionalProperties":false}]},"flag":{"type":"boolean"}},"required":["p","flag"]}}])",
                                           ToolGrammarOptions{}, err), err);
    CHECK(g);
    if (!g) return;
    const std::string head = "<tool_call>\n<function=f>\n";
    const std::string flag = "<parameter=flag>\ntrue\n</parameter>\n";
    const std::string tail = "</function>\n</tool_call>";
    auto par = [](const std::string& v) { return "<parameter=p>\n" + v + "\n</parameter>\n"; };
    for (const std::string& v : {std::string("a\n</parameter>\nb"), std::string("{"), std::string("{draft} update"),
                                 std::string("{ label}"), std::string("{{name}}"), std::string(R"({"type":"stop"})")}) {
        CHECK(call_ok(g, head + par(v) + flag + tail));
        CHECK(call_ok(g, head + flag + par(v) + tail));
    }
    for (const std::string& v : {std::string(" \n") + R"({"type":"bogus"})",
                                 std::string("{ \t}"), std::string("{ \n\"type\":\"bogus\"}")}) {
        CHECK(!call_ok(g, head + par(v) + flag + tail));
        CHECK(!call_ok(g, head + flag + par(v) + tail));
    }
    CHECK(!call_ok(g, head + par("{\n</parameter>") + flag + tail));
    CHECK(!pre(g, head + "<parameter=p>\n{\n</parameter>\n</pre>"));
    CHECK(call_ok(g, head + flag + par("{\n</parameter>") + tail));
    // Non-Qwen shared-opener form (add_free_text KMP path): brace-led text passes while closing tag and bogus objects fail.
    ToolForm saved = tool_form(), kf = saved;
    kf.param_close = "</parameter>";
    set_tool_form(kf);
    auto kg = Grammar::parse(tool_call_gbnf(R"([{"name":"f","parameters":{"type":"object","properties":{"p":{"anyOf":[{"type":"string"},{"type":"object","properties":{"type":{"const":"stop"}},"required":["type"],"additionalProperties":false}]}},"required":["p"]}}])",
                                            ToolGrammarOptions{}, err), err);
    set_tool_form(saved);
    auto kcall = [&](const std::string& v) { return head + "<parameter=p>\n" + v + "</parameter>" + tail; };
    CHECK(kg && call_ok(kg, kcall("{")) && call_ok(kg, kcall("{draft} update")) && call_ok(kg, kcall("{{name}}")) &&
          call_ok(kg, kcall(R"({"type":"stop"})")) && !call_ok(kg, kcall("{ \t}")) &&
          !call_ok(kg, kcall("{ \n\"type\":\"bogus\"}")) && !call_ok(kg, kcall("{</parameter>")));
}

}  // namespace grammar_schema_test

using namespace grammar_schema_test;

int run_grammar_schema_test() {
    set_test_tool_form();
    test_json_args();
    test_request();
    test_scalars();
    test_enum_const();
    test_object();
    test_array_nested();
    test_ref();
    test_tools();
    test_section_lengths();
    test_ernie55_tool_form();
    test_message_per_call_form();
    test_answer_header_form();
    test_shared_block_tool_form();
    test_text_unions();
    test_bare_type_unions();
    test_union_parameters();
    test_open_parameters();
    test_empty_invoke_close();
    test_optional_after_undeclared();
    test_control_escapes();
    test_pattern_shorthand_classes();
    test_multibyte_text_end();
    test_boolean_schemas();
    test_schema_regressions();
    test_unordered_nested_objects();
    test_mixed_union_and_param_close_exclusion();
    test_strict_keeps_required_enum();
    test_required_text_or_object();
    if (g_fail) { std::printf("grammar_schema_test: %d failures\n", g_fail); return 1; }
    std::printf("grammar_schema_test: ok\n");
    return 0;
}
