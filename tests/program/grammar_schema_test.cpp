// tests/program/grammar_schema_test.cpp - schema-to-GBNF and the tool-call grammar, checked by running JSON text and
// tool-call text through the parsed grammar.
#include "grammar_schema_fixture.hpp"
#include "tool_form_fixture.hpp"
#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/schema.hpp"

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

#include "grammar_schema_regressions.inc"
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

static void test_schema_dos_limits() {
    std::string err;
    // 1. Deep $ref chain (1000 refs -> depth limit error, no stack overflow)
    {
        std::string s = "{\"$ref\":\"#/$defs/r0\",\"$defs\":{";
        for (int i = 0; i < 1000; ++i) {
            if (i > 0) s += ",";
            s += "\"r" + std::to_string(i) + "\":";
            s += (i + 1 < 1000) ? "{\"$ref\":\"#/$defs/r" + std::to_string(i + 1) + "\"}" : "{\"type\":\"string\"}";
        }
        s += "}}";
        CHECK(json_schema_to_gbnf(s, err).empty() && !err.empty());
    }
    // 2. Many optional properties (10000 -> iterative rest chain + rule limit, no stack overflow)
    {
        std::string s = "{\"type\":\"object\",\"properties\":{";
        for (int i = 0; i < 10000; ++i) {
            if (i > 0) s += ",";
            s += "\"p" + std::to_string(i) + "\":{\"type\":\"string\"}";
        }
        s += "}}";
        CHECK(json_schema_to_gbnf(s, err).empty() && !err.empty());
    }
    // Not a limit case: an agent's tool list, twelve tools of fifty bounded lists, shares the rules its repetitions unroll to
    {
        std::string s = "[";
        for (int i = 0; i < 12; ++i) {
            s += (i ? ",{\"name\":\"t" : "{\"name\":\"t") + std::to_string(i) + "\",\"parameters\":{\"type\":\"object\",\"properties\":{";
            for (int k = 0; k < 50; ++k)
                s += (k ? ",\"p" : "\"p") + std::to_string(k) +
                     "\":{\"type\":\"array\",\"maxItems\":100,\"items\":{\"type\":\"string\",\"maxLength\":200}}";
            s += "}}}";
        }
        const std::string gbnf = tool_call_gbnf(s + "]", {}, err);
        CHECK(!gbnf.empty());
        const auto g = Grammar::parse(gbnf, err);
        CHECK(g != nullptr);
        const std::string call = "<tool_call>\n<function=t7>\n<parameter=p49>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call>";
        CHECK(g && call_ok(g, call));
    }
    // 3. Very long property name with additionalProperties: true (trie depth limit, no stack overflow)
    {
        std::string name(1000, 'a');
        std::string s = "{\"type\":\"object\",\"properties\":{\"" + name + "\":{\"type\":\"string\"}},\"additionalProperties\":true}";
        CHECK(json_schema_to_gbnf(s, err).empty() && !err.empty());
    }
    // 4. Exponential allOf diamond (40 levels -> memoized in O(N), finishes instantly)
    {
        std::string s = "{\"$ref\":\"#/$defs/d0\",\"$defs\":{";
        for (int i = 0; i < 40; ++i) {
            if (i > 0) s += ",";
            s += "\"d" + std::to_string(i) + "\":";
            if (i + 1 < 40)
                s += "{\"allOf\":[{\"$ref\":\"#/$defs/d" + std::to_string(i + 1) + "\"},{\"$ref\":\"#/$defs/d" + std::to_string(i + 1) + "\"}]}";
            else
                s += "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\"}}}";
        }
        s += "}}";
        CHECK(!json_schema_to_gbnf(s, err).empty());
    }
    // 5. Duplicate type array nested 16 levels (deduplicated, small grammar)
    {
        std::string s = "{\"type\":\"string\"}";
        for (int i = 0; i < 16; ++i) {
            s = "{\"type\":[\"object\",\"object\"],\"properties\":{\"a\":" + s + "}}";
        }
        const std::string gbnf = json_schema_to_gbnf(s, err);
        CHECK(!gbnf.empty() && gbnf.size() < 65536);
    }
    // 6. Deeply nested GBNF parentheses (no stack overflow)
    {
        std::string g = "root ::= " + std::string(400, '(') + "\"a\"" + std::string(400, ')');
        CHECK(!Grammar::parse(g, err) && !err.empty());
    }
}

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
    test_required_key_order();
    test_mixed_union_and_param_close_exclusion();
    test_strict_keeps_required_enum();
    test_required_text_or_object();
    test_schema_dos_limits();
    if (g_fail) { std::printf("grammar_schema_test: %d failures\n", g_fail); return 1; }
    std::printf("grammar_schema_test: ok\n");
    return 0;
}
