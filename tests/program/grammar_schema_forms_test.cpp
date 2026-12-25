// tests/program/grammar_schema_forms_test.cpp - grammar_schema_test cases: JSON-argument forms, the ERNIE and shared-block
// tool forms, open parameters, unordered nested objects, required key order and the union/param-close exclusion.
#include "grammar_schema_fixture.hpp"

namespace grammar_schema_test {
// A form with JSON arguments, each call its own block opened by a header that a text block shares.
void test_json_args() {
    ToolForm f;
    f.call_open = "<|m|>";
    f.fn_mid = "<|j|>{\"name\":{name},\"args\":";
    f.fn_close = "}";
    f.call_close = "<|e|>";
    f.json_args = true;
    f.trigger_pattern = "<\\|m\\|>[^<]";
    const ToolForm saved = tool_form();
    set_tool_form(f);
    std::string err;
    const char* tools = R"([{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}},{"name":"ping"}])";
    auto g = Grammar::parse(tool_call_gbnf(tools, ToolGrammarOptions{}, err), err);
    CHECK(g);
    if (g) {
        const std::string head = "<|m|>get_weather<|j|>{\"name\":\"get_weather\",\"args\":";
        CHECK(call_ok(g, head + "{\"city\":\"Paris\"}}<|e|>"));
        CHECK(call_ok(g, head + "{\"city\":\"Paris\",\"days\":3}}<|e|>"));
        CHECK(!pre(g, head + "{\"days\":3}"));                                  // city is required
        CHECK(!pre(g, head + "{\"city\":3"));                                   // a string
        CHECK(!pre(g, "<|m|>get_weather<|j|>{\"name\":\"ping\""));              // the name repeats the call's
        CHECK(call_ok(g, "<|m|>ping<|j|>{\"name\":\"ping\",\"args\":{}}<|e|>"));
        CHECK(call_ok(g, head + "{\"city\":\"Oslo\"}}<|e|><|m|>ping<|j|>{\"name\":\"ping\",\"args\":{\"x\":[1]}}<|e|>"));
    }
    auto r = grammar_from_request(R"({"kind":"tools","tool_choice":"auto","tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}}]})", err);
    CHECK(r.grammar && r.triggers.patterns.size() == 1 && r.triggers.words.empty());
    if (r.grammar) {
        GrammarState s(r.grammar, r.triggers);
        CHECK(s.accept("<|m|>") && s.accept("<|t|>Let me check.<|e|>") && !s.active());   // a text block: no call
        CHECK(s.accept("<|m|>") && s.accept("ping") && s.active());
        CHECK(s.accept("<|j|>{\"name\":\"ping\",\"args\":{\"n\":5}}<|e|>") && s.accepting());
        GrammarState t(r.grammar, r.triggers);
        CHECK(t.accept("<|m|>") && !t.allows("pong<|j|>"));
    }
    // A model that writes the argument keys sorted: they come in that order, the required ones in place.
    f.sorted_args = true;
    set_tool_form(f);
    const char* sorted = R"([{"name":"search","parameters":{"type":"object","properties":{"query":{"type":"string"},"num_results":{"type":"integer"}},"required":["query"]}},)"
                         R"({"name":"window","parameters":{"type":"object","properties":{"time_min":{"type":"string"},"time_max":{"type":"string"}}}},)"
                         R"({"name":"doc","parameters":{"type":"object","properties":{"title":{"type":"string"},"content":{"type":"string"},"folder":{"type":"string"}},"required":["title","content"]}}])";
    auto sg = Grammar::parse(tool_call_gbnf(sorted, ToolGrammarOptions{}, err), err);
    CHECK(sg);
    if (sg) {
        const std::string s = "<|m|>search<|j|>{\"name\":\"search\",\"args\":";
        CHECK(call_ok(sg, s + "{\"num_results\":3,\"query\":\"x\"}}<|e|>"));
        CHECK(call_ok(sg, s + "{\"query\":\"x\"}}<|e|>"));
        CHECK(!pre(sg, s + "{\"num_results\":3}"));                             // query is required
        CHECK(!pre(sg, s + "{\"query\":\"x\",\"num_results\""));               // out of order
        const std::string w = "<|m|>window<|j|>{\"name\":\"window\",\"args\":";
        CHECK(call_ok(sg, w + "{\"time_max\":\"b\",\"time_min\":\"a\"}}<|e|>"));
        CHECK(call_ok(sg, w + "{\"time_min\":\"a\"}}<|e|>"));
        CHECK(call_ok(sg, w + "{}}<|e|>"));
        CHECK(!pre(sg, w + "{\"time_min\":\"a\",\"time_max\""));
        const std::string d = "<|m|>doc<|j|>{\"name\":\"doc\",\"args\":";
        CHECK(call_ok(sg, d + "{\"content\":\"c\",\"folder\":\"f\",\"title\":\"t\"}}<|e|>"));
        CHECK(call_ok(sg, d + "{\"content\":\"c\",\"title\":\"t\"}}<|e|>"));
        CHECK(!pre(sg, d + "{\"folder\":\"f\",\"title\""));                      // content is required
        CHECK(!ok(sg, d + "{\"content\":\"c\"}}<|e|>"));                         // title is required
    }
    set_tool_form(saved);
}

void test_ernie55_tool_form() {
    ToolForm saved = tool_form();
    ToolForm ef;
    ef.call_open = "<ernie:tool_call>\n";
    ef.call_close = "\n</ernie:tool_call>";
    ef.fn_open = "<invoke name=\"";
    ef.fn_mid = "\">";
    ef.fn_close = "</invoke>";
    ef.param_open = "<parameter name=\"";
    ef.param_mid_text = "\">";
    ef.param_mid_value = "\">";
    ef.param_close = "</parameter>";
    ef.text_end = "</parameter>";
    ef.calls_share_block = true;
    ef.trigger = "<ernie:tool_call>";
    set_tool_form(ef);

    std::string err;
    const std::string tools = R"([
        {"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}},"required":["command"]}},
        {"name":"ping","parameters":{"type":"object","properties":{}}}
    ])";
    auto g = Grammar::parse(tool_call_gbnf(tools, ToolGrammarOptions{}, err), err);
    set_tool_form(saved);
    CHECK(g && err.empty());
    if (!g) return;

    // Single call, multi-param call, zero-param call, and parallel calls in one shared block.
    CHECK(call_ok(g, "<ernie:tool_call>\n<invoke name=\"bash\"><parameter name=\"command\">ls -la</parameter></invoke>\n</ernie:tool_call>"));
    CHECK(call_ok(g, "<ernie:tool_call>\n<invoke name=\"bash\"><parameter name=\"command\">ls</parameter><parameter name=\"timeout\">30</parameter></invoke>\n</ernie:tool_call>"));
    CHECK(call_ok(g, "<ernie:tool_call>\n<invoke name=\"ping\"></invoke>\n</ernie:tool_call>"));
    CHECK(call_ok(g, "<ernie:tool_call>\n<invoke name=\"bash\"><parameter name=\"command\">pwd</parameter></invoke>\n<invoke name=\"ping\"></invoke>\n</ernie:tool_call>"));
    // Reject spurious newlines after <invoke name="..."> or </parameter>.
    CHECK(!pre(g, "<ernie:tool_call>\n<invoke name=\"bash\">\n<parameter name=\"command\">ls</parameter></invoke>\n</ernie:tool_call>"));
    CHECK(!pre(g, "<ernie:tool_call>\n<invoke name=\"bash\"><parameter name=\"command\">ls</parameter>\n</invoke>\n</ernie:tool_call>"));
}

// A model that writes each call as a message of its own (Muse Glimmer): the join closes one message and opens the next
// to the tool that call names, and the reply ends on the last call.
void test_message_per_call_form() {
    const ToolForm saved = tool_form();
    ToolForm f;
    f.call_open = "<fc>\n";
    f.call_close = "</fc>";
    f.fn_open = "<inv name=\"";
    f.fn_mid = "\">\n";
    f.fn_close = "</inv>\n";
    f.param_open = "<p name=\"";
    f.param_mid_text = f.param_mid_value = "\">";
    f.param_close = "</p>\n";
    f.text_end = "</p>";
    f.trigger = "<fc>";
    f.call_head = " to=";
    f.call_join = "<eom><start>to=";
    f.call_join_end = "<msg>";
    set_tool_form(f);
    std::string err;
    const char* tools = R"([{"name":"fact","parameters":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}},{"name":"ping"}])";
    auto g = Grammar::parse(tool_call_gbnf(tools, ToolGrammarOptions{}, err), err);
    ToolGrammarOptions single;
    single.multiple_calls = false;
    auto one = Grammar::parse(tool_call_gbnf(tools, single, err), err);
    ToolGrammarOptions head_multi;
    head_multi.include_head = true;
    auto g_head = Grammar::parse(tool_call_gbnf(tools, head_multi, err), err);
    ToolGrammarOptions head_single;
    head_single.multiple_calls = false;
    head_single.include_head = true;
    auto one_head = Grammar::parse(tool_call_gbnf(tools, head_single, err), err);
    ToolGrammarOptions take;
    take.take_head = true;
    auto g_take = Grammar::parse(tool_call_gbnf(tools, take, err), err);
    set_tool_form(saved);
    CHECK(g && one && g_head && one_head);
    if (!g || !one || !g_head || !one_head) return;
    const std::string fact5 = "<fc>\n<inv name=\"fact\">\n<p name=\"n\">5</p>\n</inv>\n</fc>";
    const std::string fact7 = "<fc>\n<inv name=\"fact\">\n<p name=\"n\">7</p>\n</inv>\n</fc>";
    const std::string ping = "<fc>\n<inv name=\"ping\">\n</inv>\n</fc>";
    CHECK(ok(g, fact5));
    CHECK(ok(g, fact5 + "<eom><start>to=fact<msg>" + fact7));
    CHECK(ok(g, fact5 + "<eom><start>to=fact<msg>" + fact7 + "<eom><start>to=ping<msg>" + ping));
    CHECK(!pre(g, fact5 + fact7));                                   // a call is a message of its own
    CHECK(!pre(g, fact5 + "<eom><start>to=ping<msg>" + fact7));      // the header names the call's tool
    CHECK(!pre(g, fact5 + "<eom><start>to=other"));                  // a tool of the request
    CHECK(ok(one, fact5) && !pre(one, fact5 + "<eom>"));              // parallel calls off: one call
    CHECK(ok(g_head, " to=fact<msg>" + fact5));
    CHECK(ok(g_head, " to=fact<msg>" + fact5 + "<eom><start>to=ping<msg>" + ping));
    CHECK(!pre(g_head, " to=user<msg>hi"));
    CHECK(!pre(g_head, " to=self<msg>plan"));
    CHECK(!pre(g_head, " to=commentary<msg>wait"));
    CHECK(!pre(g_head, " to=ping<msg>" + fact5));
    CHECK(ok(one_head, " to=fact<msg>" + fact5) && !pre(one_head, " to=fact<msg>" + fact5 + "<eom>"));
    CHECK(g_take && ok(g_take, fact5) && ok(g_take, " to=fact<msg>" + fact5 + "<eom><start>to=ping<msg>" + ping));   // with its header or without
    CHECK(g_take && !pre(g_take, " to=ping<msg>" + fact5) && !pre(g_take, " to=user<msg>hi"));
}

// A reply of messages with their recipients in front: a JSON answer is held from its message's header on, the thinking
// before it is free, and with tools a call is held from its own trigger on.
void test_answer_header_form() {
    const ToolForm saved = tool_form();
    const ReplyForm saved_reply = reply_form();
    ToolForm f;
    f.call_open = "<fc>\n";
    f.call_close = "</fc>";
    f.fn_open = "<inv name=\"";
    f.fn_mid = "\">\n";
    f.fn_close = "</inv>\n";
    f.param_open = "<p name=\"";
    f.param_mid_text = f.param_mid_value = "\">";
    f.param_close = "</p>\n";
    f.text_end = "</p>";
    f.trigger = "<fc>";
    set_tool_form(f);
    ReplyForm r;
    r.answer_header = " to=user<msg>";
    set_reply_form(r);
    std::string err;
    const std::string schema = R"("schema":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false})";
    const RequestGrammar plain = grammar_from_request("{\"kind\":\"json_schema\"," + schema + "}", err);
    const RequestGrammar tools = grammar_from_request("{\"kind\":\"json_schema\"," + schema +
                                                      R"(,"tools":[{"name":"ping"},{"name":"pong"}]})", err);
    set_tool_form(saved);
    set_reply_form(saved_reply);
    CHECK(err.empty() && plain.grammar && tools.grammar);
    if (!plain.grammar || !tools.grammar) return;
    const auto run = [](const RequestGrammar& g, const std::string& text, bool& ends) {
        GrammarState s(g.grammar, g.triggers);
        for (char c : text)
            if (!s.accept(std::string_view(&c, 1))) return false;
        ends = s.active() && s.accepting();
        return true;
    };
    const std::string think = " to=self<msg>{\"n\": is it 5?} <eom><start>assistant";
    const std::string ping = "<fc>\n<inv name=\"ping\">\n</inv>\n</fc>";
    bool ends = false;
    for (const RequestGrammar* g : {&plain, &tools}) {
        CHECK(g->triggers.lazy());
        CHECK(run(*g, think + " to=user<msg>{\"n\": 5}", ends) && ends);
        CHECK(run(*g, " to=user<msg>{\"n\": 5}", ends) && ends);        // thinking is not required
        CHECK(!run(*g, think + " to=user<msg>The number", ends));          // the answer is the value alone
        CHECK(!run(*g, think + " to=user<msg>{\"n\": 5} and more", ends));
        CHECK(run(*g, think + " to=user<msg>{\"n\": ", ends) && !ends);
    }
    CHECK(run(tools, think + " to=ping<msg>" + ping, ends) && ends);
    CHECK(!run(tools, think + " to=ping<msg><fc>\n<inv name=\"other", ends));
}

void test_shared_block_tool_form() {
    // calls_share_block = true accepts adjacent and newline-separated calls inside one block
    const ToolForm saved = tool_form();
    ToolForm hf;
    hf.call_open = "<tool_calls:opensource>";
    hf.call_close = "</tool_calls:opensource>";
    hf.fn_open = "<tool_call:opensource>";
    hf.fn_close = "</tool_call:opensource>";
    hf.param_open = "<arg_key:opensource>";
    hf.param_mid_text = "</arg_key:opensource><arg_value:opensource>";
    hf.param_mid_value = "</arg_key:opensource><arg_value:opensource>";
    hf.param_close = "</arg_value:opensource>";
    hf.text_end = "</arg_value:opensource>";
    hf.calls_share_block = true;
    hf.trigger = "<tool_calls:opensource>";
    set_tool_form(hf);
    std::string err;
    std::string hg = tool_call_gbnf(R"([{"name":"ping","parameters":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}])",
                                    ToolGrammarOptions{}, err);
    set_tool_form(saved);
    auto hgg = Grammar::parse(hg, err);
    CHECK(hgg);
    const std::string c1 = "<tool_call:opensource>ping<arg_key:opensource>n</arg_key:opensource><arg_value:opensource>1</arg_value:opensource></tool_call:opensource>";
    const std::string c2 = "<tool_call:opensource>ping<arg_key:opensource>n</arg_key:opensource><arg_value:opensource>2</arg_value:opensource></tool_call:opensource>";
    CHECK(hgg && ok(hgg, "<tool_calls:opensource>" + c1 + "</tool_calls:opensource>"));
    CHECK(hgg && ok(hgg, "<tool_calls:opensource>" + c1 + c2 + "</tool_calls:opensource>"));          // adjacent
    CHECK(hgg && ok(hgg, "<tool_calls:opensource>" + c1 + "\n" + c2 + "</tool_calls:opensource>"));   // newline-separated
    CHECK(hgg && !ok(hgg, "<tool_calls:opensource>" + c1 + "</tool_calls:opensource><tool_calls:opensource>" + c2 + "</tool_calls:opensource>"));
}

// A tool whose parameter schema is open takes <parameter=NAME> items it does not declare, as the JSON-schema path does:
// additionalProperties true (free text), a schema (a value of it), or a schema that declares no properties at all.
// A tool that declares properties and says nothing about additionalProperties stays closed (#995).
void test_open_parameters() {
    std::string err;
    auto tool = [&](const std::string& params) {
        return Grammar::parse(tool_call_gbnf(R"([{"name":"run","parameters":)" + params + "}]", ToolGrammarOptions{}, err), err);
    };
    const std::string head = "<tool_call>\n<function=run>\n";
    const std::string tail = "</function>\n</tool_call>";
    auto par = [](const std::string& k, const std::string& v) {
        return "<parameter=" + k + ">\n" + v + "\n</parameter>\n";
    };
    // {"type":"object"} declares no properties: any parameter, any value
    auto any = tool(R"({"type":"object"})");
    CHECK(any && call_ok(any, head + par("action", "list") + tail));
    CHECK(any && call_ok(any, head + par("action", "list") + par("filter", "a b") + tail));
    CHECK(any && call_ok(any, head + tail));
    // the same when it says additionalProperties: true explicitly
    auto open = tool(R"({"type":"object","properties":{},"additionalProperties":true})");
    CHECK(open && call_ok(open, head + par("anything", "goes") + tail));
    // declared parameters first, then the ones it does not declare
    auto declared_open = tool(R"({"type":"object","properties":{"mode":{"type":"string"}},"required":["mode"],
        "additionalProperties":true})");
    CHECK(declared_open && call_ok(declared_open, head + par("mode", "x") + tail));
    CHECK(declared_open && call_ok(declared_open, head + par("mode", "x") + par("detail", "all of it") + tail));
    CHECK(declared_open && !pre(declared_open, head + par("detail", "early")));
    auto boolean_open = tool(R"({"type":"object","properties":{"include_bearing":{"type":"boolean"},
        "reserved":false,"extra-name":{"type":"integer"}},"additionalProperties":true})");
    CHECK(boolean_open && call_ok(boolean_open, head + par("include_bearing", "true") + tail));
    CHECK(boolean_open && !call_ok(boolean_open, head + par("include_bearing", "True") + tail));
    CHECK(boolean_open && !call_ok(boolean_open, head + par("include_bearing", "1") + tail));
    CHECK(boolean_open && !call_ok(boolean_open, head + par("reserved", "anything") + tail));
    CHECK(boolean_open && call_ok(boolean_open, head + par("extra-name", "3") + tail));
    CHECK(boolean_open && !call_ok(boolean_open, head + par("extra-name", "three") + tail));
    CHECK(boolean_open && call_ok(boolean_open, head + par("include", "True") + tail));
    CHECK(boolean_open && call_ok(boolean_open, head + par("include_bearing2", "1") + tail));
    CHECK(boolean_open && call_ok(boolean_open, head + par("include_bearings-extra", "free form") + tail));
    // a schema for additionalProperties types the values it takes
    auto typed = tool(R"({"type":"object","additionalProperties":{"type":"integer"}})");
    CHECK(typed && call_ok(typed, head + par("start", "3") + par("count", "10") + tail));
    CHECK(typed && !pre(typed, head + par("start", "three")));
    // a "properties" key, even {}, keeps it closed, as in the JSON path: the tool takes no parameter
    auto empty = tool(R"({"type":"object","properties":{}})");
    CHECK(empty && call_ok(empty, head + tail));
    CHECK(empty && !pre(empty, head + par("action", "list")));
    // ... unless it says additionalProperties: true
    auto empty_open = tool(R"({"type":"object","properties":{},"additionalProperties":true})");
    CHECK(empty_open && call_ok(empty_open, head + par("action", "list") + tail));
    // closed when it declares properties and additionalProperties: false, or declares properties and says nothing
    auto closed = tool(R"({"type":"object","properties":{"mode":{"type":"string"}},"required":["mode"],
        "additionalProperties":false})");
    CHECK(closed && call_ok(closed, head + par("mode", "x") + tail));
    CHECK(closed && !pre(closed, head + par("mode", "x") + par("extra", "1")));
    auto declared = tool(R"({"type":"object","properties":{"mode":{"type":"string"}},"required":["mode"]})");
    CHECK(declared && !pre(declared, head + par("mode", "x") + par("extra", "1")));
    // a parameter whose value is an object with "properties": {} is how generators write "any object" (#3492): it takes
    // keys, while an object with declared properties stays closed
    auto free_obj = tool(R"({"type":"object","properties":{"cfg":{"type":"object","properties":{},"required":[]},
        "fixed":{"type":"object","properties":{"a":{"type":"integer"}}}},"required":["cfg"]})");
    CHECK(free_obj && call_ok(free_obj, head + par("cfg", R"({"values": ["Car", "Truck"]})") + tail));
    CHECK(free_obj && call_ok(free_obj, head + par("cfg", "{}") + tail));
    CHECK(free_obj && !pre(free_obj, head + par("cfg", "{}") + "<parameter=fixed>\n" + R"({"b")"));
}

// DeepSeek-V4.1's template writes a call with no parameter as `invoke name="N">\n` + no parameter line + `\n</invoke>`.
// The form's fn_close_empty takes that spelling for a tool with no required parameter; taking only `">\n</invoke>`
// put the model on a parameter line, where it wrote a parameter the tool does not take.
void test_empty_invoke_close() {
    const ToolForm saved = tool_form();
    std::string err;
    const std::string dsml = "\xef\xbd\x9c" "DSML\xef\xbd\x9c";
    ToolForm ds;
    ds.call_open = "<" + dsml + " calls>\n";
    ds.call_close = "\n</" + dsml + " calls>";
    ds.fn_open = "<" + dsml + " invoke name=\"";
    ds.fn_mid = "\">\n";
    ds.fn_close = "</" + dsml + " invoke>";
    ds.fn_close_empty = "\n" + ds.fn_close;
    ds.param_open = "<" + dsml + " parameter name=\"";
    ds.param_mid_text = "\" string=\"true\">";
    ds.param_mid_value = "\" string=\"false\">";
    ds.param_close = "</" + dsml + " parameter>\n";
    ds.text_end = "</" + dsml + " parameter>";
    ds.calls_share_block = true;
    ds.trigger = "<" + dsml + " calls>";
    set_tool_form(ds);
    auto call = [&](const std::string& fn, const std::string& inner) {
        return ds.call_open + ds.fn_open + fn + ds.fn_mid + inner + ds.call_close;
    };
    const std::string close = ds.fn_close, empty = ds.fn_close_empty;
    const std::string mode = ds.param_open + "mode" + ds.param_mid_text + "x" + ds.param_close;
    const char* tools = R"([{"name":"compile","parameters":{"type":"object","properties":{}}},
        {"name":"ping","parameters":{"type":"object"}},
        {"name":"opt","parameters":{"type":"object","properties":{"mode":{"type":"string"}}}},
        {"name":"req","parameters":{"type":"object","properties":{"mode":{"type":"string"}},"required":["mode"]}}])";
    ToolGrammarOptions opt;
    opt.multiple_calls = true;
    auto g = Grammar::parse(tool_call_gbnf(tools, opt, err), err);
    CHECK(g);
    if (g) {
        CHECK(call_ok(g, call("compile", empty)));                 // the template's spelling
        CHECK(call_ok(g, call("compile", close)));                 // the one taken before stays valid
        CHECK(call_ok(g, call("ping", empty)));                    // an open tool too
        CHECK(call_ok(g, call("opt", empty)));                     // only optional parameters
        CHECK(call_ok(g, call("opt", mode + close)));
        CHECK(!call_ok(g, call("opt", mode + empty)));             // after a parameter the gap is param_close's
        CHECK(!call_ok(g, call("req", empty)));                    // a required parameter cannot be left out
        CHECK(call_ok(g, call("req", mode + close)));
        CHECK(!pre(g, call("compile", "\n\n")));                   // one gap, not any whitespace
        CHECK(call_ok(g, ds.call_open + ds.fn_open + "compile" + ds.fn_mid + empty + "\n" +
                             ds.fn_open + "ping" + ds.fn_mid + empty + ds.call_close));   // two calls in one block
    }
    // a form without fn_close_empty keeps its grammar: no extra newline before the close
    ToolForm plain = ds;
    plain.fn_close_empty.clear();
    set_tool_form(plain);
    auto gp = Grammar::parse(tool_call_gbnf(tools, opt, err), err);
    CHECK(gp && call_ok(gp, call("compile", close)));
    CHECK(gp && !call_ok(gp, call("compile", empty)));
    set_tool_form(saved);
}

// An open tool takes its optional parameters and the ones it does not declare in any order. Before, an optional
// parameter could not follow an undeclared one, and the undeclared name excludes the declared names, so the model was
// refused the ">" after the name it wanted and went on writing it with its value: <parameter=confirmedtrue>.
void test_optional_after_undeclared() {
    std::string err;
    auto tool = [&](const std::string& params) {
        return Grammar::parse(tool_call_gbnf(R"([{"name":"rec","parameters":)" + params + "}]", ToolGrammarOptions{}, err), err);
    };
    const std::string head = "<tool_call>\n<function=rec>\n";
    const std::string tail = "</function>\n</tool_call>";
    auto par = [](const std::string& k, const std::string& v) {
        return "<parameter=" + k + ">\n" + v + "\n</parameter>\n";
    };
    auto g = tool(R"({"type":"object","properties":{"name":{"type":"string"},"city":{"type":"string"},
        "confirmed":{"type":["boolean","string"]},"notify":{"type":"boolean"}},"required":["name"],
        "additionalProperties":true})");
    CHECK(g);
    if (!g) return;
    const std::string n = par("name", "Ada");
    CHECK(call_ok(g, head + n + par("street", "Main St 4") + par("confirmed", "true") + tail));
    CHECK(call_ok(g, head + n + par("city", "Bern") + par("street", "Main St 4") + par("city", "Basel") + tail));
    CHECK(call_ok(g, head + n + par("street", "Main St 4") + par("notify", "false") + par("zip", "3000") + tail));
    CHECK(pre(g, head + n + par("street", "Main St 4") + "<parameter=confirmed>"));
    // a declared parameter keeps its type after an undeclared one
    CHECK(!pre(g, head + n + par("street", "Main St 4") + "<parameter=notify>\nTrue"));
    // undeclared parameters still come after the required ones
    CHECK(!pre(g, head + par("street", "Main St 4")));
    // closed, it still takes no undeclared parameter
    auto closed = tool(R"({"type":"object","properties":{"name":{"type":"string"},"city":{"type":"string"}},
        "required":["name"],"additionalProperties":false})");
    CHECK(closed && call_ok(closed, head + n + par("city", "Bern") + tail));
    CHECK(closed && !pre(closed, head + n + par("street", "Main St 4")));
}

// Tool-call JSON objects accept keys in any order when not sorted by a top-level sorted_args form:
// declared keys keep their types/enums, additionalProperties still rejects declared names in additional-k,
// required keys are still enforced, and standalone json_schema_to_gbnf stays unchanged.
void test_unordered_nested_objects() {
    std::string err;
    const std::string tail = "\n</parameter>\n</function>\n</tool_call>";

    // XML parameter holding an open nested object with optional declared properties:
    // emitting an earlier declared key ("feed_method") after later ones ("amount", "unit") must not trap in not_strings.
    const char* open_nested = R"([{"name":"log","parameters":{"type":"object","properties":{
        "event_type":{"type":"string","enum":["feed","note"]},
        "details":{"type":"object","properties":{
            "food":{"type":"string"},
            "feed_method":{"type":"string","enum":["breast","bottle"]},
            "amount":{"type":"number"},
            "unit":{"type":"string","enum":["oz","ml"]}
        },"additionalProperties":true}
    },"required":["event_type","details"]}}])";
    auto g = Grammar::parse(tool_call_gbnf(open_nested, ToolGrammarOptions{}, err), err);
    CHECK(g);
    const std::string head = "<tool_call>\n<function=log>\n<parameter=event_type>\nfeed\n</parameter>\n<parameter=details>\n";
    CHECK(g && call_ok(g, head + R"({"amount": 3, "unit": "oz", "feed_method": "bottle"})" + tail));
    CHECK(g && call_ok(g, head + R"({"feed_method": "bottle", "amount": 3, "unit": "oz"})" + tail));
    CHECK(g && call_ok(g, head + R"({"unit": "oz", "extra": "ok", "amount": 3, "feed_method": "breast"})" + tail));
    CHECK(g && call_ok(g, head + "{}" + tail));
    CHECK(g && !pre(g, head + R"({"amount": 3, "feed_method": "cup")"));   // declared enum still enforced

    // Nested object with both required and optional properties, closed (additionalProperties: false).
    const char* req_nested = R"([{"name":"upd","parameters":{"type":"object","properties":{
        "payload":{"type":"object","properties":{
            "opt1":{"type":"string"},"a":{"type":"integer"},"b":{"type":"integer"},"opt2":{"type":"boolean"}
        },"required":["a","b"],"additionalProperties":false}
    },"required":["payload"]}}])";
    auto gr = Grammar::parse(tool_call_gbnf(req_nested, ToolGrammarOptions{}, err), err);
    CHECK(gr);
    const std::string rhead = "<tool_call>\n<function=upd>\n<parameter=payload>\n";
    CHECK(gr && call_ok(gr, rhead + R"({"b":2,"a":1})" + tail));
    CHECK(gr && call_ok(gr, rhead + R"({"opt2":true,"b":2,"opt1":"x","a":1})" + tail));
    CHECK(gr && !call_ok(gr, rhead + R"({"opt1":"x","b":2})" + tail));     // missing required "a"
    CHECK(gr && !pre(gr, rhead + R"({"b":2,"a":"bad")"));                  // wrong type
    CHECK(gr && !pre(gr, rhead + R"({"b":2,"a":1,"nope":1)"));             // closed rejects undeclared key

    // Nested object inside an array and through $defs/$ref.
    const char* ref_nested = R"([{"name":"batch","parameters":{"type":"object",
        "$defs":{"item":{"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"integer"}},"required":["x"]}},
        "properties":{"items":{"type":"array","items":{"$ref":"#/$defs/item"}}},"required":["items"]}}])";
    auto gf = Grammar::parse(tool_call_gbnf(ref_nested, ToolGrammarOptions{}, err), err);
    CHECK(gf);
    const std::string fhead = "<tool_call>\n<function=batch>\n<parameter=items>\n";
    CHECK(gf && call_ok(gf, fhead + R"([{"y":2,"x":1},{"x":3,"y":4}])" + tail));
    CHECK(gf && !call_ok(gf, fhead + R"([{"y":2}])" + tail));

    // json_args with sorted_args (Inkling 2): top-level keys stay strictly sorted (#1159),
    // while nested object values accept keys in any order (dictsort applies only at top level).
    const ToolForm saved = tool_form();
    ToolForm f;
    f.call_open = "<|m|>"; f.call_close = "<|e|>"; f.fn_mid = "<|j|>{\"name\":{name},\"args\":"; f.fn_close = "}";
    f.json_args = true;
    f.sorted_args = true;
    set_tool_form(f);
    auto sg = Grammar::parse(tool_call_gbnf(open_nested, ToolGrammarOptions{}, err), err);
    CHECK(sg);
    const std::string s = "<|m|>log<|j|>{\"name\":\"log\",\"args\":";
    CHECK(sg && call_ok(sg, s + R"({"details":{"amount":3,"unit":"oz","feed_method":"bottle"},"event_type":"feed"}}<|e|>)"));
    CHECK(sg && !pre(sg, s + R"({"event_type":"feed","details")"));        // top-level still sorted
    set_tool_form(saved);
}

// Required keys come in any order up to ToolGrammarOptions::max_permute, in a JSON arguments object and in a nested one.
// In a fixed order the closing quote of a declared key written early is refused, and an open object lets the model go on
// writing that key as an undeclared one.
void test_required_key_order() {
    const ToolForm saved = tool_form();
    std::string err;
    auto schema = [](int n) {   // n required strings a, b, ... and an optional integer, open to undeclared keys
        std::string props, required;
        for (int i = 0; i < n; ++i) {
            const std::string key = std::string("\"") + (char) ('a' + i) + "\"";
            props += key + R"(:{"type":"string"},)";
            required += (i ? "," : "") + key;
        }
        return R"({"type":"object","properties":{)" + props + R"("opt":{"type":"integer"}},"required":[)" + required +
               R"(],"additionalProperties":true})";
    };
    auto object = [](const std::string& keys) {
        std::string o;
        for (char k : keys) o += (o.empty() ? "{\"" : ", \"") + std::string(1, k) + "\": \"v\"";
        return o + "}";
    };
    auto tool = [&](const std::string& params, const ToolGrammarOptions& opt) {
        return Grammar::parse(tool_call_gbnf(R"([{"name":"t","parameters":)" + params + "}]", opt, err), err);
    };

    ToolForm f;
    f.call_open = "[CALL]"; f.fn_mid = "[ARGS]"; f.json_args = true;
    set_tool_form(f);
    const std::string head = "[CALL]t[ARGS]";
    auto g5 = tool(schema(5), ToolGrammarOptions{});
    CHECK(g5 && call_ok(g5, head + object("abcde")) && call_ok(g5, head + object("edcba")));
    CHECK(g5 && call_ok(g5, head + object("cabed")) && pre(g5, head + "{\"e\":"));
    CHECK(g5 && call_ok(g5, head + R"({"e": "v", "opt": 1, "d": "v", "x": [], "c": "v", "b": "v", "a": "v"})"));
    CHECK(g5 && !call_ok(g5, head + object("edcb")) && !pre(g5, head + R"({"e": "v", "e")"));   // each once
    auto g6 = tool(schema(6), ToolGrammarOptions{});
    CHECK(g6 && call_ok(g6, head + object("fedcba")) && !call_ok(g6, head + object("fedcb")));
    // past max_permute the declared order
    auto g7 = tool(schema(7), ToolGrammarOptions{});
    CHECK(g7 && call_ok(g7, head + object("abcdefg")) && !pre(g7, head + "{\"g\":"));
    ToolGrammarOptions one;
    one.max_permute = 1;
    auto g1 = tool(schema(2), one);
    CHECK(g1 && call_ok(g1, head + object("ab")) && !pre(g1, head + "{\"b\":"));

    set_test_tool_form();
    auto gn = tool(R"({"type":"object","properties":{"o":)" + schema(5) + R"(},"required":["o"]})", ToolGrammarOptions{});
    const std::string nhead = "<tool_call>\n<function=t>\n<parameter=o>\n";
    const std::string tail = "\n</parameter>\n</function>\n</tool_call>";
    CHECK(gn && call_ok(gn, nhead + object("edcba") + tail) && !call_ok(gn, nhead + object("edcb") + tail));
    set_tool_form(saved);
}

void test_mixed_union_and_param_close_exclusion() {
    const ToolForm saved = tool_form();
    std::string err;

    // 1. DeepSeek-V4.1 DSML form: distinct string="true" / string="false" mids and multi-byte text_end
    const std::string dsml = "\xef\xbd\x9c" "DSML\xef\xbd\x9c";
    ToolForm ds;
    ds.call_open = "<" + dsml + " calls>\n";
    ds.call_close = "\n</" + dsml + " calls>";
    ds.fn_open = "<" + dsml + " invoke name=\"";
    ds.fn_mid = "\">\n";
    ds.fn_close = "</" + dsml + " invoke>";
    ds.param_open = "<" + dsml + " parameter name=\"";
    ds.param_mid_text = "\" string=\"true\">";
    ds.param_mid_value = "\" string=\"false\">";
    ds.param_close = "</" + dsml + " parameter>\n";
    ds.text_end = "</" + dsml + " parameter>";
    ds.calls_share_block = true;
    ds.trigger = "<" + dsml + " calls>";
    set_tool_form(ds);

    auto ds_wrap = [&](const std::string& fn, const std::string& params_body) {
        return ds.call_open + ds.fn_open + fn + ds.fn_mid + params_body + ds.fn_close + ds.call_close;
    };
    auto ds_param = [&](const std::string& name, bool is_str, const std::string& val) {
        return ds.param_open + name + (is_str ? ds.param_mid_text : ds.param_mid_value) + val + ds.param_close;
    };

    // SendMessage `to` from Claude Code (#3132): a string under an allOf of patterns is text like any string, written
    // string="true" as the template writes it. As a JSON string its pattern let raw quotes and tags into the value.
    {
        const char* send_to = R"([{"name": "SendMessage", "parameters": {"type": "object", "properties": {
            "to": {"type": "string", "allOf": [{"pattern": "^[^\\n\\r]*$"}, {"pattern": "^[\\s\\S]{0,300}$"}]},
            "message": {"type": "string"}}, "required": ["to", "message"], "additionalProperties": false}}])";
        auto g = Grammar::parse(tool_call_gbnf(send_to, ToolGrammarOptions{}, err), err);
        CHECK(g);
        if (g) {
            const std::string msg = ds_param("message", true, "hello");
            CHECK(call_ok(g, ds_wrap("SendMessage", ds_param("to", true, "main") + msg)));
            CHECK(!pre(g, ds.call_open + ds.fn_open + "SendMessage" + ds.fn_mid + ds.param_open + "to" + ds.param_mid_value));
            CHECK(!call_ok(g, ds_wrap("SendMessage", ds_param("to", false, R"(">main")") + msg)));
            CHECK(!call_ok(g, ds_wrap("SendMessage", ds_param("to", false, R"("to": "delete-advocate")") + msg)));
        }
    }

    // an allOf that does more than check a string keeps the JSON value
    {
        auto tool = [&](const std::string& p) {
            return Grammar::parse(tool_call_gbnf(R"([{"name":"f","parameters":{"type":"object","properties":{"p":)" + p +
                                                     R"(},"required":["p"]}}])", ToolGrammarOptions{}, err), err);
        };
        auto n = tool(R"({"type":"integer","allOf":[{"minimum":1}]})");                  // not a string
        CHECK(n && call_ok(n, ds_wrap("f", ds_param("p", false, "3"))) && !call_ok(n, ds_wrap("f", ds_param("p", true, "3"))));
        auto c = tool(R"({"type":"string","allOf":[{"const":"main"}]})");                // the const still binds
        CHECK(c && call_ok(c, ds_wrap("f", ds_param("p", false, R"("main")"))));
        CHECK(c && !call_ok(c, ds_wrap("f", ds_param("p", false, R"("gamma")"))));
        CHECK(c && !call_ok(c, ds_wrap("f", ds_param("p", true, "gamma"))));
        // inside a union it stays a JSON value too, as the parser decodes that branch
        auto u = tool(R"({"anyOf":[{"type":"string","allOf":[{"pattern":"^[a-z]+$"}]},{"type":"object"}]})");
        CHECK(u && call_ok(u, ds_wrap("f", ds_param("p", false, R"("main")"))));
        CHECK(u && !call_ok(u, ds_wrap("f", ds_param("p", true, "main"))));
        CHECK(tool_call_gbnf(R"([{"name":"f","parameters":{"type":"object","properties":{"p":{"type":"string","allOf":[]}},"required":["p"]}}])",
                             ToolGrammarOptions{}, err).empty() &&
              err.find("must not be empty") != std::string::npos);                       // an empty allOf is a schema error
    }

    // Exact #1194 shape (Claude Code SendMessage): anyOf [string, anyOf [objects]]
    {
        const char* send_msg = R"([{
            "name": "SendMessage",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "message": {
                        "anyOf": [
                            {"type": "string"},
                            {"anyOf": [
                                {"type": "object", "properties": {
                                    "type": {"type": "string", "const": "shutdown_response"},
                                    "request_id": {"type": "string", "minLength": 1},
                                    "approve": {"type": "boolean"},
                                    "reason": {"type": "string"}
                                }, "required": ["type", "request_id", "approve"], "additionalProperties": false},
                                {"type": "object", "properties": {
                                    "type": {"type": "string", "const": "plan_approval_response"},
                                    "approve": {"type": "boolean"},
                                    "feedback": {"type": "string"}
                                }, "required": ["type", "approve"], "additionalProperties": false}
                            ]}
                        ]
                    }
                },
                "required": ["to", "message"],
                "additionalProperties": false
            }
        }])";
        auto g = Grammar::parse(tool_call_gbnf(send_msg, ToolGrammarOptions{}, err), err);
        CHECK(g);
        if (g) {
            // Plain text message uses string="true" (cannot contain closing tag)
            CHECK(call_ok(g, ds_wrap("SendMessage", ds_param("to", true, "alice") + ds_param("message", true, "hello\nworld"))));
            CHECK(call_ok(g, ds_wrap("SendMessage", ds_param("message", true, "near </" + dsml + " paramete ok") + ds_param("to", true, "alice"))));
            CHECK(!pre(g, ds.call_open + ds.fn_open + "SendMessage" + ds.fn_mid +
                              ds.param_open + "message" + ds.param_mid_text + "bad " + ds.text_end + " extra"));
            // Structured object uses string="false" with unordered keys preserved
            CHECK(call_ok(g, ds_wrap("SendMessage",
                ds_param("to", true, "alice") +
                ds_param("message", false, R"({"approve":true,"reason":"all good","type":"shutdown_response","request_id":"r1"})"))));
            CHECK(call_ok(g, ds_wrap("SendMessage",
                ds_param("to", true, "alice") +
                ds_param("message", false, R"({"feedback":"looks fine","approve":false,"type":"plan_approval_response"})"))));
            // Quoted JSON string is refused under string="false" (must go through string="true")
            CHECK(!call_ok(g, ds_wrap("SendMessage", ds_param("to", true, "alice") + ds_param("message", false, R"("plain text")"))));
            // Closing tag is forbidden raw inside JSON strings (both unconstrained string and minLength:1 string)
            CHECK(!pre(g, ds.call_open + ds.fn_open + "SendMessage" + ds.fn_mid +
                              ds.param_open + "message" + ds.param_mid_value +
                              R"({"type":"shutdown_response","approve":true,"request_id":"r1","reason":"hi )" + ds.text_end));
            CHECK(!pre(g, ds.call_open + ds.fn_open + "SendMessage" + ds.fn_mid +
                              ds.param_open + "message" + ds.param_mid_value +
                              R"({"type":"shutdown_response","approve":true,"request_id":"id)" + ds.text_end));
            // Escaping '<' with \u003c still allows representing the tag safely in JSON strings
            CHECK(call_ok(g, ds_wrap("SendMessage",
                ds_param("to", true, "alice") +
                ds_param("message", false, "{\"type\":\"shutdown_response\",\"request_id\":\"r1\",\"approve\":true,\"reason\":\"literal \\u003c/" + dsml + " parameter>\"}"))));
            // Near-matches inside JSON strings (missing '>', or '<' / '｜' alone) remain allowed
            CHECK(call_ok(g, ds_wrap("SendMessage",
                ds_param("to", true, "alice") +
                ds_param("message", false, "{\"type\":\"plan_approval_response\",\"approve\":true,\"feedback\":\"a < b " + dsml + " </" + dsml + " parameter\"}"))));
        }
    }

    // DeepSeek-V4.1 edge cases: type arrays, nullable string+object, $ref, 1-branch allOf, false branch, constrained enum, additionalProperties, answer_schema
    {
        const char* edge_tools = R"([{
            "name": "edge",
            "parameters": {
                "type": "object",
                "$defs": {
                    "str_or_int": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                    "node": {"type": "object", "properties": {"v": {"type": "integer"}, "next": {"$ref": "#/$defs/node"}}, "required": ["v"]}
                },
                "properties": {
                    "multi": {"type": ["string", "integer"]},
                    "null_obj": {"anyOf": [{"type": ["string", "null"]}, {"type": "object", "properties": {"k": {"type": "integer"}}, "required": ["k"]}]},
                    "ref_u": {"$ref": "#/$defs/str_or_int"},
                    "rec_u": {"oneOf": [{"type": "string"}, {"$ref": "#/$defs/node"}]},
                    "wrap_all": {"allOf": [{"anyOf": [{"type": "string"}, {"type": "boolean"}]}]},
                    "with_false": {"anyOf": [{"type": "string"}, false]},
                    "enum_u": {"anyOf": [{"type": "string", "enum": ["a", "b"]}, {"type": "integer"}]},
                    "free_val": {"type": "object", "additionalProperties": true}
                },
                "additionalProperties": false
            }
        }, {
            "name": "dyn_edge",
            "parameters": {
                "type": "object",
                "additionalProperties": {"anyOf": [{"type": "string"}, {"type": "integer"}]}
            }
        }])";
        ToolGrammarOptions opt;
        opt.answer_schema = R"({"type":"object","properties":{"reply":{"type":"string"}},"required":["reply"]})";
        auto g = Grammar::parse(tool_call_gbnf(edge_tools, opt, err), err);
        CHECK(g);
        if (g) {
            CHECK(call_ok(g, ds_wrap("edge", ds_param("multi", true, "abc"))));
            CHECK(call_ok(g, ds_wrap("edge", ds_param("multi", false, "42"))));
            CHECK(!call_ok(g, ds_wrap("edge", ds_param("multi", false, R"("abc")"))));
            // null preserved from ["string", "null"] + object
            CHECK(call_ok(g, ds_wrap("edge", ds_param("null_obj", true, "txt"))));
            CHECK(call_ok(g, ds_wrap("edge", ds_param("null_obj", false, "null"))));
            CHECK(call_ok(g, ds_wrap("edge", ds_param("null_obj", false, R"({"k":7})"))));
            // $ref to union, recursive $ref preserved, 1-branch allOf unwrapped
            CHECK(call_ok(g, ds_wrap("edge", ds_param("ref_u", true, "s") + ds_param("ref_u", false, "9"))));
            CHECK(call_ok(g, ds_wrap("edge", ds_param("rec_u", true, "leaf"))));
            CHECK(call_ok(g, ds_wrap("edge", ds_param("rec_u", false, R"({"v":1,"next":{"v":2}})"))));
            CHECK(call_ok(g, ds_wrap("edge", ds_param("wrap_all", true, "hi") + ds_param("wrap_all", false, "true"))));
            // [string, false] collapses cleanly to raw text (string="true" only)
            CHECK(call_ok(g, ds_wrap("edge", ds_param("with_false", true, "ok"))));
            CHECK(!call_ok(g, ds_wrap("edge", ds_param("with_false", false, R"("ok")"))));
            // Constrained enum union stays in JSON (not split to unconstrained free-text)
            CHECK(call_ok(g, ds_wrap("edge", ds_param("enum_u", false, R"("a")"))));
            CHECK(call_ok(g, ds_wrap("edge", ds_param("enum_u", false, "5"))));
            CHECK(!call_ok(g, ds_wrap("edge", ds_param("enum_u", true, "c"))));
            // Arbitrary nested value inside free_val still forbids raw text_end
            CHECK(!pre(g, ds.call_open + ds.fn_open + "edge" + ds.fn_mid +
                              ds.param_open + "free_val" + ds.param_mid_value +
                              R"({"x":["ok",")" + ds.text_end));
            // Schema-typed additionalProperties splits too
            CHECK(call_ok(g, ds_wrap("dyn_edge", ds_param("dyn", true, "hello") + ds_param("dyn2", false, "123"))));
            // answer_schema JSON is unaffected by tool text_end exclusion
            CHECK(call_ok(g, "{\"reply\":\"tag " + ds.text_end + " allowed in answer\"}"));
        }
    }

    // 2. Gemma 4 form: distinct mids + param_close_text, sorted_args, and text_end containing '"' (must not break JSON strings)
    {
        ToolForm gm;
        gm.call_open = "<|tool_call>";
        gm.call_close = "<tool_call|>";
        gm.fn_open = "call:";
        gm.fn_mid = "{";
        gm.fn_close = "}";
        gm.param_mid_text = ":<|\"|>";
        gm.param_close_text = "<|\"|>";
        gm.param_mid_value = ":";
        gm.param_sep = ",";
        gm.text_end = "<|\"|>";
        gm.sorted_args = true;
        gm.trigger = "<|tool_call>";
        set_tool_form(gm);

        const char* gm_tool = R"([{
            "name": "send",
            "parameters": {
                "type": "object",
                "properties": {
                    "msg": {"anyOf": [{"type": "string"}, {"type": "object", "properties": {"t": {"type": "string"}}, "required": ["t"]}]},
                    "opt": {"type": ["string", "null"]}
                },
                "required": ["msg"]
            }
        }])";
        auto g = Grammar::parse(tool_call_gbnf(gm_tool, ToolGrammarOptions{}, err), err);
        CHECK(g);
        if (g) {
            CHECK(call_ok(g, R"(<|tool_call>call:send{msg:<|"|>hello<|"|>}<tool_call|>)"));
            CHECK(call_ok(g, R"(<|tool_call>call:send{msg:{"t":"hi"},opt:null}<tool_call|>)"));
            CHECK(call_ok(g, R"(<|tool_call>call:send{msg:{"t":"hi"},opt:<|"|>yes<|"|>}<tool_call|>)"));
            CHECK(!call_ok(g, R"(<|tool_call>call:send{msg:"plain"}<tool_call|>)"));
        }
        // SendMessage `to` (#3132): a string under an allOf of patterns is text here too, between <|"|> marks
        const char* gm_send = R"([{"name": "SendMessage", "parameters": {"type": "object", "properties": {
            "to": {"type": "string", "allOf": [{"pattern": "^[^\\n\\r]*$"}, {"pattern": "^[\\s\\S]{0,300}$"}]},
            "message": {"type": "string"}}, "required": ["to", "message"], "additionalProperties": false}}])";
        auto gs = Grammar::parse(tool_call_gbnf(gm_send, ToolGrammarOptions{}, err), err);
        CHECK(gs && call_ok(gs, R"(<|tool_call>call:SendMessage{message:<|"|>hi<|"|>,to:<|"|>main<|"|>}<tool_call|>)"));
        CHECK(gs && !call_ok(gs, R"(<|tool_call>call:SendMessage{message:<|"|>hi<|"|>,to:"main"}<tool_call|>)"));
    }

    // 3. Equal-mid XML form (Qwen / ERNIE): JSON string parameters still reject text_end ("</parameter>")
    set_test_tool_form();
    {
        const char* xml_tool = R"([{
            "name": "send",
            "parameters": {
                "type": "object",
                "properties": {
                    "payload": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
                },
                "required": ["payload"]
            }
        }])";
        auto g = Grammar::parse(tool_call_gbnf(xml_tool, ToolGrammarOptions{}, err), err);
        CHECK(g);
        const std::string h = "<tool_call>\n<function=send>\n<parameter=payload>\n";
        const std::string t = "\n</parameter>\n</function>\n</tool_call>";
        CHECK(g && call_ok(g, h + R"({"text":"ok \u003c/parameter>"})" + t));
        CHECK(g && !pre(g, h + R"({"text":"bad </parameter>)"));
    }

    set_tool_form(saved);

    // Object-form tool_choice sets must_call / returns empty grammar for none, matching string forms.
    {
        const char* tools = R"("tools":[{"type":"function","function":{"name":"ping"}},{"type":"function","function":{"name":"pong"}}]})";
        auto req = [&](const char* choice) {
            err.clear();
            return grammar_from_request(std::string(R"({"kind":"tools","tool_choice":)") + choice + "," + tools, err);
        };
        auto s_auto = req(R"("auto")");
        CHECK(s_auto.grammar && err.empty() && !s_auto.must_call);
        auto o_auto = req(R"({"type":"auto"})");
        CHECK(o_auto.grammar && err.empty() && !o_auto.must_call);
        auto s_none = req(R"("none")");
        CHECK(!s_none.grammar && err.empty());
        auto o_none = req(R"({"type":"none"})");
        CHECK(!o_none.grammar && err.empty());
        auto s_req = req(R"("required")");
        CHECK(s_req.grammar && err.empty() && s_req.must_call);
        auto o_any = req(R"({"type":"any"})");
        CHECK(o_any.grammar && err.empty() && o_any.must_call);
        auto o_req = req(R"({"type":"required"})");
        CHECK(o_req.grammar && err.empty() && o_req.must_call);
        auto o_tool = req(R"({"type":"tool","name":"pong"})");
        CHECK(o_tool.grammar && err.empty() && o_tool.must_call);
        if (o_tool.grammar) {
            GrammarState st(o_tool.grammar, o_tool.triggers);
            CHECK(!st.allows("<tool_call>\n<function=ping>") && st.allows("<tool_call>\n<function=pong>"));
        }
        auto o_fn = req(R"({"type":"function","function":{"name":"pong"}})");
        CHECK(o_fn.grammar && err.empty() && o_fn.must_call);
        if (o_fn.grammar) {
            GrammarState st(o_fn.grammar, o_fn.triggers);
            CHECK(!st.allows("<tool_call>\n<function=ping>") && st.allows("<tool_call>\n<function=pong>"));
        }
    }

    // Negative maximum-only integer schemas forbid JSON leading zeros.
    {
        auto ok = [&](const char* schema, const char* text) {
            err.clear();
            auto g = Grammar::parse(json_schema_to_gbnf(schema, err), err);
            if (!g) return false;
            GrammarState st(g);
            return st.accept(text) && st.accepting();
        };
        const char* max_neg5 = R"({"type":"integer","maximum":-5})";
        for (const char* v : {"-5", "-10", "-999"}) CHECK(ok(max_neg5, v));
        for (const char* v : {"-0", "-00", "-01", "-04", "-05", "-4", "5"}) CHECK(!ok(max_neg5, v));
        const char* max_neg1 = R"({"type":"integer","maximum":-1})";
        for (const char* v : {"-1", "-10"}) CHECK(ok(max_neg1, v));
        for (const char* v : {"-0", "-01", "0"}) CHECK(!ok(max_neg1, v));
        const char* max_neg25 = R"({"type":"integer","maximum":-25})";
        for (const char* v : {"-25", "-100"}) CHECK(ok(max_neg25, v));
        for (const char* v : {"-000", "-025", "-24"}) CHECK(!ok(max_neg25, v));
    }

    // A property that merges the object it sits in expands without end and is refused, with one error for all of them.
    // The same allOf may be open twice while a $ref gets its name.
    {
        auto merging = [](const std::string& ref) {
            const std::string all = R"({"allOf":[{"$ref":")" + ref + R"("},{"type":"object","properties":{"z":{"type":"integer"}}}]})";
            return R"({"type":"object","properties":{"x":)" + all + R"(,"y":)" + all + "}}";
        };
        auto refused = [&](const std::string& schema) {
            err.clear();
            const std::string cyclic = "Cyclic $ref in allOf";
            return json_schema_to_gbnf(schema, err).empty() && err.find(cyclic) != std::string::npos &&
                   err.find(cyclic) == err.rfind(cyclic);
        };
        CHECK(refused(R"({"$ref":"#/$defs/n","$defs":{"n":)" + merging("#/$defs/n") + "}}"));
        CHECK(refused(merging("#")));
        auto twice = build(R"({"allOf":[{"$ref":"#/$defs/d"},{"type":"object","properties":{"q":{"type":"integer"}}}],"$defs":{"d":{
            "type":"object","properties":{"x":{"allOf":[{"type":"object","properties":{"k":{"$ref":"#/$defs/d"}}},
                                                        {"type":"object","properties":{"z":{"type":"integer"}}}]}}}}})");
        CHECK(twice && ok(twice, R"({"x":{"k":{"x":{"k":{},"z":1}},"z":2},"q":1})") && !pre(twice, R"({"x":{"k":{"x":{"k":1)"));
    }

    // A property whose rule name equals a built-in one after sanitizing leaves the built-in rule in place.
    {
        const char* optional_text = R"({"anyOf":[{"type":"string"},{"type":"null"}]})";
        auto two = [&](const std::string& name, const std::string& second) {
            return build(R"({"type":"object","properties":{")" + name + "\":" + optional_text + R"(,"b":)" + second +
                         R"(},"required":[")" + name + R"(","b"]})");
        };
        auto d = two("date_time", R"({"type":"string","format":"date-time"})");
        CHECK(d && ok(d, R"({"date_time":"x","b":"2026-01-02T03:04:05Z"})") && !pre(d, R"({"date_time":"x","b":"")"));
        auto n = two("decimal_part", R"({"type":"number"})");
        CHECK(n && ok(n, R"({"decimal_part":"x","b":1.5})") && !pre(n, R"({"decimal_part":"x","b":1.")"));
        auto i = two("integral_part", R"({"type":"integer"})");
        CHECK(i && ok(i, R"({"integral_part":"x","b":15})") && !pre(i, R"({"integral_part":"x","b":")"));
    }

    // json_schema + tools uses tool_form().trigger_pattern when set, leaving drafts before <|message|> untriggered.
    {
        const ToolForm saved_tf = tool_form();
        const ReplyForm saved_rf = reply_form();
        ToolForm tf;
        tf.call_open = "<atem:function_calls>\n";
        tf.call_close = "</atem:function_calls>";
        tf.fn_open = "<atem:invoke name=\"";
        tf.fn_mid = "\">\n";
        tf.fn_close = "</atem:invoke>\n";
        tf.param_open = "<atem:parameter name=\"";
        tf.param_mid_text = tf.param_mid_value = "\">";
        tf.param_close = "</atem:parameter>\n";
        tf.text_end = "</atem:parameter>";
        tf.trigger = "<atem:function_calls>";
        tf.trigger_pattern = "<\\|message\\|>\\n?(<atem:function_calls>)";
        tf.call_head = " to=";
        tf.call_join = "<|eom|><|start|>assistant to=";
        tf.call_join_end = "<|message|>";
        ReplyForm rf;
        rf.answer_header = " to=user<|message|>";
        set_tool_form(tf);
        set_reply_form(rf);
        err.clear();
        const char* req =
            R"({"kind":"json_schema","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]},"tools":[{"type":"function","function":{"name":"fact"}}]})";
        auto r = grammar_from_request(req, err);
        CHECK(r.grammar && err.empty() && r.triggers.words.size() == 1 && r.triggers.words[0] == " to=user<|message|>" &&
              r.triggers.patterns.size() == 1 && r.triggers.patterns[0] == tf.trigger_pattern && r.triggers.once);
        if (r.grammar) {
            GrammarState draft(r.grammar, r.triggers);
            CHECK(draft.accept(" to=self<|message|>plan <atem:function_calls>\n<atem:invoke name=\"bogus\">\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant") &&
                  !draft.active());
            CHECK(draft.accept(" to=user<|message|>") && draft.active());
            CHECK(draft.accept(R"({"ok":true})") && draft.accepting());
            GrammarState real(r.grammar, r.triggers);
            CHECK(real.accept(" to=fact<|message|>\n") && !real.active());
            CHECK(real.accept("<atem:function_calls>\n") && real.active());
            CHECK(!real.allows("<atem:invoke name=\"bogus\">\n"));
            CHECK(real.accept("<atem:invoke name=\"fact\">\n</atem:invoke>\n</atem:function_calls>") && real.accepting());
        }
        set_tool_form(saved_tf);
        set_reply_form(saved_rf);
    }
}

// Strict free text applies only to a parameter whose value is free text; an enum keeps its listed values.
void test_strict_keeps_required_enum() {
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
void test_required_text_or_object() {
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
