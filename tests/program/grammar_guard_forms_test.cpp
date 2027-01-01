// tests/program/grammar_guard_forms_test.cpp - grammar_guard_test cases: reply forms, tool forms and the block-reply models (CPU only).
#include "grammar_guard_fixture.hpp"

namespace grammar_guard_test {
void guard_forms_cases(const std::string& jo, std::string& err) {
    {   // A JSON tool form with separate name and argument markers, no call_start.
        const ToolForm saved_tf = tool_form();
        const ReplyForm saved_rf = reply_form();
        ToolForm tf;
        tf.call_open = "[TOOL_CALLS]";
        tf.fn_mid = "[ARGS]";
        tf.json_args = true;
        tf.trigger = tf.call_open;
        set_tool_form(tf);
        ReplyForm rf;
        rf.think_open = "[THINK]";
        rf.think_close = "[/THINK]";
        rf.reply_opens_think = true;
        set_reply_form(rf);
        const char* vocab = R"({"[TOOL_CALLS]":0,"[ARGS]":1,"run":2,"{":3,"\"wait\"":4,":":5,"\"":6,"300":7,"}":8,"[END]":9,"[TOOL":10,"_CALLS]":11,"[THINK]":12,"[/THINK]":13,"\"}":14})";
        PackVocab pv;
        CHECK(vocab_from_pack(vocab, "[3, 3, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 3, 3, 1]", 15, {9}, pv, err));
        CHECK(pv.framing.size() == 2);
        const char* tools = R"({"kind":"tools","tools":[{"type":"function","function":{"name":"run","parameters":{"type":"object","properties":{"wait":{"type":"string"}},"required":["wait"]}}}],"tool_choice":"auto"})";
        // [TOOL_CALLS]run[ARGS]{"wait":"300} followed by another control ID instead of the closing quote.
        const int32_t broken[] = {0, 2, 1, 3, 4, 5, 6, 7, 8, 0, 2, 1, 3, 6, 8, 9};
        Guard g(pv);
        CHECK(g.begin(tools, nullptr, 0, err) && g.on());
        CHECK(g.scan(broken, 16, 0) == 9);   // second call opener before the closing quote
        for (int32_t id : {0, 1, 9}) {
            Guard h(pv);
            CHECK(h.begin(tools, nullptr, 0, err));
            CHECK(h.scan(broken, 9, 0) == -1);
            int32_t drafts[] = {id, 6};
            CHECK(h.refine_drafts(drafts, 2, 2, false).kept == 0);
            CHECK(h.scan(&id, 1, 0) == 0);
            int32_t tok = -1;
            Draws d{{6}, {}, {}};
            CHECK(h.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 6);
            CHECK(!d.masks.empty() && !d.allows(0) && !d.allows(1) && !d.allows(7) && !d.allows(9));
            CHECK(!d.masks.empty() && d.allows(6) && d.allows(14));
            const int32_t finish[] = {8, 9};
            CHECK(h.scan(finish, 2, 0) == -1);
        }
        // Keep all usable closing pieces. When bias excludes them all, the string can still grow.
        for (bool block_both : {false, true}) {
            Guard h(pv);
            CHECK(h.begin(tools, nullptr, 0, err));
            CHECK(h.scan(broken, 10, 0) == 9);
            std::vector<float> bias(pv.vocab->size(), 0.0f);
            bias[6] = -INFINITY;
            if (block_both) bias[14] = NAN;
            int32_t tok = -1;
            Draws d{{block_both ? 7 : 14}, {}, {}};
            CHECK(h.redraw(bias, d.draw(), d.read(), tok) == Redraw::drawn);
            CHECK(!d.masks.empty() && d.allows(7) == block_both && (block_both || d.allows(14)));
        }
        // The schema still needs another character before a quote is legal.
        const char* min_tools = R"({"kind":"tools","tools":[{"type":"function","function":{"name":"run","parameters":{"type":"object","properties":{"wait":{"type":"string","minLength":5}},"required":["wait"]}}}],"tool_choice":"auto"})";
        Guard longer(pv);
        CHECK(longer.begin(min_tools, nullptr, 0, err));
        CHECK(longer.scan(broken, 10, 0) == 9);
        int32_t tok = -1;
        Draws more{{7}, {}, {}};
        CHECK(longer.redraw({}, more.draw(), more.read(), tok) == Redraw::drawn);
        CHECK(!more.masks.empty() && more.allows(7) && !more.allows(6) && !more.allows(14));
        CHECK(longer.scan(broken + 9, 1, 0) == 0);
        Draws close{{14}, {}, {}};
        CHECK(longer.redraw({}, close.draw(), close.read(), tok) == Redraw::drawn && tok == 14);
        CHECK(!close.masks.empty() && !close.allows(7) && close.allows(14));
        for (const std::vector<int32_t>& seq : std::vector<std::vector<int32_t>>{
            {0, 2, 1, 3, 4, 5, 6, 7, 6, 8, 9},
            {0, 2, 1, 3, 4, 5, 6, 7, 6, 8, 0, 2, 1, 3, 4, 5, 6, 7, 6, 8, 9},
            {0, 2, 1, 3, 4, 5, 6, 10, 11, 6, 8, 9}}) {
            Guard good(pv);
            CHECK(good.begin(tools, nullptr, 0, err));
            CHECK(good.scan(seq.data(), (int) seq.size(), 0) == -1);
        }
        // A standalone schema has no calls. Its string rules stay unchanged.
        Guard plain(pv);
        CHECK(plain.begin(jo, nullptr, 0, err));
        const int32_t object[] = {3, 4, 5, 6, 0, 1, 6, 8, 9};
        CHECK(plain.scan(object, 9, 0) == -1);
        set_tool_form(saved_tf);
        set_reply_form(saved_rf);
    }
    {   // ERNIE reply_form (<ernie:think> / </ernie:think>) and compact shared-block tool_form
        // ids: 0 { 1 } 2 <ernie:think> 3 </ernie:think> 4 <ernie:tool_call> 5 </ernie:tool_call>
        //      6 <|ernie:im_end|> 7 "\n" 8 <invoke 9 " name=\"f\">" 10 <parameter
        //      11 " name=\"x\">" 12 ok 13 </parameter> 14 </invoke> 15 hello
        std::string eerr;
        const char* ev =
            "{\"{\": 0, \"}\": 1, \"<ernie:think>\": 2, \"</ernie:think>\": 3, \"<ernie:tool_call>\": 4, "
            "\"</ernie:tool_call>\": 5, \"<|ernie:im_end|>\": 6, \"\xC4\x8A\": 7, \"<invoke\": 8, "
            "\"\xC4\xA0name=\\\"f\\\">\": 9, \"<parameter\": 10, \"\xC4\xA0name=\\\"x\\\">\": 11, "
            "\"ok\": 12, \"</parameter>\": 13, \"</invoke>\": 14, \"hello\": 15}";
        const char* et = "[1, 1, 4, 4, 4, 4, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1]";
        ReplyForm erf;
        erf.think_open = "<ernie:think>";
        erf.think_close = "</ernie:think>";
        set_reply_form(erf);
        PackVocab epv;
        CHECK(vocab_from_pack(ev, et, 16, {6}, epv, eerr));
        set_reply_form(ReplyForm());
        CHECK(epv.think_open == 2 && epv.think_close == 3);

        ToolForm saved_tf = tool_form();
        ToolForm etf;
        etf.call_open = "<ernie:tool_call>\n";
        etf.call_close = "\n</ernie:tool_call>";
        etf.fn_open = "<invoke name=\"";
        etf.fn_mid = "\">";
        etf.fn_close = "</invoke>";
        etf.param_open = "<parameter name=\"";
        etf.param_mid_text = "\">";
        etf.param_mid_value = "\">";
        etf.param_close = "</parameter>";
        etf.text_end = "</parameter>";
        etf.calls_share_block = true;
        etf.trigger = "<ernie:tool_call>";
        set_tool_form(etf);

        const std::string etools =
            R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
            R"("properties":{"x":{"type":"string"}},"required":["x"]}}}],"tool_choice":"auto"})";
        const int64_t think_prompt[] = {2};
        // Mentioning <ernie:tool_call> inside <ernie:think> does not trigger the tool grammar; after </ernie:think>,
        // a compact call block and parallel calls pass with zero misses.
        Guard gt(epv);
        CHECK(gt.begin(etools, think_prompt, 1, eerr));
        const int32_t seq[] = {15, 4, 15, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14, 7, 8, 9, 10, 11, 12, 13, 14, 7, 5, 6};
        CHECK(gt.scan(seq, (int) (sizeof seq / sizeof seq[0]), 0) == -1 && gt.misses() == 0);
        // JSON schema waits for </ernie:think> before enforcing `{}`
        Guard gj(epv);
        CHECK(gj.begin(jo, think_prompt, 1, eerr));
        const int32_t jseq[] = {15, 4, 3, 0, 1, 6};
        CHECK(gj.scan(jseq, 6, 0) == -1 && gj.misses() == 0);
        set_tool_form(saved_tf);
    }
    {   // Suffixed tool_form + reply_form with ty == 3 control tokens (adjacent shared-block calls & thinking)
        const std::string suf = ":6124c78e";
        const ToolForm saved_tf = tool_form();
        const ReplyForm saved_rf = reply_form();
        ToolForm tf;
        tf.call_open = "<tool_calls" + suf + ">";
        tf.call_close = "</tool_calls" + suf + ">";
        tf.fn_open = "<tool_call" + suf + ">";
        tf.fn_close = "</tool_call" + suf + ">";
        tf.param_open = "<arg_key" + suf + ">";
        tf.param_mid_text = "</arg_key" + suf + "><arg_value" + suf + ">";
        tf.param_mid_value = "</arg_key" + suf + "><arg_value" + suf + ">";
        tf.param_close = "</arg_value" + suf + ">";
        tf.text_end = "</arg_value" + suf + ">";
        tf.calls_share_block = true;
        tf.trigger = "<tool_calls" + suf + ">";
        ReplyForm rf;
        rf.think_open = "<think" + suf + ">";
        rf.think_close = "</think" + suf + ">";
        set_tool_form(tf);
        set_reply_form(rf);
        // All special tags marked ty == 3 (CONTROL)
        const std::string vjson =
            "{\"<think:6124c78e>\":0,\"</think:6124c78e>\":1,\"<tool_calls:6124c78e>\":2,\"</tool_calls:6124c78e>\":3,"
            "\"<tool_call:6124c78e>\":4,\"</tool_call:6124c78e>\":5,\"<arg_key:6124c78e>\":6,\"</arg_key:6124c78e>\":7,"
            "\"<arg_value:6124c78e>\":8,\"</arg_value:6124c78e>\":9,\"<\\uff5chy_end:6124c78e\\uff5c>\":10,"
            "\"f\":11,\"flag\":12,\"true\":13,\"false\":14,\"{\":15,\"}\":16,\"hello\":17}";
        const std::string tjson = "[3,3,3,3,3,3,3,3,3,3,3,1,1,1,1,1,1,1]";
        PackVocab hv;
        CHECK(vocab_from_pack(vjson, tjson, 18, {10}, hv, err));
        CHECK(hv.think_open == 0 && hv.think_close == 1);
        CHECK(hv.vocab->bytes(2) == "<tool_calls:6124c78e>" && hv.vocab->bytes(4) == "<tool_call:6124c78e>");
        CHECK(hv.vocab->bytes(6) == "<arg_key:6124c78e>" && hv.vocab->bytes(9) == "</arg_value:6124c78e>");
        CHECK(hv.vocab->bytes(10).empty());   // turn end token stays non-text
        // json_object with prompt ending inside <think:6124c78e>: reasoning passes until </think:6124c78e>
        {
            Guard g(hv);
            const int64_t prompt[] = {17, 0};
            CHECK(g.begin(jo, prompt, 2, err));
            const int32_t reply[] = {17, 17, 1, 15, 16, 10};
            CHECK(g.scan(reply, 6, 0) == -1);
        }
        // lazy tools: adjacent multi-call in one <tool_calls:6124c78e>...</tool_calls:6124c78e> block
        {
            Guard g(hv);
            CHECK(g.begin(kTools, nullptr, 0, err));
            const int32_t seq[] = {17, 2, 4, 11, 6, 12, 7, 8, 13, 9, 5, 4, 11, 6, 12, 7, 8, 14, 9, 5, 3, 10};
            CHECK(g.scan(seq, 22, 0) == -1);
        }
        // bad arg value triggers redraw() whose mask allows true/false and rejects hello
        {
            Guard g(hv);
            CHECK(g.begin(kTools, nullptr, 0, err));
            const int32_t bad[] = {2, 4, 11, 6, 12, 7, 8, 17};
            CHECK(g.scan(bad, 8, 0) == 7);
            Draws d{{13}, {}, {}};
            int32_t tok = -1;
            CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 13);
            CHECK(d.allows(13) && d.allows(14) && !d.allows(17));
        }
        set_tool_form(saved_tf);
        set_reply_form(saved_rf);
    }
    {   // Block-reply model with ty == 3 control tokens in tool_form (tools, think:false, json_object, json_schema+tools)
        const ToolForm saved_tf = tool_form();
        const ReplyForm saved_rf = reply_form();
        ToolForm tf;
        tf.call_open = "<|message_model|>";
        tf.fn_mid = "<|content_invoke_tool_json|>{\"name\":{name},\"args\":";
        tf.fn_close = "}";
        tf.call_close = "<|end_message|>";
        tf.json_args = true;
        tf.trigger_pattern = "<\\|message_model\\|>[^<]";
        ReplyForm rf;
        rf.header = "<|message_model|>";
        rf.think_open = "<|content_thinking|>";
        rf.think_close = "<|end_message|>";
        rf.answer_open = "<|content_text|>";
        set_tool_form(tf);
        set_reply_form(rf);
        // ids: 0 { 1 } 2 "a" 3 : 4 1 5 <|message_model|> 6 <|content_thinking|> 7 <|content_text|> 8 <|end_message|>
        //      9 <|content_model_end_sampling|> 10 hello 11 <|content_invoke_tool_json|> 12 {"name":"hello","args": 13 "x"
        const char* iv =
            "{\"{\":0,\"}\":1,\"\\\"a\\\"\":2,\":\":3,\"1\":4,\"<|message_model|>\":5,\"<|content_thinking|>\":6,"
            "\"<|content_text|>\":7,\"<|end_message|>\":8,\"<|content_model_end_sampling|>\":9,\"hello\":10,"
            "\"<|content_invoke_tool_json|>\":11,\"{\\\"name\\\":\\\"hello\\\",\\\"args\\\":\" :12,\"\\\"x\\\"\":13,"
            "\"\\\"\":14}";
        const char* it = "[1,1,1,1,1,3,3,3,3,3,1,3,1,1,1]";
        PackVocab ivp;
        CHECK(vocab_from_pack(iv, it, 15, {9}, ivp, err));
        CHECK(ivp.block_header == 5 && ivp.think_open == 6 && ivp.answer_open == 7 && ivp.think_close == 8);
        CHECK(ivp.vocab->bytes(5) == "<|message_model|>");
        CHECK(ivp.vocab->bytes(11) == "<|content_invoke_tool_json|>");
        CHECK(ivp.vocab->bytes(8) == "<|end_message|>");
        CHECK(ivp.vocab->bytes(6).empty() && ivp.vocab->bytes(7).empty() && ivp.vocab->bytes(9).empty());
        CHECK(ivp.vocab->end_ids().size() == 1 && ivp.vocab->end_ids()[0] == 9);   // <|end_message|> stays in the trie

        const char* hello_tools =
            R"({"kind":"tools","tools":[{"type":"function","function":{"name":"hello","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}}],"tool_choice":"auto"})";
        // 1) kind: tools (think: true): thinking + text blocks with "hello" do NOT falsely trigger; real call & parallel call pass
        {
            Guard g(ivp);
            CHECK(g.begin(hello_tools, nullptr, 0, err) && g.on());
            const int32_t seq[] = {
                5, 6, 10, 8,                           // thinking block starting with "hello"
                5, 7, 10, 8,                           // text block starting with "hello"
                5, 10, 11, 12, 0, 2, 3, 4, 1, 1, 8,    // tool call #1
                5, 10, 11, 12, 0, 2, 3, 4, 1, 1, 8,    // tool call #2
                9                                      // turn end
            };
            CHECK(g.scan(seq, 31, 0) == -1);
        }
        // 2) kind: tools: redraw() inside call allows <|content_invoke_tool_json|> and <|end_message|>
        {
            Guard g(ivp);
            CHECK(g.begin(hello_tools, nullptr, 0, err));
            const int32_t miss_mid[] = {5, 10, 0};     // expects <|content_invoke_tool_json|> (11)
            CHECK(g.scan(miss_mid, 3, 0) == 2);
            Draws d{{11}, {}, {}};
            int32_t tok = -1;
            CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 11);
            CHECK(d.allows(11) && !d.allows(0));
            const int32_t miss_end[] = {12, 0, 2, 3, 4, 1, 1, 9};   // expects <|end_message|> (8), not turn end (9) yet
            CHECK(g.scan(miss_end, 8, 0) == 7);
            Draws d2{{8}, {}, {}};
            CHECK(g.redraw({}, d2.draw(), d2.read(), tok) == Redraw::drawn && tok == 8);
            CHECK(d2.allows(8) && !d2.allows(9));
            const int32_t fin[] = {9};
            CHECK(g.scan(fin, 1, 0) == -1);
        }
        // 3) kind: tools (think: false): refused token after header does not corrupt after_header_
        {
            const char* hello_nt =
                R"({"kind":"tools","tools":[{"type":"function","function":{"name":"hello","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}}],"tool_choice":"auto","think":false})";
            Guard g(ivp);
            CHECK(g.begin(hello_nt, nullptr, 0, err));
            const int32_t seq[] = {5, 7, 10, 8, 5, 10, 11, 12, 0, 2, 3, 4, 1, 1, 8, 5, 7};   // 2nd call refuses <|content_text|>
            CHECK(g.scan(seq, 17, 0) == 16);
            Draws d{{10}, {}, {}};
            int32_t tok = -1;
            CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 10);
            CHECK(d.allows(10) && !d.allows(7) && !d.allows(6));
            const int32_t rest[] = {11, 12, 0, 2, 3, 4, 1, 1, 8, 9};
            CHECK(g.scan(rest, 10, 0) == -1);
        }
        // 4) kind: json_object (no tools): forbids <|end_message|> and <|message_model|> inside a JSON string, allows <|end_message|> when complete
        {
            Guard g(ivp);
            CHECK(g.begin(jo, nullptr, 0, err));
            const int32_t in_str_end[] = {5, 7, 0, 2, 3, 14, 8};   // {"a":"<|end_message|> MUST be refused!
            CHECK(g.scan(in_str_end, 7, 0) == 6);
            Draws d{{14}, {}, {}};
            int32_t tok = -1;
            CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 14);
            CHECK(!d.allows(8) && !d.allows(5) && d.allows(14));
            const int32_t finish[] = {1, 8, 9};
            CHECK(g.scan(finish, 3, 0) == -1);

            Guard g2(ivp);
            CHECK(g2.begin(jo, nullptr, 0, err));
            const int32_t in_str_hdr[] = {5, 7, 0, 2, 3, 14, 5};   // {"a":"<|message_model|> MUST be refused!
            CHECK(g2.scan(in_str_hdr, 7, 0) == 6);
        }
        // 5) kind: json_schema + tools: accepts JSON answer OR tool call (with parallel call) after optional thinking
        {
            const char* both =
                R"({"kind":"json_schema","schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false},"tools":[{"type":"function","function":{"name":"hello","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}}]})";
            // Path A: thinking -> <|content_text|> -> JSON -> <|end_message|> -> turn end
            Guard ga(ivp);
            CHECK(ga.begin(both, nullptr, 0, err));
            const int32_t ans[] = {5, 6, 10, 8, 5, 7, 0, 2, 3, 4, 1, 8, 9};
            CHECK(ga.scan(ans, 13, 0) == -1);
            // Path B: thinking -> tool call -> 2nd tool call -> turn end
            Guard gb(ivp);
            CHECK(gb.begin(both, nullptr, 0, err));
            const int32_t calls[] = {
                5, 6, 10, 8,
                5, 10, 11, 12, 0, 2, 3, 4, 1, 1, 8,
                5, 10, 11, 12, 0, 2, 3, 4, 1, 1, 8,
                9
            };
            CHECK(gb.scan(calls, 27, 0) == -1);
            // Path C: miss right after <|message_model|> -> mask allows {, hello, <|content_text|>, <|content_thinking|>, forbids <|message_model|> & <|end_message|>
            Guard gc(ivp);
            CHECK(gc.begin(both, nullptr, 0, err));
            const int32_t bad_open[] = {5, 4};   // '1' is neither JSON object opener nor tool name
            CHECK(gc.scan(bad_open, 2, 0) == 1);
            Draws d{{10}, {}, {}};
            int32_t tok = -1;
            CHECK(gc.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 10);
            CHECK(d.allows(0) && d.allows(10) && d.allows(7) && d.allows(6));
            CHECK(!d.allows(5) && !d.allows(8) && !d.allows(4));
            const int32_t rest[] = {11, 12, 0, 2, 3, 4, 1, 1, 8, 9};
            CHECK(gc.scan(rest, 10, 0) == -1);
        }
        // 6) kind: tools with prompt ending directly in <|message_model|>: trigger is armed for immediate call
        {
            const char* hello_req =
                R"({"kind":"tools","tools":[{"type":"function","function":{"name":"hello","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}}],"tool_choice":"required","think":false})";
            const int64_t prompt_hdr[] = {5};
            Guard gp(ivp);
            CHECK(gp.begin(hello_req, prompt_hdr, 1, err) && gp.on());
            const int32_t bad_mid[] = {10, 0};   // hello fires trigger, then '{' is rejected before <|content_invoke_tool_json|>
            CHECK(gp.scan(bad_mid, 2, 0) == 1);
            Draws d{{11}, {}, {}};
            int32_t tok = -1;
            CHECK(gp.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 11);
            CHECK(d.allows(11) && !d.allows(0));
            const int32_t rest[] = {12, 0, 2, 3, 4, 1, 1, 8, 9};
            CHECK(gp.scan(rest, 9, 0) == -1);
        }
        set_tool_form(saved_tf);
        set_reply_form(saved_rf);
    }
    {   // Qwen's calls: the grammar starts where a call does, a <tool_call> followed by its <function=; prose that
        // quotes the tag stays free text
        const ToolForm saved_tf = tool_form();
        basalt::program::grammar::set_tool_form(basalt::program::qwen_tool_form());
        const PackVocab cv = load_chars();
        std::string err;
        const std::string tools =
            R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
            R"("properties":{"flag":{"type":"boolean"}},"required":["flag"]}}}],"tool_choice":"auto"})";
        for (const char* prose : {"The model emits <tool_call> when it wants a tool.",
                                  "It starts with\n<tool_call>\nand ends with </tool_call>.",
                                  "Write `<tool_call>` then the function."}) {
            Guard g(cv);
            CHECK(g.begin(tools, nullptr, 0, err) && g.on());
            CHECK(scan_text(g, prose) == -1);
        }
        Guard ok(cv);
        CHECK(ok.begin(tools, nullptr, 0, err));
        CHECK(scan_text(ok, "Sure.\n\n<tool_call>\n<function=f>\n<parameter=flag>\ntrue\n</parameter>\n</function>\n"
                            "</tool_call>") == -1);
        Guard bad(cv);   // a real call is held to its schema
        CHECK(bad.begin(tools, nullptr, 0, err));
        const std::string call = "Sure.\n\n<tool_call>\n<function=f>\n<parameter=flag>\nmaybe";
        CHECK(scan_text(bad, call) == (int) char_ids(call).size() - 5);
        Guard name(cv);
        CHECK(name.begin(tools, nullptr, 0, err));
        const std::string other = "<tool_call>\n<function=g";
        CHECK(scan_text(name, other) == (int) char_ids(other).size() - 1);
        set_tool_form(saved_tf);
    }
    {   // Qwen's empty text value: closed after one newline or two, and the next parameter's tag may follow either
        const ToolForm saved_tf = tool_form();
        basalt::program::grammar::set_tool_form(basalt::program::qwen_tool_form());
        const PackVocab cv = load_chars();
        std::string err;
        const std::string tools =
            R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
            R"("properties":{"a":{"type":"string"},"b":{"type":"string"}},"required":["a","b"]}}}],"tool_choice":"auto"})";
        for (const char* a_value : {"", "\n", "x\n"})
            for (const char* b_value : {"", "\n", "x\n"}) {
                Guard g(cv);
                CHECK(g.begin(tools, nullptr, 0, err));
                CHECK(scan_text(g, std::string("<tool_call>\n<function=f>\n<parameter=a>\n") + a_value + "</parameter>\n<parameter=b>\n" +
                                   b_value + "</parameter>\n</function>\n</tool_call>") == -1);
            }
        Guard missing(cv);   // an empty first value does not let the call end without the second
        CHECK(missing.begin(tools, nullptr, 0, err));
        CHECK(scan_text(missing, "<tool_call>\n<function=f>\n<parameter=a>\n</parameter>\n</function>\n</tool_call>") != -1);
        set_tool_form(saved_tf);
    }
    {   // A short empty string is legal for a finite text choice only when the enum lists it.
        const ToolForm saved_tf = tool_form();
        basalt::program::grammar::set_tool_form(basalt::program::qwen_tool_form());
        const PackVocab cv = load_chars();
        for (bool allow_empty : {false, true}) {
            const std::string choices = allow_empty ? R"(["","auto"])" : R"(["auto","manual"])";
            const std::string tools =
                std::string(R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)") +
                R"("properties":{"mode":{"type":"string","enum":)" + choices + R"(}},"required":["mode"]}}}],"tool_choice":"auto"})";
            for (const std::string body : {"", "\n", "auto\n", "bogus\n"}) {
                Guard g(cv);
                CHECK(g.begin(tools, nullptr, 0, err));
                const bool ok = scan_text(g, "<tool_call>\n<function=f>\n<parameter=mode>\n" + body +
                                              "</parameter>\n</function>\n</tool_call>") == -1;
                CHECK(ok == (body == "auto\n" || (allow_empty && (body.empty() || body == "\n"))));
            }
        }
        set_tool_form(saved_tf);
    }
    {   // Reply-opened thinking (<|channel>thought\n ... <channel|>): the prompt ends at <|turn>model\n without
        // opening thinking, so the model itself emits <|channel> before the answer (Gemma 4).
        const ReplyForm saved_rf = reply_form();
        ReplyForm grf;
        grf.think_open = "<|channel>";
        grf.think_close = "<channel|>";
        grf.reply_opens_think = true;
        set_reply_form(grf);
        // ids: 0 { 1 } 2 "a" 3 : 4 1 5 <|channel> 6 <channel|> 7 <turn|> 8 <|turn> 9 thought 10 "\n" 11 hello
        const char* gv =
            "{\"{\":0,\"}\":1,\"\\\"a\\\"\":2,\":\":3,\"1\":4,\"<|channel>\":5,\"<channel|>\":6,"
            "\"<turn|>\":7,\"<|turn>\":8,\"thought\":9,\"\xC4\x8A\":10,\"hello\":11}";
        const char* gt = "[1,1,1,1,1,3,3,3,3,1,1,1]";
        PackVocab gpv;
        CHECK(vocab_from_pack(gv, gt, 12, {7}, gpv, err));
        set_reply_form(saved_rf);
        CHECK(gpv.think_open == 5 && gpv.think_close == 6 && gpv.block_header == -1 && gpv.reply_opens_think);

        const std::string schema =
            R"({"kind":"json_schema","schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}})";
        const int64_t prompt[] = {8, 11, 10};   // <|turn>model\n (no <|channel> in prompt)

        // 1) Thinking then JSON answer passes with 0 misses; propose_drafts waits until thinking or answer starts.
        {
            Guard g(gpv);
            CHECK(g.begin(schema, prompt, 3, err) && g.on());
            int32_t prop[8] = {};
            CHECK(g.propose_drafts(8, prop) == 0);   // <|channel> or '{' are both valid
            const int32_t seq[] = {5, 9, 10, 11, 6, 0, 2, 3, 4, 1, 7};
            CHECK(g.scan(seq, 11, 0) == -1 && g.misses() == 0);
        }
        // 2) Miss on token 0: redraw bitmask allows both <|channel> and '{', and forbids free text / <channel|> / <turn|>.
        {
            Guard g(gpv);
            CHECK(g.begin(schema, prompt, 3, err));
            const int32_t bad[] = {11};
            CHECK(g.scan(bad, 1, 0) == 0);
            Draws d{{5}, {}, {}};
            int32_t tok = -1;
            CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 5);
            CHECK(d.allows(5) && d.allows(0) && !d.allows(11) && !d.allows(6) && !d.allows(7));
            // Now inside thinking: free text passes until <channel|>; after <channel|>, '{' is forced and <|channel> is refused.
            const int32_t thought_and_reopen[] = {9, 10, 11, 6, 5};
            CHECK(g.scan(thought_and_reopen, 5, 0) == 4);
            Draws d2{{0}, {}, {}};
            CHECK(g.redraw({}, d2.draw(), d2.read(), tok) == Redraw::drawn && tok == 0);
            CHECK(d2.allows(0) && !d2.allows(5) && !d2.allows(11));
            const int32_t rest[] = {2, 3, 4, 1, 7};
            CHECK(g.scan(rest, 5, 0) == -1);
        }
        // 3) Direct JSON without thinking also passes, and once '{' is accepted <|channel> cannot open.
        {
            Guard g(gpv);
            CHECK(g.begin(schema, prompt, 3, err));
            const int32_t direct[] = {0, 2, 3, 4, 1, 7};
            CHECK(g.scan(direct, 6, 0) == -1 && g.misses() == 0);
            Guard g2(gpv);
            CHECK(g2.begin(schema, prompt, 3, err));
            const int32_t mid_think[] = {0, 5};
            CHECK(g2.scan(mid_think, 2, 0) == 1);
        }
        // 4) "think": false or prompt ending in empty channel (<channel|>) forbids <|channel> on token 0.
        {
            const std::string no_think =
                R"({"kind":"json_schema","schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false},"think":false})";
            Guard g(gpv);
            CHECK(g.begin(no_think, prompt, 3, err));
            const int32_t try_open[] = {5};
            CHECK(g.scan(try_open, 1, 0) == 0);
            Draws d{{0}, {}, {}};
            int32_t tok = -1;
            CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 0);
            CHECK(d.allows(0) && !d.allows(5));

            const int64_t empty_ch[] = {8, 5, 9, 10, 6};   // ends in <channel|>
            Guard g2(gpv);
            CHECK(g2.begin(schema, empty_ch, 5, err));
            CHECK(g2.scan(try_open, 1, 0) == 0);
        }
        // 5) Earlier <channel|> in multi-turn history does NOT block opening thinking on the new turn.
        {
            const int64_t multi[] = {8, 5, 9, 10, 6, 11, 7, 8, 11, 10};
            Guard g(gpv);
            CHECK(g.begin(schema, multi, 10, err));
            const int32_t seq[] = {5, 9, 10, 11, 6, 0, 2, 3, 4, 1, 7};
            CHECK(g.scan(seq, 11, 0) == -1 && g.misses() == 0);
        }
        // 6) refine_drafts crossing <|channel>...<channel|> prunes illegal post-think tokens and forces '{'.
        {
            Guard g(gpv);
            CHECK(g.begin(schema, prompt, 3, err));
            int32_t drafts[8] = {5, 9, 6, 11, 0};   // <|channel>, thought, <channel|>, hello(illegal!), {
            const auto r = g.refine_drafts(drafts, 5, 8, true, true);
            CHECK(r.pruned && r.added && r.kept == 3 && drafts[0] == 5 && drafts[1] == 9 && drafts[2] == 6 && drafts[3] == 0);
        }
    }
    {   // Message-per-call forced tool choice (Muse Glimmer): call_head + think=false activates eagerly from gprompt0.
        // ids: 0 " to="  1 "fact"  2 "ping"  3 "user"  4 "self"  5 "commentary"
        //      6 "<|message|>"  7 "<|eom|>"  8 "<|start|>"  9 "assistant"  10 "<|eot|>"
        //      11 "<atem:function_calls>\n"  12 "<atem:invoke name=\""  13 "\">\n"
        //      14 "</atem:invoke>\n"  15 "</atem:function_calls>"  16 "plan"
        std::string merr;
        const char* mv =
            "{\"\xC4\xA0to=\": 0, \"fact\": 1, \"ping\": 2, \"user\": 3, \"self\": 4, \"commentary\": 5, "
            "\"<|message|>\": 6, \"<|eom|>\": 7, \"<|start|>\": 8, \"assistant\": 9, \"<|eot|>\": 10, "
            "\"<atem:function_calls>\xC4\x8A\": 11, \"<atem:invoke\xC4\xA0name=\\\"\": 12, \"\\\">\xC4\x8A\": 13, "
            "\"</atem:invoke>\xC4\x8A\": 14, \"</atem:function_calls>\": 15, \"plan\": 16}";
        const char* mt = "[1, 1, 1, 1, 1, 1, 3, 3, 3, 1, 3, 1, 1, 1, 1, 1, 1]";
        ToolForm saved_tf = tool_form();
        ToolForm mtf;
        mtf.call_open = "<atem:function_calls>\n";
        mtf.call_close = "</atem:function_calls>";
        mtf.fn_open = "<atem:invoke name=\"";
        mtf.fn_mid = "\">\n";
        mtf.fn_close = "</atem:invoke>\n";
        mtf.param_open = "<atem:parameter name=\"";
        mtf.param_mid_text = mtf.param_mid_value = "\">";
        mtf.param_close = "</atem:parameter>\n";
        mtf.text_end = "</atem:parameter>";
        mtf.trigger = "<atem:function_calls>";
        mtf.trigger_pattern = "<\\|message\\|>\\n?(<atem:function_calls>)";
        mtf.call_head = " to=";
        mtf.call_join = "<|eom|><|start|>assistant to=";
        mtf.call_join_end = "<|message|>";
        set_tool_form(mtf);
        PackVocab mpv;
        const bool v_ok = vocab_from_pack(mv, mt, 17, {10}, mpv, merr);
        CHECK(v_ok);
        if (v_ok) {
            const int64_t prompt[] = {8, 9, 0};   // <|start|>assistant to=
            const std::string req_no_think =
                R"({"kind":"tools","tools":[{"type":"function","function":{"name":"fact"}},{"type":"function","function":{"name":"ping"}}],"tool_choice":"required","think":false})";
            Guard g(mpv);
            CHECK(g.begin(req_no_think, prompt, 2, merr) && g.on());
            const int32_t head[] = {0};
            CHECK(g.scan(head, 1, 0) == -1);
            Draws d{{1, 2}, {}, {}};
            int32_t tok = -1;
            CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 1);
            CHECK(d.allows(1) && d.allows(2) && !d.allows(3) && !d.allows(4) && !d.allows(5) && !d.allows(10));
            const int32_t call[] = {6, 11, 12, 1, 13, 14, 15, 10};   // after redraw committed token 1 ("fact")
            CHECK(g.scan(call, 8, 0) == -1);

            const std::string req_think =
                R"({"kind":"tools","tools":[{"type":"function","function":{"name":"fact"}},{"type":"function","function":{"name":"ping"}}],"tool_choice":"required"})";
            Guard gl(mpv);
            CHECK(gl.begin(req_think, prompt, 2, merr) && gl.on());
            const int32_t think_first[] = {0, 4, 6, 16};   // " to=self<|message|>plan" stays legal before trigger
            CHECK(gl.scan(think_first, 4, 0) == -1);

            // A call drafted inside thinking does not fire the grammar; a real call after <|message|> still does.
            const std::string req_auto =
                R"({"kind":"tools","tools":[{"type":"function","function":{"name":"fact"}}],"tool_choice":"auto"})";
            Guard gd(mpv);
            CHECK(gd.begin(req_auto, prompt, 2, merr) && gd.on());
            const int32_t drafted_then_real[] = {
                0, 4, 6, 16, 11, 12, 1, 13, 14, 15, 7, 8, 9,   // to=self<|message|>plan<atem:function_calls>...<|eom|><|start|>assistant
                0, 3, 6, 16, 7, 8, 9,                          // to=user<|message|>plan<|eom|><|start|>assistant (still allowed!)
                0, 1, 6, 11, 12, 1, 13, 14, 15, 10             // to=fact<|message|><atem:function_calls>...<|eot|>
            };
            CHECK(gd.scan(drafted_then_real, 30, 0) == -1);

            Guard gb(mpv);
            CHECK(gb.begin(req_auto, prompt, 2, merr) && gb.on());
            const int32_t drafted_then_bad[] = {
                0, 4, 6, 16, 11, 12, 2, 13, 14, 15, 7, 8, 9,   // undeclared "ping" inside thinking draft is unmasked
                0, 1, 6, 11, 12, 2, 13, 14, 15, 10             // undeclared "ping" in real call is rejected
            };
            CHECK(gb.scan(drafted_then_bad, 23, 0) == 18);
        }
        set_tool_form(saved_tf);
    }
}
}  // namespace grammar_guard_test
