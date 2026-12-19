// tests/program/grammar_guard_forms_test.cpp - grammar_guard_test cases: reply forms, tool forms and the block-reply models (CPU only).
#include "grammar_guard_fixture.hpp"

namespace grammar_guard_test {
void guard_forms_cases(const std::string& jo, std::string& err) {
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
    {
        const ToolForm saved_tf = tool_form();
        const ReplyForm saved_rf = reply_form();
        const char* mv =
            "{\"<|start|>\": 0, \"<|message|>\": 1, \"<|eom|>\": 2, \"<|eot|>\": 3, "
            "\"assistant\": 4, \"\xC4\xA0to=\": 5, \"self\": 6, \"user\": 7, \"commentary\": 8, \"hello\": 9, "
            "\"<atem:function_calls>\": 10, \"\xC4\x8A\": 11, \"<atem:invoke\xC4\xA0name=\\\"hello\\\">\": 12, "
            "\"<atem:parameter\xC4\xA0name=\\\"a\\\">\": 13, \"1\": 14, \"bad\": 15, "
            "\"</atem:parameter>\": 16, \"</atem:invoke>\": 17, \"</atem:function_calls>\": 18, "
            "\"other\": 19, \"<atem:invoke\xC4\xA0name=\\\"other\\\">\": 20, \"{\\\"a\\\":1}\": 21}";
        const char* mt = "[3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]";
        ToolForm tf;
        tf.call_open = "<|message|><atem:function_calls>\n";
        tf.fn_open = "<atem:invoke name=\"";
        tf.fn_mid = "\">\n";
        tf.param_open = "<atem:parameter name=\"";
        tf.param_mid_text = "\">";
        tf.param_mid_value = "\">";
        tf.param_close = "</atem:parameter>\n";
        tf.text_end = "</atem:parameter>";
        tf.fn_close = "</atem:invoke>\n";
        tf.fn_close_empty = "</atem:invoke>\n";
        tf.call_close = "</atem:function_calls>";
        tf.next_call_open = "<|eom|><|start|>assistant to=";
        tf.trigger = "<|message|><atem:function_calls>";
        tf.recipient_named_call = true;
        ReplyForm rf;
        rf.header = "<|start|>";
        rf.msg_open = "<|message|>";
        rf.think_close = "<|eom|>";
        set_tool_form(tf);
        set_reply_form(rf);
        PackVocab mpv;
        std::string merr;
        CHECK(vocab_from_pack(mv, mt, 22, {3}, mpv, merr));
        CHECK(mpv.recipient_blocks && mpv.msg_open == 1 && mpv.think_close == 2);
        CHECK(mpv.vocab->end_ids().size() == 1 && mpv.vocab->end_ids()[0] == 3);
        const char* tools_auto =
            R"({"kind":"tools","tools":[)"
            R"({"type":"function","function":{"name":"hello","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}},)"
            R"({"type":"function","function":{"name":"other","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}})"
            R"(],"tool_choice":"auto"})";
        const char* tools_auto_nt =
            R"({"kind":"tools","tools":[)"
            R"({"type":"function","function":{"name":"hello","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}},)"
            R"({"type":"function","function":{"name":"other","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}})"
            R"(],"tool_choice":"auto","think":false})";
        const char* tools_req_nt =
            R"({"kind":"tools","tools":[)"
            R"({"type":"function","function":{"name":"hello","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}},)"
            R"({"type":"function","function":{"name":"other","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}})"
            R"(],"tool_choice":"required","think":false})";
        const char* tools_req_t =
            R"({"kind":"tools","tools":[)"
            R"({"type":"function","function":{"name":"hello","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}},)"
            R"({"type":"function","function":{"name":"other","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}})"
            R"(],"tool_choice":"required","think":true})";
        const char* tools_named_nt =
            R"({"kind":"tools","tools":[)"
            R"({"type":"function","function":{"name":"hello","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}},)"
            R"({"type":"function","function":{"name":"other","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}})"
            R"(],"tool_choice":{"type":"function","function":{"name":"other"}},"think":false})";
        const int64_t prompt[] = {0, 4};
        const int64_t prompt_to[] = {0, 4, 5};
        {
            Guard g(mpv);
            CHECK(g.begin(tools_auto, prompt, 2, merr) && g.on());
            const int32_t seq[] = {
                5, 6, 1, 10, 11, 12, 11, 15, 2,
                0, 4, 5, 8, 1, 10, 11, 15, 2,
                0, 4, 5, 7, 1, 10, 11, 15, 2,
                0, 4, 5, 9, 1, 10, 11, 12, 11, 13, 14, 16, 11, 17, 11, 18,
                2, 0, 4, 5, 19, 1, 10, 11, 20, 11, 13, 14, 16, 11, 17, 11, 18,
                3
            };
            CHECK(g.scan(seq, (int) (sizeof seq / sizeof seq[0]), 0) == -1 && g.misses() == 0);
        }
        {
            Guard g(mpv);
            CHECK(g.begin(tools_auto, prompt, 2, merr));
            const int32_t bad_call[] = {5, 9, 1, 10, 11, 12, 11, 13, 15};
            CHECK(g.scan(bad_call, 9, 0) == 8);
        }
        {
            Guard g(mpv);
            CHECK(g.begin(tools_auto, prompt, 2, merr));
            const int32_t mismatch[] = {5, 9, 1, 10, 11, 20};
            CHECK(g.scan(mismatch, 6, 0) == 5);
        }
        {
            Guard g(mpv);
            CHECK(g.begin(tools_auto_nt, prompt, 2, merr) && g.on());
            const int32_t think_try[] = {5, 6};
            CHECK(g.scan(think_try, 2, 0) == 1);
            int32_t picked = -1;
            const auto r = g.redraw({}, [&](const uint32_t* bits, size_t, int32_t& tok) {
                CHECK(((bits[0] >> 6) & 1u) == 0u);
                CHECK(((bits[0] >> 7) & 1u) == 1u);
                CHECK(((bits[0] >> 9) & 1u) == 1u);
                tok = 7;
                return true;
            }, [&](std::vector<float>&) { return false; }, picked);
            CHECK(r == Redraw::drawn && picked == 7);
            const int32_t cont[] = {
                1, 15, 2,
                0, 4, 5, 9, 1, 10, 11, 12, 11, 13, 14, 16, 11, 17, 11, 18,
                2, 0, 4, 5, 19, 1, 10, 11, 20, 11, 13, 14, 16, 11, 17, 11, 18,
                3
            };
            CHECK(g.scan(cont, (int) (sizeof cont / sizeof cont[0]), 0) == -1);
        }
        {
            Guard g(mpv);
            CHECK(g.begin(R"({"kind":"text","calls":true,"think":false})", prompt, 2, merr) && g.on());
            const int32_t bad_t[] = {5, 6};
            CHECK(g.scan(bad_t, 2, 0) == 1);
            Guard g2(mpv);
            CHECK(g2.begin(R"({"kind":"text","calls":true,"think":false})", prompt, 2, merr) && g2.on());
            const int32_t ok_seq[] = {5, 7, 1, 15, 2, 0, 4, 5, 9, 1, 15, 3};
            CHECK(g2.scan(ok_seq, 12, 0) == -1);
            Guard g3(mpv);
            CHECK(g3.begin(R"({"kind":"text","calls":false,"think":false})", prompt, 2, merr) && g3.on());
            const int32_t no_tool[] = {5, 9};
            CHECK(g3.scan(no_tool, 2, 0) == 1);
        }
        {
            const char* js = R"({"kind":"json_schema","schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}})";
            Guard g(mpv);
            CHECK(g.begin(js, prompt, 2, merr) && g.on());
            const int32_t seq[] = {5, 6, 1, 15, 2, 0, 4, 5, 7, 1, 21, 3};
            CHECK(g.scan(seq, 12, 0) == -1);
            Guard g_bad_end(mpv);
            CHECK(g_bad_end.begin(js, prompt, 2, merr));
            const int32_t end_think[] = {5, 6, 1, 15, 3};
            CHECK(g_bad_end.scan(end_think, 5, 0) == 4);
            Guard g_bad_json(mpv);
            CHECK(g_bad_json.begin(js, prompt, 2, merr));
            const int32_t bad_json[] = {5, 7, 1, 15};
            CHECK(g_bad_json.scan(bad_json, 4, 0) == 3);
            const char* js_nt = R"({"kind":"json_schema","schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},"think":false})";
            Guard g_nt(mpv);
            CHECK(g_nt.begin(js_nt, prompt, 2, merr));
            const int32_t nt_think[] = {5, 6};
            CHECK(g_nt.scan(nt_think, 2, 0) == 1);
            Guard g_nt_ok(mpv);
            CHECK(g_nt_ok.begin(js_nt, prompt, 2, merr));
            const int32_t nt_ok[] = {5, 7, 1, 21, 3};
            CHECK(g_nt_ok.scan(nt_ok, 5, 0) == -1);
            const char* js_tools =
                R"({"kind":"json_schema","schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},"tools":[{"type":"function","function":{"name":"hello","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}}]})";
            Guard gt1(mpv);
            CHECK(gt1.begin(js_tools, prompt, 2, merr));
            const int32_t ans_ok[] = {5, 7, 1, 21, 3};
            CHECK(gt1.scan(ans_ok, 5, 0) == -1);
            Guard gt2(mpv);
            CHECK(gt2.begin(js_tools, prompt, 2, merr));
            const int32_t call_ok[] = {5, 9, 1, 10, 11, 12, 11, 13, 14, 16, 11, 17, 11, 18, 3};
            CHECK(gt2.scan(call_ok, 15, 0) == -1);
        }
        {
            for (int32_t bad_rec : {6, 7, 8, 3}) {
                Guard g(mpv);
                CHECK(g.begin(tools_req_nt, prompt_to, 3, merr));
                CHECK(g.scan(&bad_rec, 1, 0) == 0);
            }
            Guard g_ok(mpv);
            CHECK(g_ok.begin(tools_req_nt, prompt_to, 3, merr));
            const int32_t req_seq[] = {
                9, 1, 10, 11, 12, 11, 13, 14, 16, 11, 17, 11, 18,
                2, 0, 4, 5, 19, 1, 10, 11, 20, 11, 13, 14, 16, 11, 17, 11, 18, 3
            };
            CHECK(g_ok.scan(req_seq, (int) (sizeof req_seq / sizeof req_seq[0]), 0) == -1);
            Guard g_rt(mpv);
            CHECK(g_rt.begin(tools_req_t, prompt, 2, merr));
            const int32_t rt_user[] = {5, 7};
            CHECK(g_rt.scan(rt_user, 2, 0) == 1);
            Guard g_rt_ok(mpv);
            CHECK(g_rt_ok.begin(tools_req_t, prompt, 2, merr));
            const int32_t rt_seq[] = {5, 6, 1, 15, 2, 0, 4, 5, 19, 1, 10, 11, 20, 11, 13, 14, 16, 11, 17, 11, 18, 3};
            CHECK(g_rt_ok.scan(rt_seq, (int) (sizeof rt_seq / sizeof rt_seq[0]), 0) == -1);
            Guard g_named(mpv);
            CHECK(g_named.begin(tools_named_nt, prompt_to, 3, merr));
            const int32_t wrong_tool = 9;
            CHECK(g_named.scan(&wrong_tool, 1, 0) == 0);
            Guard g_named_ok(mpv);
            CHECK(g_named_ok.begin(tools_named_nt, prompt_to, 3, merr));
            const int32_t named_seq[] = {19, 1, 10, 11, 20, 11, 13, 14, 16, 11, 17, 11, 18, 2, 3};
            CHECK(g_named_ok.scan(named_seq, 15, 0) == -1);
            Guard g_after_call_bad(mpv);
            CHECK(g_after_call_bad.begin(tools_req_nt, prompt_to, 3, merr));
            const int32_t after_call_user[] = {9, 1, 10, 11, 12, 11, 13, 14, 16, 11, 17, 11, 18, 2, 0, 4, 5, 7};
            CHECK(g_after_call_bad.scan(after_call_user, 18, 0) == 17);
            Guard g_none_nt(mpv);
            CHECK(g_none_nt.begin(R"({"kind":"tools","tools":[{"type":"function","function":{"name":"hello","parameters":{}}}],"tool_choice":"none","think":false})", prompt, 2, merr));
            const int32_t none_try_tool[] = {5, 9};
            CHECK(g_none_nt.scan(none_try_tool, 2, 0) == 1);
            Guard g_tool_user(mpv);
            CHECK(g_tool_user.begin(R"({"kind":"tools","tools":[{"type":"function","function":{"name":"user","parameters":{}}}],"tool_choice":"required","think":false})", prompt_to, 3, merr));
            const int32_t tu[] = {7, 1};
            CHECK(g_tool_user.scan(tu, 2, 0) == -1);
        }
        set_tool_form(saved_tf);
        set_reply_form(saved_rf);
    }
}
}  // namespace grammar_guard_test
