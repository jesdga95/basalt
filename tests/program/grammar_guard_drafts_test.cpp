// tests/program/grammar_guard_drafts_test.cpp - grammar_guard_test cases: draft proposal and refinement, streaming unions and lazy-trigger redraws (CPU only).
#include "grammar_guard_fixture.hpp"

namespace grammar_guard_test {
void guard_drafts_cases(const PackVocab& pv, const std::string& jo, std::string& err) {
    {   // Guard::propose_drafts & Guard::refine_drafts: pruning, forced completion, lazy triggers, thinking, blocks, and verify-loop parity
        const ToolForm saved_tf = tool_form();
        const ReplyForm saved_rf = reply_form();
        ToolForm tf;
        tf.call_open = "<tool_call>\n";
        tf.call_close = "</tool_call>";
        tf.fn_open = "<function=";
        tf.fn_mid = ">\n";
        tf.fn_close = "</function>\n";
        tf.param_open = "<parameter=";
        tf.param_mid_text = ">\n";
        tf.param_mid_value = ">\n";
        tf.param_close = "\n</parameter>\n";
        tf.text_end = "\n</parameter>";
        tf.trigger = "<tool_call>";
        set_tool_form(tf);
        set_reply_form(ReplyForm());

        // Vocab ids:
        //  0: <tool_call>   1: </tool_call>  2: "\n"         3: <function=   4: get_
        //  5: weather       6: time          7: >\n          8: <parameter=  9: city
        // 10: unit         11: Paris        12: celsius     13: \n</parameter>\n
        // 14: </function>\n 15: hello       16: <think>     17: </think>    18: <eos>
        // 19: "get"        20: "_"          21: "wea"       22: "ther"      23: "{"
        // 24: "}"          25: "\""         26: "summary"   27: ":"         28: "ok"
        std::vector<std::string> vbytes = {
            "<tool_call>", "</tool_call>", "\n", "<function=", "get_",
            "weather", "time", ">\n", "<parameter=", "city",
            "unit", "Paris", "celsius", "\n</parameter>\n",
            "</function>\n", "hello", "<think>", "</think>", "",
            "get", "_", "wea", "ther", "{",
            "}", "\"", "summary", ":", "ok"
        };
        PackVocab dpv;
        dpv.vocab = std::make_shared<const Vocab>(vbytes, std::vector<int32_t>{18});
        dpv.think_open = 16;
        dpv.think_close = 17;

        const std::string two_tools =
            R"({"kind":"tools","tools":[)"
            R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}},)"
            R"({"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}})"
            R"(],"tool_choice":"auto"})";

        // 1) Lazy trigger in lookahead: neural draft [<tool_call>] fires trigger on clone and appends "\n", "<function=", "get_"
        {
            Guard g(dpv);
            CHECK(g.begin(two_tools, nullptr, 0, err) && g.on());
            int32_t prop[8] = {};
            CHECK(g.propose_drafts(8, prop) == 0);   // inactive before trigger
            int32_t drafts[8] = {0};                 // [<tool_call>]
            const auto r = g.refine_drafts(drafts, 1, 8, true, true);
            CHECK(!r.pruned && r.added && r.n == 4);
            CHECK(drafts[0] == 0 && drafts[1] == 2 && drafts[2] == 3 && drafts[3] == 4);
            CHECK(g.drafts_pruned() == 0 && g.drafts_proposed() == 3);
            // Guard state itself was NOT mutated (still inactive, allows free text "hello")
            const int32_t free_tok[] = {15};
            CHECK(g.scan(free_tok, 1, 0) == -1);
        }
        // 2) Pre-verify pruning + forced completion; allow_append=false prunes only; allow_extend=false preserves valid drafts
        {
            Guard g(dpv);
            CHECK(g.begin(two_tools, nullptr, 0, err));
            const int32_t opened[] = {0, 2, 3, 4};   // <tool_call>\n<function=get_
            CHECK(g.scan(opened, 4, 0) == -1);
            // A failed packed-copy preview must leave the original choice and counters intact.
            int32_t broken[] = {5, 7, 8, 9, 7, 11, 13, 15};
            int32_t legal[] = {6, 7, 8, 9, 7, 11, 13, 14};
            CHECK(g.refine_drafts(broken, 8, 8, false, false, false).kept < 8);
            CHECK(g.refine_drafts(legal, 8, 8, false, false, false).kept == 8);
            CHECK(g.drafts_pruned() == 0 && g.drafts_proposed() == 0);
            // Drafts: ["weather", "hello"(illegal!), "Paris"] -> prune at 1, complete with ">\n", "<parameter=", "city", ">\n"
            int32_t d1[8] = {5, 15, 11};
            const auto r1 = g.refine_drafts(d1, 3, 8, true, true);
            CHECK(r1.pruned && r1.added && r1.n == 5);
            CHECK(d1[0] == 5 && d1[1] == 7 && d1[2] == 8 && d1[3] == 9 && d1[4] == 7);
            CHECK(g.drafts_pruned() == 2 && g.drafts_proposed() == 4);

            // allow_append=false: prunes illegal tail without appending
            int32_t d2[8] = {5, 15, 11};
            const auto r2 = g.refine_drafts(d2, 3, 8, false, true);
            CHECK(r2.pruned && !r2.added && r2.n == 1 && d2[0] == 5);

            // allow_extend=false (stochastic drawn_drafts): keeps valid draft [5] without appending,
            // but when draft 0 is illegal (kept == 0) still appends forced tokens if any.
            int32_t d3[8] = {5};
            const auto r3 = g.refine_drafts(d3, 1, 8, true, false);
            CHECK(!r3.pruned && !r3.added && r3.n == 1 && d3[0] == 5);
            // Advance past "weather" so forced prefix exists right at state 0: illegal draft 0 -> pruned to 0 -> appends forced!
            const int32_t wtok[] = {5};
            CHECK(g.scan(wtok, 1, 0) == -1);
            int32_t d4[8] = {15, 11};
            const auto r4_cap0 = g.refine_drafts(d4, 2, 0, true, true, false);
            CHECK(r4_cap0.pruned && !r4_cap0.added && r4_cap0.n == 0);
            int32_t d4_cap1[8] = {15, 11};
            const auto r4_cap1 = g.refine_drafts(d4_cap1, 2, 1, true, true, false);
            CHECK(r4_cap1.pruned && r4_cap1.added && r4_cap1.n == 1 && d4_cap1[0] == 7);
            const auto r4 = g.refine_drafts(d4, 2, 8, true, false);
            CHECK(r4.pruned && r4.added && r4.n == 4);
            CHECK(d4[0] == 7 && d4[1] == 8 && d4[2] == 9 && d4[3] == 7);
            // Every proposed token is accepted by Guard::scan
            CHECK(g.scan(d4, r4.n, 0) == -1);
        }
        // 3) Thinking block defers forced proposals; drafts crossing </think> prune illegal post-think tokens
        {
            const std::string jreq =
                R"({"kind":"json_schema","schema":{"type":"object","properties":{"summary":{"type":"string"}},"required":["summary"],"additionalProperties":false}})";
            const int64_t prompt[] = {16};   // open <think>
            Guard g(dpv);
            CHECK(g.begin(jreq, prompt, 1, err));
            int32_t prop[8] = {};
            CHECK(g.propose_drafts(8, prop) == 0);
            int32_t d[8] = {15, 17, 15, 23};   // hello, </think>, hello(illegal after </think>!), {
            const auto r = g.refine_drafts(d, 4, 8, true, true);
            // After </think>, '{' is strictly forced!
            CHECK(r.pruned && r.added && r.n == 3 && d[0] == 15 && d[1] == 17 && d[2] == 23);
        }
        // 4) Block-reply Phase::between forces block_header and stops at Phase::opened
        {
            ReplyForm rf;
            rf.header = "<|hdr|>";
            rf.think_open = "<|th|>";
            rf.think_close = "<|end|>";
            rf.answer_open = "<|txt|>";
            set_reply_form(rf);
            std::vector<std::string> bb = {"{", "}", "", "", "", "", ""};
            PackVocab bpv;
            bpv.vocab = std::make_shared<const Vocab>(bb, std::vector<int32_t>{6});
            bpv.block_header = 2;
            bpv.think_open = 3;
            bpv.think_close = 4;
            bpv.answer_open = 5;
            Guard g(bpv);
            CHECK(g.begin(jo, nullptr, 0, err));
            int32_t prop[4] = {};
            CHECK(g.propose_drafts(4, prop) == 1 && prop[0] == 2);
            set_reply_form(ReplyForm());
        }
        // 5) End-to-end simulated verify loop: 100% bitwise-identical token output with grammar drafting ON vs OFF,
        //    including BPE-split disagreement (target emits "get"+"_"+"wea"+"ther" while longest_match drafts "get_"+"weather")
        //    and noisy neural drafts that propose illegal tokens!
        {
            // Target token sequence (complete tool call with deliberate alternative BPE split "get"+"_"+"wea"+"ther")
            const std::vector<int32_t> target = {
                15, 0, 2, 3, 19, 20, 21, 22, 7, 8, 9, 7, 11, 13, 14, 1, 18
            };
            auto run_sim = [&](bool use_grammar_draft, bool noisy_drafter, int& windows_out, int& total_rows_out) {
                Guard g(dpv);
                CHECK(g.begin(two_tools, nullptr, 0, err));
                std::vector<int32_t> emitted;
                size_t pos = 0;
                windows_out = 0;
                total_rows_out = 0;
                const int max_win = 6;
                while (pos < target.size()) {
                    std::vector<int32_t> win(1, pos == 0 ? 15 : emitted.back());
                    // Optional noisy drafter: offers 3 drafts (sometimes wrong/illegal token 15)
                    if (noisy_drafter) {
                        for (int k = 0; k < 3; ++k) {
                            const size_t idx = pos + (size_t) k;
                            win.push_back((idx % 3 == 1) ? 15 : (idx < target.size() ? target[idx] : 18));
                        }
                    }
                    if (use_grammar_draft) {
                        const int n_in = (int) win.size() - 1;
                        win.resize((size_t) max_win, 0);
                        const auto gr = g.refine_drafts(win.data() + 1, n_in, max_win - 1, true, true);
                        win.resize((size_t) gr.n + 1);
                    }
                    const int T = (int) win.size();
                    ++windows_out;
                    total_rows_out += T;
                    // Target verify: row j predicts target[pos + j] if prefix win[1..j] matched target[pos..pos+j-1]
                    std::vector<int32_t> out(T, 18);
                    for (int j = 0; j < T; ++j) {
                        if (j > 0 && win[(size_t) j] != out[(size_t) j - 1]) {
                            out[(size_t) j] = 15;   // arbitrary divergent prediction after mismatch
                            continue;
                        }
                        out[(size_t) j] = (pos + (size_t) j < target.size()) ? target[pos + (size_t) j] : 18;
                    }
                    int a = 0;
                    while (a < T - 1 && win[(size_t) a + 1] == out[(size_t) a]) ++a;
                    CHECK(g.scan(out.data(), a + 1, 0) == -1);
                    for (int j = 0; j <= a; ++j) {
                        emitted.push_back(out[(size_t) j]);
                        ++pos;
                        if (out[(size_t) j] == 18) break;
                    }
                }
                return emitted;
            };
            int w_off = 0, r_off = 0, w_on = 0, r_on = 0;
            const auto seq_off = run_sim(false, false, w_off, r_off);
            const auto seq_on = run_sim(true, false, w_on, r_on);
            CHECK(seq_off == target && seq_on == target);   // 100% bitwise identical despite BPE split disagreement!
            CHECK(w_on < w_off);                            // strictly fewer decode windows!

            int wn_off = 0, rn_off = 0, wn_on = 0, rn_on = 0;
            const auto seqn_off = run_sim(false, true, wn_off, rn_off);
            const auto seqn_on = run_sim(true, true, wn_on, rn_on);
            CHECK(seqn_off == target && seqn_on == target); // 100% bitwise identical with noisy drafter too!
            CHECK(wn_on < wn_off && rn_on < rn_off);        // fewer windows AND fewer total verify rows!
        }
        {   // Fast paths: thinking passthrough + mid-window think_close, inactive regex trigger with long prose,
            // ban_think-only pruning, and record_stats=false.
            // 1. Thinking block with eager JSON grammar: pure think drafts pass through untouched; mid-window
            //    think_close followed by illegal JSON draft prunes and appends forced '{'.
            Guard gt(pv);
            const int64_t think_prompt[] = {6};   // <think>
            CHECK(gt.begin(jo, think_prompt, 1, err));
            int32_t td[6] = {12, 12, 12};
            auto r1 = gt.refine_drafts(td, 3, 6, true, true);
            CHECK(r1.n == 3 && !r1.pruned && !r1.added);
            int32_t out_p[4] = {};
            CHECK(gt.propose_drafts(4, out_p) == 0);   // nothing proposed while thinking
            int32_t td2[6] = {12, 7, 12};   // text, </think>, illegal 'hello' (grammar expects '{')
            auto r2 = gt.refine_drafts(td2, 3, 6, true, true);
            CHECK(r2.pruned && r2.added && r2.n == 3 && td2[0] == 12 && td2[1] == 7 && td2[2] == 0);

            // 2. record_stats=false leaves drafts_pruned() and drafts_proposed() untouched.
            const int64_t p0 = gt.drafts_pruned(), a0 = gt.drafts_proposed();
            int32_t td3[6] = {12, 7, 12};
            auto r3 = gt.refine_drafts(td3, 3, 6, true, true, false);
            CHECK(r3.pruned && r3.added && gt.drafts_pruned() == p0 && gt.drafts_proposed() == a0);

            // 3. Inactive lazy regex trigger with >64 bytes of prose: drafts pass cleanly without copying tail_.
            ToolForm rtf = saved_tf;
            rtf.trigger_pattern = R"(<tool_call>\s*)";
            set_tool_form(rtf);
            Guard gr(pv);
            const std::string regex_g =
                R"({"kind":"tools","tools":[{"name":"f","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}],"tool_choice":"auto"})";
            CHECK(gr.begin(regex_g, nullptr, 0, err));
            std::vector<int32_t> long_prose(32, 12);   // 32 * "hello" = 160 bytes in tail_
            CHECK(gr.scan(long_prose.data(), (int) long_prose.size(), 0) == -1);
            int32_t rd[4] = {12, 12, 12};
            auto rr = gr.refine_drafts(rd, 3, 4, true, true);
            CHECK(rr.n == 3 && !rr.pruned && !rr.added);
            CHECK(gr.propose_drafts(4, out_p) == 0);

            // 4. ban_think-only (!has_grammar_): prunes <think> without cloning GrammarState.
            set_reply_form({"<|thought|>", "<|end_block|>", "<|start|>", "<|answer|>"});
            const std::string bvocab =
                R"({"<|start|>":0,"<|thought|>":1,"<|end_block|>":2,"<|answer|>":3,"hello":4,"<|end|>":5})";
            const std::string btypes = "[3,3,3,3,1,3]";
            PackVocab bpv;
            CHECK(vocab_from_pack(bvocab, btypes, 6, {5}, bpv, err));
            Guard gb(bpv);
            CHECK(gb.begin(R"({"kind":"text","think":false})", nullptr, 0, err));
            CHECK(gb.on());
            int32_t bd[4] = {4, 1, 4};   // hello, <|thought|> (banned), hello
            auto rb = gb.refine_drafts(bd, 3, 4, true, true);
            CHECK(rb.pruned && !rb.added && rb.n == 1 && bd[0] == 4);
        }
        // 6) basalt-bench `-t grammar` schema: matches conv.ids multi-field JSON schema, tests kept/max_extend_kept
        //    gating, and verifies scan(..., count_window=false) does not double-count windows after redraw().
        {
            const PackVocab cpv = load_chars();
            const std::string bench_schema =
                R"({"kind":"json_schema","schema":{"type":"object","properties":{)"
                R"("topic":{"type":"string"},"summary":{"type":"string"},)"
                R"("comparison":{"type":"array","minItems":4,"items":{"type":"object","properties":{)"
                R"("dimension":{"type":"string"},"btree_behavior":{"type":"string"},)"
                R"("lsm_tree_behavior":{"type":"string"},)"
                R"("winner":{"type":"string","enum":["btree","lsm_tree","depends"]}},)"
                R"("required":["dimension","btree_behavior","lsm_tree_behavior","winner"],"additionalProperties":false}},)"
                R"("btree_worked_example":{"type":"string"},"lsm_tree_worked_example":{"type":"string"}},)"
                R"("required":["topic","summary","comparison","btree_worked_example","lsm_tree_worked_example"],)"
                R"("additionalProperties":false}})";
            Guard g(cpv);
            CHECK(g.begin(bench_schema, nullptr, 0, err));
            // After opening quote of required key "topic", "topic\"" is forced.
            CHECK(scan_text(g, "{\"") == -1);
            int32_t d[8] = {};
            const auto r = g.refine_drafts(d, 0, 8, true, true);
            CHECK(r.added && r.kept == 0 && r.n == 6);
            std::string forced;
            for (int i = 0; i < r.n; ++i) forced += cpv.vocab->bytes(d[i]);
            CHECK(forced == "topic\"");
            // Prefix confidence gating: with 2 surviving drafts ('t', 'o'), max_extend_kept=1 suppresses extension
            // while keeping the 2 legal drafts; max_extend_kept=2 allows extending "pic\"".
            int32_t d2[8] = {'t' - 32, 'o' - 32};
            const auto r_gate = g.refine_drafts(d2, 2, 8, true, true, false, 1);
            CHECK(!r_gate.pruned && !r_gate.added && r_gate.kept == 2 && r_gate.n == 2);
            const auto r_ext = g.refine_drafts(d2, 2, 8, true, true, false, 2);
            CHECK(!r_ext.pruned && r_ext.added && r_ext.kept == 2 && r_ext.n == 6);
            std::string forced2;
            for (int i = 0; i < r_ext.n; ++i) forced2 += cpv.vocab->bytes(d2[i]);
            CHECK(forced2 == "topic\"");
            // Post-redraw scan continuation: count_window=false advances grammar without incrementing windows().
            const int64_t w0 = g.windows();
            const int32_t bad_and_forced[4] = {'x' - 32, 'o' - 32, 'p' - 32, 'i' - 32};
            CHECK(g.scan(bad_and_forced, 4, 0, true) == 0 && g.windows() == w0 + 1);
            Draws dr{{'t' - 32}, {}, {}};
            int32_t tok = -1;
            CHECK(g.redraw({}, dr.draw(), dr.read(), tok) == Redraw::drawn && tok == 't' - 32);
            CHECK(g.scan(bad_and_forced, 4, 1, false) == -1 && g.windows() == w0 + 1);
            // Verify a complete schema-compliant reply (with 4 comparison items) is accepted end-to-end.
            Guard g2(cpv);
            CHECK(g2.begin(bench_schema, nullptr, 0, err));
            const std::string item =
                R"({"dimension":"d","btree_behavior":"b","lsm_tree_behavior":"l","winner":"depends"})";
            const std::string sample =
                R"({"topic":"t","summary":"s","comparison":[)" + item + "," + item + "," + item + "," + item +
                R"(],"btree_worked_example":"be","lsm_tree_worked_example":"le"})";
            CHECK(scan_text(g2, sample) == -1);
            const int32_t eos[] = {98};
            CHECK(g2.scan(eos, 1, 0) == -1);
        }
        set_tool_form(saved_tf);
        set_reply_form(saved_rf);
    }
    {   // Streaming DeepSeek-V4.1 Guard test: mixed string-or-object union + close-tag masking inside JSON strings
        const ToolForm saved_tf = tool_form();
        const ReplyForm saved_rf = reply_form();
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
        set_reply_form(ReplyForm());

        // Vocab with single-char ASCII (0..94), "\n" (95), fullwidth bar "｜" (96),
        // whole closing tag "</｜DSML｜ parameter>" (97), whole open-block tag "<｜DSML｜ calls>" (98), and EOS (99).
        std::vector<std::string> toks;
        for (int ch = 32; ch <= 126; ++ch) toks.push_back(std::string(1, (char) ch));
        toks.push_back("\n");                    // 95
        toks.push_back("\xef\xbd\x9c");          // 96: U+FF5C '｜'
        toks.push_back(ds.text_end);             // 97: "</｜DSML｜ parameter>"
        toks.push_back(ds.trigger);              // 98: "<｜DSML｜ calls>"
        toks.push_back("");                      // 99: EOS
        PackVocab dspv;
        dspv.vocab = std::make_shared<const Vocab>(toks, std::vector<int32_t>{99});

        auto encode_ds = [&](const std::string& s) {
            std::vector<int32_t> ids;
            for (size_t i = 0; i < s.size();) {
                if (s.compare(i, 3, "\xef\xbd\x9c") == 0) {
                    ids.push_back(96);
                    i += 3;
                } else if (s[i] == '\n') {
                    ids.push_back(95);
                    ++i;
                } else {
                    ids.push_back((int32_t) ((unsigned char) s[i] - 32));
                    ++i;
                }
            }
            return ids;
        };
        auto stream_scan = [&](Guard& g, const std::string& s) {
            const std::vector<int32_t> ids = encode_ds(s);
            for (size_t i = 0; i < ids.size(); ++i) {
                if (g.scan(&ids[i], 1, 0) != -1) return (int) i;
            }
            return -1;
        };

        const std::string req = R"({"kind":"tools","tools":[{"name":"SendMessage","parameters":{"type":"object",)"
                                R"("properties":{"to":{"type":"string"},"message":{"anyOf":[{"type":"string"},)"
                                R"({"type":"object","properties":{"reason":{"type":"string"}},"required":["reason"],)"
                                R"("additionalProperties":false}]}},"required":["to","message"],"additionalProperties":false}}]})";

        // 1) Streaming plain-text message through string="true" succeeds end-to-end.
        {
            Guard g(dspv);
            CHECK(g.begin(req, nullptr, 0, err));
            const std::string call = ds.call_open + ds.fn_open + "SendMessage" + ds.fn_mid +
                                     ds.param_open + "to" + ds.param_mid_text + "alice" + ds.param_close +
                                     ds.param_open + "message" + ds.param_mid_text + "hello" + ds.param_close +
                                     ds.fn_close + ds.call_close;
            CHECK(stream_scan(g, call) == -1);
            const int32_t eos = 99;
            CHECK(g.scan(&eos, 1, 0) == -1);
        }

        // 2) Inside a string="false" JSON object string, both the whole close-tag token (97) and completing '>'
        //    after "</｜DSML｜ parameter" are refused by scan() and masked out by redraw().
        {
            Guard g(dspv);
            CHECK(g.begin(req, nullptr, 0, err));
            const std::string prefix = ds.call_open + ds.fn_open + "SendMessage" + ds.fn_mid +
                                       ds.param_open + "to" + ds.param_mid_text + "alice" + ds.param_close +
                                       ds.param_open + "message" + ds.param_mid_value + R"({"reason":"hi )";
            CHECK(stream_scan(g, prefix) == -1);
            // Whole closing-tag token 97 must be refused and masked out
            const int32_t whole_tag = 97;
            CHECK(g.scan(&whole_tag, 1, 0) == 0);
            Draws d1{{'o' - 32}, {}, {}};
            int32_t tok = -1;
            CHECK(g.redraw({}, d1.draw(), d1.read(), tok) == Redraw::drawn && tok == 'o' - 32);
            CHECK(!d1.allows(97) && d1.allows('"' - 32) && d1.allows('o' - 32));
            // Streaming partial tag "</｜DSML｜ parameter" is still allowed, then completing '>' is refused and masked out
            const std::string near_tag = "</" + dsml + " parameter";
            CHECK(stream_scan(g, near_tag) == -1);
            const int32_t gt = '>' - 32;
            CHECK(g.scan(&gt, 1, 0) == 0);
            Draws d2{{'"' - 32}, {}, {}};
            CHECK(g.redraw({}, d2.draw(), d2.read(), tok) == Redraw::drawn && tok == '"' - 32);
            CHECK(!d2.allows('>' - 32) && d2.allows('"' - 32) && d2.allows('a' - 32));
            // Finish valid JSON object and close the call cleanly
            const std::string tail = "}" + ds.param_close + ds.fn_close + ds.call_close;
            CHECK(stream_scan(g, tail) == -1);
            const int32_t eos = 99;
            CHECK(g.scan(&eos, 1, 0) == -1);
        }

        set_tool_form(saved_tf);
        set_reply_form(saved_rf);
    }
    {   // Byte-decode LUT parity: all 256 byte-level BPE code points plus non-alphabet Unicode pass-through
        std::string vjson = "{", tjson = "[";
        uint32_t next_cp = 256;
        auto append_utf8_json = [](std::string& dst, uint32_t cp) {
            std::string tmp;
            if (cp < 0x80u) {
                tmp += (char) cp;
            } else if (cp < 0x800u) {
                tmp += (char) (0xC0u | (cp >> 6));
                tmp += (char) (0x80u | (cp & 0x3Fu));
            } else if (cp < 0x10000u) {
                tmp += (char) (0xE0u | (cp >> 12));
                tmp += (char) (0x80u | ((cp >> 6) & 0x3Fu));
                tmp += (char) (0x80u | (cp & 0x3Fu));
            } else {
                tmp += (char) (0xF0u | (cp >> 18));
                tmp += (char) (0x80u | ((cp >> 12) & 0x3Fu));
                tmp += (char) (0x80u | ((cp >> 6) & 0x3Fu));
                tmp += (char) (0x80u | (cp & 0x3Fu));
            }
            for (unsigned char c : tmp) {
                if (c == '"' || c == '\\') { dst += '\\'; dst += (char) c; }
                else dst += (char) c;
            }
        };
        for (int b = 0; b < 256; ++b) {
            const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            const uint32_t cp = plain ? (uint32_t) b : next_cp++;
            if (b > 0) { vjson += ","; tjson += ","; }
            vjson += "\"";
            append_utf8_json(vjson, cp);
            vjson += "\":" + std::to_string(b);
            tjson += "1";
        }
        // Non-alphabet code points (>= 324 or unmapped) keep their literal UTF-8 encoding
        const uint32_t extras[] = {0x0144u, 0x4E2Du, 0xFF5Cu, 0x1F600u};
        const char* extra_utf8[] = {"\xC5\x84", "\xE4\xB8\xAD", "\xEF\xBD\x9C", "\xF0\x9F\x98\x80"};
        for (size_t k = 0; k < 4; ++k) {
            vjson += ",\"";
            append_utf8_json(vjson, extras[k]);
            vjson += "\":" + std::to_string(256 + k);
            tjson += ",1";
        }
        vjson += "}";
        tjson += "]";
        std::vector<std::string> decoded;
        PackVocab bpv;
        std::string berr;
        CHECK(decode_pack_bytes(vjson, tjson, 260, {}, decoded, bpv, berr));
        for (int b = 0; b < 256; ++b) {
            CHECK(decoded[(size_t) b].size() == 1 && (unsigned char) decoded[(size_t) b][0] == (unsigned char) b);
        }
        for (size_t k = 0; k < 4; ++k) CHECK(decoded[256 + k] == extra_utf8[k]);
    }
    {   // Guard lazy word-trigger redraw mask across partial boundary overlap in tail_
        const ToolForm saved_tf = tool_form();
        const ReplyForm saved_rf = reply_form();
        set_test_tool_form();
        set_reply_form(ReplyForm());
        std::vector<std::string> toks = {
            "<tool_", "call>bad", "call>\n", "<tool_call>bad", "<tool_call>\n", "hello", ""
        };
        PackVocab lpv;
        lpv.vocab = std::make_shared<const Vocab>(toks, std::vector<int32_t>{6});
        Guard g(lpv);
        std::string lerr;
        CHECK(g.begin(kTools, nullptr, 0, lerr) && g.on());
        const int32_t seq[] = {5, 0, 1};   // "hello", "<tool_", "call>bad" -> refused at row 2
        CHECK(g.scan(seq, 3, 0) == 2);
        Draws d{{2}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 2);
        CHECK(!d.allows(1) && d.allows(2) && !d.allows(3) && d.allows(4) && d.allows(5));
        set_tool_form(saved_tf);
        set_reply_form(saved_rf);
    }
    {   // A sampled neural draft refused by Guard stays in the verify window so p/q and redraw stay unbiased.
        const ToolForm saved_tf = tool_form();
        const ReplyForm saved_rf = reply_form();
        ToolForm tf;
        tf.call_open = "<tool_call>\n";
        tf.call_close = "</tool_call>";
        tf.fn_open = "<function=";
        tf.fn_mid = ">\n";
        tf.fn_close = "</function>\n";
        tf.param_open = "<parameter=";
        tf.param_mid_text = ">\n";
        tf.param_mid_value = ">\n";
        tf.param_close = "\n</parameter>\n";
        tf.text_end = "\n</parameter>";
        tf.trigger = "<tool_call>";
        set_tool_form(tf);
        set_reply_form(ReplyForm());

        std::vector<std::string> vbytes = {
            "<tool_call>", "</tool_call>", "\n", "<function=", "get_",
            "weather", "time", ">\n", "<parameter=", "city",
            "unit", "Paris", "celsius", "\n</parameter>\n",
            "</function>\n", "hello", "<think>", "</think>", ""
        };
        PackVocab dpv;
        dpv.vocab = std::make_shared<const Vocab>(vbytes, std::vector<int32_t>{18});
        dpv.think_open = 16;
        dpv.think_close = 17;
        const std::string two_tools =
            R"({"kind":"tools","tools":[)"
            R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}},)"
            R"({"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}})"
            R"(],"tool_choice":"auto"})";
        Guard g(dpv);
        std::string gerr;
        CHECK(g.begin(two_tools, nullptr, 0, gerr));
        const int32_t opened[] = {0, 2, 3, 4};  // <tool_call>\n<function=get_
        CHECK(g.scan(opened, 4, 0) == -1);      // allows weather(5) and time(6), refuses hello(15)

        int32_t dr_ref[4] = {15, 5};
        const auto gr = g.refine_drafts(dr_ref, 2, 8, true, false, false, 0);
        CHECK(gr.pruned && !gr.added && gr.kept == 0 && gr.n == 0);
        CHECK(dr_ref[0] == 15);
        CHECK(Guard::window_drafts(gr, 7, true) == 1);
        CHECK(Guard::window_drafts(gr, 7, false) == 0);
        const int32_t allowed_seq[1] = {5};
        CHECK(g.scan(allowed_seq, 1, 0, true) == -1);

        // Exact enumeration over p=(0.5, 0.3, 0.2), q=(0.2, 0.3, 0.5) on {weather(5), time(6), hello(15)}.
        const double p[3] = {0.5, 0.3, 0.2};
        const double q[3] = {0.2, 0.3, 0.5};
        const int32_t tok_id[3] = {5, 6, 15};
        const double msum = p[0] + p[1];
        const double pm[3] = {p[0] / msum, p[1] / msum, 0.0};
        double rsum = 0.0;
        for (int i = 0; i < 3; ++i) rsum += std::max(0.0, p[i] - q[i]);
        auto eval_mode = [&](bool sampled_neural, double (&out_p)[3]) {
            out_p[0] = out_p[1] = out_p[2] = 0.0;
            for (int d = 0; d < 3; ++d) {
                Guard gc(dpv);
                std::string cerr;
                CHECK(gc.begin(two_tools, nullptr, 0, cerr));
                CHECK(gc.scan(opened, 4, 0) == -1);
                int32_t darr[2] = {tok_id[d]};
                const auto r = gc.refine_drafts(darr, 1, 8, true, false, false, 0);
                const bool tested = Guard::window_drafts(r, 7, sampled_neural) >= 1;
                double row_p[3] = {};
                if (tested) {
                    const double alpha = std::min(1.0, p[d] / q[d]);
                    row_p[d] += alpha;
                    for (int i = 0; i < 3; ++i)
                        row_p[i] += (1.0 - alpha) * std::max(0.0, p[i] - q[i]) / rsum;
                } else {
                    for (int i = 0; i < 3; ++i) row_p[i] = p[i];
                }
                for (int i = 0; i < 3; ++i) {
                    if (row_p[i] == 0.0) continue;
                    const int32_t pick[1] = {tok_id[i]};
                    Guard gs = gc;
                    if (gs.scan(pick, 1, 0, true) == 0) {
                        for (int j = 0; j < 3; ++j) out_p[j] += q[d] * row_p[i] * pm[j];
                    } else {
                        out_p[i] += q[d] * row_p[i];
                    }
                }
            }
        };
        double dropped_p[3] = {}, kept_p[3] = {};
        eval_mode(false, dropped_p);
        eval_mode(true, kept_p);
        CHECK(std::fabs(dropped_p[0] - 0.5125) < 1e-12 && dropped_p[2] == 0.0);
        CHECK(std::fabs(kept_p[0] - 0.625) < 1e-12 && std::fabs(kept_p[1] - 0.375) < 1e-12 && kept_p[2] == 0.0);

        set_tool_form(saved_tf);
        set_reply_form(saved_rf);
    }
}
}  // namespace grammar_guard_test
