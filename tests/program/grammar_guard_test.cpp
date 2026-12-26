// tests/program/grammar_guard_test.cpp - the pack vocabulary reader and the per-request window check (CPU only).
#include "grammar_guard_fixture.hpp"

using namespace grammar_guard_test;

int run_grammar_guard_test() {
    set_test_tool_form();
    const PackVocab pv = load();
    CHECK(pv.vocab->bytes(0) == "{");
    CHECK(pv.vocab->bytes(2) == "\"a\"");
    CHECK(pv.vocab->bytes(9) == " x");
    CHECK(pv.vocab->bytes(10) == "\n");
    CHECK(pv.vocab->bytes(8).empty());
    CHECK(pv.vocab->bytes(11) == "<tool_call>");
    CHECK(pv.vocab->bytes(13).empty());
    CHECK(pv.think_open == 6 && pv.think_close == 7);
    {
        PackVocab bad;
        std::string err;
        CHECK(!vocab_from_pack("[1]", kTypes, 14, {}, bad, err));
        CHECK(!vocab_from_pack(kVocab, "{}", 14, {}, bad, err));
    }

    const std::string jo = R"({"kind":"json_object"})";
    std::string err;
    {   // a valid object passes; a refused row is reported and its mask allows the object's opener only
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err) && g.on());
        const int32_t good[] = {0, 2, 3, 4, 1};
        CHECK(g.scan(good, 5, 0) == -1);
    }
    {
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        std::vector<float> user(pv.vocab->size(), 0.0f);
        user[0] = 5.0f;
        Draws d{{0}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw(user, d.draw(), d.read(), tok) == Redraw::drawn && tok == 0);
        CHECK(d.masks.size() == 1 && d.masks[0].size() == GrammarState::bitmask_words(pv.vocab->size()));
        CHECK(d.allows(0) && !d.allows(12) && !d.allows(8));
        const int32_t rest[] = {2, 3, 4, 1};
        CHECK(g.scan(rest, 4, 0) == -1);
        CHECK(g.misses() == 1 && g.on());
    }
    {   // an end token only where the object is complete
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t early[] = {0, 8};
        CHECK(g.scan(early, 2, 0) == 1);
        Guard h(pv);
        CHECK(h.begin(jo, nullptr, 0, err));
        const int32_t done[] = {0, 1, 8};
        CHECK(h.scan(done, 3, 0) == -1);
    }
    {   // a prompt that ends inside a thinking block: free text until the block closes
        Guard g(pv);
        const int64_t prompt[] = {9, 10, 6, 10};
        CHECK(g.begin(jo, prompt, 4, err));
        const int32_t out[] = {12, 12, 7, 0, 1};
        CHECK(g.scan(out, 5, 0) == -1);
        Guard h(pv);
        const int64_t closed[] = {6, 10, 7, 10};
        CHECK(h.begin(jo, closed, 4, err));
        const int32_t first[] = {12};
        CHECK(h.scan(first, 1, 0) == 0);
    }
    {   // tools: free text passes, the opener starts the grammar, then the layout is enforced
        Guard g(pv);
        CHECK(g.begin(kTools, nullptr, 0, err) && g.on());
        const int32_t text[] = {12, 9, 12};
        CHECK(g.scan(text, 3, 0) == -1);
        const int32_t call[] = {11, 12};
        CHECK(g.scan(call, 2, 0) == 1);
        Draws d{{10}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn);
        CHECK(d.allows(10) && !d.allows(12));
    }
    {   // a reply of blocks: thinking blocks pass, the grammar holds the answer block, the ends wait for the value
        const PackVocab bv = load_blocks();
        CHECK(bv.block_header == 5 && bv.think_open == 6 && bv.answer_open == 7 && bv.think_close == 8);
        CHECK(bv.vocab->end_ids().size() == 2);   // the turn's end and the block's end
        const int64_t prompt[] = {10, 8};          // the user's turn closed
        Guard g(bv);
        CHECK(g.begin(jo, prompt, 2, err));
        const int32_t think[] = {5, 6, 10, 10, 8, 5, 6, 10, 8, 5, 7, 0, 2, 3};
        CHECK(g.scan(think, 14, 0) == -1);
        // mid-object: the turn's end and the block's end are refused, and the redraw's mask has neither
        const int32_t stop[] = {9};
        CHECK(g.scan(stop, 1, 0) == 0);
        Draws d{{4}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 4);
        CHECK(!d.allows(9) && !d.allows(8) && !d.allows(5) && d.allows(4));
        const int32_t end_early[] = {8};
        CHECK(g.scan(end_early, 1, 0) == 0);
        Draws d2{{1}, {}, {}};
        CHECK(g.redraw({}, d2.draw(), d2.read(), tok) == Redraw::drawn && tok == 1);
        // complete: the block's end, then only the turn's end
        const int32_t close[] = {8, 9};
        CHECK(g.scan(close, 2, 0) == -1);
        Guard h(bv);
        CHECK(h.begin(jo, prompt, 2, err));
        const int32_t more[] = {5, 7, 0, 1, 8, 5};
        CHECK(h.scan(more, 6, 0) == 5);
    }
    {   // a reply of blocks: the answer right after the header (no text tag); the turn's end inside thinking is refused
        const PackVocab bv = load_blocks();
        Guard g(bv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bare[] = {5, 0, 1, 8, 9};
        CHECK(g.scan(bare, 5, 0) == -1);
        Guard h(bv);
        CHECK(h.begin(jo, nullptr, 0, err));
        const int32_t cut[] = {5, 6, 10, 9};
        CHECK(h.scan(cut, 4, 0) == 3);
        Draws d{{10}, {}, {}};
        int32_t tok = -1;
        CHECK(h.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn);
        CHECK(!d.allows(9) && d.allows(8) && d.allows(10));
        // before a header only a header; after it, a tag or the value's first text
        Guard k(bv);
        CHECK(k.begin(jo, nullptr, 0, err));
        const int32_t text[] = {10};
        CHECK(k.scan(text, 1, 0) == 0);
        Draws d3{{5}, {}, {}};
        CHECK(k.redraw({}, d3.draw(), d3.read(), tok) == Redraw::drawn && tok == 5);
        CHECK(d3.allows(5) && !d3.allows(0) && !d3.allows(6));
        const int32_t text2[] = {10};
        CHECK(k.scan(text2, 1, 0) == 0);
        Draws d4{{6}, {}, {}};
        CHECK(k.redraw({}, d4.draw(), d4.read(), tok) == Redraw::drawn && tok == 6);
        CHECK(d4.allows(0) && d4.allows(6) && d4.allows(7) && !d4.allows(10));
    }
    {   // out-of-range end_ids (negative and >= n_vocab) must not write out of bounds in mask_bias()
        ReplyForm rf;
        rf.header = "<|message_model|>";
        rf.think_open = "<|content_thinking|>";
        rf.think_close = "<|end_message|>";
        rf.answer_open = "<|content_text|>";
        set_reply_form(rf);
        PackVocab bv_oob;
        CHECK(vocab_from_pack(kBlockVocab, kBlockTypes, 12, {-5, 9, 999}, bv_oob, err));
        set_reply_form(ReplyForm());
        Guard g(bv_oob);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t cut[] = {5, 6, 10, 9};   // turn's end during thinking triggers blocks_ && thinking_ mask_bias
        CHECK(g.scan(cut, 4, 0) == 3);
        Draws d{{10}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 10);
        CHECK(d.masks[0].size() == GrammarState::bitmask_words(12) && !d.allows(9) && d.allows(10) && (d.masks[0][0] & ~((1u << 12) - 1u)) == 0u);
    }
    {   // "think": false: no thinking block; the header takes the answer
        const PackVocab bv = load_blocks();
        Guard g(bv);
        CHECK(g.begin(R"({"kind":"json_object","think":false})", nullptr, 0, err));
        const int32_t think[] = {5, 6};
        CHECK(g.scan(think, 2, 0) == 1);
        const int32_t answer[] = {7, 0, 1, 8, 9};
        CHECK(g.scan(answer, 5, 0) == -1);
    }
    {   // "think": false without a grammar: only the thinking block is refused, right after a header
        const PackVocab bv = load_blocks();
        Guard g(bv);
        CHECK(g.begin(R"({"kind":"text","think":false})", nullptr, 0, err) && g.on());
        const int32_t ok[] = {5, 7, 10, 10, 8, 5, 10, 11, 9};   // text block, then a call-like block, then the end
        CHECK(g.scan(ok, 9, 0) == -1);
        Guard h(bv);
        CHECK(h.begin(R"({"kind":"text","think":false})", nullptr, 0, err));
        const int32_t bad[] = {5, 7, 10, 8, 5, 6};
        CHECK(h.scan(bad, 6, 0) == 5);
        Draws d{{7}, {}, {}};
        int32_t tok = -1;
        CHECK(h.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 7);
        CHECK(!d.allows(6) && d.allows(5) && d.allows(7));
        const int64_t header[] = {5};
        Guard p(bv);   // a prompt that ends with a header: the first token is the block's
        CHECK(p.begin(R"({"kind":"text","think":false})", header, 1, err));
        const int32_t first[] = {6};
        CHECK(p.scan(first, 1, 0) == 0);
        Guard t(bv);   // thinking on: the text kind refuses nothing
        CHECK(t.begin(R"({"kind":"text"})", nullptr, 0, err) && !t.on());
    }
    {   // no calls: every block is a text block, the mask holds only its tag after a header
        const PackVocab bv = load_blocks();
        Guard g(bv);
        CHECK(g.begin(R"({"kind":"text","calls":false,"think":false})", nullptr, 0, err) && g.on());
        const int32_t ok[] = {5, 7, 10, 8, 5, 7, 10};
        CHECK(g.scan(ok, 7, 0) == -1);
        const int32_t bad[] = {8, 5, 10};
        CHECK(g.scan(bad, 3, 0) == 2);
        Draws d{{7}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 7);
        CHECK(d.allows(7) && !d.allows(10) && !d.allows(6));
    }
    {   // "think": false under a lazy tool grammar: free text until a call, the thinking block still refused
        const PackVocab bv = load_blocks();
        Guard g(bv);
        CHECK(g.begin(R"({"kind":"tools","tools":[{"name":"hello","parameters":{}}],"tool_choice":"auto","think":false})",
                      nullptr, 0, err) && g.on());
        const int32_t ok[] = {5, 7, 10, 10, 8, 5, 10};
        CHECK(g.scan(ok, 7, 0) == -1);
        const int32_t bad[] = {8, 5, 6};
        CHECK(g.scan(bad, 3, 0) == 2);
        Guard j(bv);   // after a header only a text block or the start of a tool's name
        CHECK(j.begin(R"({"kind":"tools","tools":[{"name":"hello","parameters":{}}],"tool_choice":"auto","think":false})",
                      nullptr, 0, err));
        const int32_t junk[] = {5, 0};
        CHECK(j.scan(junk, 2, 0) == 1);
        Guard r(bv);   // tool_choice required: no text block either
        CHECK(r.begin(R"({"kind":"tools","tools":[{"name":"hello","parameters":{}}],"tool_choice":"required","think":false})",
                      nullptr, 0, err));
        const int32_t txt[] = {5, 7};
        CHECK(r.scan(txt, 2, 0) == 1);
        Guard r2(bv);
        CHECK(r2.begin(R"({"kind":"tools","tools":[{"name":"hello","parameters":{}}],"tool_choice":"required","think":false})",
                       nullptr, 0, err));
        const int32_t call[] = {5, 10};
        CHECK(r2.scan(call, 2, 0) == -1);
        for (const char* tc : {R"({"type":"any"})", R"({"type":"tool","name":"hello"})",
                               R"({"type":"function","function":{"name":"hello"}})"}) {
            const std::string req = std::string(R"({"kind":"tools","tools":[{"name":"hello","parameters":{}}],"tool_choice":)") +
                                    tc + R"(,"think":false})";
            Guard gt(bv), gc(bv);
            CHECK(gt.begin(req, nullptr, 0, err) && gt.scan(txt, 2, 0) == 1);
            CHECK(gc.begin(req, nullptr, 0, err) && gc.scan(call, 2, 0) == -1);
        }
        Guard gn(bv);   // object-form tool_choice none: no grammar, guard stays off when thinking is allowed
        CHECK(gn.begin(R"({"kind":"tools","tools":[{"name":"hello","parameters":{}}],"tool_choice":{"type":"none"}})",
                       nullptr, 0, err));
        CHECK(!gn.on());
        Guard gn_nt(bv);   // with think: false, no tool grammar runs but the guard stays on to refuse thinking
        CHECK(gn_nt.begin(R"({"kind":"tools","tools":[{"name":"hello","parameters":{}}],"tool_choice":{"type":"none"},"think":false})",
                          nullptr, 0, err));
        CHECK(gn_nt.on() && gn_nt.scan(txt, 2, 0) == -1);
        const int32_t think_tok[] = {5, 6};
        Guard gn_nt2(bv);
        CHECK(gn_nt2.begin(R"({"kind":"tools","tools":[{"name":"hello","parameters":{}}],"tool_choice":{"type":"none"},"think":false})",
                           nullptr, 0, err));
        CHECK(gn_nt2.scan(think_tok, 2, 0) == 1);
        Guard k(bv);   // the thinking token never opens, whatever precedes it
        CHECK(k.begin(R"({"kind":"tools","tools":[{"name":"hello","parameters":{}}],"tool_choice":"auto","think":false})",
                      nullptr, 0, err));
        const int32_t mid[] = {5, 7, 10, 6};
        CHECK(k.scan(mid, 4, 0) == 3);
    }
    {   // "think": false in a reply of think tags: the grammar holds the reply from its first token and <think> never opens
        const std::string tools_off = R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f",)"
            R"("parameters":{"type":"object","properties":{"flag":{"type":"boolean"}},"required":["flag"]}}}],)"
            R"("tool_choice":"auto","think":false})";
        Guard g(pv);
        CHECK(g.begin(tools_off, nullptr, 0, err) && g.on());
        const int32_t text_then_think[] = {12, 9, 6};
        CHECK(g.scan(text_then_think, 3, 0) == 2);
        std::vector<float> user(pv.vocab->size(), 0.0f);
        Draws d{{12}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw(user, d.draw(), d.read(), tok) == Redraw::drawn && tok == 12);
        CHECK(!d.allows(6) && d.allows(12));
        Guard on(pv);   // thinking on: the tag is the model's to write
        CHECK(on.begin(kTools, nullptr, 0, err));
        CHECK(on.scan(text_then_think, 3, 0) == -1);
        Guard j(pv);    // a JSON answer: a prompt that ends inside a thinking block does not hold it back
        const int64_t open_prompt[] = {9, 6, 10};
        CHECK(j.begin(R"({"kind":"json_object","think":false})", open_prompt, 3, err));
        const int32_t free_text[] = {12};
        CHECK(j.scan(free_text, 1, 0) == 0);
        Guard t(pv);    // no grammar: only the tag is refused
        CHECK(t.begin(R"({"kind":"text","calls":true,"think":false})", nullptr, 0, err) && t.on());
        CHECK(t.scan(text_then_think, 3, 0) == 2);
        // the tag as a control token (a vocabulary whose think tags are not text)
        PackVocab cv;
        CHECK(vocab_from_pack(kVocab, "[1, 1, 1, 1, 1, 1, 3, 3, 3, 1, 1, 4, 1]", 14, {8}, cv, err));
        CHECK(cv.think_open == 6 && cv.vocab->bytes(6).empty());
        Guard c(cv);
        CHECK(c.begin(tools_off, nullptr, 0, err));
        CHECK(c.scan(text_then_think, 3, 0) == 2);
    }
    {   // tool_choice none: no grammar, the guard stays off
        Guard g(pv);
        CHECK(g.begin(R"({"kind":"tools","tools":[{"name":"f","parameters":{}}],"tool_choice":"none"})", nullptr, 0, err));
        CHECK(!g.on());
    }
    {   // a slot's guard is its own: two interleaved windows, one refused row each, the states stay apart
        Guard a(pv), b(pv);
        CHECK(a.begin(jo, nullptr, 0, err) && b.begin(jo, nullptr, 0, err));
        const int32_t wa[] = {0, 2, 12, 4};   // refused at row 2
        const int32_t wb[] = {0, 2, 3, 4};
        CHECK(a.scan(wa, 4, 0) == 2);
        CHECK(b.scan(wb, 4, 0) == -1);
        Draws d{{3}, {}, {}};
        int32_t tok = -1;
        CHECK(a.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 3);
        CHECK(d.allows(3) && !d.allows(12));
        const int32_t na[] = {4, 1};
        CHECK(a.scan(na, 2, 0) == -1);   // the corrected row 3 is what the slot continues from
        const int32_t nb[] = {1};
        CHECK(b.scan(nb, 1, 0) == -1);
        CHECK(a.misses() == 1 && b.misses() == 0);
    }
    {   // a draw refused once is drawn again under a freshly built mask; the guard stays on
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        Draws d{{12, 0}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 0);
        CHECK(d.masks.size() == 2 && d.masks[0] == d.masks[1] && g.on() && g.fallbacks() == 0);
        const int32_t rest[] = {1, 8};
        CHECK(g.scan(rest, 2, 0) == -1);   // the object is complete: enforcement went on
    }
    {   // Repeated redraws reuse mask_bits_ cleanly across empty and non-empty user_bias with no stale bits
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad1[] = {12};
        CHECK(g.scan(bad1, 1, 0) == 0);
        std::vector<float> user(pv.vocab->size(), 0.0f);
        user[0] = 3.5f;
        Draws d1{{0}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw(user, d1.draw(), d1.read(), tok) == Redraw::drawn && tok == 0);
        CHECK(d1.allows(0) && !d1.allows(1) && !d1.allows(12));
        // Second redraw with empty user_bias: previously allowed token 0 must be banned and newly allowed 1, 2 allowed
        CHECK(g.scan(bad1, 1, 0) == 0);
        Draws d2{{1}, {}, {}};
        CHECK(g.redraw({}, d2.draw(), d2.read(), tok) == Redraw::drawn && tok == 1);
        CHECK(!d2.allows(0) && d2.allows(1) && d2.allows(2) && !d2.allows(12));
        // Third redraw with user_bias excluding every allowed token returns Redraw::dead without invoking draw()
        CHECK(g.scan(bad1, 1, 0) == 0);
        std::vector<float> all_ban(pv.vocab->size(), -INFINITY);
        Draws d3{{8}, {}, {}};
        int32_t tok3 = -5;
        CHECK(g.redraw(all_ban, d3.draw(), d3.read(), tok3) == Redraw::dead && tok3 == -5 && d3.masks.empty() && !g.on());
    }
    {   // refused twice: the highest logit among the tokens the grammar accepts, never a refused one
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        Draws d{{12}, {}, std::vector<float>(pv.vocab->size(), 0.0f)};
        d.logits[12] = 9.0f;   // refused, and the likeliest of all
        d.logits[2] = 4.0f;    // `"a"` opens no object either
        d.logits[0] = 1.0f;    // `{`: the only token the grammar accepts
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::fallback && tok == 0);
        CHECK(d.masks.size() == 2 && g.fallbacks() == 1 && g.on());
        const int32_t rest[] = {1, 8};
        CHECK(g.scan(rest, 2, 0) == -1);
    }
    {   // the fallback adds the request's own bias to the logits
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        std::vector<float> user(pv.vocab->size(), 0.0f);
        Draws d{{12}, {}, std::vector<float>(pv.vocab->size(), 0.0f)};
        int32_t tok = -1;
        CHECK(g.redraw(user, d.draw(), d.read(), tok) == Redraw::fallback && tok == 0);
    }
    {   // no token allowed: the request's bias rules out every one the grammar allows
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        std::vector<float> user(pv.vocab->size(), 0.0f);
        user[0] = -INFINITY;   // `{` is the only token the grammar allows
        Draws d{{12}, {}, std::vector<float>(pv.vocab->size(), 0.0f)};
        int32_t tok = -7;
        CHECK(g.redraw(user, d.draw(), d.read(), tok) == Redraw::dead && tok == -7);
        CHECK(d.masks.empty() && !g.on());
    }
    {   // fallback picks +INFINITY allowed logits and distinguishes all-non-finite logits from empty mask
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        std::vector<float> lg(pv.vocab->size(), 0.0f);
        lg[12] = INFINITY;    // disallowed token with +inf must NOT be chosen
        lg[0] = INFINITY;     // allowed `{` with +inf MUST be chosen
        Draws d{{12}, {}, lg};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::fallback && tok == 0 && g.on());

        // All allowed logits non-finite (NaN / -inf): returns Redraw::dead cleanly without crashing or picking disallowed
        Guard h(pv);
        CHECK(h.begin(jo, nullptr, 0, err));
        CHECK(h.scan(bad, 1, 0) == 0);
        std::vector<float> bad_lg(pv.vocab->size(), 1.0f);
        bad_lg[0] = NAN;
        Draws d2{{12}, {}, bad_lg};
        int32_t tok2 = -9;
        CHECK(h.redraw({}, d2.draw(), d2.read(), tok2) == Redraw::dead && tok2 == -9 && !h.on());

        // NaN in user_bias on the only allowed token rules it out immediately before draw()
        Guard u(pv);
        CHECK(u.begin(jo, nullptr, 0, err));
        CHECK(u.scan(bad, 1, 0) == 0);
        std::vector<float> nan_bias(pv.vocab->size(), 0.0f);
        nan_bias[0] = NAN;
        Draws d3{{12}, {}, std::vector<float>(pv.vocab->size(), 0.0f)};
        int32_t tok3 = -11;
        CHECK(u.redraw(nan_bias, d3.draw(), d3.read(), tok3) == Redraw::dead && tok3 == -11 && d3.masks.empty() && !u.on());
    }
    {   // a failed draw or logits read is a failure, not a verdict on the grammar
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        Draws d{{12}, {}, {}};
        d.fail = true;
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::failed && g.on());
        Draws e{{12}, {}, {}};
        CHECK(g.redraw({}, e.draw(), [](std::vector<float>&) { return false; }, tok) == Redraw::failed);
    }
    {   // a first window's rows before the generated ones are prompt tokens: not fed to the grammar
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t rows[] = {12, 9, 0, 1};   // two prompt tokens the object grammar would refuse, then {}
        CHECK(g.scan(rows, 4, 2) == -1);
        Guard h(pv);
        CHECK(h.begin(jo, nullptr, 0, err));
        CHECK(h.scan(rows, 4, 0) == 0);          // fed from row 0 they are refused
        Guard k(pv);
        CHECK(k.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12, 9, 12};
        CHECK(k.scan(bad, 3, 2) == 2);           // the first generated row is the one reported
    }
    {   // the last think tag decides, however far back it is
        Guard g(pv);
        std::vector<int64_t> prompt = {6};
        for (int i = 0; i < 40; ++i) prompt.push_back(12);
        CHECK(g.begin(jo, prompt.data(), prompt.size(), err));
        const int32_t free_text[] = {12, 12, 7, 0, 1};
        CHECK(g.scan(free_text, 5, 0) == -1);   // still inside the block: free text until it closes
        Guard h(pv);
        std::vector<int64_t> closed = {6, 7};
        for (int i = 0; i < 40; ++i) closed.push_back(12);
        CHECK(h.begin(jo, closed.data(), closed.size(), err));
        const int32_t first[] = {12};
        CHECK(h.scan(first, 1, 0) == 0);        // the block closed long ago: enforced from the first token
    }
    {
        Guard g(pv);
        CHECK(!g.begin("{", nullptr, 0, err));
    }
    {   // redraw() caps mask to forced_prefix tokens so multi-byte punctuation (e.g. "\",", "\":") cannot leak on quote redraw
        const char* kStrVocab =
            "{\"{\": 0, \"}\": 1, \"\xC4\xA0\": 2, \"\\\"\": 3, \"\\\",\": 4, \"\\\":\": 5, \"\xC4\xA0\\\"\": 6, "
            "\"a\": 7, \"1\": 8, \",\": 9, \":\": 10, \"<|im_end|>\": 11}";
        const char* kStrTypes = "[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3]";
        PackVocab pv_str;
        CHECK(vocab_from_pack(kStrVocab, kStrTypes, 12, {11}, pv_str, err));
        CHECK(pv_str.vocab->bytes(2) == " " && pv_str.vocab->bytes(3) == "\"" &&
              pv_str.vocab->bytes(4) == "\"," && pv_str.vocab->bytes(5) == "\":" &&
              pv_str.vocab->bytes(6) == " \"");

        // 1. Vocab::prefix_matches returns only exact byte prefixes of text
        std::vector<int32_t> prefs;
        pv_str.vocab->prefix_matches("\"", prefs);
        CHECK(prefs.size() == 1 && prefs[0] == 3);
        pv_str.vocab->prefix_matches("\",", prefs);
        CHECK(prefs.size() == 2 &&
              std::find(prefs.begin(), prefs.end(), 3) != prefs.end() &&
              std::find(prefs.begin(), prefs.end(), 4) != prefs.end());
        pv_str.vocab->prefix_matches("", prefs);
        CHECK(prefs.empty());
        pv_str.vocab->prefix_matches("z", prefs);
        CHECK(prefs.empty());

        const std::string str_schema =
            R"({"kind":"json_schema","schema":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}})";
        const int32_t hdr[] = {0, 3, 7, 5, 2};   // `{"a": ` -> space rule done, forced_prefix == "\""
        const int32_t bad_digit[] = {8};         // unquoted `1` refused after `{"a": `

        // 2. Guard::redraw() restricts mask to `"` (token 3), excluding `",` (4), `":` (5), `1` (8)
        {
            Guard g(pv_str);
            CHECK(g.begin(str_schema, nullptr, 0, err));
            CHECK(g.scan(hdr, 5, 0) == -1);
            CHECK(g.scan(bad_digit, 1, 0) == 0);
            Draws d{{3}, {}, {}};
            int32_t tok = -1;
            CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 3);
            CHECK(d.allows(3) && !d.allows(4) && !d.allows(5) && !d.allows(8));
            const int32_t rest[] = {8, 3, 1};   // `1"}`
            CHECK(g.scan(rest, 3, 0) == -1);
        }

        // 3. Intentional leading punctuation still passes cleanly
        {   // (a) direct scan() with `",` (token 4) without redraw
            Guard g(pv_str);
            CHECK(g.begin(str_schema, nullptr, 0, err));
            const int32_t seq[] = {0, 3, 7, 5, 2, 4, 7, 3, 1};   // `{"a": ",a"}`
            CHECK(g.scan(seq, 9, 0) == -1);
        }
        {   // (b) direct scan() through ` "` (token 6) + `,` (token 9) without redraw
            Guard g(pv_str);
            CHECK(g.begin(str_schema, nullptr, 0, err));
            const int32_t seq[] = {0, 3, 7, 5, 6, 9, 7, 3, 1};   // `{"a": ",a"}`
            CHECK(g.scan(seq, 9, 0) == -1);
        }
        {   // (c) after redraw emits `"` (token 3), leading `,` (9) or `:` (10) works
            Guard g1(pv_str);
            CHECK(g1.begin(str_schema, nullptr, 0, err));
            CHECK(g1.scan(hdr, 5, 0) == -1);
            CHECK(g1.scan(bad_digit, 1, 0) == 0);
            Draws d1{{3}, {}, {}};
            int32_t tok1 = -1;
            CHECK(g1.redraw({}, d1.draw(), d1.read(), tok1) == Redraw::drawn && tok1 == 3);
            const int32_t comma_val[] = {9, 7, 3, 1};   // `,a"}`
            CHECK(g1.scan(comma_val, 4, 0) == -1);

            Guard g2(pv_str);
            CHECK(g2.begin(str_schema, nullptr, 0, err));
            CHECK(g2.scan(hdr, 5, 0) == -1);
            CHECK(g2.scan(bad_digit, 1, 0) == 0);
            Draws d2{{3}, {}, {}};
            int32_t tok2 = -1;
            CHECK(g2.redraw({}, d2.draw(), d2.read(), tok2) == Redraw::drawn && tok2 == 3);
            const int32_t colon_val[] = {10, 7, 3, 1};   // `:a"}`
            CHECK(g2.scan(colon_val, 4, 0) == -1);
        }

        // 4. Fallback: when user_bias rules out all forced_prefix tokens, the full grammar mask is kept
        {
            Guard g(pv_str);
            CHECK(g.begin(str_schema, nullptr, 0, err));
            CHECK(g.scan(hdr, 5, 0) == -1);
            CHECK(g.scan(bad_digit, 1, 0) == 0);
            std::vector<float> ub(pv_str.vocab->size(), 0.0f);
            ub[3] = -INFINITY;
            Draws d{{4}, {}, {}};
            int32_t tok = -1;
            CHECK(g.redraw(ub, d.draw(), d.read(), tok) == Redraw::drawn && tok == 4);
            CHECK(d.allows(4) && d.allows(5));
        }
    }
    guard_forms_cases(jo, err);
    guard_drafts_cases(pv, jo, err);
    guard_calls_cases();
    guard_replies_cases();
    guard_keys_cases(err);
    if (g_fail == 0) std::printf("grammar_guard_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
