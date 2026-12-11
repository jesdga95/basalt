// tests/program/grammar_guard_test.cpp - the pack vocabulary reader and the per-request window check (CPU only).
#include "tool_form_fixture.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/qwen_forms.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::program::grammar;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

// ids: 0 { 1 } 2 "a" 3 : 4 1 5 True 6 <think> 7 </think> 8 <|im_end|> 9 " x" 10 "\n" 11 <tool_call> 12 hello
static const char* kVocab =
    "{\"{\": 0, \"}\": 1, \"\\\"a\\\"\": 2, \":\": 3, \"1\": 4, \"True\": 5, \"<think>\": 6, \"</think>\": 7, "
    "\"<|im_end|>\": 8, \"\xC4\xA0x\": 9, \"\xC4\x8A\": 10, \"<tool_call>\": 11, \"hello\": 12}";
static const char* kTypes = "[1, 1, 1, 1, 1, 1, 4, 4, 3, 1, 1, 4, 1]";
static const char* kTools =
    R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
    R"("properties":{"flag":{"type":"boolean"}},"required":["flag"]}}}],"tool_choice":"auto"})";

// a reply of blocks: ids 0 { 1 } 2 "a" 3 : 4 1 5 <|message_model|> 6 <|content_thinking|>
// 7 <|content_text|> 8 <|end_message|> 9 <|content_model_end_sampling|> 10 hello 11 <think>
static const char* kBlockVocab =
    "{\"{\": 0, \"}\": 1, \"\\\"a\\\"\": 2, \":\": 3, \"1\": 4, \"<|message_model|>\": 5, \"<|content_thinking|>\": 6, "
    "\"<|content_text|>\": 7, \"<|end_message|>\": 8, \"<|content_model_end_sampling|>\": 9, \"hello\": 10, \"<think>\": 11}";
static const char* kBlockTypes = "[1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 1, 4]";

static PackVocab load_blocks() {
    ReplyForm f;
    f.header = "<|message_model|>";
    f.think_open = "<|content_thinking|>";
    f.think_close = "<|end_message|>";
    f.answer_open = "<|content_text|>";
    set_reply_form(f);
    PackVocab pv;
    std::string err;
    CHECK(vocab_from_pack(kBlockVocab, kBlockTypes, 12, {9}, pv, err));
    set_reply_form(ReplyForm());
    return pv;
}

static PackVocab load() {
    PackVocab pv;
    std::string err;
    CHECK(vocab_from_pack(kVocab, kTypes, 14, {8}, pv, err));
    return pv;
}

// the refused row's draws: `tokens` are returned in turn (the last repeats); the packed bitmasks they were drawn under are kept
struct Draws {
    std::vector<int32_t> tokens;
    std::vector<std::vector<uint32_t>> masks;
    std::vector<float> logits;
    bool fail = false;
    DrawFn draw() {
        return [this](const uint32_t* allow_mask, size_t n_words, int32_t& t) {
            masks.emplace_back(allow_mask, allow_mask + n_words);
            t = tokens[std::min(masks.size(), tokens.size()) - 1];
            return !fail;
        };
    }
    bool allows(int32_t id, size_t call = 0) const {
        return ((masks[call][(size_t) id >> 5] >> ((uint32_t) id & 31u)) & 1u) != 0u;
    }
    LogitsFn read() {
        return [this](std::vector<float>& lg) { lg = logits; return true; };
    }
};

// A vocabulary of one token per printable ASCII character and newline (ids 0..95, newline last), then
// 96 <tool_call>, 97 </tool_call> (added tokens) and 98 <|im_end|>.
static PackVocab load_chars() {
    std::string vocab = "{", types = "[";
    for (int c = 32; c < 127; ++c) {
        std::string key = c == ' ' ? "\xC4\xA0" : std::string(1, (char) c);
        if (c == '"' || c == '\\') key = "\\" + key;
        vocab += "\"" + key + "\": " + std::to_string(c - 32) + ", ";
        types += "1, ";
    }
    vocab += "\"\xC4\x8A\": 95, \"<tool_call>\": 96, \"</tool_call>\": 97, \"<|im_end|>\": 98}";
    types += "1, 4, 4, 3]";
    PackVocab pv;
    std::string err;
    CHECK(vocab_from_pack(vocab, types, 99, {98}, pv, err));
    return pv;
}

// `text` in load_chars' ids, the call tags as their own tokens
static std::vector<int32_t> char_ids(const std::string& text) {
    std::vector<int32_t> out;
    for (size_t i = 0; i < text.size();) {
        if (text.compare(i, 11, "<tool_call>") == 0) { out.push_back(96); i += 11; continue; }
        if (text.compare(i, 12, "</tool_call>") == 0) { out.push_back(97); i += 12; continue; }
        out.push_back(text[i] == '\n' ? 95 : (int32_t) text[i] - 32);
        ++i;
    }
    return out;
}

static int scan_text(Guard& g, const std::string& text) {
    const std::vector<int32_t> ids = char_ids(text);
    return g.scan(ids.data(), (int) ids.size(), 0);
}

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
    if (g_fail == 0) std::printf("grammar_guard_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
