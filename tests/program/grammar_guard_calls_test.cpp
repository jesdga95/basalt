// tests/program/grammar_guard_calls_test.cpp - grammar_guard_test cases: a form with call_start (Muse Glimmer), whose calls are
// held from their message's start whatever slip the opening tag would take, whose messages all begin with their recipient, and whose replies do not end on a thought. A framing token is never text there, while the
// same characters spelled out in ordinary tokens are (CPU only).
#include "grammar_guard_fixture.hpp"

#include <initializer_list>

namespace grammar_guard_test {
namespace {

using Text = std::vector<std::string>;   // a reply as its tokens' texts

const Text kPieces = {" to=",     "fact",  "ping", "user", "self",   "<|message|>", "<|eom|>", "<|start|>", "<|eot|>", "assistant", "<",
                      "atem",     ":",     "function", "_calls", ">", "\n",         "invoke",  " name",     "=\"",     "\">",       "parameter",
                      "text",     "</",    "|",    "message", "plan", "atempo",      " ",       "q",         "7",         " constrain=",
                      "json",     "\xC2\xA0", "\xC3\xA9", "to=", " <", ">\n\n", "></", "</atem:function_calls>", "<|end_of_text|>"};

int32_t id(const std::string& p) { return (int32_t) (std::find(kPieces.begin(), kPieces.end(), p) - kPieces.begin()); }

std::vector<int32_t> ids(const Text& t) {
    std::vector<int32_t> out;
    for (const std::string& p : t) out.push_back(id(p));
    return out;
}

Text cat(std::initializer_list<Text> parts) {
    Text out;
    for (const Text& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

// kPieces as a pack's tokenizer files: ids 5 to 8 are control tokens, 8 and the last token end the reply.
bool load_pieces(PackVocab& pv, std::string& err) {
    std::string vocab = "{", types = "[";
    for (size_t i = 0; i < kPieces.size(); ++i) {
        const bool control = i >= 5 && i <= 8;
        std::string key;
        for (char c : kPieces[i]) key += c == ' ' ? "\xC4\xA0" : c == '\n' ? "\xC4\x8A" : c == '"' ? "\\\"" : std::string(1, c);
        vocab += (i ? ", \"" : "\"") + key + "\": " + std::to_string(i);
        types += std::string(i ? ", " : "") + (control ? "3" : "1");
    }
    return vocab_from_pack(vocab + "}", types + "]", kPieces.size(), {8, id("<|end_of_text|>")}, pv, err);
}

const Text kOpen = {"<", "atem", ":", "function", "_calls", ">", "\n"}, kName = {"<", "atem", ":", "invoke", " name", "=\""},
           kParam = {"\">", "\n", "<", "atem", ":", "parameter", " name", "=\"", "text", "\">"},
           kDone = {"</", "atem", ":", "parameter", ">", "\n", "</", "atem", ":", "invoke", ">", "\n", "</", "atem", ":", "function", "_calls", ">"},
           kMsg = {"<|message|>"}, kFact = {" to=", "fact", "<|message|>"}, kUser = {" to=", "user", "<|message|>"},
           kNext = {"<|eom|>", "<|start|>", "assistant"}, kEnd = {"<|eot|>"},
           kQuoted = {"<", "|", "message", "|", ">"};   // the framing token's characters in ordinary tokens

}  // namespace

void guard_calls_cases() {
    const ToolForm saved = tool_form();
    ToolForm form = atem_form();
    set_tool_form(form);
    std::string err;
    PackVocab pv;
    CHECK(load_pieces(pv, err));
    CHECK(pv.header_end == 5 && pv.framing.size() == 3);
    const std::string req =
        R"({"kind":"tools","tools":[{"name":"fact","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}},)"
        R"({"name":"ping","parameters":{"type":"object","properties":{}}}],"tool_choice":"auto"})";
    const int64_t prompt[] = {7, 9};   // <|start|>assistant
    const auto guard = [&] {
        Guard g(pv);
        CHECK(g.begin(req, prompt, 2, err) && g.on());
        return g;
    };
    const auto refused = [&](const Text& t) {   // the first token the guard refuses, or -1
        Guard g = guard();
        const auto v = ids(t);
        return g.scan(v.data(), (int) v.size(), 0);
    };
    const Text call = cat({kOpen, kName, {"fact"}, kParam, {"plan"}, kDone});
    const Text value = cat({kFact, kOpen, kName, {"fact"}, kParam, {"plan"}});   // in a parameter's value

    // a message begins with its recipient: the reply's first one and every later one
    CHECK(refused(kMsg) == 0 && refused({"plan"}) == 0 && refused({"json"}) == 0);
    CHECK(refused(cat({kUser, {"plan"}, kNext, kMsg})) == 7);
    CHECK(refused(cat({kUser, {"plan"}, kNext, {"json"}})) == 7);        // a call's arguments without its header
    CHECK(refused({"assistant"}) == 0 && refused(cat({kUser, {"plan"}, kNext, {"assistant"}})) == 7);   // the role twice
    CHECK(refused(cat({kUser, {"plan", "<|eom|>", "<|start|>", "user"}})) == 6);                        // another role
    for (const char* t : {"\n", "to=", "\xC2\xA0", ">\n\n", "<|eom|>", "<|start|>"}) CHECK(refused({t}) == 0 && refused(cat({kUser, {"plan"}, kNext, {t}})) == 7);
    CHECK(refused({" ", " to="}) == 1 && refused(cat({{" ", "to=", "user"}, kMsg, {"plan"}, kEnd})) == -1);   // in any tokens, but only its own text
    CHECK(refused({" to=", "<|eom|>"}) == 1 && refused({" to=", "user", "<|start|>"}) == 2);                  // a header ends with its own end
    CHECK(refused(cat({kUser, {"plan"}, kMsg, {"plan"}, kNext, kUser, {"plan"}, kEnd})) == -1);
    {
        Guard g = guard();
        const auto v = ids(kMsg);
        CHECK(g.scan(v.data(), 1, 0) == 0);
        Draws d{{id(" to=")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id(" to="));
        CHECK(!d.allows(id("<|message|>")) && d.allows(id(" to=")) && d.allows(id(" ")) && !d.allows(id("to=")) && !d.allows(id("\n")) && !d.allows(id("plan")));
        CHECK(!d.allows(id("<|eom|>")) && !d.allows(id("<|start|>")));
        CHECK(!d.allows(id("assistant")) && !d.allows(id("<")) && !d.allows(id("<|eot|>")) && !d.allows(id("<|end_of_text|>")));
    }
    {
        Guard g = guard();   // the role itself is held as well
        const auto v = ids(cat({kUser, {"plan", "<|eom|>", "<|start|>", "plan"}}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == 6);
        Draws d{{id("assistant")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("assistant"));
        CHECK(!d.allows(id("plan")) && !d.allows(id("user")) && !d.allows(id(" to=")) && !d.allows(id("<|message|>")));
    }

    // the recipient is what the server's parser reads: the header's text after to=, without the blanks around it and up to a note
    const Text kNote = {" constrain=", "json"};
    for (const Text& nobody : {Text{" to="}, Text{" to=", " "}, Text{" to=", "\xC2\xA0", "\n"}, cat({{" to="}, kNote}), cat({{" to=", " "}, kNote})}) {
        CHECK(refused(cat({nobody, kMsg})) == (int) nobody.size());
        CHECK(refused(cat({kUser, {"plan"}, kNext, nobody, kMsg})) == (int) (nobody.size() + 7));
        CHECK(refused(cat({nobody, {" to=", "user"}, kMsg, {"plan"}, kEnd})) == -1);
        Guard g = guard();
        const auto v = ids(cat({nobody, kMsg}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == (int) nobody.size());
        Draws d{{id("fact")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("fact"));
        CHECK(!d.allows(id("<|message|>")) && d.allows(id("fact")) && d.allows(id("user")) && d.allows(id(" ")));
    }
    for (const Text& tool : {Text{" to=", "fact", " "}, Text{" to=", " ", "fact"}, Text{" to=", "fact", "\n", " "}, Text{" ", "to=", "fact"},
                             Text{" to=", "fact", "\xC2\xA0"}, cat({{" to=", "fact"}, kNote}), cat({{" to=", "fact", " "}, kNote})}) {
        CHECK(refused(cat({tool, kMsg, {"plan"}})) == (int) tool.size() + 1);
        CHECK(refused(cat({kUser, {"plan"}, kNext, tool, kMsg, {"plan"}})) == (int) tool.size() + 8);
        CHECK(refused(cat({tool, kMsg, call, kEnd})) == -1);
        Guard g = guard();
        const auto v = ids(cat({tool, kMsg, {"plan"}}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == (int) tool.size() + 1);
        Draws d{{id("plan"), id("<")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("<"));
        CHECK(!d.allows(id("plan")) && d.allows(id("<")));
    }
    CHECK(refused(cat({{" to=", "fact", "ping"}, kMsg, {"plan"}, kEnd})) == -1);   // no tool of the request: a text
    CHECK(refused(cat({{" to=", "user", " "}, kMsg, {"plan"}, kEnd})) == -1);
    // in the middle of a text a blank after the name makes it text there too, and so does a word before it
    CHECK(refused(cat({kUser, {"plan", " to=", "fact"}, kNote, kMsg, {"plan"}})) == 9);
    CHECK(refused(cat({kUser, {"plan", "\xC3\xA9", "to=", "fact"}, kMsg, {"plan"}})) == 8);
    CHECK(refused(cat({kUser, {"plan", " to=", "fact", " "}, kMsg, {"plan"}, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan", " to=", "fact"}, kNote, {" "}, kMsg, {"plan"}, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan", "to=", "fact"}, kMsg, {"plan"}, kEnd})) == -1);

    // whole calls: in the tool's message, in another one, after text, and a second one in a message of its own
    CHECK(refused(cat({kFact, call, kEnd})) == -1);
    CHECK(refused(cat({kUser, call, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"\n"}, call, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan"}, kMsg, call, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan"}, call, kEnd})) == -1);
    CHECK(refused(cat({kFact, call, kNext, kFact, call, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan"}, kFact, call, kEnd})) == -1);   // a header with no <|eom|><|start|> before it

    // a tag that breaks off: the framing token or the next word right after `<atem`
    CHECK(refused(cat({kUser, {"<", "atem"}, kMsg})) == 5);
    CHECK(refused(cat({kUser, {"<", "atem", "function"}})) == 5);
    CHECK(refused(cat({kUser, {"<", "atem", ":", "invoke"}})) == 6);     // the block's own tag comes first
    CHECK(refused(cat({kUser, {"plan", "<", "atem"}, kMsg})) == 6);      // in the middle of a text
    CHECK(refused(cat({kUser, {"<", "atempo"}})) == 4);

    // a message to a tool is that tool's call
    CHECK(refused(cat({kFact, {"plan"}})) == 3);
    CHECK(refused(cat({{" to=", "ping"}, kMsg, kEnd})) == 3);   // an empty message to a tool without parameters: its call is written
    CHECK(refused(cat({kFact, {"<", "atem", ":", "parameter"}})) == 6);
    CHECK(refused(cat({kFact, kOpen, kName, {"ping"}})) == (int) (kFact.size() + kOpen.size() + kName.size()));
    CHECK(refused(cat({kUser, kOpen, kName, {"ping"}})) == -1);

    // no framing token inside a value; its characters spelled out are text there, and so are other tags
    for (const char* t : {"<|message|>", "<|eom|>", "<|start|>", "<|eot|>"}) CHECK(refused(cat({value, {t}})) == (int) value.size());
    CHECK(refused(cat({value, kQuoted, {"<", "atem", ":", "invoke", ">"}, kDone, kEnd})) == -1);

    // a closing tag that would lose its colon in a value: only the tag as it should be goes on, or text that is no tag
    const int in_value = (int) value.size();
    CHECK(refused(cat({value, {"</", "atem", "parameter", ">"}})) == in_value + 2);
    CHECK(refused(cat({value, {"</", "atem", "invoke", ">"}})) == in_value + 2);
    CHECK(refused(cat({value, {"</", "atem", "function"}})) == in_value + 2);
    CHECK(refused(cat({value, {"</", "atem", "</", "atem", "parameter"}})) == in_value + 4);
    CHECK(refused(cat({value, {"</", "atem", " ", "q", "<", "atem", "parameter", ">", "</", "atem", ":", "invoke", ">"}, kDone, kEnd})) == -1);
    {
        Guard g = guard();
        const auto v = ids(cat({value, {"</", "atem", "parameter"}}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == in_value + 2);
        Draws d{{id("parameter"), id(":")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id(":"));
    }

    // text is free: an answer, a thought, quoted tags and headers
    CHECK(refused(cat({kUser, {"plan", " ", "<", "atem", " ", "q"}, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan", "<", "atem"}, kQuoted, {"plan"}, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan", " to=", "fact"}, kQuoted, {"plan"}, kEnd})) == -1);
    CHECK(refused(cat({{" to=", "self"}, kMsg, {"plan"}, kNext, kUser, {"plan"}, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan"}, kEnd})) == -1);

    // a reply does not end before it has said something: in its thinking, behind it, or in the next header
    const Text kSelf = {" to=", "self", "<|message|>", "plan"};
    for (const Text& end : {kEnd, Text{"<|end_of_text|>"}}) {
        CHECK(refused(end) == 0 && refused(cat({kSelf, end})) == 4);
        CHECK(refused(cat({kSelf, {"<|eom|>"}, end})) == 5 && refused(cat({kSelf, kNext, end})) == 7);
        CHECK(refused(cat({kSelf, kNext, {" to=", "user"}, end})) == 9);
        CHECK(refused(cat({kUser, {"plan"}, kNext, end})) == 7 && refused(cat({kUser, {"plan"}, kNext, {" to=", "fact"}, end})) == 9);   // an announced call
        CHECK(refused(cat({kSelf, kNext, kUser, end})) == -1 && refused(cat({kSelf, kNext, kUser, {"plan"}, kNext, kSelf, end})) == -1);
        CHECK(refused(cat({kSelf, kNext, kFact, call, end})) == -1);
    }
    {
        Guard g = guard();
        const auto v = ids(cat({kSelf, kEnd}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == 4);
        Draws d{{id("<|eom|>")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("<|eom|>"));
        CHECK(!d.allows(id("<|eot|>")) && !d.allows(id("<|end_of_text|>")) && d.allows(id("plan")));
    }
    // a reply that goes on: what its prompt holds of it counts, an earlier turn does not
    const auto goes_on = [&](const Text& before) {
        std::vector<int64_t> p;
        for (int32_t t : ids(cat({{"<|start|>", "assistant"}, before}))) p.push_back(t);
        Guard g(pv);
        CHECK(g.begin(req, p.data(), p.size(), err) && g.on());
        const auto v = ids(kEnd);
        return g.scan(v.data(), (int) v.size(), 0);
    };
    CHECK(goes_on(kSelf) == 0 && goes_on(cat({kSelf, kNext})) == 0 && goes_on(cat({kUser, {"plan"}, kEnd, {"<|start|>", "assistant"}})) == 0);
    CHECK(goes_on(cat({kSelf, kNext, {" to=", "user"}})) == 0);
    CHECK(goes_on(cat({kUser, {"plan"}})) == -1 && goes_on(cat({kUser, {"plan"}, kNext, kSelf})) == -1);
    // A recap is still thinking, both live and when the prompt resumes the reply.
    for (const Text& recap : {cat({kSelf, kUser}), cat({kSelf, {"\n", "assistant"}, kUser, {"plan"}, kUser}),
                              cat({kSelf, {"<|start|>", "assistant"}, kUser}), cat({kSelf, {"<|start|>", "user"}, kMsg})}) {
        CHECK(goes_on(recap) == 0 && refused(cat({recap, kEnd})) == (int) recap.size());
        CHECK(refused(cat({recap, kNext, kUser, kEnd})) == -1);
        CHECK(refused(cat({recap, kFact, call, kEnd})) == -1);
    }
    {
        const Text bare = cat({kSelf, {"<|eom|>"}, kUser});
        CHECK(goes_on(cat({bare, {"plan"}})) == -1 && refused(cat({bare, {"plan"}, kEnd})) == -1);
        CHECK(goes_on(cat({bare, {"plan"}, kNext, kSelf})) == -1);
    }
    for (const Text& not_yet : {cat({kSelf, {"<|eom|>"}, kSelf}), cat({kSelf, {" to=", "user", "<|eom|>"}}), cat({kSelf, {" to=", "user"}}),
                                cat({kSelf, {" to=", "user", "<|eom|>"}, kMsg, {"plan"}})})
        CHECK(goes_on(not_yet) == 0 && refused(cat({not_yet, kEnd})) == (int) not_yet.size());

    // A call inside the thinking stays text. After its close another tag can repeat until the thinking budget ends.
    form.trigger_pattern = "<\\|message\\|>\\n?(<atem:function_calls>)";
    set_tool_form(form);
    CHECK(refused(cat({kSelf, kUser, {"<", "atem", " ", "q"}, kNext, kUser, kEnd})) == -1);
    CHECK(refused(cat({kSelf, kUser, call, kNext, kUser, kEnd})) == -1);
    {
        const ReplyForm saved_reply = reply_form();
        ReplyForm reply;
        reply.answer_header = " to=user<|message|>";
        set_reply_form(reply);
        for (const char* json : {R"({"kind":"json_object"})", R"({"kind":"json_object","tools":[{"name":"fact","parameters":{"type":"object"}}]})"}) {
            Guard g(pv);
            CHECK(g.begin(json, prompt, 2, err) && g.on());
            const auto v = ids(cat({kSelf, kUser, {"plan"}, kNext, kUser, {"plan"}}));
            CHECK(g.scan(v.data(), (int) v.size(), 0) == (int) v.size() - 1);
        }
        // A roleless header can open a thought. A different role quoting the same recipient cannot.
        for (bool roleless : {false, true}) {
            const Text header = cat({{"<|start|>"}, roleless ? Text{} : Text{"user"}, kSelf});
            for (bool resume : {false, true}) {
                const auto before = ids(cat({{"<|start|>", "assistant"}, resume ? header : Text{}}));
                const std::vector<int64_t> prefix(before.begin(), before.end());
                Guard g(pv);
                CHECK(g.begin(R"({"kind":"json_object"})", prefix.data(), prefix.size(), err));
                const auto v = ids(cat({resume ? Text{} : header, kUser, {"plan"}}));
                CHECK(g.scan(v.data(), (int) v.size(), 0) == (roleless ? -1 : (int) v.size() - 1));
            }
        }
        set_reply_form(saved_reply);
    }
    // Resuming at an offered tool's header must still guard the opening tag.
    for (const Text& separator : {Text{}, Text{"<|eom|>"}}) {
        const auto before = ids(cat({{"<|start|>", "assistant"}, kSelf, separator, kFact}));
        const std::vector<int64_t> prefix(before.begin(), before.end());
        Guard g(pv);
        CHECK(g.begin(req, prefix.data(), prefix.size(), err));
        const auto v = ids({"<", "atempo"});
        CHECK(g.scan(v.data(), (int) v.size(), 0) == 1);
    }
    {
        Guard g(pv);
        const auto before = ids(cat({{"<|start|>", "assistant"}, kUser, kNext, kSelf, {"<|start|>", "user"}}));
        const std::vector<int64_t> resumed(before.begin(), before.end());
        CHECK(g.begin(req, resumed.data(), resumed.size(), err));
        const auto v = ids(cat({kMsg, {"plan"}, kUser, call, {"</"}}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == (int) v.size() - 1);
    }
    {
        Guard g(pv);
        CHECK(g.begin(R"({"kind":"tools","tools":[{"name":"user","parameters":{"type":"object"}}]})", prompt, 2, err));
        const auto v = ids(cat({kSelf, kUser, {"plan"}, kNext, kUser, {"plan"}, kEnd}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == -1);
    }
    const Text thought = {" to=", "self", "<|message|>", "plan"}, draft = cat({thought, call});
    const int drafted = (int) draft.size();
    CHECK(refused(cat({draft, {"</", "atem", ":", "invoke", ">"}})) == drafted);
    CHECK(refused(cat({draft, {"<", "atem", ":", "invoke"}})) == drafted);
    CHECK(refused(cat({draft, {" <", "q"}})) == drafted);
    CHECK(refused(cat({thought, kMsg, {"plan"}, call, {"</"}})) == drafted + 2);
    CHECK(refused(cat({draft, Text(512, " "), {"<"}})) == drafted + 512);
    const Text closing(draft.begin(), draft.end() - 1);
    CHECK(refused(cat({closing, {">\n\n", "</"}})) == drafted);
    CHECK(refused(cat({thought, {"</atem:function_calls>", "<", "q"}, kNext, kUser, kEnd})) == -1);
    CHECK(refused(cat({draft, {"\n", "plan", "</"}, kNext, kUser, kEnd})) == -1);
    CHECK(refused(cat({draft, kEnd})) == drafted && refused(cat({draft, {"<|end_of_text|>"}})) == drafted);
    CHECK(refused(cat({draft, kNext, kFact, call, kEnd})) == -1);
    CHECK(refused(cat({draft, kNext, kFact, {"plan"}})) == drafted + (int) (kNext.size() + kFact.size()));
    CHECK(refused(cat({draft, kNext, kUser, {"plan"}, call, {"\n", "</", "atem", ":", "invoke", ">"}, kEnd})) == -1);
    {
        Guard g = guard();
        const auto v = ids(cat({thought, kOpen, kName, {"fact"}, kParam, Text(600, "q"), kDone}));
        CHECK(g.scan(v.data(), (int) v.size() - 1, 0) == -1);
        const int32_t joined = id("></");
        CHECK(g.scan(&joined, 1, 0) == 0);
        Draws close{{id(">")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, close.draw(), close.read(), tok) == Redraw::drawn && tok == id(">"));
        CHECK(!close.allows(joined) && close.allows(id(">")));
        const auto next = ids({"\n", " ", "</"});
        CHECK(g.scan(next.data(), (int) next.size(), 0) == 2);
        Draws d{{id("plan")}, {}, {}};
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("plan"));
        CHECK(!d.allows(id("<")) && !d.allows(id("</")) && !d.allows(id(" <")) && !d.allows(id("</atem:function_calls>")));
        CHECK(d.allows(5) && d.allows(6) && d.allows(7) && !d.allows(8) && !d.allows(id("<|end_of_text|>")));
        CHECK(d.allows(id("\n")) && d.allows(id("plan")) && d.allows(id("></")));
    }
    form.trigger_pattern.clear();
    set_tool_form(form);

    // the draw after a refused framing token takes the tag's next characters; in a text only that token is ruled out
    for (const Text& lead : {cat({kUser, {"<", "atem"}}), cat({kUser, {"plan", "<", "atem"}})}) {
        Guard g = guard();
        const auto v = ids(cat({lead, kMsg}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == (int) v.size() - 1);
        Draws d{{id(":")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id(":"));
        CHECK(!d.allows(id("<|message|>")) && d.allows(id(":")) && d.allows(id("plan")) == (lead.size() == 6));
        const auto rest = ids({"function", "_calls", ">", "\n"});
        CHECK(g.scan(rest.data(), (int) rest.size(), 0) == -1);
    }
    {   // a message's first characters: only the token that would leave the tag is ruled out
        Guard g = guard();
        const auto v = ids({" to=", "user", "<|message|>", "<", "atempo"});
        CHECK(g.scan(v.data(), 5, 0) == 4);
        Draws d{{id("plan")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("plan"));
        CHECK(!d.allows(id("atempo")) && d.allows(id("atem")) && d.allows(id("plan")) && d.allows(id("<|message|>")));
    }
    {   // a value: the framing tokens are ruled out, its closing tag and any text are not
        Guard g = guard();
        const auto v = ids(cat({value, {"<|eom|>"}}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == (int) v.size() - 1);
        Draws d{{id("</")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("</"));
        CHECK(!d.allows(5) && !d.allows(6) && !d.allows(7) && !d.allows(8) && d.allows(id("</")) && d.allows(id("q")));
    }
    {   // the opening of an addressed call is the grammar's own: its tokens are proposed as drafts
        Guard g = guard();
        const auto v = ids(kFact);
        CHECK(g.scan(v.data(), (int) v.size(), 0) == -1);
        int32_t out[32];
        const auto want = ids(cat({kOpen, kName, {"fact"}, kParam}));
        const int n = g.propose_drafts(32, out);
        CHECK(n == (int) want.size() && std::equal(want.begin(), want.end(), out));
    }

    form.call_start.clear();   // a form without it: held from the whole trigger on
    set_tool_form(form);
    CHECK(refused(cat({kMsg, {"<", "atem"}, kMsg, call, kEnd})) == -1);
    CHECK(refused(cat({kFact, {"plan"}})) == -1);
    CHECK(refused(cat({value, {"<|eom|>"}})) == -1);
    set_tool_form(saved);
}

}  // namespace grammar_guard_test
