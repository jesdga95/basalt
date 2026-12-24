// tests/program/grammar_guard_replies_test.cpp - grammar_guard_test cases: whole Muse Glimmer replies that the server's parser
// reads as well (tests/data/museglimmer/replies.json, serve/tests/test_museglimmer_dialect.py): split headers, quoted tags and
// calls that are cut. The file says how each ends on both sides (CPU only).
#include "grammar_guard_fixture.hpp"

#include "schema_internal.hpp"

#include <fstream>
#include <sstream>

namespace grammar_guard_test {
namespace {

using Pieces = std::vector<std::string>;

std::string text_at(const JsonValue& v, const char* key) {
    const JsonValue* m = v.get(key);
    return m != nullptr ? m->s : std::string();
}

// A reply's tokens: the texts between the dots, with {call} and the like from the file's own entries.
Pieces pieces_of(std::string reply, const JsonValue& file) {
    for (const char* part : {"call", "nosuch", "opened"}) {
        const std::string key = std::string("{") + part + "}";
        if (const size_t at = reply.find(key); at != std::string::npos) reply.replace(at, key.size(), text_at(file, part));
    }
    return split(reply, "\xC2\xB7");
}

struct Replies {
    Pieces vocab = {"<|message|>", "<|eom|>", "<|start|>", "<|eot|>", "assistant", "q"};   // four control tokens, the last one ends the reply
    PackVocab pv;

    int32_t id(const std::string& p) {
        const auto at = std::find(vocab.begin(), vocab.end(), p);
        if (at == vocab.end()) return vocab.push_back(p), (int32_t) vocab.size() - 1;
        return (int32_t) (at - vocab.begin());
    }
    std::vector<int32_t> ids(const Pieces& pieces) {
        std::vector<int32_t> out;
        for (const std::string& p : pieces) out.push_back(id(p));
        return out;
    }
    bool load(std::string& err) {   // once every reply's pieces are known
        std::string words = "{", types = "[";
        for (size_t i = 0; i < vocab.size(); ++i) {
            std::string key;
            for (char c : vocab[i]) key += c == ' ' ? "\xC4\xA0" : c == '\n' ? "\xC4\x8A" : c == '"' ? "\\\"" : std::string(1, c);
            words += (i ? ", \"" : "\"") + key + "\": " + std::to_string(i);
            types += std::string(i ? ", " : "") + (i < 4 ? "3" : "1");
        }
        return vocab_from_pack(words + "}", types + "]", vocab.size(), {3}, pv, err);
    }
};

// How the guard sees a reply: "refused at N", its token N; "call", a tool call holds its end (no other text goes there); "text".
std::string ending(Replies& r, const std::vector<int32_t>& reply) {
    static const std::string kRequest =
        R"({"kind":"tools","tools":[{"name":"fact","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}},)"
        R"({"name":"ping","parameters":{"type":"object","properties":{}}}],"tool_choice":"auto"})";
    const int64_t prompt[] = {2, 4};   // <|start|>assistant
    const auto refused = [&](const std::vector<int32_t>& t) {
        Guard g(r.pv);
        std::string err;
        CHECK(g.begin(kRequest, prompt, 2, err) && g.on());
        return g.scan(t.data(), (int) t.size(), 0);
    };
    if (const int at = refused(reply); at >= 0) return "refused at " + std::to_string(at);
    std::vector<int32_t> more = reply;
    if (more.back() == 3) more.pop_back();
    more.insert(more.end(), {r.id("q"), 0});   // a word, and a token that only a text may hold after it
    return refused(more) >= 0 ? "call" : "text";
}

}  // namespace

void guard_replies_cases() {
    std::ifstream in(std::string(BASALT_TEST_DATA) + "/museglimmer/replies.json", std::ios::binary);
    std::stringstream content;
    content << in.rdbuf();
    std::string err;
    JsonValue file;
    CHECK(JsonReader::parse(content.str(), file, err));
    const JsonValue* list = file.get("replies");
    CHECK(list != nullptr && !list->items.empty());
    if (list == nullptr) return;

    const ToolForm saved = tool_form();
    Replies r;
    std::vector<std::vector<int32_t>> replies;
    for (const JsonValue& c : list->items) replies.push_back(r.ids(pieces_of(text_at(c, "reply"), file)));
    for (const bool anchored : {false, true}) {
        ToolForm form = atem_form();
        if (anchored) form.trigger_pattern = "<\\|message\\|>\\n?(<atem:function_calls>)";   // a tag that opens its message
        set_tool_form(form);
        CHECK(r.load(err));
        for (size_t i = 0; i < replies.size(); ++i) {
            const JsonValue& c = list->items[i];
            const std::string got = ending(r, replies[i]);
            const std::string want = text_at(c, !anchored && c.contains("guard_word") ? "guard_word" : "guard");
            if (got != want) std::printf("%s, %s: %s, not %s\n", text_at(c, "name").c_str(), anchored ? "anchored" : "by its word", got.c_str(), want.c_str());
            CHECK(got == want);
        }
    }
    set_tool_form(saved);
}

}  // namespace grammar_guard_test
