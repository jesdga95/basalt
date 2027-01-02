// tests/program/grammar_guard_fixture.hpp - what the split grammar_guard_test translation units share.
#pragma once

#include "tool_form_fixture.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/qwen_forms.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace grammar_guard_test {
using namespace basalt::program::grammar;

inline int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

// ids: 0 { 1 } 2 "a" 3 : 4 1 5 True 6 <think> 7 </think> 8 <|im_end|> 9 " x" 10 "\n" 11 <tool_call> 12 hello
inline const char* kVocab =
    "{\"{\": 0, \"}\": 1, \"\\\"a\\\"\": 2, \":\": 3, \"1\": 4, \"True\": 5, \"<think>\": 6, \"</think>\": 7, "
    "\"<|im_end|>\": 8, \"\xC4\xA0x\": 9, \"\xC4\x8A\": 10, \"<tool_call>\": 11, \"hello\": 12}";
inline const char* kTypes = "[1, 1, 1, 1, 1, 1, 4, 4, 3, 1, 1, 4, 1]";
inline const char* kTools =
    R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
    R"("properties":{"flag":{"type":"boolean"}},"required":["flag"]}}}],"tool_choice":"auto"})";

// a reply of blocks: ids 0 { 1 } 2 "a" 3 : 4 1 5 <|message_model|> 6 <|content_thinking|>
// 7 <|content_text|> 8 <|end_message|> 9 <|content_model_end_sampling|> 10 hello 11 <think>
inline const char* kBlockVocab =
    "{\"{\": 0, \"}\": 1, \"\\\"a\\\"\": 2, \":\": 3, \"1\": 4, \"<|message_model|>\": 5, \"<|content_thinking|>\": 6, "
    "\"<|content_text|>\": 7, \"<|end_message|>\": 8, \"<|content_model_end_sampling|>\": 9, \"hello\": 10, \"<think>\": 11}";
inline const char* kBlockTypes = "[1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 1, 4]";

inline PackVocab load_blocks() {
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

inline PackVocab load() {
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
inline PackVocab load_chars() {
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
inline std::vector<int32_t> char_ids(const std::string& text) {
    std::vector<int32_t> out;
    for (size_t i = 0; i < text.size();) {
        if (text.compare(i, 11, "<tool_call>") == 0) { out.push_back(96); i += 11; continue; }
        if (text.compare(i, 12, "</tool_call>") == 0) { out.push_back(97); i += 12; continue; }
        out.push_back(text[i] == '\n' ? 95 : (int32_t) text[i] - 32);
        ++i;
    }
    return out;
}

inline int scan_text(Guard& g, const std::string& text) {
    const std::vector<int32_t> ids = char_ids(text);
    return g.scan(ids.data(), (int) ids.size(), 0);
}

// Muse Glimmer's form of a call, as its adapter sets it
inline ToolForm atem_form() {
    ToolForm f;
    f.call_open = "<atem:function_calls>\n";
    f.call_close = "</atem:function_calls>";
    f.fn_open = "<atem:invoke name=\"";
    f.fn_mid = "\">\n";
    f.fn_close = "</atem:invoke>\n";
    f.param_open = "<atem:parameter name=\"";
    f.param_mid_text = f.param_mid_value = "\">";
    f.param_close = "</atem:parameter>\n";
    f.text_end = "</atem:parameter>";
    f.text_never = {"</atemp", "</atemi", "</atemf"};
    f.trigger = "<atem:function_calls>";
    f.call_head = " to=";
    f.call_join = "<|eom|><|start|>assistant to=";
    f.call_join_end = "<|message|>";
    f.call_start = "<atem";
    f.call_note = " constrain=";
    f.think_to = "self";
    f.text_recipients = {"user", "commentary"};
    return f;
}

void guard_forms_cases(const std::string& jo, std::string& err);
void guard_drafts_cases(const PackVocab& pv, const std::string& jo, std::string& err);
void guard_calls_cases();
void guard_replies_cases();
void guard_keys_cases(std::string& err);
}  // namespace grammar_guard_test
