// src/models/xing41/adapter_test.cpp - CPU tests for Xing4.1-Flash ModelAdapter and tool-call grammar.
#include "models/xing41/adapter.hpp"
#include "models/xing41/meta.hpp"

#include "basalt/program/glm_forms.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/grammar/tool_form.hpp"

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>

using namespace basalt;
using namespace basalt::models;
using namespace basalt::program;

namespace {

int g_fail = 0;
void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

const char* kVocab = R"({
  "<tool_call>": 0, "get_weather": 1, "<param_key>": 2, "city": 3, "</param_key>": 4,
  "<param_value>": 5, "Paris": 6, "</param_value>": 7, "</tool_call>": 8, " ": 9,
  "write_file": 10, "path": 11, "a.md": 12, "content": 13, "Hello": 14, "ping": 15
})";
const char* kTypes = "[4, 1, 4, 1, 4, 4, 1, 4, 4, 1, 1, 1, 1, 1, 1, 1]";
const char* kTools =
    R"({"kind":"tools","tools":[{"type":"function","function":{"name":"get_weather","parameters":{)"
    R"("type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},)"
    R"({"type":"function","function":{"name":"write_file","parameters":{"type":"object",)"
    R"("properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}},)"
    R"({"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}]})";

void test_grammar(const model::ModelAdapter& a) {
    grammar::set_tool_form(a.tool_form());
    grammar::PackVocab pv;
    std::string err;
    if (!grammar::vocab_from_pack(kVocab, kTypes, 16, {}, pv, err)) {
        std::printf("FAIL: vocab_from_pack: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    grammar::Guard g(pv);
    auto check_call = [&](std::initializer_list<int32_t> call, int first_bad, const char* what) {
        std::string e;
        if (!g.begin(kTools, nullptr, 0, e)) {
            std::printf("FAIL: guard.begin: %s\n", e.c_str());
            ++g_fail;
            return;
        }
        check(g.on(), "tool grammar active");
        check(g.scan(call.begin(), static_cast<int>(call.size()), 0) == first_bad, what);
    };
    check_call({0, 1, 2, 3, 4, 5, 6, 7, 8}, -1, "single param call passes");
    check_call({0, 1, 2, 3, 5, 6, 7, 8}, 4, "missing </param_key> refused");
    check_call({0, 10, 2, 11, 4, 5, 12, 7, 2, 13, 4, 5, 14, 7, 8}, -1, "two params in order pass");
    check_call({0, 10, 2, 13, 4, 5, 14, 7, 2, 11, 4, 5, 12, 7, 8}, -1, "two params reversed pass");
    check_call({0, 10, 2, 11, 4, 5, 12, 7, 13, 4, 5, 14, 7, 8}, 8, "bare second param key refused");
    check_call({0, 15, 8}, -1, "zero-arg call closes directly after name");
}

}  // namespace

int main() {
    std::unique_ptr<model::ModelAdapter> a = xing41::make_adapter();
    check(a != nullptr, "make_adapter returns non-null");
    if (!a) return 1;
    check(std::strcmp(a->arch(), "xing41") == 0, "arch is xing41");
    check(a->max_slots() == 8, "multi-slot supports up to 8 concurrent slots");
    check(a->kv_resident_host() && a->kv_resident_auto(), "supports --kv-resident host and auto");
    check(a->pretokenizer().split == &program::tokenizer::pretok_glm4, "uses pretok_glm4");
    check(std::strcmp(a->pretokenizer().name, "xing41") == 0, "pretokenizer name is xing41");
    check(!a->pretokenizer().ignore_merges, "ignore_merges is false matching Xing4.1-Flash tokenizer.json");
    const model::TokenNames tn = a->token_names();
    check(tn.eos.size() == 3 && tn.eos[0] == "<_end>" && tn.eos[1] == "<_user>" && tn.eos[2] == "<_observation>",
          "eos tokens match Xing4.1-Flash");
    check(tn.turn == "<_bot>" && tn.reply_role.empty(), "turn token is <_bot>");
    const auto rf = a->reply_form();
    check(rf.think_open == "<think>" && rf.think_close == "</think>", "reply_form uses <think>/<\\/think>");
    const auto gm = a->gpu_modes();
    check(gm.peer == 6 && gm.split == 2 && gm.tensor == 0 && gm.peer_ada, "gpu_modes: up to 6 peer or 2 split");
    const auto sp = a->shipped_profiles("xing41-45x256");
    check(sp.size() == 1 && sp[0] == "xing41-45x256.prof", "shipped_profiles names xing41-45x256.prof");
    check(a->shipped_profiles("xing41-6x16").empty(), "synthetic tiny pack requires no shipped profile");

    test_grammar(*a);

    if (g_fail) {
        std::printf("xing41_adapter_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("xing41_adapter_test: ok\n");
    return 0;
}
