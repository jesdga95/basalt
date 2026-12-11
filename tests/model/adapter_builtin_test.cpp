// tests/model/adapter_builtin_test.cpp - the program's own registration: every adapter the build holds, once each, DeepSeek's
// load error and shipped profiles, and the flags each model reports as lossy. Linking the models needs the CUDA runtime,
// so this runs where that is installed; no GPU work. ctest passes the repo's data/profiles as the first argument.
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/shipped_profiles.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/schema.hpp"
#include "basalt/program/grammar/tool_form.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

int main(int argc, char** argv) {
    using namespace basalt;
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        if (!ok) ++failures;
    };
    models::register_builtin_models();
    models::register_builtin_models();
    // BASALT_MODELS decides which adapters exist: each built model is registered once, each left out is refused by name
    size_t built = 0;
    const auto expect = [&](const char* arch, bool is_built) {
        built += is_built ? 1 : 0;
        check((model::find_adapter(arch) != nullptr) == is_built, is_built ? "a built model is registered" : "a model left out is not registered");
        if (!is_built) {
            const std::string why = model::unavailable_architecture(arch);
            check(why.find("left out") != std::string::npos && why.find("BASALT_MODELS=") != std::string::npos &&
                      why.find(std::string("-DBASALT_MODELS=\"")) != std::string::npos && why.find(arch) != std::string::npos,
                  "a model left out is refused with the option that adds it");
        }
    };
#ifdef BASALT_MODEL_QWEN4EXP
    expect("qwen4exp", true);
#else
    expect("qwen4exp", false);
#endif
#ifdef BASALT_MODEL_DEEPSEEK41
    expect("deepseek41", true);
#else
    expect("deepseek41", false);
#endif
#ifdef BASALT_MODEL_QWEN35
    expect("qwen35", true);
#else
    expect("qwen35", false);
#endif
#ifdef BASALT_MODEL_QWEN35MOE
    expect("qwen35moe", true);
#else
    expect("qwen35moe", false);
#endif
#ifdef BASALT_MODEL_HY4FLASH
    expect("hy4flash", true);
    // and under the architecture its test pack (made from the AngelSlim GGUF) carries
    check(model::find_adapter("hy_v4_flash") != nullptr, "hy4flash also answers to hy_v4_flash");
    ++built;
#else
    expect("hy4flash", false);
#endif
#ifdef BASALT_MODEL_INKLING2
    expect("inkling2", true);
#else
    expect("inkling2", false);
#endif
#ifdef BASALT_MODEL_ERNIE55
    expect("ernie55", true);
#else
    expect("ernie55", false);
#endif
#ifdef BASALT_MODEL_GEMMA4
    expect("gemma4", true);
#else
    expect("gemma4", false);
#endif
#ifdef BASALT_MODEL_GLM5NEXT
    expect("glm5next", true);
    // and under the architecture a pack converted from the release's GGUF keeps in its gguf_kv
    check(model::find_adapter("glm5-next") != nullptr, "glm5next also answers to glm5-next");
    ++built;
#else
    expect("glm5next", false);
#endif
    check(model::adapter_names().size() == built, "registering twice keeps one adapter per name");
    if (const model::ModelAdapter* ds = model::find_adapter("deepseek41")) {
        model::Started started;
        check(ds->start({}, started).status == model::Status::Error, "deepseek41 start without a path is an error");
        const auto o = ds->make_options();
        check(!ds->finish_flags(*o) && o->lossy.empty(), "deepseek41 with no flag is not lossy");
        // the drafter's ranking ranks its own 3 x 128 experts: one file for every pack, one with experts removed too
        const std::string ranking = "deepseek41-dspark-3x128.prof";
        check(ds->shipped_profiles("deepseek41-40x384") == std::vector<std::string>{"deepseek41-40x384.prof", ranking},
              "deepseek41 40 x 384 ships its routing order and the drafter's ranking");
        check(ds->shipped_profiles("deepseek41-40x192") == std::vector<std::string>{ranking},
              "deepseek41 with experts removed reads the same drafter ranking");
        if (argc < 2) {
            check(false, "deepseek41: the data/profiles folder is given");
        } else {
            const std::string path = std::string(argv[1]) + "/" + ranking;
            uint64_t bytes = 0;
            std::vector<std::pair<int32_t, int32_t>> pairs;
            int64_t slots = 0;
            std::string err;
            check(core::missing_shipped_profile(argv[1], ds->shipped_profiles("deepseek41-40x384")).empty(),
                  "deepseek41: every profile it ships is in data/profiles");
            check(platform::file_size(path, bytes) &&
                      core::read_expert_profile(core::FileRange{path, 0, bytes}, 3, 128, pairs, slots, err) && pairs.size() == 3 * 128,
                  "deepseek41: the drafter's ranking reads at its 3 stages x 128 experts");
        }
    }
    // the flags as the command line gives them, through the model's own parser and finish_flags
    const auto lossy_of = [](const model::ModelAdapter& a, std::vector<std::string> words) {
        const auto o = a.make_options();
        words.insert(words.begin(), "basalt");
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        for (int i = 1; i < (int) argv.size(); ++i) {
            int code = 0;
            model::FlagArgs args((int) argv.size(), argv.data(), i);
            if (!a.parse_flag(argv[i], args, *o, code) || code != 0) return std::vector<program::CommonOptions::LossyFlag>{{"?", argv[i]}};
        }
        (void) a.finish_flags(*o);
        return o->lossy;
    };
    if (const model::ModelAdapter* q = model::find_adapter("qwen4exp")) {
        check(lossy_of(*q, {}).empty(), "qwen4exp with no flag is not lossy");
        const auto one = lossy_of(*q, {"--route-tail-skip", "7"});
        check(one.size() == 1 && one[0].flag == "--route-tail-skip" &&
                  one[0].effect == "--route-tail-skip 7 drops low-ranked missed experts",
              "qwen4exp --route-tail-skip 7 is lossy, with its warning");
        const auto all = lossy_of(*q, {"--relaxed-drafting", "--route-prior", "1.5", "--route-tail-skip"});
        check(all.size() == 3 && all[0].flag == "--relaxed-drafting" && all[1].effect == "--route-prior 1.5 changes expert routing" &&
                  all[2].effect == "--route-tail-skip 9 drops low-ranked missed experts",
              "qwen4exp: every lossy flag, bare ones at their defaults, in the warning order");
        const auto cp_bare = lossy_of(*q, {"--route-coprune"});
        check(cp_bare.size() == 1 && cp_bare[0].flag == "--route-coprune" &&
                  cp_bare[0].effect == "--route-coprune 4:0.16:2 prunes low-utility window experts",
              "qwen4exp bare --route-coprune defaults to safe (4:0.16:2) and is lossy");
        const auto cp_bal = lossy_of(*q, {"--route-coprune", "balanced"});
        check(cp_bal.size() == 1 && cp_bal[0].effect == "--route-coprune 3:0.19:1 prunes low-utility window experts",
              "qwen4exp --route-coprune balanced preset");
        const auto cp_custom = lossy_of(*q, {"--route-coprune", "3:0.2:1", "--resident-experts"});
        check(cp_custom.size() == 1 && cp_custom[0].effect == "--route-coprune 3:0.2:1 prunes low-utility window experts",
              "qwen4exp --route-coprune custom K:W:P");
        const auto cp_next = lossy_of(*q, {"--route-coprune", "--resident-experts"});
        check(cp_next.size() == 1 && cp_next[0].effect == "--route-coprune 4:0.16:2 prunes low-utility window experts",
              "qwen4exp bare --route-coprune does not swallow the following flag");
        for (const char* bad_spec : {"10:0.16", "0:0.16", "4:0", "4:1.5", "4:0.16:99", "4"}) {
            const auto o = q->make_options();
            std::vector<std::string> words = {"basalt", "--route-coprune", bad_spec};
            std::vector<char*> argv;
            for (auto& w : words) argv.push_back(w.data());
            int i = 1, code = 0;
            model::FlagArgs args((int) argv.size(), argv.data(), i);
            check(q->parse_flag(argv[1], args, *o, code) && code == 2, "qwen4exp --route-coprune rejects invalid spec");
        }
    }
    // the routing flags of every mixture-of-experts model: the bare prior is the model's own; the tail skip needs the pack's
    // experts per token, so without a pack it is refused
    for (const auto& [arch, bare] : {std::pair<const char*, const char*>{"deepseek41", "0.1"}, {"hy4flash", "0.01"}}) {
        const model::ModelAdapter* m = model::find_adapter(arch);
        if (m == nullptr) continue;
        const auto p = lossy_of(*m, {"--route-prior"});
        check(p.size() == 1 && p[0].effect == std::string("--route-prior ") + bare + " changes expert routing", "the bare --route-prior is the model's");
        const auto o = m->make_options();
        std::vector<std::string> words = {"basalt", "--route-tail-skip", "3"};
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        int i = 1, code = 0;
        model::FlagArgs args((int) argv.size(), argv.data(), i);
        check(m->parse_flag(argv[1], args, *o, code) && code == 0 && o->route.tail_skip == 3, "--route-tail-skip 3 is taken");
        check(m->finish_flags(*o).value_or(0) == 2, "--route-tail-skip without the pack's experts per token is refused");
    }
    if (const model::ModelAdapter* d = model::find_adapter("qwen35")) {
        const auto o = d->make_options();
        std::vector<std::string> words = {"basalt", "--route-prior"};
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        int i = 1, code = 0;
        model::FlagArgs args((int) argv.size(), argv.data(), i);
        check(!d->parse_flag(argv[1], args, *o, code), "a dense model does not take the routing flags");
        std::vector<std::string> cp_words = {"basalt", "--route-coprune"};
        std::vector<char*> cp_argv;
        for (auto& w : cp_words) cp_argv.push_back(w.data());
        i = 1; code = 0;
        model::FlagArgs cp_args((int) cp_argv.size(), cp_argv.data(), i);
        check(!d->parse_flag(cp_argv[1], cp_args, *o, code), "a dense model does not take --route-coprune");
    }
    if (const model::ModelAdapter* e = model::find_adapter("ernie55")) {
        const auto tf = e->tool_form();
        check(tf.call_open == "<ernie:tool_call>\n" && tf.call_close == "\n</ernie:tool_call>" &&
                  tf.fn_open == "<invoke name=\"" && tf.fn_mid == "\">" && tf.fn_close == "</invoke>" &&
                  tf.param_open == "<parameter name=\"" && tf.param_mid_text == "\">" &&
                  tf.param_mid_value == "\">" && tf.param_close == "</parameter>" &&
                  tf.text_end == "</parameter>" && tf.calls_share_block && tf.trigger == "<ernie:tool_call>",
              "ernie55 tool_form matches compact <invoke><parameter> wire format");
        const auto rf = e->reply_form();
        check(rf.think_open == "<ernie:think>" && rf.think_close == "</ernie:think>" &&
                  rf.header.empty() && rf.answer_open.empty(),
              "ernie55 reply_form uses <ernie:think> / </ernie:think>");
    }
    if (const model::ModelAdapter* k = model::find_adapter("inkling2")) {
        namespace gr = program::grammar;
        const gr::ToolForm saved = gr::tool_form();
        gr::set_tool_form(k->tool_form());
        std::string err;
        const auto g = gr::Grammar::parse(gr::tool_call_gbnf(
            R"([{"name":"search","parameters":{"type":"object","properties":{"query":{"type":"string"},"num_results":{"type":"integer"}},"required":["query"]}}])",
            gr::ToolGrammarOptions{}, err), err);
        bool takes = false;
        if (g) {
            gr::GrammarState s(g);
            takes = s.accept("<|message_model|>search<|content_invoke_tool_json|>{\"name\":\"search\",\"args\":"
                             "{\"num_results\":3,\"query\":\"x\"}}<|end_message|>") && s.accepting();
        }
        check(takes, "inkling2: a call with its argument keys sorted, as the template writes them, passes the tool grammar");
        gr::set_tool_form(saved);
    }
    return failures ? 1 : 0;
}
