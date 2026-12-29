// tests/program/decode_stage_test.cpp - the stage a stall report names while a lone request runs (CPU only): the prompt
// while it is read, then each decode window by its position.
#include "session_runtime.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

/// Notes the stage at each call, where a stuck engine would wait.
struct FakeSession final : basalt::model::ModelSession {
    std::vector<std::string> stages;
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override {
        stages.push_back(stage_text());
        return {};
    }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest& req) override {
        stages.push_back(stage_text());
        if (req.next_token) *req.next_token = 7;
        return {};
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() { d.n_vocab = 64; }
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

}  // namespace

int main() {
    basalt::program::CommonOptions opts;
    opts.max_context = 256;
    opts.prompt_cache = 0;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    started.model = std::make_unique<FakeModel>();
    auto session = std::make_unique<FakeSession>();
    const std::vector<std::string>& stages = session->stages;
    started.sessions.push_back(std::move(session));
    SessionRuntime rt(opts, model_file, err, started);
    rt.policy.emplace(1, 0.03, false, false);
    rt.conversations.emplace(0, 0);      // off, as init_before_input() makes it: a restore limits its reuse either way
    rt.solo_slot = rt.admit_slot = -1;   // as dispatch() leaves them for a request in no slot
    rt.line = "GEN 3 1,2,3,4";
    const Flow flow = SessionRequest(rt).execute();

    // the first window reads the prompt's last token
    const std::vector<std::string> want = {"reading the prompt, from token 0", "decode window at position 3",
                                           "decode window at position 4", "decode window at position 5"};
    if (flow != Flow::next || stages != want) {
        std::printf("FAIL: the stages were\n");
        for (const std::string& s : stages) std::printf("  %s\n", s.c_str());
        return 1;
    }
    std::printf("decode_stage_test: ok\n");
    return 0;
}
