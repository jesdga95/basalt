// tests/program/partial_owner_test.cpp - a prompt read that gave way (BYIELD) and the request it waits for (CPU only):
// the KV pool does not offer the slot while that request holds its prompt, under its own handle or a new one after a
// wait for room, and a PFREE of another prompt or of none leaves it waiting. Once the server frees the request's
// prompt (the client left), the part read is an idle conversation the pool and the idle expiry may take, even when
// newer prompts had pushed that prompt out.
#include "session_runtime.hpp"

#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct FakeSession final : basalt::model::ModelSession {
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

const std::vector<int32_t> kPrompt = {1, 2, 3, 4, 5, 6, 7, 8};
const std::vector<int32_t> kRead = {1, 2, 3, 4};

/// Slot 0: a read that gave way for a request that named no held prompt (raw ids). Slot 1: the read of the request
/// holding `owner`, which gave way two seconds ago. Slot 2: an idle conversation.
struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    std::unique_ptr<SessionRuntime> rt;
    uint64_t owner = 0;

    Harness() {
        opts.conversation_idle_seconds = 1;
        started.model = std::make_unique<FakeModel>();
        started.sessions.push_back(std::make_unique<FakeSession>());
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->bs.resize(3);
        owner = rt->hold_prompt({kPrompt, false});
        Runtime::BSlot& raw = rt->bs[0];
        raw.cached = raw.partial = raw.partial_from0 = true;
        raw.ids = {5, 6};
        raw.partial_prompt = {5, 6, 7, 8};
        raw.idle_busy = 0.5;
        raw.idle_wall = Clock::now() - std::chrono::seconds(2);
        Runtime::BSlot& sl = rt->bs[1];
        sl.cached = sl.partial = sl.partial_from0 = true;
        sl.ids = kRead;
        sl.partial_prompt = kPrompt;
        sl.partial_owner = owner;
        sl.idle_busy = 1.0;
        sl.idle_wall = Clock::now() - std::chrono::seconds(2);
        Runtime::BSlot& idle = rt->bs[2];
        idle.cached = true;
        idle.ids = {9, 8, 7};
        idle.idle_busy = 2.0;
        idle.idle_wall = Clock::now();
    }

    void pfree(const std::string& handle) { rt->prompt_command("PFREE " + handle); }
    void pfree(uint64_t handle) { pfree(std::to_string(handle)); }

    /// The slots the KV pool may move out, longest idle first.
    std::vector<int> offered() const {
        std::vector<int> out;
        for (const auto& it : rt->pool_idle(-1, false)) out.push_back(it.second);
        return out;
    }
};

void test_released_when_its_request_leaves() {
    Harness h;
    CHECK(h.offered() == std::vector<int>{2});
    h.pfree(h.owner);
    CHECK(h.offered() == (std::vector<int>{1, 2}));   // idle since it gave way
    CHECK(!h.rt->bs[1].partial);
    CHECK(h.rt->bs[1].cached && h.rt->bs[1].ids == kRead);   // the part read stays as the slot's conversation
    CHECK(h.rt->idle_expired(1));
}

void test_kept_while_its_request_holds_the_prompt() {
    Harness h;
    const uint64_t other = h.rt->hold_prompt({{9, 8, 7, 6}, false});
    h.pfree(other);
    h.pfree("0");
    CHECK(h.offered() == std::vector<int>{2});
    CHECK(h.rt->bs[0].partial && h.rt->bs[1].partial);
    const uint64_t again = h.rt->hold_prompt({kPrompt, false});   // held again after a wait for KV room
    h.pfree(h.owner);
    CHECK(h.offered() == std::vector<int>{2});
    CHECK(h.rt->bs[1].partial);
    h.pfree(again);
    CHECK(h.offered() == (std::vector<int>{1, 2}));
    CHECK(h.rt->bs[0].partial);
}

void test_released_when_its_prompt_was_pushed_out() {
    Harness h;
    for (size_t i = 0; i < h.rt->prompts_cap(); ++i) h.rt->hold_prompt({{(int32_t) (100 + i)}, false});
    CHECK(h.rt->prompts.count(h.owner) == 0);
    h.pfree(h.owner);
    CHECK(h.offered() == (std::vector<int>{1, 2}));
}

}  // namespace

int main() {
    test_released_when_its_request_leaves();
    test_kept_while_its_request_holds_the_prompt();
    test_released_when_its_prompt_was_pushed_out();
    if (g_fail) return 1;
    std::printf("partial_owner_test: ok\n");
    return 0;
}
