// tests/program/respell_bound_test.cpp - Request::respell_prompt against the cells the admission backed (CPU only):
// a held spelling whose grown prompt runs past admit_backed is refused - the read writes K/V up to the grown length
// and backs nothing of its own - and a shorter spelling that stays within the cells stands in its place.
#include "state.hpp"
#include "request.hpp"

#include "basalt/core/conversation_cache.hpp"

#include <cstdio>
#include <functional>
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

struct TestRuntime final : Runtime {
    FakeSession sess{};
    TestRuntime(basalt::program::CommonOptions& opts, basalt::core::ModelFile& mf,
                std::string& err_s, const int64_t& nv,
                std::optional<basalt::program::grammar::PackVocab>& pv)
        : Runtime(opts, mf, err_s, nv, pv) {}
    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override { return false; }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return false; }
    void sleep_command(bool, std::string&, std::string&) override {}
    Flow run_request() override { return Flow::quit; }
    bool park_current(size_t, int64_t) override { return true; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return false; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool slot0_solo() const override { return false; }
    void enc_command(const std::string&) override {}
    size_t spill_to_disk(bool, size_t) override { return 0; }
    bool park_idle_engine(std::string&) override { return false; }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int) override { return sess; }
};

struct TestRequest final : Request {
    using Request::Request;
    using Request::prepare_prompt;
    using Request::respell_prompt;
    using Request::restore;
    using Request::ids;
    using Request::ids32;
    using Request::n;
    using Request::max_new;
    using Request::resume;
    std::function<Flow()> on_admit;
    int32_t restored_first = -1;
    Flow admit_room() override { return on_admit ? on_admit() : Flow::proceed; }
    Flow restore_image() override {
        if (incoming && !incoming->live.ids.empty()) restored_first = incoming->live.ids.front();
        return Flow::proceed;
    }
    Flow prepare_image() override { return Flow::proceed; }
    Flow decode() override { return Flow::proceed; }
    Flow set_sampling() override { return Flow::proceed; }
    Flow read_to(int64_t) override { return Flow::proceed; }
    bool release_room() override { return true; }
    bool checkpoint_mount(const ConvCheckpoint&) override { return true; }
};

// The request as restore() leaves it before the respell: the prompt in both views, its own current ids.
struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err_s;
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv;
    TestRuntime rt;
    TestRequest req;
    explicit Harness(const std::vector<int32_t>& prompt, int64_t backed, int64_t vocab = 0)
        : nv(vocab), rt(opts, model_file, err_s, nv, pv), req(rt) {
        opts.max_context = 64;
        rt.admit_slot = -1;   // a solo request: the context is the engine's, the answer cap the request's
        rt.admit_backed = backed;
        // ids 1-11: "a", "b", "ab", "<end>", a newline, "c", "<sys>", "hi" - all ordinary
        const std::string vocab_json = "{\"a\":1,\"b\":2,\"ab\":3,\"<end>\":4,\"\\n\":5,\"c\":6,\"<sys>\":10,\"hi\":11}";
        const std::string types = "[1,1,1,1,1,1,1,1,1,1,1,1]";
        std::string err;
        if (!rt.text_tokenizer.load(vocab_json, "", types, err)) { std::printf("FAIL tokenizer: %s\n", err.c_str()); ++g_fail; }
        rt.conversations = basalt::core::ConversationCache(1 << 20, 4);
        rt.live_ok = true;
        req.ids.assign(prompt.begin(), prompt.end());
        req.ids32 = prompt;
        req.n = (int64_t) prompt.size();
        req.max_new = 4;
        rt.cur = req.ids;
    }
};

}  // namespace

int main() {
    {   // The model wrote a, b; the prompt reads ab: the spelling grows the prompt by one token, and the admission
        // backed the prompt's own length - the respell runs past the cells, and is refused.
        Harness h({10, 11, 3, 4, 5, 6}, 6);
        h.rt.live = {10, 11, 1, 2};
        h.req.respell_prompt();
        CHECK(h.req.n == 6);
        CHECK(h.rt.cur == std::vector<int64_t>({10, 11, 3, 4, 5, 6}));
    }
    {   // The same spelling with the cells for it: it stands, and the prompt becomes the held ids, then its own
        // tokens from the boundary.
        Harness h({10, 11, 3, 4, 5, 6}, 7);
        h.rt.live = {10, 11, 1, 2};
        h.req.respell_prompt();
        CHECK(h.req.n == 7);
        CHECK(h.rt.cur == std::vector<int64_t>({10, 11, 1, 2, 4, 5, 6}));
    }
    {   // A live spelling one token past the backed cells leaves the parked one that stays within them: the longest
        // eligible spelling, not the longest one.
        Harness h({10, 3, 3, 3}, 5);
        h.rt.live = {10, 1, 2, 1, 2};   // "a b" splits the prompt's first two "ab" tokens: grows to 6
        using basalt::core::ConversationCheckpoint;
        using basalt::core::SavedConversation;
        SavedConversation s;
        s.live.ids = {10, 1, 2, 3};     // one split, the rest exact: grows to 5
        s.live.state_a.resize(64, 7);
        s.cvec = false;
        ConversationCheckpoint root;
        root.source = ConversationCheckpoint::kRoot;
        root.ids = {10};
        root.state_a.resize(64, 7);
        s.checkpoints = {root};
        h.rt.conversations->put(std::move(s));
        h.req.respell_prompt();
        CHECK(h.req.n == 5);
        CHECK(h.rt.cur == std::vector<int64_t>({10, 1, 2, 3, 3}));
    }
    {   // A stale record: prepare_prompt() zeroes it before admitting, and the base admit_room records nothing,
        // so the record stays zeroed and the respell is refused - not the last request's number.
        Harness h({10, 11, 3, 4, 5, 6}, 7, 1000);
        h.rt.admit_backed = 99;
        h.req.prepare_prompt();
        CHECK(h.rt.admit_backed == 0);
        h.rt.live = {10, 11, 1, 2};
        h.req.respell_prompt();
        CHECK(h.req.n == 6);
    }
    auto make_parked = [](std::vector<int32_t> toks) {
        basalt::core::SavedConversation s;
        s.live.ids = std::move(toks);
        s.live.state_a.resize(64, 7);
        s.cvec = false;
        basalt::core::ConversationCheckpoint root;
        root.source = basalt::core::ConversationCheckpoint::kRoot;
        root.ids = {s.live.ids.front()};
        root.state_a.resize(64, 7);
        s.checkpoints = {root};
        return s;
    };
    {   // Deferred admit_room() parks a third conversation and evicts the initially selected RAM entry:
        // restore() must reselect after admission instead of taking the wrong shifted index.
        Harness h({1, 2, 3, 4}, 0, 1000);
        h.opts.prompt_cache = 4;
        h.rt.bs.resize(2);
        h.rt.admit_slot = 1;
        h.rt.admit_max_new = 4;
        h.rt.conversations = basalt::core::ConversationCache(1 << 20, 2);
        h.rt.conversations->put_slot(make_parked({1, 2, 3}), 2);
        h.rt.conversations->put_slot(make_parked({9, 8, 7}), 2);
        int admit_calls = 0;
        h.req.on_admit = [&] {
            ++admit_calls;
            h.rt.conversations->put_slot(make_parked({5, 6, 7}), 2);   // evicts {1,2,3}, shifts {9,8,7} to index 0
            h.rt.admit_backed = h.req.n + 4;
            return Flow::proceed;
        };
        CHECK(h.req.prepare_prompt() == Flow::proceed);
        CHECK(admit_calls == 0);
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(admit_calls == 1);
        CHECK(h.req.resume == 0);
        CHECK(h.rt.live.empty());
        CHECK(h.req.restored_first == -1);
    }
    {   // Deferred admit_room() evicts an unrelated older entry, shifting the matching entry from index 1 to 0:
        // reselecting after admission takes the matching conversation at its new index.
        Harness h({1, 2, 3, 4}, 0, 1000);
        h.opts.prompt_cache = 4;
        h.rt.bs.resize(2);
        h.rt.admit_slot = 1;
        h.rt.admit_max_new = 4;
        h.rt.conversations = basalt::core::ConversationCache(1 << 20, 2);
        h.rt.conversations->put_slot(make_parked({9, 8, 7}), 2);
        h.rt.conversations->put_slot(make_parked({1, 2, 3}), 2);
        h.req.on_admit = [&] {
            h.rt.conversations->put_slot(make_parked({5, 6, 7}), 2);   // evicts {9,8,7}, shifts {1,2,3} to index 0
            h.rt.admit_backed = h.req.n + 4;
            return Flow::proceed;
        };
        CHECK(h.req.prepare_prompt() == Flow::proceed);
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 3);
        CHECK(h.rt.live == std::vector<int32_t>({1, 2, 3}));
        CHECK(h.req.restored_first == 1);
    }
    {   // Deferred path clears admit_backed before respell_prompt(): a growing spelling must not be refused
        // as PastCells, and deferred admit_room() must see and back the grown prompt length.
        Harness h({10, 3, 4}, 0, 1000);   // "<sys> ab <end>" -> 3 tokens; held {10, 1, 2} grows it to 4 tokens
        h.opts.prompt_cache = 4;
        h.rt.bs.resize(2);
        h.rt.admit_slot = 1;
        h.rt.admit_max_new = 4;
        h.rt.conversations = basalt::core::ConversationCache(1 << 20, 2);
        h.rt.conversations->put_slot(make_parked({10, 1, 2}), 2);
        int64_t saw_n = 0;
        h.req.on_admit = [&] {
            saw_n = h.req.n;
            h.rt.admit_backed = h.req.n + 4;
            return Flow::proceed;
        };
        CHECK(h.req.prepare_prompt() == Flow::proceed);
        CHECK(h.rt.admit_backed == 0);
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.n == 4);
        CHECK(saw_n == 4);
        CHECK(h.rt.admit_backed == 8);
        CHECK(h.req.ids32 == std::vector<int32_t>({10, 1, 2, 4}));
        CHECK(h.req.resume == 3);
        CHECK(h.rt.live == std::vector<int32_t>({10, 1, 2}));
        CHECK(h.req.restored_first == 10);
    }
    if (g_fail) return 1;
    std::printf("respell_bound_test: ok\n");
    return 0;
}
