// tests/program/between_requests_test.cpp - Runtime::dispatch between_requests and idle reclaim hooks (CPU only):
// fires once no batch slot is active after a solo request or final batch window, skips while decoding and on QUIT.
#include "state.hpp"

#include "basalt/platform/memory.hpp"

#include <cstdio>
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
    int between_calls = 0;
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    void between_requests() override { ++between_calls; }
};

struct TestRuntime final : Runtime {
    FakeSession sess{};
    bool saw_stop = false;
    bool stop_during_request = false;
    bool activate_on_request = false;
    bool finish_on_window = false;
    std::vector<int> idle_results{};
    std::vector<int> wait_args{};
    std::vector<std::string> events{};
    bool queue_line_on_park = false;
    bool advance_on_wait = false;
    std::string line_on_idle = "QUIT";

    TestRuntime(basalt::program::CommonOptions& opts, basalt::core::ModelFile& mf,
                std::string& err_s, const int64_t& nv,
                std::optional<basalt::program::grammar::PackVocab>& pv)
        : Runtime(opts, mf, err_s, nv, pv) {}
    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override {
        if (finish_on_window && !bs.empty()) bs[0].active = false;
        return true;
    }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return true; }
    void sleep_command(bool, std::string&, std::string&) override {}
    Flow run_request() override {
        if (stop_during_request) stop_request();
        saw_stop = stop_req.load();
        if (activate_on_request && !bs.empty()) bs[0].active = true;
        return Flow::next;
    }
    bool park_current(size_t, int64_t) override { return false; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return false; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool slot0_solo() const override { return false; }
    bool enc_command(const std::string&) override { return true; }
    size_t spill_to_disk(bool, size_t) override { return 0; }
    bool park_idle_engine(std::string&) override {
        events.push_back(std::string("park:") + (idle_reclaim_pending ? "1" : "0"));
        if (queue_line_on_park) {
            queue_line_on_park = false;
            in_lines.push_back("QUIT");
        }
        return false;
    }
    bool expire_idle_conversations() override {
        events.push_back("expire");
        return false;
    }
    void kv_ceiling_note() override { events.push_back("idle_entry"); }
    int next_idle_line(int ms) override {
        events.push_back("wait");
        wait_args.push_back(ms);
        if (advance_on_wait && ms > 0) idle_reclaim_since -= std::chrono::milliseconds(ms);
        int r = -1;
        if (!idle_results.empty()) {
            r = idle_results.front();
            idle_results.erase(idle_results.begin());
        }
        if (r == 1) line = line_on_idle;
        return r;
    }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int) override { return sess; }
};

void test_between_requests_dispatch() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(1);

    // 1. Solo request finishes with no active batch slot -> fires once.
    rt.in_lines.push_back("GEN 1 1,2");
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.sess.between_calls == 1);

    // 2. Request that keeps a batch slot decoding -> does not fire yet.
    rt.activate_on_request = true;
    rt.in_lines.push_back("GEN 1 1,2");
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.bs[0].active);
    CHECK(rt.sess.between_calls == 1);

    // 3. Control line while still decoding -> does not fire.
    rt.in_lines.push_back("BYIELD");
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.sess.between_calls == 1);

    // 4. Intermediate batch window keeps slot active -> does not fire.
    rt.finish_on_window = false;
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.bs[0].active);
    CHECK(rt.sess.between_calls == 1);

    // 5. Final batch window drains slot -> fires once and starts a fresh idle deadline.
    rt.finish_on_window = true;
    rt.idle_reclaim_pending = true;
    rt.idle_reclaim_since = Clock::now() - std::chrono::seconds(60);
    const auto before = Clock::now();
    CHECK(rt.dispatch() == Flow::next);
    CHECK(!rt.bs[0].active);
    CHECK(rt.sess.between_calls == 2);
    CHECK(!rt.idle_reclaim_pending);
    CHECK(rt.idle_reclaim_since >= before);

    // 6. QUIT does not fire between_requests (at_exit saves on exit).
    rt.in_lines.push_back("QUIT");
    CHECK(rt.dispatch() == Flow::quit);
    CHECK(rt.sess.between_calls == 2);
}

void test_idle_reclaim_schedule() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(1);

    rt.in_lines.push_back("GEN 1 1,2");
    CHECK(rt.dispatch() == Flow::next);
    CHECK(!rt.idle_reclaim_pending);

    auto run_idle = [&](std::vector<int> results) {
        rt.line.clear();
        rt.events.clear();
        rt.wait_args.clear();
        rt.idle_results = results;
        rt.advance_on_wait = true;
        return rt.dispatch();
    };
    const std::vector<std::string> expect_sequence = {"idle_entry", "expire", "wait", "park:0", "wait"};
    CHECK(run_idle({0, 1}) == Flow::quit);
    CHECK(rt.events == expect_sequence);
    CHECK(rt.wait_args == std::vector<int>({1000, -1}));
    CHECK(!rt.idle_reclaim_pending);

    // A pending reclaim must leave the one-second spill and parking deadline intact.
    rt.idle_reclaim_pending = true;
    rt.idle_reclaim_since = Clock::now();
    CHECK(run_idle({0, 0, 1}) == Flow::quit);
    const std::vector<std::string> expect_reclaim_sequence = {"idle_entry", "expire", "wait", "park:1", "wait", "wait"};
    CHECK(rt.events == expect_reclaim_sequence);
    CHECK(rt.wait_args.size() == 3 && rt.wait_args[0] == 1000 && rt.wait_args[1] > 3900 &&
          rt.wait_args[1] <= 4000 && rt.wait_args[2] == -1);
    CHECK(!rt.idle_reclaim_pending);

    // The reclaim timer shares the expiration interval.
    opts.conversation_idle_seconds = 120;
    rt.idle_reclaim_pending = true;
    rt.idle_reclaim_since = Clock::now();
    CHECK(run_idle({0, 0, 1}) == Flow::quit);
    CHECK(rt.wait_args.size() == 3 && rt.wait_args[1] + rt.wait_args[2] == Runtime::kExpireCheckMs);
    opts.conversation_idle_seconds = 0;

    // A request during the remaining reclaim grace interrupts the timer without a second park.
    rt.idle_reclaim_pending = true;
    rt.idle_reclaim_since = Clock::now();
    CHECK(run_idle({0, 1}) == Flow::quit);
    CHECK(rt.wait_args.size() == 2 && rt.wait_args[0] == 1000 && rt.wait_args[1] > 3900 &&
          rt.wait_args[1] <= 4000);
    CHECK(rt.idle_reclaim_pending);

    // Input arriving after the timeout is consumed before reclaim; pending stays for a later idle interval.
    rt.in_lines.clear();
    rt.idle_reclaim_pending = true;
    rt.idle_reclaim_since = Clock::now();
    rt.queue_line_on_park = true;
    rt.line.clear();
    rt.events.clear();
    rt.wait_args.clear();
    rt.idle_results = {0};
    CHECK(rt.dispatch() == Flow::quit);
    const std::vector<std::string> expect_late_input = {"idle_entry", "expire", "wait", "park:1"};
    CHECK(rt.events == expect_late_input);
    CHECK(rt.wait_args.size() == 1 && rt.wait_args[0] == 1000);
    CHECK(rt.idle_reclaim_pending);
}

void test_idle_reclaim_input_edges() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(1);
    rt.idle_reclaim_pending = true;
    rt.idle_reclaim_since = Clock::now();

    // A command already waiting at idle entry is consumed before expiry, parking or reclaim.
    rt.in_lines.push_back("BYIELD");
    CHECK(rt.dispatch() == Flow::next);
    const std::vector<std::string> expect_queued = {"idle_entry"};
    CHECK(rt.events == expect_queued);
    CHECK(rt.wait_args.empty());
    CHECK(rt.idle_reclaim_pending);

    // A command returned by the first wait also skips parking and keeps the pending reclaim.
    rt.line.clear();
    rt.events.clear();
    rt.wait_args.clear();
    rt.idle_results = {1};
    rt.line_on_idle = "BYIELD";
    CHECK(rt.dispatch() == Flow::next);
    const std::vector<std::string> expect_waited = {"idle_entry", "expire", "wait"};
    CHECK(rt.events == expect_waited);
    CHECK(rt.wait_args.size() == 1 && rt.wait_args[0] == 1000);
    CHECK(rt.idle_reclaim_pending);

    // The retained request deadline still drives the next idle interval.
    rt.line.clear();
    rt.events.clear();
    rt.wait_args.clear();
    rt.idle_results = {0, 0, 1};
    rt.line_on_idle = "QUIT";
    rt.advance_on_wait = true;
    CHECK(rt.dispatch() == Flow::quit);
    CHECK(rt.wait_args.size() == 3 && rt.wait_args[0] == 1000 && rt.wait_args[1] > 3900 &&
          rt.wait_args[1] <= 4000 && rt.wait_args[2] == -1);
    CHECK(!rt.idle_reclaim_pending);
}

void test_stop_dispatch() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(1);

    rt.stop_request();                                   // idle, stale
    rt.in_lines = {"GEN 1 1,2", "BYIELD", "GENI 1 file 3"};
    rt.stop_request();
    rt.stop_request();                                   // only the newest generation
    CHECK(!rt.stop_req.load());
    CHECK(rt.dispatch() == Flow::next && !rt.saw_stop);
    CHECK(rt.dispatch() == Flow::next);
    CHECK(rt.dispatch() == Flow::next && rt.saw_stop);
    CHECK(!rt.stop_req.load());

    rt.in_lines.push_back("BGEN 42 1 3");                 // refused before run_request
    rt.stop_request();
    CHECK(rt.dispatch() == Flow::next && !rt.stop_req.load());
    rt.in_lines.push_back("GEN 1 @8");                    // rewritten framed prompt
    CHECK(rt.dispatch() == Flow::next && !rt.saw_stop);
    rt.stop_during_request = true;
    rt.in_lines.push_back("GEN 1 2");
    CHECK(rt.dispatch() == Flow::next && rt.saw_stop);
    CHECK(!rt.stop_req.load());

    rt.stop_during_request = false;
    for (int i = 0; i < 2; ++i) {
        rt.in_lines.push_back("GEN 1 2");
        rt.stop_request();
    }
    for (int i = 0; i < 2; ++i) {
        rt.saw_stop = false;
        CHECK(rt.dispatch() == Flow::next && rt.saw_stop);
        CHECK(!rt.stop_req.load());
    }

    rt.stdin_lost.store(true);
    rt.in_lines.push_back("GEN 1 2");
    rt.saw_stop = false;
    CHECK(rt.dispatch() == Flow::next && rt.saw_stop);
    CHECK(rt.stop_req.load());                            // EOF outlives the request
}

}  // namespace

int main() {
    test_between_requests_dispatch();
    test_idle_reclaim_schedule();
    test_idle_reclaim_input_edges();
    test_stop_dispatch();
    if (g_fail) return 1;
    std::printf("between_requests_test: ok\n");
    return 0;
}
