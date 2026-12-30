// tests/program/park_shed_floor_test.cpp - Runtime::capture_admit_shedding's log line (CPU only): the floor it names is
// the one the admission applied, also when that is not --conversation-cache-min-free-mib.  The shed leaves no freed
// block in the checkpoint pool.
#include "state.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>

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
    bool park_current(size_t, int64_t) override { return false; }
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

void test_shed_line_names_the_applied_floor() {
    constexpr uint64_t kMiB = 1ull << 20;
    basalt::program::CommonOptions opts{};
    opts.conversation_cache_min_free_mib = 1;
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.conversations.emplace((size_t) (2048 * kMiB), 1);
    basalt::core::SavedConversation image;
    image.live.ids = {1, 2, 3};
    image.live.ids.reserve((size_t) (1024 * kMiB / sizeof(int32_t)));   // counted, never written: it takes no RAM
    image.live.state_a.assign(2 * basalt::core::CheckpointPool::kMinBytes, 1);
    CHECK(rt.conversations->put(std::move(image)));

    const std::string path = (std::filesystem::current_path() / "park_shed_floor_test.txt").string();
    CHECK(std::freopen(path.c_str(), "w", stderr) != nullptr);
    // A floor half the parked bytes above the free RAM: short, and the shed could make it fit.  Tried again while the
    // conversation is still parked, since other processes move the free RAM.
    uint64_t floor = 0;
    for (int i = 0; i < 20 && rt.conversations->size() != 0; ++i) {
        const auto reading = basalt::core::conversation_memory_reading(basalt::core::ConversationFloor{});
        if (!reading) break;
        floor = reading->available + 512 * kMiB;
        (void) rt.capture_admit_shedding(kMiB, basalt::core::ConversationFloor::exact(floor));
    }
    std::fflush(stderr);
    const std::string after = path + ".after";   // let go of the file before reading it (Windows)
    CHECK(std::freopen(after.c_str(), "w", stderr) != nullptr);
    std::ifstream in(path);
    const std::string log{std::istreambuf_iterator<char>(in), {}};
    in.close();
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::filesystem::remove(after, ec);   // still held on Windows: an empty file stays

    CHECK(rt.conversations->size() == 0);
    CHECK(basalt::core::CheckpointPool::release_pooled() == 0);
    const std::string want = "(need 1 MiB plus " + std::to_string(floor / kMiB) + " MiB floor)";
    CHECK(log.find("RAM admission short, shed 1 parked conversation ") != std::string::npos);
    CHECK(log.find(want) != std::string::npos);
    if (g_fail) std::printf("want: %s\ngot:  %s", want.c_str(), log.c_str());
}

}  // namespace

int main() {
    test_shed_line_names_the_applied_floor();
    if (g_fail) return 1;
    std::printf("park_shed_floor_test: ok\n");
    return 0;
}
