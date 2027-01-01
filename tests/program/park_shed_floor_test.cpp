// tests/program/park_shed_floor_test.cpp - Runtime::capture_admit_shedding (CPU only): the floor its log line names is
// the one the admission applied, also when that is not --conversation-cache-min-free-mib, and where the
// OS does not count a mapped view's read pages as available, the view is given back before a parked conversation is shed.
// The shed leaves no freed block in the checkpoint pool.
#include "state.hpp"

#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"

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
    bool park_current(basalt::core::ConversationCharge, int64_t) override { return false; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return false; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool slot0_solo() const override { return false; }
    bool enc_command(const std::string&) override { return true; }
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

// RAM short by less than the pages of a mapped view this process has read: giving them back admits the capture, and the
// parked conversation stays. Nothing to check where the OS counts those pages as available already. Tried again with a
// fresh reading, since other processes move the free RAM.
void test_mapped_view_goes_before_a_parked_conversation() {
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kView = 512 * kMiB;
    const std::filesystem::path path = std::filesystem::current_path() / "park_shed_floor_test_view.bin";
    { std::ofstream f(path, std::ios::binary); }
    std::filesystem::resize_file(path, kView);
    auto view = basalt::platform::MappedFile::open_ro(path.string(), nullptr);
    CHECK(view.has_value());
    if (view) {
        basalt::program::CommonOptions opts{};
        basalt::core::ModelFile model_file{};
        std::string err_s{};
        int64_t nv = 0;
        std::optional<basalt::program::grammar::PackVocab> pv{};
        TestRuntime rt(opts, model_file, err_s, nv, pv);
        rt.conversations.emplace((size_t) (2048 * kMiB), 1);
        basalt::platform::ram_guard_reclaim_view(view->data(), kView);
        const auto available = [&](bool read_view) -> uint64_t {
            volatile uint8_t sink = 0;
            for (uint64_t off = 0; read_view && off < kView; off += 4096) sink = (uint8_t) (sink + view->data()[off]);
            const auto reading = basalt::core::conversation_memory_reading(basalt::core::ConversationFloor{});
            return reading ? reading->available : 0;
        };
        bool admitted = false, kept = false;
        int counted = 0;   // the readings that rose by the view's pages once they were given back
        for (int i = 0; i < 20 && !(admitted && kept) && (counted > 0 || i < 3); ++i) {
            const uint64_t held = available(true);
            basalt::platform::ram_guard_reclaim_now();
            if (held == 0 || available(false) < held + kView * 3 / 4) continue;
            ++counted;
            if (rt.conversations->size() == 0) {
                basalt::core::SavedConversation image;
                image.live.ids = {1, 2, 3};
                CHECK(rt.conversations->put(std::move(image)));
            }
            const auto floor = basalt::core::ConversationFloor::exact(available(true) + kView / 2);
            if (rt.capture_admit(kMiB, floor)) continue;   // another process freed RAM meanwhile
            admitted = rt.capture_admit_shedding(kMiB, floor);
            kept = rt.conversations->size() == 1;
        }
        if (counted > 1 || (admitted && kept)) {
            CHECK(admitted);
            CHECK(kept);
        } else {
            std::printf("park_shed_floor_test: a mapped view's read pages count as available here, its case is skipped\n");
        }
        basalt::platform::ram_guard_reclaim_view(nullptr, 0);
        view->reset();
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

}  // namespace

int main() {
    test_mapped_view_goes_before_a_parked_conversation();
    test_shed_line_names_the_applied_floor();
    if (g_fail) return 1;
    std::printf("park_shed_floor_test: ok\n");
    return 0;
}
