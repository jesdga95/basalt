// tests/models/mistral5/write_beside_test.cpp - a real two-session peer-mode write_beside.
// Slot 0 is stopped with its conversation cached in VRAM. Slot 1 then reads and decodes in its own session;
// write_from_session writes slot 0 from that session while slot 1's real batch windows run beside the write.
// Needs a Mistral 5 Nano pack (argument or BASALT_MISTRAL5_PACK) and two GPUs; exits 77 without either.
#include "program/serve/session_runtime.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"
#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace bm = basalt::model;
namespace bc = basalt::core;
namespace m5 = basalt::models::mistral5;
namespace bs = basalt::program::serve;

namespace basalt::models::mistral5 {
std::unique_ptr<basalt::model::ModelAdapter> make_adapter();
}

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}
[[noreturn]] void fail(const std::string& what) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    std::exit(1);
}
void require(bool ok, const std::string& what) {
    if (!ok) fail(what);
}
void need(const bm::Result& r, const std::string& what) {
    if (!r.ok()) fail(what + ": " + r.message);
}

std::string token_list(const std::vector<int32_t>& ids) {
    std::string out;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) out += ',';
        out += std::to_string(ids[i]);
    }
    return out;
}

struct Fixture {
    static constexpr int64_t kContext = 8192;
    static constexpr int kPrompt = 12;
    // Request preparation reserves eight context tokens.
    static constexpr int64_t kMaxNew = kContext - kPrompt - 8;

    basalt::program::CommonOptions options{};
    bc::ModelFile file{};
    std::string error{};
    bm::Started started{};
    std::unique_ptr<bm::ModelAdapter> adapter;
    std::unique_ptr<bs::SessionRuntime> runtime;
    std::string cache_dir;
    int64_t vocab = 0;

    Fixture(const std::string& pack, std::string dir) : cache_dir(std::move(dir)) {
        adapter = m5::make_adapter();
        bm::LoadRequest req;
        req.paths = {pack};
        req.max_context = kContext;
        req.sessions = 2;
        req.kv = "fp8";
        // The production peer shape: the second card holds experts, with a RAM tier behind them.
        req.gpus.mode = basalt::program::GpuMode::Peer;
        for (int c = 0; c < 2; ++c) {
            bm::GpuCards::Card card;
            card.device = c;
            card.index = c;
            card.label = "GPU" + std::to_string(c);
            card.free = 16ull << 30;
            req.gpus.cards.push_back(card);
        }
        req.resident_budget = 30ull << 30;
        req.expert_cache = -1;
        need(adapter->start(req, started), "start a two-session peer model");
        require(started.sessions.size() == 2, "the peer start did not make two sessions");
        vocab = started.model->desc().n_vocab;
        for (auto& session : started.sessions) need(session->prepare(), "prepare a peer session");
        const size_t running_bytes = started.sessions.front()->running_bytes();

        options.model = pack;
        options.max_context = kContext;
        options.batch = 2;
        options.max_running = 2;
        options.kv = req.kv;
        options.gpus = req.gpus;
        options.resident_budget = req.resident_budget;
        options.resident_budget_given = true;
        options.expert_cache = req.expert_cache;
        options.prompt_cache = 1;
        options.grammar = false;
        options.suffix_draft = 0;
        options.spec = 0;
        options.eos_ids.clear();
        options.turn_token = -1;
        options.prompt_cache_every = 0;
        options.prompt_cache_root = 0;
        options.stop_eos = false;
        options.vision = false;
        options.ram_reserve_mib = 0;
        options.checkpoint_pool_mib = 0;
        options.conversation_cache_mib = 0;
        options.conversation_cache_slots = 4;
        options.conversation_cache_page_lock = false;
        options.conversation_cache_min_free_mib = 0;
        options.conversation_cache_prefault_mib = 0;
        options.conversation_cache_min_tokens = 0;
        options.conversation_cache_disk_min_tokens = 1;
        options.conversation_cache_dir = cache_dir;
        options.conversation_cache_disk_mib = 256;
        options.conversation_cache_disk_queue_mib = 1;
        options.conversation_cache_park_mode = basalt::program::CommonOptions::ConversationParkMode::Stream;

        runtime = std::make_unique<bs::SessionRuntime>(options, file, error, started);
        runtime->pre_ = adapter->pretokenizer();
        runtime->pres_ = adapter->pretokenizers();
        runtime->bs.resize(2);
        runtime->slot_sampling.resize(2);
        runtime->conversations.emplace(0, 4);  // no RAM tier: the source must stay in its session
        runtime->check_pool = 0;
        runtime->check_bytes = running_bytes;
        runtime->policy.emplace(1);
        runtime->bpolicy.emplace(1);
        runtime->solo_slot = runtime->admit_slot = -1;
        runtime->set_active(0);

        std::string disk_error;
        require(runtime->disk.open(cache_dir, 0x5117ca5e004365ull, 256ull << 20, disk_error),
                "open the test conversation store: " + disk_error);
        runtime->conversations->set_spill(true);
        // Keep both sessions' small KV ranges backed so admission cannot park the cached source slot.
        for (int b = 0; b < 2; ++b) need(runtime->slot_session(b).kv_back(1024), "back a test session's KV range");
    }

    std::vector<int32_t> prompt(int first, int salt) const {
        std::vector<int32_t> ids((size_t) kPrompt);
        const int64_t span = std::max<int64_t>(1, vocab - 1);
        for (int i = 0; i < kPrompt; ++i)
            ids[(size_t) i] = i == 0 ? first : 1 + (int32_t) ((i * 7919LL + salt) % span);
        return ids;
    }

    void command(const std::string& line) {
        {
            std::lock_guard<std::mutex> lock(runtime->in_mu);
            runtime->in_lines.push_back(line);
        }
        require(runtime->dispatch() == bs::Flow::next, "dispatch " + line);
    }

    void bgen(int slot, const std::vector<int32_t>& ids) {
        command("BGEN " + std::to_string(slot) + " " + std::to_string(kMaxNew) +
                " temperature=0 " + token_list(ids));
        require(runtime->bs[(size_t) slot].active, "BGEN did not continue in its requested slot");
    }

    void stop(int slot) {
        if (!runtime->bs[(size_t) slot].active) return;
        command("BSTOP " + std::to_string(slot));
        for (int i = 0; runtime->bs[(size_t) slot].active && i < 128; ++i)
            require(runtime->next_batch_window(), "a batch window while stopping the slot");
        require(!runtime->bs[(size_t) slot].active, "the stopped slot did not end");
    }

    void advance(int slot) {
        for (int i = 0; i < 256 &&
                           (runtime->bs[(size_t) slot].produced == 0 || !runtime->bs[(size_t) slot].pend.empty()); ++i)
            require(runtime->next_batch_window(), "a batch window while starting decode");
        require(runtime->bs[(size_t) slot].active && runtime->bs[(size_t) slot].produced > 0 &&
                    runtime->bs[(size_t) slot].pend.empty(),
                "the decoding slot did not produce a token");
    }

    void close() {
        if (!runtime) return;
        stop(0);
        stop(1);
        {
            std::lock_guard<std::mutex> lock(runtime->in_mu);
            runtime->in_lines.push_back("QUIT");
        }
        require(runtime->dispatch() == bs::Flow::quit, "QUIT with no active slots");
        require(runtime->shutdown() == 0, "SessionRuntime shutdown");
        runtime.reset();
        started.sessions.clear();
        started.model.reset();
        adapter.reset();
        std::error_code ec;
        std::filesystem::remove_all(cache_dir, ec);
    }
};

void run(const std::string& pack) {
    const std::string dir = (std::filesystem::temp_directory_path() /
                             ("basalt-write-beside-" + std::to_string((long long) basalt::platform::process_id())))
                                .string();
    Fixture f(pack, dir);
    const auto p0 = f.prompt(1000, 1);
    const auto p1 = f.prompt(2000, 2);  // distinct first tokens avoid a slot-prefix copy

    f.bgen(0, p0);
    check(f.runtime->bs[0].produced == 1, "slot 0 completed its first token");
    f.stop(0);
    check(!f.runtime->bs[0].active && f.runtime->bs[0].cached && !f.runtime->bs[0].ids.empty(),
          "slot 0 is an inactive cached write source");

    f.bgen(1, p1);
    f.advance(1);
    check(f.runtime->bs[1].active && f.runtime->bs[1].produced > 0,
          "slot 1 is decoding in its own peer session");

    // write_from_session reads the active session, so select the cached source explicitly. The other slot remains
    // active: writes_beside must run its windows rather than taking the no-window disk.write path.
    f.runtime->set_active(0);
    require(f.runtime->batch_running() && !f.runtime->bs[0].active && f.runtime->bs[1].active &&
                f.runtime->bs[0].cached,
            "write_beside precondition: cached source plus an active peer slot");
    const int64_t before_windows = f.runtime->bs[1].windows;
    const int64_t before_produced = f.runtime->bs[1].produced;
    const auto before_stats = f.runtime->disk.stats();

    // ConversationStore::write_job waits on this lock and calls write_beside's progress callback on every poll.
    // Holding it for 1.5 s makes the 100 ms beside-write tick deterministic without a large KV image.
    std::atomic<bool> ready{false}, locked{false};
    std::thread holder([&] {
        basalt::platform::FileLock lock;
        const bool ok = basalt::platform::lock_file(f.cache_dir + "/.shared/writer", lock);
        locked.store(ok, std::memory_order_release);
        ready.store(true, std::memory_order_release);
        if (ok) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));
            basalt::platform::unlock_file(lock);
        }
    });
    while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
    if (!locked.load(std::memory_order_acquire)) {
        holder.join();
        fail("hold the conversation writer lock");
    }

    std::string write_error;
    bool write_failed = false;
    const bool write_ok = f.runtime->write_from_session(f.runtime->bs[0].ids, f.runtime->bs[0].imgs,
                                                        f.runtime->bs[0].checks, f.runtime->bs[0].adapter,
                                                        write_error, &write_failed);
    holder.join();
    check(write_ok && !write_failed, "streamed write beside the peer window: " + write_error);
    check(f.runtime->bs[1].windows > before_windows || f.runtime->bs[1].produced > before_produced,
          "a real peer batch window ran beside the disk write");
    check(f.runtime->disk.stats().streamed > before_stats.streamed,
          "the cached session was written through the streamed disk route");
    f.close();
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MISTRAL5_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::printf("skip: no Mistral 5 Nano pack (argument or BASALT_MISTRAL5_PACK) or fewer than two GPUs\n");
        return 77;
    }
    run(pack);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
