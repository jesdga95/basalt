// tests/program/untiered_park_test.cpp - --conversation-cache-untiered on|off across single-slot
// displaced parking, untiered park-KV prefaulting, idle-slot pool_park, and tiered RAM/disk paths (CPU only).
#include "session_runtime.hpp"

#include "basalt/core/conversation_buffer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

constexpr uint64_t kIdentity = 0x4811ca5e001234ull;
constexpr size_t kRowBytes = 1024;

struct FakeSession final : basalt::model::ModelSession {
    bool can_stream = false;
    size_t run_bytes = 4096;
    int save_cells_calls = 0;
    int save_park_cells_calls = 0;
    int cells_source_calls = 0;
    bool last_pool_had_bytes = false;
    std::vector<uint8_t> k_data;
    std::vector<uint8_t> v_data;

    void fill_cells(int64_t positions, uint8_t tag) {
        const size_t nbytes = (size_t) std::max<int64_t>(0, positions) * kRowBytes;
        k_data.assign(nbytes, tag);
        v_data.assign(nbytes, (uint8_t) (tag ^ 0x5au));
    }

    int64_t disk_min_tokens() const override { return 1; }
    bool streams_cells() const override { return can_stream; }
    size_t running_bytes() const override { return run_bytes; }
    size_t cells_bytes(int64_t positions) const override {
        return (size_t) std::max<int64_t>(0, positions) * kRowBytes * 2;
    }
    size_t park_cells_bytes(int64_t positions, size_t& full_segments) const override {
        full_segments = positions > 0 ? 1 : 0;
        if (positions <= 0) return 0;
        return std::max(cells_bytes(positions), basalt::core::ConversationBuffer::segment_bytes);
    }
    std::vector<size_t> park_prefault_sizes(int64_t positions) const override {
        if (positions <= 0) return {};
        const size_t half = (size_t) positions * kRowBytes;
        return {half, half};
    }

    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }

    basalt::model::Result running_state(int64_t pos, bool /*save*/, basalt::core::RunningState& s) override {
        s.head.assign(run_bytes, (uint8_t) (pos & 0xff));
        return {};
    }

    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        ++save_cells_calls;
        return write_kv(kv, positions, nullptr);
    }

    basalt::model::Result save_park_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions,
                                          basalt::core::ConversationSegmentPool* pool) override {
        ++save_park_cells_calls;
        last_pool_had_bytes = pool != nullptr && pool->bytes() > 0;
        return write_kv(kv, positions, pool);
    }

    basalt::model::Result cells_source(std::vector<basalt::core::ConversationKvSource>& kv, int64_t positions) override {
        if (!can_stream) return {basalt::model::Status::NotImplemented, "streaming disabled"};
        ++cells_source_calls;
        const size_t nbytes = (size_t) std::max<int64_t>(0, positions) * kRowBytes;
        if (k_data.size() < nbytes) fill_cells(positions, 0x33);
        kv.clear();
        basalt::core::ConversationKvSource src;
        src.format = 0;
        src.cells = positions;
        src.heads = 1;
        src.head_dim = 64;
        src.page_size = 1;
        const auto make_reader = [](const std::vector<uint8_t>& buf, uint64_t total) {
            basalt::core::ConversationBytes b;
            b.size = total;
            b.read = [&buf, total](uint64_t off, uint8_t* dst, uint64_t n) {
                if (off > total || n > total - off) return false;
                if (n > 0) std::memcpy(dst, buf.data() + off, (size_t) n);
                return true;
            };
            return b;
        };
        src.parts[0] = make_reader(k_data, nbytes);
        src.parts[1] = make_reader(v_data, nbytes);
        kv.push_back(std::move(src));
        return {};
    }

private:
    basalt::model::Result write_kv(std::vector<basalt::core::ConversationKv>& kv, int64_t positions,
                                   basalt::core::ConversationSegmentPool* pool) {
        const size_t nbytes = (size_t) std::max<int64_t>(0, positions) * kRowBytes;
        if (k_data.size() < nbytes) fill_cells(positions, 0x22);
        kv.clear();
        basalt::core::ConversationKv layer;
        layer.format = 0;
        layer.cells = positions;
        layer.heads = 1;
        layer.head_dim = 64;
        layer.page_size = 1;
        layer.k.resize_for_overwrite(nbytes, pool);
        layer.v.resize_for_overwrite(nbytes, pool);
        layer.k.visit(0, nbytes, [&](uint8_t* dst, size_t c, size_t at) {
            std::memcpy(dst, k_data.data() + at, c);
            return true;
        });
        layer.v.visit(0, nbytes, [&](uint8_t* dst, size_t c, size_t at) {
            std::memcpy(dst, v_data.data() + at, c);
            return true;
        });
        kv.push_back(std::move(layer));
        return {};
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() {
        d.n_vocab = 1024;
        d.n_embd = 64;
    }
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

struct TempDir {
    std::string path;
    explicit TempDir(const char* name) {
        const auto base = std::filesystem::temp_directory_path() /
                          ("basalt_untiered_park_test_" + std::string(name) + "_" +
                           std::to_string((unsigned long long) basalt::platform::process_id()));
        path = base.string();
        cleanup();
        std::error_code ec;
        std::filesystem::create_directories(base, ec);
    }
    ~TempDir() { cleanup(); }
    void cleanup() const {
        if (path.empty()) return;
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::path(path), ec);
    }
};

struct HarnessCfg {
    int slots = 1;
    bool untiered = true;
    int64_t ram_mib = 0;
    int ram_slots = 4;
    int64_t prefault_mib = 0;
    int64_t disk_mib = 0;
    int64_t disk_queue_mib = 256;
    std::string cache_dir;
    bool can_stream = false;
    int prompt_cache = 6;
    int64_t min_tokens = 0;
};

struct Harness {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err{};
    basalt::model::Started started{};
    std::vector<FakeSession*> sessions;
    std::unique_ptr<SessionRuntime> rt;

    explicit Harness(const HarnessCfg& cfg) {
        opts.max_context = 4096;
        opts.batch = cfg.slots;
        opts.prompt_cache = cfg.prompt_cache;
        opts.conversation_cache_untiered = cfg.untiered;
        opts.conversation_cache_mib = cfg.ram_mib;
        opts.conversation_cache_slots = cfg.ram_slots;
        opts.conversation_cache_prefault_mib = cfg.prefault_mib;
        opts.conversation_cache_min_free_mib = 0;
        opts.conversation_cache_min_tokens = (int) cfg.min_tokens;
        opts.ram_reserve_mib = 0;
        opts.conversation_cache_disk_min_tokens = 1;
        opts.conversation_cache_disk_mib = cfg.disk_mib;
        opts.conversation_cache_disk_queue_mib = cfg.disk_queue_mib;
        opts.conversation_cache_dir = cfg.cache_dir;

        started.model = std::make_unique<FakeModel>();
        for (int i = 0; i < cfg.slots; ++i) {
            auto s = std::make_unique<FakeSession>();
            s->can_stream = cfg.can_stream;
            sessions.push_back(s.get());
            started.sessions.push_back(std::move(s));
        }
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->bs.resize((size_t) cfg.slots);
        rt->slot_sampling.resize((size_t) cfg.slots);
        rt->conversations.emplace((size_t) cfg.ram_mib << 20, (size_t) cfg.ram_slots);
        rt->solo_slot = rt->admit_slot = -1;
        rt->check_pool = 4;
        rt->check_bytes = sessions[0]->running_bytes();
        if (cfg.disk_mib > 0 && !cfg.cache_dir.empty()) {
            std::string de;
            CHECK(rt->disk.open(cfg.cache_dir, kIdentity, (uint64_t) cfg.disk_mib << 20, de));
            rt->conversations->set_spill(true);
        }
    }

    ~Harness() {
        if (rt) {
            rt->shed_park_pool();
            rt->disk.flush();
        }
    }

    void seed_live(size_t n, int32_t seed = 100) {
        rt->live.resize(n);
        for (size_t i = 0; i < n; ++i) rt->live[i] = seed + (int32_t) i;
        rt->live_imgs.clear();
        rt->checks.clear();
        rt->live_ok = true;
        sessions[0]->fill_cells((int64_t) n, (uint8_t) (seed & 0xff));
    }

    void seed_slot(int b, size_t n, int32_t seed = 200) {
        auto& sl = rt->bs[(size_t) b];
        sl.ids.resize(n);
        for (size_t i = 0; i < n; ++i) sl.ids[i] = seed + (int32_t) i;
        sl.imgs.clear();
        sl.checks.clear();
        sl.cached = true;
        sl.active = false;
        sl.idle_busy = 1.0;
        sessions[(size_t) b]->fill_cells((int64_t) n, (uint8_t) (seed & 0xff));
    }

    int total_captures() const {
        int n = 0;
        for (const FakeSession* s : sessions) n += s->save_cells_calls + s->save_park_cells_calls;
        return n;
    }
};

size_t count_bcs_files(const std::string& dir) {
    std::vector<basalt::platform::DirFile> files;
    if (!basalt::platform::list_files(dir, files)) return 0;
    size_t n = 0;
    for (const auto& f : files)
        if (f.name.size() >= 4 && f.name.substr(f.name.size() - 4) == ".bcs") ++n;
    return n;
}

bool wait_prefault_ready(SessionRuntime& rt) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (rt.park_prefault_ && !rt.park_prefault_->full() &&
           !rt.park_prefault_disabled_.load() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return rt.park_prefault_ && rt.park_prefault_->filled_bytes() > 0;
}

void test_default_on_parks_and_prefaults() {
    HarnessCfg cfg;
    cfg.slots = 1;
    cfg.untiered = true;
    Harness h(cfg);
    h.seed_live(64, 10);

    CHECK(h.rt->park_current(0, 0));
    CHECK(h.rt->conversations->size() == 1);
    CHECK(h.rt->conversations->slot_size() == 1);
    CHECK(h.rt->conversations->bytes() > 0);
    CHECK(h.total_captures() == 1);

    h.rt->conversations->clear();
    h.rt->set_park_prefault_target(64, true, 0);
    CHECK(h.rt->park_pool_active());
    CHECK(wait_prefault_ready(*h.rt));
    h.rt->finish_park_prefault(true);
    CHECK(h.rt->conversations->segment_pool().bytes() > 0);
    CHECK(h.rt->shed_park_pool());
    CHECK(!h.rt->park_pool_active());
    CHECK(h.rt->conversations->segment_pool().bytes() == 0);
}

void test_off_skips_single_slot_park() {
    HarnessCfg cfg;
    cfg.slots = 1;
    cfg.untiered = false;
    Harness h(cfg);
    h.seed_live(64, 20);

    CHECK(h.rt->park_current(0, 0));
    CHECK(h.total_captures() == 0);
    CHECK(h.rt->conversations->size() == 0);
    CHECK(h.rt->conversations->slot_size() == 0);
    CHECK(h.rt->conversations->bytes() == 0);

    CHECK(h.rt->park_untiered(false));
    CHECK(h.rt->park_untiered(true));
    CHECK(h.total_captures() == 0);
    CHECK(h.rt->conversations->size() == 0);
    CHECK(h.rt->conversations->bytes() == 0);
}

void test_off_skips_prefault_both_modes() {
    for (const int64_t prefault_mib : {int64_t{0}, int64_t{64}}) {
        HarnessCfg cfg;
        cfg.slots = 1;
        cfg.untiered = false;
        cfg.prefault_mib = prefault_mib;
        Harness h(cfg);
        h.seed_live(64, 30);
        h.seed_slot(0, 64, 30);

        h.rt->prefault_during_prefill(64, 0);
        CHECK(!h.rt->park_pool_active());
        CHECK(h.rt->conversations->segment_pool().bytes() == 0);

        h.rt->prefault_during_decode(64, 0);
        CHECK(!h.rt->park_pool_active());
        CHECK(h.rt->conversations->segment_pool().bytes() == 0);

        h.rt->prefault_during_idle();
        CHECK(!h.rt->park_pool_active());
        CHECK(h.rt->conversations->segment_pool().bytes() == 0);

        h.rt->set_park_prefault_target(64, true, 0);
        h.rt->finish_park_prefault(true);
        CHECK(!h.rt->park_pool_active());
        CHECK(h.rt->conversations->segment_pool().bytes() == 0);
    }
}

void test_off_skips_pool_park_untiered_ram() {
    {
        HarnessCfg cfg;
        cfg.slots = 1;
        cfg.untiered = false;
        Harness h(cfg);
        h.seed_slot(0, 64, 40);

        CHECK(h.rt->pool_park(0, /*yield=*/false));
        CHECK(h.total_captures() == 0);
        CHECK(h.rt->conversations->size() == 0);
        CHECK(!h.rt->bs[0].cached);
    }
    {
        HarnessCfg cfg;
        cfg.slots = 2;
        cfg.untiered = false;
        Harness h(cfg);
        h.seed_slot(1, 64, 50);

        // Yield with neither tier available keeps the idle conversation in VRAM instead of parking in untiered RAM.
        CHECK(!h.rt->pool_park(1, /*yield=*/true));
        CHECK(h.total_captures() == 0);
        CHECK(h.rt->conversations->size() == 0);
        CHECK(h.rt->bs[1].cached);

        // Forced eviction drops from VRAM without parking in untiered RAM.
        CHECK(h.rt->pool_park(1, /*yield=*/false));
        CHECK(h.total_captures() == 0);
        CHECK(h.rt->conversations->size() == 0);
        CHECK(!h.rt->bs[1].cached);
    }
    {
        // Control: with untiered on (default), multi-slot pool_park still parks idle slots in untiered RAM.
        HarnessCfg cfg;
        cfg.slots = 2;
        cfg.untiered = true;
        Harness h(cfg);
        h.seed_slot(1, 64, 60);

        CHECK(h.rt->pool_park(1, /*yield=*/true));
        CHECK(h.total_captures() == 1);
        CHECK(h.rt->conversations->size() == 1);
        CHECK(h.rt->conversations->slot_size() == 1);
    }
}

void test_ram_tier_on_unaffected_by_untiered_off() {
    HarnessCfg cfg;
    cfg.slots = 1;
    cfg.untiered = false;
    cfg.ram_mib = 256;
    cfg.ram_slots = 4;
    cfg.prefault_mib = 64;
    Harness h(cfg);
    h.seed_live(64, 70);

    h.rt->set_park_prefault_target(64, true, 0);
    CHECK(wait_prefault_ready(*h.rt));
    h.rt->finish_park_prefault(true);
    CHECK(h.rt->conversations->segment_pool().bytes() > 0);

    CHECK(h.rt->park_current(0, 0));
    CHECK(h.rt->conversations->size() == 1);
    CHECK(h.rt->conversations->bytes() > 0);

    h.seed_slot(0, 64, 75);
    CHECK(h.rt->pool_park(0, /*yield=*/false));
    CHECK(h.rt->conversations->size() == 2);
    CHECK(h.rt->conversations->slot_size() == 1);
}

void test_disk_tier_on_ram_off_with_untiered_off() {
    {
        // Single-slot park_current writes to disk without untiered RAM parking (both whole-image and streamed).
        for (const bool stream : {false, true}) {
            TempDir dir(stream ? "single_stream" : "single_image");
            HarnessCfg cfg;
            cfg.slots = 1;
            cfg.untiered = false;
            cfg.ram_mib = 0;
            cfg.disk_mib = 256;
            cfg.cache_dir = dir.path;
            cfg.can_stream = stream;
            Harness h(cfg);
            h.seed_live(64, stream ? 81 : 80);

            CHECK(h.rt->park_current(0, 0));
            CHECK(h.rt->conversations->size() == 0);
            CHECK(h.rt->conversations->slot_size() == 0);
            h.rt->disk.flush();
            CHECK(count_bcs_files(dir.path) == 1);
        }
    }
    {
        // Multi-slot pool_park with disk tier on, RAM tier off, untiered off, and prefault_mib > 0:
        // goes straight to disk, never parks in untiered RAM, and does not prematurely shed the warm prefault pool.
        TempDir dir("multi_disk_warm");
        HarnessCfg cfg;
        cfg.slots = 2;
        cfg.untiered = false;
        cfg.ram_mib = 0;
        cfg.disk_mib = 256;
        cfg.prefault_mib = 64;
        cfg.cache_dir = dir.path;
        cfg.can_stream = false;
        Harness h(cfg);
        h.seed_slot(1, 64, 90);

        h.rt->set_park_prefault_target(64, true, 1);
        CHECK(wait_prefault_ready(*h.rt));
        h.rt->finish_park_prefault(true);
        CHECK(h.rt->conversations->segment_pool().bytes() > 0);

        CHECK(h.rt->pool_park(1, /*yield=*/true));
        CHECK(h.rt->conversations->size() == 0);
        CHECK(h.rt->conversations->slot_size() == 0);
        CHECK(h.sessions[1]->save_park_cells_calls == 1);
        CHECK(h.sessions[1]->last_pool_had_bytes);
        h.rt->disk.flush();
        CHECK(count_bcs_files(dir.path) == 1);
    }
}

void test_edge_guards() {
    for (const bool untiered : {true, false}) {
        {
            HarnessCfg cfg;
            cfg.slots = 1;
            cfg.untiered = untiered;
            Harness h(cfg);
            h.rt->live.clear();
            h.rt->live_ok = true;
            CHECK(h.rt->park_current(0, 0));
            CHECK(h.total_captures() == 0);
            CHECK(h.rt->conversations->size() == 0);
        }
        {
            HarnessCfg cfg;
            cfg.slots = 1;
            cfg.untiered = untiered;
            cfg.min_tokens = 128;
            Harness h(cfg);
            h.seed_live(64, 110);
            CHECK(h.rt->park_current(0, 0));
            CHECK(h.total_captures() == 0);
            CHECK(h.rt->conversations->size() == 0);
        }
        {
            HarnessCfg cfg;
            cfg.slots = 1;
            cfg.untiered = untiered;
            cfg.prompt_cache = 0;
            cfg.prefault_mib = 64;
            Harness h(cfg);
            h.seed_live(64, 120);
            h.rt->set_park_prefault_target(64, true, 0);
            CHECK(!h.rt->park_pool_active());
            CHECK(h.rt->conversations->segment_pool().bytes() == 0);
        }
    }
}

}  // namespace

int main() {
    test_default_on_parks_and_prefaults();
    test_off_skips_single_slot_park();
    test_off_skips_prefault_both_modes();
    test_off_skips_pool_park_untiered_ram();
    test_ram_tier_on_unaffected_by_untiered_off();
    test_disk_tier_on_ram_off_with_untiered_off();
    test_edge_guards();
    if (g_fail) {
        std::printf("untiered_park_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("untiered_park_test: ok\n");
    return 0;
}
