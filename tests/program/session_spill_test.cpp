// tests/program/session_spill_test.cpp - SessionRuntime::spill_to_disk, park_current and restart restore across
// undersized disk write queues (CPU only): exercises pre-capture streaming, post-capture vector-capacity fallback,
// forced park modes, reopened ConversationStore verification, and continuation parity against the ample-queue control.
#include "session_runtime.hpp"
#include "park_checkpoints.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

constexpr int32_t kEos = 2;
constexpr uint64_t kIdentity = 0x5117ca5e004365ull;
constexpr size_t kLayers = 12;

uint64_t mix64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
    return h ^ (h >> 31);
}

void fill_state_bytes(uint8_t* dst, size_t n, uint64_t seed) {
    if (n >= sizeof(seed)) std::memcpy(dst, &seed, sizeof(seed));
    uint64_t s = seed;
    for (size_t i = sizeof(seed); i < n; ++i) {
        if ((i & 7u) == 0) s = mix64(s, i);
        dst[i] = (uint8_t) (s >> ((i & 7u) * 8));
    }
}

struct FakeSession final : basalt::model::ModelSession {
    bool can_stream = true;
    size_t run_bytes = 4096;
    size_t head_dim = 32;
    int save_cells_calls = 0;
    int cells_source_calls = 0;
    int64_t immutable_limit = -1;
    uint64_t prefix_read_bytes = 0;
    uint64_t prefix_read_bound = 0;
    int restore_calls = 0;
    int64_t last_restored_pos = 0;
    std::vector<int32_t> emitted;
    int video_groups = 0;

    bool reads_video() const override { return true; }
    basalt::model::Result encode_video(const std::string&, double, int, int,
                                      const std::function<VideoNext(const std::vector<float>&, int)>& put, int& groups,
                                      basalt::model::ImageGrid& grid, std::vector<double>& times) override {
        grid = {1, 1};
        for (int i = 0; i < 3; ++i) {
            auto& p = basalt::core::progress();
            CHECK(p.busy.load());
            const auto before = p.beats.load();
            CHECK(put({}, 0) == VideoNext::Go);
            CHECK(p.beats.load() == before);   // asking while the file is read is no progress
            CHECK(put({1.0f}, 1) == VideoNext::Go);
            CHECK(p.beats.load() > before);
            times.push_back(i);
            ++video_groups;
        }
        groups = video_groups;
        return {};
    }

    uint64_t acc_ = 0x9e3779b97f4a7c15ull;
    std::map<int64_t, uint64_t> acc_at_{{0, acc_}};
    std::array<std::vector<uint8_t>, kLayers> k_buf_{};
    std::array<std::vector<uint8_t>, kLayers> v_buf_{};

    size_t row_bytes() const { return head_dim * 2; }

    void write_cell(int64_t pos, int32_t tok) {
        if (pos < 0 || pos > 1000000) return;
        const size_t rb = row_bytes();
        const size_t end = (size_t) (pos + 1) * rb;
        for (size_t l = 0; l < kLayers; ++l) {
            if (k_buf_[l].size() < end) k_buf_[l].resize(end, 0);
            if (v_buf_[l].size() < end) v_buf_[l].resize(end, 0);
            uint64_t hk = mix64(acc_, ((uint64_t) pos << 8) | l);
            uint64_t hv = mix64(hk, (uint64_t) (uint32_t) tok ^ 0xa5a55a5aull);
            uint8_t* kp = k_buf_[l].data() + (size_t) pos * rb;
            uint8_t* vp = v_buf_[l].data() + (size_t) pos * rb;
            for (size_t j = 0; j < rb; ++j) {
                if ((j & 7u) == 0 && j > 0) {
                    hk = mix64(hk, j);
                    hv = mix64(hv, j);
                }
                kp[j] = (uint8_t) (hk >> ((j & 7u) * 8));
                vp[j] = (uint8_t) (hv >> ((j & 7u) * 8));
            }
        }
    }

    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    int64_t disk_min_tokens() const override { return 1; }
    bool streams_cells() const override { return can_stream; }
    size_t running_bytes() const override { return run_bytes; }
    size_t cells_bytes(int64_t positions) const override {
        return (size_t) positions * kLayers * row_bytes() * 2;
    }

    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& req) override {
        // Fold the chunk width into the running accumulator so a cold full-prompt prefill diverges from a restored
        // checkpoint continuation, matching batched GPU prefill vs restored suffix prefill.
        acc_ = mix64(acc_, (uint64_t) req.n_tokens * 0xd6e8feb86659fd93ull);
        for (int i = 0; i < req.n_tokens; ++i) {
            const int64_t p = req.pos + i;
            acc_ = mix64(acc_, ((uint64_t) p << 32) | (uint32_t) req.tokens[i]);
            acc_at_[p + 1] = acc_;
            write_cell(p, req.tokens[i]);
        }
        return {};
    }

    basalt::model::Result decode_window(const basalt::model::DecodeRequest& req) override {
        for (int i = 0; i < req.n_tokens; ++i) {
            const int64_t p = req.pos + i;
            acc_ = mix64(acc_, ((uint64_t) p << 32) | (uint32_t) req.tokens[i]);
            acc_at_[p + 1] = acc_;
            write_cell(p, req.tokens[i]);
        }
        if (req.next_token) {
            const size_t nbytes = (size_t) (req.pos + req.n_tokens) * row_bytes();
            uint64_t h = acc_;
            for (size_t i = 0; i < nbytes; i += 31) {
                h = mix64(h, k_buf_[0][i]);
                h = mix64(h, v_buf_[kLayers - 1][i]);
            }
            if (nbytes > 0) {
                h = mix64(h, k_buf_[0][nbytes - 1]);
                h = mix64(h, v_buf_[kLayers - 1][nbytes - 1]);
            }
            *req.next_token = 10 + (int32_t) (h % 900);
            emitted.push_back(*req.next_token);
        }
        return {};
    }

    basalt::model::Result running_state(int64_t pos, bool /*save*/, basalt::core::RunningState& s) override {
        uint64_t seed = acc_;
        if (const auto it = acc_at_.find(pos); it != acc_at_.end()) seed = it->second;
        s.head.resize(run_bytes);
        fill_state_bytes(s.head.data(), run_bytes, seed);
        return {};
    }

    basalt::model::Result running_restored(int64_t pos, const uint8_t* head) override {
        if (run_bytes < sizeof(uint64_t)) return {basalt::model::Status::Error, "short running state"};
        uint64_t seed = 0;
        std::memcpy(&seed, head, sizeof(seed));
        std::vector<uint8_t> expected(run_bytes);
        fill_state_bytes(expected.data(), run_bytes, seed);
        if (std::memcmp(expected.data(), head, run_bytes) != 0)
            return {basalt::model::Status::Error, "running state bytes corrupted"};
        acc_ = seed;
        acc_at_[pos] = seed;
        last_restored_pos = pos;
        return {};
    }

    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        ++save_cells_calls;
        const size_t nbytes = (size_t) positions * row_bytes();
        kv.clear();
        kv.reserve(kLayers);
        for (size_t l = 0; l < kLayers; ++l) {
            if (k_buf_[l].size() < nbytes || v_buf_[l].size() < nbytes)
                return {basalt::model::Status::Error, "KV cells shorter than positions"};
            basalt::core::ConversationKv layer;
            layer.format = 0;
            layer.cells = positions;
            layer.heads = 1;
            layer.head_dim = (int64_t) head_dim;
            layer.page_size = 1;
            layer.k.resize(nbytes);
            layer.v.resize(nbytes);
            layer.k.visit(0, nbytes, [&](uint8_t* dst, size_t c, size_t at) {
                std::memcpy(dst, k_buf_[l].data() + at, c);
                return true;
            });
            layer.v.visit(0, nbytes, [&](uint8_t* dst, size_t c, size_t at) {
                std::memcpy(dst, v_buf_[l].data() + at, c);
                return true;
            });
            kv.push_back(std::move(layer));
        }
        return {};
    }

    int64_t disk_immutable_cells(int64_t positions) const override {
        return immutable_limit >= 0 ? std::min(positions, immutable_limit) : positions;
    }

    basalt::model::Result cells_source(std::vector<basalt::core::ConversationKvSource>& kv, int64_t positions) override {
        if (!can_stream) return {basalt::model::Status::NotImplemented, "streaming disabled"};
        ++cells_source_calls;
        const uint64_t nbytes = (uint64_t) positions * row_bytes();
        kv.clear();
        kv.reserve(kLayers);
        for (size_t l = 0; l < kLayers; ++l) {
            if (k_buf_[l].size() < nbytes || v_buf_[l].size() < nbytes)
                return {basalt::model::Status::Error, "KV cells shorter than positions"};
            basalt::core::ConversationKvSource src;
            src.format = 0;
            src.cells = positions;
            src.heads = 1;
            src.head_dim = (int64_t) head_dim;
            src.page_size = 1;
            const auto make_reader = [this](const std::vector<uint8_t>& buf, uint64_t total) {
                basalt::core::ConversationBytes b;
                b.size = total;
                b.read = [this, &buf, total](uint64_t off, uint8_t* dst, uint64_t n) {
                    if (off > total || n > total - off) return false;
                    if (prefix_read_bound > 0 && off < prefix_read_bound)
                        prefix_read_bytes += std::min(n, prefix_read_bound - off);
                    std::memcpy(dst, buf.data() + off, (size_t) n);
                    return true;
                };
                return b;
            };
            src.parts[0] = make_reader(k_buf_[l], nbytes);
            src.parts[1] = make_reader(v_buf_[l], nbytes);
            kv.push_back(std::move(src));
        }
        return {};
    }

    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        if (positions < 0 || positions > 1000000 || kv.size() != kLayers) return {basalt::model::Status::Error, "wrong KV layer count"};
        ++restore_calls;
        last_restored_pos = positions;
        const size_t nbytes = (size_t) positions * row_bytes();
        for (size_t l = 0; l < kLayers; ++l) {
            k_buf_[l].resize(nbytes);
            v_buf_[l].resize(nbytes);
            if (!kv[l].k.read(k_buf_[l].data(), 0, nbytes) || !kv[l].v.read(v_buf_[l].data(), 0, nbytes))
                return {basalt::model::Status::Error, "failed reading restored KV buffer"};
        }
        return {};
    }

    basalt::model::Result restore_cells_read(const std::vector<basalt::core::ConversationKv>& shapes,
                                             basalt::core::ConversationKvRead& kv, int64_t positions) override {
        if (positions < 0 || positions > 1000000 || shapes.size() != kLayers || kv.layers() != kLayers)
            return {basalt::model::Status::Error, "wrong streamed KV layer count"};
        ++restore_calls;
        last_restored_pos = positions;
        const size_t nbytes = (size_t) positions * row_bytes();
        if (nbytes > (64u << 20)) return {basalt::model::Status::Error, "nbytes too large"};
        for (size_t l = 0; l < kLayers; ++l) {
            k_buf_[l].assign(nbytes, 0);
            v_buf_[l].assign(nbytes, 0);
        }
        std::string err;
        const bool ok = kv.read([&](size_t layer, int part, uint64_t off, const uint8_t* src, uint64_t n) {
            if (layer >= kLayers || (part != 0 && part != 1)) return false;
            auto& dst = part == 0 ? k_buf_[layer] : v_buf_[layer];
            if (off > dst.size() || n > dst.size() - off) return false;
            std::memcpy(dst.data() + off, src, (size_t) n);
            return true;
        }, err);
        return ok ? basalt::model::Result{} : basalt::model::Result{basalt::model::Status::Error, err};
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

using ParkMode = basalt::program::CommonOptions::ConversationParkMode;

struct EngineCfg {
    std::string cache_dir;
    int64_t disk_mib = 1024;
    int64_t queue_mib = 256;
    ParkMode mode = ParkMode::Auto;
    bool can_stream = true;
    bool park_before_exit = false;
    size_t head_dim = 32;
    size_t run_bytes = 4096;
    int64_t max_context = 4096;
};

struct EngineInstance {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err{};
    basalt::model::Started started{};
    FakeSession* sess = nullptr;
    std::unique_ptr<SessionRuntime> rt;

    explicit EngineInstance(const EngineCfg& cfg) {
        opts.max_context = cfg.max_context;
        opts.prompt_cache = 1;
        opts.conversation_cache_mib = 0;
        opts.conversation_cache_min_free_mib = 0;
        opts.ram_reserve_mib = 0;
        opts.conversation_cache_disk_min_tokens = 1;
        opts.conversation_cache_disk_mib = cfg.disk_mib;
        opts.conversation_cache_disk_queue_mib = cfg.queue_mib;
        opts.conversation_cache_park_mode = cfg.mode;
        opts.conversation_cache_dir = cfg.cache_dir;
        opts.eos_ids = {kEos};

        started.model = std::make_unique<FakeModel>();
        auto s = std::make_unique<FakeSession>();
        s->can_stream = cfg.can_stream;
        s->head_dim = cfg.head_dim;
        s->run_bytes = cfg.run_bytes;
        sess = s.get();
        started.sessions.push_back(std::move(s));

        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->policy.emplace(1, 0.03, false, false);
        rt->conversations.emplace(0, 4);
        rt->solo_slot = rt->admit_slot = -1;
        rt->check_pool = 4;
        rt->check_bytes = sess->running_bytes();
        if (cfg.disk_mib > 0 && !cfg.cache_dir.empty()) {
            std::string de;
            CHECK(rt->disk.open(cfg.cache_dir, kIdentity, (uint64_t) cfg.disk_mib << 20, de));
            rt->conversations->set_spill(true);
        }
    }

    std::vector<int32_t> run_gen(int max_new, const std::vector<int32_t>& prompt) {
        sess->emitted.clear();
        std::string cmd = "GEN " + std::to_string(max_new) + " temperature=0 ";
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (i > 0) cmd.push_back(',');
            cmd += std::to_string(prompt[i]);
        }
        rt->in_lines.push_back(std::move(cmd));
        CHECK(rt->dispatch() == Flow::next);
        CHECK(rt->live.size() == prompt.size() + (size_t) max_new - 1);
        CHECK(sess->emitted.size() == (size_t) max_new);
        return sess->emitted;
    }

    void quit() {
        rt->in_lines.push_back("QUIT");
        CHECK(rt->dispatch() == Flow::quit);
        CHECK(rt->shutdown() == 0);
    }
};

void remove_dir(const std::string& dir) {
    std::vector<basalt::platform::DirFile> files;
    if (basalt::platform::list_files(dir, files))
        for (const auto& f : files) basalt::platform::remove_file(dir + "/" + f.name);
    basalt::platform::remove_file(dir);
}

std::map<std::string, std::vector<uint8_t>> read_bcs_files(const std::string& dir) {
    std::map<std::string, std::vector<uint8_t>> out;
    std::vector<basalt::platform::DirFile> files;
    if (!basalt::platform::list_files(dir, files)) return out;
    for (const auto& f : files) {
        if (f.name.size() < 4 || f.name.substr(f.name.size() - 4) != ".bcs") continue;
        std::FILE* fp = basalt::platform::open_file_utf8(dir + "/" + f.name, "rb");
        CHECK(fp != nullptr);
        if (!fp) continue;
        std::vector<uint8_t> buf((size_t) f.bytes);
        if (!buf.empty()) CHECK(std::fread(buf.data(), 1, buf.size(), fp) == buf.size());
        std::fclose(fp);
        out.emplace(f.name, std::move(buf));
    }
    return out;
}

std::vector<int32_t> make_tokens(size_t count, int32_t seed) {
    std::vector<int32_t> out(count);
    for (size_t i = 0; i < count; ++i) out[i] = 20 + (int32_t) ((i * 37 + (size_t) seed) % 900);
    return out;
}

bool configure_park_current_overflow(EngineInstance& e) {
    e.rt->conversations.emplace(64u << 20, 4);
    e.rt->conversations->set_spill(true);
    e.rt->bs.resize(1);
    const size_t positions = e.rt->live.size();
    const auto chain = park_checkpoint_bytes(e.rt->checks, false);
    const size_t estimate = e.sess->running_bytes() + e.sess->cells_bytes((int64_t) positions) +
                            positions * sizeof(int32_t) + e.rt->live_imgs.size() * sizeof(ImgKey) + chain.image;
    constexpr uint64_t cap = 1ull << 20;
    CHECK(estimate <= cap);
    if (estimate > cap) return false;
    const auto reading = basalt::core::conversation_memory_reading(basalt::core::ConversationFloor{});
    CHECK(reading.has_value());
    if (!reading || reading->available <= estimate) return false;
    const auto guard = e.rt->guard_park_floor();
    const uint64_t guard_floor = std::max(guard.host, guard.cgroup);
    const uint64_t headroom = reading->available - estimate;
    CHECK(headroom > guard_floor);
    if (headroom <= guard_floor) return false;
    // Each admission samples available memory again. Leave room for concurrent loads between samples.
    // Only the prefault counter changes here, so the test need not allocate the simulated bytes.
    const uint64_t margin = (headroom - guard_floor) / 4;
    CHECK(margin != 0);
    if (margin == 0) return false;
    // The initial estimate admits with margin to spare. The later capture need is two margins larger: it refuses
    // only at the disk floor and still admits at the guard floor, selecting the later disk route without streaming yet.
    const uint64_t floor = reading->available - estimate - margin;
    e.rt->disk_floor = basalt::core::ConversationFloor::exact(floor);
    e.rt->park_prefault_inflight_.store(2 * margin);
    const auto ram_floor = basalt::core::ConversationFloor::combine(
        basalt::core::ConversationFloor::exact((uint64_t) e.rt->o.conversation_cache_min_free_mib << 20), e.rt->disk_floor);
    const bool initial = e.rt->capture_admit(estimate, ram_floor);
    const bool later_refused = !e.rt->capture_admit(estimate + 2 * margin, ram_floor);
    const bool guard_admits = e.rt->capture_admit(estimate + 2 * margin, guard);
    CHECK(initial && later_refused && guard_admits);
    return initial && later_refused && guard_admits;
}

struct RunOutcome {
    std::vector<int32_t> first_reply;
    std::vector<int32_t> follow_reply;
    int save_cells = 0;
    int cells_source = 0;
    size_t written = 0;
    size_t streamed = 0;
    int64_t reopened_tokens = 0;
    int restore_calls = 0;
    int64_t restored_pos = 0;
    std::map<std::string, std::vector<uint8_t>> bcs;
};

// Runs the restart fixture: 1,024 prompt IDs, 32 generated tokens, QUIT (or between-requests spill), reopens a fresh
// ConversationStore to verify saved contents, then starts a fresh SessionRuntime with the full 1,056-token prefix plus
// 128 new IDs and generates 32 continuation tokens.
RunOutcome run_restart_case(const std::string& dir, const EngineCfg& base,
                            const std::vector<int32_t>& prompt1024, const std::vector<int32_t>& extra128,
                            bool spill_between_requests = false, bool park_current_overflow = false) {
    remove_dir(dir);
    EngineCfg cfg = base;
    cfg.cache_dir = dir;
    RunOutcome r;
    {
        EngineInstance first(cfg);
        r.first_reply = first.run_gen(32, prompt1024);
        if (park_current_overflow) {
            if (configure_park_current_overflow(first)) CHECK(first.rt->park_current(0, 0));
            first.rt->disk.flush();
        } else if (spill_between_requests) {
            CHECK(first.rt->spill_to_disk(/*at_exit=*/false, 1) == 1);
            first.rt->disk.flush();
        } else {
            if (cfg.park_before_exit) {
                first.rt->conversations.emplace(16u << 20, 4);
                first.rt->conversations->set_spill(true);
                first.rt->bs.resize(1);
                (void) first.rt->park_idle_slot(-1);
                CHECK(first.rt->live.empty() && first.rt->conversations->size() == 1);
                CHECK(first.rt->disk.stats().written == 0);
            }
            first.quit();
        }
        r.save_cells = first.sess->save_cells_calls;
        r.cells_source = first.sess->cells_source_calls;
        if (first.rt->disk.enabled()) {
            const auto st = first.rt->disk.stats();
            r.written = st.written;
            r.streamed = st.streamed;
        }
    }

    std::vector<int32_t> follow = prompt1024;
    follow.insert(follow.end(), r.first_reply.begin(), r.first_reply.end());
    follow.insert(follow.end(), extra128.begin(), extra128.end());
    CHECK(follow.size() == 1024 + 32 + 128);

    if (cfg.disk_mib > 0) {
        r.bcs = read_bcs_files(dir);
        basalt::core::ConversationStore reopened;
        std::string err;
        CHECK(reopened.open(dir, kIdentity, (uint64_t) cfg.disk_mib << 20, err));
        const auto m = reopened.best(follow.data(), follow.size(), {}, /*adapter=*/0);
        r.reopened_tokens = m.tokens;
        if (m.tokens > 0) {
            basalt::core::SavedConversation loaded;
            CHECK(reopened.load(m, loaded, err));
            CHECK((int64_t) loaded.live.ids.size() == m.tokens);
            CHECK(std::equal(loaded.live.ids.begin(), loaded.live.ids.end(), follow.begin()));
            CHECK(loaded.live.state_a.size() == cfg.run_bytes);
            CHECK(loaded.kv.size() == kLayers);
            for (const auto& kv : loaded.kv) {
                CHECK(kv.cells == m.tokens);
                CHECK(kv.k.size() == (size_t) m.tokens * (size_t) cfg.head_dim * 2);
                CHECK(kv.v.size() == (size_t) m.tokens * (size_t) cfg.head_dim * 2);
            }
            CHECK(!loaded.checkpoints.empty());
        }
    }

    {
        EngineInstance second(cfg);
        r.follow_reply = second.run_gen(32, follow);
        r.restore_calls = second.sess->restore_calls;
        r.restored_pos = second.sess->last_restored_pos;
        second.quit();
    }
    remove_dir(dir);
    return r;
}

void test_idle_park(const std::string& dir, bool pool, bool integrated, ParkMode mode, int disk_mib, bool streamed,
                    size_t slots = 1) {
    remove_dir(dir);
    {
        EngineCfg cfg;
        cfg.cache_dir = dir;
        cfg.disk_mib = disk_mib;
        cfg.mode = mode;
        EngineInstance e(cfg);
        e.rt->integrated_gpu = integrated;
        e.rt->conversations.emplace(16u << 20, 4);
        e.rt->conversations->set_spill(e.rt->disk.enabled());
        e.run_gen(32, make_tokens(1024, 11));
        e.rt->bs.resize(slots);
        if (pool) CHECK(e.rt->pool_park(-1, false, nullptr));
        else (void) e.rt->park_idle_slot(-1);  // returns cells freed, zero for FakeSession
        CHECK(e.rt->live.empty());
        CHECK(e.rt->conversations->slot_size() == (streamed ? 0u : 1u));
        CHECK(e.sess->save_cells_calls == (streamed ? 0 : 1));
        if (streamed) {
            e.rt->disk.flush();
            CHECK(e.rt->disk.stats().streamed == 1);
        }
    }
    remove_dir(dir);
}

void test_idle_image_short_ram(const std::string& dir, bool pool, int queue_mib) {
    remove_dir(dir);
    {
        EngineCfg cfg;
        cfg.cache_dir = dir;
        cfg.mode = ParkMode::Image;
        cfg.queue_mib = queue_mib;
        EngineInstance e(cfg);
        e.rt->conversations.emplace(1u << 20, 4);
        e.rt->conversations->set_spill(true);
        e.run_gen(32, make_tokens(1024, 11));
        const auto live = e.rt->live;
        e.rt->bs.resize(1);
        const bool queues_image = pool && queue_mib > 0;
        if (pool) CHECK(e.rt->pool_park(-1, true) == queues_image);
        else (void) e.rt->park_idle_slot(-1);
        e.rt->disk.flush();
        CHECK(e.sess->cells_source_calls == 0);
        CHECK(e.sess->save_cells_calls == (queues_image ? 1 : 0));
        CHECK(e.rt->disk.stats().written == (queues_image ? 1u : 0u));
        CHECK(e.rt->disk.stats().streamed == 0);
        if (queues_image) CHECK(e.rt->live.empty());
        else CHECK(e.rt->live_ok && e.rt->live == live);
    }
    remove_dir(dir);
}

// The outgoing conversation's park with the RAM tier off: the writer's queue cap alone decides, and
// in auto mode a streamable model must reach the disk by streaming - the queue would drop its image.  A positive
// cap below the image's size refuses it exactly as a zero cap does.
void test_park_queue_refuses_streams(const std::string& dir, bool can_stream, int64_t queue_mib) {
    remove_dir(dir);
    {
        EngineCfg cfg;
        cfg.cache_dir = dir;
        cfg.disk_mib = 64;
        cfg.mode = ParkMode::Auto;
        cfg.queue_mib = queue_mib;
        cfg.can_stream = can_stream;
        EngineInstance e(cfg);
        e.run_gen(32, make_tokens(1024, 11));
        e.rt->bs.resize(1);
        CHECK(e.rt->park_current(0, 0));
        e.rt->disk.flush();
        const auto st = e.rt->disk.stats();
        if (can_stream) {
            CHECK(st.written == 1u && st.streamed == 1u);
            CHECK(e.sess->save_cells_calls == 0 && e.sess->cells_source_calls == 1);
        } else {
            CHECK(st.written == 0u && st.streamed == 0u);   // a copy-cells model's lever stays the queue cap
            CHECK(e.sess->save_cells_calls == 0 && e.sess->cells_source_calls == 0);
        }
    }
    remove_dir(dir);
}

// The same park with a RAM tier that admits the whole image: the queue cap - zero or merely smaller than the image -
// is not this park's route, so the RAM hit stands: nothing is captured for the queue and nothing is written from
// the session.
void test_park_ram_admits_keeps_ram(const std::string& dir, int64_t queue_mib) {
    remove_dir(dir);
    {
        EngineCfg cfg;
        cfg.cache_dir = dir;
        cfg.disk_mib = 64;
        cfg.mode = ParkMode::Auto;
        cfg.queue_mib = queue_mib;
        cfg.can_stream = true;
        EngineInstance e(cfg);
        e.run_gen(32, make_tokens(1024, 11));
        e.rt->bs.resize(1);
        e.rt->conversations.emplace(64u << 20, 4);
        e.rt->conversations->set_spill(true);
        CHECK(e.rt->park_current(0, 0));
        e.rt->disk.flush();
        const auto st = e.rt->disk.stats();
        CHECK(st.written == 0u && st.streamed == 0u);
        CHECK(e.rt->conversations->size() == 1u);
        CHECK(e.sess->save_cells_calls == 1 && e.sess->cells_source_calls == 0);
    }
    remove_dir(dir);
}

// A conversation leaving the slot for another one, at a queue cap below its size: the park goes to the RAM tier,
// and the RAM tier is what must hold it. Checked before the conversation is asked for again - the last one a slot
// ran can survive on its own, so a good ending alone would not show a park that never happened.
void test_second_conversation_parks_in_ram(const std::string& dir, int64_t queue_mib) {
    remove_dir(dir);
    {
        EngineCfg cfg;
        cfg.cache_dir = dir;
        cfg.disk_mib = 64;
        cfg.mode = ParkMode::Auto;
        cfg.queue_mib = queue_mib;
        cfg.can_stream = true;
        EngineInstance e(cfg);
        e.rt->conversations.emplace(64u << 20, 4);
        e.rt->conversations->set_spill(true);
        e.rt->bs.resize(1);
        const auto a = make_tokens(1024, 11);
        const auto reply_a = e.run_gen(32, a);
        const int64_t parked = (int64_t) e.rt->live.size();
        auto back = a;
        back.insert(back.end(), reply_a.begin(), reply_a.end());
        const auto extra = make_tokens(128, 7);
        back.insert(back.end(), extra.begin(), extra.end());
        e.run_gen(32, make_tokens(1024, 703));   // another prefix takes the slot: A's park is decided here
        CHECK(parked == 1055);
        CHECK(e.rt->conversations->size() == 1u);
        CHECK(e.rt->conversations->best(back, {}, 0).tokens == (size_t) parked);   // the whole conversation, reply included
        CHECK(e.rt->disk.stats().written == 0u);
        CHECK(e.sess->cells_source_calls == 0);
        e.run_gen(32, back);
        CHECK(e.sess->restore_calls == 1);
        CHECK(e.sess->last_restored_pos == parked);   // the whole parked conversation, the reply included
        CHECK(e.rt->disk.stats().written == 0u);
    }
    remove_dir(dir);
}

void test_pre_capture_queue_cap_spill_and_restart(const std::string& base_dir) {
    const auto prompt1024 = make_tokens(1024, 11);
    const auto extra128 = make_tokens(128, 703);

    // ~1.55 MiB KV snapshot at 1,056 tokens (12 layers * 128 B/tok), above both 0 and 1 MiB queue caps.
    EngineCfg base;
    base.head_dim = 32;
    base.run_bytes = 4096;

    // Ample-queue restore control (256 MiB queue, auto): queued image write + full restart restore.
    EngineCfg ctrl_cfg = base;
    ctrl_cfg.queue_mib = 256;
    ctrl_cfg.mode = ParkMode::Auto;
    const RunOutcome ctrl = run_restart_case(base_dir + "-ctrl", ctrl_cfg, prompt1024, extra128);
    CHECK(ctrl.save_cells == 1 && ctrl.cells_source == 0);
    CHECK(ctrl.written == 1 && ctrl.streamed == 0);
    CHECK(!ctrl.bcs.empty());
    CHECK(ctrl.reopened_tokens == 1023);
    CHECK(ctrl.restore_calls == 1 && ctrl.restored_pos == 1023);

    // Cold re-prefill (disk cache off) must diverge from the ample-queue restore control, proving output comparison
    // distinguishes a real disk restore from reading the whole prefix from scratch.
    EngineCfg cold_cfg = base;
    cold_cfg.disk_mib = 0;
    const RunOutcome cold = run_restart_case(base_dir + "-cold", cold_cfg, prompt1024, extra128);
    CHECK(cold.restore_calls == 0 && cold.restored_pos == 0);
    CHECK(cold.follow_reply != ctrl.follow_reply);

    // Auto with queue 0: streams from session, matches control .bcs byte-for-byte and control output token-for-token.
    EngineCfg auto0_cfg = base;
    auto0_cfg.queue_mib = 0;
    auto0_cfg.mode = ParkMode::Auto;
    const RunOutcome auto0 = run_restart_case(base_dir + "-auto0", auto0_cfg, prompt1024, extra128);
    CHECK(auto0.first_reply == ctrl.first_reply);
    CHECK(auto0.save_cells == 0 && auto0.cells_source == 1);
    CHECK(auto0.written == 1 && auto0.streamed == 1);
    CHECK(auto0.bcs == ctrl.bcs);
    CHECK(auto0.reopened_tokens == 1023 && auto0.restore_calls == 1 && auto0.restored_pos == 1023);
    CHECK(auto0.follow_reply == ctrl.follow_reply);

    // Auto with queue 1 MiB (< 1.55 MiB snapshot): streams from session and matches control byte-for-byte.
    EngineCfg auto1_cfg = base;
    auto1_cfg.queue_mib = 1;
    auto1_cfg.mode = ParkMode::Auto;
    const RunOutcome auto1 = run_restart_case(base_dir + "-auto1", auto1_cfg, prompt1024, extra128);
    CHECK(auto1.save_cells == 0 && auto1.cells_source == 1);
    CHECK(auto1.written == 1 && auto1.streamed == 1);
    CHECK(auto1.bcs == ctrl.bcs);
    CHECK(auto1.reopened_tokens == 1023 && auto1.restore_calls == 1 && auto1.restored_pos == 1023);
    CHECK(auto1.follow_reply == ctrl.follow_reply);

    // Forced stream with queue 0: streams from session and matches control byte-for-byte.
    EngineCfg stream0_cfg = base;
    stream0_cfg.queue_mib = 0;
    stream0_cfg.mode = ParkMode::Stream;
    const RunOutcome stream0 = run_restart_case(base_dir + "-stream0", stream0_cfg, prompt1024, extra128);
    CHECK(stream0.save_cells == 0 && stream0.cells_source == 1);
    CHECK(stream0.written == 1 && stream0.streamed == 1);
    CHECK(stream0.bcs == ctrl.bcs);
    CHECK(stream0.reopened_tokens == 1023 && stream0.restore_calls == 1 && stream0.restored_pos == 1023);
    CHECK(stream0.follow_reply == ctrl.follow_reply);

    // Between-requests spill_to_disk(false, 1) with queue 0 in auto: streams from session and restores identically.
    const RunOutcome between0 = run_restart_case(base_dir + "-between0", auto0_cfg, prompt1024, extra128,
                                                 /*spill_between_requests=*/true);
    CHECK(between0.save_cells == 0 && between0.cells_source == 1);
    CHECK(between0.written == 1 && between0.streamed == 1);
    CHECK(between0.bcs == ctrl.bcs);
    CHECK(between0.reopened_tokens == 1023 && between0.follow_reply == ctrl.follow_reply);

    // The session has released its cells. Only the RAM park can supply the restart.
    for (int cap : {0, 1, 256}) {
        EngineCfg cfg = base;
        cfg.queue_mib = cap;
        cfg.park_before_exit = true;
        const auto parked = run_restart_case(base_dir + "-park" + std::to_string(cap), cfg, prompt1024, extra128);
        CHECK(parked.save_cells == 1 && parked.cells_source == 0);
        CHECK(parked.streamed == (cap == 256 ? 0u : 1u));
        CHECK(parked.written == 1 && parked.bcs == ctrl.bcs);
        CHECK(parked.reopened_tokens == 1023 && parked.restore_calls == 1 && parked.restored_pos == 1023);
        CHECK(parked.follow_reply == ctrl.follow_reply);
    }

    // Forced image with queue 0: skips the save without streaming or capturing.
    EngineCfg image0_cfg = base;
    image0_cfg.queue_mib = 0;
    image0_cfg.mode = ParkMode::Image;
    const RunOutcome image0 = run_restart_case(base_dir + "-image0", image0_cfg, prompt1024, extra128);
    CHECK(image0.save_cells == 0 && image0.cells_source == 0);
    CHECK(image0.written == 0 && image0.streamed == 0 && image0.bcs.empty());
    CHECK(image0.reopened_tokens == 0 && image0.restore_calls == 0);
    CHECK(image0.follow_reply == cold.follow_reply);

    // An existing park still respects forced image mode and the disk budget.
    EngineCfg small_disk = auto0_cfg;
    small_disk.disk_mib = 1;
    for (auto cfg : {image0_cfg, small_disk}) {
        cfg.park_before_exit = true;
        const auto skipped = run_restart_case(base_dir + "-park-refused", cfg, prompt1024, extra128);
        CHECK(skipped.written == 0 && skipped.bcs.empty() && skipped.restore_calls == 0);
    }

    // Non-streaming model in auto with queue 0: skips the save cleanly.
    EngineCfg nostream_cfg = auto0_cfg;
    nostream_cfg.can_stream = false;
    const RunOutcome nostream = run_restart_case(base_dir + "-nostream0", nostream_cfg, prompt1024, extra128);
    CHECK(nostream.save_cells == 0 && nostream.cells_source == 0);
    CHECK(nostream.written == 0 && nostream.bcs.empty() && nostream.reopened_tokens == 0);
}

void test_post_capture_vector_capacity_fallback_and_restart(const std::string& base_dir) {
    const auto prompt1024 = make_tokens(1024, 97);
    const auto extra128 = make_tokens(128, 409);

    // Tune pre-capture snapshot at 1,056 live tokens + 1 turn checkpoint (1,023 tokens) to 128 bytes under 1 MiB:
    //   snapshot = run_bytes + cells_bytes(1056) + 1056*4 + (entry + 1023*4 + run_bytes) = 1,048,448 <= 1,048,576 (1 MiB)
    // SavedConversation::bytes() then adds 12 ConversationKv vector capacities (> 2 KiB),
    // pushing image.bytes() past 1 MiB after capture().
    EngineCfg base;
    base.head_dim = 16;          // 12 * 16 * 4 = 768 B/tok -> cells_bytes(1056) = 811,008 B
    constexpr size_t entry = sizeof(basalt::core::ConversationCheckpoint);
    base.run_bytes = 114562 - entry / 2;   // 2 * run_bytes + entry + 811,008 + 4,224 + 4,092 = 1,048,448 B (128 B below 1 MiB)

    EngineCfg ctrl_cfg = base;
    ctrl_cfg.queue_mib = 256;
    ctrl_cfg.mode = ParkMode::Auto;
    const RunOutcome ctrl = run_restart_case(base_dir + "-cap-ctrl", ctrl_cfg, prompt1024, extra128);
    CHECK(ctrl.save_cells == 1 && ctrl.cells_source == 0);
    CHECK(ctrl.written == 1 && ctrl.streamed == 0);
    CHECK(ctrl.reopened_tokens == 1023 && ctrl.restore_calls == 1);

    EngineCfg cold_cfg = base;
    cold_cfg.disk_mib = 0;
    const RunOutcome cold = run_restart_case(base_dir + "-cap-cold", cold_cfg, prompt1024, extra128);
    CHECK(cold.follow_reply != ctrl.follow_reply);

    // Auto with queue 1 MiB: pre-capture passes, capture() runs once, post-capture capacity check releases the image
    // and streams once from the session, matching the ample-queue control byte-for-byte and token-for-token.
    EngineCfg auto1_cfg = base;
    auto1_cfg.queue_mib = 1;
    auto1_cfg.mode = ParkMode::Auto;
    const RunOutcome auto1 = run_restart_case(base_dir + "-cap-auto1", auto1_cfg, prompt1024, extra128);
    CHECK(auto1.save_cells == 1 && auto1.cells_source == 1);
    CHECK(auto1.written == 1 && auto1.streamed == 1);
    CHECK(auto1.bcs == ctrl.bcs);
    CHECK(auto1.reopened_tokens == 1023 && auto1.restore_calls == 1 && auto1.restored_pos == 1023);
    CHECK(auto1.follow_reply == ctrl.follow_reply);

    // Forced image mode at the same edge never streams. The store keeps the conversation up to its checkpoint, and
    // without the live state past it the image fits the queue.
    EngineCfg image1_cfg = base;
    image1_cfg.queue_mib = 1;
    image1_cfg.mode = ParkMode::Image;
    const RunOutcome image1 = run_restart_case(base_dir + "-cap-image1", image1_cfg, prompt1024, extra128);
    CHECK(image1.save_cells == 1 && image1.cells_source == 0);
    CHECK(image1.written == 1 && image1.streamed == 0 && image1.bcs == ctrl.bcs);
    CHECK(image1.reopened_tokens == 1023 && image1.restore_calls == 1);
    CHECK(image1.follow_reply == ctrl.follow_reply);

    // The same post-capture overflow through park_current: RAM admits the estimate, the later disk route is forced by
    // admission, and auto must release the over-cap image and stream once. Forced image mode must not stream.
    const RunOutcome park_auto1 = run_restart_case(base_dir + "-cap-park-auto1", auto1_cfg, prompt1024, extra128,
                                                   false, true);
    CHECK(park_auto1.save_cells == 1 && park_auto1.cells_source == 1);
    CHECK(park_auto1.written == 1 && park_auto1.streamed == 1);
    CHECK(park_auto1.bcs == ctrl.bcs);
    CHECK(park_auto1.reopened_tokens == 1023 && park_auto1.restore_calls == 1 && park_auto1.restored_pos == 1023);
    CHECK(park_auto1.follow_reply == ctrl.follow_reply);

    const RunOutcome park_image1 = run_restart_case(base_dir + "-cap-park-image1", image1_cfg, prompt1024, extra128,
                                                    false, true);
    CHECK(park_image1.save_cells == 1 && park_image1.cells_source == 0);
    CHECK(park_image1.written == 1 && park_image1.streamed == 0 && park_image1.bcs == ctrl.bcs);
    CHECK(park_image1.reopened_tokens == 1023 && park_image1.restore_calls == 1);
    CHECK(park_image1.follow_reply == ctrl.follow_reply);
}

void test_refused_park_keeps_superseded_prefix(bool oversized) {
    EngineCfg cfg;
    cfg.disk_mib = 0;
    cfg.run_bytes = 4097;
    EngineInstance e(cfg);
    e.rt->o.conversation_cache_min_tokens = 0;
    // The snapshot either exceeds the cache budget or fits it but cannot meet the host floor.
    if (!oversized) e.rt->o.conversation_cache_min_free_mib = 1LL << 30;
    e.rt->conversations.emplace(oversized ? 4096 : 65536, 4);
    e.rt->bs.resize(1);

    basalt::core::SavedConversation prefix;
    prefix.live.ids = {1, 2, 3, 4};
    prefix.checkpoints.push_back(prefix.live);
    e.rt->conversations->put_slot(std::move(prefix), 4);

    basalt::core::SavedConversation other;
    other.live.ids = {9, 8, 7};
    e.rt->conversations->put_slot(std::move(other), 4);

    basalt::core::ConversationCheckpoint cp;
    cp.ids = {1, 2, 3, 4};
    e.rt->live = {1, 2, 3, 4, 5};
    e.rt->live_ok = true;
    e.rt->checks = {cp};

    CHECK(!e.rt->park_idle_slot(-1));
    CHECK(e.rt->conversations->superseded() == 0);
    CHECK(e.rt->conversations->best(std::vector<int32_t>{1, 2, 3, 4, 5}, {}, 0).tokens == 4);
    CHECK(e.rt->conversations->best(std::vector<int32_t>{9, 8, 7, 6}, {}, 0).tokens == 3);
    CHECK(e.rt->live.size() == 5);
}

void test_streamed_repark_skips_prefix_blocks(const std::string& base_dir) {
    const std::string dir = base_dir + "-repark-prefix";
    remove_dir(dir);
    const auto prompt1 = make_tokens(4500, 17);
    auto prompt2 = prompt1;
    const auto extra = make_tokens(600, 91);
    prompt2.insert(prompt2.end(), extra.begin(), extra.end());
    EngineCfg cfg;
    cfg.cache_dir = dir;
    cfg.disk_mib = 256;
    cfg.queue_mib = 0;
    cfg.mode = ParkMode::Stream;
    cfg.max_context = 8192;
    {
        EngineInstance e(cfg);
        e.rt->conversations.emplace(0, 0);
        e.sess->prefix_read_bound = (uint64_t) basalt::core::ConversationStore::kBlockCells * e.sess->row_bytes();
        // Turn 1: cold write reads block 0 from session cells_source.
        e.opts.batch = 1;
        e.rt->bs.resize(1);
        e.run_gen(16, prompt1);
        CHECK(e.rt->pool_park(-1, false, nullptr));
        CHECK(e.rt->disk.stats().streamed == 1);
        CHECK(e.sess->prefix_read_bytes > 0);
        // Turn 2: restore from disk, extend past block 0, re-park streamed: block 0 must skip cells_source reads.
        e.sess->prefix_read_bytes = 0;
        e.run_gen(16, prompt2);
        CHECK(e.sess->last_restored_pos >= (int64_t) prompt1.size() - 1);
        CHECK(e.rt->pool_park(-1, false, nullptr));
        CHECK(e.rt->disk.stats().streamed == 2);
        CHECK(e.sess->prefix_read_bytes == 0);
        // Fail-closed: disk_immutable_cells() == 0 forces full block 0 read on re-park.
        e.sess->immutable_limit = 0;
        e.sess->prefix_read_bytes = 0;
        auto prompt3 = prompt2;
        const auto more = make_tokens(128, 131);
        prompt3.insert(prompt3.end(), more.begin(), more.end());
        e.run_gen(16, prompt3);
        CHECK(e.rt->pool_park(-1, false, nullptr));
        CHECK(e.rt->disk.stats().streamed == 3);
        CHECK(e.sess->prefix_read_bytes > 0);
        e.quit();
    }
    // Reopen fresh store and verify the skipped-prefix turn-2/3 disk snapshot restores cleanly.
    {
        EngineInstance check(cfg);
        check.run_gen(8, prompt2);
        CHECK(check.sess->last_restored_pos >= (int64_t) prompt2.size() - 1);
        check.quit();
    }
    remove_dir(dir);
}

}  // namespace

int main() {
    const auto path = std::filesystem::temp_directory_path() /
                      ("basalt-session-spill-test-" + std::to_string((long long) basalt::platform::process_id()));
    const auto utf8_path = path.u8string();
    const std::string base_dir(utf8_path.begin(), utf8_path.end());

    // Model-owned video encoders report progress through the group writer.
    {
        EngineInstance e(EngineCfg{});
        const auto output = base_dir + ".part";
        std::ostringstream cmd;
        cmd << "ENCV input.vid " << std::quoted(output);
        e.rt->in_lines.push_back(cmd.str());
        CHECK(e.rt->dispatch() == Flow::next);
        CHECK(e.sess->video_groups == 3);
        CHECK(!basalt::core::progress().busy.load());
        CHECK(basalt::platform::remove_file(output));
        e.quit();
    }
    test_pre_capture_queue_cap_spill_and_restart(base_dir);
    test_post_capture_vector_capacity_fallback_and_restart(base_dir);
    test_streamed_repark_skips_prefix_blocks(base_dir);
    // both a zero and a positive-but-undersized queue cap: the image is ~1.5 MiB, so both refuse it
    test_park_queue_refuses_streams(base_dir + "-parkq", true, 0);
    test_park_queue_refuses_streams(base_dir + "-parkq", true, 1);
    test_park_queue_refuses_streams(base_dir + "-parkq", false, 0);
    test_park_queue_refuses_streams(base_dir + "-parkq", false, 1);
    test_park_ram_admits_keeps_ram(base_dir + "-parkq-ram", 0);
    test_park_ram_admits_keeps_ram(base_dir + "-parkq-ram", 1);
    test_second_conversation_parks_in_ram(base_dir + "-parkab", 0);
    test_second_conversation_parks_in_ram(base_dir + "-parkab", 1);
    test_refused_park_keeps_superseded_prefix(true);
    test_refused_park_keeps_superseded_prefix(false);
    for (bool pool : {false, true}) {
        const auto dir = base_dir + "-idle";
        test_idle_park(dir, pool, true, ParkMode::Auto, 128, true);
        test_idle_park(dir, pool, false, ParkMode::Auto, 128, false);
        test_idle_park(dir, pool, true, ParkMode::Image, 128, false);
        test_idle_park(dir, pool, true, ParkMode::Stream, 0, false);
        test_idle_park(dir, pool, true, ParkMode::Auto, 1, false);  // refused before writing
        test_idle_park(dir, pool, false, ParkMode::Auto, 0, false, /*slots=*/0);  // an engine without batch slots
        test_idle_image_short_ram(dir, pool, 0);
    }
    test_idle_image_short_ram(base_dir + "-idle", true, 256);

    if (g_fail) {
        std::printf("session_spill_test: FAIL (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("session_spill_test: PASS\n");
    return 0;
}
