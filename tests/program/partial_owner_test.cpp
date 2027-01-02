// tests/program/partial_owner_test.cpp - a prompt read that gave way (BYIELD) and the request it waits for (CPU only):
// the KV pool does not offer the slot while that request holds its prompt, under its own handle or a new one after a
// wait for room, and a PFREE of another prompt or of none leaves it waiting. Once the server frees the request's
// prompt (the client left), the part read is an idle conversation the pool and the idle expiry may take, even when
// newer prompts had pushed that prompt out. A request the pool cannot back beside a read that gave way takes the cells
// that read has not reached, then the read's own; it is refused only when the pool cannot hold it alone.
#include "session_runtime.hpp"

#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct FakeSession final : basalt::model::ModelSession {
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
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

/// A pool of `room` positions; each session backs its cells from it.
struct FakePool {
    int64_t room = 0;
    std::vector<int64_t> backed;
    int64_t used_beside(int b) const {
        int64_t n = 0;
        for (int i = 0; i < (int) backed.size(); ++i) n += i == b ? 0 : backed[(size_t) i];
        return n;
    }
};

struct PoolSession final : basalt::model::ModelSession {
    FakePool& pool;
    int slot;
    PoolSession(FakePool& p, int b) : pool(p), slot(b) {}
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    basalt::model::Result kv_back(int64_t positions) override {
        int64_t& mine = pool.backed[(size_t) slot];
        if (pool.used_beside(slot) + positions > pool.room) return {basalt::model::Status::Refused, "no room"};
        mine = std::max(mine, positions);
        return {};
    }
    void kv_trim(int64_t positions) override {
        pool.backed[(size_t) slot] = std::min(pool.backed[(size_t) slot], positions);
    }
    int kv_fits_after(int64_t positions, const basalt::model::ModelSession& freed) override {
        const int64_t gone = pool.backed[(size_t) static_cast<const PoolSession&>(freed).slot];
        return pool.used_beside(slot) - gone + positions <= pool.room;
    }
    std::string kv_pool_line() const override { return "slot backs " + std::to_string(pool.backed[(size_t) slot]); }
};

/// Slot 1 holds a read of `total` tokens that gave way at `read`, its whole prompt backed; a request asks for slot 0.
struct PoolHarness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    FakePool pool;
    basalt::model::Started started;
    std::unique_ptr<SessionRuntime> rt;

    PoolHarness(int64_t room, int64_t read, int64_t total) {
        opts.batch = 3;
        opts.max_context = 1000;
        opts.conversation_cache_mib = 0;
        opts.conversation_cache_slots = 0;
        opts.conversation_cache_min_tokens = 100000;   // a conversation that leaves VRAM is dropped: no cells to copy here
        pool.room = room;
        pool.backed = {0, total, 0};
        started.model = std::make_unique<FakeModel>();
        for (int b = 0; b < 3; ++b) started.sessions.push_back(std::make_unique<PoolSession>(pool, b));
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->bs.resize(3);
        gave_way(1, read, total);
    }

    void gave_way(int b, int64_t read, int64_t total) {
        Runtime::BSlot& sl = rt->bs[(size_t) b];
        sl.cached = sl.partial = sl.partial_from0 = true;
        sl.ids.assign((size_t) read, b);
        sl.partial_prompt.assign((size_t) total, b);
        sl.partial_owner = rt->hold_prompt({sl.partial_prompt, false});
        pool.backed[(size_t) b] = total;
    }

    bool admit(int b, int64_t positions) { return rt->pool_admit(b, positions).ok(); }
};

void test_a_request_takes_the_cells_a_read_has_not_reached() {
    PoolHarness h(/*room=*/500, /*read=*/200, /*total=*/470);
    CHECK(h.admit(0, 230));
    CHECK(h.rt->bs[1].partial && h.rt->bs[1].cached);   // the read waits on, its part in VRAM
    CHECK(h.pool.backed[1] == 200);
    CHECK(h.pool.backed[0] == 230);
}

void test_a_read_keeps_its_cells_while_the_pool_has_room() {
    PoolHarness h(/*room=*/800, /*read=*/200, /*total=*/470);
    CHECK(h.admit(0, 230));
    CHECK(h.rt->bs[1].partial);
    CHECK(h.pool.backed[1] == 470);
}

void test_a_part_read_leaves_when_nothing_runs() {
    PoolHarness h(/*room=*/500, /*read=*/400, /*total=*/470);
    CHECK(h.admit(0, 230));
    CHECK(!h.rt->bs[1].partial && !h.rt->bs[1].cached);
    CHECK(h.pool.backed[1] == 0);
}

void test_a_part_read_stays_while_a_slot_runs() {
    PoolHarness h(/*room=*/500, /*read=*/200, /*total=*/400);
    h.rt->bs[2].active = true;
    h.rt->bs[2].p = 100;
    h.pool.backed[2] = 100;
    CHECK(!h.admit(0, 230));   // it waits: slot 2's end gives room back
    CHECK(h.rt->bs[1].partial && h.rt->bs[1].cached);
    CHECK(h.pool.backed[1] == 200);
}

void test_two_reads_that_gave_way_do_not_block_each_other() {
    PoolHarness h(/*room=*/500, /*read=*/300, /*total=*/470);
    h.pool.backed[1] = 300;
    h.gave_way(0, 200, 220);
    h.pool.backed[0] = 200;
    CHECK(h.admit(1, 470));   // the longer read goes on: the other's part leaves
    CHECK(h.rt->bs[1].partial);                // its own part is still its own
    CHECK(!h.rt->bs[0].cached);
}

void test_a_prompt_over_the_pool_is_refused() {
    PoolHarness h(/*room=*/500, /*read=*/200, /*total=*/470);
    CHECK(!h.admit(0, 600));
    CHECK(h.pool.backed[0] == 0);
}

struct MediaYieldSession final : basalt::model::ModelSession {
    bool as_text = false;
    bool mixed = false;
    int grid = 128;
    int first_grid = 0;
    int mixed_rows = 128;
    int img_calls = 0;
    static constexpr int64_t kWindow = 16;   // window width including the current row
    bool leaves_rows = false;   // a read's rows are whole only from one window before its stop
    int64_t whole_from = 0;
    std::function<void()> on_image;
    std::vector<std::pair<int64_t, int>> chunks;
    std::function<void(int64_t, int)> on_chunk;

    int prefill_window_rows() const override { return grid; }
    int prefill_alone_rows() const override { return grid; }
    int prefill_alone_first_rows() const override { return first_grid; }
    bool prefill_pictures_as_text() const override { return as_text; }
    bool prefill_mixed_images() const override { return mixed; }
    int prefill_mixed_chunk_rows() const override { return mixed_rows; }
    basalt::model::Result prefill_embeddings(const float*, int, int64_t, basalt::model::ImageGrid,
                                             const basalt::model::PrefillCallbacks&) override {
        ++img_calls;
        if (on_image) on_image();
        return {};
    }
    bool can_resume(int64_t pos, int64_t stop) const override {
        return pos == 0 || pos >= whole_from || stop - kWindow >= whole_from;
    }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& pr) override {
        const int64_t stop = pr.pos + pr.n_tokens + std::max<int64_t>(pr.rows_after, 0);
        CHECK(can_resume(pr.pos, stop));
        if (leaves_rows) whole_from = std::max<int64_t>(stop - kWindow, 0);
        chunks.emplace_back(pr.pos, pr.n_tokens);
        if (on_chunk) on_chunk(pr.pos, pr.n_tokens);
        return {};
    }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
};

struct MediaYieldHarness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    MediaYieldSession* s0 = nullptr;
    std::unique_ptr<SessionRuntime> rt;
    std::string manifest_path;
    uint64_t owner = 0;

    MediaYieldHarness(bool as_text, bool mixed, int64_t img_at, int img_rows, int64_t total_tokens, const char* tag) {
        opts.batch = 2;
        opts.prompt_cache = 1;
        opts.max_context = 4096;
        opts.image_pad_id = 999;
        opts.vision = true;
        auto m = std::make_unique<FakeModel>();
        m->d.n_embd = 4;
        m->d.n_vocab = 1024;
        started.model = std::move(m);
        for (int i = 0; i < 2; ++i) {
            auto s = std::make_unique<MediaYieldSession>();
            s->as_text = as_text;
            s->mixed = mixed;
            if (i == 0) s0 = s.get();
            started.sessions.push_back(std::move(s));
        }
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        CHECK(rt->init_before_input() == 0);
        Block b;
        b.n_rows = img_rows;
        b.rows = std::make_shared<std::vector<float>>((size_t) img_rows * 4, 1.0f);
        b.hash = 0x12345678ull;
        const std::string handle = rt->media_cache.put(std::move(b));
        manifest_path = (std::filesystem::temp_directory_path() / (std::string("basalt_media_yield_") + tag + ".svm")).string();
        if (std::FILE* fo = basalt::platform::open_file_utf8(manifest_path, "wb")) {
            const std::string body = "SVM1\n" + handle + "\n";
            std::fwrite(body.data(), 1, body.size(), fo);
            std::fclose(fo);
        }
        std::vector<int32_t> ids((size_t) total_tokens, 10);
        for (int i = 0; i < img_rows; ++i) ids[(size_t) (img_at + i)] = 999;
        owner = rt->hold_prompt({ids, true});
    }

    ~MediaYieldHarness() {
        std::error_code ec;
        std::filesystem::remove(manifest_path, ec);
    }

    Flow run_bgeni(int slot = 0) {
        rt->admit_slot = slot;
        rt->admit_max_new = 4;
        rt->line = "GENI 1 " + manifest_path + " #" + std::to_string(owner);
        SessionRequest req(*rt);
        return req.execute();
    }
};

void test_media_yield_text_after_image() {
    MediaYieldHarness h(/*as_text=*/false, /*mixed=*/false, /*img_at=*/2, /*img_rows=*/2, /*total=*/512, "text");
    bool sent = false;
    h.s0->on_chunk = [&](int64_t pos, int) {
        if (!sent && pos >= 4) {
            sent = true;
            std::lock_guard<std::mutex> lk(h.rt->in_mu);
            h.rt->in_lines.push_back("BYIELD 0");
        }
    };
    CHECK(h.run_bgeni(0) == Flow::next);
    CHECK(h.s0->img_calls == 1);
    CHECK(h.rt->bs[0].partial && h.rt->bs[0].cached);
    CHECK(h.rt->bs[0].ids.size() == 128);
    CHECK(h.rt->bs[0].imgs.size() == 1 && h.rt->bs[0].imgs[0].start == 2);

    // Resume without BYIELD: must skip the already-read image and continue from 128.
    h.s0->chunks.clear();
    h.s0->on_chunk = {};
    CHECK(h.run_bgeni(0) == Flow::next);
    CHECK(h.s0->img_calls == 1);
    CHECK(!h.s0->chunks.empty() && h.s0->chunks.front().first == 128);
    CHECK(!h.rt->bs[0].partial);
}

void test_media_yield_after_image_checkpoint() {
    MediaYieldHarness h(/*as_text=*/false, /*mixed=*/true, /*img_at=*/2, /*img_rows=*/2, /*total=*/512, "after_img");
    bool sent = false;
    h.s0->on_chunk = [&](int64_t pos, int) {
        if (!sent && pos == 0) {
            sent = true;
            std::lock_guard<std::mutex> lk(h.rt->in_mu);
            h.rt->in_lines.push_back("BYIELD 0");
        }
    };
    CHECK(h.run_bgeni(0) == Flow::next);
    CHECK(h.rt->bs[0].partial && h.rt->bs[0].ids.size() == 4);
    CHECK(h.rt->bs[0].imgs.size() == 1 && h.rt->bs[0].imgs[0].start == 2);
}

void test_media_yield_mixed_images() {
    // Two images ([2, 4) and [400, 402)) put media_at at 402 so coalesce_mixed must cap its span at mixed_rows (128).
    MediaYieldHarness h(/*as_text=*/false, /*mixed=*/true, /*img_at=*/2, /*img_rows=*/2, /*total=*/512, "mixed");
    Block b2;
    b2.n_rows = 2;
    b2.rows = std::make_shared<std::vector<float>>(8, 2.0f);
    b2.hash = 0x87654321ull;
    const std::string h2 = h.rt->media_cache.put(std::move(b2));
    if (std::FILE* fo = basalt::platform::open_file_utf8(h.manifest_path, "ab")) {
        const std::string extra = h2 + "\n";
        std::fwrite(extra.data(), 1, extra.size(), fo);
        std::fclose(fo);
    }
    std::vector<int32_t> ids(512, 10);
    ids[2] = ids[3] = ids[400] = ids[401] = 999;
    h.owner = h.rt->hold_prompt({ids, true});
    bool sent = false;
    h.s0->on_chunk = [&](int64_t pos, int) {
        if (!sent && pos == 0) {
            sent = true;
            std::lock_guard<std::mutex> lk(h.rt->in_mu);
            h.rt->in_lines.push_back("BYIELD 0");
        }
    };
    CHECK(h.run_bgeni(0) == Flow::next);
    CHECK(h.s0->chunks.size() == 1 && h.s0->chunks[0].first == 0 && h.s0->chunks[0].second == 128);
    CHECK(h.rt->bs[0].partial && h.rt->bs[0].ids.size() == 128);
    CHECK(h.rt->bs[0].imgs.size() == 1 && h.rt->bs[0].imgs[0].start == 2);
}

void test_media_yield_skips_mid_image_boundary() {
    // Picture covers [120, 136), straddling the 128-token grid boundary under prefill_pictures_as_text().
    MediaYieldHarness h(/*as_text=*/true, /*mixed=*/false, /*img_at=*/120, /*img_rows=*/16, /*total=*/512, "straddle");
    bool sent = false;
    h.s0->on_chunk = [&](int64_t pos, int) {
        if (!sent && pos == 0) {
            sent = true;
            std::lock_guard<std::mutex> lk(h.rt->in_mu);
            h.rt->in_lines.push_back("BYIELD 0");
        }
    };
    CHECK(h.run_bgeni(0) == Flow::next);
    CHECK(h.rt->bs[0].partial && h.rt->bs[0].ids.size() == 256);
    CHECK(h.rt->bs[0].imgs.size() == 1 && h.rt->bs[0].imgs[0].start == 120);
}

void test_a_picture_after_a_part_keeps_its_limit() {
    // With a short window: text read toward 511 gives way at 128 and its request goes. A prompt with a picture at [128, 144) goes on from there and
    // gives way right after the picture: what follows still has to end at 511 or later.
    for (const bool longer : {false, true}) {
        MediaYieldHarness h(/*as_text=*/false, /*mixed=*/false, /*img_at=*/128, /*img_rows=*/16, /*total=*/512, "after_part");
        h.s0->leaves_rows = true;
        const auto yield = [&] {
            std::lock_guard<std::mutex> lk(h.rt->in_mu);
            h.rt->in_lines.push_back("BYIELD 0");
        };
        const auto text = h.rt->hold_prompt({std::vector<int32_t>(512, 10), false});
        h.s0->on_chunk = [&](int64_t, int) { yield(); };
        h.rt->admit_slot = 0;
        h.rt->admit_max_new = 4;
        h.rt->line = "GEN 1 #" + std::to_string(text);
        {
            SessionRequest req(*h.rt);
            CHECK(req.execute() == Flow::next);
        }
        CHECK(h.rt->bs[0].partial && h.rt->bs[0].ids.size() == 128 && h.s0->whole_from == 495);
        h.rt->prompt_command("PFREE " + std::to_string(text));
        h.s0->on_chunk = {};
        h.s0->on_image = yield;
        h.s0->chunks.clear();
        CHECK(h.run_bgeni(0) == Flow::next);
        CHECK(h.s0->img_calls == 1 && h.s0->chunks.empty());
        CHECK(h.rt->bs[0].partial && h.rt->bs[0].ids.size() == 144 && h.s0->whole_from == 495);
        h.s0->on_image = {};
        if (!longer) {
            std::vector<int32_t> next(h.rt->bs[0].ids);
            next.push_back(10);
            h.rt->prompt_command("PFREE " + std::to_string(h.owner));
            h.owner = h.rt->hold_prompt({next, true});
        }
        CHECK(h.run_bgeni(0) == Flow::next);
        CHECK(!h.s0->chunks.empty() && h.s0->chunks.front().first == (longer ? 144 : 0));
        CHECK(h.s0->img_calls == (longer ? 1 : 2));
    }
}

}  // namespace

void test_first_solo_part_keeps_its_yield_boundary() {
    MediaYieldHarness h(/*as_text=*/false, /*mixed=*/false, /*img_at=*/400, /*img_rows=*/2, /*total=*/512, "first_grid");
    h.s0->first_grid = 64;   // alone grid stays 128; the first solo part ends at 64
    bool sent = false;
    h.s0->on_chunk = [&](int64_t pos, int) {
        if (!sent && pos == 0) {
            sent = true;
            std::lock_guard<std::mutex> lk(h.rt->in_mu);
            h.rt->in_lines.push_back("BYIELD 0");
        }
    };
    CHECK(h.run_bgeni(0) == Flow::next);
    CHECK(h.rt->bs[0].partial && h.rt->bs[0].ids.size() == 64);
    CHECK(!h.s0->chunks.empty() && h.s0->chunks.front().first == 0 && h.s0->chunks.front().second == 64);
}

int main() {
    test_a_request_takes_the_cells_a_read_has_not_reached();
    test_a_read_keeps_its_cells_while_the_pool_has_room();
    test_a_part_read_leaves_when_nothing_runs();
    test_a_part_read_stays_while_a_slot_runs();
    test_two_reads_that_gave_way_do_not_block_each_other();
    test_a_prompt_over_the_pool_is_refused();
    test_released_when_its_request_leaves();
    test_kept_while_its_request_holds_the_prompt();
    test_released_when_its_prompt_was_pushed_out();
    test_media_yield_text_after_image();
    test_media_yield_after_image_checkpoint();
    test_media_yield_mixed_images();
    test_media_yield_skips_mid_image_boundary();
    test_a_picture_after_a_part_keeps_its_limit();
    test_first_solo_part_keeps_its_yield_boundary();
    if (g_fail) return 1;
    std::printf("partial_owner_test: ok\n");
    return 0;
}
