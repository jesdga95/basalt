// tests/program/respell_bound_test.cpp - Request::respell_prompt against the cells the admission backed (CPU only):
// a held spelling whose grown prompt runs past admit_backed is refused - the read writes K/V up to the grown length
// and backs nothing of its own - and a shorter spelling that stays within the cells stands in its place.
#include "state.hpp"
#include "request.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <cstdio>
#include <filesystem>
#include <functional>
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
    int trim_zero_calls = 0;
    void kv_trim(int64_t pos) override { if (pos == 0) ++trim_zero_calls; }
    bool pool_short = false;   // kv_back refuses
    basalt::model::Result kv_back(int64_t) override {
        if (pool_short) return {basalt::model::Status::Refused, "the KV pool has no room"};
        return {};
    }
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
    int64_t slot_ctx = 4096;
    std::function<bool(int, const ConvCheckpoint*, std::string&)> on_copy;
    bool copy_from_slot(int s, const ConvCheckpoint* ck, std::string& e) override { return on_copy ? on_copy(s, ck, e) : false; }
    int64_t slot_context(int) const override { return slot_ctx; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool solo0 = false;
    bool slot0_solo() const override { return solo0; }
    bool enc_command(const std::string&) override { return true; }
    size_t spill_to_disk(bool, size_t) override { return 0; }
    bool park_idle_engine(std::string&) override { return false; }
    int64_t disk_min_tokens() const override { return 0; }
    int last_slot_session = -99;
    int min_slot_session = 0;
    basalt::model::ModelSession& slot_session(int b) override {
        last_slot_session = b;
        if (b < min_slot_session) min_slot_session = b;
        return sess;
    }
};

struct TestRequest final : Request {
    using Request::Request;
    using Request::prepare_prompt;
    using Request::respell_prompt;
    using Request::restore;
    using Request::leave_in_slot;
    using Request::geni;
    using Request::ppl;
    using Request::ids;
    using Request::ids32;
    using Request::n;
    using Request::req_reply;
    using Request::reply_drawn;
    using Request::req_adapter;
    using Request::max_new;
    using Request::resume;
    using Request::resumed_partial;
    using Request::resumed_from0;
    using Request::resumed_chunk;
    int place_calls = 0;
    void place_media() override { ++place_calls; }
    std::function<Flow()> on_admit;
    std::function<bool(const ConvCheckpoint&)> on_mount;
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
    bool checkpoint_mount(const ConvCheckpoint& c) override { return on_mount ? on_mount(c) : true; }
};

// The request as restore() leaves it before the respell: the prompt in both views, its own current ids.
struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err_s;
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv;
    // A compiler can give every case its own stack slot. Keep the large runtime off the Windows thread stack.
    std::unique_ptr<TestRuntime> runtime;
    TestRuntime& rt;
    TestRequest req;
    explicit Harness(const std::vector<int32_t>& prompt, int64_t backed, int64_t vocab = 0)
        : nv(vocab), runtime(std::make_unique<TestRuntime>(opts, model_file, err_s, nv, pv)), rt(*runtime), req(rt) {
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
        s.adapter = 0;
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
    {   // A longer spelling before the first image shifts both image positions and preserves their hashes.
        Harness h({10, 11, 3, 4, 5, 4, 6}, 8);
        h.opts.image_pad_id = 4;
        h.req.geni = true;
        h.rt.req_imgs = {{3, 42}, {5, 43}};
        h.rt.live = {10, 11, 1, 2};
        h.req.respell_prompt();
        CHECK(h.req.n == 8);
        CHECK(h.rt.cur == std::vector<int64_t>({10, 11, 1, 2, 4, 5, 4, 6}));
        CHECK(h.rt.req_imgs == std::vector<ImgKey>({{4, 42}, {6, 43}}));
        CHECK(h.req.place_calls == 1);
    }
    {   // GENI shrink before first image: req_imgs shifts back by -1, hash preserved.
        Harness h({10, 11, 1, 2, 4, 5, 6}, 7);
        h.opts.image_pad_id = 4;
        h.req.geni = true;
        h.rt.req_imgs = {{4, 42}};
        h.rt.live = {10, 11, 3};
        h.req.respell_prompt();
        CHECK(h.req.n == 6);
        CHECK(h.rt.cur == std::vector<int64_t>({10, 11, 3, 4, 5, 6}));
        CHECK(h.rt.req_imgs == std::vector<ImgKey>({{3, 42}}));
        CHECK(h.req.place_calls == 1);
    }
    {   // GENI continues a two-token reply. Growing or shrinking its prompt preserves the draw index.
        for (bool grow : {true, false}) {
            const std::vector<int32_t> joined = {10, 11, 3, 4, 5, 6, 1, 2};
            const std::vector<int32_t> split = {10, 11, 1, 2, 4, 5, 6, 1, 2};
            Harness h(grow ? joined : split, 9);
            h.opts.image_pad_id = 4;
            h.req.geni = true;
            h.req.req_reply = h.req.n - 2;
            h.rt.req_imgs = {{grow ? 3 : 4, 42}};
            h.rt.live = grow ? std::vector<int32_t>{10, 11, 1, 2} : std::vector<int32_t>{10, 11, 3};
            h.req.respell_prompt();
            CHECK(h.req.n == (grow ? 9 : 8));
            CHECK(h.req.reply_drawn() == 2);
            CHECK(h.rt.req_imgs.front().start == (grow ? 4 : 3));
        }
    }
    {   // The held token ab would join the last prompt token a to the first reply token b.
        Harness h({10, 11, 1, 2, 4, 5}, 6);
        h.req.req_reply = 3;
        h.rt.live = {10, 11, 3};
        h.req.respell_prompt();
        CHECK(h.req.n == 6);
        CHECK(h.req.reply_drawn() == 3);
        CHECK(h.rt.cur == std::vector<int64_t>({10, 11, 1, 2, 4, 5}));
    }
    {   // A prefix ending exactly at the boundary may move it. An empty reply stays empty too.
        for (int64_t reply : {3, 6}) {
            Harness h({10, 11, 3, 4, 5, 6}, 7);
            h.req.req_reply = reply;
            h.rt.live = {10, 11, 1, 2};
            h.req.respell_prompt();
            CHECK(h.req.n == 7);
            CHECK(h.req.reply_drawn() == 6 - reply);
        }
    }
    {   // GENI with multiple images after respelled text: all image starts shift consistently and keep hashes.
        Harness h({10, 11, 3, 4, 5, 4, 6}, 8);
        h.opts.image_pad_id = 4;
        h.req.geni = true;
        h.rt.req_imgs = {{3, 42}, {5, 99}};
        h.rt.live = {10, 11, 1, 2};
        h.req.respell_prompt();
        CHECK(h.req.n == 8);
        CHECK(h.rt.req_imgs == std::vector<ImgKey>({{4, 42}, {6, 99}}));
        CHECK(h.req.place_calls == 1);
    }
    {   // GENI refusal when media starts earlier than meet.resume: no splice, no shift.
        Harness h({10, 11, 3, 4, 5, 6}, 7);
        h.opts.image_pad_id = 4;
        h.req.geni = true;
        h.rt.req_imgs = {{2, 42}};
        h.rt.live = {10, 11, 1, 2};
        h.req.respell_prompt();
        CHECK(h.req.n == 6);
        CHECK(h.rt.cur == std::vector<int64_t>({10, 11, 3, 4, 5, 6}));
        CHECK(h.rt.req_imgs == std::vector<ImgKey>({{2, 42}}));
        CHECK(h.req.place_calls == 0);
    }
    {   // GENI refusal when admit_backed is insufficient: no splice, no shift.
        Harness h({10, 11, 3, 4, 5, 6}, 6);
        h.opts.image_pad_id = 4;
        h.req.geni = true;
        h.rt.req_imgs = {{3, 42}};
        h.rt.live = {10, 11, 1, 2};
        h.req.respell_prompt();
        CHECK(h.req.n == 6);
        CHECK(h.rt.cur == std::vector<int64_t>({10, 11, 3, 4, 5, 6}));
        CHECK(h.rt.req_imgs == std::vector<ImgKey>({{3, 42}}));
        CHECK(h.req.place_calls == 0);
    }
    {   // GENI refusal when PPL gate is active: no splice, no shift.
        Harness h({10, 11, 3, 4, 5, 6}, 7);
        h.opts.image_pad_id = 4;
        h.req.geni = true;
        basalt::program::PplGate::Session gate(basalt::program::PplGate::get());
        h.req.ppl = &gate;
        h.rt.req_imgs = {{3, 42}};
        h.rt.live = {10, 11, 1, 2};
        h.req.respell_prompt();
        h.req.ppl = nullptr;
        CHECK(h.req.n == 6);
        CHECK(h.rt.req_imgs == std::vector<ImgKey>({{3, 42}}));
        CHECK(h.req.place_calls == 0);
    }
    {   // GENI refusal when held text introduces a configured media pad token.
        Harness h({10, 11, 3, 4, 5, 6}, 7);
        h.opts.image_pad_id = 1;   // ordinary token "a" appears in held={10, 11, 1, 2}
        h.req.geni = true;
        h.rt.req_imgs = {{3, 42}};
        h.rt.live = {10, 11, 1, 2};
        h.req.respell_prompt();
        CHECK(h.req.n == 6);
        CHECK(h.rt.cur == std::vector<int64_t>({10, 11, 3, 4, 5, 6}));
        CHECK(h.rt.req_imgs == std::vector<ImgKey>({{3, 42}}));
        CHECK(h.req.place_calls == 0);
    }
    {   // GENI refusal when an earlier media pad appears before req_imgs.front().start.
        Harness h({10, 11, 3, 4, 5, 6}, 7);
        h.opts.video_pad_id = 11;
        h.req.geni = true;
        h.rt.req_imgs = {{3, 42}};
        h.rt.live = {10, 11, 1, 2};
        h.req.respell_prompt();
        CHECK(h.req.n == 6);
        CHECK(h.rt.req_imgs == std::vector<ImgKey>({{3, 42}}));
        CHECK(h.req.place_calls == 0);
    }
    {   // GENI refusal when req_imgs is empty but ids contain a configured media pad token.
        Harness h({10, 11, 3, 4, 5, 6}, 7);
        h.opts.image_pad_id = 4;
        h.req.geni = true;
        h.rt.live = {10, 11, 1, 2};
        h.req.respell_prompt();
        CHECK(h.req.n == 6);
        CHECK(h.req.place_calls == 0);
    }
    {   // The held conversation read the prompt's first picture: a reply in other pieces behind it, before it, or on both
        // sides keeps the held ids. That picture takes its held place, and the next one moves with the text.
        struct Case { std::vector<int32_t> prompt, held; int64_t at, held_at, next, moved; std::vector<int64_t> kept; };
        for (const Case& c : {Case{{10, 12, 3, 12, 6}, {10, 12, 1, 2}, 1, 1, 3, 4, {10, 12, 1, 2, 12, 6}},
                              Case{{10, 3, 12, 11, 12, 6}, {10, 1, 2, 12, 11}, 2, 3, 4, 5, {10, 1, 2, 12, 11, 12, 6}},
                              Case{{10, 3, 12, 1, 2, 12, 6}, {10, 1, 2, 12, 3}, 2, 3, 5, 5, {10, 1, 2, 12, 3, 12, 6}}}) {
            for (int where = 0; where < 4; ++where) {
                Harness h(c.prompt, 16);
                h.opts.image_pad_id = 12;
                h.req.geni = true;
                h.rt.req_imgs = {{c.at, 42}, {c.next, 43}};
                if (where == 0) {
                    h.rt.live = c.held;
                    h.rt.live_imgs = {{c.held_at, 42}};
                } else if (where == 1) {
                    ConvCheckpoint ck;
                    ck.ids = c.held;
                    ck.imgs = {{c.held_at, 42}};
                    h.rt.checks = {ck};
                } else {
                    basalt::core::SavedConversation s;
                    s.live.ids = c.held;
                    s.live.imgs = {{c.held_at, 42}};
                    s.live.state_a.resize(64, 7);
                    ConvCheckpoint root;
                    root.source = ConvCheckpoint::kRoot;
                    root.ids = {10};
                    root.state_a.resize(64, 7);
                    s.checkpoints = {root};
                    if (where == 3) {   // the prompt leaves it past a checkpoint
                        ConvCheckpoint ck;
                        ck.ids = c.held;
                        ck.imgs = s.live.imgs;
                        ck.state_a.resize(64, 7);
                        s.checkpoints.push_back(std::move(ck));
                        s.live.ids.insert(s.live.ids.end(), {11, 11, 11});
                    }
                    h.rt.conversations->put(std::move(s));
                }
                h.req.respell_prompt();
                CHECK(h.rt.cur == c.kept);
                CHECK(h.req.n == (int64_t) c.kept.size());
                CHECK(h.rt.req_imgs == std::vector<ImgKey>({{c.held_at, 42}, {c.moved, 43}}));
                CHECK(h.req.place_calls == 1);
            }
        }
    }
    {   // A fork passes a disk checkpoint in a different spelling and leaves the stored live end behind.
        const auto dir = std::filesystem::temp_directory_path() /
                         ("basalt-respell-disk-checkpoint-" + std::to_string(basalt::platform::process_id()));
        struct Cleanup {
            std::filesystem::path path;
            ~Cleanup() { std::error_code ec; std::filesystem::remove_all(path, ec); }
        } cleanup{dir};
        const auto utf8 = dir.u8string();
        const std::vector<int32_t> prompt{10, 3, 12, 11, 12, 6}, respelled{10, 1, 2, 12, 11, 12, 6};
        const std::vector<ImgKey> moved{{3, 42}, {5, 43}};
        Harness h(prompt, 16);
        h.opts.image_pad_id = 12;
        h.req.geni = true;
        h.rt.live_ok = false;
        h.rt.req_imgs = {{2, 42}, {4, 43}};
        constexpr uint64_t budget = 8u << 20;
        CHECK(h.rt.disk.open(std::string(utf8.begin(), utf8.end()), 1, budget, h.err_s));
        basalt::core::SavedConversation saved;
        saved.live.ids = {10, 1, 2, 12, 11};
        saved.live.imgs = {{3, 42}};
        saved.live.state_a.resize(64, 7);
        saved.checkpoints = {saved.live};
        saved.live.ids.insert(saved.live.ids.end(), 4097, 11);  // Beyond the writer's live slack.
        saved.live.ids.back() = 12;
        saved.live.imgs.push_back({(int64_t) saved.live.ids.size() - 1, 44});
        CHECK(h.rt.disk.put(basalt::core::SavedConversation(saved), budget));
        h.rt.disk.flush();
        CHECK(h.rt.disk.stats().written == 1);
        CHECK(h.rt.disk.holds(saved.live.ids, saved.live.imgs, 0));
        CHECK(h.rt.disk.best(prompt.data(), prompt.size(), h.rt.req_imgs, 0).tokens == 0);
        CHECK(h.rt.disk.best(respelled.data(), respelled.size(), moved, 0).tokens == 5);
        h.req.respell_prompt();
        CHECK(h.req.ids32 == respelled);
        CHECK(h.rt.req_imgs == moved);
        CHECK(h.rt.disk.best(h.req.ids32.data(), h.req.ids32.size(), h.rt.req_imgs, 0).tokens == 5);
    }
    {   // Another picture in the held one's place, or a prompt that has one fewer: the prompt stays as it is.
        for (const std::vector<ImgKey>& imgs : {std::vector<ImgKey>{{1, 99}, {3, 43}}, std::vector<ImgKey>{}}) {
            Harness h({10, 12, 3, 12, 6}, 16);
            h.opts.image_pad_id = 12;
            h.req.geni = !imgs.empty();
            h.rt.req_imgs = imgs;
            h.rt.live = {10, 12, 1, 2};
            h.rt.live_imgs = {{1, 42}};
            h.req.respell_prompt();
            CHECK(h.req.n == 5);
            CHECK(h.rt.req_imgs == imgs);
            CHECK(h.req.place_calls == 0);
        }
    }
    {   // A pad the model wrote itself is no picture: it does not stand for the prompt's.
        Harness h({10, 3, 12, 11, 6}, 16);
        h.opts.image_pad_id = 12;
        h.req.geni = true;
        h.rt.req_imgs = {{2, 42}};
        h.rt.live = {10, 1, 2, 12, 11};
        h.req.respell_prompt();
        CHECK(h.req.n == 5);
        CHECK(h.req.place_calls == 0);
    }
    {   // Partial/yield resume after respell before first image matches partial_prompt and partial_imgs post-respell.
        Harness h({10, 11, 3, 4, 5, 6}, 7);
        h.opts.image_pad_id = 4;
        h.opts.prompt_cache = 2;
        h.rt.solo0 = true;
        h.rt.bs.resize(1);
        h.rt.bs[0].cached = true;
        h.rt.bs[0].adapter = 0;
        h.rt.bs[0].ids = {10, 11, 1, 2};
        h.rt.bs[0].partial = true;
        h.rt.bs[0].partial_from0 = true;
        h.rt.bs[0].partial_chunk = 2;
        h.rt.bs[0].partial_prompt = {10, 11, 1, 2, 4, 5, 6};
        h.rt.bs[0].partial_imgs = {{4, 42}};
        h.req.geni = true;
        h.rt.req_imgs = {{3, 42}};
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 4);
        CHECK(h.req.resumed_partial);
        CHECK(h.req.resumed_from0);
        CHECK(h.req.resumed_chunk == 2);
        CHECK(h.rt.req_imgs == std::vector<ImgKey>({{4, 42}}));
        CHECK(h.req.place_calls == 1);
    }
    auto make_parked = [](std::vector<int32_t> toks) {
        basalt::core::SavedConversation s;
        s.live.ids = std::move(toks);
        s.live.state_a.resize(64, 7);
        s.adapter = 0;
        basalt::core::ConversationCheckpoint root;
        root.source = basalt::core::ConversationCheckpoint::kRoot;
        root.ids = {s.live.ids.front()};
        root.state_a.resize(64, 7);
        s.checkpoints = {root};
        return s;
    };
    {   // A parked chat returns with an earlier reply in other tokens and its last reply cut: only its checkpoints
        // meet the prompt, and the deepest one is not the last of the chain.
        Harness h({10, 11, 3, 3, 5, 6}, 8);
        auto s = make_parked({10, 11, 1, 2, 1, 2, 6, 6});
        for (int len : {6, 4}) {
            ConvCheckpoint c;
            c.ids.assign(s.live.ids.begin(), s.live.ids.begin() + len);
            c.state_a.resize(64, 7);
            s.checkpoints.push_back(std::move(c));
        }
        h.rt.conversations->put_slot(std::move(s), 4);
        CHECK(h.rt.conversations->best(h.req.ids32, {}, 0).tokens == 1);
        h.req.respell_prompt();
        CHECK(h.req.ids32 == std::vector<int32_t>({10, 11, 1, 2, 1, 2, 5, 6}));
        const auto m = h.rt.conversations->best(h.req.ids32, {}, 0);
        CHECK(m.tokens == 6 && !m.live);
    }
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
    {   // A deferred slot must release its retained prefix before the retry can refuse admission.
        Harness h({1, 2, 3, 4}, 0, 1000);
        h.opts.prompt_cache = 4;
        h.rt.solo0 = true;
        h.rt.solo_slot = -1;
        h.rt.bs.resize(2);
        h.rt.bs[0].cached = true;
        h.rt.bs[0].ids = {1, 2, 3, 9};
        ConvCheckpoint ck;
        ck.ids = {1, 2, 3};
        ck.state_a.resize(64, 1);
        h.rt.bs[0].checks = {ck};
        h.rt.admit_slot = 1;
        h.rt.admit_max_new = 4;
        h.req.on_admit = [&] { return Flow::next; };
        CHECK(h.req.prepare_prompt() == Flow::proceed);
        std::vector<basalt::core::ConversationKv> retained(1);
        retained[0].k.resize(64, 1);
        h.rt.conversations->retain(std::move(retained), 3, {}, &h.rt.sess);
        CHECK(h.rt.conversations->peek_reuse(&h.rt.sess));
        CHECK(h.req.restore() == Flow::next);
        CHECK(h.rt.sess.trim_zero_calls == 1);
        CHECK(!h.rt.conversations->peek_reuse(&h.rt.sess));
    }
    {   // Already-admitted non-empty slot whose copy_from_slot fails and falls back to resume=0 must re-run
        // admit_room() (and fail closed if the slot's backing is unusable).
        Harness h({1, 2, 3, 4}, 0, 1000);
        h.opts.prompt_cache = 4;
        h.rt.solo_slot = -1;
        h.rt.solo0 = true;
        h.rt.bs.resize(2);
        h.rt.bs[0].cached = true;
        h.rt.bs[0].adapter = 0;
        h.rt.bs[0].ids = {1, 2, 3, 9};
        ConvCheckpoint ck;
        ck.ids = {1, 2, 3};
        ck.state_a.resize(64, 1);
        h.rt.bs[0].checks = {ck};
        h.rt.bs[1].cached = true;
        h.rt.bs[1].adapter = 0;
        h.rt.bs[1].ids = {9, 9};
        h.rt.admit_slot = 1;
        h.rt.admit_max_new = 4;
        int admit_calls = 0;
        h.req.on_admit = [&] {
            ++admit_calls;
            h.rt.admit_backed = h.req.n + 4;
            return admit_calls == 2 ? Flow::error : Flow::proceed;
        };
        CHECK(h.req.prepare_prompt() == Flow::proceed);
        CHECK(admit_calls == 1);
        CHECK(h.req.restore() == Flow::error);
        CHECK(admit_calls == 2);
        CHECK(h.req.resume == 0);
    }
    {   // Already-admitted slot whose checkpoint_mount fails and falls back to resume=0 must re-run admit_room()
        // and fail closed if backing cannot be restored.
        Harness h({1, 2, 3, 4}, 0, 1000);
        h.opts.prompt_cache = 4;
        h.rt.solo_slot = -1;
        h.rt.solo0 = true;
        h.rt.bs.resize(2);
        h.rt.bs[1].cached = true;
        h.rt.bs[1].adapter = 0;
        h.rt.bs[1].ids = {1, 2, 3, 9};
        ConvCheckpoint ck;
        ck.ids = {1, 2, 3};
        ck.state_a.resize(64, 1);
        h.rt.bs[1].checks = {ck};
        h.rt.admit_slot = 1;
        h.rt.admit_max_new = 4;
        int admit_calls = 0;
        h.req.on_admit = [&] {
            ++admit_calls;
            h.rt.admit_backed = h.req.n + 4;
            return admit_calls == 2 ? Flow::error : Flow::proceed;
        };
        h.req.on_mount = [&](const ConvCheckpoint&) {
            h.rt.err = "injected mount failure";
            return false;
        };
        CHECK(h.req.prepare_prompt() == Flow::proceed);
        CHECK(admit_calls == 1);
        CHECK(h.req.restore() == Flow::error);
        CHECK(admit_calls == 2);
        CHECK(h.req.resume == 0);
        CHECK(h.rt.checks.empty());
    }
    {   // Slot 0 failed checkpoint_mount followed by Refused -> Flow::next must clear runtime_.checks before
        // returning so release_unheld_slots() drops slot 0, a follow-up request excludes the failed checkpoint,
        // and a fresh slot can reuse cleanly.
        Harness h({1, 2, 3, 4}, 0, 1000);
        h.opts.prompt_cache = 4;
        h.rt.solo_slot = -1;
        h.rt.solo0 = true;
        h.rt.bs.resize(2);
        h.rt.bs[0].cached = true;
        h.rt.bs[0].adapter = 0;
        h.rt.bs[0].ids = {1, 2, 3, 9};
        ConvCheckpoint ck;
        ck.ids = {1, 2, 3};
        ck.state_a.resize(64, 1);
        h.rt.bs[0].checks = {ck};
        h.rt.admit_slot = 0;
        h.rt.admit_max_new = 4;
        int admit_calls = 0, mount_calls = 0;
        h.req.on_admit = [&] {
            ++admit_calls;
            h.rt.admit_backed = h.req.n + 4;
            return admit_calls == 2 ? Flow::next : Flow::proceed;
        };
        h.req.on_mount = [&](const ConvCheckpoint&) {
            ++mount_calls;
            h.rt.err = "injected mount failure";
            return false;
        };
        CHECK(h.req.prepare_prompt() == Flow::proceed);
        CHECK(h.req.restore() == Flow::next);
        CHECK(admit_calls == 2 && mount_calls == 1);
        CHECK(h.req.resume == 0 && h.rt.checks.empty() && !h.rt.live_ok);
        CHECK(h.req.leave_in_slot());
        h.rt.release_unheld_slots();
        CHECK(h.rt.sess.trim_zero_calls >= 1 && !h.rt.bs[0].cached && h.rt.checks.empty() && !h.rt.live_ok);
        // Follow-up request on slot 0 must not match the failed checkpoint.
        TestRequest req2(h.rt);
        req2.ids = {1, 2, 3, 4};
        req2.ids32 = {1, 2, 3, 4};
        req2.n = 4;
        req2.max_new = 4;
        req2.on_admit = [&] { h.rt.admit_backed = req2.n + 4; return Flow::proceed; };
        req2.on_mount = [&](const ConvCheckpoint&) { ++mount_calls; return true; };
        CHECK(req2.prepare_prompt() == Flow::proceed);
        CHECK(req2.restore() == Flow::proceed);
        CHECK(req2.resume == 0 && mount_calls == 1);
        CHECK(req2.leave_in_slot());
        // Fresh slot 1 admits and proceeds cleanly.
        h.rt.admit_slot = 1;
        TestRequest req3(h.rt);
        req3.ids = {1, 2, 3, 4};
        req3.ids32 = {1, 2, 3, 4};
        req3.n = 4;
        req3.max_new = 4;
        req3.on_admit = [&] { h.rt.admit_backed = req3.n + 4; return Flow::proceed; };
        CHECK(req3.prepare_prompt() == Flow::proceed);
        CHECK(req3.restore() == Flow::proceed);
        CHECK(req3.resume == 0);
        CHECK(req3.leave_in_slot());
    }
    {   // Cross-slot copy_from_slot failure followed by Refused -> Flow::next drops the destination slot without
        // retaining stale live_ok/checks, leaves the source intact, and lets a fresh slot reuse the source.
        Harness h({1, 2, 3, 4}, 0, 1000);
        h.opts.prompt_cache = 4;
        h.rt.solo_slot = -1;
        h.rt.solo0 = true;
        h.rt.bs.resize(3);
        h.rt.bs[0].cached = true;
        h.rt.bs[0].adapter = 0;
        h.rt.bs[0].ids = {1, 2, 3, 9};
        ConvCheckpoint ck;
        ck.ids = {1, 2, 3};
        ck.state_a.resize(64, 1);
        h.rt.bs[0].checks = {ck};
        h.rt.bs[1].cached = true;
        h.rt.bs[1].adapter = 0;
        h.rt.bs[1].ids = {9, 9};
        h.rt.admit_slot = 1;
        h.rt.admit_max_new = 4;
        int admit_calls = 0;
        h.req.on_admit = [&] {
            ++admit_calls;
            h.rt.admit_backed = h.req.n + 4;
            return admit_calls == 2 ? Flow::next : Flow::proceed;
        };
        CHECK(h.req.prepare_prompt() == Flow::proceed);
        CHECK(h.req.restore() == Flow::next);
        CHECK(admit_calls == 2 && h.req.resume == 0 && h.rt.sess.trim_zero_calls >= 1);
        CHECK(h.req.leave_in_slot());
        h.rt.release_unheld_slots();
        CHECK(h.rt.bs[0].cached && !h.rt.bs[0].checks.empty() && !h.rt.bs[1].cached);
        // Fresh slot 2 reuses slot 0's intact checkpoint cleanly.
        h.rt.admit_slot = 2;
        int copied_from = -1;
        h.rt.on_copy = [&](int src, const ConvCheckpoint*, std::string&) { copied_from = src; return true; };
        TestRequest req_fresh(h.rt);
        req_fresh.ids = {1, 2, 3, 4};
        req_fresh.ids32 = {1, 2, 3, 4};
        req_fresh.n = 4;
        req_fresh.max_new = 4;
        req_fresh.on_admit = [&] { h.rt.admit_backed = req_fresh.n + 4; return Flow::proceed; };
        CHECK(req_fresh.prepare_prompt() == Flow::proceed);
        CHECK(req_fresh.restore() == Flow::proceed);
        CHECK(copied_from == 0 && req_fresh.resume == 3);
        CHECK(req_fresh.leave_in_slot());
        // Mirror case: slot 0 receives from slot 1, copy fails, Refused -> Flow::next drops slot 0 cleanly.
        h.rt.bs[0].cached = false;
        h.rt.bs[0].checks.clear();
        h.rt.live = {8, 8};
        h.rt.live_ok = true;
        h.rt.checks.clear();
        h.rt.bs[1].cached = true;
        h.rt.bs[1].adapter = 0;
        h.rt.bs[1].ids = {1, 2, 3, 9};
        h.rt.bs[1].checks = {ck};
        h.rt.admit_slot = 0;
        h.rt.on_copy = [&](int, const ConvCheckpoint*, std::string& e) { e = "injected copy fail"; return false; };
        int admit0 = 0;
        TestRequest req0(h.rt);
        req0.ids = {1, 2, 3, 4};
        req0.ids32 = {1, 2, 3, 4};
        req0.n = 4;
        req0.max_new = 4;
        req0.on_admit = [&] { ++admit0; h.rt.admit_backed = req0.n + 4; return admit0 == 2 ? Flow::next : Flow::proceed; };
        CHECK(req0.prepare_prompt() == Flow::proceed);
        CHECK(req0.restore() == Flow::next);
        CHECK(admit0 == 2 && req0.resume == 0 && !h.rt.live_ok && h.rt.checks.empty());
        CHECK(req0.leave_in_slot());
        h.rt.release_unheld_slots();
        CHECK(!h.rt.live_ok && h.rt.checks.empty() && h.rt.bs[1].cached && !h.rt.bs[1].checks.empty());
    }
    {   // Solo GEN on a batched server (admit_slot = -1, solo_slot = -1, slot_b = -1): when copy_from_slot fails
        // and the retry admit_room() fails, kv_trim(0) must clamp slot_b to slot 0 instead of indexing sessions_[-1].
        Harness h({1, 2, 3, 4}, 0, 1000);
        h.opts.prompt_cache = 4;
        h.rt.solo_slot = -1;
        h.rt.solo0 = true;
        h.rt.admit_slot = -1;
        h.rt.bs.resize(2);
        h.rt.bs[1].cached = true;
        h.rt.bs[1].adapter = 0;
        h.rt.bs[1].ids = {1, 2, 3, 9};
        ConvCheckpoint ck;
        ck.ids = {1, 2, 3};
        ck.state_a.resize(64, 1);
        h.rt.bs[1].checks = {ck};
        h.rt.live = {8, 8};
        h.rt.live_ok = true;
        h.rt.checks.clear();
        h.rt.on_copy = [&](int, const ConvCheckpoint*, std::string& e) { e = "injected copy fail"; return false; };
        h.rt.last_slot_session = -99;
        h.rt.min_slot_session = 0;
        h.rt.sess.trim_zero_calls = 0;
        int admit_solo = 0;
        h.req.on_admit = [&] {
            ++admit_solo;
            h.rt.admit_backed = h.req.n + 4;
            return admit_solo == 2 ? Flow::next : Flow::proceed;
        };
        CHECK(h.req.prepare_prompt() == Flow::proceed);
        CHECK(h.req.restore() == Flow::next);
        CHECK(admit_solo == 2 && h.req.resume == 0 && !h.rt.live_ok && h.rt.checks.empty());
        CHECK(h.rt.min_slot_session >= 0 && h.rt.last_slot_session == 0 && h.rt.sess.trim_zero_calls == 1);
        CHECK(h.req.leave_in_slot());
        h.rt.release_unheld_slots();
        CHECK(!h.rt.live_ok && h.rt.checks.empty() && h.rt.bs[1].cached && !h.rt.bs[1].checks.empty());
    }
    {   // A start copied from another slot keeps its checkpoints in a slot that last ran another adapter, or none:
        // the cells are the source's, and so is the adapter they were read with.
        Harness h({1, 2, 3, 4}, 0, 1000);
        h.opts.prompt_cache = 4;
        h.rt.bs.resize(2);
        h.rt.bs[0].cached = true;
        h.rt.bs[0].adapter = 7;
        h.rt.bs[0].ids = {1, 2, 3, 9};
        ConvCheckpoint root, ck;
        root.source = ConvCheckpoint::kRoot;
        root.ids = {1, 2};
        root.state_a.resize(64, 1);
        ck.ids = {1, 2, 3};
        ck.state_a.resize(64, 1);
        h.rt.bs[0].checks = {root, ck};
        h.rt.admit_slot = 1;
        h.rt.admit_max_new = 4;
        h.rt.on_copy = [](int, const ConvCheckpoint*, std::string&) { return true; };
        h.req.req_adapter = 7;
        h.req.on_admit = [&] { h.rt.admit_backed = h.req.n + 4; return Flow::proceed; };
        CHECK(h.req.prepare_prompt() == Flow::proceed);
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.resume == 3 && h.rt.adapter_cached == 7);
        CHECK(h.rt.checks.size() == 2);
        CHECK(!h.rt.checks.empty() && h.rt.checks.back().ids == ck.ids);
        CHECK(h.rt.bs[0].checks.size() == 2);
    }
    // An empty slot's start is copied from another slot. 0: the pool holds both, so the copy comes before the admission.
    // 1: it does not, so the room is made and the copy made again, instead of the prompt read. 2: no room yet, so the request waits.
    // 3 to 5: making the room takes the start out of the slot, to RAM, to disk or away: it is read back from there, or the prompt is
    // read, and one admission is enough.
    for (int mode = 0; mode < 6; ++mode) {
        Harness h({1, 2, 3, 4}, 0, 1000);
        h.opts.prompt_cache = 4;
        h.rt.solo_slot = -1;
        h.rt.solo0 = true;
        h.rt.bs.resize(2);
        h.rt.bs[0].cached = true;
        h.rt.bs[0].adapter = 0;
        h.rt.bs[0].ids = {1, 2, 3, 9};
        ConvCheckpoint ck;
        ck.ids = {1, 2, 3};
        ck.state_a.resize(64, 1);
        h.rt.bs[0].checks = {ck};
        h.rt.admit_slot = 1;
        h.rt.admit_max_new = 4;
        h.rt.sess.pool_short = mode != 0;
        struct Cleanup {
            std::filesystem::path path;
            ~Cleanup() { std::error_code ec; std::filesystem::remove_all(path, ec); }
        } cleanup{std::filesystem::temp_directory_path() /
                  ("basalt-copy-start-disk-" + std::to_string(basalt::platform::process_id()))};
        constexpr uint64_t budget = 8u << 20;
        if (mode == 4) {
            const auto utf8 = cleanup.path.u8string();
            CHECK(h.rt.disk.open(std::string(utf8.begin(), utf8.end()), 1, budget, h.err_s));
        }
        std::string order;
        h.req.on_admit = [&] {
            order += 'a';
            if (mode == 2) return Flow::next;
            h.rt.sess.pool_short = false;
            if (mode >= 3) {
                h.rt.bs[0].cached = false;
                h.rt.bs[0].ids.clear();
                h.rt.bs[0].checks.clear();
                basalt::core::SavedConversation left;
                left.live = ck;
                left.checkpoints = {ck};
                if (mode == 3) h.rt.conversations->put(std::move(left));
                if (mode == 4) {
                    CHECK(h.rt.disk.put(std::move(left), budget));
                    h.rt.disk.flush();
                }
            }
            h.rt.admit_backed = h.req.n + 4;
            return Flow::proceed;
        };
        h.rt.on_copy = [&](int src, const ConvCheckpoint*, std::string& e) {
            order += 'c';
            CHECK(src == 0);
            if (h.rt.sess.pool_short) e = "the KV pool has no room";
            return !h.rt.sess.pool_short;
        };
        CHECK(h.req.prepare_prompt() == Flow::proceed);
        // Mode 4 must read the tiny checkpoint even when the host is below the default RAM reserve.
        const uint64_t reserve = basalt::platform::ram_reserve();
        if (mode == 4) basalt::platform::set_ram_reserve(0);
        CHECK(h.req.restore() == (mode == 2 ? Flow::next : Flow::proceed));
        if (mode == 4) basalt::platform::set_ram_reserve(reserve);
        CHECK(order == (mode == 0 ? "ca" : mode == 1 ? "cac" : "ca"));
        if (mode != 2) CHECK(h.req.resume == (mode == 5 ? 0 : 3));
        if (mode < 3) CHECK(h.rt.bs[0].cached && !h.rt.bs[0].checks.empty());
    }
    {   // Deferred empty second slot at 131072 context with +749-token growing respell: admit_room() must see and
        // back the full post-respell length.
        std::vector<int32_t> prompt(751, 3);   // <sys> + 749 x "ab" + <end>
        prompt.front() = 10;
        prompt.back() = 4;
        std::vector<int32_t> held;
        held.reserve(1 + 2 * 749);
        held.push_back(10);
        for (int i = 0; i < 749; ++i) { held.push_back(1); held.push_back(2); }
        Harness h(prompt, 0, 1000);
        h.opts.max_context = 131072;
        h.opts.prompt_cache = 4;
        h.rt.solo_slot = -1;
        h.rt.solo0 = true;
        h.rt.slot_ctx = 131072;
        h.rt.bs.resize(2);
        h.rt.admit_slot = 1;
        h.rt.admit_max_new = 64;
        h.rt.conversations = basalt::core::ConversationCache(1 << 20, 2);
        h.rt.conversations->put_slot(make_parked(held), 2);
        int64_t saw_n = 0;
        h.req.on_admit = [&] {
            saw_n = h.req.n;
            h.rt.admit_backed = h.req.n + 64;
            return Flow::proceed;
        };
        CHECK(h.req.prepare_prompt() == Flow::proceed);
        CHECK(saw_n == 0);
        CHECK(h.req.restore() == Flow::proceed);
        CHECK(h.req.n == (int64_t) prompt.size() + 749);
        CHECK(saw_n == (int64_t) prompt.size() + 749);
        CHECK(h.req.resume == (int64_t) held.size());
    }
    if (g_fail) return 1;
    std::printf("respell_bound_test: ok\n");
    return 0;
}
