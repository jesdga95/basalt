// tests/program/slot_meets_test.cpp - Runtime::slot_meets and SlotMeet::turn (CPU only):
// a text prompt that keeps the latest kTurnEnd checkpoint below what a slot holds marks :turn;
// media prompts, full matches, root-only matches and checkpoints past the match do not.  A stride counts only
// where no other slot can take it, and a slot of another adapter covers nothing.
#include "prompt_parts.hpp"
#include "state.hpp"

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
    uint64_t adapter_id(const std::string& name, bool& known) override {
        known = name.empty() || name == "full" || name == "deconly";
        return !known ? 0 : name == "full" ? 101 : name == "deconly" ? 202 : unnamed;
    }
    bool adapter_decode_only(uint64_t id) const override { return id == 202; }
    uint64_t unnamed = 0;   ///< the adapter a request without a name runs on
};

ConvCheckpoint make_cp(ConvCheckpoint::Source src, std::vector<int32_t> ids) {
    ConvCheckpoint c;
    c.source = src;
    c.ids = std::move(ids);
    return c;
}

void test_slot_meets_turn() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(3);

    // Slot 0: holds 6 tokens, root=2, latest turn=4
    rt.bs[0].cached = true;
    rt.bs[0].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[0].checks = {
        make_cp(ConvCheckpoint::kRoot, {1, 2}),
        make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4}),
    };

    // Slot 1: holds 6 tokens, root=2, turn=4, plus a periodic checkpoint at 5 past match
    rt.bs[1].cached = true;
    rt.bs[1].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[1].checks = {
        make_cp(ConvCheckpoint::kRoot, {1, 2}),
        make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4}),
        make_cp(ConvCheckpoint::kPeriodic, {1, 2, 3, 4, 5}),
    };

    // Slot 2: holds 6 tokens, root=2 only (no turn checkpoint)
    rt.bs[2].cached = true;
    rt.bs[2].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[2].checks = {
        make_cp(ConvCheckpoint::kRoot, {1, 2}),
    };

    // 1. Text prompt continuing from turn checkpoint (4 < 6): only slot 0 gets turn=true
    auto m = rt.slot_meets({1, 2, 3, 4, 9}, /*media=*/false, 0);
    CHECK(m.size() == 3);
    CHECK(m[0].match == 4 && m[0].held == 6 && m[0].turn);
    CHECK(m[1].match == 4 && m[1].held == 6 && !m[1].turn);
    CHECK(m[2].match == 2 && m[2].held == 6 && !m[2].turn);

    // 2. Media prompt with the same prefix: turn must stay false
    auto mm = rt.slot_meets({1, 2, 3, 4, 9}, /*media=*/true, 0);
    CHECK(mm[0].match == 4 && mm[0].held == 6 && !mm[0].turn);

    // 3. Root-only match (2 < 4): turn must stay false
    auto mr = rt.slot_meets({1, 2, 9}, /*media=*/false, 0);
    CHECK(mr[0].match == 2 && mr[0].held == 6 && !mr[0].turn);

    // 4. Full match (match == held == 6): turn is false (already a full cover)
    auto mf = rt.slot_meets({1, 2, 3, 4, 5, 6, 9}, /*media=*/false, 0);
    CHECK(mf[0].match == 6 && mf[0].held == 6 && !mf[0].turn);
}

// Another version of a long message parts from the held one past a stride.  Where another slot can take the start, the
// slot covers none of it, so the pick leaves the held version in place; else the slot itself goes on from the stride.
void test_slot_meets_stride() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    const auto hold = [](auto& sl) {
        sl.cached = true;
        sl.ids = {1, 2, 3, 4, 5, 6, 7};
        sl.checks = {make_cp(ConvCheckpoint::kRoot, {1, 2}), make_cp(ConvCheckpoint::kPeriodic, {1, 2, 3, 4}),
                     make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4, 5, 6})};
    };
    const std::vector<int32_t> other{1, 2, 3, 4, 8, 9}, first{1, 2, 3, 4, 5, 6, 7, 8};
    rt.bs.resize(2);
    hold(rt.bs[0]);
    auto m = rt.slot_meets(other, /*media=*/false, 0);
    CHECK(m[0].match == 2 && m[0].held == 7 && !m[0].turn);   // the shared system prompt only
    CHECK(m[1].match == 0 && m[1].held == 0);
    m = rt.slot_meets(first, /*media=*/false, 0);
    CHECK(m[0].match == 7);   // back to the first version: its own slot, whole

    TestRuntime one(opts, model_file, err_s, nv, pv);
    one.bs.resize(1);
    hold(one.bs[0]);
    m = one.slot_meets(other, /*media=*/false, 0);
    CHECK(m[0].match == 4 && !m[0].turn);
}

// The user-turn checkpoint competes as a turn end, not a stride: with room for only three states, the older
// non-anchor turn leaves before it in both the solo chain and a one-slot batch admission. A five-state batch pool
// hides a kPeriodic mislabel because the stride survives beside the three turn states.
void test_user_turn_retention() {
    using Ck = ConvCheckpoint;
    const auto kept = [](int64_t prompt_cache, int admit_slot) {
        basalt::program::CommonOptions opts{};
        opts.prompt_cache = prompt_cache;
        opts.batch = 1;
        basalt::core::ModelFile model_file{};
        std::string err_s{};
        int64_t nv = 0;
        std::optional<basalt::program::grammar::PackVocab> pv{};
        TestRuntime rt(opts, model_file, err_s, nv, pv);
        rt.bs.resize(1);
        rt.admit_slot = admit_slot;
        rt.check_pool = 3;
        rt.check_bytes = 100;
        const auto add = [&](int n, Ck::Source source) {
            Ck c;
            c.source = source;
            c.ids.assign((size_t) n, 1);
            c.state_a.assign(100, 1);
            rt.keep_check(std::move(c));
        };
        constexpr int64_t root = 256, old_turn = 750, user_at = 1400, turn_at = 1800;
        add((int) root, Ck::kRoot);
        add((int) old_turn, Ck::kTurnEnd);
        add((int) user_at, checkpoint_source(user_at, root, turn_at, user_at, -1, -1, -1));
        add((int) turn_at, checkpoint_source(turn_at, root, turn_at, user_at, -1, -1, -1));
        std::vector<size_t> out;
        for (const Ck& c : rt.checks) out.push_back(c.ids.size());
        return out;
    };
    const std::vector<size_t> want{256, 1400, 1800};
    CHECK(kept(3, -1) == want);
    CHECK(kept(2, 0) == want);
}

// The strides are what the pool gives up, a park sets aside and a yield moves, and nothing goes while a write reads the chains.
void test_stride_room() {
    basalt::program::CommonOptions opts{};
    opts.prompt_cache = 2;
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    const auto state = [](ConvCheckpoint c) {
        c.state_a.resize(100);
        return c;
    };
    rt.bs.resize(1);
    rt.check_pool = 2;
    rt.check_bytes = 100;
    rt.checks = {state(make_cp(ConvCheckpoint::kRoot, {1})), state(make_cp(ConvCheckpoint::kPeriodic, {1, 2})),
                 state(make_cp(ConvCheckpoint::kPeriodic, {1, 2, 3})), state(make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4}))};
    std::vector<ConvCheckpoint> chain = rt.checks;
    rt.checks_read = true;
    rt.trim_check_pool();
    CHECK(rt.checks.size() == 4);
    rt.checks_read = false;
    rt.trim_check_pool(/*strides_only=*/true);
    CHECK(rt.checks.size() == 2 && rt.checks[0].ids.size() == 1 && rt.checks[1].ids.size() == 4);
    rt.check_pool = 1;
    rt.trim_check_pool(/*strides_only=*/true);
    CHECK(rt.checks.size() == 2);   // a copy costs no root or turn end

    using basalt::program::serve::share_chain;
    using basalt::program::serve::StridesAside;
    const auto lens = [](const std::vector<ConvCheckpoint>& v) {
        std::vector<size_t> n;
        for (const ConvCheckpoint& c : v) n.push_back(c.ids.size());
        return n;
    };
    using L = std::vector<size_t>;
    const uint8_t* stride = chain[1].state_a.data();
    {
        StridesAside<ConvCheckpoint> aside(chain);
        CHECK(lens(chain) == L({1, 4}) && aside.bytes() >= 200);
    }
    CHECK(lens(chain) == L({1, 2, 3, 4}));   // a park without room for them costs the chain nothing
    std::vector<ConvCheckpoint> slot = share_chain(chain);
    CHECK(lens(slot) == L({1, 2, 3, 4}) && lens(chain) == L({1, 4}));
    CHECK(slot[1].state_a.data() == stride);   // moved: a read that gives way holds no stride twice

    // A document snapshot shares the ordinary budget and stays in the chain when the strides leave.
    slot[1].source = ConvCheckpoint::kDocument;
    rt.checks = std::move(slot);
    rt.trim_check_pool(/*strides_only=*/true);
    CHECK(lens(rt.checks) == L({1, 2, 4}) && rt.checks[1].source == ConvCheckpoint::kDocument);
    StridesAside<ConvCheckpoint> aside(rt.checks);
    CHECK(aside.bytes() == 0 && lens(rt.checks) == L({1, 2, 4}));
}

}  // namespace

/// A trim while write_beside reads the checkpoints where they lie waits until the write is over.
void test_trim_waits_for_read() {
    basalt::program::CommonOptions opts{};
    opts.prompt_cache = 2;
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    const auto state = [](ConvCheckpoint c) {
        c.state_a.resize(100);
        return c;
    };
    rt.bs.resize(1);
    rt.check_pool = 2;
    rt.check_bytes = 100;
    rt.checks = {state(make_cp(ConvCheckpoint::kRoot, {1})), state(make_cp(ConvCheckpoint::kTurnEnd, {1, 2})),
                 state(make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3}))};
    for (size_t i = 0; i < rt.checks.size(); ++i) rt.checks[i].used = i + 1;
    const ConvCheckpoint* first = rt.checks.data();
    rt.checks_read = true;
    rt.trim_check_pool();
    CHECK(rt.checks.size() == 3 && rt.checks.data() == first);
    rt.checks_read = false;
    rt.trim_check_pool();
    CHECK(rt.checks.size() == 2);
}

// A reply sent back in other tokens, then a later one cut short: the slot still meets the prompt at its turn checkpoint,
// where the restore respells it.  A conversation that only shares the start does not.
void test_slot_meets_respelled_checkpoint() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    std::string err;
    CHECK(rt.text_tokenizer.load("{\"a\":1,\"b\":2,\"ab\":3,\"\\n\":5,\"c\":6,\"d\":7,\"sys\":10,\"hi\":11}", "",
                                 "[1,1,1,1,1,1,1,1,1,1,1,1]", err));
    rt.bs.resize(2);
    rt.bs[0].cached = true;
    rt.bs[0].ids = {10, 11, 1, 2, 5, 11, 6, 6};
    rt.bs[0].checks = {make_cp(ConvCheckpoint::kRoot, {10}), make_cp(ConvCheckpoint::kTurnEnd, {10, 11, 1, 2, 5, 11})};
    rt.bs[1].cached = true;
    rt.bs[1].ids = {10, 11, 7, 5, 11, 6};
    rt.bs[1].checks = {make_cp(ConvCheckpoint::kRoot, {10}), make_cp(ConvCheckpoint::kTurnEnd, {10, 11, 7, 5, 11})};

    const std::vector<int32_t> prompt{10, 11, 3, 5, 11, 6, 7, 5, 11};   // "ab" in one token, the last reply shorter
    auto m = rt.slot_meets(prompt, /*media=*/false, 0);
    CHECK(m[0].match == 6 && m[0].held == 8 && m[0].turn);
    CHECK(m[1].match == 1 && m[1].held == 6 && !m[1].turn);

    // the checkpoint spells the prompt in as many tokens as it has: its last token is still read
    m = rt.slot_meets({10, 11, 3, 5, 11, 7}, /*media=*/false, 0);
    CHECK(m[0].match == 5 && m[0].turn);

    m = rt.slot_meets(prompt, /*media=*/true, 0);
    CHECK(m[0].match == 1 && !m[0].turn);
    rt.bs[0].checks[1].imgs = {{2, 77}};
    m = rt.slot_meets(prompt, /*media=*/false, 0);
    CHECK(m[0].match == 1 && !m[0].turn);
}

void test_slot_meets_media_prefix() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    const std::string vocab_json =
        "{\"a\":1,\"b\":2,\"ab\":3,\"<end>\":4,\"\\n\":5,\"c\":6,\"<sys>\":10,\"hi\":11,\"<img_pad>\":12,\"<vid_pad>\":13}";
    const std::string types = "[1,1,1,1,1,1,1,1,1,1,1,1,3,3]";
    std::string err;
    if (!rt.text_tokenizer.load(vocab_json, "", types, err)) { std::printf("FAIL tokenizer: %s\n", err.c_str()); ++g_fail; }

    rt.bs.resize(3);
    // Slot 0: held text prefix (growth: "a","b" vs canonical "ab") with a turn checkpoint
    rt.bs[0].cached = true;
    rt.bs[0].ids = {10, 11, 1, 2};
    rt.bs[0].checks = {
        make_cp(ConvCheckpoint::kRoot, {10}),
        make_cp(ConvCheckpoint::kTurnEnd, {10, 11}),
    };
    // Slot 1: held text prefix (shrink: "ab" vs canonical "a","b")
    rt.bs[1].cached = true;
    rt.bs[1].ids = {10, 11, 3};
    // Slot 2: holds a picture, then text in other pieces ("a","b" vs canonical "ab")
    rt.bs[2].cached = true;
    rt.bs[2].ids = {10, 12, 1, 2};
    rt.bs[2].imgs = {{1, 77}};

    // 1. No recognizable pad configured: stay conservative.
    {
        auto m = rt.slot_meets({10, 11, 3, 12, 5, 6}, /*media=*/true, 0);
        CHECK(m[0].match == 2 && m[0].held == 4 && !m[0].turn);
        CHECK(m[2].match == 0 && m[2].held == 4 && !m[2].turn);
    }

    opts.image_pad_id = 12;
    opts.video_pad_id = 13;

    // 2. Growth before image pad: text slot matches with no turn flag; the slot with a picture holds another conversation.
    {
        auto m = rt.slot_meets({10, 11, 3, 12, 5, 6}, /*media=*/true, 0);
        CHECK(m[0].match == 4 && m[0].held == 4 && !m[0].turn);
        CHECK(m[1].match == 3 && m[1].held == 3 && !m[1].turn);
        CHECK(m[2].match == 0 && m[2].held == 4 && !m[2].turn);
    }

    // 3. Shrink before video pad: slot 1 matches with no turn flag.
    {
        auto m = rt.slot_meets({10, 11, 1, 2, 13, 5, 6}, /*media=*/true, 0);
        CHECK(m[1].match == 3 && m[1].held == 3 && !m[1].turn);
    }

    // 4. Media pad present earlier than meet.resume: rejected.
    {
        auto m = rt.slot_meets({10, 11, 12, 4, 5, 6}, /*media=*/true, 0);
        CHECK(m[0].match == 2 && m[0].held == 4 && !m[0].turn);
    }

    // 5. Media flag set, but prompt contains no recognizable pad token: stay conservative.
    {
        auto m = rt.slot_meets({10, 11, 3, 4, 5, 6}, /*media=*/true, 0);
        CHECK(m[0].match == 2 && m[0].held == 4 && !m[0].turn);
    }

    // 6. Exact prefix on a media prompt stays unchanged.
    {
        auto m = rt.slot_meets({10, 11, 3, 12, 5, 6}, /*media=*/true, 0);
        CHECK(m[1].match == 3);
        auto me = rt.slot_meets({10, 11, 1, 2, 12, 5, 6}, /*media=*/true, 0);
        CHECK(me[0].match == 4 && me[0].held == 4 && !me[0].turn);
    }

    // 7. The picture the slot holds, then its reply in the tokenizer's pieces and another picture: the slot's conversation.
    {
        auto m = rt.slot_meets({10, 12, 3, 12, 5, 6}, /*media=*/true, 0);
        CHECK(m[2].match == 4 && m[2].held == 4 && !m[2].turn);
        CHECK(m[0].match == 1 && m[1].match == 0);
        rt.bs[2].imgs.clear();   // a pad the model wrote itself is no picture
        m = rt.slot_meets({10, 12, 3, 12, 5, 6}, /*media=*/true, 0);
        CHECK(m[2].match == 0);
    }

    // 8. Held text introducing a configured pad token is rejected.
    {
        opts.image_pad_id = 1;   // ordinary token "a" in slot 0's held={10, 11, 1, 2}
        opts.video_pad_id = 13;
        auto m = rt.slot_meets({10, 11, 3, 13, 5, 6}, /*media=*/true, 0);
        CHECK(m[0].match == 2 && m[0].held == 4 && !m[0].turn);
    }
}

// PMATCH's optional adapter: its slots are the ones the request's GEN could go on in.
void test_slot_meets_adapter() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(3);
    for (auto& sl : rt.bs) {
        sl.cached = true;
        sl.ids = {1, 2, 3, 4};
    }
    rt.bs[1].adapter = 101;
    rt.bs[2].adapter = 77;
    const auto matches = [&](const char* words) {
        std::vector<int64_t> out;
        for (const auto& m : rt.slot_meets({1, 2, 3, 4, 9}, /*media=*/false, rt.match_adapter(words))) {
            CHECK(m.held == 4);   // told for every slot, so that the pick spares another adapter's
            out.push_back(m.match);
        }
        return out;
    };
    using M = std::vector<int64_t>;
    CHECK(matches("") == M({4, 0, 0}));
    CHECK(matches(" adapter=") == M({4, 0, 0}));
    CHECK(matches(" adapter=full") == M({0, 4, 0}));
    CHECK(matches(" adapter=full\r") == M({0, 4, 0}));
    CHECK(matches(" adapter=deconly") == M({4, 0, 0}));   // its prompts are the base model's
    CHECK(matches(" adapter=gone") == M({0, 0, 0}));      // its GEN is refused
    rt.unnamed = 77;   // an engine started with one --adapter: a request that names none runs on it
    CHECK(matches("") == M({0, 0, 4}));
    CHECK(matches(" adapter=full") == M({0, 4, 0}));
}

int main() {
    test_slot_meets_turn();
    test_slot_meets_stride();
    test_slot_meets_respelled_checkpoint();
    test_user_turn_retention();
    test_stride_room();
    test_trim_waits_for_read();
    test_slot_meets_media_prefix();
    test_slot_meets_adapter();
    if (g_fail) return 1;
    std::printf("slot_meets_test: ok\n");
    return 0;
}
