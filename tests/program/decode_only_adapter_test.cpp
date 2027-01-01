// tests/program/decode_only_adapter_test.cpp - CPU-only state-machine tests for decode-only control vectors in serve:
//   1. Solo decode-only: base cache lookup (adapter 0), neutral prefill (adapter 0), snapshot at n-1, steered decode,
//      neutral restore & set_adapter(0) on completion.
//   2. Alternating plain -> decode-only -> plain: full prompt reuse (n-1) and zero steered state leakage.
//   3. Mid-decode cancel (STOP): restores neutral snapshot at n-1 and resets adapter to 0.
//   4. n == 1 prompt: resets adapter to 0 and clears live state (no steered leak).
//   5. Early decode refusal/error: finish_request resets adapter to 0 and clears live state.
//   6. Multi-slot batching: active_adapter() partitions plain vs decode-only groups while sl.adapter stays 0 for
//      neutral checkpoint sharing; end_slot restores neutral snapshot, sets sl.x = -1, resets adapter to 0.
//   7. Swapped-then-ended decode-only slot: never parks steered swapped state into RAM cache under adapter 0.
#include "batch_plan.hpp"
#include "prompt_parts.hpp"
#include "request.hpp"
#include "state.hpp"

#include "basalt/core/conversation_cache.hpp"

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

constexpr uint64_t kFullId = 101;
constexpr uint64_t kDecodeOnlyId = 202;

struct FakeSession final : basalt::model::ModelSession {
    uint64_t cur_adapter = 0;
    std::vector<uint64_t> adapter_log;
    int kv_trim_calls = 0;
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    void set_adapter(uint64_t id) override {
        cur_adapter = id;
        adapter_log.push_back(id);
    }
    void kv_trim(int64_t) override { ++kv_trim_calls; }
};

struct TestRuntime final : Runtime {
    std::vector<FakeSession> sessions;
    int restore_slot_calls = 0;
    int64_t last_restored_slot_len = -1;
    bool fail_slot_restore = false;

    TestRuntime(basalt::program::CommonOptions& opts, basalt::core::ModelFile& mf,
                std::string& err_s, const int64_t& nv,
                std::optional<basalt::program::grammar::PackVocab>& pv, size_t n_slots = 2)
        : Runtime(opts, mf, err_s, nv, pv), sessions(n_slots) {
        admit_slot = -1;
        solo_slot = -1;
        admit_backed = 4096;
        bs.resize(n_slots);
        conversations.emplace(1 << 20, 4);
    }
    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override { return false; }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return false; }
    void sleep_command(bool, std::string&, std::string&) override {}
    Flow run_request() override { return Flow::quit; }
    bool park_current(basalt::core::ConversationCharge, int64_t) override { return true; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return true; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return true; }
    bool slot0_solo() const override { return true; }
    bool enc_command(const std::string&) override { return true; }
    size_t spill_to_disk(bool, size_t) override { return 0; }
    bool park_idle_engine(std::string&) override { return false; }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int b) override { return sessions[(size_t) b]; }

    uint64_t adapter_id(const std::string& name, bool& known) override {
        known = true;
        if (name.empty()) return 0;
        if (name == "full") return kFullId;
        if (name == "deconly") return kDecodeOnlyId;
        known = false;
        return 0;
    }
    bool adapter_decode_only(uint64_t id) const override { return id == kDecodeOnlyId; }
    bool restore_slot_checkpoint(int b, const ConvCheckpoint& c) override {
        (void) b;
        ++restore_slot_calls;
        if (fail_slot_restore) {
            err = "injected restore failure";
            return false;
        }
        last_restored_slot_len = (int64_t) c.ids.size();
        return true;
    }
};

struct TestRequest final : Request {
    TestRuntime& trt;
    int active_slot = 0;
    uint64_t prefill_adapter = 999;
    uint64_t decode_adapter = 999;
    int snap_captures = 0;
    int mount_calls = 0;
    int64_t last_mount_len = -1;
    bool cancel_in_decode = false;
    Flow decode_return = Flow::proceed;

    explicit TestRequest(TestRuntime& r, int slot = 0) : Request(r), trt(r), active_slot(slot) {}

    Flow admit_room() override {
        runtime_.admit_backed = runtime_.o.max_context;
        return Flow::proceed;
    }
    Flow prepare_image() override { return Flow::proceed; }
    Flow set_sampling() override { return Flow::proceed; }
    bool release_room() override { return true; }
    void set_adapter(uint64_t id) override { trt.sessions[(size_t) active_slot].set_adapter(id); }

    bool capture_neutral_snap(int64_t to, ConvCheckpoint& out) override {
        ++snap_captures;
        out = {};
        out.ids.assign(ids32.begin(), ids32.begin() + to);
        out.state_a.assign(16, (uint8_t) (to & 0xff));
        return true;
    }
    bool checkpoint_mount(const ConvCheckpoint& c) override {
        ++mount_calls;
        last_mount_len = (int64_t) c.ids.size();
        return true;
    }
    Flow read_to(int64_t to) override {
        prefill_adapter = trt.sessions[(size_t) active_slot].cur_adapter;
        at = to;
        return Flow::proceed;
    }
    Flow decode() override {
        decode_adapter = trt.sessions[(size_t) active_slot].cur_adapter;
        d0 = Clock::now();
        p = n - 1;
        x = (int32_t) ids.back();
        consumed.assign(ids32.begin(), ids32.end());
        consumed.push_back(77);   // simulated steered generated token
        consumed.push_back(78);
        produced_n = 2;
        finish = cancel_in_decode ? "cancel" : "length";
        if (cancel_in_decode) cancelled = true;
        return decode_return;
    }
};

struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile mf;
    std::string err_s;
    int64_t nv = 1000;
    std::optional<basalt::program::grammar::PackVocab> pv;
    TestRuntime rt;

    Harness() : rt(opts, mf, err_s, nv, pv, 2) {
        opts.max_context = 128;
        opts.prompt_cache = 4;
        opts.batch = 2;
    }
};

}  // namespace

int main() {
    // 1 & 2. Alternating plain -> decode-only -> plain: full n-1 reuse, neutral prefill, steered decode, neutral restore.
    {
        Harness h;
        h.rt.line = "GEN 4 10,11,12,13,14";
        TestRequest r1(h.rt);
        CHECK(r1.execute() == Flow::next);
        CHECK(r1.prefill_adapter == 0);
        CHECK(r1.decode_adapter == 0);
        CHECK(h.rt.live_ok && h.rt.adapter_cached == 0);
        CHECK(h.rt.live.size() == 7);   // 5 prompt + 2 generated

        h.rt.line = "GEN 4 adapter=deconly 10,11,12,13,14,77,78,79";
        TestRequest r2(h.rt);
        CHECK(r2.execute() == Flow::next);
        CHECK(r2.prefill_adapter == 999);   // all 7 prefix tokens (n-1) reused from plain live!
        CHECK(r2.decode_adapter == kDecodeOnlyId);
        CHECK(r2.snap_captures == 1);
        CHECK(r2.mount_calls == 1 && r2.last_mount_len == 7);
        CHECK(h.rt.sessions[0].cur_adapter == 0);
        CHECK(h.rt.live_ok && h.rt.adapter_cached == 0);
        CHECK(h.rt.live == std::vector<int32_t>({10, 11, 12, 13, 14, 77, 78}));   // neutral n-1, no steered 77/78 tail!

        h.rt.line = "GEN 4 10,11,12,13,14,77,78,79";
        TestRequest r3(h.rt);
        CHECK(r3.execute() == Flow::next);
        CHECK(r3.prefill_adapter == 999);   // all 7 prefix tokens reused from neutral restored state!
        CHECK(r3.decode_adapter == 0);
        CHECK(h.rt.sessions[0].cur_adapter == 0);
    }

    // 3. Mid-decode cancel (STOP): restores neutral snapshot at n-1 and resets adapter to 0.
    {
        Harness h;
        h.rt.line = "GEN 4 adapter=deconly 20,21,22,23";
        TestRequest r(h.rt);
        r.cancel_in_decode = true;
        CHECK(r.execute() == Flow::next);
        CHECK(r.prefill_adapter == 0);
        CHECK(r.decode_adapter == kDecodeOnlyId);
        CHECK(r.mount_calls == 1 && r.last_mount_len == 3);
        CHECK(h.rt.sessions[0].cur_adapter == 0);
        CHECK(h.rt.live_ok && h.rt.live == std::vector<int32_t>({20, 21, 22}));
    }

    // 4. n == 1 prompt: no neutral snapshot possible, resets adapter to 0 and clears live_ok (zero steered leak).
    {
        Harness h;
        h.rt.line = "GEN 4 adapter=deconly 42";
        TestRequest r(h.rt);
        CHECK(r.execute() == Flow::next);
        CHECK(r.decode_adapter == kDecodeOnlyId);
        CHECK(r.snap_captures == 0);
        CHECK(h.rt.sessions[0].cur_adapter == 0);
        CHECK(!h.rt.live_ok && h.rt.live.empty());
    }

    // 5. Early decode refusal (Flow::next from decode()): finish_request resets adapter to 0 and invalidates live.
    {
        Harness h;
        h.rt.line = "GEN 4 adapter=deconly 30,31,32,33";
        TestRequest r(h.rt);
        r.decode_return = Flow::next;
        CHECK(r.execute() == Flow::next);
        CHECK(r.decode_adapter == kDecodeOnlyId);
        CHECK(h.rt.sessions[0].cur_adapter == 0);
        CHECK(!h.rt.live_ok && h.rt.live.empty());
    }

    // 6. Multi-slot batching: active_adapter partitions plain vs decode-only while sl.adapter == 0 keeps checkpoints
    //    shareable; end_slot restores neutral snapshot, sets sl.x = -1, and resets adapter to 0.
    {
        Harness h;
        Runtime::BSlot& s0 = h.rt.bs[0];
        Runtime::BSlot& s1 = h.rt.bs[1];
        s0.active = true;
        s0.adapter = 0;
        s0.decode_only = false;
        s1.active = true;
        s1.adapter = 0;
        s1.decode_adapter = kDecodeOnlyId;
        s1.decode_only = true;
        s1.ids = {1, 2, 3, 4, 77, 78};
        s1.p = 6;
        s1.x = 78;
        ConvCheckpoint ck;
        ck.ids = {1, 2, 3};
        ck.state_a.assign(2, 9);
        s1.checks = {ck};
        ConvCheckpoint snap;
        snap.ids = {1, 2, 3, 4};
        snap.state_a.assign(3, 5);
        s1.neutral_snap = snap;
        h.rt.sessions[1].set_adapter(kDecodeOnlyId);

        // Batch group partitioning must separate plain s0 from decode-only s1.
        std::vector<std::vector<size_t>> groups = {{0, 1}};
        std::vector<bool> adapted = {s0.active_adapter() != 0, s1.active_adapter() != 0};
        part_adapted_groups(groups, adapted);
        CHECK(groups.size() == 2);

        // Neutral checkpoint sharing from active decode-only slot s1 (sl.adapter == 0).
        auto found = slot_start(h.rt.bs, 0, /*adapter=*/0, /*floor=*/0, /*live_ends=*/false,
                                [](int, const std::vector<int32_t>& ids, const std::vector<ImgKey>&) {
                                    return ids == std::vector<int32_t>({1, 2, 3});
                                });
        CHECK(found.slot == 1 && found.tokens == 3 && found.at != nullptr);

        // end_slot on decode-only slot 1 restores neutral_snap, clears decode_only, sets sl.x = -1, adapter = 0.
        h.rt.end_slot(1, "stop");
        CHECK(h.rt.sessions[1].cur_adapter == 0);
        CHECK(h.rt.restore_slot_calls == 1 && h.rt.last_restored_slot_len == 4);
        CHECK(!s1.active && s1.cached && !s1.decode_only && s1.decode_adapter == 0 && !s1.neutral_snap.has_value());
        CHECK(s1.adapter == 0 && s1.ids == std::vector<int32_t>({1, 2, 3, 4}) && s1.p == 4 && s1.x == -1);
    }

    // 7. Swapped-then-ended decode-only slot: never parks steered state into RAM cache under adapter 0.
    {
        Harness h;
        Runtime::BSlot& s1 = h.rt.bs[1];
        s1.active = true;
        s1.swapped = true;
        s1.adapter = 0;
        s1.decode_adapter = kDecodeOnlyId;
        s1.decode_only = true;
        s1.ids = {5, 6, 7, 88};
        s1.swap_state = {1, 2, 3, 4};
        h.rt.sessions[1].set_adapter(kDecodeOnlyId);

        h.rt.end_slot(1, "room");
        CHECK(h.rt.sessions[1].cur_adapter == 0);
        CHECK(h.rt.conversations->size() == 0);   // steered swapped state NOT parked under adapter 0!
        CHECK(!s1.cached && !s1.decode_only && s1.ids.empty());
    }

    std::printf("decode_only_adapter_test: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail != 0;
}
