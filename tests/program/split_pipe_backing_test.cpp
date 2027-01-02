// tests/program/split_pipe_backing_test.cpp - a slot whose split-pipeline window is drained inside a round is backed
// from the KV pool again before its next window; a dispatch drain that ends the last slot also resets idle reclaim state.
// CPU only: a fake two-stage session on a one-page-per-position pool.
#include "session_runtime.hpp"

#include <cstdio>
#include <cstring>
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

struct Pool {
    std::vector<int64_t> held;   // per slot: positions backed
    int64_t cap = 1 << 20;
    int unbacked = 0;            // windows that reached past what the server had backed
    bool take(int b, int64_t positions) {
        int64_t others = 0;
        for (size_t i = 0; i < held.size(); ++i)
            if ((int) i != b) others += held[i];
        if (positions > held[(size_t) b]) {
            if (others + positions > cap) return false;
            held[(size_t) b] = positions;
        }
        return true;
    }
    int64_t total() const {
        int64_t s = 0;
        for (const int64_t h : held) s += h;
        return s;
    }
};

struct SplitSession final : basalt::model::ModelSession {
    Pool* pool;
    int slot;
    int64_t position = 0;
    SplitSession(Pool* p, int b) : pool(p), slot(b) {}

    bool split_pipeline_capable() const override { return true; }

    // what a model does for a window: it asks the pool itself for positions the server did not back
    basalt::model::Result reserve(int64_t end) {
        if (end <= pool->held[(size_t) slot]) return {};
        ++pool->unbacked;
        if (!pool->take(slot, end)) return {basalt::model::Status::Error, "KV pool full"};
        return {};
    }
    basalt::model::Result run(const basalt::model::DecodeRequest& r) {
        position = r.pos + r.n_tokens;
        for (int i = 0; i < r.n_tokens; ++i)
            if (r.row_tokens) r.row_tokens[i] = 7;
        if (r.next_token) *r.next_token = 7;
        return {};
    }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
        const basalt::model::Result res = reserve(r.pos + r.n_tokens);
        return res.ok() ? run(r) : res;
    }
    basalt::model::Result decode_batch_stage0(basalt::model::ModelSession* const* ss, const basalt::model::DecodeRequest* rq,
                                              int n) override {
        for (int i = 0; i < n; ++i) {
            const basalt::model::Result res = static_cast<SplitSession*>(ss[i])->reserve(rq[i].pos + rq[i].n_tokens);
            if (!res.ok()) return res;
        }
        return {};
    }
    basalt::model::Result decode_batch_stage1(basalt::model::ModelSession* const* ss, const basalt::model::DecodeRequest* rq,
                                              int n) override {
        for (int i = 0; i < n; ++i) static_cast<SplitSession*>(ss[i])->run(rq[i]);
        return {};
    }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        position = r.pos + r.n_tokens;
        if (r.progress) r.progress(r.n_tokens);
        return {};
    }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    basalt::model::Result kv_back(int64_t positions) override {
        if (!pool->take(slot, positions)) return {basalt::model::Status::Refused, "KV pool full"};
        return {};
    }
    void kv_trim(int64_t positions) override {
        if (positions == 0) pool->held[(size_t) slot] = 0;
    }
    size_t running_bytes() const override { return sizeof position; }
    basalt::model::Result running_state(int64_t, bool save, basalt::core::RunningState& out) override {
        out = {};
        out.head.resize(sizeof position);
        if (save) std::memcpy(out.head.data(), &position, sizeof position);
        return {};
    }
    basalt::model::Result running_restored(int64_t pos, const uint8_t*) override {
        position = pos;
        return {};
    }
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t) override {
        kv.clear();
        return {};
    }
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>&, int64_t) override { return {}; }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() { d.arch = "test"; d.n_vocab = 256; }
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    Pool pool;
    std::unique_ptr<SessionRuntime> rt;

    explicit Harness(int slots) {
        opts.batch = slots;
        opts.max_context = 4096;
        opts.prompt_cache = 6;
        opts.grammar = false;
        opts.suffix_draft = 0;
        opts.conversation_cache_mib = 0;
        opts.conversation_cache_prefault_mib = 0;
        opts.eos_ids.clear();
        opts.turn_token = -1;
        pool.held.assign((size_t) slots, 0);
        started.model = std::make_unique<FakeModel>();
        for (int b = 0; b < slots; ++b) started.sessions.push_back(std::make_unique<SplitSession>(&pool, b));
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->bs.resize((size_t) slots);
        rt->slot_sampling.resize((size_t) slots);
        rt->conversations.emplace(0, 0);
        rt->check_pool = 64;
        rt->check_bytes = sizeof(int64_t);
        rt->policy.emplace(1);
        rt->bpolicy.emplace(1);
    }
    void admit(int b, int n_prompt) {
        std::vector<int32_t> prompt((size_t) n_prompt);
        for (int i = 0; i < n_prompt; ++i) prompt[(size_t) i] = (b * 31 + i) % 200 + 1;
        const uint64_t h = rt->hold_prompt({prompt, false});
        {
            std::lock_guard<std::mutex> lk(rt->in_mu);
            rt->in_lines.push_back("BGEN " + std::to_string(b) + " 64 #" + std::to_string(h));
        }
        CHECK(rt->dispatch() == Flow::next);
        CHECK(rt->bs[(size_t) b].active);
    }
};

// Runs rounds until slot `flying`'s window is in flight and slot 1 has used up what was backed for it.
void until_in_flight(Harness& h, int flying) {
    for (int i = 0; i < 12; ++i) {
        CHECK(h.rt->next_batch_window());
        if (h.rt->pipeline_slot_inflight(flying) && h.pool.held[1] == h.rt->bs[1].p) return;
    }
    CHECK(!"the window was never in flight with slot 1 out of room");
}

// Two slots. The older one's window is in flight when the younger finds the pool full: the round drains it.
void test_drain_in_round() {
    Harness h(2);
    h.admit(0, 8);
    h.admit(1, 8);
    until_in_flight(h, 0);
    CHECK(h.pool.unbacked == 0);
    h.pool.cap = h.pool.total();   // no free page from here
    const int64_t p0 = h.rt->bs[0].p;
    for (int i = 0; i < 4; ++i) CHECK(h.rt->next_batch_window());
    CHECK(h.pool.unbacked == 0);
    CHECK(h.rt->bs[0].p > p0 + 1);   // the older slot goes on, on the younger one's room
    CHECK(h.rt->bs[1].swapped);
    h.rt->stop_split_pipeline();
}

// Three slots. The drain is the preemption's, inside next_batch_window: the oldest slot was passed over as in flight.
void test_drain_before_preemption() {
    Harness h(3);
    h.admit(0, 8);
    h.admit(1, 8);
    h.admit(2, 8);
    const auto now = Clock::now();
    for (int b = 0; b < 3; ++b) h.rt->bs[(size_t) b].t0 = now - std::chrono::seconds(b);   // oldest: slot 2, youngest: slot 0
    until_in_flight(h, 2);
    CHECK(h.pool.unbacked == 0);
    CHECK(h.rt->bs[0].gap_armed);
    h.pool.cap = h.pool.total();
    CHECK(h.rt->next_batch_window());   // slot 1 is refused: slot 2 lands and slot 0 is preempted
    CHECK(h.rt->bs[0].swapped);
    CHECK(!h.rt->bs[0].gap_armed);   // its wait is not judged as a decode gap
    CHECK(!h.rt->pipeline_slot_inflight(2));
    const int64_t p2 = h.rt->bs[2].p;
    for (int i = 0; i < 3; ++i) CHECK(h.rt->next_batch_window());
    CHECK(h.pool.unbacked == 0);
    CHECK(h.rt->bs[2].p > p2);   // the landed slot goes on after the pass that only landed it
    h.rt->stop_split_pipeline();
}

void test_idle_reclaim_reset_after_dispatch_drain() {
    Harness h(2);
    h.admit(0, 8);
    h.admit(1, 8);
    until_in_flight(h, 0);
    bool flying = false;
    for (int b = 0; b < 2; ++b) {
        if (h.rt->pipeline_slot_inflight(b)) {
            h.rt->bs[(size_t) b].stop = true;
            flying = true;
        } else {
            h.rt->bs[(size_t) b].active = false;
        }
    }
    CHECK(flying);
    h.rt->idle_reclaim_pending = true;
    h.rt->idle_reclaim_since = Clock::now() - std::chrono::seconds(60);
    h.rt->in_lines.push_back("BYIELD");
    const auto before = Clock::now();
    CHECK(h.rt->dispatch() == Flow::next);
    CHECK(!h.rt->batch_on());
    CHECK(!h.rt->idle_reclaim_pending);
    CHECK(h.rt->idle_reclaim_since >= before);
    h.rt->stop_split_pipeline();
}

}  // namespace

int main() {
    test_drain_in_round();
    test_drain_before_preemption();
    test_idle_reclaim_reset_after_dispatch_drain();
    std::printf(g_fail ? "split_pipe_backing_test: %d failed\n" : "split_pipe_backing_test: ok\n", g_fail);
    return g_fail != 0;
}
