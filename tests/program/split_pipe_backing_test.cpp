// tests/program/split_pipe_backing_test.cpp - split-pipeline KV backing, drain-before-card1-mutation, and overlap
// invariants (CPU only: a fake two-stage session on a pooled KV model with explicit card-1 busy race detection).
#include "session_runtime.hpp"
#include "basalt/platform/clock.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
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

struct Pool {
    std::vector<int64_t> held;   // per slot: positions backed
    int64_t cap = 1 << 20;
    int64_t granule = 4;         // KV backing granule size (positions)
    int unbacked = 0;            // windows that reached past what the server had backed
    std::atomic<bool> card1_busy{false};
    std::atomic<int> card1_races{0};
    std::atomic<int> stage1_delay_us{0};
    const SessionRuntime* runtime = nullptr;
    std::atomic<int> overlap_rounds{0};
    uint64_t room_wanted = 0;
    bool change_demand = false;
    int demand_probes = 0;
    int room_takes = 0;
    int expert_maps = 0;
    int trims = 0;
    int growth_backs = 0;

    void note_card1_op() {
        if (card1_busy.load(std::memory_order_acquire)) ++card1_races;
    }

    bool take(int b, int64_t positions) {
        if (positions <= held[(size_t) b]) return true;
        note_card1_op();
        ++growth_backs;
        const int64_t rounded = ((positions + granule - 1) / granule) * granule;
        int64_t others = 0;
        for (size_t i = 0; i < held.size(); ++i)
            if ((int) i != b) others += held[i];
        int64_t target = rounded;
        if (others + target > cap) target = positions;
        if (others + target > cap) return false;
        held[(size_t) b] = target;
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
        // Check launch-before-wait ordering even when the worker has not been scheduled yet.
        if (pool->runtime->pipeline_inflight()) ++pool->overlap_rounds;
        for (int i = 0; i < n; ++i) {
            const basalt::model::Result res = static_cast<SplitSession*>(ss[i])->reserve(rq[i].pos + rq[i].n_tokens);
            if (!res.ok()) return res;
        }
        return {};
    }
    basalt::model::Result decode_batch_stage1(basalt::model::ModelSession* const* ss, const basalt::model::DecodeRequest* rq,
                                              int n) override {
        pool->card1_busy.store(true, std::memory_order_release);
        const int delay_us = pool->stage1_delay_us.load(std::memory_order_relaxed);
        if (delay_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
        for (int i = 0; i < n; ++i) static_cast<SplitSession*>(ss[i])->run(rq[i]);
        pool->card1_busy.store(false, std::memory_order_release);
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
    bool kv_backed(int64_t positions) const override {
        return positions <= pool->held[(size_t) slot];
    }
    void kv_trim(int64_t positions) override {
        pool->note_card1_op();
        ++pool->trims;
        if (positions == 0) pool->held[(size_t) slot] = 0;
    }
    uint64_t kv_room_wanted(int64_t) override {
        if (pool->change_demand && pool->demand_probes++ == 0) return 0;
        return pool->room_wanted;
    }
    void kv_room_take() override {
        pool->note_card1_op();
        ++pool->room_takes;
    }
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        pool->note_card1_op();
        ++pool->expert_maps;
        total = 4;
        homes.assign(4, 0);
        routed.assign(4, 0);
        return true;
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
        pool->note_card1_op();
        kv.clear();
        return {};
    }
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>&, int64_t) override {
        pool->note_card1_op();
        return {};
    }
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

    explicit Harness(int slots, int prompt_cache = 6, int64_t granule = 4) {
        opts.batch = slots;
        opts.max_context = 4096;
        opts.prompt_cache = prompt_cache;
        opts.grammar = false;
        opts.suffix_draft = 0;
        opts.conversation_cache_mib = 0;
        opts.conversation_cache_prefault_mib = 0;
        opts.eos_ids.clear();
        opts.turn_token = -1;
        pool.granule = granule;
        pool.held.assign((size_t) slots, 0);
        started.model = std::make_unique<FakeModel>();
        for (int b = 0; b < slots; ++b) started.sessions.push_back(std::make_unique<SplitSession>(&pool, b));
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        pool.runtime = rt.get();
        rt->bs.resize((size_t) slots);
        rt->slot_sampling.resize((size_t) slots);
        rt->conversations.emplace(0, 0);
        rt->check_pool = 64;
        rt->check_bytes = sizeof(int64_t);
        rt->policy.emplace(1);
        rt->bpolicy.emplace(1);
    }
    void admit(int b, int n_prompt, int max_new = 64) {
        std::vector<int32_t> prompt((size_t) n_prompt);
        for (int i = 0; i < n_prompt; ++i) prompt[(size_t) i] = (b * 31 + i) % 200 + 1;
        const uint64_t h = rt->hold_prompt({prompt, false});
        {
            std::lock_guard<std::mutex> lk(rt->in_mu);
            rt->in_lines.push_back("BGEN " + std::to_string(b) + " " + std::to_string(max_new) + " #" + std::to_string(h));
        }
        CHECK(rt->dispatch() == Flow::next);
        CHECK(rt->bs[(size_t) b].active);
    }
};

// Runs rounds until slot `flying`'s window is in flight and slot 1 has used up what was backed for it.
void until_in_flight(Harness& h, int flying) {
    for (int i = 0; i < 32; ++i) {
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
    for (int i = 0; i < 6; ++i) CHECK(h.rt->next_batch_window());
    CHECK(h.pool.unbacked == 0);
    CHECK(h.pool.card1_races.load() == 0);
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
    CHECK(h.rt->next_batch_window());   // slot 1 needs KV growth -> slot 2 drains first, then slot 0 is preempted
    CHECK(h.rt->bs[0].swapped);
    CHECK(!h.rt->bs[0].gap_armed);   // its wait is not judged as a decode gap
    CHECK(!h.rt->pipeline_slot_inflight(2));
    const int64_t p2 = h.rt->bs[2].p;
    for (int i = 0; i < 4; ++i) CHECK(h.rt->next_batch_window());
    CHECK(h.pool.unbacked == 0);
    CHECK(h.pool.card1_races.load() == 0);
    CHECK(h.rt->bs[2].p > p2);   // the landed slot goes on after the pass that only landed it
    h.rt->stop_split_pipeline();
}

// Regression for #5805: crossing KV granule boundaries on one slot must drain an in-flight card-1 stage 1 before
// kv_back() grows the pool / shrinks the card-1 expert tier, while keeping steady-state overlap inside granules.
void test_kv_growth_drains_card1_without_killing_overlap() {
    Harness h(2, /*prompt_cache=*/6, /*granule=*/4);
    h.pool.stage1_delay_us.store(1500);
    h.admit(0, 8);
    h.admit(1, 8);
    const int backs0 = h.pool.growth_backs;
    for (int i = 0; i < 24; ++i) CHECK(h.rt->next_batch_window());
    CHECK(h.pool.growth_backs > backs0 + 2);          // crossed multiple KV granule boundaries
    CHECK(h.pool.overlap_rounds.load() > 0);          // steady-state 2-card overlap stayed active within granules
    CHECK(h.pool.card1_races.load() == 0);            // zero concurrent kv_back growth while stage 1 ran on card 1
    CHECK(h.pool.unbacked == 0);
    h.rt->stop_split_pipeline();
}

// Regression for #5805: ripe idle conversation yield (pool_park + kv_room_take) and periodic stats_tick (expert_map)
// must never race an in-flight card-1 stage 1; when experts want no room, idle slots must not break overlap either.
void test_idle_yield_room_take_and_stats_tick_no_card1_race() {
    Harness h(3, /*prompt_cache=*/6, /*granule=*/32);
    h.pool.stage1_delay_us.store(1500);
    // Slot 2 completes a short turn and remains cached/idle in VRAM.
    h.admit(2, 8, /*max_new=*/1);
    CHECK(h.rt->dispatch() == Flow::next);
    CHECK(!h.rt->bs[2].active && h.rt->bs[2].cached);
    h.admit(0, 8);
    h.admit(1, 8);
    // Enable console stats right before the split-pipeline loop (last_ is epoch 0, so the very first tick fires
    // inside hand_off_next while card 1 is idle, never racing stage 1 from commands.cpp).
    h.rt->stats.on = true;
    const int maps0 = h.pool.expert_maps;
    // Make idle slot 2 ripe past kParkAfterBusy, with kv_room_wanted == 0: overlap continues and stats_tick runs safely.
    h.rt->decode_busy_s = h.rt->bs[2].idle_decode_busy + Runtime::kParkAfterBusy + 5.0;
    h.pool.room_wanted = 0;
    for (int i = 0; i < 6; ++i) CHECK(h.rt->dispatch() == Flow::next);
    CHECK(h.rt->bs[2].cached);                        // stayed cached while experts wanted no room
    CHECK(h.pool.overlap_rounds.load() > 0);          // steady-state overlap preserved despite ripe idle slot
    CHECK(h.pool.expert_maps > maps0);                // stats_tick ran in the idle hand-off window during pipeline
    CHECK(h.pool.card1_races.load() == 0);
    // Now experts want room: pool_yield must drain card 1 before pool_park (kv_trim) and kv_room_take (reclaim/grow).
    // Free memory can change after the no-demand probe. Do not recheck and park under a live stage 1.
    h.pool.change_demand = true;
    h.pool.room_wanted = 1ull << 20;
    CHECK(h.rt->pipeline_inflight());
    CHECK(h.rt->dispatch() == Flow::next);
    CHECK(h.pool.demand_probes == 1);
    CHECK(h.rt->bs[2].cached);
    h.pool.change_demand = false;
    for (int i = 0; i < 4; ++i) CHECK(h.rt->dispatch() == Flow::next);
    CHECK(!h.rt->bs[2].cached);                       // idle conversation left VRAM
    CHECK(h.pool.trims > 0);
    CHECK(h.pool.room_takes > 0);
    CHECK(h.pool.card1_races.load() == 0);
    h.rt->stop_split_pipeline();
}

// Regression for #5805: slot completion (end_slot -> drop_slot -> kv_trim(0)) and cancellation during split pipeline
// must never touch card 1 while another microbatch's stage 1 is in flight.
void test_slot_completion_and_cancel_no_card1_race() {
    Harness h(3, /*prompt_cache=*/0, /*granule=*/32);
    h.pool.stage1_delay_us.store(1500);
    h.admit(0, 8, /*max_new=*/2);
    h.admit(1, 8, /*max_new=*/16);
    h.admit(2, 8, /*max_new=*/16);
    // Run until slot 0 completes via length (end_slot -> drop_slot -> kv_trim(0) with prompt_cache == 0).
    for (int i = 0; i < 10 && h.rt->bs[0].active; ++i) CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->bs[0].active);
    // Ensure a microbatch is in flight on card 1, then cancel the other active slot.
    for (int i = 0; i < 6 && !h.rt->pipeline_inflight(); ++i) CHECK(h.rt->next_batch_window());
    CHECK(h.rt->pipeline_inflight());
    const int to_cancel = h.rt->pipeline_slot_inflight(1) ? 2 : 1;
    h.rt->bs[(size_t) to_cancel].stop = true;
    for (int i = 0; i < 6 && h.rt->bs[(size_t) to_cancel].active; ++i) CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->bs[(size_t) to_cancel].active);
    CHECK(h.pool.trims >= 2);
    CHECK(h.pool.card1_races.load() == 0);
    h.rt->stop_split_pipeline();
}

}  // namespace

int main() {
    test_drain_in_round();
    test_drain_before_preemption();
    test_kv_growth_drains_card1_without_killing_overlap();
    test_idle_yield_room_take_and_stats_tick_no_card1_race();
    test_slot_completion_and_cancel_no_card1_race();
    std::printf(g_fail ? "split_pipe_backing_test: %d failed\n" : "split_pipe_backing_test: ok\n", g_fail);
    return g_fail != 0;
}
