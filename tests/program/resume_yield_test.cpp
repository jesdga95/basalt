// tests/program/resume_yield_test.cpp - a preempted slot's resume offer (CPU only): pool_back's force-yield parks no
// idle conversation when the pool already backs the positions, parks eligible idle conversations one at a time until
// the back fits, next_batch_window offers the pool to a younger swapped slot even when an older one cannot fit, and a
// swapped slot that cannot resume ends its request with `room` after its grace instead of spinning silently. A drained
// batch resets that grace so the next swapped batch gets its own and a pending PFREE inside it can still free room.
// Then early preemptive parking: copy-source protection (batch slot and solo slot 0) across early admission and
// pool_yield_read, release after the copy completes, and cold-token counting against held prefixes.
#include "session_runtime.hpp"

#include "basalt/platform/clock.hpp"

#include <cstdint>
#include <cstdio>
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

struct Shared {
    int parks = 0;
    int kv_back_calls = 0;
    int room_take_calls = 0;
    int parks_needed = 0;
    int small_limit = 0;   // >0: kv_back fits only up to this many positions
    std::vector<int> restore_calls;
    int chunk = 0;         // prefill_window_rows
    int room_parks = 0;    // prompt_preempt_wanted / kv_room_wanted wants room until this many conversations left VRAM
    int read_parks = 0;    // prompt_room_wanted wants room until this many did
    bool copies = false;   // a slot's checkpoint can be copied to another slot
    bool stop_at_back = false;
    int host_pressure_at = 0;      // >0: kv_back call >= this returns Refused with host_pressure=true
    int host_refusals = 0;         // refuse the first N calls with a known growth cost
    int host_pressure_parks = 0;   // >0: kv_back returns host_pressure until this many conversations left
    int state_saves = 0;           // running_state(save=true) calls (captures to RAM)
    std::string events;    // what happened to which slot, in order
    void note(const char* what, int slot) { events += what + std::to_string(slot) + " "; }
};

struct FakeSession final : basalt::model::ModelSession {
    Shared* sh = nullptr;
    int slot = 0;

    FakeSession(Shared* s, int b) : sh(s), slot(b) {}
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    basalt::model::Result kv_back(int64_t positions) override {
        ++sh->kv_back_calls;
        sh->note("back", slot);
        if (sh->stop_at_back) return {basalt::model::Status::Error, "test seam: stop at the back"};
        if (sh->kv_back_calls <= sh->host_refusals)
            return {basalt::model::Status::Refused, "host RAM full", true, 4096};
        if (sh->parks < sh->host_pressure_parks)
            return {basalt::model::Status::Refused, "host RAM full", true};
        if (sh->host_pressure_at > 0 && sh->kv_back_calls >= sh->host_pressure_at)
            return {basalt::model::Status::Refused, "host RAM full", true};
        if (sh->small_limit > 0)
            return positions <= sh->small_limit ? basalt::model::Result{}
                                                : basalt::model::Result{basalt::model::Status::Refused, "no room"};
        return sh->parks >= sh->parks_needed ? basalt::model::Result{}
                                            : basalt::model::Result{basalt::model::Status::Refused, "no room"};
    }
    void kv_trim(int64_t positions) override {
        if (positions != 0) return;
        ++sh->parks;
        sh->note("park", slot);
    }
    void kv_room_take() override { ++sh->room_take_calls; }
    int prefill_window_rows() const override { return sh->chunk; }
    uint64_t kv_room_wanted(int64_t) override { return sh->parks < sh->room_parks ? 1 : 0; }
    uint64_t prompt_room_wanted(int64_t) override { return sh->parks < sh->read_parks ? 1 : 0; }
    uint64_t prompt_preempt_wanted(int64_t, int64_t prompt_tokens, const basalt::model::ModelSession* const*,
                                   int) override {
        return sh->chunk > 0 && prompt_tokens >= sh->chunk && sh->parks < sh->room_parks ? 1 : 0;
    }
    bool copies_cells() const override { return sh->copies; }
    basalt::model::Result copy_cells_from(basalt::model::ModelSession& from, int64_t) override {
        sh->note("copy", static_cast<FakeSession&>(from).slot);
        return {};
    }
    basalt::model::Result running_state(int64_t pos, bool save, basalt::core::RunningState& s) override {
        if (save) ++sh->state_saves;
        return sh->copies ? basalt::model::Result{} : ModelSession::running_state(pos, save, s);   // an empty state copies
    }
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>&, int64_t) override {
        sh->restore_calls.push_back(slot);
        return {basalt::model::Status::Error, "test seam: stop before the device copy"};
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() { d.n_vocab = 64; }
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
    std::unique_ptr<SessionRuntime> rt;
    std::shared_ptr<Shared> sh = std::make_shared<Shared>();

    explicit Harness(int slots) {
        opts.batch = slots;
        opts.max_context = 4096;
        opts.conversation_cache_mib = 0;
        opts.conversation_cache_slots = 0;
        opts.conversation_cache_min_tokens = 1000;   // keep=false: park drops without touching the RAM/disk tier
        opts.conversation_idle_seconds = 1;
        started.model = std::make_unique<FakeModel>();
        for (int b = 0; b < slots; ++b)
            started.sessions.push_back(std::make_unique<FakeSession>(sh.get(), b));
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->bs.resize((size_t) slots);
    }

    void idle(int b) {
        Runtime::BSlot& sl = rt->bs[(size_t) b];
        sl.active = false;
        sl.swapped = false;
        sl.cached = true;
        sl.partial = false;
        sl.ids = {1, 2};
        sl.idle_busy = -20.0;
        sl.idle_wall = Clock::now() - std::chrono::seconds(20);
    }

    /// Idle since now: inside kParkAfterBusy, and no idle limit expires it.
    void recent(int b) {
        idle(b);
        rt->bs[(size_t) b].idle_busy = rt->busy_now();
        opts.conversation_idle_seconds = 0;
    }

    /// A batch request in slot `b` with the prompt 1..n, up to the back that ends it.
    Flow request(int b, int n) {
        sh->stop_at_back = true;
        rt->conversations.emplace(0, 0);
        rt->solo_slot = -1;
        rt->admit_slot = b;
        rt->admit_max_new = 1;
        rt->line = "GEN 1 1";
        for (int i = 2; i <= n; ++i) rt->line += "," + std::to_string(i);
        SessionRequest req(*rt);
        return req.execute();
    }

    void swapped(int b, int64_t p) {
        Runtime::BSlot& sl = rt->bs[(size_t) b];
        sl.active = true;
        sl.swapped = true;
        sl.p = p;
        sl.ids.assign((size_t) p, 1);
        sl.t0 = Clock::now() - std::chrono::seconds(30 - b);
    }
};

void test_force_yield_no_idle_when_the_back_already_fits() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 0;
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/true);
    CHECK(r.ok());
    CHECK(h.sh->kv_back_calls == 1);
    CHECK(h.sh->parks == 0);
    CHECK(h.sh->room_take_calls == 0);
    CHECK(h.rt->bs[1].cached && h.rt->bs[2].cached);
}

void test_force_yield_parks_one_when_one_is_enough() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.rt->bs[2].idle_busy = -10.0;   // slot 1 is the older idle conversation
    h.sh->parks_needed = 1;
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/true);
    CHECK(r.ok());
    CHECK(h.sh->parks == 1);
    CHECK(h.sh->kv_back_calls == 2);
    CHECK(h.sh->room_take_calls == 1);
    CHECK(!h.rt->bs[1].cached);
    CHECK(h.rt->bs[2].cached);
}

void test_force_yield_parks_two_when_two_are_needed() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 2;
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/true);
    CHECK(r.ok());
    CHECK(h.sh->parks == 2);
    CHECK(h.sh->kv_back_calls == 3);
    CHECK(h.sh->room_take_calls == 1);
    CHECK(!h.rt->bs[1].cached && !h.rt->bs[2].cached);
}

void test_normal_back_does_not_force_idle_when_experts_want_no_room() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 0;   // kv_back fits; FakeSession::kv_room_wanted stays 0
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/false);
    CHECK(r.ok());
    CHECK(h.sh->parks == 0);
    CHECK(h.sh->kv_back_calls == 1);
    CHECK(h.rt->bs[1].cached && h.rt->bs[2].cached);
}

void test_younger_swapped_slot_is_offered_after_an_older_one_cannot_fit() {
    Harness h(2);
    h.swapped(0, 1000);   // cannot fit
    h.swapped(1, 100);    // smaller: the pool can back it
    h.sh->small_limit = 500;
    const bool ok = h.rt->next_batch_window();
    CHECK(ok);
    CHECK(h.sh->restore_calls == std::vector<int>{1});   // slot 1 was offered the pool; slot 0 was refused
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);    // both wait through the bounded grace
    CHECK(h.rt->bs[1].active && h.rt->bs[1].swapped);
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);   // grace over: the escape ends the newest
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);    // slot 0 keeps waiting
    CHECK(!h.rt->bs[1].active && !h.rt->bs[1].swapped);  // slot 1 could not restore: its request ended with `room`
}

void test_swapped_slot_that_cannot_resume_ends_instead_of_spinning() {
    Harness h(1);
    h.swapped(0, 1000);
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);   // bounded grace first, not an immediate `room`
    CHECK(h.sh->restore_calls.empty());                  // the pool refused before the device copy
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);
    CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->bs[0].active);
    CHECK(!h.rt->bs[0].swapped);
    CHECK(h.rt->pool_waiting() == 0);
}

void test_new_batch_gets_a_fresh_grace_after_the_previous_batch_drains() {
    Harness h(3);
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());                     // the first batch starts its grace
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);
    CHECK(h.rt->next_batch_window());                     // expired grace: newest slot ends with `room` first
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);
    CHECK(!h.rt->bs[1].active && !h.rt->bs[1].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);   // same batch keeps the expired timer for the cascade
    CHECK(h.rt->next_batch_window());                     // the remaining slot ends with `room` without another grace
    CHECK(!h.rt->bs[0].active && !h.rt->bs[0].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() == 0);   // the drained batch leaves no stale timer
    // New batch on the same runtime, already swapped, with a fresh partial holder and a transient PFREE inside its grace.
    h.idle(2);
    const uint64_t owner = h.rt->hold_prompt({{1, 2}, false});
    h.rt->bs[2].partial = true;
    h.rt->bs[2].partial_owner = owner;
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());                     // fresh grace, not the previous batch's expired timer
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);
    h.rt->prompt_command("PFREE " + std::to_string(owner));
    CHECK(!h.rt->bs[2].partial);
    h.sh->small_limit = 5000;
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());                     // the release inside the fresh grace re-offers both slots
    CHECK((h.sh->restore_calls == std::vector<int>{0, 1}));
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
}

void test_release_inside_the_grace_offers_the_swapped_slots_again() {
    Harness h(3);
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.idle(2);
    const uint64_t owner = h.rt->hold_prompt({{1, 2}, false});
    h.rt->bs[2].partial = true;   // a held partial read the pool cannot offer yet
    h.rt->bs[2].partial_owner = owner;
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
    CHECK(h.sh->restore_calls == std::vector<int>{1});
    // The request that held the partial leaves and its cells free enough room inside the grace.
    h.rt->prompt_command("PFREE " + std::to_string(owner));
    CHECK(!h.rt->bs[2].partial);
    h.sh->small_limit = 5000;
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());
    CHECK((h.sh->restore_calls == std::vector<int>{0, 1}));   // both were offered the pool again, not ended with `room`
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
}

constexpr int kPreemptChunk = 512;

void test_copy_source_protected_in_pool_yield_and_read() {
    {   // batch slot 0 copy source stays until park_keep is cleared
        Harness h(3);
        h.recent(0);
        h.recent(1);
        h.sh->chunk = kPreemptChunk;
        h.sh->room_parks = 2;
        h.rt->park_keep = 0;
        CHECK(h.rt->pool_admit(2, 600, /*prompt_tokens=*/kPreemptChunk).ok());
        CHECK(h.sh->events == "park1 back2 ");
        CHECK(h.rt->bs[0].cached);
        h.sh->room_parks = 3;
        CHECK(h.rt->pool_yield_read(2, kPreemptChunk));
        CHECK(h.rt->bs[0].cached);
        h.rt->park_keep = -1;   // copied: source may now leave VRAM
        CHECK(h.rt->pool_admit(2, 600, /*prompt_tokens=*/kPreemptChunk).ok());
        CHECK(h.sh->events == "park1 back2 park0 back2 ");
        CHECK(!h.rt->bs[0].cached);
    }
    {   // solo slot 0 (-1 in pool_idle) is protected by park_keep == 0
        Harness h(2);
        h.opts.conversation_idle_seconds = 0;
        h.rt->live = {1, 2};
        h.rt->live_ok = true;
        h.rt->solo_idle_busy = h.rt->busy_now();
        h.sh->chunk = kPreemptChunk;
        h.sh->room_parks = 1;
        h.rt->park_keep = 0;
        CHECK(h.rt->pool_admit(1, 600, /*prompt_tokens=*/kPreemptChunk).ok());
        CHECK(h.sh->events == "back1 ");
        CHECK(h.rt->live_ok);
        CHECK(h.rt->pool_yield_read(1, kPreemptChunk));
        CHECK(h.rt->live_ok);
        h.rt->park_keep = -1;
        CHECK(h.rt->pool_admit(1, 600, /*prompt_tokens=*/kPreemptChunk).ok());
        CHECK(h.sh->events == "back1 park0 back1 ");
        CHECK(!h.rt->live_ok);
    }
}

/// Slot 0 is idle with a checkpoint at the first 4 tokens of the prompt; slot 2 is idle with another conversation.
void source_and_bystander(Harness& h) {
    h.recent(0);
    h.recent(2);
    h.rt->bs[0].ids = {1, 2, 3, 4, 60};
    ConvCheckpoint c;
    c.ids = {1, 2, 3, 4};
    h.rt->bs[0].checks.push_back(std::move(c));
    h.rt->bs[2].ids = {50, 51};
    h.sh->copies = true;
    h.sh->chunk = 8;
}

void test_request_backs_before_copy_without_parking_source() {
    Harness h(3);
    source_and_bystander(h);
    h.recent(1);   // cached slot 1 backs its room before restore() copies from slot 0
    h.rt->bs[1].ids = {40, 41};
    h.sh->room_parks = 2;
    CHECK(h.request(1, 16) == Flow::error);
    CHECK(h.sh->events == "park2 back1 ");
    CHECK(h.rt->bs[0].cached && h.rt->bs[0].checks.size() == 1);
    CHECK(h.rt->active_slot() == 0 && h.rt->park_keep == -1);
}

void test_request_backs_before_copy_without_parking_solo_slot_0() {
    Harness h(3);
    h.recent(2);
    h.rt->bs[2].ids = {50, 51};
    h.recent(1);
    h.rt->bs[1].ids = {40, 41};
    h.rt->live = {1, 2, 3, 4, 60};
    h.rt->live_ok = true;
    h.rt->solo_idle_busy = h.rt->busy_now();
    ConvCheckpoint c;
    c.ids = {1, 2, 3, 4};
    h.rt->checks.push_back(std::move(c));
    h.sh->copies = true;
    h.sh->chunk = 8;
    h.sh->room_parks = 2;
    CHECK(h.request(1, 16) == Flow::error);
    CHECK(h.sh->events == "park2 back1 ");
    CHECK(h.rt->live_ok && h.rt->checks.size() == 1);
    CHECK(h.rt->active_slot() == 0 && h.rt->park_keep == -1);
}

void test_request_backs_after_copy_and_then_may_park_source() {
    {   // batch slot 0 copy source may park once the copy has completed
        Harness h(3);
        source_and_bystander(h);
        h.sh->room_parks = 1;
        CHECK(h.request(1, 16) == Flow::error);   // slot 1 is empty: copy runs first, then park_keep clears
        CHECK(h.sh->events.starts_with("copy0 park0 back1 "));
        CHECK(!h.rt->bs[0].cached);
        CHECK(h.rt->park_keep == -1);
    }
    {   // solo slot 0 copy source: copy runs cleanly before deferred back
        Harness h(3);
        h.recent(2);
        h.rt->bs[2].ids = {50, 51};
        h.rt->live = {1, 2, 3, 4, 60};
        h.rt->live_ok = true;
        h.rt->solo_idle_busy = h.rt->busy_now();
        ConvCheckpoint c;
        c.ids = {1, 2, 3, 4};
        h.rt->checks.push_back(std::move(c));
        h.sh->copies = true;
        h.sh->chunk = 8;
        h.sh->room_parks = 1;
        CHECK(h.request(1, 16) == Flow::error);   // slot 1 is empty: copy runs first, bystander parks on deferred back
        CHECK(h.sh->events.starts_with("copy0 park2 back1 "));
        CHECK(!h.rt->bs[2].cached);
        CHECK(h.rt->park_keep == -1);
    }
}

void test_request_counts_only_cold_tokens_for_preemption() {
    Harness h(3);
    source_and_bystander(h);
    h.recent(1);
    h.rt->bs[1].ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};   // 4 of 16 tokens are new (< chunk 8)
    h.sh->room_parks = 2;
    CHECK(h.request(1, 16) == Flow::error);
    CHECK(h.sh->events == "back1 ");
    CHECK(h.rt->bs[0].cached && h.rt->bs[2].cached);
}

void test_host_pressure_frees_idle_and_skips_active_swap() {
    // No idle slots. A successful host admission gets one retry, including on resume.
    for (const bool force : {false, true}) {
        Harness h(1);
        h.rt->conversations.emplace(1 << 20, 1);
        h.opts.conversation_cache_min_free_mib = 0;
        h.sh->host_refusals = 1;
        CHECK(h.rt->pool_back(0, 128, true, force).ok());
        CHECK(h.sh->kv_back_calls == 2);
        h.sh->kv_back_calls = 0;
        h.sh->host_refusals = 3;
        auto r = h.rt->pool_back(0, 128, true, force);
        CHECK(r.status == basalt::model::Status::Refused && r.host_pressure && h.sh->kv_back_calls == 2);
    }
    // Immediate host pressure on force_yield skips ripe RAM-yield and falls through to pool_park(yield=false).
    {
        Harness h(3);
        h.idle(1);
        h.idle(2);
        h.sh->host_pressure_at = 1;
        const basalt::model::Result r = h.rt->pool_back(0, 128, true, true);
        CHECK(r.status == basalt::model::Status::Refused && r.host_pressure);
        CHECK(h.sh->parks == 2);
    }
    // Immediate host pressure on normal pool_back still drops/frees idle conversations.
    {
        Harness h(3);
        h.idle(1);
        h.idle(2);
        h.sh->host_pressure_at = 1;
        const basalt::model::Result r = h.rt->pool_back(0, 128, true, false);
        CHECK(r.status == basalt::model::Status::Refused && r.host_pressure);
        CHECK(h.sh->parks == 2);
    }
    // Transition from VRAM refusal (call 1) to host pressure (call 2) falls through to yield=false drops on both paths.
    for (const bool force : {false, true}) {
        Harness h(3);
        h.idle(1);
        h.idle(2);
        h.sh->parks_needed = 2;
        h.sh->host_pressure_at = 2;
        const basalt::model::Result r = h.rt->pool_back(0, 128, true, force);
        CHECK(r.status == basalt::model::Status::Refused && r.host_pressure);
        CHECK(h.sh->parks == 2);
    }
    // Under host pressure with min_tokens=0, idle conversations skip RAM capture and drop instead of moving RAM->RAM.
    for (const bool force : {false, true}) {
        Harness h(3);
        h.opts.conversation_cache_min_tokens = 0;
        h.rt->conversations.emplace(0, 0);
        h.idle(1);
        h.idle(2);
        h.sh->host_pressure_parks = 1;
        CHECK(h.rt->pool_back(0, 128, true, force).ok());
        CHECK(h.sh->parks == 1 && h.sh->state_saves == 0);
    }
    // pool_admit with host pressure does NOT preempt/swap out a younger active slot.
    {
        Harness h(3);
        h.rt->bs[1].active = true;
        h.rt->bs[1].p = 100;
        h.sh->host_pressure_at = 1;
        const basalt::model::Result r = h.rt->pool_admit(0, 128, 128);
        CHECK(r.status == basalt::model::Status::Refused && r.host_pressure);
        CHECK(h.rt->bs[1].active && !h.rt->bs[1].swapped && h.sh->state_saves == 0);
    }
    // pool_admit with host pressure and nothing running still releases a partial read.
    {
        Harness h(3);
        h.rt->bs[2].partial = true;
        h.rt->bs[2].ids = {1, 2, 3, 4};
        h.rt->bs[2].cached = true;
        h.sh->host_pressure_at = 1;
        const basalt::model::Result r = h.rt->pool_admit(0, 128, 128);
        CHECK(r.status == basalt::model::Status::Refused && r.host_pressure);
        CHECK(!h.rt->bs[2].partial && h.sh->parks >= 1);
    }
    // next_batch_window with host pressure does NOT swap out a younger active slot.
    {
        Harness h(3);
        h.rt->bs[0].active = true;
        h.rt->bs[0].p = 100;
        h.rt->bs[1].active = true;
        h.rt->bs[1].p = 50;
        h.sh->host_pressure_at = 1;
        h.rt->next_batch_window();
        CHECK(h.rt->bs[0].active && !h.rt->bs[0].swapped && h.sh->state_saves == 0);
        CHECK(!h.rt->bs[1].swapped);
    }
}

}  // namespace

int main() {
    test_force_yield_no_idle_when_the_back_already_fits();
    test_force_yield_parks_one_when_one_is_enough();
    test_force_yield_parks_two_when_two_are_needed();
    test_normal_back_does_not_force_idle_when_experts_want_no_room();
    test_younger_swapped_slot_is_offered_after_an_older_one_cannot_fit();
    test_swapped_slot_that_cannot_resume_ends_instead_of_spinning();
    test_new_batch_gets_a_fresh_grace_after_the_previous_batch_drains();
    test_release_inside_the_grace_offers_the_swapped_slots_again();
    test_copy_source_protected_in_pool_yield_and_read();
    test_request_backs_before_copy_without_parking_source();
    test_request_backs_before_copy_without_parking_solo_slot_0();
    test_request_backs_after_copy_and_then_may_park_source();
    test_request_counts_only_cold_tokens_for_preemption();
    test_host_pressure_frees_idle_and_skips_active_swap();
    if (g_fail) return 1;
    std::printf("resume_yield_test: ok\n");
    return 0;
}
