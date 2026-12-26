// tests/program/resume_yield_test.cpp - a preempted slot's resume offer (CPU only): pool_back's force-yield parks no
// idle conversation when the pool already backs the positions, parks eligible idle conversations one at a time until
// the back fits, next_batch_window offers the pool to a younger swapped slot even when an older one cannot fit, and a
// swapped slot that cannot resume ends its request with `room` after its grace instead of spinning silently. A drained
// batch resets that grace so the next swapped batch gets its own and a pending PFREE inside it can still free room.
// Then the grace of a recently idle conversation: a prompt with a full chunk to read moves it out before the back and
// before the read, a shorter one leaves it, one no tier keeps stays, and the slot a prompt's start is copied from stays
// until the copy.
#include "session_runtime.hpp"

#include <chrono>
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
    int room_parks = 0;    // the experts want room until this many conversations left VRAM
    int read_parks = 0;    // a read wants room for its buffers until this many did
    bool copies = false;   // a slot's checkpoint can be copied to another slot
    bool stop_at_back = false;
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
    bool copies_cells() const override { return sh->copies; }
    basalt::model::Result copy_cells_from(basalt::model::ModelSession& from, int64_t) override {
        sh->note("copy", static_cast<FakeSession&>(from).slot);
        return {};
    }
    basalt::model::Result running_state(int64_t pos, bool save, basalt::core::RunningState& s) override {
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

    /// No tier keeps a conversation: RAM admits no capture, and there is no disk tier.
    void no_tier() {
        opts.conversation_cache_min_tokens = 0;
        opts.conversation_cache_min_free_mib = INT32_MAX;
        rt->conversations.emplace(0, 0);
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

constexpr int kChunk = 512;
static_assert(Runtime::waive_park_grace(kChunk, kChunk));
static_assert(!Runtime::waive_park_grace(kChunk - 1, kChunk));
static_assert(!Runtime::waive_park_grace(8 * kChunk, 0));   // a model with no chunk
static_assert(!Runtime::waive_park_grace(0, kChunk));       // a back no prompt read follows

void test_a_full_chunk_parks_a_recent_conversation_before_the_back_and_the_read() {
    {
        Harness h(2);
        h.recent(0);
        h.sh->chunk = kChunk;
        h.sh->room_parks = 1;
        CHECK(h.rt->pool_admit(1, 600, /*cold=*/kChunk).ok());
        CHECK(h.sh->events == "park0 back1 ");
        CHECK(!h.rt->bs[0].cached);
        CHECK(h.sh->room_take_calls == 1);   // the experts take the room it left
    }
    {   // a request that is no batch admission
        Harness h(2);
        h.recent(1);
        h.sh->chunk = kChunk;
        h.sh->room_parks = 1;
        CHECK(h.rt->pool_back(0, 600, false, /*force_yield=*/false, /*cold=*/kChunk).ok());
        CHECK(h.sh->events == "park1 back0 ");
    }
    {   // the read's own buffers
        Harness h(2);
        h.recent(0);
        h.sh->chunk = kChunk;
        h.sh->read_parks = 1;
        CHECK(h.rt->pool_yield_read(1, kChunk));
        CHECK(h.sh->events == "park0 ");
    }
    {   // the longest idle first, and no more than the room asks for
        Harness h(3);
        h.recent(0);
        h.recent(1);
        h.rt->bs[1].idle_busy -= 5.0;
        h.sh->chunk = kChunk;
        h.sh->room_parks = 1;
        CHECK(h.rt->pool_admit(2, 600, /*cold=*/kChunk).ok());
        CHECK(h.sh->events == "park1 back2 ");
        CHECK(h.rt->bs[0].cached);
    }
}

void test_a_short_read_keeps_the_grace() {
    Harness h(2);
    h.recent(0);
    h.sh->chunk = kChunk;
    h.sh->room_parks = h.sh->read_parks = 1;
    CHECK(h.rt->pool_admit(1, 600, /*cold=*/kChunk - 1).ok());
    CHECK(h.rt->pool_yield_read(1, kChunk - 1));
    CHECK(h.rt->pool_back(1, 600, true).ok());   // a decode window's back
    CHECK(h.sh->events == "back1 back1 ");
    CHECK(h.rt->bs[0].cached);
    h.rt->bs[0].idle_busy -= Runtime::kParkAfterBusy;   // past the grace it goes, whatever the read
    CHECK(h.rt->pool_admit(1, 600, /*cold=*/1).ok());
    CHECK(!h.rt->bs[0].cached);
}

void test_nothing_parks_without_a_wish_for_room_or_without_a_chunk() {
    {
        Harness h(2);
        h.recent(0);
        h.sh->chunk = kChunk;
        CHECK(h.rt->pool_admit(1, 600, /*cold=*/8 * kChunk).ok());
        CHECK(h.rt->pool_yield_read(1, 8 * kChunk));
        CHECK(h.sh->events == "back1 ");
        CHECK(h.rt->bs[0].cached);
    }
    {
        Harness h(2);
        h.recent(0);
        h.sh->room_parks = h.sh->read_parks = 1;
        CHECK(h.rt->pool_admit(1, 600, /*cold=*/8 * kChunk).ok());
        CHECK(h.rt->pool_yield_read(1, 8 * kChunk));
        CHECK(h.sh->events == "back1 ");
        CHECK(h.rt->bs[0].cached);
    }
}

void test_a_conversation_no_tier_keeps_stays() {
    Harness h(2);
    h.recent(0);
    h.no_tier();
    h.sh->chunk = kChunk;
    h.sh->room_parks = h.sh->read_parks = 1;
    CHECK(h.rt->pool_admit(1, 600, /*cold=*/kChunk).ok());
    CHECK(h.rt->park_refused(0));
    CHECK(h.rt->pool_yield_read(1, kChunk));
    CHECK(h.sh->events == "back1 ");
    CHECK(h.rt->bs[0].cached);
    CHECK((h.rt->bs[0].ids == std::vector<int32_t>{1, 2}));
}

void test_a_copy_source_is_not_offered() {
    {
        Harness h(3);
        h.recent(0);
        h.recent(1);
        h.sh->chunk = kChunk;
        h.sh->room_parks = 2;
        h.rt->park_keep = 0;
        CHECK(h.rt->pool_admit(2, 600, /*cold=*/kChunk).ok());
        CHECK(h.sh->events == "park1 back2 ");
        CHECK(h.rt->bs[0].cached);
        h.rt->park_keep = -1;   // copied
        CHECK(h.rt->pool_admit(2, 600, /*cold=*/kChunk).ok());
        CHECK(h.sh->events == "park1 back2 park0 back2 ");
    }
    {   // the solo session's conversation is slot 0's
        Harness h(2);
        h.opts.conversation_idle_seconds = 0;
        h.rt->live = {1, 2};
        h.rt->live_ok = true;
        h.rt->solo_idle_busy = h.rt->busy_now();
        h.sh->chunk = kChunk;
        h.sh->room_parks = 1;
        h.rt->park_keep = 0;
        CHECK(h.rt->pool_admit(1, 600, /*cold=*/kChunk).ok());
        CHECK(h.sh->events == "back1 ");
        CHECK(h.rt->live_ok);
        h.rt->park_keep = -1;
        CHECK(h.rt->pool_admit(1, 600, /*cold=*/kChunk).ok());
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

void test_a_request_backs_its_room_before_the_copy_without_parking_the_source() {
    Harness h(3);
    source_and_bystander(h);
    h.recent(1);   // the request's slot holds a conversation: its room is backed before restore() looks for a source
    h.rt->bs[1].ids = {40, 41};
    h.sh->room_parks = 2;
    CHECK(h.request(1, 16) == Flow::error);   // the test's back ends it
    CHECK(h.sh->events == "park2 back1 ");
    CHECK(h.rt->bs[0].cached && h.rt->bs[0].checks.size() == 1);
    CHECK(h.rt->active_slot() == 0 && h.rt->park_keep == -1);
}

void test_a_request_backs_its_room_after_the_copy_and_then_may_park_the_source() {
    Harness h(3);
    source_and_bystander(h);
    h.sh->room_parks = 1;
    CHECK(h.request(1, 16) == Flow::error);   // slot 1 is empty: the copy comes first
    CHECK(h.sh->events.starts_with("copy0 park0 back1 "));
}

void test_a_request_counts_only_the_tokens_it_will_read() {
    Harness h(3);
    source_and_bystander(h);
    h.recent(1);
    h.rt->bs[1].ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};   // 4 of the 16 are new: under a chunk
    h.sh->room_parks = 2;
    CHECK(h.request(1, 16) == Flow::error);
    CHECK(h.sh->events == "back1 ");
    CHECK(h.rt->bs[0].cached && h.rt->bs[2].cached);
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
    test_a_full_chunk_parks_a_recent_conversation_before_the_back_and_the_read();
    test_a_short_read_keeps_the_grace();
    test_nothing_parks_without_a_wish_for_room_or_without_a_chunk();
    test_a_conversation_no_tier_keeps_stays();
    test_a_copy_source_is_not_offered();
    test_a_request_backs_its_room_before_the_copy_without_parking_the_source();
    test_a_request_backs_its_room_after_the_copy_and_then_may_park_the_source();
    test_a_request_counts_only_the_tokens_it_will_read();
    if (g_fail) return 1;
    std::printf("resume_yield_test: ok\n");
    return 0;
}
