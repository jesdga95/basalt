// tests/program/preempt_admit_test.cpp - an admission takes no free KV pool room while a preempted slot waits to
// resume, even before the next batch round refreshes pool_ready_ (CPU only).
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
    std::vector<int64_t> held;
    int64_t cap = 1 << 20;

    int64_t total() const {
        int64_t s = 0;
        for (const int64_t h : held) s += h;
        return s;
    }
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
    bool fits_after(int b, int64_t positions, int freed_slot) const {
        int64_t others = 0;
        for (size_t i = 0; i < held.size(); ++i)
            if ((int) i != b && (int) i != freed_slot) others += held[i];
        return others + positions <= cap;
    }
};

struct FakeSession final : basalt::model::ModelSession {
    Pool* pool;
    int slot;
    int64_t position = 0;
    FakeSession(Pool* p, int b) : pool(p), slot(b) {}

    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
        if (r.pos + r.n_tokens > pool->held[(size_t) slot] && !pool->take(slot, r.pos + r.n_tokens))
            return {basalt::model::Status::Error, "KV pool full"};
        position = r.pos + r.n_tokens;
        for (int i = 0; i < r.n_tokens; ++i)
            if (r.row_tokens) r.row_tokens[i] = 7;
        if (r.next_token) *r.next_token = 7;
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
    int kv_fits_after(int64_t positions, const ModelSession& freed) override {
        const auto& other = static_cast<const FakeSession&>(freed);
        return pool->fits_after(slot, positions, other.slot) ? 1 : 0;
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

    explicit Harness(int slots, int64_t cap) {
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
        pool.cap = cap;
        started.model = std::make_unique<FakeModel>();
        for (int b = 0; b < slots; ++b) started.sessions.push_back(std::make_unique<FakeSession>(&pool, b));
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->bs.resize((size_t) slots);
        rt->slot_sampling.resize((size_t) slots);
        rt->conversations.emplace(0, 0);
        rt->check_pool = 64;
        rt->check_bytes = sizeof(int64_t);
        rt->policy.emplace(1);
        rt->bpolicy.emplace(1);
    }

    bool admit(int b, int n_prompt, int max_new = 64) {
        std::vector<int32_t> prompt((size_t) n_prompt);
        for (int i = 0; i < n_prompt; ++i) prompt[(size_t) i] = (b * 31 + i) % 200 + 1;
        const uint64_t h = rt->hold_prompt({prompt, false});
        {
            std::lock_guard<std::mutex> lk(rt->in_mu);
            rt->in_lines.push_back("BGEN " + std::to_string(b) + " " + std::to_string(max_new) + " #" + std::to_string(h));
        }
        CHECK(rt->dispatch() == Flow::next);
        return rt->bs[(size_t) b].active;
    }
};

// Preemption happens during admission before next_batch_window() has ever populated pool_ready_.
// A subsequent smaller admission that would fit in the remaining free pool must wait (BWAIT) instead of
// stealing free room ahead of the preempted slot.
void test_admit_waits_for_preempted_before_first_round() {
    Harness h(4, 240);
    CHECK(h.admit(0, 79));   // backs 80 (79 + 1)
    CHECK(h.admit(1, 109));  // backs 110 (total 190 / 240, free 50)
    const auto now = Clock::now();
    h.rt->bs[0].t0 = now - std::chrono::seconds(2);
    h.rt->bs[1].t0 = now - std::chrono::seconds(1);

    // Slot 2 asks for 180: neither slot 0's end (50+80=130) nor slot 1's end (50+110=160) covers 180,
    // so preempt_for swaps out slot 1 and slot 0, leaving 60 pages free while slots 0 & 1 are swapped.
    CHECK(h.admit(2, 179));
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);
    CHECK(h.rt->bs[1].active && h.rt->bs[1].swapped);
    CHECK(h.rt->pool_waiting() == 2);
    CHECK(!h.rt->slot_ready(0));
    CHECK(!h.rt->slot_ready(1));

    // Before next_batch_window() runs, slot 3 asks for 50 (fits in the 60 free pages, and fits after slot 2 ends).
    // It must wait (BWAIT) rather than stealing free room from the preempted slots.
    CHECK(!h.admit(3, 49));
    CHECK(h.pool.held[3] == 0);
}

// Same invariant after next_batch_window() has populated pool_ready_ with 1s: swap_out during admission
// must mark the swapped slot waiting immediately.
void test_admit_waits_after_round_populated_pool_ready() {
    Harness h(4, 240);
    CHECK(h.admit(0, 79));
    CHECK(h.admit(1, 109));
    const auto now = Clock::now();
    h.rt->bs[0].t0 = now - std::chrono::seconds(2);
    h.rt->bs[1].t0 = now - std::chrono::seconds(1);

    CHECK(h.rt->next_batch_window());   // populates pool_ready_ = {1, 1, 1, 1}
    CHECK(h.admit(2, 179));             // preempts slots 1 and 0
    CHECK(h.rt->bs[0].swapped && h.rt->bs[1].swapped);
    CHECK(h.rt->pool_waiting() == 2);
    CHECK(!h.rt->slot_ready(0) && !h.rt->slot_ready(1));

    CHECK(!h.admit(3, 49));
    CHECK(h.pool.held[3] == 0);
}

// When the only running slot ends and frees the entire pool, a new admission arriving before next_batch_window()
// must not jump ahead of the waiting swapped slot; the swapped slot resumes first.
void test_swapped_slot_resumes_before_new_admission_when_pool_frees() {
    Harness h(4, 240);
    CHECK(h.admit(0, 79));
    CHECK(h.admit(1, 109));
    const auto now = Clock::now();
    h.rt->bs[0].t0 = now - std::chrono::seconds(2);
    h.rt->bs[1].t0 = now - std::chrono::seconds(1);

    CHECK(h.admit(2, 179, /*max_new=*/1));   // preempts slots 1 and 0; slot 2 has max_new=1 (already at limit after prefill)
    CHECK(h.rt->bs[0].swapped && h.rt->bs[1].swapped);

    // End slot 2 explicitly so its idle conversation can yield to the waiting swapped slots.
    h.rt->end_slot(2, "stop");
    CHECK(!h.rt->bs[2].active);
    CHECK(h.rt->pool_waiting() == 2);

    // Slot 3 asks for 200 pages before next_batch_window() runs swap_in: must wait (BWAIT), not steal the pool.
    CHECK(!h.admit(3, 199));
    CHECK(h.pool.held[3] == 0);

    // Next round resumes both preempted slots cleanly (80 + 110 + 2 <= 240).
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && !h.rt->bs[0].swapped);
    CHECK(h.rt->bs[1].active && !h.rt->bs[1].swapped);
}

// Preserved behavior from continuous.md: while a preempted slot waits, an admission that no single running slot's
// end can cover may still preempt running slots through preempt_for().
void test_large_admission_may_still_preempt_running_while_another_waits() {
    Harness h(4, 240);
    CHECK(h.admit(0, 89));   // backs 90
    CHECK(h.admit(1, 89));   // backs 90 (total 180 / 240, free 60)
    CHECK(h.admit(2, 49));   // backs 50 (total 230 / 240, free 10)
    const auto now = Clock::now();
    h.rt->bs[0].t0 = now - std::chrono::seconds(3);
    h.rt->bs[1].t0 = now - std::chrono::seconds(2);
    h.rt->bs[2].t0 = now - std::chrono::seconds(1);

    CHECK(h.rt->swap_out(2));   // slot 2 is now swapped (free = 60, running = slots 0 & 1 at 90 each)
    CHECK(h.rt->pool_waiting() == 1);

    // Slot 3 asks for 160: neither slot 0's end (60+90=150 < 160) nor slot 1's end (60+90=150 < 160) covers it,
    // so preempt_for still preempts running slots and admits slot 3.
    CHECK(h.admit(3, 159));
    CHECK(h.rt->bs[3].active && !h.rt->bs[3].swapped);
}

}  // namespace

int main() {
    test_admit_waits_for_preempted_before_first_round();
    test_admit_waits_after_round_populated_pool_ready();
    test_swapped_slot_resumes_before_new_admission_when_pool_frees();
    test_large_admission_may_still_preempt_running_while_another_waits();
    std::printf(g_fail ? "preempt_admit_test: %d failed\n" : "preempt_admit_test: ok\n", g_fail);
    return g_fail != 0;
}
