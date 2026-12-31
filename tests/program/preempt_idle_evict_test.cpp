// tests/program/preempt_idle_evict_test.cpp - preemptive idle-slot eviction before cold prefill (CPU only):
// preserves the 15 s warm grace for short turns and decode windows, parks the largest unripe idle slot(s) losslessly
// BEFORE kv_back/prefill when a cold read would degrade chunks or exhaust room, respects park_refused without dropping
// or retrying, and verifies end-to-end BGEN admit_room cold-vs-warm prompt accounting.
#include "session_runtime.hpp"

#include "basalt/platform/clock.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct Shared {
    std::vector<std::string> events;
    std::vector<int> parked_slots;
    std::vector<int64_t> preempt_prompt_tokens;
    std::vector<int> preempt_idle_counts;
    int preempt_calls = 0;
    int kv_room_take_calls = 0;
    int kv_back_calls = 0;
    uint64_t total_vram_limit = 0;      // >0: prompt_preempt_wanted fires while live_kv + grow > limit
    uint64_t read_preempt_limit = 0;    // >0: prompt_preempt_wanted(0, tokens) fires while live_kv > limit
    uint64_t ripe_kv_want = 0;          // returned by kv_room_wanted while live_kv > ripe_kv_keep
    uint64_t ripe_kv_keep = 0;
    uint64_t ripe_read_want = 0;        // returned by prompt_room_wanted while live_kv > ripe_read_keep
    uint64_t ripe_read_keep = 0;
    uint64_t refuse_above_kv = 0;       // >0: kv_back refuses while live_kv + grow > limit, and restore_cells a mount that would pass it
    int64_t short_read_threshold = 256; // prompts <= this never trigger preemptive eviction
    std::vector<uint64_t> slot_kv_bytes;
    uint64_t bytes_per_token = 1024;
    bool gives_back = true;             // a refused restore leaves the slot without KV
    bool errs_after_refusal = false;    // the restore after a refused one fails, with nothing backed
    bool refused_once = false;
    bool keep_slot_cells = true;
    bool copies = false;

    uint64_t total_kv() const {
        uint64_t s = 0;
        for (uint64_t b : slot_kv_bytes) s += b;
        return s;
    }
    bool room_for(int slot, uint64_t bytes) const {
        const uint64_t held = slot_kv_bytes[(size_t) slot];
        return refuse_above_kv == 0 || bytes <= held || total_kv() - held + bytes <= refuse_above_kv;
    }
};

struct PreemptSession final : basalt::model::ModelSession {
    Shared* sh = nullptr;
    int slot = 0;
    struct Head { uint64_t hash = 0; int64_t position = 0; } state{};
    std::vector<int32_t> cells;
    bool needs_backing = false;
    bool variable = false;
    int mounts = 0;

    PreemptSession(Shared* s, int b) : sh(s), slot(b) {}

    static uint64_t step(uint64_t h, int32_t tok) { return h * 6364136223846793005ULL + uint32_t(tok) + 1; }

    basalt::model::Result feed(const int32_t* tokens, int n, int64_t pos) {
        if (pos == 0) state = {};
        if (pos != state.position || pos < 0 || (size_t) pos > cells.size())
            return {basalt::model::Status::Error, "bad position"};
        cells.resize((size_t) pos);
        for (int i = 0; i < n; ++i) {
            state.hash = step(state.hash, tokens[i]);
            ++state.position;
            cells.push_back(tokens[i]);
        }
        return {};
    }

    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        sh->events.push_back("prefill:" + std::to_string(slot) + ":" + std::to_string(r.n_tokens));
        if (needs_backing && sh->refuse_above_kv && sh->slot_kv_bytes[(size_t) slot] < (uint64_t) (r.pos + r.n_tokens) * sh->bytes_per_token)
            sh->events.push_back("unbacked:" + std::to_string(slot));
        auto res = feed(r.tokens, r.n_tokens, r.pos);
        if (res.ok() && r.progress) r.progress(r.n_tokens);
        return res;
    }

    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
        for (int i = 0; i < r.n_tokens; ++i) {
            auto res = feed(r.tokens + i, 1, r.pos + i);
            if (!res.ok()) return res;
            const int32_t next = (int32_t) (state.hash % 200) + 1;
            if (r.row_tokens) r.row_tokens[i] = next;
            if (r.next_token) *r.next_token = next;
        }
        return {};
    }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }

    size_t running_bytes() const override { return sizeof(Head) + (variable ? 2 : 0); }
    size_t fixed_running_bytes() const override { return needs_backing ? running_bytes() : 0; }
    basalt::model::Result running_state(int64_t pos, bool save, basalt::core::RunningState& out) override {
        if (save && pos != state.position) return {basalt::model::Status::Error, "bad checkpoint pos"};
        if (!save && needs_backing && sh->slot_kv_bytes[slot] < (uint64_t) pos * sh->bytes_per_token)
            return {basalt::model::Status::Error, "slot not backed through position"};
        out = {};
        out.head.resize(sizeof(Head) + (variable && pos > 30000 ? 1 : 0));
        if (save) std::memcpy(out.head.data(), &state, sizeof state);
        return {};
    }
    basalt::model::Result running_restored(int64_t pos, const uint8_t* head) override {
        std::memcpy(&state, head, sizeof state);
        if (state.position != pos) return {basalt::model::Status::Error, "bad restored pos"};
        return {};
    }
    size_t cells_bytes(int64_t positions) const override {
        return sh->keep_slot_cells ? (size_t) positions * sizeof(int32_t) + sizeof(basalt::core::ConversationKv) : 0;
    }
    bool copies_cells() const override { return sh->copies; }
    bool can_copy_cells_from(const ModelSession&, int64_t) const override { return false; }
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        kv.clear();
        kv.resize(1);
        kv[0].cells = positions;
        kv[0].heads = 1;
        kv[0].head_dim = 2;
        kv[0].page_size = 1;
        kv[0].k.resize_for_overwrite((size_t) positions * sizeof(int32_t));
        const size_t nbytes = (size_t) positions * sizeof(int32_t);
        if ((size_t) positions <= cells.size() && nbytes > 0) {
            kv[0].k.visit(0, nbytes, [&](uint8_t* out, size_t n, size_t off) {
                std::memcpy(out, reinterpret_cast<const uint8_t*>(cells.data()) + off, n);
                return true;
            });
        }
        return {};
    }
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        if (sh->errs_after_refusal && sh->refused_once) return {basalt::model::Status::Error, "not mounted"};
        if (!sh->room_for(slot, (uint64_t) positions * sh->bytes_per_token)) {
            sh->refused_once = true;
            sh->events.push_back("refused:" + std::to_string(slot));
            if (sh->gives_back) sh->slot_kv_bytes[(size_t) slot] = 0;   // as a model that unmaps a shared prefix first
            return {basalt::model::Status::Refused, "no room"};
        }
        ++mounts;
        if (needs_backing) sh->slot_kv_bytes[slot] = (uint64_t) positions * sh->bytes_per_token;
        if (kv.size() != 1 || kv[0].cells < positions) return {basalt::model::Status::Error, "bad kv"};
        cells.resize((size_t) positions);
        if (positions > 0 && !kv[0].k.read(cells.data(), 0, cells.size() * sizeof(int32_t)))
            return {basalt::model::Status::Error, "short kv"};
        return {};
    }
    std::vector<CardKv> kv_by_card() const override {
        if ((size_t) slot >= sh->slot_kv_bytes.size() || sh->slot_kv_bytes[(size_t) slot] == 0) return {};
        return {{0, sh->slot_kv_bytes[(size_t) slot]}};
    }
    basalt::model::Result kv_back(int64_t positions) override {
        ++sh->kv_back_calls;
        sh->events.push_back("kv_back:" + std::to_string(slot) + ":" + std::to_string(positions));
        const uint64_t need = (uint64_t) positions * sh->bytes_per_token;
        const uint64_t cur = (size_t) slot < sh->slot_kv_bytes.size() ? sh->slot_kv_bytes[(size_t) slot] : 0;
        const uint64_t grow = need > cur ? need - cur : 0;
        if (sh->refuse_above_kv > 0 && sh->total_kv() + grow > sh->refuse_above_kv)
            return {basalt::model::Status::Refused, "pool short"};
        if ((size_t) slot < sh->slot_kv_bytes.size())
            sh->slot_kv_bytes[(size_t) slot] = std::max(cur, need);
        return {};
    }
    void kv_trim(int64_t positions) override {
        if (positions == 0 && (size_t) slot < sh->slot_kv_bytes.size() && sh->slot_kv_bytes[(size_t) slot] > 0) {
            sh->parked_slots.push_back(slot);
            sh->events.push_back("park:" + std::to_string(slot));
            sh->slot_kv_bytes[(size_t) slot] = 0;
        }
    }
    uint64_t kv_room_wanted(int64_t) override {
        return sh->ripe_kv_want > 0 && sh->total_kv() > sh->ripe_kv_keep ? sh->ripe_kv_want : 0;
    }
    uint64_t prompt_room_wanted(int64_t) override {
        return sh->ripe_read_want > 0 && sh->total_kv() > sh->ripe_read_keep ? sh->ripe_read_want : 0;
    }
    uint64_t prompt_preempt_wanted(int64_t positions, int64_t prompt_tokens,
                                   const ModelSession* const* idle, int n_idle) override {
        ++sh->preempt_calls;
        sh->preempt_prompt_tokens.push_back(prompt_tokens);
        sh->preempt_idle_counts.push_back(n_idle);
        if (prompt_tokens <= sh->short_read_threshold) return 0;
        uint64_t idle_kv = 0;
        for (int i = 0; i < n_idle; ++i) {
            const auto* s = dynamic_cast<const PreemptSession*>(idle[i]);
            if (s && (size_t) s->slot < sh->slot_kv_bytes.size()) idle_kv += sh->slot_kv_bytes[(size_t) s->slot];
        }
        if (idle_kv == 0) return 0;
        if (positions == 0) {
            if (sh->read_preempt_limit > 0 && sh->total_kv() > sh->read_preempt_limit)
                return sh->total_kv() - sh->read_preempt_limit;
            return 0;
        }
        const uint64_t need_slot = (uint64_t) positions * sh->bytes_per_token;
        const uint64_t cur_slot = (size_t) slot < sh->slot_kv_bytes.size() ? sh->slot_kv_bytes[(size_t) slot] : 0;
        const uint64_t grow = need_slot > cur_slot ? need_slot - cur_slot : 0;
        if (sh->total_vram_limit > 0 && sh->total_kv() + grow > sh->total_vram_limit)
            return sh->total_kv() + grow - sh->total_vram_limit;
        return 0;
    }
    void kv_room_take() override {
        ++sh->kv_room_take_calls;
        sh->events.push_back("room_take:" + std::to_string(slot));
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
    std::unique_ptr<SessionRuntime> rt;
    std::shared_ptr<Shared> sh = std::make_shared<Shared>();
    std::vector<PreemptSession*> sessions;

    explicit Harness(int slots, size_t ram_budget = 64ull << 20, int64_t min_tokens = 1, size_t ram_slots = 8) {
        opts.batch = slots;
        opts.max_context = 524288;
        opts.prompt_cache = 6;
        opts.grammar = false;
        opts.suffix_draft = 0;
        opts.conversation_cache_mib = (int64_t) (ram_budget >> 20);
        opts.conversation_cache_slots = (int) ram_slots;
        opts.conversation_cache_min_tokens = min_tokens;
        opts.conversation_cache_min_free_mib = 0;
        opts.conversation_cache_prefault_mib = 0;
        opts.conversation_idle_seconds = 0;
        opts.eos_ids.clear();
        opts.turn_token = -1;
        sh->slot_kv_bytes.assign((size_t) slots, 0);
        started.model = std::make_unique<FakeModel>();
        for (int b = 0; b < slots; ++b) {
            auto s = std::make_unique<PreemptSession>(sh.get(), b);
            sessions.push_back(s.get());
            started.sessions.push_back(std::move(s));
        }
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->bs.resize((size_t) slots);
        rt->slot_sampling.resize((size_t) slots);
        rt->conversations.emplace(ram_budget, ram_slots);
        rt->check_pool = 64;
        rt->check_bytes = sizeof(PreemptSession::Head);
        rt->policy.emplace(1);
        rt->bpolicy.emplace(1);
        rt->busy_s = 100.0;
    }

    void make_idle(int b, double idle_busy, uint64_t kv_bytes, size_t n_tok = 64) {
        Runtime::BSlot& sl = rt->bs[(size_t) b];
        sl.active = false;
        sl.swapped = false;
        sl.cached = true;
        sl.partial = false;
        sl.ids.resize(n_tok);
        for (size_t i = 0; i < n_tok; ++i) sl.ids[i] = (int32_t) ((b * 17 + i) % 200) + 1;
        sl.idle_busy = idle_busy;
        sl.idle_decode_busy = rt->decode_busy_s;
        sl.idle_wall = Clock::now();
        sessions[(size_t) b]->cells = sl.ids;
        sessions[(size_t) b]->state = {12345ULL + (uint64_t) b, (int64_t) n_tok};
        sh->slot_kv_bytes[(size_t) b] = kv_bytes;
    }
};

// The next turn forks at 30k. Admission backs the 40k prompt, while mounting the old branch needs 60k.
void test_parked_branch_longer_than_prompt() {
    enum Case { fixed, short_live, short_checkpoint, variable, padded_checkpoint };
    for (auto mode : {fixed, short_live, short_checkpoint, variable, padded_checkpoint}) {
        Harness h(4);
        h.sh->copies = true;
        auto& src = *h.sessions[2];
        auto& dst = *h.sessions[3];
        src.variable = dst.variable = mode == variable || mode == padded_checkpoint;
        dst.needs_backing = !dst.variable;
        std::vector<int32_t> prompt(60000, 23);
        basalt::core::SavedConversation image;
        auto capture = [&](ConvCheckpoint& c, int start) {
            CHECK(src.feed(prompt.data() + start, 30000, start).ok());
            c.ids = src.cells;
            basalt::core::RunningState state;
            CHECK(src.running_state(src.state.position, true, state).ok());
            c.state_a.resize(state.head.size());
            std::memcpy(c.state_a.data(), state.head.data(), state.head.size());
        };
        capture(image.checkpoints.emplace_back(), 0);
        capture(image.live, 30000);
        CHECK(src.save_cells(image.kv, 60000).ok());
        if (mode == short_live) image.live.state_a.resize(sizeof(src.state) - 1);
        if (mode == short_checkpoint) image.checkpoints.front().state_a.resize(sizeof(src.state) - 1);
        if (mode == padded_checkpoint) image.checkpoints.front().state_a.resize(dst.running_bytes());
        h.rt->conversations->put_slot(std::move(image), 4);

        prompt.resize(40000);
        prompt[30000] = 25;
        auto handle = h.rt->hold_prompt({prompt, false});
        h.rt->in_lines.push_back("BGEN 3 2 #" + std::to_string(handle));
        CHECK(h.rt->dispatch() == Flow::next);
        const bool valid = mode == fixed || mode == variable;
        CHECK(dst.mounts == (valid ? 1 : 0));
        uint64_t hash = 0;
        // BGEN leaves the final prompt token for decode.
        for (size_t i = 0; i + 1 < prompt.size(); ++i) hash = PreemptSession::step(hash, prompt[i]);
        CHECK(dst.state.position == (int64_t) prompt.size() - 1);
        CHECK(dst.state.hash == hash);
        const auto& events = h.sh->events;
        CHECK(std::find(events.begin(), events.end(), valid ? "prefill:3:9999" : "prefill:3:39999") != events.end());
    }
}

#include "preempt_idle_evict_parked_branch.inc"

void test_short_warm_turn_preserves_grace() {
    Harness h(4);
    h.sh->total_vram_limit = 1000 * h.sh->bytes_per_token;   // tight VRAM limit
    h.make_idle(2, 98.0, 2000 * h.sh->bytes_per_token);      // unripe (2 s < 15 s)
    // Short warm continuation (128 new tokens <= short_read_threshold 256): grace preserved!
    const auto r = h.rt->pool_admit(3, 512, 128);
    CHECK(r.ok());
    CHECK(h.sh->parked_slots.empty());
    CHECK(h.rt->bs[2].cached);
    CHECK(h.rt->conversations->size() == 0);
}

void test_decode_window_preserves_grace() {
    Harness h(4);
    h.sh->total_vram_limit = 1000 * h.sh->bytes_per_token;
    h.make_idle(2, 98.0, 2000 * h.sh->bytes_per_token);      // unripe (2 s < 15 s)
    // Decode window passes prompt_tokens = 0 (default): never calls prompt_preempt_wanted.
    const auto r = h.rt->pool_back(3, 4096, true);
    CHECK(r.ok());
    CHECK(h.sh->preempt_calls == 0);
    CHECK(h.sh->parked_slots.empty());
    CHECK(h.rt->bs[2].cached);
}

void test_cold_prefill_preempts_largest_before_kv_back() {
    Harness h(4);
    const uint64_t M = 1ull << 20;
    h.sh->bytes_per_token = 12 * 1024;
    h.sh->total_vram_limit = 5000 * M;                       // 5 GiB total headroom before chunk shrink
    h.make_idle(1, 90.0, 64 * M);                            // unripe (10 s), small warm slot
    h.make_idle(2, 99.0, 4354 * M);                          // unripe (1 s), huge 380K slot
    // Cold 380K prompt needs ~4.45 GiB; keeping slot 2 (4.35 GiB) exceeds 5 GiB, parking slot 2 leaves 64 MiB + 4.45 GiB < 5 GiB!
    const auto r = h.rt->pool_admit(3, 380000, 380000);
    CHECK(r.ok());
    CHECK((h.sh->parked_slots == std::vector<int>{2}));      // largest parked, smaller slot 1 left warm!
    CHECK(!h.rt->bs[2].cached);
    CHECK(h.rt->bs[1].cached);
    CHECK(h.rt->conversations->size() == 1);                 // losslessly parked to RAM, not dropped
    CHECK(h.sh->preempt_idle_counts == (std::vector<int>{2, 1}));
    // Verify ordering: park(2) happened BEFORE kv_back(3), followed by room_take(3).
    CHECK(h.sh->events.size() == 3);
    CHECK(h.sh->events[0] == "park:2");
    CHECK(h.sh->events[1] == "kv_back:3:380000");
    CHECK(h.sh->events[2] == "room_take:3");
}

void test_multiple_idle_slots_largest_then_oldest() {
    Harness h(5);
    const uint64_t M = 1ull << 20;
    h.sh->bytes_per_token = 1024;
    h.sh->total_vram_limit = 2100 * M;
    h.make_idle(1, 95.0, 1000 * M);   // 1 GiB, newer
    h.make_idle(2, 90.0, 1000 * M);   // 1 GiB, older tie-break
    h.make_idle(3, 99.0, 3000 * M);   // 3 GiB, largest
    // Slot 4 needs 1024 MiB (1M tokens * 1 KiB); total 6024 MiB -> must park slot 3 (3000 MiB), then slot 2 (1000 MiB, older), leaving slot 1 (1000 + 1024 <= 2100 MiB).
    const auto r = h.rt->pool_admit(4, 1024 * 1024, 1024 * 1024);
    CHECK(r.ok());
    CHECK((h.sh->parked_slots == std::vector<int>{3, 2}));
    CHECK(!h.rt->bs[3].cached && !h.rt->bs[2].cached);
    CHECK(h.rt->bs[1].cached);
    CHECK(h.rt->conversations->size() == 2);
}

void test_ripe_parked_before_unripe_zero_double_park() {
    Harness h(4);
    const uint64_t M = 1ull << 20;
    h.sh->bytes_per_token = 1024;
    h.sh->ripe_kv_want = 100 * M;
    h.sh->ripe_kv_keep = 0;
    h.sh->total_vram_limit = 1500 * M;
    h.make_idle(1, 80.0, 1000 * M);   // ripe (20 s >= 15 s)
    h.make_idle(2, 99.0, 1000 * M);   // unripe (1 s < 15 s)
    // Slot 3 needs 1000 MiB: Stage 1 parks ripe slot 1 (1000 MiB), leaving slot 2 (1000 MiB) + 1000 MiB = 2000 > 1500 -> Stage 2 parks slot 2.
    const auto r = h.rt->pool_admit(3, 1024 * 1024, 1024 * 1024);
    CHECK(r.ok());
    CHECK((h.sh->parked_slots == std::vector<int>{1, 2}));   // ripe first, then unripe, zero double-park
    CHECK(!h.rt->bs[1].cached && !h.rt->bs[2].cached);
}

void test_pool_yield_read_preempt_vs_ripe_own() {
    // Part A: unripe preempt calls kv_room_take() to restore shrunk expert cache / tier before read.
    {
        Harness h(3);
        const uint64_t M = 1ull << 20;
        h.sh->read_preempt_limit = 500 * M;
        h.make_idle(1, 98.0, 2000 * M);   // unripe
        CHECK(h.rt->pool_yield_read(2, 16384));
        CHECK((h.sh->parked_slots == std::vector<int>{1}));
        CHECK(h.sh->kv_room_take_calls == 1);
    }
    // Part B: ripe Stage-1 yield for prompt_room_wanted does NOT call kv_room_take() (keeps freed VRAM for p.own).
    {
        Harness h(3);
        const uint64_t M = 1ull << 20;
        h.sh->ripe_read_want = 500 * M;
        h.sh->ripe_read_keep = 0;
        h.make_idle(1, 70.0, 2000 * M);   // ripe (30 s >= 15 s)
        CHECK(h.rt->pool_yield_read(2, 16384));
        CHECK((h.sh->parked_slots == std::vector<int>{1}));
        CHECK(h.sh->kv_room_take_calls == 0);
    }
}

void test_non_parkable_slot_not_dropped_or_retried() {
    // Enabled RAM tier too small to hold the slot image, disk disabled, min_tokens = 1 => yield=true refuses to drop.
    Harness h(3, /*ram_budget=*/16, /*min_tokens=*/1, /*ram_slots=*/1);
    const uint64_t M = 1ull << 20;
    h.sh->total_vram_limit = 100 * M;
    h.make_idle(1, 98.0, 2000 * M);   // unripe, non-parkable
    CHECK(h.rt->pool_admit(2, 4096, 4096).ok());
    CHECK(h.sh->parked_slots.empty());                       // zero drop!
    CHECK(h.rt->bs[1].cached);                               // still in VRAM
    CHECK(h.rt->park_refused(1));                            // noted for this idle spell
    // Second admission in the same idle spell skips slot 1 immediately (does not retry or call prompt_preempt_wanted).
    const int calls_before = h.sh->preempt_calls;
    CHECK(h.rt->pool_admit(2, 8192, 8192).ok());
    CHECK(h.sh->preempt_calls == calls_before);
    CHECK(h.rt->bs[1].cached);
}

void test_slot_park_charge_includes_checkpoints() {
    constexpr size_t budget = 8192;
    Harness h(3, budget);
    auto& checks = h.rt->bs[1].checks;
    checks.emplace_back();
    checks.back().ids.push_back(1);
    const size_t extra = checks.capacity() * sizeof(ConvCheckpoint) + checks.back().bytes();
    std::optional<size_t> charge;
    CHECK(h.rt->slot_park_fits(budget - extra, checks, false, 0, &charge));
    CHECK(charge == budget);
    CHECK(!h.rt->slot_park_fits(budget - extra + 1, checks, false, 0, &charge));
    CHECK(charge == budget + 1);
    h.rt->conversations.emplace(0, 0);
    CHECK(h.rt->slot_park_fits(budget, checks, false, 0, &charge));
    CHECK(!charge);
}

void test_no_idle_slots_no_op() {
    Harness h(3);
    h.sh->total_vram_limit = 1;
    CHECK(h.rt->pool_admit(0, 4096, 4096).ok());
    CHECK(h.sh->preempt_calls == 0);
    CHECK(h.sh->parked_slots.empty());
    CHECK(h.rt->pool_yield_read(0, 4096));
    CHECK(h.sh->preempt_calls == 0);
}

void test_bgen_admit_room_cold_vs_warm() {
    Harness h(4);
    const uint64_t M = 1ull << 20;
    h.sh->bytes_per_token = 1024;
    h.sh->total_vram_limit = 2500 * M;
    h.sh->short_read_threshold = 256;

    // Seed slot 2 as an unripe 2 GiB idle conversation and slot 1 as an idle 500-token conversation.
    h.make_idle(2, 99.0, 2000 * M, 128);
    std::vector<int32_t> conv1(500);
    for (size_t i = 0; i < conv1.size(); ++i) conv1[i] = (int32_t) (i % 150) + 1;
    h.make_idle(1, 99.0, 200 * M, conv1.size());
    h.rt->bs[1].ids = conv1;
    h.sessions[1]->cells = conv1;
    h.sessions[1]->state = {0, 0};
    CHECK(h.sessions[1]->feed(conv1.data(), (int) conv1.size(), 0).ok());

    // Request 1: warm continuation of slot 1 (+32 new tokens -> reused = 500, prompt_tokens = 32 <= 256).
    std::vector<int32_t> warm = conv1;
    for (int i = 0; i < 32; ++i) warm.push_back(200 + (i % 20));
    const uint64_t warm_handle = h.rt->hold_prompt({warm, false});
    {
        std::lock_guard<std::mutex> lk(h.rt->in_mu);
        h.rt->in_lines.push_back("BGEN 1 2 #" + std::to_string(warm_handle));
    }
    CHECK(h.rt->dispatch() == Flow::next);
    CHECK(h.sh->parked_slots.empty());                       // warm turn did NOT evict unripe idle slot 2!
    CHECK(h.rt->bs[2].cached);
    CHECK(!h.sh->preempt_prompt_tokens.empty() && h.sh->preempt_prompt_tokens.back() == 32);

    // Drain slot 1 so it finishes cleanly.
    for (int round = 0; h.rt->batch_running() && round < 16; ++round) CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->batch_running());

    // Request 2: cold 1024-token prompt on slot 3 with grow = 1024 MiB pushing total > 2500 MiB.
    h.sh->bytes_per_token = M;   // 1 MiB/token => 1024 tokens = 1 GiB grow
    h.sh->events.clear();
    h.sh->preempt_prompt_tokens.clear();
    std::vector<int32_t> cold(1024);
    for (size_t i = 0; i < cold.size(); ++i) cold[i] = (int32_t) ((i * 7 + 50) % 200) + 1;
    const uint64_t cold_handle = h.rt->hold_prompt({cold, false});
    {
        std::lock_guard<std::mutex> lk(h.rt->in_mu);
        h.rt->in_lines.push_back("BGEN 3 2 #" + std::to_string(cold_handle));
    }
    CHECK(h.rt->dispatch() == Flow::next);
    CHECK((h.sh->parked_slots == std::vector<int>{2}));      // unripe 2 GiB slot 2 preemptively parked!
    CHECK(!h.rt->bs[2].cached);
    CHECK(h.rt->conversations->size() == 1);
    CHECK(!h.sh->preempt_prompt_tokens.empty() && h.sh->preempt_prompt_tokens.front() == 1024);
    // Verify park:2 happened strictly before kv_back:3 and prefill:3.
    size_t pos_park = SIZE_MAX, pos_back = SIZE_MAX, pos_prefill = SIZE_MAX;
    for (size_t i = 0; i < h.sh->events.size(); ++i) {
        if (pos_park == SIZE_MAX && h.sh->events[i] == "park:2") pos_park = i;
        if (pos_back == SIZE_MAX && h.sh->events[i].rfind("kv_back:3:", 0) == 0) pos_back = i;
        if (pos_prefill == SIZE_MAX && h.sh->events[i].rfind("prefill:3:", 0) == 0) pos_prefill = i;
    }
    CHECK(pos_park < pos_back && pos_back < pos_prefill);
    for (int round = 0; h.rt->batch_running() && round < 16; ++round) CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->batch_running());
}

void test_deferred_bgen_admit_room_preempts_before_prefill() {
    Harness h(4);
    const uint64_t M = 1ull << 20;
    h.sh->copies = true;   // triggers prepare_prompt() defer_admit -> restore() admit_reused_ -> admit_room()
    h.sh->bytes_per_token = M;
    h.sh->total_vram_limit = 2500 * M;
    h.sh->short_read_threshold = 256;
    h.make_idle(2, 99.0, 2000 * M, 128);
    std::vector<int32_t> cold(1024);
    for (size_t i = 0; i < cold.size(); ++i) cold[i] = (int32_t) ((i * 5 + 31) % 200) + 1;
    const uint64_t handle = h.rt->hold_prompt({cold, false});
    {
        std::lock_guard<std::mutex> lk(h.rt->in_mu);
        h.rt->in_lines.push_back("BGEN 3 2 #" + std::to_string(handle));
    }
    CHECK(h.rt->dispatch() == Flow::next);
    CHECK((h.sh->parked_slots == std::vector<int>{2}));
    CHECK(!h.rt->bs[2].cached);
    CHECK(!h.sh->preempt_prompt_tokens.empty() && h.sh->preempt_prompt_tokens.front() == 1024);
    size_t pos_park = SIZE_MAX, pos_back = SIZE_MAX, pos_prefill = SIZE_MAX;
    for (size_t i = 0; i < h.sh->events.size(); ++i) {
        if (pos_park == SIZE_MAX && h.sh->events[i] == "park:2") pos_park = i;
        if (pos_back == SIZE_MAX && h.sh->events[i].rfind("kv_back:3:", 0) == 0) pos_back = i;
        if (pos_prefill == SIZE_MAX && h.sh->events[i].rfind("prefill:3:", 0) == 0) pos_prefill = i;
    }
    CHECK(pos_park < pos_back && pos_back < pos_prefill);
    for (int round = 0; h.rt->batch_running() && round < 16; ++round) CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->batch_running());
}

void test_host_ram_refusal_retry_policy_boundaries() {
    CHECK(park_refusal_retryable(true, basalt::core::AdmitCheck::BelowGuard));
    CHECK(park_refusal_retryable(true, basalt::core::AdmitCheck::Short));
    CHECK(!park_refusal_retryable(true, basalt::core::AdmitCheck::NoTelemetry));
    CHECK(!park_refusal_retryable(true, basalt::core::AdmitCheck::Admitted));
    CHECK(!park_refusal_retryable(false, basalt::core::AdmitCheck::Short));

    const auto t0 = Clock::time_point{} + std::chrono::seconds(100);
    CHECK(!idle_park_refused_at(80.0, 80.0, ParkRefusal::None, t0, t0, 15.0));
    CHECK(!idle_park_refused_at(81.0, 80.0, ParkRefusal::Permanent, t0, t0, 15.0));
    CHECK(idle_park_refused_at(80.0, 80.0, ParkRefusal::Permanent, t0, t0 + std::chrono::hours(1), 15.0));
    CHECK(idle_park_refused_at(80.0, 80.0, ParkRefusal::HostRam, t0, t0 + std::chrono::seconds(14), 15.0));
    CHECK(idle_park_refused_at(80.0, 80.0, ParkRefusal::HostRam, t0,
                               t0 + std::chrono::seconds(15) - std::chrono::milliseconds(1), 15.0));
    CHECK(!idle_park_refused_at(80.0, 80.0, ParkRefusal::HostRam, t0, t0 + std::chrono::seconds(15), 15.0));
    CHECK(!idle_park_refused_at(81.0, 80.0, ParkRefusal::HostRam, t0, t0 + std::chrono::seconds(1), 15.0));
}

void test_host_ram_refusal_retries_after_cooldown_while_tier_cap_stays_pinned() {
    constexpr int64_t high_floor_mib = INT32_MAX;
    const uint64_t M = 1ull << 20;

    {
        Harness h(3, /*ram_budget=*/64ull << 20, /*min_tokens=*/1, /*ram_slots=*/4);
        h.sh->ripe_kv_want = 100 * M;
        h.sh->ripe_kv_keep = 0;
        h.make_idle(1, 80.0, 2000 * M);
        h.opts.conversation_cache_min_free_mib = high_floor_mib;
        CHECK(h.rt->pool_admit(2, 4096, 0).ok());
        CHECK(h.rt->bs[1].cached && h.rt->bs[1].park_refusal == ParkRefusal::HostRam && h.rt->park_refused(1));

        h.opts.conversation_cache_min_free_mib = 0;
        CHECK(h.rt->pool_admit(2, 6144, 0).ok());
        CHECK(h.rt->bs[1].cached && h.sh->parked_slots.empty());

        h.opts.conversation_cache_min_free_mib = high_floor_mib;
        h.rt->bs[1].park_refused_wall -= std::chrono::seconds(16);
        CHECK(!h.rt->park_refused(1));
        CHECK(h.rt->pool_admit(2, 7168, 0).ok());
        CHECK(h.rt->bs[1].cached && h.rt->park_refused(1));

        h.opts.conversation_cache_min_free_mib = 0;
        h.rt->bs[1].park_refused_wall -= std::chrono::seconds(16);
        CHECK(h.rt->pool_admit(2, 8192, 0).ok());
        CHECK(!h.rt->bs[1].cached && h.rt->bs[1].park_refusal == ParkRefusal::None);
        CHECK((h.sh->parked_slots == std::vector<int>{1}));
        CHECK(h.rt->conversations->size() == 1 && h.sh->kv_room_take_calls == 1);

        const auto t0 = Clock::time_point{} + std::chrono::seconds(50);
        CHECK(h.rt->note_park_refusal(1, 80.0, ParkRefusal::HostRam, t0));
        CHECK(!h.rt->note_park_refusal(1, 80.0, ParkRefusal::HostRam, t0 + std::chrono::seconds(20)));
        CHECK(h.rt->park_refused(1, t0 + std::chrono::seconds(30)));
        CHECK(h.rt->note_park_refusal(1, 80.0, ParkRefusal::Permanent, t0 + std::chrono::seconds(40)));
        CHECK(h.rt->park_refused(1, t0 + std::chrono::hours(1)));
    }

    {
        Harness h(3, /*ram_budget=*/16, /*min_tokens=*/1, /*ram_slots=*/4);
        h.sh->ripe_kv_want = 100 * M;
        h.sh->ripe_kv_keep = 0;
        h.make_idle(1, 80.0, 2000 * M);
        h.opts.conversation_cache_min_free_mib = high_floor_mib;
        CHECK(!h.rt->park_idle_slot(1));
        CHECK(h.rt->bs[1].park_refusal == ParkRefusal::Permanent);
        CHECK(h.rt->park_refused(1, Clock::now() + std::chrono::hours(1)));
    }

    {
        Harness h(3, /*ram_budget=*/64ull << 20, /*min_tokens=*/1, /*ram_slots=*/4);
        h.sh->ripe_kv_want = 100 * M;
        h.sh->ripe_kv_keep = 0;
        h.make_idle(1, 80.0, 2000 * M);
        h.opts.conversation_cache_min_free_mib = high_floor_mib;
        CHECK(!h.rt->park_idle_slot(1));
        CHECK(h.rt->bs[1].park_refusal == ParkRefusal::HostRam && h.rt->park_refused(1));
        h.opts.conversation_cache_min_free_mib = 0;
        h.rt->bs[1].park_refused_wall -= std::chrono::seconds(16);
        CHECK(h.rt->pool_admit(2, 4096, 0).ok());
        CHECK(!h.rt->bs[1].cached && h.rt->conversations->size() == 1);
    }

    {
        Harness h(3, /*ram_budget=*/64ull << 20, /*min_tokens=*/1, /*ram_slots=*/4);
        h.sh->ripe_kv_want = 100 * M;
        h.sh->ripe_kv_keep = 0;
        h.rt->live.assign(64, 7);
        h.rt->live_ok = true;
        h.rt->solo_idle_busy = 80.0;
        h.rt->solo_idle_wall = Clock::now();
        h.sessions[0]->cells = h.rt->live;
        h.sessions[0]->state = {77ULL, 64};
        h.sh->slot_kv_bytes[0] = 2000 * M;
        h.opts.conversation_cache_min_free_mib = high_floor_mib;
        CHECK(h.rt->pool_admit(2, 4096, 0).ok());
        CHECK(h.rt->live_ok && h.rt->solo_park_refusal == ParkRefusal::HostRam && h.rt->park_refused(-1));
        h.opts.conversation_cache_min_free_mib = 0;
        h.rt->solo_park_refused_wall -= std::chrono::seconds(16);
        CHECK(h.rt->pool_admit(2, 8192, 0).ok());
        CHECK(!h.rt->live_ok && h.rt->solo_park_refusal == ParkRefusal::None && h.rt->conversations->size() == 1);
    }
}

void test_sustained_pressure_drops_permanently_refused_slot() {
    const uint64_t M = 1ull << 20;
    const double drop_grace = basalt::program::serve::Runtime::kDropRefusedAfterBusy;

    // Pure boundary checks on idle_park_drop_due_at.
    CHECK(!basalt::program::serve::idle_park_drop_due_at(80.0, 80.0, ParkRefusal::None, 100.0, 200.0, drop_grace));
    CHECK(!basalt::program::serve::idle_park_drop_due_at(80.0, 80.0, ParkRefusal::HostRam, 100.0, 200.0, drop_grace));
    CHECK(!basalt::program::serve::idle_park_drop_due_at(81.0, 80.0, ParkRefusal::Permanent, 100.0, 200.0, drop_grace));
    CHECK(!basalt::program::serve::idle_park_drop_due_at(80.0, 80.0, ParkRefusal::Permanent, -1.0, 200.0, drop_grace));
    CHECK(!basalt::program::serve::idle_park_drop_due_at(80.0, 80.0, ParkRefusal::Permanent, 100.0,
                                                         100.0 + drop_grace - 0.1, drop_grace));
    CHECK(basalt::program::serve::idle_park_drop_due_at(80.0, 80.0, ParkRefusal::Permanent, 100.0,
                                                        100.0 + drop_grace, drop_grace));

    // Case 1: Permanently refused slot survives within drop grace, survives past grace when cache is not short,
    // yields after lossless ripe slots when cache stays short, and drops once sustained pressure persists.
    {
        Harness h(4, /*ram_budget=*/16, /*min_tokens=*/1, /*ram_slots=*/4);
        h.sh->ripe_kv_want = 100 * M;
        h.sh->ripe_kv_keep = 0;
        h.make_idle(1, 80.0, 2000 * M);   // ripe (20 s >= 15 s), oversized for 16 B RAM tier

        // First refusal at busy_s = 100.0: stays in VRAM, refusal recorded with busy timestamp.
        CHECK(h.rt->pool_admit(2, 4096, 0).ok());
        CHECK(h.rt->bs[1].cached);
        CHECK(h.rt->bs[1].park_refusal == ParkRefusal::Permanent);
        CHECK(h.rt->bs[1].park_refused_busy == 100.0);
        CHECK(h.sh->kv_room_take_calls == 0);

        // Just before drop grace expires: still protected ("first refusal is not abandonment").
        h.rt->busy_s = 100.0 + drop_grace - 0.1;
        CHECK(h.rt->pool_admit(2, 6144, 0).ok());
        CHECK(h.rt->bs[1].cached);
        CHECK(h.sh->kv_room_take_calls == 0);

        // Past drop grace, but expert cache is NOT short (kv_room_wanted == 0): must NOT drop.
        h.rt->busy_s = 100.0 + drop_grace + 5.0;
        h.sh->ripe_kv_want = 0;
        CHECK(h.rt->pool_admit(2, 7168, 0).ok());
        CHECK(h.rt->bs[1].cached);
        CHECK(h.sh->kv_room_take_calls == 0);

        // Expert cache IS short past drop grace: slot 1 is dropped and kv_room_take() regrows the cache.
        h.sh->ripe_kv_want = 100 * M;
        CHECK(h.rt->pool_admit(2, 8192, 0).ok());
        CHECK(!h.rt->bs[1].cached);
        CHECK(h.rt->bs[1].park_refusal == ParkRefusal::None);
        CHECK(h.rt->bs[1].park_refused_busy < 0.0);
        CHECK(h.sh->kv_room_take_calls == 1);
    }

    // Case 2: A lossless ripe slot is parked BEFORE a drop-due permanently refused slot; if parking the lossless
    // slot satisfies kv_room_wanted, the permanently refused slot stays in VRAM.
    {
        Harness h(4, /*ram_budget=*/64ull << 20, /*min_tokens=*/1, /*ram_slots=*/4);
        h.sh->ripe_kv_want = 100 * M;
        h.sh->ripe_kv_keep = 2000 * M;    // satisfied once slot 3 (500 M) leaves, leaving only slot 1 (2000 M)
        h.make_idle(1, 20.0, 2000 * M);   // older, marked Permanent at busy_s = 35.0
        h.rt->busy_s = 35.0;
        CHECK(h.rt->note_park_refusal(1, 20.0, ParkRefusal::Permanent));
        h.make_idle(3, 80.0, 500 * M);    // newer, parkable to RAM
        h.rt->busy_s = 100.0;             // 100 - 35 = 65 >= 60 s -> slot 1 is drop_due
        CHECK(h.rt->pool_admit(2, 4096, 0).ok());
        // Parking slot 3 drops total idle KV to 2000 M <= ripe_kv_keep, so kv_room_wanted == 0 and slot 1 stays.
        CHECK(!h.rt->bs[3].cached && h.rt->conversations->size() == 1);
        CHECK(h.rt->bs[1].cached);
        CHECK(h.sh->kv_room_take_calls == 1);
    }

    // Case 3: Transient HostRam refusal is NEVER dropped under sustained pressure (only retried losslessly).
    {
        Harness h(3, /*ram_budget=*/64ull << 20, /*min_tokens=*/1, /*ram_slots=*/4);
        h.sh->ripe_kv_want = 100 * M;
        h.sh->ripe_kv_keep = 0;
        h.make_idle(1, 20.0, 2000 * M);
        h.opts.conversation_cache_min_free_mib = INT32_MAX;
        CHECK(h.rt->pool_admit(2, 4096, 0).ok());
        CHECK(h.rt->bs[1].cached && h.rt->bs[1].park_refusal == ParkRefusal::HostRam);
        h.rt->busy_s = 100.0 + drop_grace + 100.0;
        CHECK(h.rt->pool_admit(2, 8192, 0).ok());
        CHECK(h.rt->bs[1].cached && h.rt->bs[1].park_refusal == ParkRefusal::HostRam);
        CHECK(h.sh->kv_room_take_calls == 0);
    }

    // Case 4: Solo session (-1) permanent refusal drops after sustained pressure and triggers kv_room_take().
    {
        Harness h(3, /*ram_budget=*/16, /*min_tokens=*/1, /*ram_slots=*/4);
        h.sh->ripe_kv_want = 100 * M;
        h.sh->ripe_kv_keep = 0;
        h.rt->live.assign(64, 9);
        h.rt->live_ok = true;
        h.rt->solo_idle_busy = 80.0;
        h.rt->solo_idle_wall = Clock::now();
        h.sessions[0]->cells = h.rt->live;
        h.sessions[0]->state = {99ULL, 64};
        h.sh->slot_kv_bytes[0] = 2000 * M;

        CHECK(h.rt->pool_admit(2, 4096, 0).ok());
        CHECK(h.rt->live_ok && h.rt->solo_park_refusal == ParkRefusal::Permanent);
        h.rt->busy_s = 100.0 + drop_grace;
        CHECK(h.rt->pool_admit(2, 8192, 0).ok());
        CHECK(!h.rt->live_ok && h.rt->solo_park_refusal == ParkRefusal::None);
        CHECK(h.sh->kv_room_take_calls == 1);
    }

    // Case 5: Oversized for the RAM tier with disk tier enabled and host RAM transiently short below guard_floor:
    // refusal must be classified as HostRam (never dropped past drop_grace) and queue to disk once guard clears.
    {
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() /
            ("basalt-preempt-5081-" + std::to_string((long long) basalt::platform::process_id()));
        std::error_code ec;
        fs::remove_all(dir, ec);
        {
            Harness h(3, /*ram_budget=*/16, /*min_tokens=*/1, /*ram_slots=*/4);
            h.opts.conversation_cache_disk_min_tokens = 1;
            h.opts.conversation_cache_disk_queue_mib = 64;
            std::string disk_err;
            CHECK(h.rt->disk.open(dir.string(), 0x5081ULL, 64ull << 20, disk_err));
            // ConversationStore refuses writes when the temp volume has less than its 4 GiB floor free (e.g. small tmpfs).
            if (h.rt->disk.put_room(1ull << 20, 64ull << 20) == basalt::core::ConversationStore::PutRoom::Ok) {
                h.sh->ripe_kv_want = 100 * M;
                h.sh->ripe_kv_keep = 0;
                h.make_idle(1, 20.0, 2000 * M, 8192);
                const std::vector<int32_t> saved_ids = h.rt->bs[1].ids;
                h.rt->guard_floor = uint64_t(1) << 60;

                CHECK(h.rt->pool_admit(2, 4096, 0).ok());
                CHECK(h.rt->bs[1].cached && h.rt->bs[1].park_refusal == ParkRefusal::HostRam);
                CHECK(h.sh->kv_room_take_calls == 0);

                // Past drop grace while guard_floor stays high: transient refusal must NOT drop slot 1.
                h.rt->busy_s = 100.0 + drop_grace + 5.0;
                CHECK(h.rt->pool_admit(2, 6144, 0).ok());
                CHECK(h.rt->bs[1].cached && h.rt->bs[1].park_refusal == ParkRefusal::HostRam);
                CHECK(h.sh->kv_room_take_calls == 0);

                // Once host RAM guard clears and retry cooldown expires, slot 1 parks losslessly to disk.
                h.rt->guard_floor = 0;
                h.rt->bs[1].park_refused_wall -= std::chrono::seconds(16);
                CHECK(h.rt->pool_admit(2, 8192, 0).ok());
                CHECK(!h.rt->bs[1].cached && h.rt->bs[1].park_refusal == ParkRefusal::None);
                CHECK(h.sh->kv_room_take_calls == 1);
                h.rt->disk.flush();
                CHECK(h.rt->disk.holds(saved_ids, {}, 0));
            }
        }
        fs::remove_all(dir, ec);
    }

    // Case 6: Two permanently refused slots due together: reclaiming the older slot stops once kv_room_wanted() == 0,
    // leaving the newer permanently refused slot cached in VRAM.
    {
        Harness h(4, /*ram_budget=*/16, /*min_tokens=*/1, /*ram_slots=*/4);
        h.sh->ripe_kv_want = 100 * M;
        h.sh->ripe_kv_keep = 1500 * M;   // dropping older slot 1 (1500 M) leaves newer slot 3 (1500 M) <= keep
        h.make_idle(1, 20.0, 1500 * M);  // older
        h.make_idle(3, 40.0, 1500 * M);  // newer
        h.rt->busy_s = 100.0;
        CHECK(h.rt->note_park_refusal(1, 20.0, ParkRefusal::Permanent));
        CHECK(h.rt->note_park_refusal(3, 40.0, ParkRefusal::Permanent));
        h.rt->busy_s = 100.0 + drop_grace + 5.0;
        CHECK(h.rt->pool_admit(2, 4096, 0).ok());
        CHECK(!h.rt->bs[1].cached && h.rt->bs[1].park_refusal == ParkRefusal::None);
        CHECK(h.rt->bs[3].cached && h.rt->bs[3].park_refusal == ParkRefusal::Permanent);
        CHECK(h.sh->kv_room_take_calls == 1);
    }
}

void test_decode_window_uses_decode_busy_grace() {
    const uint64_t M = 1ull << 20;

    // 1. Long prefill pushes busy_s past kParkAfterBusy while decode_busy_s stays inside the grace:
    // decode-window pool_back must not park the idle slot, then parks it once decode_busy_s reaches the grace.
    {
        Harness h(3);
        h.sh->ripe_kv_want = 100 * M;
        h.sh->ripe_kv_keep = 0;
        h.rt->busy_s = 120.0;
        h.rt->decode_busy_s = 4.0;
        h.make_idle(1, 100.0, 2000 * M);   // total busy = 20 s (>= 15 s), idle_decode_busy = 4.0
        h.rt->decode_busy_s = 5.0;         // decode busy = 1.0 s (< 15 s)
        CHECK(h.rt->pool_back(2, 4096, true, false, 0, /*decode_window=*/true).ok());
        CHECK(h.sh->parked_slots.empty());
        CHECK(h.rt->bs[1].cached);
        CHECK(h.sh->kv_room_take_calls == 0);

        h.rt->decode_busy_s = 19.0;        // decode busy = 15.0 s (>= 15 s)
        CHECK(h.rt->pool_back(2, 4096, true, false, 0, /*decode_window=*/true).ok());
        CHECK((h.sh->parked_slots == std::vector<int>{1}));
        CHECK(!h.rt->bs[1].cached);
        CHECK(h.sh->kv_room_take_calls == 1);
    }

    // 2. Admission (decode_window=false) still uses total busy_s, parking ripe idle slots before a new request.
    {
        Harness h(3);
        h.sh->ripe_kv_want = 100 * M;
        h.sh->ripe_kv_keep = 0;
        h.rt->busy_s = 120.0;
        h.rt->decode_busy_s = 4.0;
        h.make_idle(1, 100.0, 2000 * M);
        h.rt->decode_busy_s = 5.0;
        CHECK(h.rt->pool_admit(2, 4096, 0).ok());
        CHECK((h.sh->parked_slots == std::vector<int>{1}));
        CHECK(!h.rt->bs[1].cached);
    }

    // 3. Genuine VRAM shortage (kv_back Refused) still parks immediately during a decode window.
    {
        Harness h(3);
        h.sh->bytes_per_token = 1024;
        h.sh->refuse_above_kv = 1000 * M;
        h.rt->busy_s = 120.0;
        h.rt->decode_busy_s = 4.0;
        h.make_idle(1, 100.0, 2000 * M);
        h.rt->decode_busy_s = 5.0;
        CHECK(h.rt->pool_back(2, 4096, true, false, 0, /*decode_window=*/true).ok());
        CHECK((h.sh->parked_slots == std::vector<int>{1}));
        CHECK(!h.rt->bs[1].cached);
    }

    // 4. Solo idle session (-1) also uses solo_idle_decode_busy during decode windows.
    {
        Harness h(3);
        h.sh->ripe_kv_want = 100 * M;
        h.sh->ripe_kv_keep = 0;
        h.rt->busy_s = 120.0;
        h.rt->decode_busy_s = 4.0;
        h.rt->live.assign(64, 7);
        h.rt->live_ok = true;
        h.rt->solo_idle_busy = 100.0;
        h.rt->solo_idle_decode_busy = 4.0;
        h.rt->solo_idle_wall = Clock::now();
        h.sessions[0]->cells = h.rt->live;
        h.sessions[0]->state = {77ULL, 64};
        h.sh->slot_kv_bytes[0] = 2000 * M;
        h.rt->decode_busy_s = 5.0;
        CHECK(h.rt->pool_back(2, 4096, true, false, 0, /*decode_window=*/true).ok());
        CHECK(h.rt->live_ok);
        h.rt->decode_busy_s = 19.0;
        CHECK(h.rt->pool_back(2, 4096, true, false, 0, /*decode_window=*/true).ok());
        CHECK(!h.rt->live_ok);
        CHECK(h.sh->kv_room_take_calls == 1);
    }
}

}  // namespace

int main() {
    test_parked_branch_longer_than_prompt();
    test_short_warm_turn_preserves_grace();
    test_decode_window_preserves_grace();
    test_cold_prefill_preempts_largest_before_kv_back();
    test_multiple_idle_slots_largest_then_oldest();
    test_ripe_parked_before_unripe_zero_double_park();
    test_pool_yield_read_preempt_vs_ripe_own();
    test_non_parkable_slot_not_dropped_or_retried();
    test_slot_park_charge_includes_checkpoints();
    test_no_idle_slots_no_op();
    test_bgen_admit_room_cold_vs_warm();
    test_deferred_bgen_admit_room_preempts_before_prefill();
    test_host_ram_refusal_retry_policy_boundaries();
    test_host_ram_refusal_retries_after_cooldown_while_tier_cap_stays_pinned();
    test_sustained_pressure_drops_permanently_refused_slot();
    test_decode_window_uses_decode_busy_grace();
    // last: it reads the protocol's answers back from stdout
    const auto answers = std::filesystem::temp_directory_path() /
        ("preempt_idle_evict_test_" + std::to_string(Clock::now().time_since_epoch().count()) + ".txt");
    if (std::freopen(answers.string().c_str(), "w+b", stdout) == nullptr) return 1;
    test_parked_branch_past_the_pool();
    std::fclose(stdout);
    std::error_code ec;
    std::filesystem::remove(answers, ec);
    if (g_fail) return 1;
    std::fprintf(stderr, "preempt_idle_evict_test: ok\n");
    return 0;
}
