// src/models/mistral5/decode_copies_test.cpp - CPU tests for mistral5 multi-slot DecodeCopies
// eligibility, VRAM budget, deferred publication, KV/prompt/image/sleep reclaim, re-arming, and epoch invalidation.
#include "models/mistral5/decode_copies_state.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"
#include "models/mistral5/kv_ensure.hpp"
#include "models/mistral5/residency.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::mistral5;

int g_fail = 0;

#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::printf("FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond);               \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kBlob = 3342336;   // 256-byte aligned MXFP4 expert blob
constexpr uint64_t kPad = 4096;
constexpr int kLayers = DecodePlan::kDraft + 1;
constexpr int kExperts = DecodePlan::kExperts;

struct FakeBackend {
    uint64_t free_vram = 8192 * kMiB;
    uint64_t floor = 512 * kMiB;
    uint64_t closed = 0;
    bool failed = false;
    bool query_ok = true;
    bool stream_ok = true;
    CopyAlloc alloc_mode = CopyAlloc::Ok;
    CopyQuery stream_state = CopyQuery::Ready;
    bool copy_ok = true;
    bool pad_ok = true;
    bool sync_free_ok = true;
    int resident_per_layer = 400;   // 112 missing experts per layer -> 3 batches (48 + 48 + 16)
    bool unpinned_draft = false;

    uint8_t dummy_ram[kLayers] = {};
    std::vector<uint8_t> device_backing;
    uint64_t allocated_bytes = 0;
    uint8_t* allocated_ptr = nullptr;
    bool stream_created = false;

    int settle_calls = 0;
    int query_calls = 0;
    int alloc_calls = 0;
    int copy_calls = 0;
    int pad_calls = 0;
    int sync_free_calls = 0;
    int log_calls = 0;
    size_t last_log_experts = 0;
    uint64_t last_log_bytes = 0;
    uint32_t last_log_mask = 0;

    void settle_tier() { ++settle_calls; }
    bool tier_failed() const { return failed; }
    uint64_t closed_wanted() const { return closed; }
    uint64_t free_floor() const { return floor; }

    bool query_free_vram(uint64_t& out) {
        ++query_calls;
        if (!query_ok) return false;
        out = free_vram;
        return true;
    }

    DecodePlan::Source locate(int layer, int expert) const {
        if (expert < resident_per_layer) return {true, nullptr};
        if (unpinned_draft && layer == DecodePlan::kDraft && expert == resident_per_layer) return {false, nullptr};
        return {false, &dummy_ram[layer]};
    }

    bool ensure_stream(std::string& err) {
        if (!stream_ok) {
            err = "cannot create the decode copy stream";
            return false;
        }
        stream_created = true;
        return true;
    }

    CopyAlloc alloc_buffer(uint64_t bytes, uint8_t*& out) {
        ++alloc_calls;
        if (alloc_mode != CopyAlloc::Ok) {
            out = nullptr;
            return alloc_mode;
        }
        if (bytes > free_vram) {
            out = nullptr;
            return CopyAlloc::Oom;
        }
        // Synthetic non-null address space for offset checks without allocating multi-GiB host memory.
        device_backing.assign(1, uint8_t{0});
        allocated_ptr = reinterpret_cast<uint8_t*>(uintptr_t{0x100000000ull});
        allocated_bytes = bytes;
        free_vram -= bytes;
        out = allocated_ptr;
        return CopyAlloc::Ok;
    }

    void log_started(size_t experts, uint64_t bytes, uint32_t reserved) {
        ++log_calls;
        last_log_experts = experts;
        last_log_bytes = bytes;
        last_log_mask = reserved;
    }

    CopyQuery query_copy_stream() const { return stream_state; }

    bool copy_expert_async(uint8_t* dst, const uint8_t* src, uint64_t bytes) {
        ++copy_calls;
        if (!copy_ok || !dst || !src || bytes != kBlob) return false;
        return true;
    }

    bool zero_pad_async(uint8_t* dst, uint64_t bytes) {
        ++pad_calls;
        if (!pad_ok || !dst || bytes != kPad) return false;
        return true;
    }

    bool sync_and_free(uint8_t* ptr) {
        ++sync_free_calls;
        if (!sync_free_ok || ptr != allocated_ptr || !allocated_bytes) return false;
        free_vram += allocated_bytes;
        allocated_bytes = 0;
        allocated_ptr = nullptr;
        return true;
    }
};

// Simulates TierExperts' table/epoch tracking + Session graph key selection across publish & release.
struct TableHarness {
    std::vector<const uint8_t*> d_tab;
    ResidencyState residency;
    uint64_t seen_copies_epoch = 0;
    bool tables = false;
    int mtp_on_card = 0;
    int full_rebuilds = 0;
    int fast_skips = 0;
    int pending_log_rows = 0;
    std::vector<uint8_t> row_kept;

    TableHarness() {
        d_tab.assign((size_t) kLayers * kExperts, nullptr);
        residency.reset((size_t) kLayers * kExperts);
        row_kept.assign(16, 0);
    }

    bool same_backing(const DecodeCopiesState& st) const { return st.epoch() == seen_copies_epoch; }

    void rebuild(const FakeBackend& bk, const DecodeCopiesState& st) {
        ++full_rebuilds;
        const auto base_dev = reinterpret_cast<const uint8_t*>(uintptr_t{0x01000000ull});
        size_t next_on = residency.begin_refresh(false);
        for (int l = 0; l < kLayers; ++l) {
            for (int e = 0; e < kExperts; ++e) {
                const size_t idx = (size_t) l * kExperts + e;
                const uint8_t* ptr = nullptr;
                if (e < bk.resident_per_layer) ptr = base_dev + idx * 16;
                else if (const uint8_t* c = st.get(l, e)) ptr = c;
                d_tab[idx] = ptr;
                residency.update_entry(idx, ptr != nullptr ? 1 : 0, false, next_on);
            }
        }
        residency.commit(d_tab.size(), next_on);
        mtp_on_card = 0;
        for (int e = 0; e < kExperts; ++e)
            mtp_on_card += residency.on_card[(size_t) DecodePlan::kDraft * kExperts + e] != 0;
        seen_copies_epoch = st.epoch();
        tables = true;
    }

    bool draft_ram_step0() const { return !residency.all_on_card && mtp_on_card * 4 < kExperts * 3; }

    bool has_pointer_in_range(const uint8_t* base, uint64_t bytes) const {
        if (!base || !bytes) return false;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
        const uintptr_t hi = lo + (uintptr_t) bytes;
        for (const uint8_t* p : d_tab) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(p);
            if (a >= lo && a < hi) return true;
        }
        return false;
    }

    bool begin_window(FakeBackend& bk, DecodeCopiesState& st, bool draft, std::string& err) {
        if (draft) {
            const uint64_t before = st.epoch();
            if (!st.advance(bk, err)) return false;
            if (st.epoch() != before) tables = false;
        }
        if (draft && tables && same_backing(st)) {
            ++fast_skips;
            return true;
        }
        if (!tables || !same_backing(st)) rebuild(bk, st);
        return true;
    }

    // Mirrors TierExperts::release_copies: frees copies, bumps epoch, rebuilds d_tab, preserves pending_log_rows.
    bool release_copies(FakeBackend& bk, DecodeCopiesState& st, std::string& err) {
        if (!st.active()) return true;
        tables = false;
        if (!st.release(bk, err)) return false;
        rebuild(bk, st);
        return true;
    }
};

DecodeCopiesConfig valid_config(int slots = 1) {
    DecodeCopiesConfig c;
    c.automatic = true;
    c.slots = slots;
    c.mtp = true;
    c.has_peer = false;
    c.has_file_spill = false;
    c.integrated = false;
    c.n_layers = DecodePlan::kDraft + 1;
    c.n_moe = DecodePlan::kDraft;
    c.n_expert = DecodePlan::kExperts;
    c.blob_bytes = kBlob;
    c.uniform_blobs = true;
    return c;
}

void test_eligibility() {
    CHECK(decode_copies_eligible(valid_config(1)), "single-slot Nano is eligible");
    CHECK(decode_copies_eligible(valid_config(2)), "2-slot Nano is eligible");
    CHECK(decode_copies_eligible(valid_config(5)), "5-slot Nano is eligible");
    CHECK(decode_copies_eligible(valid_config(16)), "16-slot Nano is eligible");

    { auto c = valid_config(0); CHECK(!decode_copies_eligible(c), "zero slots rejected"); }
    { auto c = valid_config(-1); CHECK(!decode_copies_eligible(c), "negative slots rejected"); }
    { auto c = valid_config(5); c.automatic = false; CHECK(!decode_copies_eligible(c), "non-automatic/reproducible rejected"); }
    { auto c = valid_config(5); c.mtp = false; CHECK(!decode_copies_eligible(c), "no MTP rejected"); }
    { auto c = valid_config(5); c.has_peer = true; CHECK(!decode_copies_eligible(c), "peer mode rejected"); }
    { auto c = valid_config(5); c.has_file_spill = true; CHECK(!decode_copies_eligible(c), "file spill rejected"); }
    { auto c = valid_config(5); c.integrated = true; CHECK(!decode_copies_eligible(c), "integrated GPU rejected"); }
    { auto c = valid_config(5); c.n_layers = DecodePlan::kDraft; CHECK(!decode_copies_eligible(c), "wrong layer count rejected"); }
    { auto c = valid_config(5); c.n_moe = DecodePlan::kDraft - 1; CHECK(!decode_copies_eligible(c), "wrong moe count rejected"); }
    { auto c = valid_config(5); c.n_expert = 256; CHECK(!decode_copies_eligible(c), "wrong expert count rejected"); }
    { auto c = valid_config(5); c.blob_bytes = 0; CHECK(!decode_copies_eligible(c), "zero blob size rejected"); }
    { auto c = valid_config(5); c.blob_bytes = kBlob + 128; CHECK(!decode_copies_eligible(c), "unaligned blob size rejected"); }
    { auto c = valid_config(5); c.uniform_blobs = false; CHECK(!decode_copies_eligible(c), "non-uniform blobs rejected"); }
}

void test_vram_budget_helpers() {
    constexpr uint64_t kFloor = 512 * kMiB;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    CHECK(decode_copies_room(kFloor + kDecodeCopiesGuard, kFloor, false, 0) == 0,
          "exact guard boundary leaves zero borrowable room");
    CHECK(decode_copies_room(kFloor + kDecodeCopiesGuard + 1, kFloor, false, 0) == 1,
          "one byte above guard is borrowable");
    CHECK(decode_copies_room(4096 * kMiB, kFloor, true, 0) == 0,
          "failed tier blocks decode copies");
    CHECK(decode_copies_room(4096 * kMiB, kFloor, false, 1) == 0,
          "closed base slots block decode copies");
    CHECK(decode_copies_room(kMax, kMax - 1, false, 0) == 0,
          "floor + guard saturates without wrapping");

    CHECK(decode_copies_available_vram(100 * kMiB, 500 * kMiB, 200 * kMiB) == 800 * kMiB,
          "available VRAM sums free, copies, and idle-kept");
    CHECK(decode_copies_available_vram(kMax - 10, 20, 5) == kMax,
          "available VRAM saturates on free + copies overflow");
    CHECK(decode_copies_available_vram(kMax - 10, 5, 20) == kMax,
          "available VRAM saturates on idle-kept overflow");
}

void test_single_slot_activation_and_publish() {
    FakeBackend bk;
    bk.resident_per_layer = 400;   // 112 missing experts per layer (~357 MiB/layer)
    const uint64_t layer_bytes = 112ull * kBlob + kPad;
    // Leave room for exactly 2 layers (draft 28 and routed layer 1) above floor + 512 MiB guard.
    bk.free_vram = bk.floor + kDecodeCopiesGuard + 2 * layer_bytes + 16 * kMiB;

    DecodeCopiesState st;
    st.enable(kBlob, kPad);
    std::string err;

    // Brief single-slot replies reset by new_request() never trigger copies.
    for (int req = 0; req < 3; ++req) {
        st.new_request();
        for (int w = 0; w < DecodePlan::kDelay - 1; ++w) {
            CHECK(st.advance(bk, err), "brief reply advance ok");
            CHECK(!st.active(), "brief reply stays inactive");
        }
    }
    CHECK(bk.alloc_calls == 0, "brief replies allocate nothing");

    // Sustained single-slot decode activates on the 8th draft window.
    st.new_request();
    for (int w = 1; w < DecodePlan::kDelay; ++w) {
        CHECK(st.advance(bk, err), "warmup advance ok");
        CHECK(!st.active() && !st.pending(), "not active before delay");
    }
    CHECK(st.advance(bk, err), "8th draft activates copies");
    CHECK(st.active() && st.size() == 2 * layer_bytes, "allocates exact 2 padded layers");
    CHECK(st.held(DecodePlan::kDraft) && st.held(1) && !st.held(2) && !st.held(0),
          "only reserved layers freeze promotions");
    CHECK(st.ready() == 0 && st.pending(), "first transfer batch queued behind next target launch");
    CHECK(st.get(DecodePlan::kDraft, 400) == nullptr, "unpublished experts stay hidden");
    CHECK(bk.log_calls == 1 && bk.last_log_experts == 224 && bk.last_log_mask == ((1u << 28) | (1u << 1)),
          "start logs exact expert count and layer mask");

    // Batch 1 (48 experts of draft layer): pending query must hold without advancing sent_.
    CHECK(st.submit(bk, err), "submit batch 1");
    CHECK(st.sent() == 48 && !st.pending() && bk.pad_calls == 0, "batch 1 sends 48 experts, no pad yet");
    bk.stream_state = CopyQuery::Pending;
    CHECK(st.advance(bk, err), "pending query is a non-blocking no-op");
    CHECK(!st.pending() && st.ready() == 0 && st.epoch() == 0, "pending query does not publish or re-queue");

    // Batch 2 (48 experts) and Batch 3 (remaining 16 experts + read-ahead pad) complete layer 28.
    bk.stream_state = CopyQuery::Ready;
    CHECK(st.advance(bk, err) && st.pending(), "ready after batch 1 queues batch 2");
    CHECK(st.submit(bk, err) && st.sent() == 96 && bk.pad_calls == 0, "batch 2 sends 48 more");
    CHECK(st.advance(bk, err) && st.pending() && st.ready() == 0, "layer 28 still incomplete after 96/112");
    CHECK(st.submit(bk, err) && st.sent() == 112 && bk.pad_calls == 1, "batch 3 finishes layer 28 and pads");
    CHECK(st.advance(bk, err), "advance publishes layer 28");
    CHECK(st.ready() == (1u << DecodePlan::kDraft) && st.epoch() == 1, "layer 28 published and epoch incremented");
    CHECK(st.get(DecodePlan::kDraft, 400) == st.data(), "first copied expert sits at buffer base");
    CHECK(st.get(DecodePlan::kDraft, 511) == st.data() + 111ull * kBlob, "last copied expert offset exact");
    CHECK(st.get(1, 400) == nullptr, "layer 1 stays hidden until its copies finish");

    // Complete layer 1 (112 experts across 3 batches).
    for (int step = 0; step < 3; ++step) {
        CHECK(st.pending(), "layer 1 batch queued");
        CHECK(st.submit(bk, err), "submit layer 1 batch");
        CHECK(st.advance(bk, err), "advance after layer 1 batch");
    }
    CHECK(st.ready() == ((1u << DecodePlan::kDraft) | (1u << 1)) && st.epoch() == 2 && !st.pending(),
          "layer 1 published and transfers complete");
    CHECK(st.get(1, 400) == st.data() + layer_bytes, "layer 1 starts after layer 28 pad");
    CHECK(bk.pad_calls == 2 && bk.copy_calls == 224, "exact copy and pad counts");
}

void test_multislot_single_active_and_short_prompt_arrival() {
    FakeBackend bk;
    bk.resident_per_layer = 300;   // 212 missing experts -> MTP on card 300/512 < 75% (draft_ram_step0 == true)
    const uint64_t layer_bytes = 212ull * kBlob + kPad;
    bk.free_vram = bk.floor + kDecodeCopiesGuard + 5 * layer_bytes + 64 * kMiB;

    DecodeCopiesState st;
    st.enable(kBlob, kPad);
    TableHarness tab;
    tab.rebuild(bk, st);
    CHECK(tab.draft_ram_step0(), "before copies MTP is below 75% resident");
    const uint64_t draft_key_ram = draft_graph_key(2048, 3, tab.draft_ram_step0(), !tab.residency.all_on_card);

    std::string err;
    // Multi-slot server with 1 active conversation: 5 draft windows run.
    for (int w = 0; w < 5; ++w) CHECK(tab.begin_window(bk, st, true, err), "slot 0 warmup");
    CHECK(st.age() == 5 && !st.active(), "age reached 5");

    // Slot 1 arrives with a short prompt (no PromptPath::begin) and calls end_prompt() -> rearm().
    // Must NOT starve Slot 0's warmup back to 0.
    st.rearm();
    CHECK(st.age() == 5, "rearm does not reset in-progress warmup counter");

    // 3 more draft windows reach kDelay (8) and activate copies for all 5 target layers {28, 1, 2, 4, 0}.
    for (int w = 0; w < 3; ++w) CHECK(tab.begin_window(bk, st, true, err), "slot 0 finishes warmup");
    CHECK(st.active() && st.reserved() == ((1u << 28) | (1u << 1) | (1u << 2) | (1u << 4) | (1u << 0)),
          "all 5 layers reserved when multi-slot headroom allows");

    // Pump until layer 28 publishes and verify table rebuild + draft graph key switch.
    const int rebuilds_before = tab.full_rebuilds;
    while (!DecodePlan::has(st.ready(), DecodePlan::kDraft)) {
        CHECK(st.submit(bk, err), "submit draft layer batch");
        CHECK(tab.begin_window(bk, st, true, err), "advance draft window");
    }
    CHECK(tab.full_rebuilds == rebuilds_before + 1, "publishing layer 28 triggers full table rebuild");
    CHECK(tab.mtp_on_card == kExperts && !tab.draft_ram_step0(), "MTP now 512/512 and draft_ram_step0 flips false");
    const uint64_t draft_key_gpu = draft_graph_key(2048, 3, tab.draft_ram_step0(), !tab.residency.all_on_card);
    CHECK(draft_key_gpu != draft_key_ram, "draft graph key switches cleanly when MTP completes");

    // All slots going idle calls between_requests() -> new_request(): active copies stay warm.
    st.new_request();
    CHECK(st.active() && DecodePlan::has(st.ready(), DecodePlan::kDraft), "active copies stay warm between requests");
}

void test_multislot_reclaim_on_kv_growth() {
    FakeBackend bk;
    bk.resident_per_layer = 400;   // 112 missing (~357 MiB/layer)
    const uint64_t layer_bytes = 112ull * kBlob + kPad;
    const uint64_t prompt_room = 2000 * kMiB;
    bk.free_vram = bk.floor + kDecodeCopiesGuard + 2 * layer_bytes;

    DecodeCopiesState st;
    st.enable(kBlob, kPad);
    TableHarness tab;
    tab.rebuild(bk, st);
    std::string err;

    // Activate and publish both layers.
    for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(tab.begin_window(bk, st, true, err), "activate");
    while (st.pending()) {
        CHECK(st.submit(bk, err), "submit");
        CHECK(tab.begin_window(bk, st, true, err), "advance");
    }
    const uint8_t* old_base = st.data();
    const uint64_t old_bytes = st.size();
    CHECK(tab.has_pointer_in_range(old_base, old_bytes), "d_tab points into active decode copies");

    // Simulate multi-slot Session::ensure() loop with 1 empty idle_kept slot (200 MiB) and pending batch log_rows.
    uint64_t idle_kept_bytes = 200 * kMiB;
    tab.pending_log_rows = 8;
    tab.row_kept[0] = 1;
    tab.row_kept[1] = 1;

    auto ensure_kv = [&](uint64_t kv_need, bool use_prompt_room) -> bool {
        KvEnsureState ks;
        ks.keep_prompt = use_prompt_room;
        for (int iter = 0; iter < 6; ++iter) {
            const uint64_t keep = kv_ensure_keep_free(bk.floor, use_prompt_room ? prompt_room : 0, ks, st.size());
            if (bk.free_vram >= keep && bk.free_vram - keep >= kv_need) {
                bk.free_vram -= kv_need;
                return true;
            }
            if (idle_kept_bytes > 0) {
                bk.free_vram += idle_kept_bytes;
                idle_kept_bytes = 0;
                continue;
            }
            if (st.size() > 0) {
                if (!tab.release_copies(bk, st, err)) return false;
                continue;
            }
            if (ks.keep_prompt) {
                ks.keep_prompt = false;
                continue;
            }
            return false;
        }
        return false;
    };

    // Case A: small KV growth (64 MiB) fits inside the 512 MiB guard without touching idle_kept or DecodeCopies.
    CHECK(ensure_kv(64 * kMiB, false), "small KV growth fits in guard");
    CHECK(st.active() && idle_kept_bytes == 200 * kMiB, "neither idle_kept nor copies disturbed");

    // Case B: 550 MiB KV growth exceeds remaining 448 MiB guard, but reclaiming empty idle_kept (200 MiB) covers it.
    CHECK(ensure_kv(550 * kMiB, false), "idle_kept reclamation covers medium KV growth");
    CHECK(idle_kept_bytes == 0 && st.active(), "empty idle_kept reclaimed before destroying warm DecodeCopies");

    // Case C: 400 MiB KV growth exceeds remaining 98 MiB guard -> releases DecodeCopies cleanly.
    const uint64_t epoch_before = st.epoch();
    const int syncs_before = bk.sync_free_calls;
    CHECK(ensure_kv(400 * kMiB, false), "heavy KV growth releases DecodeCopies and succeeds");
    CHECK(!st.active() && st.size() == 0 && st.data() == nullptr && st.ready() == 0 && !st.held(DecodePlan::kDraft),
          "DecodeCopies fully released on KV pressure");
    CHECK(bk.sync_free_calls == syncs_before + 1, "stream sync + free invoked exactly once");
    CHECK(st.epoch() == epoch_before + 1, "release bumps epoch");
    CHECK(!tab.has_pointer_in_range(old_base, old_bytes), "d_tab scrubbed of all freed copy pointers");
    CHECK(tab.pending_log_rows == 8 && tab.row_kept[0] == 1 && tab.row_kept[1] == 1,
          "release_copies preserves pending batch log_rows and row_kept for other slots");

    // Case D: mid-transfer release while copies are still in flight (CopyQuery::Pending, ready == 0).
    bk.free_vram = bk.floor + kDecodeCopiesGuard + 2 * layer_bytes;
    for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(tab.begin_window(bk, st, true, err), "re-activate");
    CHECK(st.submit(bk, err) && st.sent() == 48, "in-flight transfer submitted");
    bk.stream_state = CopyQuery::Pending;
    CHECK(tab.begin_window(bk, st, true, err), "advance sees pending transfer");
    CHECK(st.active() && st.ready() == 0, "still in-flight and unpublished");
    const uint64_t mid_epoch = st.epoch();
    CHECK(tab.release_copies(bk, st, err), "mid-transfer release succeeds");
    CHECK(!st.active() && st.sent() == 0 && !st.pending() && st.epoch() == mid_epoch + 1,
          "mid-transfer release resets state and bumps epoch");
}

void test_reclaim_on_prompt_borrow_and_image_encode() {
    FakeBackend bk;
    bk.resident_per_layer = 400;
    const uint64_t layer_bytes = 112ull * kBlob + kPad;
    bk.free_vram = bk.floor + kDecodeCopiesGuard + 4 * layer_bytes;

    DecodeCopiesState st;
    st.enable(kBlob, kPad);
    TableHarness tab;
    tab.rebuild(bk, st);
    std::string err;

    for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(tab.begin_window(bk, st, true, err), "activate");
    while (st.pending()) {
        CHECK(st.submit(bk, err), "submit");
        CHECK(tab.begin_window(bk, st, true, err), "advance");
    }
    const uint64_t borrowed = st.size();
    CHECK(borrowed == 4 * layer_bytes, "4 layers active");
    CHECK(bk.free_vram == bk.floor + kDecodeCopiesGuard, "guard preserved");

    // prompt_room_wanted counts free + copy_bytes + idle_kept before yielding cached idle conversations.
    const uint64_t avail_for_prompt = decode_copies_available_vram(bk.free_vram, st.size(), 200 * kMiB);
    CHECK(avail_for_prompt == bk.floor + kDecodeCopiesGuard + borrowed + 200 * kMiB,
          "prompt_room_wanted accounts for reclaimable decode copies and idle-kept state");

    // encode_image needs ~873 MiB above floor: releasing DecodeCopies alone satisfies it without borrowing base tier.
    const uint64_t image_room = 873 * kMiB;
    bool borrow_base_tier = bk.free_vram < bk.floor + image_room;
    CHECK(borrow_base_tier, "image room exceeds guard before copy release");
    CHECK(tab.release_copies(bk, st, err), "prompt_begin releases copies for image encode");
    if (bk.free_vram >= bk.floor + image_room) borrow_base_tier = false;
    CHECK(!borrow_base_tier, "releasing DecodeCopies satisfies image encoder without shrinking base tier");
    CHECK(bk.free_vram == bk.floor + kDecodeCopiesGuard + borrowed, "full VRAM returned");

    // PromptPath::begin() releases DecodeCopies and restores full VRAM before allocating prompt scratch.
    for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(tab.begin_window(bk, st, true, err), "re-activate after image");
    CHECK(st.active(), "copies active again before prompt borrow");
    CHECK(tab.release_copies(bk, st, err), "PromptPath::begin releases copies");
    CHECK(!st.active() && bk.free_vram == bk.floor + kDecodeCopiesGuard + borrowed,
          "prompt scratch sees full returned VRAM");
}

void test_reclaim_on_sleep_wake() {
    FakeBackend bk;
    bk.resident_per_layer = 400;
    const uint64_t layer_bytes = 112ull * kBlob + kPad;
    bk.free_vram = bk.floor + kDecodeCopiesGuard + 2 * layer_bytes;

    DecodeCopiesState st;
    st.enable(kBlob, kPad);
    TableHarness tab;
    tab.rebuild(bk, st);
    std::string err;

    for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(tab.begin_window(bk, st, true, err), "activate before sleep");
    while (st.pending()) {
        CHECK(st.submit(bk, err), "submit");
        CHECK(tab.begin_window(bk, st, true, err), "advance");
    }
    const uint8_t* ptr_before = st.data();
    const uint64_t bytes_before = st.size();
    CHECK(st.active() && tab.has_pointer_in_range(ptr_before, bytes_before), "active before SLEEP");

    // SLEEP: release copies, then base tier lends all (closed_wanted > 0).
    CHECK(tab.release_copies(bk, st, err), "SLEEP releases DecodeCopies");
    bk.closed = 4096 * kMiB;
    CHECK(!st.active() && !tab.has_pointer_in_range(ptr_before, bytes_before), "SLEEP clears copies and d_tab");

    // While asleep (or while base tier has closed slots), DecodeCopies must never activate.
    for (int w = 0; w < DecodePlan::kDelay + 4; ++w) CHECK(tab.begin_window(bk, st, true, err), "asleep advance");
    CHECK(!st.active(), "copies stay off while base tier has closed slots");

    // WAKE: base tier reclaims (closed = 0), prompt_begin resets age via release(), 8 windows re-activate.
    bk.closed = 0;
    CHECK(st.release(bk, err), "WAKE prompt_begin resets age");
    CHECK(st.age() == 0, "age reset after WAKE");
    for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(tab.begin_window(bk, st, true, err), "post-wake warmup");
    CHECK(st.active() && st.size() == 2 * layer_bytes, "copies re-activate after WAKE");
}

void test_tight_vram_rearm_and_oom() {
    FakeBackend bk;
    bk.resident_per_layer = 400;
    const uint64_t layer_bytes = 112ull * kBlob + kPad;
    // 5 concurrent heavy slots leave VRAM tight: below floor + guard + 1 layer.
    bk.free_vram = bk.floor + kDecodeCopiesGuard + layer_bytes - 1;

    DecodeCopiesState st;
    st.enable(kBlob, kPad);
    std::string err;

    for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(st.advance(bk, err), "tight warmup");
    CHECK(!st.active() && st.size() == 0 && st.age() == DecodePlan::kDelay,
          "tight VRAM holds 0 bytes (zero regression)");
    const int queries_at_delay = bk.query_calls;

    // Subsequent windows under tight load do not re-query VRAM until memory is freed.
    for (int w = 0; w < 20; ++w) CHECK(st.advance(bk, err), "tight steady state");
    CHECK(bk.query_calls == queries_at_delay && !st.active(), "no repeated VRAM polling while exhausted");

    // 4 slots finish and trim KV: VRAM frees up and kv_trim/kv_room_take calls rearm().
    bk.free_vram = bk.floor + kDecodeCopiesGuard + 2 * layer_bytes;
    st.rearm();
    CHECK(st.age() == 0, "rearm resets exhausted age counter");
    for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(st.advance(bk, err), "post-rearm warmup");
    CHECK(st.active() && st.size() == 2 * layer_bytes, "re-armed copies activate once VRAM frees");

    // Release and verify transient OOM from cudaMalloc degrades cleanly and can re-arm later.
    CHECK(st.release(bk, err), "release before OOM check");
    bk.alloc_mode = CopyAlloc::Oom;
    for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(st.advance(bk, err), "OOM start is non-fatal");
    CHECK(!st.active() && st.data() == nullptr && st.size() == 0 && st.age() == DecodePlan::kDelay,
          "OOM leaves state cleanly inactive");
    bk.alloc_mode = CopyAlloc::Ok;
    st.rearm();
    for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(st.advance(bk, err), "recovery after OOM");
    CHECK(st.active(), "activates cleanly after transient OOM clears");
}

void test_epoch_and_graph_invalidation() {
    FakeBackend bk;
    bk.resident_per_layer = 511;   // 1 missing expert per layer across 29 layers
    const uint64_t layer_bytes = kBlob + kPad;
    bk.free_vram = bk.floor + kDecodeCopiesGuard + 5 * layer_bytes;

    DecodeCopiesState st;
    st.enable(kBlob, kPad);
    TableHarness tab;
    tab.rebuild(bk, st);
    std::string err;

    // Release while already inactive must not spuriously bump epoch.
    const uint64_t e0 = st.epoch();
    CHECK(st.release(bk, err) && st.epoch() == e0, "inactive release keeps epoch unchanged");

    // Activate: 1 expert per layer -> each submit finishes 1 full layer immediately.
    for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(tab.begin_window(bk, st, true, err), "activate");
    CHECK(st.active() && st.epoch() == e0, "start alone does not bump epoch before publication");

    // Publish all 5 layers and confirm epoch advances strictly once per layer publication.
    for (int i = 1; i <= 5; ++i) {
        const int prev_rebuilds = tab.full_rebuilds;
        CHECK(st.submit(bk, err), "submit single-expert layer");
        CHECK(tab.begin_window(bk, st, true, err), "publish layer");
        CHECK(st.epoch() == e0 + (uint64_t) i, "epoch increments once per published layer");
        CHECK(tab.full_rebuilds == prev_rebuilds + 1, "epoch bump forces full table refresh");
    }
    // Subsequent draft windows with unchanged epoch take the fast skip path.
    const int skips_before = tab.fast_skips;
    const int rebuilds_before = tab.full_rebuilds;
    CHECK(tab.begin_window(bk, st, true, err), "steady-state draft window");
    CHECK(tab.fast_skips == skips_before + 1 && tab.full_rebuilds == rebuilds_before,
          "unchanged epoch preserves fast draft path");

    // Verify graph keys reflect all_on_card and draft_ram_step0 transitions cleanly without collisions.
    const uint64_t solo_partial = single_window_graph_key(4096, false, 1, 4);
    const uint64_t solo_full = single_window_graph_key(4096, true, 1, 4);
    CHECK(solo_partial != solo_full, "solo graph key separates residency state");
    std::vector<uint64_t> batch_partial{4096}, batch_full{4096};
    append_batch_graph_key(batch_partial, true, false);
    append_batch_graph_key(batch_full, true, true);
    CHECK(batch_partial != batch_full, "batch graph key separates residency state");

    // Release bumps epoch and forces full table rebuild scrubbing all freed pointers.
    const uint8_t* ptr = st.data();
    const uint64_t bytes = st.size();
    CHECK(tab.release_copies(bk, st, err), "release after full publish");
    CHECK(st.epoch() == e0 + 6 && !tab.has_pointer_in_range(ptr, bytes),
          "release increments epoch and clears freed pointers from d_tab");
}

void test_error_paths() {
    std::string err;

    {
        FakeBackend bk;
        bk.query_ok = false;
        DecodeCopiesState st;
        st.enable(kBlob, kPad);
        for (int w = 1; w < DecodePlan::kDelay; ++w) CHECK(st.advance(bk, err), "pre-delay ok");
        CHECK(!st.advance(bk, err) && !err.empty(), "query_free_vram error propagates");
    }
    {
        FakeBackend bk;
        bk.stream_ok = false;
        DecodeCopiesState st;
        st.enable(kBlob, kPad);
        for (int w = 1; w < DecodePlan::kDelay; ++w) CHECK(st.advance(bk, err), "pre-delay ok");
        err.clear();
        CHECK(!st.advance(bk, err) && !err.empty() && !st.active(), "ensure_stream error propagates");
    }
    {
        FakeBackend bk;
        bk.alloc_mode = CopyAlloc::Error;
        DecodeCopiesState st;
        st.enable(kBlob, kPad);
        for (int w = 1; w < DecodePlan::kDelay; ++w) CHECK(st.advance(bk, err), "pre-delay ok");
        err.clear();
        CHECK(!st.advance(bk, err) && !err.empty() && !st.active(), "non-OOM alloc error propagates");
    }
    {
        FakeBackend bk;
        bk.copy_ok = false;
        DecodeCopiesState st;
        st.enable(kBlob, kPad);
        for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(st.advance(bk, err), "start ok");
        err.clear();
        CHECK(!st.submit(bk, err) && !err.empty(), "copy_expert_async error propagates");
    }
    {
        FakeBackend bk;
        bk.resident_per_layer = 500;
        bk.pad_ok = false;
        DecodeCopiesState st;
        st.enable(kBlob, kPad);
        for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(st.advance(bk, err), "start ok");
        err.clear();
        CHECK(!st.submit(bk, err) && !err.empty(), "zero_pad_async error propagates");
    }
    {
        FakeBackend bk;
        DecodeCopiesState st;
        st.enable(kBlob, kPad);
        for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(st.advance(bk, err), "start ok");
        CHECK(st.submit(bk, err), "submit ok");
        bk.stream_state = CopyQuery::Error;
        err.clear();
        CHECK(!st.advance(bk, err) && !err.empty(), "CopyQuery::Error propagates");
    }
    {
        FakeBackend bk;
        DecodeCopiesState st;
        st.enable(kBlob, kPad);
        for (int w = 0; w < DecodePlan::kDelay; ++w) CHECK(st.advance(bk, err), "start ok");
        bk.sync_free_ok = false;
        err.clear();
        CHECK(!st.release(bk, err) && !err.empty() && st.active(), "sync_and_free error propagates");
    }
}

}  // namespace

int main() {
    test_eligibility();
    test_vram_budget_helpers();
    test_single_slot_activation_and_publish();
    test_multislot_single_active_and_short_prompt_arrival();
    test_multislot_reclaim_on_kv_growth();
    test_reclaim_on_prompt_borrow_and_image_encode();
    test_reclaim_on_sleep_wake();
    test_tight_vram_rearm_and_oom();
    test_epoch_and_graph_invalidation();
    test_error_paths();
    std::printf(g_fail ? "mistral5_decode_copies_test: FAIL (%d)\n" : "mistral5_decode_copies_test: PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
