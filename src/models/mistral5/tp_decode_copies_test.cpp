// src/models/mistral5/tp_decode_copies_test.cpp - CPU unit tests for TP=2 whole-layer decode copies.
#include "models/mistral5/tp_decode_copies_state.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::mistral5;

int g_fail = 0;
#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::printf("FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond);         \
            ++g_fail;                                                                     \
        }                                                                                 \
    } while (0)

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kBlob = 3342336;   // exact MXFP4 Mistral 5 expert blob (3.1875 MiB, 256B aligned)
constexpr uint64_t kPad = 4096;
constexpr int kNM = 28;
constexpr int kNE = 512;

struct FakeTpOps {
    uint64_t free_b[2] = {2048 * kMiB, 2048 * kMiB};
    uint64_t floor = 512 * kMiB;
    uint64_t closed = 0;
    bool failed = false;
    bool query_ok = true;
    bool stream_ok = true;
    TpCopyAlloc alloc_mode = TpCopyAlloc::Ok;
    TpCopyQuery q_state[2] = {TpCopyQuery::Ready, TpCopyQuery::Ready};
    double h2d_ms[2] = {0.14, 0.42};   // GPU 0 Gen4 x16 vs GPU 1 PCIe 3.0 x4
    bool copy_ok = true;
    bool pad_ok = true;
    bool sync_free_ok = true;

    std::vector<uint8_t> is_sdsa;
    std::vector<int> resident_cnt;
    bool unpinned_layer1 = false;
    uint8_t dummy_ram[kNM + 1] = {};
    std::vector<uint8_t> backing[2];

    int settle_calls = 0;
    int alloc_calls = 0;
    int copy_calls[2] = {0, 0};
    int pad_calls[2] = {0, 0};
    int free_calls = 0;
    uint64_t last_reserved = 0;

    FakeTpOps() : is_sdsa(kNM, 0), resident_cnt(kNM + 1, 400) {
        // Real Mistral 5 SDSA+MoE layers.
        for (int l : {0, 3, 7, 11, 15, 19, 23, 26}) is_sdsa[(size_t) l] = 1;
        resident_cnt[kNM] = kNE;   // MTP full by default
    }

    void settle_tier() { ++settle_calls; }
    bool tier_failed() const { return failed; }
    uint64_t closed_wanted() const { return closed; }
    uint64_t free_floor() const { return floor; }
    double h2d_ms_per_blob(int r) const { return h2d_ms[r]; }
    bool query_free_vram(uint64_t out[2]) const {
        if (!query_ok) return false;
        out[0] = free_b[0];
        out[1] = free_b[1];
        return true;
    }
    TpDecodePlan::Source locate(int l, int e) const {
        if (e < resident_cnt[(size_t) l]) return {true, nullptr};
        if (unpinned_layer1 && l == 1 && e == resident_cnt[(size_t) l]) return {false, nullptr};
        return {false, &dummy_ram[l]};
    }
    bool ensure_streams(std::string& e) {
        if (!stream_ok) { e = "stream fail"; return false; }
        return true;
    }
    TpCopyAlloc alloc_buffers(const uint64_t bytes[2], uint8_t* out[2]) {
        ++alloc_calls;
        if (alloc_mode != TpCopyAlloc::Ok) return alloc_mode;
        for (int r = 0; r < 2; ++r) {
            if (bytes[r] == 0) { out[r] = nullptr; continue; }
            backing[r].assign((size_t) bytes[r], 0xaa);
            out[r] = backing[r].data();
        }
        return TpCopyAlloc::Ok;
    }
    void log_started(size_t, size_t, uint64_t, uint64_t, uint64_t reserved) { last_reserved = reserved; }
    TpCopyQuery query_copy_stream(int r) const { return q_state[r]; }
    bool copy_expert_async(int r, uint8_t*, const uint8_t*, uint64_t) { ++copy_calls[r]; return copy_ok; }
    bool zero_pad_async(int r, uint8_t*, uint64_t) { ++pad_calls[r]; return pad_ok; }
    template <class Fn> void run_pair(Fn&& fn) { fn(0); fn(1); }
    bool sync_and_free(uint8_t* ptrs[2]) {
        ++free_calls;
        if (!sync_free_ok) return false;
        backing[0].clear(); backing[1].clear();
        ptrs[0] = ptrs[1] = nullptr;
        return true;
    }
};

void test_eligibility_and_room() {
    TpDecodeCopiesConfig c{true, true, kNM + 1, kNM, kNE, kBlob, true};
    CHECK(tp_decode_copies_eligible(c), "valid config eligible");
    c.automatic = false; CHECK(!tp_decode_copies_eligible(c), "non-auto rejected");
    c.automatic = true; c.mtp = false; CHECK(!tp_decode_copies_eligible(c), "no-mtp rejected");
    c.mtp = true; c.uniform_blobs = false; CHECK(!tp_decode_copies_eligible(c), "non-uniform rejected");
    c.uniform_blobs = true; c.blob_bytes = 3342337; CHECK(!tp_decode_copies_eligible(c), "unaligned rejected");
    CHECK(tp_decode_copies_room(900 * kMiB, 512 * kMiB, false, 0) == 4 * kMiB, "room subtracts floor+guard");
    CHECK(tp_decode_copies_room(890 * kMiB, 512 * kMiB, false, 0) == 0, "below floor+guard gives 0");
    CHECK(tp_decode_copies_room(4096 * kMiB, 512 * kMiB, true, 0) == 0, "failed tier gives 0");
    CHECK(tp_decode_copies_room(4096 * kMiB, 512 * kMiB, false, 1) == 0, "closed slots give 0");
    CHECK(tp_decode_copies_room(4096 * kMiB, std::numeric_limits<uint64_t>::max() - 10, false, 0) == 0, "overflow-safe");
}

void test_priority_and_asymmetric_split() {
    FakeTpOps ops;
    ops.resident_cnt.assign(kNM + 1, kNE);
    ops.resident_cnt[kNM] = 384;   // MTP missing 128 (~408 MiB)
    ops.resident_cnt[0] = 300;     // SDSA layer missing 212 (should rank AFTER GDP!)
    ops.resident_cnt[1] = 412;     // GDP layer missing 100
    ops.resident_cnt[2] = 362;     // GDP layer missing 150 (most missing GDP -> #2 after MTP)
    ops.unpinned_layer1 = false;

    TpDecodePlan plan;
    const uint64_t room[2] = {750 * kMiB, 250 * kMiB};   // 1000 MiB total: fits MTP(408) + L2(478), not L0(676)
    plan.build(kNM, kNE, kBlob, kPad, room, ops.h2d_ms, ops.is_sdsa, [&](int l, int e) { return ops.locate(l, e); });
    CHECK(TpDecodePlan::has(plan.reserved, kNM), "MTP reserved first");
    CHECK(TpDecodePlan::has(plan.reserved, 2), "GDP layer 2 reserved second");
    CHECK(!TpDecodePlan::has(plan.reserved, 0), "SDSA layer 0 skipped (no room)");
    CHECK(!TpDecodePlan::has(plan.reserved, 1), "GDP layer 1 skipped (no room)");
    CHECK(plan.size[0] <= room[0] && plan.size[1] <= room[1], "respects per-card room caps");
    CHECK(plan.copies[0].size() > plan.copies[1].size(), "faster GPU 0 receives larger share");
    CHECK(plan.copies[0].size() + plan.copies[1].size() == 128 + 150, "exact total missing experts assigned");

    // Partial-layer must NEVER be reserved when room[0]+room[1] < missing.
    TpDecodePlan tiny;
    const uint64_t tiny_room[2] = {100 * kMiB, 100 * kMiB};
    tiny.build(kNM, kNE, kBlob, kPad, tiny_room, ops.h2d_ms, ops.is_sdsa, [&](int l, int e) { return ops.locate(l, e); });
    CHECK(tiny.reserved == 0 && tiny.copies[0].empty() && tiny.copies[1].empty(), "no partial layer copy");

    // Unpinned expert (homes_mode lent) skips that layer cleanly without breaking others.
    ops.unpinned_layer1 = true;
    TpDecodePlan skip;
    const uint64_t big[2] = {2000 * kMiB, 2000 * kMiB};
    skip.build(kNM, kNE, kBlob, kPad, big, ops.h2d_ms, ops.is_sdsa, [&](int l, int e) { return ops.locate(l, e); });
    CHECK(!TpDecodePlan::has(skip.reserved, 1), "unpinned layer 1 skipped");
    CHECK(TpDecodePlan::has(skip.reserved, 2) && TpDecodePlan::has(skip.reserved, 0), "other layers still reserved");
}

void test_dual_rank_barrier_and_release() {
    FakeTpOps ops;
    ops.resident_cnt.assign(kNM + 1, kNE);
    ops.resident_cnt[5] = 480;   // 32 missing -> fits in 1 batch on both cards
    ops.free_b[0] = 1500 * kMiB;
    ops.free_b[1] = 1500 * kMiB;

    TpDecodeCopiesState st;
    st.enable(kNM, kNE, kBlob, kPad, ops.is_sdsa);
    std::string err;
    uint64_t newly = 0;
    for (int i = 0; i < TpDecodePlan::kDelay - 1; ++i) {
        CHECK(st.advance(ops, newly, err), "warmup ok");
        CHECK(!st.active(), "inactive before kDelay");
    }
    CHECK(st.advance(ops, newly, err) && st.active(), "starts on kDelay");
    CHECK(st.held(5) && !st.ready_layer(5), "layer 5 held but not ready");
    CHECK(st.submit(ops, err), "submit ok");
    CHECK(st.inflight(0) && st.inflight(1), "both ranks inflight");

    // Rank 0 completes while Rank 1 is still pending -> MUST NOT publish!
    ops.q_state[0] = TpCopyQuery::Ready;
    ops.q_state[1] = TpCopyQuery::Pending;
    CHECK(st.advance(ops, newly, err), "poll r0 done r1 pending");
    CHECK(newly == 0 && !st.ready_layer(5), "layer 5 MUST wait for rank 1");

    // Now Rank 1 completes -> publishes layer 5!
    ops.q_state[1] = TpCopyQuery::Ready;
    CHECK(st.advance(ops, newly, err), "poll both done");
    CHECK(newly == (1ull << 5) && st.ready_layer(5), "layer 5 published after both ranks finish");
    CHECK(st.ready_experts(0) + st.ready_experts(1) == 32, "exact ready expert count");
    int rk = -1;
    CHECK(st.get(5, 500, rk) != nullptr && (rk == 0 || rk == 1), "missing expert resolves");
    CHECK(st.get(5, 0, rk) == nullptr, "base-resident expert not in copy table");

    // Release clears state and bumps epoch; rearm resets delay counter.
    const uint64_t ep = st.epoch();
    uint64_t rel = 0;
    CHECK(st.release(ops, rel, err) && rel == (1ull << 5), "release reports layer 5");
    CHECK(!st.active() && st.ready() == 0 && st.reserved() == 0 && st.epoch() > ep, "release resets & bumps epoch");
    st.rearm();
    CHECK(st.age() == 0, "rearm resets delay");
}

}  // namespace

int main() {
    test_eligibility_and_room();
    test_priority_and_asymmetric_split();
    test_dual_rank_barrier_and_release();
    if (g_fail) return 1;
    std::printf("PASS mistral5_tp_decode_copies_test\n");
    return 0;
}
