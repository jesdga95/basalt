// src/models/mistral5/vision_tp2_test.cpp - Regression tests for TP=2 dynamic vision selection,
// second-rank VRAM shortage refusal, lend/reclaim symmetry, and subsequent text-turn recovery.
#include "models/mistral5/vision_tp2_plan.hpp"

#include <cstdio>
#include <vector>

using namespace basalt::models::mistral5;

namespace {
int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct FakeTp2Session {
    int64_t context = 8192;
    int64_t backed = 512;
    int64_t pos = 128;
    bool stale = false;
    std::vector<int32_t> hist = std::vector<int32_t>(128, 1);

    uint64_t free0 = 2048ull << 20;
    uint64_t floor0 = 512ull << 20;
    int lend_calls = 0;
    int reclaim_calls = 0;
    int64_t r0_kv_cap = 4096;
    int64_t r1_kv_cap = 1024;   // Rank 1 short of memory compared to Rank 0

    bool encode_image(uint64_t room, bool encode_ok) {
        return tp_vision_encode_with_borrow(
                   true, free0, floor0, room,
                   [&] { ++lend_calls; },
                   [&] { return encode_ok; },
                   [&] { ++reclaim_calls; return true; }) == 0;
    }

    TpVisionCheck prefill_image(int n_rows) {
        if (stale && pos > 0) return {TpVisionStatus::Error, backed, "stale"};
        const int64_t need = pos + n_rows;
        const int fit0 = need <= backed ? -1 : (need <= r0_kv_cap ? 1 : 0);
        const int fit1 = need <= backed ? -1 : (need <= r1_kv_cap ? 1 : 0);
        const TpVisionCheck c = tp_vision_check_admit(pos, n_rows, context, std::min(r0_kv_cap, r1_kv_cap), fit0, fit1);
        if (c.status != TpVisionStatus::Ok) return c;
        if (need > backed) backed = need;
        stale = true;
        hist.insert(hist.end(), (size_t) n_rows, 999);
        pos = need;
        stale = false;
        return c;
    }

    bool prefill_text(int n_tokens) {
        if (stale && pos > 0) return false;
        const int64_t need = pos + n_tokens;
        if (need > context || need > r0_kv_cap || need > r1_kv_cap) return false;
        if (need > backed) backed = need;
        hist.insert(hist.end(), (size_t) n_tokens, 42);
        pos = need;
        return true;
    }
};
}  // namespace

int main() {
    // 1. Borrow decision on GPU 0 (fitting free room vs needing expert-tier lend).
    CHECK(!tp_vision_should_borrow(true, 2048ull << 20, 512ull << 20, 850ull << 20));
    CHECK(tp_vision_should_borrow(true, 1024ull << 20, 512ull << 20, 850ull << 20));
    CHECK(tp_vision_should_borrow(false, 4096ull << 20, 512ull << 20, 850ull << 20));

    // 2. Fitting image when Rank 1 has room (pos=128 + 512 = 640 <= r1_kv_cap=1024).
    {
        FakeTp2Session s;
        s.free0 = 900ull << 20;   // triggers lend + reclaim on GPU 0
        CHECK(s.encode_image(850ull << 20, true));
        CHECK(s.lend_calls == 1 && s.reclaim_calls == 1);
        const TpVisionCheck r = s.prefill_image(512);
        CHECK(r.status == TpVisionStatus::Ok);
        CHECK(!s.stale);
        CHECK(s.pos == 640 && (int64_t) s.hist.size() == 640 && s.backed == 640);
    }

    // 3. Over-budget image with Rank 1 short of memory (fit0=1, fit1=0), followed by a valid text request.
    {
        FakeTp2Session s;
        s.pos = 128;
        s.hist.assign(128, 1);
        s.r0_kv_cap = 4096;
        s.r1_kv_cap = 1024;
        const TpVisionCheck r = s.prefill_image(1200);   // 1328 > r1_kv_cap (1024), fits r0 (4096)
        CHECK(r.status == TpVisionStatus::RefusedVram);
        CHECK(r.limit == 1024);
        CHECK(r.detail.find("rank 1") != std::string::npos);
        CHECK(!s.stale);
        CHECK(s.pos == 128 && (int64_t) s.hist.size() == 128);
        // Subsequent text request still works cleanly without resetting the session.
        CHECK(s.prefill_text(64));
        CHECK(!s.stale && s.pos == 192 && (int64_t) s.hist.size() == 192);
    }

    // 4. Failed encode on GPU 0 still reclaims borrowed expert slots, and subsequent text request succeeds.
    {
        FakeTp2Session s;
        s.free0 = 900ull << 20;
        CHECK(!s.encode_image(850ull << 20, false));
        CHECK(s.lend_calls == 1 && s.reclaim_calls == 1);
        CHECK(!s.stale);
        CHECK(s.prefill_text(32));
        CHECK(s.pos == 160);
    }

    // 5. Image exceeding context window is refused cleanly without poisoning session state.
    {
        FakeTp2Session s;
        const TpVisionCheck r = s.prefill_image(9000);
        CHECK(r.status == TpVisionStatus::RefusedContext);
        CHECK(r.limit == s.context);
        CHECK(!s.stale && s.pos == 128);
        CHECK(s.prefill_text(16));
    }

    if (g_fail) {
        std::printf("mistral5_vision_tp2_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("mistral5_vision_tp2_test: all passed\n");
    return 0;
}
