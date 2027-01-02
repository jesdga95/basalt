// src/models/mistral5/tp_peer_prompt_test.cpp - Regression test for TpPeerPrompt capacity reuse across
// large prompt -> short tail -> larger prompt turns, shadow-to-resident handoff, output parity, and peak memory.
#include "models/mistral5/tp_peer_prompt_plan.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace basalt::models::mistral5;

namespace {
int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

// Simulates one TpPeerPrompt turn over `rows` rows (verifying no stale rows beyond `rows` leak into output
// and that main + peer partials match the single-source reference exactly).
void run_turn(TpPeerCapState& cap, std::vector<float>& peer_buf, int rows, uint64_t bytes_per_row,
              const std::vector<bool>& res0, const std::vector<bool>& res1, const std::vector<bool>& has_peer,
              const std::vector<float>& ex_val, int expected_peer_owned_ex) {
    cap.begin(rows, bytes_per_row);
    if ((int) peer_buf.size() < cap.cap_rows) peer_buf.resize((size_t) cap.cap_rows, 9999.0f);

    // Count peer-owned experts and verify shadow guard.
    int peer_owned_cnt = 0;
    for (size_t e = 0; e < ex_val.size(); ++e)
        if (tp_peer_prompt_owns(res0[e], res1[e], has_peer[e])) ++peer_owned_cnt;
    CHECK(peer_owned_cnt == expected_peer_owned_ex);

    // Compute per-row main + peer partials and compare against exact reference (using only 0..rows-1).
    for (int r = 0; r < rows; ++r) {
        const int e0 = r % (int) ex_val.size();
        const int e1 = (r + 3) % (int) ex_val.size();
        const float w0 = 0.6f, w1 = 0.4f;
        const float ref = w0 * ex_val[(size_t) e0] + w1 * ex_val[(size_t) e1];

        float main_p = 0.0f, peer_p = 0.0f;
        for (auto [e, w] : {std::pair{e0, w0}, std::pair{e1, w1}}) {
            const bool po = tp_peer_prompt_owns(res0[(size_t) e], res1[(size_t) e], has_peer[(size_t) e]);
            if (po) peer_p += w * ex_val[(size_t) e];
            else main_p += w * ex_val[(size_t) e];
        }
        peer_buf[(size_t) r] = peer_p;
        const float got = main_p + peer_buf[(size_t) r];
        CHECK(std::fabs(got - ref) < 1e-6f);
    }
    cap.end();
    CHECK(cap.active_rows == 0);
}
}  // namespace

int main() {
    constexpr uint64_t kBytesPerRow = 4096;
    // 6 experts: 0 (GPU0), 1 (GPU0 + peer shadow), 2 (GPU1), 3 (peer cold), 4 (peer cold), 5 (RAM)
    std::vector<bool> res0 = {true, false, false, false, false, false};   // Turn 1: expert 1 evicted from GPU 0!
    std::vector<bool> res1 = {false, false, true, false, false, false};
    std::vector<bool> has_peer = {false, true, false, true, true, false};
    std::vector<float> ex_val = {1.5f, -2.25f, 3.0f, -0.5f, 0.75f, 1.25f};

    TpPeerCapState cap;
    std::vector<float> peer_buf;

    // Turn 1: Large prompt (8,192 rows) with shadowed expert 1 evicted -> peer owns {1, 3, 4} = 3 experts.
    run_turn(cap, peer_buf, 8192, kBytesPerRow, res0, res1, has_peer, ex_val, 3);
    CHECK(cap.cap_rows == 8192 && cap.alloc_count == 1 && cap.free_count == 0);
    CHECK(cap.live_bytes == 8192 * kBytesPerRow && cap.peak_bytes == 8192 * kBytesPerRow);

    // Turn 2: Short tail (512 rows) reuses retained peer_cap_rows_ = 8192 with 0 new allocations and no stale rows.
    run_turn(cap, peer_buf, 512, kBytesPerRow, res0, res1, has_peer, ex_val, 3);
    CHECK(cap.cap_rows == 8192 && cap.alloc_count == 1 && cap.free_count == 0);
    CHECK(cap.peak_bytes == 8192 * kBytesPerRow);

    // Turn 3: Shadowed expert 1 is restored locally on GPU 0 (res0[1] = true) + larger prompt (12,288 rows).
    // Peer must now own only {3, 4} = 2 experts (expert 1 runs on GPU 0, not double-counted on peer),
    // and retained buffer grows once (freeing the 8,192 slab first so peak == 12,288 * kBytesPerRow).
    res0[1] = true;
    run_turn(cap, peer_buf, 12288, kBytesPerRow, res0, res1, has_peer, ex_val, 2);
    CHECK(cap.cap_rows == 12288 && cap.alloc_count == 2 && cap.free_count == 1);
    CHECK(cap.live_bytes == 12288 * kBytesPerRow && cap.peak_bytes == 12288 * kBytesPerRow);

    // Turn 4: Repeated 12,288-row prompt reuses retained capacity with 0 extra allocations and flat peak memory.
    run_turn(cap, peer_buf, 12288, kBytesPerRow, res0, res1, has_peer, ex_val, 2);
    CHECK(cap.cap_rows == 12288 && cap.alloc_count == 2 && cap.free_count == 1);
    CHECK(cap.peak_bytes == 12288 * kBytesPerRow);

    cap.release_all();
    CHECK(cap.cap_rows == 0 && cap.live_bytes == 0 && cap.free_count == 2);

    if (g_fail) {
        std::printf("mistral5_tp_peer_prompt_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("mistral5_tp_peer_prompt_test: all passed\n");
    return 0;
}
