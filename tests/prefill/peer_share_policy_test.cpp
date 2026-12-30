// tests/prefill/peer_share_policy_test.cpp - CPU tests for PeerShare dynamic launch-row sizing policy.
#include "prefill/peer_share_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool ok, const char* what) {
    if (ok) {
        ++g_pass;
        std::printf("ok %s\n", what);
    } else {
        ++g_fail;
        std::printf("FAIL %s\n", what);
    }
}

constexpr size_t kMiB = 1ull << 20;

size_t mock_scratch(int64_t rows) {
    // Mirrors the relative steps of launch_scratch_bytes (1024 -> 2048 -> 4096 rows).
    return (size_t) rows * (128ull << 10);
}

}  // namespace

int main() {
    using basalt::prefill::PeerShare;
    using namespace basalt::prefill::peer_share_detail;

    PeerShare::Dims d;
    d.n_embd = 4096;
    d.n_ff = 12288;
    d.max_tokens = 16384;
    d.max_rows = 16384 * 8;
    // est_grp_rows = n_tokens * 8 * 6 / 192 = n_tokens / 4: 16384->4096, 8192->2048, 2048->512 (<=1024).
    d.n_expert = 192;
    d.launch_experts = 6;
    d.launch_rows = 4096;
    d.reduce_primary = true;
    d.peer_reserve_bytes = 600 * kMiB;

    const size_t keep = 600 * kMiB + 32 * kMiB;
    const size_t acc = 256 * kMiB;
    const size_t act = 64 * kMiB;

    // 1. Plenty of VRAM picks target_launch_rows(d, n_tokens) across all 3 buckets.
    check(pick_launch_rows(d, 16384, true, acc, act, 4096 * kMiB, mock_scratch) == 4096,
          "plenty of VRAM picks 4096 rows for large chunk");
    check(pick_launch_rows(d, 8192, true, acc, act, 4096 * kMiB, mock_scratch) == 2048,
          "plenty of VRAM picks 2048 rows for medium chunk");
    check(pick_launch_rows(d, 2048, true, acc, act, 4096 * kMiB, mock_scratch) == 1024,
          "plenty of VRAM picks 1024 rows for small chunk");

    // 2. Tight for 4096 with reduction steps down 4096 -> 2048 -> 1024 while keeping reserve.
    check(pick_launch_rows(d, 16384, true, acc, act, acc + act + keep + mock_scratch(2048), mock_scratch) == 2048,
          "tight VRAM with reduction steps 4096 -> 2048");
    check(pick_launch_rows(d, 16384, true, acc, act, acc + act + keep + mock_scratch(1024), mock_scratch) == 1024,
          "tighter VRAM with reduction steps 4096 -> 1024");

    // 3. Regression: when acc_need cannot fit with peer_reserve_bytes + 32 MiB even at 1024, drop acc_need
    //    (ensure_reduce will skip reduction) and preserve peer_reserve_bytes instead of picking 4096.
    const size_t no_acc_pool = act + keep + mock_scratch(2048);
    check(pick_launch_rows(d, 16384, true, acc, act, no_acc_pool, mock_scratch) == 2048,
          "unfitting acc_need preserves peer reserve and picks 2048 rows");
    check(pick_launch_rows(d, 16384, true, acc, act, act + keep + mock_scratch(1024), mock_scratch) == 1024,
          "unfitting acc_need preserves peer reserve and picks 1024 rows");

    // 4. want_reduce == false also respects peer_reserve_bytes + 32 MiB and steps down.
    check(pick_launch_rows(d, 16384, false, acc, act, act + keep + mock_scratch(2048), mock_scratch) == 2048,
          "want_reduce=false steps 4096 -> 2048 to preserve peer reserve");
    check(pick_launch_rows(d, 16384, false, acc, act, act + keep + mock_scratch(1024), mock_scratch) == 1024,
          "want_reduce=false steps 4096 -> 1024 to preserve peer reserve");

    // 5. Extreme low / zero pool returns min(want, 1024), never upsizing to want.
    check(pick_launch_rows(d, 16384, true, acc, act, 0, mock_scratch) == 1024,
          "zero pool falls back to min(want, 1024)");
    for (bool reduce : {false, true}) {
        check(pick_launch_rows(d, 16384, reduce, acc, act, act + 32 * kMiB + mock_scratch(4096), mock_scratch) == 1024,
              "never buy optional launch rows with the reserve when even the minimum cannot fit beside it");
    }

    // 6. launch_rows < 1024 never upsizes past d.launch_rows.
    PeerShare::Dims d_small = d;
    d_small.launch_rows = 512;
    check(pick_launch_rows(d_small, 16384, true, acc, act, 0, mock_scratch) == 512,
          "launch_rows < 1024 never upsizes under pressure");

    // 7. reduce_primary == false always returns d.launch_rows.
    PeerShare::Dims d_off = d;
    d_off.reduce_primary = false;
    check(pick_launch_rows(d_off, 16384, true, acc, act, 0, mock_scratch) == 4096,
          "reduce_primary=false returns d.launch_rows");

    // 8. sat_add and huge peer_reserve_bytes never overflow.
    const size_t smax = std::numeric_limits<size_t>::max();
    check(sat_add(smax - 10, 20) == smax, "sat_add saturates on overflow");
    PeerShare::Dims d_huge = d;
    d_huge.peer_reserve_bytes = smax - 1;
    check(reduce_keep_bytes(d_huge) == smax, "reduce_keep_bytes saturates on overflow");
    check(extra_stage_keep_bytes(d_huge) == smax, "extra_stage_keep_bytes saturates on overflow");
    check(pick_launch_rows(d_huge, 16384, true, acc, act, act + 32 * kMiB + mock_scratch(1024), mock_scratch) == 1024,
          "huge peer_reserve_bytes does not overflow and picks 1024");

    // 9. launch_rows_needs_mem_query skips peer cudaMemGetInfo whenever target_launch_rows <= 1024 (all 3
    //    pick_launch_rows steps collapse to want) or reduce_primary is off.
    check(launch_rows_needs_mem_query(d, 16384), "4096-row target needs peer VRAM query");
    check(launch_rows_needs_mem_query(d, 8192), "2048-row target needs peer VRAM query");
    check(!launch_rows_needs_mem_query(d, 2048), "1024-row target skips peer VRAM query");
    check(!launch_rows_needs_mem_query(d, 0), "zero tokens skips peer VRAM query");
    check(!launch_rows_needs_mem_query(d_small, 16384), "launch_rows <= 1024 skips peer VRAM query");
    check(!launch_rows_needs_mem_query(d_off, 16384), "reduce_primary=false skips peer VRAM query");
    for (size_t pool : {size_t{0}, acc + act + keep + mock_scratch(4096)}) {
        check(pick_launch_rows(d, 2048, true, acc, act, pool, mock_scratch) == target_launch_rows(d, 2048),
              "when target_launch_rows <= 1024, pick_launch_rows is independent of free VRAM");
    }

    // 10. Dynamic extra staging requires P2P so non-P2P links never queue extra H2D stage copies ahead of d_act.
    PeerShare::Dims d_stage = d;
    d_stage.group_bytes = 16 * kMiB;
    check(allow_extra_stage(d_stage, true), "P2P with reduce_primary allows dynamic extra staging");
    check(!allow_extra_stage(d_stage, false), "non-P2P disables dynamic extra staging");
    check(!allow_extra_stage(d_off, true), "reduce_primary=false disables dynamic extra staging");
    d_stage.group_bytes = 0;
    check(!allow_extra_stage(d_stage, true), "zero group_bytes disables dynamic extra staging");

    std::printf("peer_share_policy_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
