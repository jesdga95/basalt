// prefill_grouped_plan_test - CPU unit tests for layer-grouped prefill planning (group partitioning,
// drafter tap layer mapping, host RAM budget clamping, super-window partitioning, and bandwidth crossover).
#include "models/qwen4exp/prefill/grouped_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace basalt::prefill::detail;

int fail(const char* msg, int line) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    return 1;
}

#define CHECK(cond) do { if (!(cond)) return fail(#cond, __LINE__); } while (0)

int test_build_layer_groups() {
    // Qwen4-35B-A3B: 40 layers, qsa_interval = 4 -> 10 groups [0..4), [4..8), ..., [36..40)
    const auto g40 = build_layer_groups(0, 40, 4);
    CHECK(g40.size() == 10);
    for (int64_t i = 0; i < 10; ++i) {
        CHECK(g40[(size_t) i].lb == i * 4);
        CHECK(g40[(size_t) i].le == (i + 1) * 4);
        CHECK(g40[(size_t) i].qsa_begin == i);
        CHECK(g40[(size_t) i].qsa_end == i + 1);
    }

    // Multi-QSA grouping (S=2, S=5, S=10): cuts group boundaries proportionally to spare staging pools.
    const auto g40_s2 = build_layer_groups(0, 40, 4, 2);
    CHECK(g40_s2.size() == 5);
    CHECK(g40_s2[0].lb == 0 && g40_s2[0].le == 8 && g40_s2[0].qsa_begin == 0 && g40_s2[0].qsa_end == 2);
    CHECK(g40_s2[4].lb == 32 && g40_s2[4].le == 40 && g40_s2[4].qsa_begin == 8 && g40_s2[4].qsa_end == 10);

    const auto g40_s10 = build_layer_groups(0, 40, 4, 10);
    CHECK(g40_s10.size() == 1);
    CHECK(g40_s10[0].lb == 0 && g40_s10[0].le == 40 && g40_s10[0].qsa_begin == 0 && g40_s10[0].qsa_end == 10);

    // Trailing GDN layers after the last QSA layer form a final non-QSA group.
    const auto g42 = build_layer_groups(0, 42, 4);
    CHECK(g42.size() == 11);
    CHECK(g42[10].lb == 40 && g42[10].le == 42);
    CHECK(g42[10].qsa_begin == g42[10].qsa_end);

    // Sub-range keeps global QSA ordinals.
    const auto sub = build_layer_groups(4, 12, 4);
    CHECK(sub.size() == 2);
    CHECK(sub[0].lb == 4 && sub[0].le == 8 && sub[0].qsa_begin == 1 && sub[0].qsa_end == 2);
    CHECK(sub[1].lb == 8 && sub[1].le == 12 && sub[1].qsa_begin == 2 && sub[1].qsa_end == 3);

    CHECK(build_layer_groups(0, 0, 4).empty());
    return 0;
}

int test_tap_write_layer() {
    // block_input (hc_mean = false): writes at target + 1, except target == n_layers - 1 writes at n_layers - 1.
    CHECK(tap_write_layer(3, 40, false) == 4);
    CHECK(tap_write_layer(15, 40, false) == 16);
    CHECK(tap_write_layer(39, 40, false) == 39);
    // hc_mean = true: writes at target layer itself.
    CHECK(tap_write_layer(3, 40, true) == 3);
    CHECK(tap_write_layer(39, 40, true) == 39);
    return 0;
}

int test_host_budget() {
    CHECK(grouped_host_budget_bytes(0) == 0);
    CHECK(grouped_host_budget_bytes(4096) == 0);
    CHECK(grouped_host_budget_bytes(2048) == 0);
    // 16 GiB free -> (16384 - 4096) / 4 = 3072 MiB
    CHECK(grouped_host_budget_bytes(16384) == (3072ull << 20));
    // Tight above headroom: take at most a quarter of the remaining 104 MiB.
    CHECK(grouped_host_budget_bytes(4200) == (26ull << 20));
    // Large host -> capped at 8 GiB
    CHECK(grouped_host_budget_bytes(92160) == (8192ull << 20));
    return 0;
}

int test_partition_super_windows() {
    const uint64_t rb_row = 10240ull * 2ull;  // 20 KiB/tok
    // 4 chunks of 8192 tokens = 160 MiB/chunk; budget = 350 MiB fits 2 chunks per window -> 2 windows
    const std::vector<int64_t> chunks = {8192, 8192, 8192, 8192};
    const auto wins = partition_super_windows(chunks, rb_row, 0, 350ull << 20);
    CHECK(wins.size() == 2);
    CHECK(wins[0].chunk_begin == 0 && wins[0].chunk_end == 2 && wins[0].tok_begin == 0 && wins[0].tok_count == 16384);
    CHECK(wins[1].chunk_begin == 2 && wins[1].chunk_end == 4 && wins[1].tok_begin == 16384 && wins[1].tok_count == 16384);

    // Budget smaller than one chunk -> empty (caller falls back to chunk-major).
    CHECK(partition_super_windows(chunks, rb_row, 0, 100ull << 20).empty());

    // Variable head chunk + trailing tail chunk preserves exact token offsets (40 + 160 = 200 MiB, 160 + 19.5 = 179.5 MiB).
    const std::vector<int64_t> var = {2048, 8192, 8192, 1000};
    const auto wv = partition_super_windows(var, rb_row, 0, 250ull << 20);
    CHECK(wv.size() == 2);
    CHECK(wv[0].chunk_begin == 0 && wv[0].chunk_end == 2 && wv[0].tok_begin == 0 && wv[0].tok_count == 10240);
    CHECK(wv[1].chunk_begin == 2 && wv[1].chunk_end == 4 && wv[1].tok_begin == 10240 && wv[1].tok_count == 9192);
    return 0;
}

int test_plan_crossover() {
    GroupedPlanInput base;
    base.n_groups = 10;
    base.n_qsa_groups = 10;
    base.rb_row_bytes = 10240ull * 2ull;
    base.kv_block_bytes = 4224ull;  // int8: 1056 B/tok
    base.page_size = 4;
    base.host_budget_bytes = 8192ull << 20;

    // Single chunk never uses layer-grouped.
    {
        auto in = base;
        in.disk_kv = true;
        in.link_gbps = 200.0;
        in.chunk_lens = {8192};
        CHECK(!plan_layer_grouped(in).use_grouped);
    }

    // Disk KV on UMA (200 GB/s): wins from 16K (2 chunks) onward.
    {
        auto in = base;
        in.disk_kv = true;
        in.link_gbps = 200.0;
        in.chunk_lens.assign(8, 8192);  // 64K
        const auto p = plan_layer_grouped(in);
        CHECK(p.use_grouped);
        CHECK(p.windows.size() == 1);
        CHECK(p.est_kv_saved_ms > p.est_rb_ms * 4.0);
    }

    // Disk KV on discrete PCIe 4 (28 GB/s): 2 chunks (16K) stays chunk-major; 8 chunks (64K) activates grouped.
    {
        auto in = base;
        in.disk_kv = true;
        in.link_gbps = 28.0;
        in.chunk_lens.assign(2, 8192);
        CHECK(!plan_layer_grouped(in).use_grouped);
        in.chunk_lens.assign(8, 8192);
        CHECK(plan_layer_grouped(in).use_grouped);
    }

    // RAM-streamed INT8 KV: 64K and 128K stay chunk-major (history_copy hides staging behind GDN);
    // on a discrete GPU (1800 GB/s, 28 GB/s PCIe 4), ultra-long 1280K exceeds the GDN hide window and activates.
    {
        auto in = base;
        in.disk_kv = false;
        in.link_gbps = 28.0;
        in.card_bw_gbps = 1800.0;
        in.chunk_lens.assign(8, 8192);    // 64K
        CHECK(!plan_layer_grouped(in).use_grouped);
        in.chunk_lens.assign(16, 8192);   // 128K
        CHECK(!plan_layer_grouped(in).use_grouped);
        in.chunk_lens.assign(160, 8192);  // 1280K
        in.host_budget_bytes = 32768ull << 20;
        CHECK(plan_layer_grouped(in).use_grouped);
    }

    // RAM-streamed FP16 KV (2x KV bytes): on an integrated GPU with slower GDN compute (273 GB/s, 59 GB/s link),
    // 256K stays chunk-major because 3 GDN layers hide the 512 MiB transfer; on discrete (1800 GB/s, 28 GB/s), 640K activates.
    {
        auto in = base;
        in.disk_kv = false;
        in.kv_block_bytes = 8192ull;
        in.link_gbps = 59.0;
        in.card_bw_gbps = 273.0;
        in.chunk_lens.assign(32, 8192);   // 256K on UMA stays chunk-major
        CHECK(!plan_layer_grouped(in).use_grouped);
        in.link_gbps = 28.0;
        in.card_bw_gbps = 1800.0;
        in.chunk_lens.assign(80, 8192);   // 640K on discrete activates
        in.host_budget_bytes = 16384ull << 20;
        CHECK(plan_layer_grouped(in).use_grouped);
    }

    // Deep multi-turn continuation (pos0 = 1M, 4 new chunks) on discrete PCIe 4 activates for RAM-streamed INT8.
    {
        auto in = base;
        in.disk_kv = false;
        in.pos0 = 1048576;
        in.link_gbps = 28.0;
        in.card_bw_gbps = 1800.0;
        in.chunk_lens.assign(4, 8192);
        CHECK(plan_layer_grouped(in).use_grouped);
    }

    // Zero host RAM budget disables multi-group mode cleanly, while single-group persistent staging needs zero host Rb.
    {
        auto in = base;
        in.disk_kv = true;
        in.link_gbps = 200.0;
        in.chunk_lens.assign(16, 8192);
        in.host_budget_bytes = 0;
        CHECK(!plan_layer_grouped(in).use_grouped);
        in.n_groups = 1;
        const auto p1 = plan_layer_grouped(in);
        CHECK(p1.use_grouped);
        CHECK(p1.windows.size() == 1);
        CHECK(p1.est_rb_ms == 0.0);
    }
    return 0;
}

}  // namespace

int main() {
    if (test_build_layer_groups() != 0) return 1;
    if (test_tap_write_layer() != 0) return 1;
    if (test_host_budget() != 0) return 1;
    if (test_partition_super_windows() != 0) return 1;
    if (test_plan_crossover() != 0) return 1;
    std::printf("prefill_grouped_plan_test: ok\n");
    return 0;
}
