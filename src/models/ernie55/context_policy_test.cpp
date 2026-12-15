// src/models/ernie55/context_policy_test.cpp - unit tests for ERNIE-5.5 elastic KV context planning and split ceiling.
#include "models/ernie55/context_policy.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

}  // namespace

int main() {
    using namespace basalt::models::ernie55::ctxp;
    using basalt::core::kElasticKvBase;
    using basalt::core::kElasticKvBaseBatch;

    // ERNIE-5.5-Flash geometry: 37 HCA (ratio 128, head_dim 512) + 6 MLA-DSA (kv_lora 512, rope 64, idx 128).
    constexpr int n_hca = 37, n_dsa = 6, hca_ratio = 128, hca_dim = 512, kv_lora = 512, rope = 64, idx = 128;
    constexpr int64_t kMax = 262144;

    // 1. Elastic startup bytes at 262K are much smaller than full static 262K allocation.
    const uint64_t full_fp8 = (uint64_t) kMax * bytes_per_position(n_hca, n_dsa, hca_ratio, hca_dim, kv_lora, rope, idx, CacheFormat::Fp8);
    const uint64_t solo_start = startup_kv_bytes(kMax, n_hca, n_dsa, hca_ratio, hca_dim, kv_lora, rope, idx, CacheFormat::Fp8, /*sessions=*/1);
    const uint64_t batch_start = startup_kv_bytes(kMax, n_hca, n_dsa, hca_ratio, hca_dim, kv_lora, rope, idx, CacheFormat::Fp8, /*sessions=*/2);
    check(solo_start < full_fp8 / 4, "solo elastic startup KV should be < 1/4 of full 262K");
    check(batch_start < solo_start / 2, "batch elastic startup KV (4K base) should be < 1/2 of solo (32K base)");
    check(batch_start < (100ull << 20), "batch 262K fp8 startup KV should be under 100 MiB per session");

    // 2. plan_context accepts 262K fp8 and fp16 on a 16 GB card (e.g. 6 GiB free per session in parallel=2) thanks to elastic base.
    const Plan p_fp8 = plan_context(kMax, kMax, 6ull << 30, 18, 4, hca_ratio, hca_dim, kv_lora, rope, idx, CacheFormat::Fp8, 2);
    check(p_fp8.error.empty() && p_fp8.context == kMax, "262K fp8 parallel=2 fits on 6 GiB free card 1");

    const Plan p_fp16 = plan_context(kMax, kMax, 6ull << 30, 18, 4, hca_ratio, hca_dim, kv_lora, rope, idx, CacheFormat::Fp16, 2);
    check(p_fp16.error.empty() && p_fp16.context == kMax, "262K fp16 parallel=2 fits startup check on 6 GiB free card 1");

    // 3. Out-of-range context is rejected.
    const Plan p_lo = plan_context(512, kMax, 8ull << 30, n_hca, n_dsa, hca_ratio, hca_dim, kv_lora, rope, idx, CacheFormat::Fp8, 1);
    check(!p_lo.error.empty(), "context < 1024 refused");
    const Plan p_hi = plan_context(kMax + 1, kMax, 8ull << 30, n_hca, n_dsa, hca_ratio, hca_dim, kv_lora, rope, idx, CacheFormat::Fp8, 1);
    check(!p_hi.error.empty(), "context > max_pos refused");

    // 4. Tiny free VRAM refuses even startup KV.
    const Plan p_oom = plan_context(kMax, kMax, 16ull << 20, n_hca, n_dsa, hca_ratio, hca_dim, kv_lora, rope, idx, CacheFormat::Fp8, 1);
    check(!p_oom.error.empty(), "16 MiB free VRAM refuses 262K startup KV");

    // 5. split_ceiling is bounded by the tighter card (Card 1 owns 4 DSA layers vs Card 0's 2 DSA layers).
    const double dsa_per_layer = (double) dsa_bytes_per_position(1, kv_lora, rope, idx, CacheFormat::Fp8);
    const double cells[2] = {2.0 * dsa_per_layer, 4.0 * dsa_per_layer};
    const double spare[2] = {4.0 * (double) (1ull << 30), 2.0 * (double) (1ull << 30)};   // Card 1 tighter
    const int64_t ceil1 = split_ceiling(kElasticKvBaseBatch, kMax, 2, spare, cells);
    const int64_t expected_c1 = std::min<int64_t>(kMax, kElasticKvBaseBatch + (int64_t) (spare[1] / cells[1]));
    check(ceil1 == expected_c1, "split_ceiling matches tighter card (Card 1)");
    check(ceil1 == kMax, "2 GiB spare on Card 1 (4 DSA fp8 layers = ~724 MiB @ 262K) reaches full 262K");

    // 6. The MLA-DSA positions a start backs or holds (startup_positions): the sessions' bases with --kv-pool on, every
    // session's whole context with full, N tokens model-wide (at most full), never below the bases.
    check(startup_positions(kMax, 1, 0) == kElasticKvBase && startup_positions(kMax, 2, 0) == 2 * kElasticKvBaseBatch, "on: the bases");
    check(startup_positions(kMax, 2, basalt::core::kKvFloorFull) == 2 * kMax, "full: every session at the whole context");
    check(startup_positions(kMax, 2, 300000) == 300000 && startup_positions(kMax, 2, 1000000) == 2 * kMax, "N: model-wide, at most full");
    check(startup_positions(kMax, 2, 100) == 2 * kElasticKvBaseBatch, "N below the bases holds the bases");

    // Tighter spare (300 MiB on Card 1) limits ceiling below 262K.
    const double tight[2] = {4.0 * (double) (1ull << 30), 300.0 * 1048576.0};
    const int64_t ceil2 = split_ceiling(kElasticKvBaseBatch, kMax, 2, tight, cells);
    check(ceil2 > kElasticKvBaseBatch && ceil2 < kMax, "300 MiB spare on Card 1 caps ceiling below 262K");

    // Zero spare clamps at backed.
    const double zero[2] = {-100.0, -50.0};
    check(split_ceiling(kElasticKvBase, kMax, 2, zero, cells) == kElasticKvBase, "negative spare clamps to backed");

    if (g_fail) return 1;
    std::printf("ernie55_context_policy_test: ok\n");
    return 0;
}
