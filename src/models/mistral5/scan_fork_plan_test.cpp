// src/models/mistral5/scan_fork_plan_test.cpp - CUDA-free host tests for prompt scan-fork buffer placement.
#include "models/mistral5/scan_fork_plan.hpp"
#include "models/mistral5/kv_stage_plan.hpp"

#include <cstdint>
#include <cstdio>

namespace {

using basalt::core::cuda_malloc_bytes;
using basalt::models::mistral5::ScanForkMode;
using basalt::models::mistral5::ScanForkPlan;
using basalt::models::mistral5::plan_scan_fork;
using basalt::models::mistral5::scan_fork_align256;

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_placement_tiers() {
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kXq = 660 * kMiB;
    constexpr uint64_t kEx = 480 * kMiB;
    const uint64_t xq_off = scan_fork_align256(kXq);
    const uint64_t ex_n = scan_fork_align256(kEx);
    const uint64_t slab_own = cuda_malloc_bytes(xq_off + kEx);
    const uint64_t xq_own = cuda_malloc_bytes(kXq);
    const uint64_t loan = 2048 * kMiB;

    // 1. Spare-first: both buffers fit in spare VRAM; entire loan remains untouched.
    {
        const ScanForkPlan p = plan_scan_fork(true, false, kXq, kEx, loan, slab_own);
        check(p.mode == ScanForkMode::Owned, "spare >= slab_own picks Owned");
        check(p.loan_used == 0 && p.untouched == loan, "Owned leaves entire loan untouched");
        check(p.xq_offset == xq_off && p.slab_bytes == xq_off + kEx, "Owned slab layout matches alignment");
    }

    // 2. OwnedPlusLoan: xq_h in spare VRAM, ex_rows spills into tail of loan.
    {
        const ScanForkPlan p = plan_scan_fork(true, false, kXq, kEx, loan, slab_own - 1);
        check(p.mode == ScanForkMode::OwnedPlusLoan, "spare below slab_own picks OwnedPlusLoan");
        check(p.loan_used == ex_n, "OwnedPlusLoan carves aligned ex_rows from loan");
        check(p.ex_loan_offset + p.ex_bytes <= loan, "OwnedPlusLoan ex_rows stays within loan");
        check(p.untouched == p.ex_loan_offset && p.untouched + p.loan_used == loan,
              "OwnedPlusLoan untouched prefix is strictly disjoint");
    }

    // 3. Loan: spare cannot fit xq_h, both buffers spill into tail of loan.
    {
        const ScanForkPlan p = plan_scan_fork(true, false, kXq, kEx, loan, xq_own - 1);
        check(p.mode == ScanForkMode::Loan, "tight spare picks Loan");
        check(p.loan_used == xq_off + ex_n, "Loan carves aligned xq_h + ex_rows");
        check(p.xq_loan_offset + kXq <= p.ex_loan_offset, "Loan xq_h and ex_rows are disjoint");
        check(p.ex_loan_offset + kEx <= loan, "Loan ex_rows stays within loan");
        check(p.untouched == p.xq_loan_offset && p.untouched + p.loan_used == loan,
              "Loan untouched prefix is strictly disjoint");
    }

    // 4. Unaligned loan_pool rounds loan_end down to 256 bytes so carved offsets stay aligned and in range.
    {
        const uint64_t unaligned_loan = xq_off + ex_n + 137;
        const ScanForkPlan p = plan_scan_fork(true, false, kXq, kEx, unaligned_loan, 0);
        check(p.mode == ScanForkMode::Loan, "unaligned loan still fits exact 256B-aligned pair");
        check((p.xq_loan_offset & 255u) == 0 && (p.ex_loan_offset & 255u) == 0,
              "unaligned loan keeps both offsets 256B-aligned");
        check(p.ex_loan_offset + kEx <= unaligned_loan, "unaligned loan stays strictly inside loan_pool");
        check(p.untouched == p.xq_loan_offset && p.untouched == 0, "unaligned loan untouched prefix stays exact");
    }

    // 5. OwnedPlusLoan with unaligned loan_pool stays aligned and strictly inside loan_pool.
    {
        const uint64_t unaligned_loan = ex_n + 137;
        const ScanForkPlan p = plan_scan_fork(true, false, kXq, kEx, unaligned_loan, xq_own);
        check(p.mode == ScanForkMode::OwnedPlusLoan, "OwnedPlusLoan fits exact 256B-aligned ex_rows in unaligned loan");
        check((p.ex_loan_offset & 255u) == 0, "OwnedPlusLoan keeps ex_loan_offset 256B-aligned");
        check(p.ex_loan_offset + kEx <= unaligned_loan, "OwnedPlusLoan ex_rows stays inside unaligned loan_pool");
        check(p.untouched == p.ex_loan_offset && p.untouched == 0,
              "OwnedPlusLoan untouched prefix stays exact on unaligned loan");
    }

    // 6. Boundary: spare fits xq_h, but loan_end < ex_n falls through to None.
    {
        const uint64_t short_loan = ex_n - 1;
        const ScanForkPlan p = plan_scan_fork(true, false, kXq, kEx, short_loan, xq_own);
        check(p.mode == ScanForkMode::None && p.loan_used == 0 && p.untouched == short_loan,
              "OwnedPlusLoan falls through to None when loan_end < ex_n");
    }

    // 7. Boundary: loan_pool one byte below aligned xq_off + ex_n skips Loan cleanly.
    {
        const uint64_t short_loan = xq_off + ex_n - 1;
        const ScanForkPlan p = plan_scan_fork(true, false, kXq, kEx, short_loan, 0);
        check(p.mode == ScanForkMode::None && p.loan_used == 0 && p.untouched == short_loan,
              "Loan skips when loan_end < loan_fork_b");
    }
}

void test_skip_cases() {
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kXq = 660 * kMiB;
    constexpr uint64_t kEx = 480 * kMiB;
    const uint64_t loan = 1000 * kMiB;

    // Without input aliasing.
    const ScanForkPlan no_alias = plan_scan_fork(false, false, kXq, kEx, 4096 * kMiB, 4096 * kMiB);
    check(no_alias.mode == ScanForkMode::None && no_alias.loan_used == 0 && no_alias.untouched == 4096 * kMiB,
          "no inp_alias skips scan fork");

    // External VRAM loan (boundary_ >= 0) stays completely untouched.
    const ScanForkPlan ext = plan_scan_fork(true, true, kXq, kEx, 4096 * kMiB, 4096 * kMiB);
    check(ext.mode == ScanForkMode::None && ext.loan_used == 0 && ext.untouched == 4096 * kMiB,
          "external loan skips scan fork and keeps loan untouched");

    // Tight VRAM and insufficient loan_pool skip cleanly.
    const ScanForkPlan tight = plan_scan_fork(true, false, kXq, kEx, loan, 100 * kMiB);
    check(tight.mode == ScanForkMode::None && tight.loan_used == 0 && tight.untouched == loan,
          "tight VRAM and short loan skip scan fork");

    // Zero-sized buffers skip cleanly.
    const ScanForkPlan zero_xq = plan_scan_fork(true, false, 0, kEx, loan, loan);
    check(zero_xq.mode == ScanForkMode::None && zero_xq.untouched == loan, "zero xq_bytes skips scan fork");
    const ScanForkPlan zero_ex = plan_scan_fork(true, false, kXq, 0, loan, loan);
    check(zero_ex.mode == ScanForkMode::None && zero_ex.untouched == loan, "zero ex_bytes skips scan fork");
}

void test_host_kv_loan() {
    using basalt::models::mistral5::kv_stage_loan_bytes;
    constexpr uint64_t mib = 1ull << 20;
    constexpr uint64_t pool = 401 * mib, stage = 198 * mib;
    const auto bytes = kv_stage_loan_bytes(393216, 528, pool, 0);
    check(bytes == stage, "one full FP8 layer on the loan when the free pool cannot stage it");
    const auto scan = plan_scan_fork(true, false, 29 * mib, 256 * mib, pool - bytes, 0);
    check(scan.mode == ScanForkMode::None && scan.untouched == pool - stage,
          "optional scan cannot overlap KV staging or expose it to displaced experts");
    check(kv_stage_loan_bytes(393216, 528, pool, stage) == 0, "keep all expert copies when ordinary staging fits");
    check(kv_stage_loan_bytes(393216, 528, stage - 1, 0) == 0, "short loan stays intact");
    check(kv_stage_loan_bytes(1, 528, 768, 0) == 768, "round a tail allocation to 256 bytes");
    check(kv_stage_loan_bytes(1, 528, 767, 0) == 0, "leave a short unaligned tail alone");
    check(kv_stage_loan_bytes(0, 528, pool, 0) == 0 && kv_stage_loan_bytes(1, 0, pool, 0) == 0, "empty layer");
    check(kv_stage_loan_bytes(UINT64_MAX, 528, pool, 0) == 0, "reject size overflow");
    check(kv_stage_loan_bytes(UINT64_MAX, 1, pool, 0) == 0, "reject alignment overflow");

    using basalt::models::mistral5::tp_kv_stage_bytes;
    constexpr uint64_t grown = tp_kv_stage_bytes(true, 524288, 120018, 16384, 250000 - 120018, 528);
    check(grown == 132000000 && grown > 92 * mib, "reserve past the 92 MiB left after expert lending, through 250K");
    check(tp_kv_stage_bytes(true, 524288, 250000, 250000, 0, 528) == 264000000,
          "500K continuation includes cached rows even without a total");
    check(tp_kv_stage_bytes(true, 524288, 250000, 250000, 500000, 528) == 264 * mib,
          "staging stops at the context limit");
    check(tp_kv_stage_bytes(false, 524288, 250000, 250000, 0, 528) == 0, "VRAM KV adds no staging");

    using basalt::models::mistral5::kv_stage_loan_bytes_for;
    using basalt::models::mistral5::kv_stage_loan_fits;
    check(!kv_stage_loan_fits(250000, 528, 92 * mib) && kv_stage_loan_fits(250000, 528, grown),
          "the old spare is too small, but the reserved rank buffer holds all rows");
    constexpr uint64_t full_1m = 1048576, prompt_192k = 192230;
    const uint64_t stage_192k = (prompt_192k * 528 + 255) & ~uint64_t(255);
    check(kv_stage_loan_bytes_for(393216, prompt_192k, 528, pool, 0) == stage,
          "prefer full context loan when it fits");
    check(kv_stage_loan_bytes_for(full_1m, prompt_192k, 528, 285 * mib, 0) == stage_192k,
          "fall back to prompt-end loan when full context does not fit");
    check(kv_stage_loan_bytes_for(full_1m, prompt_192k, 528, stage_192k - 1, 0) == 0,
          "return zero when neither full context nor prompt end fits");
    check(kv_stage_loan_bytes_for(full_1m, 0, 528, 285 * mib, 0) == 0,
          "skip fallback when kv_end is zero");
    check(kv_stage_loan_bytes_for(full_1m, full_1m, 528, 285 * mib, 0) == 0,
          "skip fallback when kv_end equals full context");
    check(kv_stage_loan_bytes_for(full_1m, prompt_192k, 528, 285 * mib, stage_192k) == 0,
          "skip fallback when prompt end fits in spare VRAM");
    check(kv_stage_loan_fits(0, 528, stage_192k) && kv_stage_loan_fits(prompt_192k, 528, stage_192k),
          "loan fits exact prompt end and zero");
    check(kv_stage_loan_fits(prompt_192k / 2, 528, stage_192k),
          "shrinking prompt reuses larger loan");
    check(!kv_stage_loan_fits(prompt_192k + 1, 528, stage_192k),
          "growing prompt rejects undersized loan");
    check(!kv_stage_loan_fits(UINT64_MAX, 528, stage_192k),
          "overflow-safe fit check rejects huge kv_end");
}

}  // namespace

int main() {
    test_host_kv_loan();
    test_placement_tiers();
    test_skip_cases();
    if (g_fail != 0) return 1;
    std::printf("scan_fork_plan_test: ok\n");
    return 0;
}
