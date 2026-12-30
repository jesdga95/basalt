// src/models/mistral5/gdp_tc_plan_test.cpp - pure-C++ tests for chunk-16 tensor-core GDP strip sizing and eligibility.
#include "models/mistral5/gdp_tc_plan.hpp"
#include "models/mistral5/scan_fork_plan.hpp"

#include <cstdio>
#include <limits>

namespace {

using namespace basalt::models::mistral5;

int g_fail = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

void expect_u64(uint64_t got, uint64_t want, const char* what) {
    if (got != want) {
        std::printf("FAIL: %s: got %llu, want %llu\n", what, (unsigned long long) got, (unsigned long long) want);
        ++g_fail;
    }
}

void expect_int(int got, int want, const char* what) {
    if (got != want) {
        std::printf("FAIL: %s: got %d, want %d\n", what, got, want);
        ++g_fail;
    }
}

}  // namespace

int main() {
    constexpr int H = 24, N = 3, K = 128, V = 64;
    constexpr int64_t kConvCols = (int64_t) H * (K + N * K + N * V);   // 16896
    constexpr int64_t kLd = 18432;
    constexpr int64_t kAbCols = (int64_t) H * (1 + N);                 // 96
    constexpr int64_t kOutCols = (int64_t) H * V;                      // 1536
    constexpr size_t kScr128 = (size_t) 128 * H * kGdpTcRecordBytes;   // 65,323,008 B

    // Strip bytes and overflow guards.
    expect_u64(gdp_tc_strip_bytes(H, 128), kScr128, "24 heads x 128 chunks bytes");
    expect_u64(gdp_tc_strip_bytes(0, 128), 0, "zero heads");
    expect_u64(gdp_tc_strip_bytes(H, 0), 0, "zero chunks");
    expect_u64(gdp_tc_strip_bytes(-1, 8), 0, "negative heads");
    expect_u64(gdp_tc_strip_bytes(std::numeric_limits<int>::max(), std::numeric_limits<int>::max()), 0,
               "strip bytes overflow");

    // Chunk choice and external-loan / invalid guards.
    expect_int(gdp_tc_choose_chunks(63, N, H, false), 0, "rows < 64");
    expect_int(gdp_tc_choose_chunks(64, N, H, false), 0, "rows=64 gives 4 < 8 chunks");
    expect_int(gdp_tc_choose_chunks(112, N, H, false), 0, "rows=112 gives 7 < 8 chunks");
    expect_int(gdp_tc_choose_chunks(113, N, H, false), 8, "rows=113 gives 8 chunks");
    expect_int(gdp_tc_choose_chunks(2048, N, H, false), 128, "rows=2048 gives 128 chunks");
    expect_int(gdp_tc_choose_chunks(16384, N, H, false), 128, "rows=16384 caps at 128 chunks");
    expect_int(gdp_tc_choose_chunks(16384, N, H, true), 0, "external loan disables scratch");
    expect_int(gdp_tc_choose_chunks(16384, 2, H, false), 0, "n != 3");
    expect_int(gdp_tc_choose_chunks(16384, N, 0, false), 0, "heads == 0");

    // Strip loop keeps every strip >= 64 rows and sums exactly to rows.
    for (int strip : {128, 144, 1984, 2048}) {
        for (int rows = 64; rows <= 20000; rows += (rows < 260 ? 1 : 37)) {
            int r0 = 0, steps = 0;
            while (r0 < rows) {
                const int sn = gdp_tc_next_strip_rows(rows, r0, strip);
                if (sn < 64 || sn > strip || r0 + sn > rows) {
                    std::printf("FAIL: strip=%d rows=%d r0=%d gave sn=%d\n", strip, rows, r0, sn);
                    ++g_fail;
                    break;
                }
                r0 += sn;
                ++steps;
            }
            expect(r0 == rows && steps > 0, "strip walk reaches rows");
        }
    }
    expect_int(gdp_tc_next_strip_rows(2049, 0, 2048), 1984, "2049 splits 1984 + 65");
    expect_int(gdp_tc_next_strip_rows(2049, 1984, 2048), 65, "2049 second strip is 65");
    expect_int(gdp_tc_next_strip_rows(2111, 0, 2048), 1984, "2111 splits 1984 + 127");
    expect_int(gdp_tc_next_strip_rows(2112, 0, 2048), 2048, "2112 splits 2048 + 64");

    // Owned vs loan backing (takes from tail of unused loan prefix on both protected and unprotected loans).
    expect(gdp_tc_can_own(kScr128, kScr128), "exact spare can own");
    expect(!gdp_tc_can_own(kScr128 - 1, kScr128), "short spare cannot own");
    expect(!gdp_tc_can_own(kScr128, 0), "zero own bytes rejected");
    expect_u64(gdp_tc_loan_take(true, kScr128, kScr128), kScr128, "protected loan exact fit");
    expect_u64(gdp_tc_loan_take(true, kScr128 - 1, kScr128), 0, "protected loan short");
    expect_u64(gdp_tc_loan_take(false, kScr128 * 4, kScr128), kScr128, "unprotected loan tail carve");
    expect_u64(gdp_tc_loan_take(false, kScr128 - 1, kScr128), 0, "unprotected loan short");

    // Range overlap checks, including near-UINTPTR_MAX overflow.
    expect(!gdp_tc_ranges_overlap(0x1000, 0x100, 0x1100, 0x100), "touching ranges do not overlap");
    expect(gdp_tc_ranges_overlap(0x1000, 0x101, 0x1100, 0x100), "one-byte overlap");
    expect(gdp_tc_ranges_overlap(0x1000, 0x400, 0x1100, 0x100), "nested overlap");
    expect(!gdp_tc_ranges_overlap(0, 0x100, 0, 0x100), "null range");
    expect(!gdp_tc_ranges_overlap(0x1000, 0, 0x1000, 0x100), "zero length");
    expect(gdp_tc_ranges_overlap(std::numeric_limits<uintptr_t>::max() - 8, 32,
                                 std::numeric_limits<uintptr_t>::max() - 4, 16),
           "overflow-safe overlap");

    // Host argument eligibility matrix (valid + all negative cases).
    const uintptr_t conv = 0x10000000ull;
    const uintptr_t ab   = 0x60000000ull;
    const uintptr_t st   = 0x70000000ull;
    const uintptr_t out  = 0x80000000ull;
    const uintptr_t scr  = 0xA0000000ull;
    const size_t scr8 = (size_t) gdp_tc_strip_bytes(H, 8);
    expect(gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, out, scr, kScr128, 16384, N, H), "valid strided in-place");
    expect(gdp_tc_usable_args(conv, kConvCols, ab, kAbCols, st, st + 0x1000000, 0, scr, scr8, 64, N, H),
           "valid contiguous null out 8-chunk");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, out, scr, kScr128, 63, N, H), "reject rows=63");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, out, scr, kScr128, 128, 2, H), "reject n=2");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, out, scr, kScr128, 128, 4, H), "reject n=4");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, out, scr, kScr128, 128, N, 0), "reject heads=0");
    expect(!gdp_tc_usable_args(conv, kLd + 2, ab, kAbCols, st, st, out, scr, kScr128, 128, N, H), "reject ld%4!=0");
    expect(!gdp_tc_usable_args(conv, kConvCols - 4, ab, kAbCols, st, st, out, scr, kScr128, 128, N, H),
           "reject ld<conv_cols");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols - 1, st, st, out, scr, kScr128, 128, N, H),
           "reject ld_ab<ab_cols");
    expect(!gdp_tc_usable_args(conv + 4, kLd, ab, kAbCols, st, st, out, scr, kScr128, 128, N, H),
           "reject unaligned conv");
    expect(!gdp_tc_usable_args(conv, kLd, ab + 2, kAbCols, st, st, out, scr, kScr128, 128, N, H),
           "reject unaligned ab");
    expect(gdp_tc_usable_args(conv, kLd, ab + 4, kAbCols, st, st, out, scr, kScr128, 128, N, H),
           "allow 4B-aligned direct ab");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st + 8, st, out, scr, kScr128, 128, N, H),
           "reject unaligned state");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st + 8, out, scr, kScr128, 128, N, H),
           "reject unaligned state_out");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, out + 4, scr, kScr128, 128, N, H),
           "reject unaligned out");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, out, scr + 8, kScr128, 128, N, H),
           "reject unaligned scratch");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, out, scr, scr8 - 1, 128, N, H),
           "reject <8-chunk scratch");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, out, conv, kScr128, 128, N, H),
           "reject scratch==conv");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, out, ab, kScr128, 128, N, H),
           "reject scratch==ab");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, out, st, kScr128, 128, N, H),
           "reject scratch==state");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, out, out, kScr128, 128, N, H),
           "reject scratch==out");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, conv, scr, kScr128, 128, N, H),
           "reject conv==out");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, ab, scr, kScr128, 128, N, H),
           "reject ab==out");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, ab, out, scr, kScr128, 128, N, H),
           "reject ab==state_out");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, conv, out, scr, kScr128, 128, N, H),
           "reject conv==state_out");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st + 16, out, scr, kScr128, 128, N, H),
           "reject partial state/state_out overlap");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, out, st + (size_t) kOutCols * K * 4 - 16, kScr128, 128, N, H),
           "reject scratch overlapping last 16B of state");
    expect(!gdp_tc_usable_args(conv, kLd, ab, kAbCols, st, st, out, 0, kScr128, 128, N, H), "reject null scratch");

    // Chained loan-prefix planning: alloc_scan_fork -> after_fork = untouched & ~255 -> alloc_gdp_tc_buf.
    {
        constexpr uint64_t kMiB = 1ull << 20;
        constexpr uint64_t kXq = 660 * kMiB;
        constexpr uint64_t kEx = 480 * kMiB;
        const uint64_t xq_off = scan_fork_align256(kXq);
        const uint64_t ex_n = scan_fork_align256(kEx);
        const uint64_t slab_own = basalt::core::cuda_malloc_bytes(xq_off + kEx);
        const uint64_t xq_own = basalt::core::cuda_malloc_bytes(kXq);
        const uint64_t tc_own = basalt::core::cuda_malloc_bytes(kScr128);
        const uint64_t tc_aligned = scan_fork_align256(kScr128);
        const uint64_t loan = 2048 * kMiB;

        const auto run_chain = [&](bool protect, bool ext_loan, uint64_t loan_pool, uint64_t spare_fork,
                                   uint64_t spare_tc, ScanForkMode want_fk, GdpTcMode want_tc, const char* label) {
            const ScanForkPlan fp = plan_scan_fork(true, ext_loan, kXq, kEx, loan_pool, spare_fork);
            const uint64_t after_fork = fp.untouched & ~uint64_t(255u);
            const uint64_t tc_b = gdp_tc_choose_chunks(16384, N, H, ext_loan) ? kScr128 : 0;
            const GdpTcPlan tp = plan_gdp_tc(protect, tc_b, tc_own, after_fork, spare_tc);
            expect(fp.mode == want_fk, label);
            expect(tp.mode == want_tc, label);
            expect(after_fork <= fp.untouched && fp.untouched <= loan_pool, "after_fork monotonic");
            expect(tp.untouched <= after_fork, "tp.untouched <= after_fork");
            expect((after_fork & 255u) == 0, "after_fork 256B aligned");
            if (tp.mode == GdpTcMode::Loan) {
                expect((tp.loan_offset & 255u) == 0, "tc loan_offset 256B aligned");
                expect(tp.loan_offset >= tp.untouched, "tc starts at or after tp.untouched");
                expect(tp.loan_offset + tp.bytes <= after_fork, "tc fits strictly inside after_fork");
                expect(!gdp_tc_ranges_overlap(1u, (size_t) tp.untouched, 1u + (uintptr_t) tp.loan_offset,
                                              (size_t) tp.bytes),
                       "lent_copy prefix disjoint from tc");
                if (fp.mode == ScanForkMode::OwnedPlusLoan || fp.mode == ScanForkMode::Loan) {
                    const uint64_t fork_start = fp.untouched;
                    const uint64_t fork_len = fp.loan_used;
                    expect(!gdp_tc_ranges_overlap(1u + (uintptr_t) tp.loan_offset, (size_t) tp.bytes,
                                                  1u + (uintptr_t) fork_start, (size_t) fork_len),
                           "tc disjoint from scan_fork loan carve");
                }
            }
            if (fp.mode == ScanForkMode::OwnedPlusLoan || fp.mode == ScanForkMode::Loan) {
                expect(!gdp_tc_ranges_overlap(1u, (size_t) tp.untouched, 1u + (uintptr_t) fp.untouched,
                                              (size_t) fp.loan_used),
                       "lent_copy prefix disjoint from scan_fork");
            }
        };

        // Owned + Owned: neither touches the loan.
        run_chain(true, false, loan, slab_own, tc_own, ScanForkMode::Owned, GdpTcMode::Owned, "Owned+Owned");
        // Owned + Loan: scan_fork uses spare; TC carves from tail of full loan.
        run_chain(true, false, loan, slab_own, tc_own - 1, ScanForkMode::Owned, GdpTcMode::Loan, "Owned+Loan");
        // OwnedPlusLoan + Loan: ex_rows takes tail, TC takes below after_fork.
        run_chain(true, false, loan, slab_own - 1, tc_own - 1, ScanForkMode::OwnedPlusLoan, GdpTcMode::Loan,
                  "OwnedPlusLoan+Loan");
        // Loan + Loan: both carve disjoint regions from loan.
        run_chain(true, false, loan, xq_own - 1, tc_own - 1, ScanForkMode::Loan, GdpTcMode::Loan, "Loan+Loan");
        // Loan + None (fallback boundary: after_fork is 1 byte short of aligned TC scratch).
        run_chain(true, false, xq_off + ex_n + tc_aligned - 1, 0, 0, ScanForkMode::Loan, GdpTcMode::None,
                  "Loan+None fallback boundary");
        // Loan + Loan (exact fit with unaligned loan_pool tail of +137 bytes).
        run_chain(true, false, xq_off + ex_n + tc_aligned + 137, 0, 0, ScanForkMode::Loan, GdpTcMode::Loan,
                  "Loan+Loan exact fit unaligned tail");
        // None + Loan: scan_fork cannot fit xq_h+ex_rows, TC still fits in after_fork.
        run_chain(true, false, tc_aligned + 19, 0, 0, ScanForkMode::None, GdpTcMode::Loan, "None+Loan");
        // Unprotected loan with room after scan_fork: both carve disjoint tails from loan.
        run_chain(false, false, loan, 0, 0, ScanForkMode::Loan, GdpTcMode::Loan, "Unprotected Loan+Loan");
        // Unprotected tight loan: scan_fork takes loan, TC falls back to None when 1B short.
        run_chain(false, false, xq_off + ex_n + tc_aligned - 1, 0, 0, ScanForkMode::Loan, GdpTcMode::None,
                  "Unprotected Loan+None tight");
        // External loan: both stay None and untouched == loan.
        run_chain(true, true, loan, loan, loan, ScanForkMode::None, GdpTcMode::None, "External None+None");
        // Unaligned loan_pool with Loan -> Owned keeps after_fork <= fp.untouched and 256B aligned.
        run_chain(true, false, xq_off + ex_n + 137, 0, tc_own, ScanForkMode::Loan, GdpTcMode::Owned,
                  "Loan+Owned unaligned");
    }

    if (g_fail) {
        std::printf("mistral5_gdp_tc_plan_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("mistral5_gdp_tc_plan_test: ok\n");
    return 0;
}
