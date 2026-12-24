// src/models/mistral5/gdp_tc_plan_test.cpp - pure-C++ tests for chunk-16 tensor-core GDP strip sizing and eligibility.
#include "models/mistral5/gdp_tc_plan.hpp"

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

    // Owned vs protected loan backing (tight unprotected loans take 0 bytes).
    expect(gdp_tc_can_own(kScr128, kScr128), "exact spare can own");
    expect(!gdp_tc_can_own(kScr128 - 1, kScr128), "short spare cannot own");
    expect(!gdp_tc_can_own(kScr128, 0), "zero own bytes rejected");
    expect_u64(gdp_tc_loan_take(true, kScr128, kScr128), kScr128, "protected loan exact fit");
    expect_u64(gdp_tc_loan_take(true, kScr128 - 1, kScr128), 0, "protected loan short");
    expect_u64(gdp_tc_loan_take(false, kScr128 * 4, kScr128), 0, "unprotected tight loan untouched");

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

    if (g_fail) {
        std::printf("mistral5_gdp_tc_plan_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("mistral5_gdp_tc_plan_test: ok\n");
    return 0;
}
