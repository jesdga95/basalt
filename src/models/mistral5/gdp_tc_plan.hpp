// src/models/mistral5/gdp_tc_plan.hpp - pure-C++ sizing and eligibility helpers for the chunk-16 tensor-core GDP scan.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace basalt::models::mistral5 {

constexpr int kGdpTcChunkRows = 16;
constexpr int kGdpTcN = 3;
constexpr int kGdpTcMinRows = 64;
constexpr int kGdpTcMinChunks = 8;
constexpr int kGdpTcMaxChunks = 128;
constexpr uint64_t kGdpTcRecordBytes = 21264u;

/// Scratch bytes needed to hold `chunks` packed chunk-16 records across `heads` heads.
inline uint64_t gdp_tc_strip_bytes(int heads, int chunks) {
    if (heads <= 0 || chunks <= 0) return 0;
    const uint64_t h = (uint64_t) heads;
    const uint64_t c = (uint64_t) chunks;
    if (h > std::numeric_limits<uint64_t>::max() / kGdpTcRecordBytes) return 0;
    const uint64_t per_chunk = h * kGdpTcRecordBytes;
    if (c > std::numeric_limits<uint64_t>::max() / per_chunk) return 0;
    return c * per_chunk;
}

/// Chunk count for the prompt path's strip scratch, or 0 when ineligible (external loan, too few rows, or n != 3).
inline int gdp_tc_choose_chunks(int rows, int n, int heads, bool external_loan) {
    if (external_loan || rows < kGdpTcMinRows || n != kGdpTcN || heads <= 0) return 0;
    const int chunks = std::min(kGdpTcMaxChunks, (rows + kGdpTcChunkRows - 1) / kGdpTcChunkRows);
    return chunks >= kGdpTcMinChunks ? chunks : 0;
}

/// Rows to run in the next strip starting at `r0` so neither this strip nor a trailing strip falls below 64 rows
/// when `strip_rows >= 128`.
inline int gdp_tc_next_strip_rows(int rows, int r0, int strip_rows) {
    const int rem = rows - r0;
    if (rem <= strip_rows) return rem;
    if (strip_rows >= 2 * kGdpTcMinRows && rem - strip_rows < kGdpTcMinRows) return strip_rows - kGdpTcMinRows;
    return strip_rows;
}

/// True when `spare` bytes above the floor and launch margin can own `own_bytes` without touching the loan.
inline bool gdp_tc_can_own(uint64_t spare, uint64_t own_bytes) {
    return own_bytes > 0 && spare >= own_bytes;
}

/// Bytes to take from the tail of the unused loan prefix when owned VRAM is unavailable.
/// Safe on both protected and unprotected loans because `loan` is already the untouched prefix
/// remaining below mandatory buffers, pass streams, host KV staging, and scan-fork buffers.
inline uint64_t gdp_tc_loan_take(bool /*protect*/, uint64_t loan, uint64_t aligned_bytes) {
    return aligned_bytes > 0 && loan >= aligned_bytes ? aligned_bytes : 0;
}

enum class GdpTcMode {
    None,
    Owned,
    Loan,
};

struct GdpTcPlan {
    GdpTcMode mode = GdpTcMode::None;
    uint64_t bytes = 0;           // strip scratch byte size
    uint64_t aligned_bytes = 0;   // 256-byte aligned size when carving from loan tail
    uint64_t loan_used = 0;       // bytes carved from the aligned tail of loan_pool
    uint64_t loan_offset = 0;     // offset from bufs_.base when mode == Loan
    uint64_t untouched = 0;       // safe loan prefix strictly disjoint from the TC scratch
};

/// Plans strip scratch placement from spare VRAM above floor + margin, or from the 256-byte-aligned tail of
/// `loan_pool` (the unused loan prefix remaining after `plan_scan_fork`). Leaves `untouched <= loan_pool`.
inline GdpTcPlan plan_gdp_tc(bool protect, uint64_t scratch_bytes, uint64_t own_bytes, uint64_t loan_pool, uint64_t spare) {
    GdpTcPlan out;
    out.untouched = loan_pool;
    if (scratch_bytes == 0 || scratch_bytes > std::numeric_limits<uint64_t>::max() - 255u) return out;
    const uint64_t aligned = (std::max<uint64_t>(scratch_bytes, 16u) + 255u) & ~uint64_t(255u);
    out.bytes = scratch_bytes;
    out.aligned_bytes = aligned;
    if (gdp_tc_can_own(spare, own_bytes)) {
        out.mode = GdpTcMode::Owned;
        return out;
    }
    const uint64_t pool_end = loan_pool & ~uint64_t(255u);
    const uint64_t take = gdp_tc_loan_take(protect, pool_end, aligned);
    if (take > 0) {
        out.mode = GdpTcMode::Loan;
        out.loan_used = take;
        out.loan_offset = pool_end - take;
        out.untouched = out.loan_offset;
    }
    return out;
}

/// Overflow-safe byte-range overlap check.
inline bool gdp_tc_ranges_overlap(uintptr_t a, size_t an, uintptr_t b, size_t bn) {
    if (!a || !b || !an || !bn) return false;
    const uintptr_t max_u = std::numeric_limits<uintptr_t>::max();
    const uintptr_t a1 = a > max_u - an ? max_u : a + an;
    const uintptr_t b1 = b > max_u - bn ? max_u : b + bn;
    return a < b1 && b < a1;
}

/// Overflow-safe byte span of a strided 2-D float matrix: `(rows - 1) * ld + cols` floats.
inline bool gdp_tc_strided_bytes(int rows, int64_t ld, int64_t cols, size_t& out_bytes) {
    if (rows <= 0 || ld < cols || cols <= 0) return false;
    const uint64_t span = (uint64_t) (rows - 1);
    const uint64_t uld = (uint64_t) ld;
    const uint64_t ucols = (uint64_t) cols;
    const uint64_t max_f = std::numeric_limits<size_t>::max() / sizeof(float);
    if (span > 0 && uld > max_f / span) return false;
    const uint64_t off = span * uld;
    if (ucols > max_f - off) return false;
    out_bytes = (size_t) (off + ucols) * sizeof(float);
    return true;
}

/// Host eligibility check for a strided FP32-`conv`, direct-`ab` (`gdp_gram` bypassed), FP32-state call.
inline bool gdp_tc_usable_args(uintptr_t conv, int64_t ld, uintptr_t ab, int64_t ld_ab, uintptr_t state,
                               uintptr_t state_out, uintptr_t out, uintptr_t scratch, size_t scratch_bytes, int rows,
                               int n, int heads, int k_dim = 128, int v_dim = 64) {
    if (rows < kGdpTcMinRows || n != kGdpTcN || heads <= 0 || k_dim != 128 || v_dim != 64) return false;
    if (!conv || !ab || !state || !state_out || !scratch) return false;
    const int64_t conv_cols = (int64_t) heads * (k_dim + n * k_dim + n * v_dim);
    const int64_t ab_cols = (int64_t) heads * (1 + n);
    const int64_t out_cols = (int64_t) heads * v_dim;
    if ((ld & 3) != 0 || ld < conv_cols || ld_ab < ab_cols) return false;
    if (((conv | state | state_out | scratch) & 15u) != 0 || (ab & 3u) != 0 || (out && (out & 7u) != 0)) return false;
    const uint64_t min_scr = gdp_tc_strip_bytes(heads, kGdpTcMinChunks);
    if (!min_scr || scratch_bytes < min_scr) return false;

    size_t conv_b = 0, ab_b = 0, out_b = 0;
    if (!gdp_tc_strided_bytes(rows, ld, conv_cols, conv_b) || !gdp_tc_strided_bytes(rows, ld_ab, ab_cols, ab_b))
        return false;
    if (out && !gdp_tc_strided_bytes(rows, out_cols, out_cols, out_b)) return false;
    const size_t st_b = (size_t) out_cols * (size_t) k_dim * sizeof(float);

    if (gdp_tc_ranges_overlap(scratch, scratch_bytes, conv, conv_b)) return false;
    if (gdp_tc_ranges_overlap(scratch, scratch_bytes, ab, ab_b)) return false;
    if (gdp_tc_ranges_overlap(scratch, scratch_bytes, state, st_b)) return false;
    if (gdp_tc_ranges_overlap(scratch, scratch_bytes, state_out, st_b)) return false;
    if (out && gdp_tc_ranges_overlap(scratch, scratch_bytes, out, out_b)) return false;
    if (out && gdp_tc_ranges_overlap(conv, conv_b, out, out_b)) return false;
    if (out && gdp_tc_ranges_overlap(ab, ab_b, out, out_b)) return false;
    if (gdp_tc_ranges_overlap(ab, ab_b, state_out, st_b)) return false;
    if (gdp_tc_ranges_overlap(conv, conv_b, state_out, st_b)) return false;
    if (state != state_out && gdp_tc_ranges_overlap(state, st_b, state_out, st_b)) return false;
    return true;
}

}  // namespace basalt::models::mistral5
