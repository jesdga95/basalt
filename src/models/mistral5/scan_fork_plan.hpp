// src/models/mistral5/scan_fork_plan.hpp - pure sizing and placement plan for un-aliased prompt scan-fork buffers.
#pragma once

#include "basalt/core/alloc_granule.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5 {

enum class ScanForkMode {
    None,
    Owned,
    OwnedPlusLoan,
    Loan,
};

struct ScanForkPlan {
    ScanForkMode mode = ScanForkMode::None;
    uint64_t xq_bytes = 0;
    uint64_t ex_bytes = 0;
    uint64_t xq_offset = 0;       // ex offset inside Owned slab (256-byte aligned)
    uint64_t slab_bytes = 0;      // xq_offset + ex_bytes when mode == Owned
    uint64_t loan_used = 0;       // bytes carved from the tail of loan_pool (256-byte aligned)
    uint64_t xq_loan_offset = 0;  // offset from loan base when mode == Loan
    uint64_t ex_loan_offset = 0;  // offset from loan base when mode == OwnedPlusLoan or Loan
    uint64_t untouched = 0;       // safe loan prefix disjoint from the fork buffers
};

inline uint64_t scan_fork_align256(uint64_t bytes) {
    return (std::max<uint64_t>(bytes, 16) + 255) & ~uint64_t(255);
}

inline const char* scan_fork_mode_name(ScanForkMode mode) {
    switch (mode) {
    case ScanForkMode::Owned: return "owned";
    case ScanForkMode::OwnedPlusLoan: return "owned+loan";
    case ScanForkMode::Loan: return "loan";
    case ScanForkMode::None: return "none";
    }
    return "none";
}

/// Plans un-aliased prompt scan-fork buffers (xq_h and ex_rows) after work, staging, and pass streams settle.
/// Prefers spare VRAM outside floor + margin, then spills ex_rows or both buffers into the tail of `loan_pool`
/// while keeping `untouched` strictly disjoint from the carved tail. External loans are left untouched.
inline ScanForkPlan plan_scan_fork(bool inp_alias, bool external_loan, uint64_t xq_bytes, uint64_t ex_bytes,
                                   uint64_t loan_pool, uint64_t spare) {
    ScanForkPlan out;
    out.untouched = loan_pool;
    if (!inp_alias || external_loan || xq_bytes == 0 || ex_bytes == 0) return out;
    const uint64_t xq_off = scan_fork_align256(xq_bytes);
    const uint64_t ex_n = scan_fork_align256(ex_bytes);
    if (xq_off > UINT64_MAX - ex_n) return out;
    const uint64_t slab_b = xq_off + ex_bytes;
    const uint64_t loan_fork_b = xq_off + ex_n;
    const uint64_t slab_own = core::cuda_malloc_bytes(slab_b);
    const uint64_t xq_own = core::cuda_malloc_bytes(xq_bytes);
    const uint64_t loan_end = loan_pool & ~uint64_t(255);
    out.xq_bytes = xq_bytes;
    out.ex_bytes = ex_bytes;
    out.xq_offset = xq_off;
    out.slab_bytes = slab_b;
    if (spare >= slab_own) {
        out.mode = ScanForkMode::Owned;
        return out;
    }
    if (spare >= xq_own && loan_end >= ex_n) {
        out.mode = ScanForkMode::OwnedPlusLoan;
        out.loan_used = ex_n;
        out.ex_loan_offset = loan_end - ex_n;
        out.untouched = out.ex_loan_offset;
        return out;
    }
    if (loan_end >= loan_fork_b) {
        out.mode = ScanForkMode::Loan;
        out.loan_used = loan_fork_b;
        out.xq_loan_offset = loan_end - loan_fork_b;
        out.ex_loan_offset = loan_end - ex_n;
        out.untouched = out.xq_loan_offset;
        return out;
    }
    return out;
}

}  // namespace basalt::models::mistral5
