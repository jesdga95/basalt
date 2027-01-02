// Host KV staging for a prompt. The tier lends an aligned prefix that pass buffers consume from the end.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

constexpr uint64_t kKvStageMargin = 64ull << 20;

// Leave the loan to the experts when a full layer fits outside it. When the full context cannot fit in the loan,
// fall back to `kv_end` (the current prompt's end), and reopen if a later prompt needs more than `cap`.
constexpr uint64_t kv_stage_loan_bytes(uint64_t context, uint64_t row_bytes, uint64_t loan, uint64_t spare) {
    if (!row_bytes || context > (UINT64_MAX - 255) / row_bytes) return 0;
    const uint64_t bytes = (context * row_bytes + 255) & ~uint64_t(255);
    return bytes > spare && bytes <= loan ? bytes : 0;
}

constexpr uint64_t kv_stage_loan_bytes_for(uint64_t full_ctx, uint64_t kv_end, uint64_t row_bytes,
                                           uint64_t loan, uint64_t spare) {
    if (const uint64_t full = kv_stage_loan_bytes(full_ctx, row_bytes, loan, spare)) return full;
    if (kv_end > 0 && kv_end < full_ctx) return kv_stage_loan_bytes(kv_end, row_bytes, loan, spare);
    return 0;
}

// Each tensor rank stages one layer through the end of the prompt, including a reused prefix.
// total_tokens can include later parts of the same read. VRAM KV needs no staging.
constexpr uint64_t tp_kv_stage_bytes(bool host, int64_t context, int64_t pos, int rows, int total_tokens, uint64_t row_bytes) {
    if (!host || pos < 0 || pos >= context || rows <= 0) return 0;
    const int left = total_tokens > rows ? total_tokens : rows;
    const int64_t end = left < context - pos ? pos + left : context;
    return kv_stage_loan_bytes((uint64_t) end, row_bytes, UINT64_MAX, 0);
}

constexpr bool kv_stage_loan_fits(uint64_t kv_end, uint64_t row_bytes, uint64_t cap) {
    if (kv_end == 0 || row_bytes == 0) return true;
    return kv_end <= cap / row_bytes;
}

}  // namespace basalt::models::mistral5
