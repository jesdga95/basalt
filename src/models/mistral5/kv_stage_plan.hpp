// Host KV staging for a prompt. The tier lends an aligned prefix that pass buffers consume from the end.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

constexpr uint64_t kKvStageMargin = 64ull << 20;

// Leave the loan to the experts when a full layer fits outside it. A pass can reuse the same buffers
// deeper into the context, so a partial layer would still fall back to reading host memory there.
constexpr uint64_t kv_stage_loan_bytes(uint64_t context, uint64_t row_bytes, uint64_t loan, uint64_t spare) {
    if (!row_bytes || context > (UINT64_MAX - 255) / row_bytes) return 0;
    const uint64_t bytes = (context * row_bytes + 255) & ~uint64_t(255);
    return bytes > spare && bytes <= loan ? bytes : 0;
}

}  // namespace basalt::models::mistral5
