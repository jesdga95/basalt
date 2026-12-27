#pragma once

#include "basalt/prefill/chunk_plan.hpp"
#include "basalt/program/gpu_select.hpp"

namespace basalt::models::qwen4exp::serve {

inline constexpr int64_t kHeadChunk = 16384;

enum class PromptHead { None, LongOnly, OverlapPle };

inline bool can_overlap_ple(program::GpuMode mode, uint64_t resident_bytes, uint64_t pinned_bytes,
                            int64_t backed_slots, int64_t loan_and_kv_slots) {
    return mode == program::GpuMode::One && resident_bytes > 0 && pinned_bytes == resident_bytes &&
           backed_slots >= loan_and_kv_slots;
}

inline std::pair<int64_t, int64_t> one_card_chunks(int64_t tokens, int64_t cap, PromptHead head) {
    if (head == PromptHead::OverlapPle && tokens > kHeadChunk && tokens <= cap) {
        const int64_t first = std::min(kHeadChunk, tokens / 2 / 256 * 256);
        const int64_t width = basalt::prefill::grid_chunk(tokens - first, cap);
        return {width, first < width ? first : 0};
    }
    return basalt::prefill::one_card_chunks(tokens, cap, head != PromptHead::None, kHeadChunk);
}

inline int64_t admission_chunk(int64_t remaining, int64_t cap, PromptHead head) {
    const int64_t width = one_card_chunks(remaining, cap, head).first;
    const int64_t largest_unsplit = remaining <= cap ? std::min(remaining, kHeadChunk) : 0;
    return std::max(width, largest_unsplit);
}

}
