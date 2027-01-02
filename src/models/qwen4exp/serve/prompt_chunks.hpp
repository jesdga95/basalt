#pragma once

#include "basalt/prefill/chunk_plan.hpp"
#include "basalt/program/gpu_select.hpp"

namespace basalt::models::qwen4exp::serve {

inline constexpr int64_t kHeadChunk = 16384;

enum class PromptHead { None, LongOnly, OverlapPle };

inline constexpr int kAloneRows = 65536;
inline constexpr int kAloneMinRows = 16384;

/// A new part must also stay out of the short-read windows. A limit as wide as the original grid
/// already excludes every narrower grid.
inline int64_t prompt_chunk_floor(int64_t expert_floor, int64_t short_read) {
    return std::max(expert_floor, std::min<int64_t>(short_read, kAloneRows) + 1);
}

/// A restored prefix or media block can put a cut inside an attention tile. For cold text, check the
/// last part on both grids. Folding a short tail into its neighbor rebalances that part's inner chunks
/// and can put the last one on a different expert path.
inline int alone_part_rows(int64_t cap, bool integrated, int64_t from, int64_t end, bool pictures, int64_t minimum) {
    if (!integrated || from != 0 || pictures || (cap != 4096 && cap != 8192 && cap != 16384) || end < 2 * cap)
        return kAloneRows;
    const auto last_chunk = [end, cap](int64_t grid, int64_t min_part) {
        const int64_t part = end < min_part ? end : min_part + (end - min_part) % grid;
        const int64_t width = basalt::prefill::one_card_chunks(part, cap, false, 0).first;
        return (part - 1) % width + 1;
    };
    if (last_chunk(kAloneRows, kAloneMinRows) < minimum || last_chunk(cap, cap) < minimum) return kAloneRows;
    return (int) cap;
}

/// Keep short reads whole. A new tail must clear both cutoffs. An existing short tail stays on its path.
inline bool split_mtp_chunks(int64_t rows, int width, int64_t minimum) {
    if (rows < 2 * width || width / 2 < minimum) return false;
    const int tail = (int) (rows % width);
    return tail <= width / 2 || tail >= width / 2 + minimum;
}

inline bool can_overlap_ple(program::GpuMode mode, uint64_t resident_bytes, uint64_t pinned_bytes,
                            int64_t backed_slots, int64_t loan_and_kv_slots) {
    return mode == program::GpuMode::One && resident_bytes > 0 && pinned_bytes == resident_bytes &&
           backed_slots >= loan_and_kv_slots;
}

/// The most cache slots a read beside decoding slots may lend: `cap`, and where the RAM copy backs lent slots
/// (`backed`) no more than its last `backed_slots`, less the `kv_slots` of them the elastic KV has taken.
inline int64_t beside_loan_limit(int64_t cap, bool backed, int64_t backed_slots, int64_t kv_slots) {
    return backed ? std::min<int64_t>(cap, std::max<int64_t>(0, backed_slots - kv_slots)) : cap;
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
