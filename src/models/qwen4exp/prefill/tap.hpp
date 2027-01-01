#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::prefill::detail {

/// The block drafter's tap of the model's last layer: the index in `df_layers` of the layer whose output is the mix
/// entering the final norm, or -1. The test is against the model's layer count, never a prompt split's stage end: a
/// stage that stops at layer 20 is not the end of the model, and the final norm's hc matrices (output_hc_*) are not
/// its business.
inline int last_layer_tap_slot(int64_t l, int64_t n_layers, const std::vector<int>& df_layers) {
    if (l + 1 != n_layers) return -1;
    for (size_t k = 0; k < df_layers.size(); ++k)
        if (df_layers[k] + 1 == n_layers) return (int) k;
    return -1;
}

/// The BF16 output_hc tap reads the chunk's bf16 scratch (xn16, lo16, gated), which exist only when the pack's hc
/// matrices are BF16 (g.hc_bf16). A pack whose layers' hc is int8 or FP8 but whose output_hc stays BF16 has none.
inline bool output_hc_bf16_scratch(const void* xn16, const void* lo16, const void* gated) {
    return xn16 != nullptr && lo16 != nullptr && gated != nullptr;
}

/// True when layer `l` is the model's final layer and nothing downstream reads the chunk's final residual rows `R`
/// (no successor stage, no kept chunk, no TP=2 rank sync, no row-reading `on_chunk`, no routing histogram, and no
/// drafter tap of layer `l` itself). The layer still updates its KV/indexer or GDN state while skipping dead post-KV
/// attention, FFN/MoE, and the final residual write.
inline bool last_layer_tail_dead(int64_t l, int64_t n_layers, bool has_next_stage, bool keep_last, bool tp_active,
                                 bool needs_final_rows, bool hist_on, bool has_df_taps, bool df_hc_mean,
                                 const std::vector<int>& df_layers) {
    if (l + 1 != n_layers) return false;
    if (has_next_stage || keep_last || tp_active || needs_final_rows || hist_on) return false;
    if (has_df_taps) {
        if (df_hc_mean) {
            for (int t : df_layers)
                if (t == l) return false;
        } else if (last_layer_tap_slot(l, n_layers, df_layers) >= 0) {
            return false;
        }
    }
    return true;
}

/// Keep the hyper-connection weights and working rows in L2 across the read, down projection and up-mix.
/// When even the smallest BF16 slice is too large, use the chunk's existing scratch for one wide projection.
inline int64_t hc_l2_slice(int64_t rows, int64_t l2, int64_t width, int64_t rank, bool bf16) {
    constexpr int64_t min_slice = 256, max_slice = 3072;
    if (l2 <= 0) return max_slice;   // discrete GPU or unknown cache size
    const int64_t per_row = width * (bf16 ? 4 : 3) + rank * (bf16 ? 6 : 5);
    const int64_t weights = 2 * width * rank * (bf16 ? 2 : 1);
    const int64_t room = l2 * 17 / 20 - weights;
    if (bf16 && room < min_slice * per_row) return rows;
    const int64_t aligned = room / per_row / 128 * 128;   // gr_up_mix's token tile
    if (aligned < min_slice) return min_slice;
    return aligned < max_slice ? aligned : max_slice;
}

/// BF16 lo16 (and non-BF16 lo when slice * lr > rows * n_expert) can overlap routed expert slots.
/// Consume all deferred rows before the first write that can reach Dm.
inline int64_t hc_read_step(int64_t rows, int64_t slice, bool bf16, bool deferred, int64_t lr = 1,
                            int64_t n_expert = 1) {
    if (!deferred) return slice;
    if (bf16 || (n_expert > 0 && slice * lr > rows * n_expert)) return rows;
    return slice;
}

}  // namespace basalt::prefill::detail
