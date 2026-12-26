// include/basalt/models/qwen4exp/decode/slot_draws.hpp - a batch window's slots: each request's sampling, and the draws.
#pragma once

#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/decode/phase_sampler.hpp"

#include <cstddef>
#include <vector>

namespace basalt::models::qwen4exp {

/// A batch window's slot takes its request's settings: a slot in its thinking block draws at its own thinking temperature,
/// and the other slots keep theirs.
inline void set_slot_params(std::vector<kernels::SamplerParams>& slots, int slot, const kernels::SamplerParams& sp) {
    if (slot < 0 || slot >= (int) slots.size()) return;
    kernels::SamplerParams& s = slots[(size_t) slot];
    s = sp;
    PhaseSampler phase;
    phase.reset(sp.think_temperature, sp.think_close_id, sp.think_close_seq, sp.think_close_seq_n);
    if (phase.active()) { s.temperature = phase.think_temperature; s.greedy = phase.think_temperature <= 0.0f; }
}

/// Draw a window's rows, each by its own `rows` entry, over `out` (device), which holds the window's greedy picks: a plain
/// greedy row keeps its pick. `history` has `history_len` tokens a row. False when no row had to be drawn.
inline bool draw_slot_rows(const float* logits, int n_vocab, const std::vector<kernels::SamplerParams>& rows,
                           const int* history, int history_len, int* out, void* stream) {
    const int S = (int) rows.size();
    bool any = false;
    const bool batched = kernels::sample_rows_supported(rows.data(), S, n_vocab, stream);
    if (batched) {
        kernels::sample_rows_sorted(logits, S, n_vocab, history, history_len, rows.data(), out, stream);
        any = true;
    }
    for (int t = 0; t < S; ++t) {
        const kernels::SamplerParams& sp = rows[(size_t) t];
        const bool pen = sp.penalty_last_n > 0;
        const bool greedy = sp.greedy || sp.temperature <= 0.0f;
        if (greedy && !pen && sp.logit_bias == nullptr) continue;   // the recorded greedy pick stands
        if (batched && !greedy) continue;
        kernels::sample_tokens(logits + (size_t) t * (size_t) n_vocab, 1, n_vocab,
                               pen ? history + (size_t) t * (size_t) history_len : nullptr, pen ? history_len : 0, sp,
                               out + t, stream);
        any = true;
    }
    return any;
}

}  // namespace basalt::models::qwen4exp
