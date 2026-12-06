// The looped adapter in the prompt path (basalt/models/qwen4exp/loop.hpp): the workspace entry and the cross-pass
// mixer before a step, and a LoRA after its projection, on the fixed-order row kernels (kernels/loop.hpp), so a
// token's bits do not depend on its chunk's width.
#include "run.hpp"
#include "basalt/models/qwen4exp/kernels/loop.hpp"

#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::loop_in() {
    if (!cur->entry && cur->mixer < 0) return true;
    const core::LoopWeights& w = core::loop_weights();
    const basalt::kernels::LoopScratch ls{m.loop_ns, m.loop_na, m.loop_rms, m.loop_tmp};
    r_widen(m.Rb, T * D, m.cs);   // the entry and the mixer read and write R's FP32 rows
    // in blocks of loop_rows rows (the scratch)
    for (int64_t r0 = 0; r0 < T; r0 += m.loop_rows) {
        const int64_t nb = std::min(m.loop_rows, T - r0);
        float* R = m.R + r0 * D;
        if (cur->entry)
            basalt::kernels::loop_entry_rows(w.entry[(size_t) cur->pass - 1], m.R_anchor + r0 * D, m.R_mprev + r0 * D, R, nb,
                                             HC, N, ls, m.cs);
        if (cur->mixer >= 0)
            basalt::kernels::loop_mixer_rows(w.mixer[(size_t) cur->mixer], m.R_mprev + r0 * D, R, nb, HC, N, ls, m.cs);
    }
    r_narrow(m.Rb, T * D, m.cs);
    return true;
}

void Prefill::Run::Chunk::lora(int target, const float* x, int64_t ldx, float* y, int64_t ldy) {
    const basalt::kernels::LoopLora* w = core::loop_lora(*cur, target);
    if (w == nullptr) return;
    basalt::kernels::loop_lora_rows(*w, x, ldx, y, ldy, T, m.lora_tmp, m.cs);
}

bool Prefill::Run::Chunk::no_lora(int target) {
    if (core::loop_lora(*cur, target) == nullptr) return true;
    err = std::string("prefill: the looped adapter's ") + core::kLoopTargetNames[target] +
          " LoRA targets BF16 product rows, which take no LoRA in the prompt path";
    return false;
}

}  // namespace basalt::prefill
