// The looped adapter in the prompt path (basalt/models/qwen4exp/loop.hpp): the workspace entry and the cross-pass
// mixer before a step, and a LoRA after its projection, with the products on cuBLAS in FP32.
#include "run.hpp"
#include "basalt/models/qwen4exp/kernels/loop.hpp"

#include <algorithm>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::loop_in() {
    if (!cur->entry && cur->mixer < 0) return true;
    const core::LoopWeights& w = core::loop_weights();
    // in blocks of loop_rows rows (the scratch); each row's product is its own
    for (int64_t r0 = 0; r0 < T; r0 += m.loop_rows) {
        const int64_t nb = std::min(m.loop_rows, T - r0);
        float* R = m.R + r0 * D;
        if (cur->entry) {
            const basalt::kernels::LoopEntry& e = w.entry[(size_t) cur->pass - 1];
            const float* A = m.R_anchor + r0 * D;
            basalt::kernels::loop_grms(m.R_mprev + r0 * D, e.norm_s, m.loop_ns, nullptr, nb, HC, N, m.cs);
            basalt::kernels::loop_grms(A, e.norm_a, m.loop_na, m.loop_rms, nb, HC, N, m.cs);
            m.gemm.f32(m.loop_ns, D, e.a, 2 * D, m.loop_tmp, e.rank, nb, e.rank, D);
            m.gemm.f32(m.loop_na, D, e.a + D, 2 * D, m.loop_tmp, e.rank, nb, e.rank, D, 1.0f);
            m.gemm.f32(m.loop_tmp, e.rank, e.b, e.rank, m.loop_na, D, nb, D, e.rank);   // delta, over na
            basalt::kernels::loop_entry_combine(e, A, m.loop_ns, m.loop_rms, nullptr, m.loop_na, R, nb, HC, N, m.cs);
        }
        if (cur->mixer >= 0) {
            const basalt::kernels::LoopMixer& x = w.mixer[(size_t) cur->mixer];
            basalt::kernels::loop_grms(m.R_mprev + r0 * D, x.norm, m.loop_ns, nullptr, nb, HC, N, m.cs);
            m.gemm.f32(m.loop_ns, D, x.a, D, m.loop_tmp, x.rank, nb, x.rank, D);
            m.gemm.f32(m.loop_tmp, x.rank, x.b, x.rank, m.loop_ns, D, nb, D, x.rank);
            basalt::kernels::loop_mixer_combine(x, R, nullptr, m.loop_ns, nb, D, m.cs);
        }
    }
    return true;
}

void Prefill::Run::Chunk::lora(int target, const float* x, int64_t ldx, float* y, int64_t ldy) {
    const basalt::kernels::LoopLora* w = core::loop_lora(*cur, target);
    if (w == nullptr) return;
    m.gemm.f32(x, ldx, w->a, w->in, m.lora_tmp, w->rank, T, w->rank, w->in);
    m.gemm.f32(m.lora_tmp, w->rank, w->b, w->rank, y, ldy, T, w->out, w->rank, 1.0f);
}

}  // namespace basalt::prefill
