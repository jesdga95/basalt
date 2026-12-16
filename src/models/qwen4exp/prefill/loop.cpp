// The looped adapter in the prompt path (basalt/models/qwen4exp/loop_hooks.hpp): the kept residuals, the workspace entry
// and the cross-pass mixer before a visit, and a LoRA after its projection, on the shared fixed-order row kernels
// (basalt/model/loop/kernels.hpp), so a token's bits do not depend on its chunk's width.
#include "run.hpp"
#include "basalt/model/loop/kernels.hpp"

#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::loop_keep(float* dst) {
    r_widen(m.Rb, T * D, m.cs);
    const cudaError_t ce = cudaMemcpyAsync(dst, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
    r_narrow(m.Rb, T * D, m.cs);
    if (ce != cudaSuccess) {
        err = "prefill: the looped adapter's residual copy";
        return false;
    }
    return true;
}

bool Prefill::Run::Chunk::loop_in() {
    if (ss.loop == nullptr || (!cur->entry && cur->mixer < 0)) return true;
    const basalt::kernels::LoopEntry* e = ss.loop->entry(*cur);
    const basalt::kernels::LoopMixer* mx = ss.loop->mixer(*cur);
    if (e == nullptr && mx == nullptr) return true;
    r_widen(m.Rb, T * D, m.cs);   // the entry and the mixer read and write R's FP32 rows
    // in blocks of loop_rows rows (the scratch)
    std::string ke;
    bool ok = true;
    for (int64_t r0 = 0; ok && r0 < T; r0 += m.loop_rows) {
        const int64_t nb = std::min(m.loop_rows, T - r0);
        float* R = m.R + r0 * D;
        if (e != nullptr)
            ok = basalt::kernels::loop_entry_rows(*e, m.R_anchor + r0 * D, m.R_mprev + r0 * D, R, nb, HC, N, m.loop_sc, m.cs, ke);
        if (ok && mx != nullptr)
            ok = basalt::kernels::loop_mixer_rows(*mx, m.R_mprev + r0 * D, R, nb, HC, N, m.loop_sc, m.cs, ke);
    }
    r_narrow(m.Rb, T * D, m.cs);
    if (!ok) err = "prefill: the looped adapter at layer " + std::to_string((long long) cur->layer) + ": " + ke;
    return ok;
}

bool Prefill::Run::Chunk::lora(int target, const float* x, int64_t ldx, float* y, int64_t ldy) {
    const basalt::kernels::LoopLora* w = core::loop_lora(ss.loop, *cur, target);
    if (w == nullptr) return true;
    std::string ke;
    if (basalt::kernels::loop_lora_rows(*w, x, ldx, y, ldy, T, m.lora_tmp, m.cs, ke)) return true;
    err = std::string("prefill: the looped adapter's ") + core::kLoopTargetNames[target] + " LoRA: " + ke;
    return false;
}

bool Prefill::Run::Chunk::no_lora(int target) {
    if (core::loop_lora(ss.loop, *cur, target) == nullptr) return true;
    err = std::string("prefill: the looped adapter's ") + core::kLoopTargetNames[target] +
          " LoRA targets BF16 product rows, which take no LoRA in the prompt path";
    return false;
}

}  // namespace basalt::prefill
