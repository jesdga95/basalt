#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::shared_expert(const core::LayerView& v, const core::WeightRef* wgi, const core::WeightRef* wsg,
                                              const core::WeightRef* wsu, const core::WeightRef* wsd) {
    // the shared expert and its scalar gate
    if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
    if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
    lora(core::kLoopShGate, m.mixed, N, m.sgate, g.n_ff);
    lora(core::kLoopShUp, m.mixed, N, m.sup, g.n_ff);
    swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs, g.n_ff);
    if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
    if (core::loop_lora(*cur, core::kLoopShDown)) {   // the down LoRA reads the SwiGLU rows (gate is dead here)
        basalt::kernels::loop_f16_rows(m.sh_h, g.n_ff, m.sgate, g.n_ff, T, m.cs);
        lora(core::kLoopShDown, m.sgate, g.n_ff, m.shared, N);
    }
    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
    return true;
}

}  // namespace basalt::prefill
