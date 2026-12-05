#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::shared_expert(const basalt::kernels::LoopStep& stp, const core::LayerView& v,
                                              const core::WeightRef* wgi, const core::WeightRef* wsg,
                                              const core::WeightRef* wsu, const core::WeightRef* wsd, bool gate_done) {
    const int64_t l = stp.layer;
    const int pass = stp.pass;
    const int64_t ff = g.n_ff;
    // the shared expert and its scalar gate
    if (!i8_proj(m.gemm, v, m.mixed_h, T, {{"ffn_gate_shexp.weight", wsg, m.sgate}, {"ffn_up_shexp.weight", wsu, m.sup}},
                 err, i8::Epilogue::StoreBF16))
        return false;
    if (loop_on) {
        basalt::kernels::loop_lora_add_bf16(m.mixed, (int) N, m.sgate, (int) ff, pass, l, basalt::kernels::LoopTarget::kShGate, (int) T, m.cs);
        basalt::kernels::loop_lora_add_bf16(m.mixed, (int) N, m.sup, (int) ff, pass, l, basalt::kernels::LoopTarget::kShUp, (int) T, m.cs);
    }
    // the SwiGLU straight into the down product's int8 activations
    void* plane = m.gemm.i8_plane();
    swiglu_pair_i8(m.sgate, m.sup, plane, T, m.cs, ff);
    if (!i8_proj(m.gemm, v, nullptr, T, {{"ffn_down_shexp.weight", wsd, m.shared}}, err,
                 i8::Epilogue::StoreBF16)) return false;
    if (loop_on)
        basalt::kernels::loop_lora_add_i8_to_bf16((const int8_t*) plane, i8::plane_scales(plane, T, ff), (int) ff,
                                                  m.shared, (int) N, pass, l, basalt::kernels::LoopTarget::kShDown, (int) T, m.cs);
    if (gate_done) return true;   // the router's launch computed the scalar gate
    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
    return true;
}

}  // namespace basalt::prefill
