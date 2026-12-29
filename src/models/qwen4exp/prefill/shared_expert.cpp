#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::shared_expert(const core::LayerView& v, const core::WeightRef* wgi, const core::WeightRef* wsg,
                                              const core::WeightRef* wsu, const core::WeightRef* wsd, bool gate_done) {
    // the shared expert and its scalar gate
    if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T,
                    {{"ffn_gate_shexp.weight", wsg, m.sgate}, {"ffn_up_shexp.weight", wsu, m.sup}}, err,
                    i8::Epilogue::StoreBF16, m.mixed_bf))
        return false;
    using basalt::models::qwen4exp::Proj;
    const int64_t l = v.layer();
    adapt(l, {{Proj::Gate, m.sgate, SFF}, {Proj::Up, m.sup, SFF}}, m.mixed_h);
    if (!g.native_dense) {
        // the SwiGLU straight into the down product's int8 activations; under TP scaled by the full row's amax (both
        // ranks' halves of the hidden width), the down product's FP32 partial left for the combine
        if (m.tp_sync != nullptr) {
            swiglu_pair_i8_tp(m.sgate, m.sup, m.gemm.i8_plane(), T, m.cs, SFF, m.tp_amax, m.tp_sync->rank, tp_amax_exchange,
                              (void*) m.tp_sync);
            if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ffn_down_shexp.weight", wsd, m.tp_bo32}}, err, i8::Epilogue::Store, nullptr))
                return false;
        } else {
            swiglu_pair_i8(m.sgate, m.sup, m.gemm.i8_plane(), T, m.cs, SFF);
            if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ffn_down_shexp.weight", wsd, m.shared}}, err, i8::Epilogue::StoreBF16, nullptr))
                return false;
        }
    } else {   // native GGUF blocks: the SwiGLU's FP16 rows (over the gate's) against the dequantized down
        swiglu_pair_f16(m.sgate, m.sup, m.sgate, T, SFF, m.cs);
        if (!dense_proj(m.gemm, true, v, m.sgate, T,
                        {{"ffn_down_shexp.weight", wsd, m.tp_sync != nullptr ? (void*) m.tp_bo32 : (void*) m.shared}}, err,
                        m.tp_sync != nullptr ? i8::Epilogue::Store : i8::Epilogue::StoreBF16, nullptr))
            return false;
    }
    if (adapted(l, Proj::Down)) {
        if (!g.native_dense) swiglu_pair_f16(m.sgate, m.sup, m.sgate, T, SFF, m.cs);
        adapt(l, {{Proj::Down, m.shared, N}}, m.sgate);
    }
    if (gate_done) return true;   // the router's launch computed the scalar gate
    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
    return true;
}

}  // namespace basalt::prefill
