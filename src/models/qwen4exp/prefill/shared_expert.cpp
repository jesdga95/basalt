#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::shared_expert(const core::LayerView& v, const core::WeightRef* wgi, const core::WeightRef* wsg,
                                              const core::WeightRef* wsu, const core::WeightRef* wsd, bool gate_done) {
    // the shared expert and its scalar gate; its products leave BF16 rows, which take no LoRA here
    const core::LoopTarget sh[3] = {core::kLoopShGate, core::kLoopShUp, core::kLoopShDown};
    const basalt::kernels::LoopLora* slw[3] = {nullptr, nullptr, nullptr};
    for (int i = 0; i < 3; ++i) slw[i] = core::loop_lora(ss.loop, *cur, sh[i]);
    if (slw[0] != nullptr || slw[1] != nullptr || slw[2] != nullptr) {
        // the looped adapter's shared-expert LoRAs: run the kernel the verify window runs when the same
        // LoRAs are live (record_layer.cpp), so the prompt's token bits are the window's bits: FP32
        // gate/up rows, the LoRA after each projection, an unfused SwiGLU on the FP32 rows, its FP32
        // output quantized to q8_1 for the down product, the down LoRA after that, the gate input
        // dotted by the kernel itself. It needs the GGUF blocks and the gate's BF16 rows.
        if (!g.native_dense) {
            err = "prefill: the shared-expert LoRAs need the pack's GGUF blocks (ModelGeometry::native_dense)";
            return false;
        }
        if (wgi->kind != core::WeightKind::Bf16InF32 || !wgi->data) { err = "prefill: shared gate is not BF16"; return false; }
        if (m.sh_q8 == nullptr || m.lora_tmp == nullptr) {
            err = "prefill: the shared-expert LoRA staging is missing (the layout did not reserve it)";
            return false;
        }
        basalt::kernels::NativeSharedWeights nw;
        nw.gate_type = wsg->native_type; nw.gate_data = wsg->native_data;
        nw.up_type = wsu->native_type; nw.up_data = wsu->native_data;
        nw.down_type = wsd->native_type; nw.down_data = wsd->native_data;
        // one plane: the kernel writes x's rows, then the SwiGLU's rows of the same call into it, and
        // a wider chunk splits itself into calls of kSharedMultiRows rows with their own slice
        nw.q8_1 = m.sh_q8;
        basalt::kernels::LoopSharedLora sl{slw[0], slw[1], slw[2], m.lora_tmp};
        try {
            // the gate input always comes from its own rows: the kernel's gemv is the verify window's
            // `sh_pair` contract, so it writes m.sg with the bits the combine reads, whatever the
            // router's launch computed before (gate_done); the LoRA route never uses the fused
            // one-token path, so no kernel dots the gate itself
            basalt::kernels::shared_expert_multi((int) T, m.mixed, nw, (const uint16_t*) wgi->data,
                                                  (float*) m.sgate, (float*) m.sup, m.sg,
                                                  reinterpret_cast<float*>(m.shared), N, SFF, m.cs, nullptr, false, true, &sl);
        } catch (const std::exception& e) {
            err = std::string("prefill shared expert: ") + e.what();
            return false;
        }
        r_narrow(m.shared, T * N, m.cs);   // the FP32 span back to the BF16 rows the combine reads
        return cudaGetLastError() == cudaSuccess;
    }
    // the shared expert and its scalar gate
    using basalt::models::qwen4exp::Proj;
    const int64_t l = v.layer();
    // the dense STQ-Trellis form (meta.dense_stq): all three projections in that form, or none of the three
    const bool sh_stq = wsg->has_stq() || wsu->has_stq() || wsd->has_stq();
    if (sh_stq && (!wsg->has_stq() || !wsu->has_stq() || !wsd->has_stq())) {
        err = "prefill: the shared expert's dense STQ-Trellis projections must all three be in that form";
        return false;
    }
    if (sh_stq && !adapted(l, Proj::Gate) && !adapted(l, Proj::Up) && !adapted(l, Proj::Down) && m.tp_sync == nullptr) {
        // the fused prompt MLP: gate+up+SwiGLU+down in one stq_prompt_mlp per chunk of stq_chunk rows - the BF16
        // image's rows in, the FP32 product widened to the BF16 rows the combine reads, no adapter in between
        if (m.stq_chunk <= 0) {
            err = "prefill: the shared expert's dense STQ projections ran before init carved their scratch";
            return false;
        }
        basalt::kernels::StqDenseMat mg, mu, md;
        if (!stq_mat_of(*wsg, mg) || !stq_mat_of(*wsu, mu) || !stq_mat_of(*wsd, md)) {
            err = "prefill: the shared expert's dense STQ form is incomplete";
            return false;
        }
        for (int64_t t0 = 0; t0 < T; t0 += m.stq_chunk) {
            const int M = (int) std::min<int64_t>(m.stq_chunk, T - t0);
            basalt::kernels::stq_prompt_mlp(mg, mu, md, m.mixed_bf + t0 * N, true, m.stq_out, N, M, m.stq_scr, m.cs);
            to_bf16(m.stq_out, m.shared + t0 * N, (int64_t) M * N, m.cs);
        }
    } else {
        if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T,
                        {{"ffn_gate_shexp.weight", wsg, m.sgate}, {"ffn_up_shexp.weight", wsu, m.sup}}, err,
                        i8::Epilogue::StoreBF16, &m, m.mixed_bf))
            return false;
        adapt(l, {{Proj::Gate, m.sgate, SFF}, {Proj::Up, m.sup, SFF}}, m.mixed_h);
        if (sh_stq) {
            // the down product reads the SwiGLU's FP16 rows (the STQ kernel takes FP32 or BF16 rows, not FP16)
            swiglu_pair_f16(m.sgate, m.sup, m.sgate, T, SFF, m.cs);
            if (!dense_proj(m.gemm, false, v, m.sgate, T,
                            {{"ffn_down_shexp.weight", wsd, m.tp_sync != nullptr ? (void*) m.tp_bo32 : (void*) m.shared}},
                            err, m.tp_sync != nullptr ? i8::Epilogue::Store : i8::Epilogue::StoreBF16, &m, nullptr))
                return false;
        } else if (!g.native_dense) {
            // the SwiGLU straight into the down product's int8 activations; under TP scaled by the full row's amax (both
            // ranks' halves of the hidden width), the down product's FP32 partial left for the combine
            if (m.tp_sync != nullptr) {
                swiglu_pair_i8_tp(m.sgate, m.sup, m.gemm.i8_plane(), T, m.cs, SFF, m.tp_amax, m.tp_sync->rank, tp_amax_exchange,
                                  (void*) m.tp_sync);
                if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ffn_down_shexp.weight", wsd, m.tp_bo32}}, err, i8::Epilogue::Store))
                    return false;
            } else {
                swiglu_pair_i8(m.sgate, m.sup, m.gemm.i8_plane(), T, m.cs, SFF);
                if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ffn_down_shexp.weight", wsd, m.shared}}, err, i8::Epilogue::StoreBF16))
                    return false;
            }
        } else {   // native GGUF blocks: the SwiGLU's FP16 rows (over the gate's) against the dequantized down
            swiglu_pair_f16(m.sgate, m.sup, m.sgate, T, SFF, m.cs);
            if (!dense_proj(m.gemm, true, v, m.sgate, T,
                            {{"ffn_down_shexp.weight", wsd, m.tp_sync != nullptr ? (void*) m.tp_bo32 : (void*) m.shared}}, err,
                            m.tp_sync != nullptr ? i8::Epilogue::Store : i8::Epilogue::StoreBF16))
                return false;
        }
    }
    if (adapted(l, Proj::Down)) {
        if (!sh_stq && !g.native_dense) swiglu_pair_f16(m.sgate, m.sup, m.sgate, T, SFF, m.cs);
        adapt(l, {{Proj::Down, m.shared, N}}, m.sgate);
    }
    if (gate_done) return true;   // the router's launch computed the scalar gate
    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
    return true;
}

}  // namespace basalt::prefill
