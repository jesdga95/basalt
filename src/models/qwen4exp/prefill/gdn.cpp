#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::gdn(const core::LayerView& v) {
    // ======================= GDN =======================
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    float* state = ss.gdn_state + (size_t) (cur->gdn_slot - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    using basalt::models::qwen4exp::Proj;
    const int64_t l = v.layer();
    // the three GDN LoRAs: the route that applies them keeps its product rows and the norm's output in FP32,
    // in the verify window's sequence (record_gdn.cpp:166,214,226) - the base product in FP32, the LoRA
    // added after its projection, one rounding when the rows leave as BF16 - so a token's bits do not
    // depend on the chunk's width and are the window's bits for the same adapter.
    const bool lq = core::loop_lora(ss.loop, *cur, core::kLoopQkv) != nullptr,
               lz = core::loop_lora(ss.loop, *cur, core::kLoopZ) != nullptr,
               lo = core::loop_lora(ss.loop, *cur, core::kLoopOut) != nullptr;
    const bool lora_route = lq || lz || lo;
    if (lora_route && (m.yf == nullptr || m.lora_tmp == nullptr)) {
        err = "prefill: the GDN LoRA staging is missing (the layout did not reserve it)";
        return false;
    }
    // qkv and z leave the product as BF16 rows (the int8 tensor cores' or, for native Q6_K blocks, the FP16
    // product's), or as FP32 rows the LoRAs are added to
    if (!lora_route) {
        // qkv and z leave the product as BF16 rows (the int8 tensor cores' or, for native Q6_K blocks, the FP16 product's;
        // a dense STQ-Trellis pair of them reads the BF16 image's rows)
        if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv}, {"attn_gate.weight", wg, m.z}},
                        err, i8::Epilogue::StoreBF16, &m, m.mixed_bf))
            return false;
        adapt(l, {{Proj::Qkv, m.qkv, C}, {Proj::Z, m.z, ZV}}, m.mixed_h);
    } else {
        if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, (float*) m.qkv},
                                                                  {"attn_gate.weight", wg, (float*) m.z}},
                        err, i8::Epilogue::Store))
            return false;
        if (!lora(core::kLoopQkv, m.mixed, N, reinterpret_cast<float*>(m.qkv), C)) return false;
        if (!lora(core::kLoopZ, m.mixed, N, reinterpret_cast<float*>(m.z), ZV)) return false;
    }
    if (wa->i8 == nullptr && wb->i8 == nullptr && wa->kind == core::WeightKind::Bf16InF32 &&
        wb->kind == core::WeightKind::Bf16InF32 && wa->data && wb->data) {
        // alpha and beta over the same rows: one launch reads them once
        const Gemm::BF16Seg segs[2] = {{(const uint16_t*) wa->data, m.ab, wa->ne1 > 0 ? wa->ne1 : 1, 2 * HV},
                                       {(const uint16_t*) wb->data, m.ab + HV, wb->ne1 > 0 ? wb->ne1 : 1, 2 * HV}};
        m.gemm.bf16_multi(m.mixed_bf, segs, 2, T, wa->ne0);
    } else {
        if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
        if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    }
    adapt(l, {{Proj::Alpha, m.ab, 2 * HV}, {Proj::Beta, m.ab + HV, 2 * HV}}, m.mixed_h, true);
    if (!lora(core::kLoopA, m.mixed, N, m.ab, 2 * HV) || !lora(core::kLoopB, m.mixed, N, m.ab + HV, 2 * HV)) return false;
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    const basalt::kernels::GdnGate act = g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid;
    const int64_t K = HV * g.ssm_state_size;
    void* plane = g.native_dense ? nullptr : m.gemm.i8_plane();   // the norm's int8 activations for ssm_out
    if (lora_route) {
        // the FP32 recurrence: its closing norm writes the FP16 rows the out projection quantizes and the FP32
        // rows the out LoRA reads. The kernel's plane branch (yq) writes that plane or those rows, not both, so
        // the plane is quantized below from the same rows - the rounding its own plane branch applies
        // (prefill/i8_gemm.hpp: i8::quantize of the FP16 rows, bitwise).
        basalt::kernels::gdn_recurrence(state, conv, reinterpret_cast<const float*>(m.qkv), (const float*) wc->data, m.gate,
                                        m.beta, reinterpret_cast<const float*>(m.z), (const float*) wnm->data, EPS,
                                        m.gdn_work, m.y, m.yn, (int64_t) T, m.cs, act, m.yf, nullptr, nullptr, (int) HV,
                                        nullptr, nullptr);
        if (!g.native_dense) i8::quantize(m.yn, i8::In::F16, (int64_t) T, K, K, plane, m.cs);
    } else if (!g.native_dense) {
        // the norm writes ssm_out's int8 activations into the bound plane; under TP each token's scale is the full
        // row's (both ranks' heads), and the product's FP32 partial goes to the all-reduce.  A dense STQ-Trellis
        // ssm_out reads the norm's FP16 rows (m.yn) instead: no plane, no quantized rows, the amax hook inert.
        const bool stq_out = wo->has_stq();
        void* plane = stq_out ? nullptr : (void*) m.gemm.i8_plane();
        basalt::kernels::GdnRowAmaxHook hook;
        if (m.tp_sync != nullptr) {
            hook.buf = m.tp_amax;
            hook.rank = m.tp_sync->rank;
            hook.user = (void*) m.tp_sync;
            hook.exchange = tp_amax_exchange;
            basalt::kernels::gdn_row_amax_hook(&hook);
        }
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV,
                            stq_out ? nullptr : (int8_t*) plane,
                            stq_out ? nullptr : i8::plane_scales(plane, T, K),
                            (stq_out || adapted(l, Proj::Out)) ? m.yn : nullptr);
        if (m.tp_sync != nullptr) basalt::kernels::gdn_row_amax_hook(nullptr);
        if (!defer_output(wo) &&
            !dense_proj(m.gemm, false, v, stq_out ? m.yn : nullptr, T, {{"ssm_out.weight", wo, out_rows()}}, err, out_epi(),
                        &m, nullptr))
            return false;
    } else {
        // native GGUF blocks: the norm's BF16 rows as the FP16 rows of the dequantized product
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, nullptr, nullptr, m.yn);
        if (!dense_proj(m.gemm, true, v, m.yn, T, {{"ssm_out.weight", wo, out_rows()}}, err, out_epi(), &m, nullptr))
            return false;
    }
    if (lora_route) {
        // ssm_out: the same product as without the LoRAs; its rows leave FP32 when the out LoRA is added to them,
        // so the delta is summed with the base and rounded once, as the verify window does (record_gdn.cpp:226)
        if (!dense_proj(m.gemm, g.native_dense, v, g.native_dense ? m.yn : nullptr, T,
                        {{"ssm_out.weight", wo, reinterpret_cast<void*>(m.bo)}}, err, i8::Epilogue::Store))
            return false;
    }
    if (lora_route) {
        if (!lora(core::kLoopOut, m.yf, ZV, reinterpret_cast<float*>(m.bo), N)) return false;
        r_narrow(m.bo, T * N, m.cs);   // the FP32 span back to the BF16 rows the hyper-connection reads
    }
    adapt(l, {{Proj::Out, m.bo, N}}, m.yn);
    return true;
}

}  // namespace basalt::prefill
